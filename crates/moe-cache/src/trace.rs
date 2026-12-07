//! Routing traces: binary recorder/reader, synthetic Zipf + temporally correlated generator,
//! and hot-set extraction.
//!
//! File format (little-endian):
//!   header (32 B): b"MOETRC01", u32 version(=1), u32 num_layers, u32 num_experts, u32 top_k, u64 reserved
//!   records, each starting with a u8 tag:
//!     1 = STEP     : u32 n_tokens, n_tokens x u32 token id (u32::MAX = unknown)
//!     2 = ROUTING  : u16 layer, u32 n_tokens, u8 has_weights, n_tokens*top_k x u16 expert ids,
//!                    [n_tokens*top_k x f32 weights if has_weights]
//!   A STEP record opens a forward step; following ROUTING records belong to it (in layer order).
use crate::mock::splitmix64;
use crate::policy::top_experts;
use anyhow::{bail, ensure, Context, Result};
use moe_api::{ExpertId, Routing};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"MOETRC01";
const TAG_STEP: u8 = 1;
const TAG_ROUTING: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceHeader {
    pub num_layers: u32,
    pub num_experts: u32,
    pub top_k: u32,
}

#[derive(Debug, Clone, Default)]
pub struct TraceStep {
    pub tokens: Vec<u32>,
    pub layers: Vec<(usize, Routing)>,
}

#[derive(Debug, Clone)]
pub struct Trace {
    pub header: TraceHeader,
    pub steps: Vec<TraceStep>,
}

pub struct TraceRecorder<W: Write> {
    w: W,
    header: TraceHeader,
    pub record_weights: bool,
}

impl TraceRecorder<BufWriter<std::fs::File>> {
    pub fn create(path: impl AsRef<Path>, header: TraceHeader) -> Result<Self> {
        let f = std::fs::File::create(path.as_ref()).with_context(|| format!("create {:?}", path.as_ref()))?;
        Self::new(BufWriter::with_capacity(1 << 20, f), header)
    }
}

impl<W: Write> TraceRecorder<W> {
    pub fn new(mut w: W, header: TraceHeader) -> Result<Self> {
        w.write_all(MAGIC)?;
        for v in [1u32, header.num_layers, header.num_experts, header.top_k] {
            w.write_all(&v.to_le_bytes())?;
        }
        w.write_all(&0u64.to_le_bytes())?;
        Ok(Self { w, header, record_weights: false })
    }
    /// Start a forward step with its input tokens (may be empty if unknown).
    pub fn begin_step(&mut self, tokens: &[u32]) -> Result<()> {
        self.w.write_all(&[TAG_STEP])?;
        self.w.write_all(&(tokens.len() as u32).to_le_bytes())?;
        for t in tokens {
            self.w.write_all(&t.to_le_bytes())?;
        }
        Ok(())
    }
    pub fn record(&mut self, layer: usize, r: &Routing) -> Result<()> {
        ensure!(r.top_k as u32 == self.header.top_k, "top_k mismatch");
        ensure!(r.ids.len() == r.n_tokens * r.top_k, "routing ids length");
        self.w.write_all(&[TAG_ROUTING])?;
        self.w.write_all(&(layer as u16).to_le_bytes())?;
        self.w.write_all(&(r.n_tokens as u32).to_le_bytes())?;
        let hw = self.record_weights && r.weights.len() == r.ids.len();
        self.w.write_all(&[hw as u8])?;
        let mut buf = Vec::with_capacity(r.ids.len() * 2);
        for id in &r.ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        if hw {
            for x in &r.weights {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        self.w.write_all(&buf)?;
        Ok(())
    }
    pub fn flush(&mut self) -> Result<()> {
        self.w.flush()?;
        Ok(())
    }
    pub fn into_inner(mut self) -> Result<W> {
        self.w.flush()?;
        Ok(self.w)
    }
}

fn rd<const N: usize>(r: &mut impl Read) -> std::io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

impl Trace {
    pub fn read(mut r: impl Read) -> Result<Self> {
        let magic: [u8; 8] = rd(&mut r)?;
        ensure!(&magic == MAGIC, "not a moe routing trace");
        let ver = u32::from_le_bytes(rd(&mut r)?);
        ensure!(ver == 1, "unsupported trace version {ver}");
        let header = TraceHeader {
            num_layers: u32::from_le_bytes(rd(&mut r)?),
            num_experts: u32::from_le_bytes(rd(&mut r)?),
            top_k: u32::from_le_bytes(rd(&mut r)?),
        };
        let _ = u64::from_le_bytes(rd(&mut r)?);
        let k = header.top_k as usize;
        let mut steps: Vec<TraceStep> = Vec::new();
        loop {
            let mut tag = [0u8; 1];
            match r.read(&mut tag)? {
                0 => break,
                _ => {}
            }
            match tag[0] {
                TAG_STEP => {
                    let n = u32::from_le_bytes(rd(&mut r)?) as usize;
                    let mut tokens = Vec::with_capacity(n);
                    for _ in 0..n {
                        tokens.push(u32::from_le_bytes(rd(&mut r)?));
                    }
                    steps.push(TraceStep { tokens, layers: Vec::new() });
                }
                TAG_ROUTING => {
                    let layer = u16::from_le_bytes(rd(&mut r)?) as usize;
                    let n = u32::from_le_bytes(rd(&mut r)?) as usize;
                    let hw = rd::<1>(&mut r)?[0] != 0;
                    let mut b = vec![0u8; n * k * 2];
                    r.read_exact(&mut b)?;
                    let ids: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    let weights = if hw {
                        let mut b = vec![0u8; n * k * 4];
                        r.read_exact(&mut b)?;
                        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                    } else {
                        vec![1.0 / k as f32; n * k]
                    };
                    if steps.is_empty() {
                        steps.push(TraceStep::default());
                    }
                    steps.last_mut().unwrap().layers.push((layer, Routing { n_tokens: n, top_k: k, ids, weights }));
                }
                t => bail!("corrupt trace: tag {t}"),
            }
        }
        Ok(Self { header, steps })
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let f = std::fs::File::open(path.as_ref()).with_context(|| format!("open {:?}", path.as_ref()))?;
        Self::read(BufReader::with_capacity(1 << 20, f))
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut rec = TraceRecorder::create(path, self.header)?;
        for s in &self.steps {
            rec.begin_step(&s.tokens)?;
            for (l, r) in &s.layers {
                rec.record(*l, r)?;
            }
        }
        rec.flush()
    }
    /// Expert usage counts, flat [layer * E + e], over steps[range].
    pub fn counts(&self, steps: std::ops::Range<usize>) -> Vec<u64> {
        let e = self.header.num_experts as usize;
        let mut c = vec![0u64; self.header.num_layers as usize * e];
        for s in &self.steps[steps] {
            for (l, r) in &s.layers {
                for &id in &r.ids {
                    c[l * e + id as usize] += 1;
                }
            }
        }
        c
    }
    pub fn n_tokens(&self) -> usize {
        self.steps.iter().map(|s| s.layers.first().map(|l| l.1.n_tokens).unwrap_or(0)).sum()
    }
}

/// Static hot set: the `n` most used experts in the first `warm_steps` steps of a trace.
pub fn hot_set_from_trace(trace: &Trace, warm_steps: usize, n: usize) -> Vec<ExpertId> {
    let c = trace.counts(0..warm_steps.min(trace.steps.len()));
    top_experts(&c, trace.header.num_experts as usize, n)
}

// ───────────────────────────── synthetic traces ─────────────────────────────

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x5DEECE66D)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(1);
        splitmix64(self.0)
    }
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn normal(&mut self) -> f64 {
        let u1 = self.f64().max(1e-300);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

#[derive(Debug, Clone)]
pub struct SynthParams {
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub tokens: usize,
    /// Zipf exponent of per-layer expert popularity.
    pub zipf_s: f64,
    /// P(a slot reuses an expert of the previous token at the same layer).
    pub temporal: f64,
    /// P(a slot picks from the token id's fixed affinity set) — gives MTP/draft hints signal.
    pub token_affinity: f64,
    /// Token ids are Zipf(1.1) over this vocabulary.
    pub vocab: u32,
    /// Every `drift_every` tokens (0 = never) `drift_frac * E` popularity ranks are swapped per layer.
    pub drift_every: usize,
    pub drift_frac: f64,
    pub seed: u64,
}

impl Default for SynthParams {
    fn default() -> Self {
        Self {
            num_layers: 41,
            num_experts: 256,
            top_k: 8,
            tokens: 2000,
            zipf_s: 0.9,
            temporal: 0.3,
            token_affinity: 0.15,
            vocab: 4000,
            drift_every: 500,
            drift_frac: 0.1,
            seed: 1,
        }
    }
}

struct Zipf {
    cdf: Vec<f64>,
}
impl Zipf {
    fn new(n: usize, s: f64) -> Self {
        let mut cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for i in 0..n {
            acc += 1.0 / ((i + 1) as f64).powf(s);
            cdf.push(acc);
        }
        for c in &mut cdf {
            *c /= acc;
        }
        Self { cdf }
    }
    fn sample(&self, rng: &mut Rng) -> usize {
        let u = rng.f64();
        self.cdf.partition_point(|&c| c < u).min(self.cdf.len() - 1)
    }
}

/// Generate a decode trace (one token per step).
pub fn synth_trace(p: &SynthParams) -> Trace {
    let mut rng = Rng::new(p.seed);
    let (nl, ne, k) = (p.num_layers, p.num_experts, p.top_k);
    let zipf = Zipf::new(ne, p.zipf_s);
    let tok_zipf = Zipf::new(p.vocab.max(1) as usize, 1.1);
    let mut perm: Vec<Vec<u16>> = (0..nl)
        .map(|_| {
            let mut v: Vec<u16> = (0..ne as u16).collect();
            for i in (1..ne).rev() {
                let j = rng.below(i + 1);
                v.swap(i, j);
            }
            v
        })
        .collect();
    let mut prev: Vec<Vec<u16>> = vec![Vec::new(); nl];
    let mut steps = Vec::with_capacity(p.tokens);
    for t in 0..p.tokens {
        if p.drift_every > 0 && t > 0 && t % p.drift_every == 0 {
            let swaps = (p.drift_frac * ne as f64) as usize;
            for pl in perm.iter_mut() {
                for _ in 0..swaps {
                    let (a, b) = (rng.below(ne), rng.below(ne));
                    pl.swap(a, b);
                }
            }
        }
        let tok = tok_zipf.sample(&mut rng) as u32;
        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let mut chosen: Vec<u16> = Vec::with_capacity(k);
            let mut guard = 0;
            while chosen.len() < k {
                guard += 1;
                let r = rng.f64();
                let e: u16 = if guard < 64 && r < p.temporal && !prev[l].is_empty() {
                    prev[l][rng.below(prev[l].len())]
                } else if guard < 64 && r < p.temporal + p.token_affinity {
                    // token affinity set: 8 experts derived from (token, layer)
                    let h = splitmix64(((tok as u64) << 8) ^ l as u64 ^ 0xAFF);
                    ((h >> (8 * rng.below(8))) as usize % ne) as u16
                } else {
                    perm[l][zipf.sample(&mut rng)]
                };
                if !chosen.contains(&e) {
                    chosen.push(e);
                }
            }
            prev[l] = chosen.clone();
            layers.push((l, Routing { n_tokens: 1, top_k: k, ids: chosen, weights: vec![1.0 / k as f32; k] }));
        }
        steps.push(TraceStep { tokens: vec![tok], layers });
    }
    Trace { header: TraceHeader { num_layers: nl as u32, num_experts: ne as u32, top_k: k as u32 }, steps }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_stats() {
        let p = SynthParams { tokens: 50, ..Default::default() };
        let t = synth_trace(&p);
        let mut buf = Vec::new();
        {
            let mut rec = TraceRecorder::new(&mut buf, t.header).unwrap();
            rec.record_weights = true;
            for s in &t.steps {
                rec.begin_step(&s.tokens).unwrap();
                for (l, r) in &s.layers {
                    rec.record(*l, r).unwrap();
                }
            }
            rec.flush().unwrap();
        }
        let back = Trace::read(&buf[..]).unwrap();
        assert_eq!(back.header, t.header);
        assert_eq!(back.steps.len(), 50);
        for (a, b) in t.steps.iter().zip(&back.steps) {
            assert_eq!(a.tokens, b.tokens);
            assert_eq!(a.layers.len(), b.layers.len());
            for ((la, ra), (lb, rb)) in a.layers.iter().zip(&b.layers) {
                assert_eq!(la, lb);
                assert_eq!(ra.ids, rb.ids);
                assert_eq!(ra.weights, rb.weights);
            }
        }
        // each routing has distinct experts
        for s in &t.steps {
            for (_, r) in &s.layers {
                let mut v = r.ids.clone();
                v.sort();
                v.dedup();
                assert_eq!(v.len(), 8);
            }
        }
        assert_eq!(back.n_tokens(), 50);
        let hot = hot_set_from_trace(&back, 50, 100);
        assert_eq!(hot.len(), 100);
    }

    #[test]
    fn synthetic_trace_has_requested_temporal_correlation() {
        let p = SynthParams { tokens: 400, temporal: 0.4, token_affinity: 0.0, drift_every: 0, ..Default::default() };
        let t = synth_trace(&p);
        let mut reuse = 0usize;
        let mut total = 0usize;
        for w in t.steps.windows(2) {
            for l in 0..41 {
                let a = &w[0].layers[l].1.ids;
                let b = &w[1].layers[l].1.ids;
                reuse += b.iter().filter(|x| a.contains(x)).count();
                total += 8;
            }
        }
        let r = reuse as f64 / total as f64;
        // 0.4 explicit reuse + Zipf coincidences
        assert!(r > 0.35 && r < 0.65, "reuse {r}");
    }
}
