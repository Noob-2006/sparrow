//! Token sampler: penalties, temperature, top-k, top-p, min-p, seedable RNG.
//!
//! `Sampler::distribution` turns raw logits + token history into the exact probability
//! distribution that `sample` draws from. Speculative decoding uses the same function for
//! both the target (main model) and the draft (MTP) logits so the rejection-sampling rule is
//! applied to the distributions actually sampled from.
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

/// Sampling parameters (OpenAI-ish names). `temperature == 0` => greedy.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    /// 0 = disabled
    pub top_k: usize,
    /// 0 = disabled
    pub min_p: f32,
    /// HF-style multiplicative penalty on logits of already-seen tokens (1 = off).
    pub repetition_penalty: f32,
    /// OpenAI-style additive penalties (0 = off).
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self { temperature: 0.0, ..Default::default() }
    }
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-5 || self.top_k == 1
    }
    /// Greedy without penalties: the sampled token is the plain argmax of the logits (a device argmax suffices).
    pub fn argmax_only(&self) -> bool {
        self.is_greedy() && !self.has_penalties()
    }
    fn has_penalties(&self) -> bool {
        self.repetition_penalty != 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }
}

/// `generation_config.json` of the checkpoint.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct GenerationConfig {
    #[serde(default)]
    pub do_sample: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default, deserialize_with = "one_or_many")]
    pub eos_token_id: Vec<u32>,
}

fn one_or_many<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u32>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OM {
        One(u32),
        Many(Vec<u32>),
    }
    Ok(match Option::<OM>::deserialize(d)? {
        None => vec![],
        Some(OM::One(x)) => vec![x],
        Some(OM::Many(v)) => v,
    })
}

impl GenerationConfig {
    pub fn load(path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
    /// Default sampling params from this config.
    pub fn sampling_defaults(&self) -> SamplingParams {
        let mut p = SamplingParams::default();
        if let Some(t) = self.temperature {
            p.temperature = t;
        }
        if self.do_sample == Some(false) {
            p.temperature = 0.0;
        }
        if let Some(k) = self.top_k {
            p.top_k = k;
        }
        if let Some(v) = self.top_p {
            p.top_p = v;
        }
        if let Some(v) = self.min_p {
            p.min_p = v;
        }
        if let Some(v) = self.repetition_penalty {
            p.repetition_penalty = v;
        }
        if let Some(v) = self.presence_penalty {
            p.presence_penalty = v;
        }
        p
    }
}

/// xoshiro256** seeded through splitmix64. Deterministic across platforms.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut s = [0u64; 4];
        for v in &mut s {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *v = x ^ (x >> 31);
        }
        Self { s }
    }
    pub fn from_entropy() -> Self {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        let addr = &t as *const _ as u64;
        Self::new(t.as_nanos() as u64 ^ addr.rotate_left(32))
    }
    pub fn next_u64(&mut self) -> u64 {
        let r = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// A (sparse) probability distribution over token ids, sorted by descending probability,
/// probabilities sum to 1.
#[derive(Debug, Clone, Default)]
pub struct Dist {
    pub entries: Vec<(u32, f32)>,
}

impl Dist {
    pub fn point(tok: u32) -> Self {
        Self { entries: vec![(tok, 1.0)] }
    }
    pub fn prob(&self, tok: u32) -> f32 {
        self.entries.iter().find(|e| e.0 == tok).map(|e| e.1).unwrap_or(0.0)
    }
    pub fn argmax(&self) -> u32 {
        self.entries[0].0
    }
    pub fn sample(&self, rng: &mut Rng) -> u32 {
        let u = rng.uniform() as f32;
        let mut acc = 0f32;
        for &(t, p) in &self.entries {
            acc += p;
            if u < acc {
                return t;
            }
        }
        // rounding: return the last token with nonzero mass
        self.entries.iter().rev().find(|e| e.1 > 0.0).map(|e| e.0).unwrap_or(self.entries[0].0)
    }
    pub fn as_map(&self) -> HashMap<u32, f32> {
        self.entries.iter().copied().collect()
    }
}

/// Token statistics the penalties need (vLLM semantics): repetition penalty applies to every
/// token seen in prompt or output; presence/frequency penalties count output tokens only.
/// `push`/`pop` let speculative decoding extend the history temporarily with draft tokens.
#[derive(Debug, Clone, Default)]
pub struct PenaltyState {
    pub prompt: HashSet<u32>,
    pub out: HashMap<u32, u32>,
    pub enabled: bool,
}

impl PenaltyState {
    pub fn new(params: &SamplingParams, prompt: &[u32]) -> Self {
        let enabled = params.has_penalties();
        Self { prompt: if enabled { prompt.iter().copied().collect() } else { HashSet::new() }, out: HashMap::new(), enabled }
    }
    pub fn push(&mut self, t: u32) {
        if self.enabled {
            *self.out.entry(t).or_insert(0) += 1;
        }
    }
    pub fn pop(&mut self, t: u32) {
        if self.enabled {
            if let Some(c) = self.out.get_mut(&t) {
                *c -= 1;
                if *c == 0 {
                    self.out.remove(&t);
                }
            }
        }
    }
}

/// Stateless processing + stateful RNG.
#[derive(Debug, Clone)]
pub struct Sampler {
    pub params: SamplingParams,
    pub rng: Rng,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let rng = match params.seed {
            Some(s) => Rng::new(s),
            None => Rng::from_entropy(),
        };
        Self { params, rng }
    }

    /// Apply penalties in place.
    pub fn apply_penalties(&self, logits: &mut [f32], pen: &PenaltyState) {
        let p = &self.params;
        if !p.has_penalties() {
            return;
        }
        let rep = |l: &mut f32| {
            if p.repetition_penalty != 1.0 {
                *l = if *l > 0.0 { *l / p.repetition_penalty } else { *l * p.repetition_penalty };
            }
        };
        for &t in &pen.prompt {
            if pen.out.contains_key(&t) {
                continue;
            }
            if let Some(l) = logits.get_mut(t as usize) {
                rep(l);
            }
        }
        for (&t, &c) in &pen.out {
            let Some(l) = logits.get_mut(t as usize) else { continue };
            rep(l);
            *l -= p.presence_penalty + p.frequency_penalty * c as f32;
        }
    }

    /// The distribution `sample` would draw from for these logits and penalty counts.
    /// Greedy => point mass on the argmax of the penalized logits.
    pub fn distribution(&self, logits: &[f32], pen: &PenaltyState) -> Dist {
        let p = &self.params;
        let mut l: Vec<f32>;
        let logits = if p.has_penalties() {
            l = logits.to_vec();
            self.apply_penalties(&mut l, pen);
            &l[..]
        } else {
            logits
        };
        if p.is_greedy() {
            return Dist::point(argmax(logits));
        }
        let inv_t = 1.0 / p.temperature;
        // candidate set: top-k (partial selection) or full vocab
        let mut cand: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (i as u32, v * inv_t))
            .collect();
        if cand.is_empty() {
            return Dist::point(argmax(logits));
        }
        let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0));
        if p.top_k > 0 && p.top_k < cand.len() {
            cand.select_nth_unstable_by(p.top_k - 1, cmp);
            cand.truncate(p.top_k);
        }
        cand.sort_unstable_by(cmp);
        let maxv = cand[0].1;
        let mut sum = 0f64;
        for c in &mut cand {
            c.1 = (c.1 - maxv).exp();
            sum += c.1 as f64;
        }
        for c in &mut cand {
            c.1 = (c.1 as f64 / sum) as f32;
        }
        // top-p: smallest prefix with cumulative mass >= top_p
        if p.top_p < 1.0 {
            let mut acc = 0f32;
            let mut keep = cand.len();
            for (i, c) in cand.iter().enumerate() {
                acc += c.1;
                if acc >= p.top_p {
                    keep = i + 1;
                    break;
                }
            }
            cand.truncate(keep.max(1));
        }
        // min-p: drop tokens with prob < min_p * p_max
        if p.min_p > 0.0 {
            let thr = p.min_p * cand[0].1;
            cand.retain(|c| c.1 >= thr);
        }
        let s: f32 = cand.iter().map(|c| c.1).sum();
        for c in &mut cand {
            c.1 /= s;
        }
        Dist { entries: cand }
    }

    pub fn sample(&mut self, logits: &[f32], pen: &PenaltyState) -> u32 {
        let d = self.distribution(logits, pen);
        if d.entries.len() == 1 {
            return d.entries[0].0;
        }
        d.sample(&mut self.rng)
    }
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best as u32
}

/// Speculative-sampling verification of ONE drafted token (Leviathan et al. / Chen et al.):
/// the draft `d` was sampled from `q`; accept with probability min(1, p(d)/q(d)), otherwise
/// return a replacement sampled from norm(max(0, p - q)). The returned token is distributed
/// exactly as `p`. Returns (token, accepted).
pub fn verify_draft(p: &Dist, q: &Dist, d: u32, rng: &mut Rng) -> (u32, bool) {
    let pd = p.prob(d);
    let qd = q.prob(d);
    if qd <= 0.0 {
        // cannot happen if d ~ q; treat as rejection with the plain target distribution.
        return (p.sample(rng), false);
    }
    if pd >= qd || (rng.uniform() as f32) < pd / qd {
        return (d, true);
    }
    let qm = q.as_map();
    let mut resid: Vec<(u32, f32)> = p
        .entries
        .iter()
        .map(|&(t, pt)| (t, (pt - qm.get(&t).copied().unwrap_or(0.0)).max(0.0)))
        .filter(|e| e.1 > 0.0)
        .collect();
    let s: f32 = resid.iter().map(|e| e.1).sum();
    if resid.is_empty() || s <= 0.0 {
        return (p.sample(rng), false);
    }
    for e in &mut resid {
        e.1 /= s;
    }
    resid.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    (Dist { entries: resid }.sample(rng), false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_penalties() {
        let s = Sampler::new(SamplingParams { repetition_penalty: 2.0, ..SamplingParams::greedy() });
        let logits = vec![1.0, 3.0, 2.5, -1.0];
        let pp = s.params.clone();
        assert_eq!(s.distribution(&logits, &PenaltyState::new(&pp, &[])).argmax(), 1);
        // token 1 seen in prompt -> 3.0/2 = 1.5 < 2.5
        assert_eq!(s.distribution(&logits, &PenaltyState::new(&pp, &[1])).argmax(), 2);
        let s = Sampler::new(SamplingParams { presence_penalty: 1.0, frequency_penalty: 0.5, ..SamplingParams::greedy() });
        // token 1 generated twice: 3 - 1 - 0.5*2 = 1.0 ; token 2 = 2.5
        let mut pen = PenaltyState::new(&s.params, &[]);
        pen.push(1);
        pen.push(1);
        assert_eq!(s.distribution(&logits, &pen).argmax(), 2);
        pen.pop(1);
        pen.pop(1);
        assert_eq!(s.distribution(&logits, &pen).argmax(), 1);
        // presence penalty does not apply to prompt tokens
        assert_eq!(s.distribution(&logits, &PenaltyState::new(&s.params, &[1, 1])).argmax(), 1);
    }

    #[test]
    fn topk_topp_minp() {
        let logits: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let s = Sampler::new(SamplingParams { top_k: 3, ..Default::default() });
        let d = s.distribution(&logits, &PenaltyState::default());
        assert_eq!(d.entries.iter().map(|e| e.0).collect::<Vec<_>>(), vec![9, 8, 7]);
        assert!((d.entries.iter().map(|e| e.1).sum::<f32>() - 1.0).abs() < 1e-6);
        // softmax of 0..9: p9 ≈ .632, p8 ≈ .233 -> top_p .8 keeps {9,8}
        let s = Sampler::new(SamplingParams { top_p: 0.8, ..Default::default() });
        assert_eq!(s.distribution(&logits, &PenaltyState::default()).entries.len(), 2);
        let s = Sampler::new(SamplingParams { min_p: 0.3, ..Default::default() });
        // p8/p9 = e^-1 = .37 >= .3, p7/p9 = .135 < .3
        assert_eq!(s.distribution(&logits, &PenaltyState::default()).entries.len(), 2);
        let s = Sampler::new(SamplingParams { temperature: 0.5, ..Default::default() });
        let d = s.distribution(&logits, &PenaltyState::default());
        assert!(d.prob(9) > 0.86 && d.prob(9) < 0.87); // 1/(1+e^-2+e^-4..) ≈ .8647
    }

    #[test]
    fn seeded_rng_is_deterministic_and_sampling_matches_probs() {
        let logits = vec![0.0f32, 1.0, 2.0, 0.5];
        let mut a = Sampler::new(SamplingParams { seed: Some(7), ..Default::default() });
        let mut b = Sampler::new(SamplingParams { seed: Some(7), ..Default::default() });
        let sa: Vec<u32> = (0..100).map(|_| a.sample(&logits, &PenaltyState::default())).collect();
        let sb: Vec<u32> = (0..100).map(|_| b.sample(&logits, &PenaltyState::default())).collect();
        assert_eq!(sa, sb);
        let d = a.distribution(&logits, &PenaltyState::default());
        let n = 200_000;
        let mut cnt = [0usize; 4];
        for _ in 0..n {
            cnt[a.sample(&logits, &PenaltyState::default()) as usize] += 1;
        }
        for t in 0..4u32 {
            let emp = cnt[t as usize] as f32 / n as f32;
            assert!((emp - d.prob(t)).abs() < 0.005, "tok {t}: {emp} vs {}", d.prob(t));
        }
    }

    #[test]
    fn rejection_rule_preserves_target_distribution() {
        let p = Dist { entries: vec![(0, 0.5), (1, 0.3), (2, 0.15), (3, 0.05)] };
        let q = Dist { entries: vec![(3, 0.4), (1, 0.4), (0, 0.1), (4, 0.1)] };
        let mut rng = Rng::new(123);
        let n = 400_000;
        let mut cnt = [0usize; 5];
        let mut acc = 0usize;
        for _ in 0..n {
            let d = q.sample(&mut rng);
            let (t, a) = verify_draft(&p, &q, d, &mut rng);
            cnt[t as usize] += 1;
            acc += a as usize;
        }
        for t in 0..5u32 {
            let emp = cnt[t as usize] as f32 / n as f32;
            assert!((emp - p.prob(t)).abs() < 0.004, "tok {t}: {emp} vs {}", p.prob(t));
        }
        // expected acceptance = sum min(p,q) = .1 + .3 + .05 = .45
        let ar = acc as f32 / n as f32;
        assert!((ar - 0.45).abs() < 0.005, "acceptance {ar}");
    }

    #[test]
    fn generation_config_parses() {
        let g: GenerationConfig = serde_json::from_str(
            r#"{"bos_token_id":248044,"do_sample":true,"eos_token_id":[248046,248044],"pad_token_id":248044,"temperature":1.0,"top_k":20,"top_p":0.95}"#,
        )
        .unwrap();
        assert_eq!(g.eos_token_id, vec![248046, 248044]);
        let p = g.sampling_defaults();
        assert_eq!((p.top_k, p.top_p, p.temperature), (20, 0.95, 1.0));
    }
}
