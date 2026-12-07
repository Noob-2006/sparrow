//! Greedy generation with optional MTP speculative decoding (k chained drafts per step; exact greedy semantics:
//! output is identical to plain greedy decoding up to floating-point ties).
use crate::model::{Model, State};
use std::time::Instant;

#[derive(Default, Debug, Clone)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub drafted: usize,
    pub accepted: usize,
    pub forwards: usize,
    /// verify steps with drafts
    pub steps: usize,
    /// depth_accept[i] = steps in which draft i (0-based) was accepted (requires 0..i accepted)
    pub depth_accept: Vec<usize>,
    /// depth_drafted[i] = steps in which draft i was drafted (differs from `steps` with the adaptive k)
    pub depth_drafted: Vec<usize>,
    /// k_hist[k] = verify steps run with k drafts
    pub k_hist: Vec<usize>,
    /// Σ unique routed experts over all MoE calls during decode (after prefill), incl. the MTP layer
    pub decode_uniq: u64,
    /// flash bytes / expert hits / expert misses at the end of prefill (decode-only numbers = total - these)
    pub prefill_flash_bytes: u64,
    pub prefill_hits: u64,
    pub prefill_misses: u64,
}

impl GenStats {
    pub fn decode_tps(&self) -> f64 {
        // the first generated token comes from the prefill forward
        (self.gen_tokens.saturating_sub(1)) as f64 / self.decode_s.max(1e-9)
    }
    pub fn prefill_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prefill_s.max(1e-9)
    }
}

pub struct GenOpts {
    pub max_new: usize,
    pub spec: bool,
    /// MTP drafts per step (chained); 1 = single draft
    pub k: usize,
    /// adaptive k in 1..=k: pick the k with the best expected tokens per second (online cost + acceptance model)
    pub adaptive: bool,
    pub prefill_chunk: usize,
    pub stop: Vec<u32>,
}

/// Prefill `prompt` (chunked). Returns (logits of the last token, hidden streams of all prompt tokens if `keep_hidden`).
pub fn prefill(m: &Model, st: &mut State, prompt: &[u32], chunk: usize, keep_hidden: bool) -> (Vec<f32>, Vec<f32>) {
    let mut hidden = Vec::new();
    let mut last = Vec::new();
    for c in prompt.chunks(chunk.max(1)) {
        let o = m.forward(st, c, false, false);
        if keep_hidden {
            hidden.extend_from_slice(&o.hidden);
        }
        last = o.logits;
    }
    (last, hidden)
}

/// Chain `k` MTP drafts. `lg`/`xs_last`: logits / output streams of the MTP step for the last verified pair,
/// whose position was `pos`. Step j>0 feeds (streams of step j-1, draft j-1) at `pos + j` (PC-engine / vLLM
/// convention); the chained MTP KV entries are overwritten by the next verified `mtp_forward`.
fn draft_chain(m: &Model, st: &mut State, lg: &[f32], xs_last: &[f32], pos: usize, k: usize) -> Vec<u32> {
    let mut d = vec![Model::argmax(lg)];
    let mut h = xs_last.to_vec();
    for j in 1..k {
        let (l, x) = m.mtp_forward(st, &h, &[d[j - 1]], pos + j);
        d.push(Model::argmax(&l));
        h = x;
    }
    d
}

/// Online k controller. Expected tokens of a step with k drafts: E(k) = 1 + sum_j prod_{i<=j} a_i (a_i = EMA of
/// the conditional acceptance at depth i). Cost: EMA of the verify forward wall time for T = k+1 tokens plus
/// (k-1) chained MTP steps (the MTP pass over the emitted pairs is paid for every k). Picks argmax E(k)/cost(k);
/// every 16 steps it probes k+1 (if allowed) so unmeasured costs get measured.
struct KCtl {
    kmax: usize,
    acc: Vec<f64>,
    fwd: Vec<Option<f64>>,
    mtp_step: Option<f64>,
    steps: usize,
}

impl KCtl {
    fn new(kmax: usize) -> KCtl {
        KCtl { kmax, acc: (0..kmax).map(|i| [0.8, 0.6, 0.4][i.min(2)]).collect(), fwd: vec![None; kmax + 2], mtp_step: None, steps: 0 }
    }
    fn ema(old: Option<f64>, x: f64) -> Option<f64> {
        Some(match old { Some(o) => 0.8 * o + 0.2 * x, None => x })
    }
    fn observe(&mut self, k: usize, accepted: usize, fwd_s: f64) {
        self.fwd[k + 1] = Self::ema(self.fwd[k + 1], fwd_s);
        for i in 0..k.min(accepted + 1) {
            let hit = if i < accepted { 1.0 } else { 0.0 };
            self.acc[i] = 0.9 * self.acc[i] + 0.1 * hit;
        }
        self.steps += 1;
    }
    fn cost(&self, t: usize) -> f64 {
        if let Some(c) = self.fwd[t] {
            return c;
        }
        // unmeasured: extrapolate linearly from the nearest measured sizes (or assume +35% per extra token)
        let known: Vec<(usize, f64)> = (1..self.fwd.len()).filter_map(|i| self.fwd[i].map(|c| (i, c))).collect();
        match known.len() {
            0 => 1.0 + 0.35 * (t as f64 - 1.0),
            1 => known[0].1 * (1.0 + 0.35 * (t as f64 - known[0].0 as f64)),
            _ => {
                let (a, b) = (known[known.len() - 2], known[known.len() - 1]);
                b.1 + (b.1 - a.1) / (b.0 - a.0) as f64 * (t as f64 - b.0 as f64)
            }
        }
    }
    fn pick(&self) -> usize {
        let m = self.mtp_step.unwrap_or(0.0);
        let mut best = (1, 0.0);
        let mut p = 1.0;
        let mut e = 1.0;
        for k in 1..=self.kmax {
            p *= self.acc[k - 1];
            e += p;
            let r = e / (self.cost(k + 1) + (k - 1) as f64 * m);
            if r > best.1 {
                best = (k, r);
            }
        }
        if self.steps % 16 == 15 && best.0 < self.kmax && self.fwd[best.0 + 2].is_none() {
            return best.0 + 1;
        }
        best.0
    }
}

pub fn generate(m: &Model, st: &mut State, prompt: &[u32], o: &GenOpts, mut on_tok: impl FnMut(u32)) -> (Vec<u32>, GenStats) {
    let mut gs = GenStats { prompt_tokens: prompt.len(), ..Default::default() };
    let spec = o.spec && m.mtp.is_some();
    let kmax = o.k.max(1);
    let mut ctl = KCtl::new(kmax);
    let mut k = if o.adaptive { 1 } else { kmax };
    gs.depth_accept = vec![0; kmax];
    gs.depth_drafted = vec![0; kmax];
    gs.k_hist = vec![0; kmax + 1];
    let sh = m.cfg.hc * m.cfg.hidden;
    let t0 = Instant::now();
    let (logits, hidden) = prefill(m, st, prompt, o.prefill_chunk, spec);
    let mut out = Vec::new();
    let mut next = Model::argmax(&logits);
    gs.forwards += prompt.len().div_ceil(o.prefill_chunk.max(1));
    let mut drafts: Vec<u32> = Vec::new();
    if spec {
        // fill the MTP KV with the prompt pairs (h_t, tok_{t+1}), then draft after `next`
        let n = prompt.len();
        let mut toks: Vec<u32> = prompt[1..].to_vec();
        toks.push(next);
        let (mut lg, mut xs) = (Vec::new(), Vec::new());
        let mut p = 0;
        for ch in toks.chunks(o.prefill_chunk.max(1)) {
            let (l, x) = m.mtp_forward(st, &hidden[p * sh..(p + ch.len()) * sh], ch, p);
            lg = l;
            xs = x;
            p += ch.len();
        }
        let _ = n;
        drafts = draft_chain(m, st, &lg, &xs[xs.len() - sh..], p - 1, k);
    }
    gs.prefill_s = t0.elapsed().as_secs_f64();
    {
        use std::sync::atomic::Ordering::Relaxed;
        gs.prefill_flash_bytes = m.flash.stats.bytes.load(Relaxed);
        gs.prefill_hits = m.store.stats.hits.load(Relaxed);
        gs.prefill_misses = m.store.stats.misses.load(Relaxed);
    }
    out.push(next);
    on_tok(next);
    let t1 = Instant::now();
    let uniq0 = m.stats.lock().uniq_experts;
    let v = m.cfg.vocab;
    while out.len() < o.max_new && !o.stop.contains(&next) {
        if spec {
            m.hint_tokens(&drafts);
            let p = st.pos;
            let mut batch = vec![next];
            batch.extend_from_slice(&drafts);
            let tf = Instant::now();
            let fo = m.forward(st, &batch, true, true);
            let fwd_s = tf.elapsed().as_secs_f64();
            // `mtp_resident` may have cut the batch: only the first tb-1 drafts were verified
            let tb = fo.logits.len() / v;
            drafts.truncate(tb - 1);
            gs.forwards += 1;
            gs.steps += 1;
            gs.drafted += drafts.len();
            gs.k_hist[drafts.len()] += 1;
            for i in 0..drafts.len() {
                gs.depth_drafted[i] += 1;
            }
            // accept the longest prefix of drafts that matches the main model's greedy choice
            let mut a = 0;
            while a < drafts.len() && Model::argmax(&fo.logits[a * v..(a + 1) * v]) == drafts[a] {
                gs.depth_accept[a] += 1;
                a += 1;
            }
            gs.accepted += a;
            ctl.observe(drafts.len(), a, fwd_s);
            let bonus = Model::argmax(&fo.logits[a * v..(a + 1) * v]);
            let mut emitted: Vec<u32> = drafts[..a].to_vec();
            emitted.push(bonus);
            let mut stop = false;
            let mut n_emit = 0;
            for &t in &emitted {
                out.push(t);
                on_tok(t);
                n_emit += 1;
                if o.stop.contains(&t) || out.len() >= o.max_new {
                    stop = true;
                    break;
                }
            }
            m.rollback(st, tb, a + 1);
            if let Some(tr) = &m.opts.trace {
                tr.mtp(drafts.len(), a);
            }
            next = *out.last().unwrap();
            if stop {
                let _ = n_emit;
                break;
            }
            // MTP pairs (h of fed tokens next, d1..da) with their successors (d1..da, bonus) at p..p+a
            let (lg, xs) = m.mtp_forward(st, &fo.hidden[..(a + 1) * sh], &emitted, p);
            if o.adaptive {
                k = ctl.pick();
            }
            let td = Instant::now();
            drafts = draft_chain(m, st, &lg, &xs[a * sh..(a + 1) * sh], p + a, k);
            if k > 1 {
                ctl.mtp_step = KCtl::ema(ctl.mtp_step, td.elapsed().as_secs_f64() / (k - 1) as f64);
            }
        } else {
            let fo = m.forward(st, &[next], false, false);
            gs.forwards += 1;
            next = Model::argmax(&fo.logits);
            out.push(next);
            on_tok(next);
        }
    }
    gs.decode_s = t1.elapsed().as_secs_f64();
    gs.decode_uniq = m.stats.lock().uniq_experts - uniq0;
    gs.gen_tokens = out.len();
    (out, gs)
}
