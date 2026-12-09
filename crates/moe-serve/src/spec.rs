//! MTP speculative decoding over `CausalLm`.
//!
//! State between steps: the sequence holds n processed tokens, `pending` is the last sampled
//! (already emitted) token that has not been forwarded yet, and `hidden` is the main model's
//! final hidden state at position n-1 (the one whose logits produced `pending`).
//!
//! One speculative step with k drafts:
//! 1. draft: d1 ~ q1 = MTP(hidden, pending); d2 ~ q2 = MTP(h1, d1); ... (chain)
//! 2. verify: forward([pending, d1..dk], all_logits) -> target logits L0..Lk
//! 3. for i = 1..k: greedy: accept iff d_i == argmax p_i; sampling: accept with prob
//!    min(1, p_i(d_i)/q_i(d_i)), else emit a token from norm(max(0, p_i - q_i)) and stop.
//!    If all k are accepted, emit a bonus token from p_{k+1}.
//! 4. `truncate` the sequence to n + 1 + accepted; the new hidden is row `accepted` of the
//!    verify output; the last emitted token becomes the new `pending`.
//!
//! p_i and q_i are produced by the same `Sampler::distribution` (penalties, temperature,
//! top-k/p, min-p) with the token history extended by the preceding drafts, so the output is
//! distributed exactly as non-speculative sampling (greedy: token-identical).
use crate::sampler::{Dist, PenaltyState, Sampler, SamplingParams, verify_draft};
use anyhow::{Result, bail};
use moe_api::{CausalLm, ExpertId, ForwardOut, Hidden, MmInput, SeqId, TextConfig};
use std::collections::HashMap;
use std::time::Instant;

/// `CausalLm` plus an optional chained-MTP entry point.
///
/// The frozen `CausalLm::mtp_draft` returns only logits, but drafting k > 1 tokens needs the MTP
/// block's own output hidden state as the "previous hidden" of the next MTP step (DeepSeek/
/// Qwen-Next style recursive MTP). Implementors that can return it override `mtp_draft_chain`;
/// the default returns `None`, in which case the decoder either stops the chain at depth 1 or
/// re-uses the main hidden state (see `SpecConfig::reuse_hidden_for_chain`).
/// For the real model: `impl moe_serve::SpecLm for TheirLm {}` (or wrap it in `PlainLm`).
pub trait SpecLm: CausalLm {
    fn mtp_draft_chain(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(Vec<f32>, Option<Hidden>)> {
        Ok((self.mtp_draft(seq, hidden, next_token)?, None))
    }
    /// Greedy draft (ADDED, round 4): the argmax token of `mtp_draft_chain` (implementations may compute it on the
    /// device and skip the logits copy). Default: host argmax over `mtp_draft_chain`.
    fn mtp_draft_argmax(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(u32, Option<Hidden>)> {
        let (l, h) = self.mtp_draft_chain(seq, hidden, next_token)?;
        let mut b = 0;
        for (i, &x) in l.iter().enumerate() {
            if x > l[b] {
                b = i;
            }
        }
        Ok((b as u32, h))
    }
    /// Greedy draft with its confidence (ADDED, round 4): `mtp_draft_argmax` plus the draft distribution's top-1
    /// probability (NaN = not available: the caller then does not gate on confidence).
    fn mtp_draft_argmax_p(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(u32, Option<Hidden>, f32)> {
        let (t, h) = self.mtp_draft_argmax(seq, hidden, next_token)?;
        Ok((t, h, f32::NAN))
    }
    /// Round 3 (continuous batching): most rows one `forward_batch` call takes (sum over its items).
    /// Deepest rollback `truncate` supports right after a forward (speculation drafts at most this many tokens;
    /// e.g. the engine's linear-attention state ring - 1).
    fn max_rollback(&self) -> usize {
        3
    }
    /// A sequence fresh from `new_seq` may already hold a cached prefix (the engine's `--adopt-prefix`): its
    /// tokens. The caller then feeds only the rest of the prompt (from `forward` calls of any chunking).
    fn take_prefix(&mut self, _seq: SeqId) -> Option<Vec<u32>> {
        None
    }
    fn max_batch_rows(&self) -> usize {
        8
    }
    /// Round 3: one decode step over several sequences (item = sequence + tokens to append). The default runs
    /// the items one after the other through `forward` (correct, no speed-up); batching models override it.
    /// `logits`: false = the caller only needs the argmax of every row (greedy, no penalties).
    fn forward_batch(&mut self, items: &[(SeqId, &[u32])], logits: bool) -> Result<BatchStep> {
        let _ = logits;
        let mut out = BatchStep::default();
        let mut row = 0;
        for &(seq, toks) in items {
            let o = self.forward(seq, toks, true)?;
            out.rows.push((row, o.n_out));
            row += o.n_out;
            out.logits.extend_from_slice(&o.logits);
            // the next item's forward invalidates this hidden pointer
            out.hidden.push(None);
        }
        Ok(out)
    }
    /// Round 3b: most prompt tokens one `forward_prefill_multi` call takes (sum over its items); 0 = the model has
    /// no multi-sequence prefill (the scheduler then prefills one request at a time with `forward`).
    fn max_prefill_rows(&self) -> usize {
        0
    }
    /// Round 3b: prefill several sequences in one pass (item = sequence + prompt tokens to append; distinct
    /// sequences). Returns per item the `ForwardOut` of its last row (`n_out` = 1); unlike `forward`, each
    /// `last_hidden` is a per-sequence buffer valid until that sequence's next forward. Only called when
    /// `max_prefill_rows() > 0`.
    fn forward_prefill_multi(&mut self, items: &[(SeqId, &[u32])]) -> Result<Vec<ForwardOut>> {
        let _ = items;
        bail!("this model has no multi-sequence prefill")
    }
    /// Round 3: the MTP input hidden state of `seq`'s last position, valid until the sequence's next forward
    /// (a per-sequence buffer, unlike `ForwardOut::last_hidden`, which the next forward of ANY sequence may
    /// overwrite). None = not supported (the decoder then refreshes it with a plain step before drafting).
    fn seq_hidden(&self, seq: SeqId) -> Option<Hidden> {
        let _ = seq;
        None
    }
}

/// Result of `SpecLm::forward_batch`.
#[derive(Default)]
pub struct BatchStep {
    /// (first row, rows) per item
    pub rows: Vec<(usize, usize)>,
    /// f32 logits [rows, vocab]; may be empty when only argmaxes were requested and `argmax` is filled
    pub logits: Vec<f32>,
    /// argmax per row (optional; empty = take it from `logits`)
    pub argmax: Vec<u32>,
    /// per item: the hidden state of its last row (stays valid until that sequence's next forward), if known
    pub hidden: Vec<Option<Hidden>>,
}

/// Adapter giving any `CausalLm` the default (non-chained) `SpecLm` behaviour.
pub struct PlainLm<T: CausalLm>(pub T);

impl<T: CausalLm> CausalLm for PlainLm<T> {
    fn config(&self) -> &TextConfig {
        self.0.config()
    }
    fn new_seq(&mut self) -> Result<SeqId> {
        self.0.new_seq()
    }
    fn free_seq(&mut self, seq: SeqId) {
        self.0.free_seq(seq)
    }
    fn forward(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool) -> Result<ForwardOut> {
        self.0.forward(seq, tokens, all_logits)
    }
    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        self.0.truncate(seq, len)
    }
    fn seq_len(&self, seq: SeqId) -> usize {
        self.0.seq_len(seq)
    }
    fn mtp_draft(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<Vec<f32>> {
        self.0.mtp_draft(seq, hidden, next_token)
    }
    fn hint_experts(&mut self, hints: &[(ExpertId, f32)]) {
        self.0.hint_experts(hints)
    }
    fn forward_mm(&mut self, seq: SeqId, input: &MmInput<'_>, all_logits: bool) -> Result<ForwardOut> {
        self.0.forward_mm(seq, input, all_logits)
    }
}
impl<T: CausalLm> SpecLm for PlainLm<T> {}

/// Turns draft tokens (with their draft probabilities) into expert prefetch hints for
/// `CausalLm::hint_experts`. The engine cannot see routing through the frozen API, so the
/// mapping is pluggable (e.g. a token -> experts table learned from M3's routing traces).
pub trait DraftHinter: Send {
    /// `drafts[i]` = (token, q_i(token)); depth i+1 ahead of the pending token.
    fn hints(&mut self, drafts: &[(u32, f32)]) -> Vec<(ExpertId, f32)>;
}

/// Static token -> [(expert, p)] table (e.g. exported from routing traces). Hint probability =
/// draft probability x table probability, max-merged over drafts.
#[derive(Default)]
pub struct TokenExpertTable {
    pub map: HashMap<u32, Vec<(ExpertId, f32)>>,
    pub min_prob: f32,
}

impl TokenExpertTable {
    /// JSON: {"<token id>": [[layer, expert, prob], ...], ...}
    pub fn from_json(s: &str) -> Result<Self> {
        let raw: HashMap<String, Vec<(usize, usize, f32)>> = serde_json::from_str(s)?;
        let mut map = HashMap::new();
        for (k, v) in raw {
            map.insert(k.parse::<u32>()?, v.into_iter().map(|(l, e, p)| (ExpertId::new(l, e), p)).collect());
        }
        Ok(Self { map, min_prob: 0.05 })
    }
}

impl DraftHinter for TokenExpertTable {
    fn hints(&mut self, drafts: &[(u32, f32)]) -> Vec<(ExpertId, f32)> {
        let mut best: HashMap<ExpertId, f32> = HashMap::new();
        for &(t, q) in drafts {
            if let Some(list) = self.map.get(&t) {
                for &(id, p) in list {
                    let v = q * p;
                    if v >= self.min_prob {
                        let e = best.entry(id).or_insert(0.0);
                        *e = e.max(v);
                    }
                }
            }
        }
        let mut v: Vec<_> = best.into_iter().collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        v
    }
}

#[derive(Debug, Clone)]
pub struct SpecConfig {
    pub enabled: bool,
    /// 1..=3
    pub max_k: usize,
    pub adaptive: bool,
    /// Without chain support from the model: false = never draft deeper than 1;
    /// true = re-use the main hidden state for deeper drafts (cheap, low acceptance).
    pub reuse_hidden_for_chain: bool,
    /// Cost of one MTP call relative to one decode forward (adaptive-k cost model).
    pub draft_cost: f32,
    /// Extra verify cost per drafted token relative to one decode forward.
    pub verify_token_cost: f32,
    /// Round 4: greedy speculation decides per draft from its confidence (`ConfGate`) when the model reports it
    /// (default off: `MOE_CONF_GATE=1`; at 256K a draft costs ~1.9 ms and gating only breaks even).
    pub conf_gate: bool,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self { enabled: true, max_k: 3, adaptive: true, reuse_hidden_for_chain: false, draft_cost: 0.08, verify_token_cost: 0.03, conf_gate: std::env::var("MOE_CONF_GATE").is_ok_and(|v| v == "1") }
    }
}

/// Round 4: confidence-gated greedy speculation. A draft's top-1 probability p predicts its acceptance well
/// (measured at 256K: p < 0.3 -> 17 %, p >= 0.95 -> 98 %). With a calibration acc_d(p) (per depth, online EMA per
/// p bin), the chain probability P (all drafts so far accepted), the verify cost per extra row b, the draft cost D
/// and the current rate r (tokens/s):
/// * draft d joins the verify only if P * acc_d(p) >= b * r (its expected tokens pay for its verify row);
/// * another draft is made only if P * acc_d(p) >= (D + b) * r (the next one, as likely as this one, would pay
///   for its draft and its row).
/// Simulated on recorded 256K traces: +7 % tokens/s over the best fixed k.
#[derive(Debug, Clone)]
pub struct ConfGate {
    cal: [[f64; 7]; 3],
    rate: f64,
}

impl Default for ConfGate {
    fn default() -> Self {
        let d1 = [0.17, 0.38, 0.51, 0.67, 0.81, 0.88, 0.98];
        let d2 = [0.17, 0.21, 0.44, 0.70, 0.72, 0.75, 0.89];
        Self { cal: [d1, d2, d2], rate: 0.0 }
    }
}

impl ConfGate {
    const BINS: [f32; 6] = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95];
    fn bin(p: f32) -> usize {
        Self::BINS.iter().take_while(|&&b| p >= b).count()
    }
    /// Calibrated acceptance of a depth-`d` draft with top-1 probability `p`.
    pub fn acc(&self, d: usize, p: f32) -> f64 {
        self.cal[d.min(2)][Self::bin(p)]
    }
    /// Current rate estimate (tokens/s; 0 until measured).
    pub fn rate(&self) -> f64 {
        self.rate
    }
    /// A step emitted `tokens` in `dt` seconds (drafts + verify).
    pub fn note_step(&mut self, tokens: usize, dt: f64) {
        if dt <= 0.0 {
            return;
        }
        let r = tokens as f64 / dt;
        self.rate = if self.rate > 0.0 { 0.95 * self.rate + 0.05 * r } else { r };
    }
    /// Draft `d` (probability `p`) was verified: `hit` = accepted.
    pub fn observe(&mut self, d: usize, p: f32, hit: bool) {
        let c = &mut self.cal[d.min(2)][Self::bin(p)];
        *c = 0.98 * *c + 0.02 * if hit { 1.0 } else { 0.0 };
    }
    /// New chain probability if a depth-`d` draft (probability `p`) joins the verify after chain probability
    /// `chain`; None = leave it out. `b`: verify cost per extra row (s).
    pub fn include(&self, d: usize, chain: f64, p: f32, b: f64) -> Option<f64> {
        let a = self.acc(d, p);
        if self.rate <= 0.0 || chain * a >= b * self.rate { Some(chain * a) } else { None }
    }
    /// Whether to draft one more token after an included depth-`d` draft (probability `p`) left chain probability
    /// `chain`. `t_draft`: one draft (s).
    pub fn more(&self, d: usize, chain: f64, p: f32, t_draft: f64, b: f64) -> bool {
        self.rate <= 0.0 || chain * self.acc(d + 1, p) >= (t_draft + b) * self.rate
    }
}

fn trace_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("MOE_SPEC_TRACE").is_some())
}

/// Picks k from per-depth conditional acceptance rates (EMA) to maximise
/// expected tokens per step / relative step cost.
#[derive(Debug, Clone)]
pub struct AdaptiveK {
    pub alpha: [f32; 3],
    pub ema: f32,
    /// round 4: measured costs (s). EMA of one draft call; decayed least-squares sums [w, x, y, xx, xy] of the
    /// verify-cost model t(T) = a + b (T - 1) over every step of length T (T = 1: plain step).
    t_draft: f64,
    fit: [f64; 5],
    seen: [bool; 4],
    long_run: [(u64, u64); 3],
    steps: u64,
    /// consecutive plain (k = 0) steps
    zero_run: u32,
    /// round 7: per step length, EMA of the raw step time and its sample count (winsorization reference)
    raw: [(f64, u32); 4],
}

impl Default for AdaptiveK {
    fn default() -> Self {
        Self { alpha: [0.7, 0.6, 0.5], ema: 0.1, t_draft: 0.0, fit: [0.0; 5], seen: [false; 4], long_run: [(0, 0); 3], steps: 0, zero_run: 0, raw: [(0.0, 0); 4] }
    }
}

impl AdaptiveK {
    /// Measured mode is used once this many verifies are in the model.
    const MEASURED_MIN: f64 = 6.0;
    /// plain steps in a row before k = 1 is tried again
    const ZERO_RUN_PROBE: u32 = 8;

    /// One draft call took `dt` seconds.
    pub fn note_draft(&mut self, dt: f64) {
        if trace_on() && self.steps < 40 {
            eprintln!("[spec] step {} draft {:.2} ms (t_draft {:.2} ms)", self.steps, dt * 1e3, self.t_draft * 1e3);
        }
        self.t_draft = if self.t_draft > 0.0 { 0.9 * self.t_draft + 0.1 * dt } else { dt };
    }

    /// A step that forwarded `t` tokens (1 = plain step) took `dt` seconds. The first step of each length (CUDA
    /// graph capture, cold) is skipped; later ones are winsorized against the model.
    pub fn note_verify(&mut self, t: usize, dt: f64) {
        if trace_on() && self.steps < 40 {
            let (a, b) = self.verify_model();
            eprintln!("[spec] step {} verify T={t} {:.2} ms (model a {:.2} b {:.2} ms, n {:.1})", self.steps, dt * 1e3, a * 1e3, b * 1e3, self.fit[0]);
        }
        let i = t.clamp(1, 4) - 1;
        if !self.seen[i] {
            self.seen[i] = true;
            return;
        }
        let x = i as f64;
        // winsorize against this length's own recent raw times, not the model: a model fitted on cold T = 3-4
        // steps only can extrapolate T = 1 to ~0 ms, and clamping real samples to it locked the fit there
        let (e, n) = self.raw[i];
        self.raw[i] = (if n == 0 { dt } else { 0.8 * e + 0.2 * dt }, n + 1);
        let dt = if n >= 3 { dt.clamp(0.7 * e, 1.3 * e) } else { dt };
        for v in self.fit.iter_mut() {
            *v *= 0.97;
        }
        self.fit[0] += 1.0;
        self.fit[1] += x;
        self.fit[2] += dt;
        self.fit[3] += x * x;
        self.fit[4] += x * dt;
    }

    /// Measured costs: (draft s, verify intercept a s, verify slope b s per extra row); None while unmeasured.
    pub fn costs(&self) -> Option<(f64, f64, f64)> {
        if self.fit[0] < Self::MEASURED_MIN || self.t_draft <= 0.0 {
            return None;
        }
        let (a, b) = self.verify_model();
        Some((self.t_draft, a, b))
    }

    fn verify_model(&self) -> (f64, f64) {
        let [w, x, y, xx, xy] = self.fit;
        if w <= 0.0 {
            return (0.02, 0.005);
        }
        let den = w * xx - x * x;
        let b = if den > 1e-6 * w * w { (w * xy - x * y) / den } else { f64::NAN };
        let (a, b) = if b.is_finite() { ((y - b * x) / w, b) } else { let a = (y / w) / (1.0 + 0.25 * x / w); (a, 0.25 * a) };
        // a plain step costs at least half the cheapest measured step length (the fit can extrapolate T = 1 to ~0
        // from a few longer steps)
        let floor = self.raw.iter().filter(|r| r.1 > 0).map(|r| 0.5 * r.0).fold(f64::INFINITY, f64::min);
        let a = a.max(if floor.is_finite() { floor.max(1e-4) } else { 1e-4 });
        (a, b.clamp(0.05 * a, 0.4 * a))
    }

    /// k (0 = plain step) maximising expected tokens per second from the measured costs, or None while too few
    /// steps are measured.
    fn choose_measured(&self, max_k: usize) -> Option<usize> {
        if self.fit[0] < Self::MEASURED_MIN || self.t_draft <= 0.0 {
            return None;
        }
        // round 7: re-measure k = 1 after a run of plain steps. After a long prefill the first verifies run on a
        // cold expert cache (T = 3-4 at 30-50 ms vs ~20 ms warm), the fit gets a steep slope, k = 0 wins, and plain
        // steps (T = 1) cannot correct the slope: 256K requests stayed at k = 0 for most of 512 tokens.
        if self.zero_run >= Self::ZERO_RUN_PROBE {
            return Some(1);
        }
        // explore a deeper depth now and then so a k that starts paying is found again
        if max_k > 1 && self.steps % 64 == 63 {
            return Some(2 + ((self.steps / 64) as usize % (max_k - 1)));
        }
        let (a, b) = self.verify_model();
        let mut best = (0usize, 1.0 / a);
        let (mut expected, mut prod) = (1.0, 1.0);
        for k in 1..=max_k {
            prod *= self.alpha[k - 1] as f64;
            expected += prod;
            let rate = expected / (k as f64 * self.t_draft + a + b * k as f64);
            if rate > best.1 * 1.001 {
                best = (k, rate);
            }
        }
        Some(best.0)
    }

    /// k for the next step; 0 (plain step) only in measured mode.
    pub fn choose(&self, cfg: &SpecConfig, max_k: usize) -> usize {
        let max_k = max_k.min(cfg.max_k).clamp(1, 3);
        if !cfg.adaptive {
            return max_k;
        }
        if let Some(k) = self.choose_measured(max_k) {
            return k;
        }
        let mut best = (1usize, 0f32);
        let mut expected = 1.0f32;
        let mut prod = 1.0f32;
        for k in 1..=max_k {
            prod *= self.alpha[k - 1];
            expected += prod;
            let cost = 1.0 + k as f32 * (cfg.draft_cost + cfg.verify_token_cost);
            let score = expected / cost;
            if score > best.1 + 1e-6 {
                best = (k, score);
            }
        }
        best.0
    }
    /// `drafted` drafts were verified, the first `accepted` of them accepted.
    pub fn update(&mut self, drafted: usize, accepted: usize) {
        self.steps += 1;
        self.zero_run = if drafted == 0 { self.zero_run + 1 } else { 0 };
        let measured = self.fit[0] >= Self::MEASURED_MIN;
        // measured mode: slow EMA (misses are barely autocorrelated) and depths not drafted relax toward their
        // long-run acceptance, so a short run of misses does not park the controller at a small k
        let ema = if measured { 0.03 } else { self.ema };
        for d in drafted.min(3)..3 {
            let (n, h) = self.long_run[d];
            let mean = if n >= 8 { h as f32 / n as f32 } else { [0.7, 0.6, 0.5][d] };
            self.alpha[d] += 0.1 * (mean - self.alpha[d]);
        }
        for d in 0..drafted.min(3) {
            let hit = d < accepted;
            self.long_run[d].0 += 1;
            self.long_run[d].1 += hit as u64;
            self.alpha[d] = (1.0 - ema) * self.alpha[d] + ema * if hit { 1.0 } else { 0.0 };
            if !hit {
                break; // deeper depths were not evaluated conditionally
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    pub steps: u64,
    pub spec_steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub drafted_at: [u64; 3],
    pub accepted_at: [u64; 3],
    pub forwards: u64,
    pub mtp_calls: u64,
    pub emitted: u64,
}

impl SpecStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 { 0.0 } else { self.accepted as f64 / self.drafted as f64 }
    }
    pub fn tokens_per_forward(&self) -> f64 {
        if self.forwards == 0 { 0.0 } else { self.emitted as f64 / self.forwards as f64 }
    }
    pub fn add(&mut self, o: &SpecStats) {
        self.steps += o.steps;
        self.spec_steps += o.spec_steps;
        self.drafted += o.drafted;
        self.accepted += o.accepted;
        for i in 0..3 {
            self.drafted_at[i] += o.drafted_at[i];
            self.accepted_at[i] += o.accepted_at[i];
        }
        self.forwards += o.forwards;
        self.mtp_calls += o.mtp_calls;
        self.emitted += o.emitted;
    }
}

/// One generation (one sequence) driven step by step.
pub struct Generation {
    pub seq: SeqId,
    pub sampler: Sampler,
    pub cfg: SpecConfig,
    pub kctl: AdaptiveK,
    pub gate: ConfGate,
    /// false once the model reported no draft confidence
    gate_ok: bool,
    pub stats: SpecStats,
    pen: PenaltyState,
    pending: u32,
    hidden: Hidden,
    vocab: usize,
    /// number of tokens in the sequence (processed)
    n: usize,
    hinter: Option<Box<dyn DraftHinter>>,
    pub max_seq_len: usize,
    /// MRoPE delta of a multimodal prompt (`get_rope_index`): every later token at cache index i has
    /// rotary position i + rope_delta on all three axes. 0 for text-only prompts.
    pub rope_delta: i64,
    /// `hidden` is still valid (false after a batched step or another sequence's forward)
    hidden_fresh: bool,
}

fn hidden_row(h: &Hidden, row: usize) -> Hidden {
    // bf16 rows
    Hidden { ptr: h.ptr.offset(row * h.dim * 2), n_tokens: 1, dim: h.dim }
}

impl Generation {
    /// Prefill `prompt` and sample the first token. Returns (generation, first token).
    pub fn start(
        lm: &mut dyn SpecLm,
        prompt: &[u32],
        params: SamplingParams,
        cfg: SpecConfig,
        hinter: Option<Box<dyn DraftHinter>>,
    ) -> Result<(Self, u32)> {
        Self::start_with(lm, prompt, params, cfg, hinter, 0, |lm, seq| lm.forward(seq, prompt, false))
    }

    /// Multimodal prefill: `input.tokens` is the expanded prompt (placeholder runs included), `input.embeds`
    /// the vision embeddings, `input.rope_pos` the `get_rope_index` positions and `rope_delta` its delta.
    /// Later steps keep passing explicit positions (cache index + delta) through `forward_mm`.
    pub fn start_mm(
        lm: &mut dyn SpecLm,
        input: &MmInput<'_>,
        rope_delta: i64,
        params: SamplingParams,
        cfg: SpecConfig,
        hinter: Option<Box<dyn DraftHinter>>,
    ) -> Result<(Self, u32)> {
        Self::start_with(lm, input.tokens, params, cfg, hinter, rope_delta, |lm, seq| lm.forward_mm(seq, input, false))
    }

    fn start_with(
        lm: &mut dyn SpecLm,
        prompt: &[u32],
        params: SamplingParams,
        cfg: SpecConfig,
        hinter: Option<Box<dyn DraftHinter>>,
        rope_delta: i64,
        prefill: impl FnOnce(&mut dyn SpecLm, SeqId) -> Result<ForwardOut>,
    ) -> Result<(Self, u32)> {
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        if cfg.enabled && !(1..=3).contains(&cfg.max_k) {
            bail!("speculation max_k must be 1..=3");
        }
        let seq = lm.new_seq()?;
        let res = (|| {
            let out = prefill(&mut *lm, seq)?;
            let vocab = out.logits.len() / out.n_out.max(1);
            let pen = PenaltyState::new(&params, prompt);
            let mut sampler = Sampler::new(params);
            let last = &out.logits[(out.n_out - 1) * vocab..];
            let t = sampler.sample(last, &pen);
            let hidden = hidden_row(&out.last_hidden, out.n_out - 1);
            Ok::<_, anyhow::Error>((sampler, pen, t, hidden, vocab))
        })();
        let (sampler, mut pen, t, hidden, vocab) = match res {
            Ok(v) => v,
            Err(e) => {
                lm.free_seq(seq);
                return Err(e);
            }
        };
        pen.push(t);
        let max_seq_len = lm.config().max_position_embeddings;
        let mut stats = SpecStats { forwards: 1, emitted: 1, ..Default::default() };
        stats.steps = 0;
        Ok((
            Self { seq, sampler, cfg, kctl: AdaptiveK::default(), gate: ConfGate::default(), gate_ok: true, stats, pen, pending: t, hidden, vocab, n: prompt.len(), hinter, max_seq_len, rope_delta, hidden_fresh: true },
            t,
        ))
    }

    /// Build a generation on a sequence whose prompt (`prompt`, already appended) was run by the caller, e.g.
    /// prefilled in chunks interleaved with other sequences' decode steps; `last` = the forward of the last
    /// prompt chunk (its last row's logits produce the first token). Returns (generation, first token).
    pub fn from_prefilled(lm: &mut dyn SpecLm, seq: SeqId, prompt: &[u32], last: &ForwardOut, params: SamplingParams, cfg: SpecConfig, hinter: Option<Box<dyn DraftHinter>>) -> Result<(Self, u32)> {
        if cfg.enabled && !(1..=3).contains(&cfg.max_k) {
            bail!("speculation max_k must be 1..=3");
        }
        let vocab = last.logits.len() / last.n_out.max(1);
        let mut pen = PenaltyState::new(&params, prompt);
        let mut sampler = Sampler::new(params);
        let t = sampler.sample(&last.logits[(last.n_out - 1) * vocab..], &pen);
        pen.push(t);
        let hidden = hidden_row(&last.last_hidden, last.n_out - 1);
        let max_seq_len = lm.config().max_position_embeddings;
        let stats = SpecStats { forwards: 1, emitted: 1, ..Default::default() };
        Ok((Self { seq, sampler, cfg, kctl: AdaptiveK::default(), gate: ConfGate::default(), gate_ok: true, stats, pen, pending: t, hidden, vocab, n: prompt.len(), hinter, max_seq_len, rope_delta: 0, hidden_fresh: true }, t))
    }

    /// The last emitted token, not forwarded yet (the input of the next step).
    pub fn pending(&self) -> u32 {
        self.pending
    }

    /// Another sequence's forward may have overwritten the memory `hidden` points to.
    pub fn invalidate_hidden(&mut self) {
        self.hidden_fresh = false;
    }

    /// Would `step(budget)` speculate?
    pub fn wants_spec(&self, budget: usize) -> bool {
        let room = self.max_seq_len.saturating_sub(self.n + 1);
        self.cfg.enabled && budget.saturating_sub(1).min(room).min(3) > 0
    }

    /// The greedy token is the plain argmax of the logits (no penalties): a batched step may skip the logits.
    pub fn argmax_only(&self) -> bool {
        self.sampler.params.argmax_only()
    }

    /// Finish a plain (non-speculative) step whose forward of `pending()` ran inside a batched step: sample from
    /// the row's logits (or take its argmax when `argmax_only`). Returns the new token.
    pub fn apply_batch_row(&mut self, logits: Option<&[f32]>, argmax: Option<u32>, hidden: Option<Hidden>) -> Result<u32> {
        let t = match (logits, argmax) {
            (_, Some(a)) if self.argmax_only() => a,
            (Some(l), _) => {
                if l.len() != self.vocab {
                    bail!("batched step returned {} logits, vocab is {}", l.len(), self.vocab);
                }
                self.sampler.sample(l, &self.pen)
            }
            _ => bail!("batched step returned neither logits nor an argmax for a sampled sequence"),
        };
        self.stats.steps += 1;
        self.stats.forwards += 1;
        self.n += 1;
        self.pen.push(t);
        self.pending = t;
        match hidden {
            Some(h) => {
                self.hidden = h;
                self.hidden_fresh = true;
            }
            None => self.hidden_fresh = false,
        }
        self.stats.emitted += 1;
        Ok(t)
    }

    pub fn finish(self, lm: &mut dyn SpecLm) -> SpecStats {
        lm.free_seq(self.seq);
        self.stats
    }

    /// Generate the next 1..=k+1 tokens. `budget` caps how many tokens the caller still wants
    /// (limits k so we do not draft past max_tokens).
    pub fn step(&mut self, lm: &mut dyn SpecLm, budget: usize) -> Result<Vec<u32>> {
        self.stats.steps += 1;
        let room = self.max_seq_len.saturating_sub(self.n + 1);
        let max_k = budget.saturating_sub(1).min(room).min(3).min(lm.max_rollback());
        if !self.cfg.enabled || max_k == 0 {
            return self.plain_step(lm);
        }
        if !self.hidden_fresh {
            match lm.seq_hidden(self.seq) {
                Some(h) => {
                    self.hidden = h;
                    self.hidden_fresh = true;
                }
                // refresh the hidden state with a plain step, speculate from the next one
                None => return self.plain_step(lm),
            }
        }
        let gated = self.cfg.conf_gate && self.gate_ok && self.fast_greedy() && self.kctl.costs().is_some();
        let k = if gated { max_k.min(self.cfg.max_k) } else { self.kctl.choose(&self.cfg, max_k) };
        if k == 0 {
            self.kctl.update(0, 0);
            return self.plain_step(lm);
        }
        if self.fast_greedy() {
            return self.spec_step_argmax(lm, k, gated);
        }
        self.spec_step(lm, k)
    }

    /// Greedy without penalties on a text sequence: drafts and verify take device-side argmaxes (4 bytes per row
    /// instead of the logits and a host distribution per row).
    fn fast_greedy(&self) -> bool {
        self.sampler.params.argmax_only() && self.rope_delta == 0
    }

    /// `spec_step` for `fast_greedy` generations (same tokens: greedy acceptance of the longest matching prefix).
    fn spec_step_argmax(&mut self, lm: &mut dyn SpecLm, k: usize, gated: bool) -> Result<Vec<u32>> {
        let mut drafts: Vec<u32> = Vec::with_capacity(k);
        let mut probs: Vec<f32> = Vec::with_capacity(k);
        let mut h = self.hidden;
        let mut tok = self.pending;
        let t0 = Instant::now();
        let (t_draft, _, b) = self.kctl.costs().unwrap_or((0.0, 0.0, 0.0));
        let mut chain = 1.0f64;
        let mut ncalls = 0usize;
        for d in 0..k {
            let (dt, nh, p) = if gated { lm.mtp_draft_argmax_p(self.seq, &h, tok)? } else { let (x, y) = lm.mtp_draft_argmax(self.seq, &h, tok)?; (x, y, f32::NAN) };
            self.stats.mtp_calls += 1;
            ncalls += 1;
            if gated && p.is_nan() {
                self.gate_ok = false;
            }
            let gate_now = gated && !p.is_nan();
            if gate_now {
                match self.gate.include(d, chain, p, b) {
                    Some(c) => chain = c,
                    None => break, // this draft would not pay for its verify row
                }
            }
            drafts.push(dt);
            probs.push(p);
            tok = dt;
            match nh {
                Some(x) => h = x,
                None if self.cfg.reuse_hidden_for_chain => {}
                None => break,
            }
            if gate_now && !self.gate.more(d, chain, p, t_draft, b) {
                break;
            }
        }
        let k = drafts.len();
        if ncalls > 0 {
            self.kctl.note_draft(t0.elapsed().as_secs_f64() / ncalls as f64);
        }
        if let Some(hinter) = self.hinter.as_mut() {
            let dq: Vec<(u32, f32)> = drafts.iter().map(|&d| (d, 1.0)).collect(); // greedy: q(d) = 1
            let hints = hinter.hints(&dq);
            if !hints.is_empty() {
                lm.hint_experts(&hints);
            }
        }
        let mut input = Vec::with_capacity(k + 1);
        input.push(self.pending);
        input.extend_from_slice(&drafts);
        let t1 = Instant::now();
        let (am, hid) = lm.forward_argmax(self.seq, &input)?;
        self.stats.forwards += 1;
        if am.len() != k + 1 {
            bail!("verify forward returned {} argmax rows (expected {})", am.len(), k + 1);
        }
        let mut accepted = 0;
        while accepted < k && am[accepted] == drafts[accepted] {
            accepted += 1;
        }
        let emitted: Vec<u32> = am[..=accepted].to_vec();
        let keep = self.n + 1 + accepted;
        if accepted < k {
            lm.truncate(self.seq, keep)?;
        }
        self.kctl.note_verify(k + 1, t1.elapsed().as_secs_f64());
        for (d, &p) in probs.iter().enumerate().take(accepted + 1) {
            if !p.is_nan() {
                self.gate.observe(d, p, d < accepted);
            }
        }
        self.gate.note_step(emitted.len(), t0.elapsed().as_secs_f64());
        for &t in &emitted {
            self.pen.push(t);
        }
        self.n = keep;
        self.hidden = hidden_row(&hid, accepted);
        self.hidden_fresh = true;
        self.pending = *emitted.last().unwrap();
        self.kctl.update(k, accepted);
        self.stats.spec_steps += 1;
        self.stats.drafted += k as u64;
        self.stats.accepted += accepted as u64;
        for d in 0..k {
            self.stats.drafted_at[d] += 1;
            if d < accepted {
                self.stats.accepted_at[d] += 1;
            }
        }
        self.stats.emitted += emitted.len() as u64;
        Ok(emitted)
    }

    /// Main-model forward of `tokens` at cache index `self.n` (explicit MRoPE positions after a multimodal prompt).
    fn forward(&self, lm: &mut dyn SpecLm, tokens: &[u32], all_logits: bool) -> Result<ForwardOut> {
        if self.rope_delta == 0 {
            return lm.forward(self.seq, tokens, all_logits);
        }
        let pos: Vec<[i64; 3]> = (0..tokens.len()).map(|i| [(self.n + i) as i64 + self.rope_delta; 3]).collect();
        lm.forward_mm(self.seq, &MmInput { tokens, embeds: vec![], rope_pos: Some(&pos) }, all_logits)
    }

    fn plain_step(&mut self, lm: &mut dyn SpecLm) -> Result<Vec<u32>> {
        let t0 = Instant::now();
        if self.fast_greedy() {
            let (am, hid) = lm.forward_argmax(self.seq, &[self.pending])?;
            self.kctl.note_verify(1, t0.elapsed().as_secs_f64());
            self.stats.forwards += 1;
            self.n += 1;
            let t = *am.first().ok_or_else(|| anyhow::anyhow!("plain step returned no argmax row"))?;
            self.pen.push(t);
            self.pending = t;
            self.hidden = hidden_row(&hid, 0);
            self.hidden_fresh = true;
            self.stats.emitted += 1;
            return Ok(vec![t]);
        }
        let out = self.forward(lm, &[self.pending], false)?;
        self.kctl.note_verify(1, t0.elapsed().as_secs_f64());
        self.stats.forwards += 1;
        self.n += 1;
        let t = self.sampler.sample(&out.logits[..self.vocab], &self.pen);
        self.pen.push(t);
        self.pending = t;
        self.hidden = hidden_row(&out.last_hidden, 0);
        self.hidden_fresh = true;
        self.stats.emitted += 1;
        Ok(vec![t])
    }

    fn spec_step(&mut self, lm: &mut dyn SpecLm, k: usize) -> Result<Vec<u32>> {
        let greedy = self.sampler.params.is_greedy();
        // 1. draft chain
        let mut drafts: Vec<u32> = Vec::with_capacity(k);
        let mut qs: Vec<Dist> = Vec::with_capacity(k);
        let mut h = self.hidden;
        let mut tok = self.pending;
        let td0 = Instant::now();
        for i in 0..k {
            let (ql, nh) = lm.mtp_draft_chain(self.seq, &h, tok)?;
            self.stats.mtp_calls += 1;
            if ql.len() != self.vocab {
                bail!("mtp_draft returned {} logits, vocab is {}", ql.len(), self.vocab);
            }
            let q = self.sampler.distribution(&ql, &self.pen);
            let d = if greedy { q.argmax() } else { q.sample(&mut self.sampler.rng) };
            self.pen.push(d);
            drafts.push(d);
            qs.push(q);
            tok = d;
            match nh {
                Some(x) => h = x,
                None if self.cfg.reuse_hidden_for_chain => {}
                None => {
                    let _ = i;
                    break;
                }
            }
        }
        for &d in drafts.iter().rev() {
            self.pen.pop(d);
        }
        let k = drafts.len();
        if k > 0 {
            self.kctl.note_draft(td0.elapsed().as_secs_f64() / k as f64);
        }
        if let Some(hinter) = self.hinter.as_mut() {
            let dq: Vec<(u32, f32)> = drafts.iter().zip(&qs).map(|(&d, q)| (d, q.prob(d))).collect();
            let hints = hinter.hints(&dq);
            if !hints.is_empty() {
                lm.hint_experts(&hints);
            }
        }
        // 2. verify
        let mut input = Vec::with_capacity(k + 1);
        input.push(self.pending);
        input.extend_from_slice(&drafts);
        let tv0 = Instant::now();
        let out = self.forward(lm, &input, true)?;
        self.stats.forwards += 1;
        if out.n_out != k + 1 || out.logits.len() != (k + 1) * self.vocab {
            bail!("verify forward returned n_out={} (expected {})", out.n_out, k + 1);
        }
        let row = |i: usize| &out.logits[i * self.vocab..(i + 1) * self.vocab];
        // 3. accept / reject
        let mut emitted = Vec::with_capacity(k + 1);
        let mut accepted = 0;
        for i in 0..k {
            let p = self.sampler.distribution(row(i), &self.pen);
            let (t, ok) = if greedy {
                let t = p.argmax();
                (t, t == drafts[i])
            } else {
                verify_draft(&p, &qs[i], drafts[i], &mut self.sampler.rng)
            };
            self.pen.push(t);
            emitted.push(t);
            if ok {
                accepted += 1;
            } else {
                break;
            }
        }
        if accepted == k {
            let p = self.sampler.distribution(row(k), &self.pen);
            let t = if greedy { p.argmax() } else { p.sample(&mut self.sampler.rng) };
            self.pen.push(t);
            emitted.push(t);
        }
        // 4. rollback
        let keep = self.n + 1 + accepted;
        if accepted < k {
            lm.truncate(self.seq, keep)?;
        }
        self.kctl.note_verify(k + 1, tv0.elapsed().as_secs_f64());
        self.n = keep;
        self.hidden = hidden_row(&out.last_hidden, accepted);
        self.hidden_fresh = true;
        self.pending = *emitted.last().unwrap();
        self.kctl.update(k, accepted);
        self.stats.spec_steps += 1;
        self.stats.drafted += k as u64;
        self.stats.accepted += accepted as u64;
        for d in 0..k {
            self.stats.drafted_at[d] += 1;
            if d < accepted {
                self.stats.accepted_at[d] += 1;
            }
        }
        self.stats.emitted += emitted.len() as u64;
        Ok(emitted)
    }
}

/// Convenience: generate up to `max_new` tokens (stops after any of `stop_ids`).
pub fn generate(
    lm: &mut dyn SpecLm,
    prompt: &[u32],
    params: SamplingParams,
    cfg: SpecConfig,
    max_new: usize,
    stop_ids: &[u32],
) -> Result<(Vec<u32>, SpecStats)> {
    let (mut g, t) = Generation::start(lm, prompt, params, cfg, None)?;
    let mut out = vec![t];
    while out.len() < max_new && !stop_ids.contains(out.last().unwrap()) {
        let toks = g.step(lm, max_new - out.len())?;
        for t in toks {
            out.push(t);
            if stop_ids.contains(&t) || out.len() >= max_new {
                break;
            }
        }
    }
    let st = g.finish(lm);
    Ok((out, st))
}
