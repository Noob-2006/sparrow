//! Expert predictors (M3): temporal history, MTP draft-token hints, and a weighted combiner.
//! The GPU cross-layer router predictor lives in `cross_layer.rs`.
//!
//! Hint semantics: `(ExpertId, value)` with value in 0..1 ~ estimated probability that the expert
//! is selected (top-k) when its layer runs next. Values are calibrated online from observed routing.
use anyhow::Result;
use moe_api::{ExpertId, ExpertPredictor, Hidden, Routing, Stream};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Local extension of the frozen `ExpertPredictor` (see NOTES.md "API change requests"):
/// predictors learn from the real routing and need the token ids of the current step.
pub trait RoutingObserver {
    /// Called once per forward step before layer 0 with the step's input tokens.
    fn begin_step(&mut self, _tokens: &[u32]) {}
    /// Real routing of `layer` for the current step.
    fn observe(&mut self, layer: usize, routing: &Routing);
}

/// A predictor usable inside `CombinedPredictor`.
pub trait Predictor: ExpertPredictor + RoutingObserver {}
impl<T: ExpertPredictor + RoutingObserver> Predictor for T {}

const EMA_ALPHA: f32 = 0.05;

fn overlap(a: &[u16], b: &[u16]) -> usize {
    a.iter().filter(|x| b.contains(x)).count()
}

/// Experts of the last token of a routing (the one the next step follows).
fn last_token_ids(r: &Routing) -> Vec<u16> {
    if r.n_tokens == 0 || r.top_k == 0 {
        return Vec::new();
    }
    r.token(r.n_tokens - 1).0.to_vec()
}

/// Layers visited after `layer` in execution order (wrapping into the next step).
fn next_layers(layer: usize, lookahead: usize, num_layers: usize) -> impl Iterator<Item = usize> {
    (1..=lookahead).map(move |d| (layer + d) % num_layers)
}

// ───────────────────────────── (c) temporal history ─────────────────────────────

/// Predicts that layer l of the next token reuses the experts layer l used for the previous token.
/// The per-layer reuse rate is measured online and used as the hint value.
pub struct TemporalPredictor {
    num_layers: usize,
    lookahead: usize,
    prev: Vec<Vec<u16>>,
    reuse: Vec<f32>,
    /// Round 3: when set, the rows of an observed routing belong to independent sequences (multi-sequence
    /// decode step), so the next step reuses the experts of ALL rows, not only of the last one.
    multi_seq: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl TemporalPredictor {
    pub fn new(num_layers: usize, lookahead: usize) -> Self {
        Self { num_layers, lookahead, prev: vec![Vec::new(); num_layers], reuse: vec![0.35; num_layers], multi_seq: None }
    }
    /// Round 3: share a flag that the engine sets during multi-sequence decode steps (see `multi_seq`).
    pub fn with_multi_seq_flag(mut self, flag: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Self {
        self.multi_seq = Some(flag);
        self
    }
    pub fn hints(&self, layer: usize) -> Vec<(ExpertId, f32)> {
        let mut out = Vec::new();
        for l in next_layers(layer, self.lookahead, self.num_layers) {
            for &e in &self.prev[l] {
                out.push((ExpertId::new(l, e as usize), self.reuse[l]));
            }
        }
        out
    }
    pub fn reuse_rate(&self, layer: usize) -> f32 {
        self.reuse[layer]
    }
}

impl RoutingObserver for TemporalPredictor {
    fn observe(&mut self, layer: usize, routing: &Routing) {
        if layer >= self.num_layers {
            return;
        }
        let multi = self.multi_seq.as_ref().is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed));
        let cur = if multi {
            let mut v: Vec<u16> = routing.ids.clone();
            v.sort_unstable();
            v.dedup();
            v
        } else {
            last_token_ids(routing)
        };
        if cur.is_empty() {
            return;
        }
        if !self.prev[layer].is_empty() {
            let r = overlap(&self.prev[layer], &cur) as f32 / cur.len() as f32;
            self.reuse[layer] += EMA_ALPHA * (r - self.reuse[layer]);
        }
        self.prev[layer] = cur;
    }
}

impl ExpertPredictor for TemporalPredictor {
    fn predict(&mut self, layer: usize, _x: &Hidden, _stream: &Stream) -> Result<Vec<(ExpertId, f32)>> {
        Ok(self.hints(layer))
    }
}

// ───────────────────────────── (b) MTP draft-token hints ─────────────────────────────

struct DraftState {
    num_layers: usize,
    lookahead: usize,
    max_tokens: usize,
    /// token id -> per-layer experts used the last time this token was processed.
    table: HashMap<u32, Vec<Vec<u16>>>,
    cur_tokens: Vec<u32>,
    drafts: Vec<(u32, f32)>,
    pushed: Vec<(ExpertId, f32)>,
    /// Calibrated P(expert used last time for token X is used again for X at the same layer).
    token_reuse: f32,
}

/// MTP / speculative-decoding hints. Cheap clonable handle (shared state): M6 keeps a clone and calls
/// `set_draft_tokens` after each MTP draft; the copy inside `CombinedPredictor` turns the drafts into
/// expert hints using a learned token -> experts affinity table (filled from observed routing), and
/// forwards any explicit hints pushed with `push_hints` (e.g. routing of the MTP block itself).
#[derive(Clone)]
pub struct DraftTokenPredictor(Arc<Mutex<DraftState>>);

impl DraftTokenPredictor {
    pub fn new(num_layers: usize, lookahead: usize, max_tokens: usize) -> Self {
        Self(Arc::new(Mutex::new(DraftState {
            num_layers,
            lookahead,
            max_tokens,
            table: HashMap::new(),
            cur_tokens: Vec::new(),
            drafts: Vec::new(),
            pushed: Vec::new(),
            token_reuse: 0.3,
        })))
    }
    fn st(&self) -> std::sync::MutexGuard<'_, DraftState> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
    /// Draft tokens (with draft probability) that the next step will process.
    pub fn set_draft_tokens(&self, drafts: &[(u32, f32)]) {
        self.st().drafts = drafts.to_vec();
    }
    /// Arbitrary hints (forwarded once, at the next `predict`).
    pub fn push_hints(&self, hints: &[(ExpertId, f32)]) {
        self.st().pushed.extend_from_slice(hints);
    }
    pub fn token_reuse(&self) -> f32 {
        self.st().token_reuse
    }
    pub fn known_tokens(&self) -> usize {
        self.st().table.len()
    }
    /// Hints for layers following `layer` (rolling window), from the current drafts + pushed hints.
    pub fn hints(&self, layer: usize) -> Vec<(ExpertId, f32)> {
        let mut s = self.st();
        let mut out = std::mem::take(&mut s.pushed);
        let layers: Vec<usize> = next_layers(layer, s.lookahead, s.num_layers).collect();
        for &(tok, conf) in &s.drafts {
            if let Some(per_layer) = s.table.get(&tok) {
                for &l in &layers {
                    for &e in &per_layer[l] {
                        out.push((ExpertId::new(l, e as usize), conf * s.token_reuse));
                    }
                }
            }
        }
        out
    }
    /// All-layer hints for the drafts, meant to be issued right after the MTP draft (end of step):
    /// every layer is then "behind" the cache clock, so the cache targets them at the next step.
    pub fn hints_for_next_step(&self, max_layer: usize) -> Vec<(ExpertId, f32)> {
        let s = self.st();
        let mut out = Vec::new();
        for &(tok, conf) in &s.drafts {
            if let Some(per_layer) = s.table.get(&tok) {
                for (l, ids) in per_layer.iter().enumerate().take(max_layer.min(s.num_layers)) {
                    for &e in ids {
                        out.push((ExpertId::new(l, e as usize), conf * s.token_reuse));
                    }
                }
            }
        }
        out
    }
}

impl RoutingObserver for DraftTokenPredictor {
    fn begin_step(&mut self, tokens: &[u32]) {
        // Drafts set at the end of step s are the tokens step s+1 verifies: they stay active (rolling
        // hints during this step) until M6 replaces them with the next `set_draft_tokens`.
        self.st().cur_tokens = tokens.to_vec();
    }
    fn observe(&mut self, layer: usize, routing: &Routing) {
        let mut s = self.st();
        if layer >= s.num_layers || routing.n_tokens != s.cur_tokens.len() {
            return;
        }
        let nl = s.num_layers;
        let max_tokens = s.max_tokens;
        for t in 0..routing.n_tokens {
            let tok = s.cur_tokens[t];
            let ids = routing.token(t).0.to_vec();
            if let Some(prev) = s.table.get(&tok).map(|p| p[layer].clone()) {
                if !prev.is_empty() {
                    let r = overlap(&prev, &ids) as f32 / ids.len().max(1) as f32;
                    s.token_reuse += EMA_ALPHA * (r - s.token_reuse);
                }
            }
            if !s.table.contains_key(&tok) && s.table.len() >= max_tokens {
                continue;
            }
            s.table.entry(tok).or_insert_with(|| vec![Vec::new(); nl])[layer] = ids;
        }
    }
}

impl ExpertPredictor for DraftTokenPredictor {
    fn predict(&mut self, layer: usize, _x: &Hidden, _stream: &Stream) -> Result<Vec<(ExpertId, f32)>> {
        Ok(self.hints(layer))
    }
}

// ───────────────────────────── combination ─────────────────────────────

/// Merge weighted hint lists: value = 1 - prod_i (1 - w_i * v_i), sorted descending, capped.
pub fn merge_hints(lists: &[(Vec<(ExpertId, f32)>, f32)], max_hints: usize) -> Vec<(ExpertId, f32)> {
    let mut miss: HashMap<ExpertId, f32> = HashMap::new();
    for (list, w) in lists {
        // within one source, take the max value per expert
        let mut best: HashMap<ExpertId, f32> = HashMap::new();
        for &(id, v) in list {
            let e = best.entry(id).or_insert(0.0);
            *e = e.max(v.clamp(0.0, 1.0));
        }
        for (id, v) in best {
            *miss.entry(id).or_insert(1.0) *= 1.0 - (w * v).clamp(0.0, 1.0);
        }
    }
    let mut out: Vec<(ExpertId, f32)> = miss.into_iter().map(|(id, m)| (id, 1.0 - m)).collect();
    out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out.truncate(max_hints);
    out
}

/// Weighted combination of several predictors (cross-layer router, MTP drafts, temporal history).
pub struct CombinedPredictor {
    parts: Vec<(Box<dyn Predictor + Send>, f32)>,
    pub max_hints: usize,
}

impl CombinedPredictor {
    pub fn new(max_hints: usize) -> Self {
        Self { parts: Vec::new(), max_hints }
    }
    pub fn with(mut self, p: impl Predictor + Send + 'static, weight: f32) -> Self {
        self.parts.push((Box::new(p), weight));
        self
    }
    pub fn len(&self) -> usize {
        self.parts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
}

impl RoutingObserver for CombinedPredictor {
    fn begin_step(&mut self, tokens: &[u32]) {
        for (p, _) in &mut self.parts {
            p.begin_step(tokens);
        }
    }
    fn observe(&mut self, layer: usize, routing: &Routing) {
        for (p, _) in &mut self.parts {
            p.observe(layer, routing);
        }
    }
}

impl ExpertPredictor for CombinedPredictor {
    fn predict(&mut self, layer: usize, x: &Hidden, stream: &Stream) -> Result<Vec<(ExpertId, f32)>> {
        let mut lists = Vec::with_capacity(self.parts.len());
        for (p, w) in &mut self.parts {
            lists.push((p.predict(layer, x, stream)?, *w));
        }
        Ok(merge_hints(&lists, self.max_hints))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn routing(ids: &[u16]) -> Routing {
        Routing { n_tokens: 1, top_k: ids.len(), ids: ids.to_vec(), weights: vec![1.0 / ids.len() as f32; ids.len()] }
    }

    #[test]
    fn temporal_predicts_previous_token_and_calibrates() {
        let mut p = TemporalPredictor::new(4, 2);
        for step in 0..200u16 {
            for l in 0..4 {
                // half of the experts repeat each step
                let ids = [1, 2, 3, 4, 10 + (step % 7) * 4, 11 + (step % 7) * 4, 12 + (step % 7) * 4, 13 + (step % 7) * 4];
                p.observe(l, &routing(&ids));
            }
        }
        let h = p.hints(3); // layers 0 and 1 of next step
        assert_eq!(h.len(), 16);
        assert!(h.iter().all(|(id, _)| id.layer <= 1));
        assert!((p.reuse_rate(0) - 0.5).abs() < 0.05, "reuse {}", p.reuse_rate(0));
    }

    #[test]
    fn draft_hints_from_token_affinity() {
        let mut p = DraftTokenPredictor::new(3, 3, 1000);
        // token 7 always routes to experts 70..78 at every layer (+ layer offset)
        for _ in 0..50 {
            p.begin_step(&[7]);
            for l in 0..3 {
                let ids: Vec<u16> = (0..8).map(|i| 70 + i + l as u16).collect();
                p.observe(l, &routing(&ids));
            }
        }
        assert!(p.token_reuse() > 0.8);
        let m6 = p.clone();
        m6.set_draft_tokens(&[(7, 0.9)]);
        m6.push_hints(&[(ExpertId::new(2, 200), 0.5)]);
        let h = p.hints(2); // next-step layers 0,1,2
        assert!(h.contains(&(ExpertId::new(2, 200), 0.5)));
        let layer1: Vec<_> = h.iter().filter(|(id, _)| id.layer == 1 && id.expert != 200).collect();
        assert_eq!(layer1.len(), 8);
        assert!(layer1.iter().all(|(id, v)| (71..79).contains(&id.expert) && *v > 0.7));
        assert_eq!(m6.hints_for_next_step(3).len(), 24);
        // pushed hints are forwarded only once
        assert!(!p.hints(2).contains(&(ExpertId::new(2, 200), 0.5)));
    }

    #[test]
    fn merge_is_noisy_or() {
        let a = ExpertId::new(1, 1);
        let b = ExpertId::new(1, 2);
        let m = merge_hints(&[(vec![(a, 0.5), (b, 0.2)], 1.0), (vec![(a, 0.5)], 1.0)], 10);
        assert_eq!(m[0].0, a);
        assert!((m[0].1 - 0.75).abs() < 1e-6);
        assert!((m[1].1 - 0.2).abs() < 1e-6);
    }
}
