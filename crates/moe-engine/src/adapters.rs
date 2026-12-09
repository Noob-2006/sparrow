//! Adapters between the milestone crates (kept in the integrator crate instead of editing them).
use anyhow::Result;
use moe_api::cuda::{DevPtr, Event, Stream};
use moe_api::*;
use moe_cache::trace::{TraceHeader, TraceRecorder};
use moe_cache::{ExtStats, GpuExpertCache, Predictor};
use moe_cpu::{HybridMoeLayer, HybridStats};
use parking_lot::Mutex;
use std::io::BufWriter;
use std::sync::Arc;
use std::time::Instant;

// ───────────────────────── shared VRAM expert cache ─────────────────────────

/// One `GpuExpertCache` shared by the hybrid MoE layer (get / fetch_now / mark_in_use / observe),
/// the predictive wrapper (prefetch) and the engine (stats, `hint_experts`).
#[derive(Clone)]
pub struct SharedCache(pub Arc<Mutex<GpuExpertCache>>);

impl SharedCache {
    pub fn new(c: GpuExpertCache) -> Self {
        Self(Arc::new(Mutex::new(c)))
    }
    pub fn ext_stats(&self) -> ExtStats {
        self.0.lock().ext_stats()
    }
}

impl ExpertCache for SharedCache {
    fn get(&mut self, id: ExpertId) -> Option<ResidentExpert> {
        self.0.lock().get(id)
    }
    fn prefetch(&mut self, hints: &[(ExpertId, f32)]) {
        self.0.lock().prefetch(hints)
    }
    fn fetch_now(&mut self, id: ExpertId, stream: &Stream) -> Result<ResidentExpert> {
        self.0.lock().fetch_now(id, stream)
    }
    fn mark_in_use(&mut self, ids: &[ExpertId], done: Arc<Event>) {
        self.0.lock().mark_in_use(ids, done)
    }
    fn observe(&mut self, layer: usize, routing: &Routing) {
        self.0.lock().observe(layer, routing)
    }
    fn stats(&self) -> CacheStats {
        self.0.lock().stats()
    }
}

// ───────────────────────── probes / statistics ─────────────────────────

#[derive(Debug, Clone, Default)]
pub struct MoeProbe {
    pub forwards: u64,
    /// host wall time inside MoeLayer::forward (s), split by decode-like (T<=4) and prefill calls
    pub moe_s_small: f64,
    pub moe_s_large: f64,
    pub predict_s: f64,
    pub hybrid: HybridStats,
    /// routed (token, expert) items and distinct experts per layer call, decode-like calls only
    pub small_calls: u64,
    /// grouped FP8 prefill MoE (`prefillmoe`)
    pub prefill: crate::prefillmoe::PrefillMoeStats,
    /// device-side dispatch (`devmoe`)
    pub dev: Option<crate::devmoe::DevStats>,
}

/// Step context set by the engine before each forward (tokens of the step, for traces / predictors).
#[derive(Default)]
pub struct StepCtx {
    pub tokens: Vec<u32>,
    pub new_step: bool,
}

/// Trace recorder + predictors, shared by the host MoE path and the device-dispatch service thread.
#[derive(Default)]
pub struct Hooks {
    pub predictor: Option<Box<dyn Predictor + Send>>,
    pub trace: Option<TraceRecorder<BufWriter<std::fs::File>>>,
}

pub enum MoeInner {
    Hybrid(HybridMoeLayer),
    Other(Box<dyn MoeLayer>),
}

/// `MoeLayer` wrapper: feeds the real routing to the M3 predictors (`RoutingObserver`), records the
/// routing trace, asks the predictors for hints and turns them into cache prefetches, then runs the
/// inner MoE layer (M2 hybrid or M1 naive).
pub struct PredictiveMoe {
    pub inner: MoeInner,
    pub cache: Option<SharedCache>,
    pub hooks: Arc<Mutex<Hooks>>,
    pub step: Arc<Mutex<StepCtx>>,
    pub probe: Arc<Mutex<MoeProbe>>,
    /// Skip predictors for calls with more tokens than this (prefill: routing of the chunk is a union).
    pub predict_max_tokens: usize,
    /// layers after which a deferred CPU result is flushed (deferral mode)
    pub flush_after: Vec<usize>,
    /// lean decode path, used when M1 passes a host copy of x (`forward_host`) and T is small
    pub fast: Option<crate::fastmoe::FastMoe>,
    /// grouped FP8 tensor-core path for big (prefill) calls
    pub prefill: Option<crate::prefillmoe::PrefillMoe>,
    /// device-side dispatch for decode calls (round 2e)
    pub dev: Option<crate::devmoe::DevMoe>,
    local: MoeProbe,
}

impl PredictiveMoe {
    pub fn new(inner: MoeInner, cache: Option<SharedCache>, step: Arc<Mutex<StepCtx>>, probe: Arc<Mutex<MoeProbe>>) -> Self {
        Self { inner, cache, hooks: Arc::new(Mutex::new(Hooks::default())), step, probe, predict_max_tokens: 16, flush_after: Vec::new(), fast: None, prefill: None, dev: None, local: MoeProbe::default() }
    }
    pub fn start_trace(&mut self, path: &str, cfg: &TextConfig) -> Result<()> {
        let h = TraceHeader { num_layers: cfg.num_hidden_layers as u32 + 1, num_experts: cfg.num_experts as u32, top_k: cfg.num_experts_per_tok as u32 };
        self.hooks.lock().trace = Some(TraceRecorder::create(path, h)?);
        Ok(())
    }
}

impl Drop for PredictiveMoe {
    fn drop(&mut self) {
        self.dev.take(); // drains the service thread
        if let Some(t) = &mut self.hooks.lock().trace {
            let _ = t.flush();
        }
    }
}

impl MoeLayer for PredictiveMoe {
    fn forward(&mut self, layer: usize, x: &Hidden, routing: &Routing, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        self.forward_impl(layer, x, None, routing, out_f32, stream)
    }
    fn forward_host(&mut self, layer: usize, x: &Hidden, x_host: Option<&[u16]>, routing: &Routing, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        self.forward_impl(layer, x, x_host, routing, out_f32, stream)
    }
    fn device_capable(&self, n_tokens: usize) -> bool {
        self.dev.as_ref().is_some_and(|d| n_tokens >= 1 && n_tokens <= d.max_t)
    }
    fn trim(&mut self) -> Result<usize> {
        match &mut self.prefill {
            Some(p) => p.release_stage(),
            None => Ok(0),
        }
    }
    fn device_dispatch(&mut self, layer: usize, x: &Hidden, topk: DevPtr, top_k: usize, shared: Option<&SharedExpertDev>, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        match &mut self.dev {
            Some(d) => d.dispatch(layer, x, topk, top_k, shared, out_f32, stream),
            None => anyhow::bail!("device dispatch not enabled"),
        }
    }
    fn device_submit(&mut self, layer: usize, x: &Hidden, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let n_tokens = x.n_tokens;
        let begin = if layer == 0 {
            let mut st = self.step.lock();
            st.new_step = false;
            Some(st.tokens.clone())
        } else {
            None
        };
        match &mut self.dev {
            Some(d) => d.submit(layer, x, out_f32, stream, begin)?,
            None => anyhow::bail!("device dispatch not enabled"),
        }
        let l = &mut self.local;
        l.forwards += 1;
        l.small_calls += (n_tokens <= 4) as u64;
        Ok(())
    }
    fn device_submit_host(&mut self, layer: usize, x: &Hidden) -> Result<bool> {
        if self.dev.is_none() || !split_submit_on() {
            return Ok(false);
        }
        let n_tokens = x.n_tokens;
        let begin = if layer == 0 {
            let mut st = self.step.lock();
            st.new_step = false;
            Some(st.tokens.clone())
        } else {
            None
        };
        self.dev.as_mut().unwrap().submit_host(layer, x, begin)?;
        let l = &mut self.local;
        l.forwards += 1;
        l.small_calls += (n_tokens <= 4) as u64;
        Ok(true)
    }
    fn device_submit_wait(&mut self, layer: usize, x: &Hidden, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        match &mut self.dev {
            Some(d) => d.submit_wait(layer, x, out_f32, stream),
            None => anyhow::bail!("device dispatch not enabled"),
        }
    }
    fn device_flush(&mut self) -> Result<()> {
        if let Some(d) = &self.dev {
            d.drain(true)?;
            self.local.dev = Some(d.stats());
            *self.probe.lock() = self.local.clone();
        }
        Ok(())
    }
}

impl PredictiveMoe {
    fn forward_impl(&mut self, layer: usize, x: &Hidden, x_host: Option<&[u16]>, routing: &Routing, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let t0 = Instant::now();
        if let Some(d) = &self.dev {
            // host path after device dispatches: their bookkeeping must come first
            d.drain(false)?;
        }
        let mut hooks = self.hooks.lock();
        if layer == 0 {
            // every pass over the layers (each prefill chunk, each decode/verify step) starts a step
            let mut st = self.step.lock();
            if let Some(p) = &mut hooks.predictor {
                p.begin_step(&st.tokens);
            }
            if let Some(tr) = &mut hooks.trace {
                tr.begin_step(&st.tokens)?;
            }
            st.new_step = false;
        }
        if let Some(tr) = &mut hooks.trace {
            tr.record(layer, routing)?;
        }
        if let Some(p) = &mut hooks.predictor {
            p.observe(layer, routing);
            if x.n_tokens <= self.predict_max_tokens {
                let tp = Instant::now();
                let hints = p.predict(layer, x, stream)?;
                if let Some(c) = &mut self.cache
                    && !hints.is_empty()
                {
                    c.prefetch(&hints);
                }
                self.local.predict_s += tp.elapsed().as_secs_f64();
            }
        }
        drop(hooks);
        let mut fast = match (&mut self.fast, x_host) {
            (Some(f), Some(xh)) if f.applies(x, x_host) => {
                f.forward(layer, x, xh, routing, out_f32, stream)?;
                true
            }
            _ => false,
        };
        if !fast
            && let Some(p) = &mut self.prefill
            && p.applies(x)
        {
            // (not combined with M2 deferral: the engine builds `prefill` only when deferral is off)
            p.forward(layer, x, routing, out_f32, stream)?;
            self.local.prefill = p.stats.clone();
            fast = true;
        }
        match &mut self.inner {
            _ if fast => {}
            MoeInner::Hybrid(h) => {
                h.forward(layer, x, routing, out_f32, stream)?;
                // deferral mode: the last main layer and the MTP layer must not leave a CPU result pending
                if self.flush_after.contains(&layer) {
                    h.flush_deferred(out_f32, stream)?;
                }
            }
            MoeInner::Other(m) => m.forward(layer, x, routing, out_f32, stream)?,
        }
        let dt = t0.elapsed().as_secs_f64();
        self.local.forwards += 1;
        if x.n_tokens <= 4 {
            self.local.moe_s_small += dt;
            self.local.small_calls += 1;
        } else {
            self.local.moe_s_large += dt;
        }
        if let MoeInner::Hybrid(h) = &self.inner {
            self.local.hybrid = match &self.fast {
                Some(f) => crate::fastmoe::add_stats(&h.stats, &f.stats),
                None => h.stats.clone(),
            };
        }
        // publish (cheap: a clone of a few counters per layer)
        *self.probe.lock() = self.local.clone();
        Ok(())
    }
}

// ───────────────────────── attention: split main / MTP + probe ─────────────────────────

#[derive(Debug, Clone, Default)]
pub struct AttnProbe {
    pub calls: u64,
    pub seconds: f64,
    pub kv: Option<moe_kv::KvStats>,
    pub mem: Option<moe_kv::MemReport>,
    pub mtp_mem: Option<moe_kv::MemReport>,
}

pub enum AttnImpl {
    Sparse(moe_kv::SparseAttention),
    Other(Box<dyn FullAttention>),
}
impl AttnImpl {
    fn a(&mut self) -> &mut dyn FullAttention {
        match self {
            AttnImpl::Sparse(s) => s,
            AttnImpl::Other(o) => o.as_mut(),
        }
    }
    fn len(&self, s: SeqId) -> usize {
        match self {
            AttnImpl::Sparse(x) => x.seq_len(s),
            AttnImpl::Other(o) => o.seq_len(s),
        }
    }
}

/// `FullAttention` used by the model.
///
/// M1 addresses the MTP attention layer as layer `num_hidden_layers` in a *separate* sequence, while M5's
/// `SparseAttention` keeps every registered layer in every sequence (`seq_len` = min over layers,
/// `truncate` fails if any layer is shorter). So the MTP layer gets its own `SparseAttention` instance
/// and this adapter routes by layer; each outer sequence owns one inner sequence per instance.
/// It also skips no-op truncates (M5 synchronizes the device even then) and records timing / M5 stats.
pub struct SplitAttention {
    pub main: AttnImpl,
    pub mtp: Option<AttnImpl>,
    pub mtp_layer: usize,
    seqs: std::collections::HashMap<SeqId, (SeqId, Option<SeqId>)>,
    next: SeqId,
    pub probe: Arc<Mutex<AttnProbe>>,
}

impl SplitAttention {
    pub fn new(main: AttnImpl, mtp: Option<AttnImpl>, mtp_layer: usize, probe: Arc<Mutex<AttnProbe>>) -> Self {
        Self { main, mtp, mtp_layer, seqs: Default::default(), next: 1, probe }
    }
    fn ids(&self, seq: SeqId) -> Result<(SeqId, Option<SeqId>)> {
        self.seqs.get(&seq).copied().ok_or_else(|| anyhow::anyhow!("unknown attention seq {seq}"))
    }
    /// M5 prefix KV: persist the sequence's full-attention KV of the main and the MTP instance to
    /// `<base>.main.kv` / `<base>.mtp.kv` (Sparse attention only). The engine's own linear-attention / conv
    /// states are not part of these files.
    pub fn persist_prefix(&mut self, seq: SeqId, base: &std::path::Path) -> Result<()> {
        let (m, q) = self.ids(seq)?;
        let AttnImpl::Sparse(s) = &mut self.main else { anyhow::bail!("persist_prefix needs sparse attention") };
        s.persist_prefix(m, &base.with_extension("main.kv"))?;
        if let (Some(AttnImpl::Sparse(mt)), Some(q)) = (&mut self.mtp, q) {
            mt.persist_prefix(q, &base.with_extension("mtp.kv"))?;
        }
        Ok(())
    }
    /// Load a prefix written by `persist_prefix` as a new outer sequence (the files must stay until it is freed).
    pub fn load_prefix(&mut self, base: &std::path::Path) -> Result<SeqId> {
        let AttnImpl::Sparse(s) = &mut self.main else { anyhow::bail!("load_prefix needs sparse attention") };
        let m = s.load_prefix(&base.with_extension("main.kv"))?;
        let q = match &mut self.mtp {
            Some(AttnImpl::Sparse(mt)) => {
                let p = base.with_extension("mtp.kv");
                Some(if p.exists() { mt.load_prefix(&p)? } else { mt.create_seq()? })
            }
            Some(o) => Some(o.a().create_seq()?),
            None => None,
        };
        let id = self.next;
        self.next += 1;
        self.seqs.insert(id, (m, q));
        Ok(id)
    }
    /// Engine prefix cache: persist the main-layer KV of outer sequence `a` and the MTP-layer KV of outer
    /// sequence `b` (the model keeps them in two outer sequences, see `Qwen4Model::attn_seqs`).
    pub fn persist_pair(&mut self, a: SeqId, b: Option<SeqId>, base: &std::path::Path) -> Result<()> {
        let (m, _) = self.ids(a)?;
        let AttnImpl::Sparse(s) = &mut self.main else { anyhow::bail!("persist needs sparse attention") };
        s.persist_prefix(m, &base.with_extension("main.kv"))?;
        let mp = base.with_extension("mtp.kv");
        match (b, &mut self.mtp) {
            (Some(b), Some(AttnImpl::Sparse(mt))) => {
                let (_, q) = self.seqs.get(&b).copied().ok_or_else(|| anyhow::anyhow!("unknown attention seq {b}"))?;
                mt.persist_prefix(q.unwrap(), &mp)?;
            }
            _ => {
                let _ = std::fs::remove_file(&mp);
            }
        }
        Ok(())
    }
    /// Load files written by `persist_pair` as two outer sequences: (main KV loaded, MTP KV loaded).
    /// `shared`: the complete prefix blocks are held in RAM once for every sequence loaded from these files
    /// (`SparseAttention::load_prefix_shared`).
    pub fn load_pair(&mut self, base: &std::path::Path, shared: bool) -> Result<(SeqId, Option<SeqId>)> {
        let AttnImpl::Sparse(s) = &mut self.main else { anyhow::bail!("load needs sparse attention") };
        let mp = base.with_extension("main.kv");
        let m = if shared { s.load_prefix_shared(&mp)? } else { s.load_prefix(&mp)? };
        let a = self.next;
        self.next += 1;
        let q0 = match &mut self.mtp {
            Some(mt) => Some(mt.a().create_seq()?),
            None => None,
        };
        self.seqs.insert(a, (m, q0));
        let b = match &mut self.mtp {
            Some(AttnImpl::Sparse(mt)) => {
                let p = base.with_extension("mtp.kv");
                let q = if !p.exists() {
                    mt.create_seq()?
                } else if shared {
                    mt.load_prefix_shared(&p)?
                } else {
                    mt.load_prefix(&p)?
                };
                let m0 = self.main.a().create_seq()?;
                let b = self.next;
                self.next += 1;
                self.seqs.insert(b, (m0, Some(q)));
                Some(b)
            }
            _ => None,
        };
        Ok((a, b))
    }
    /// Warm up the KV tiers of the main KV of `a` and the MTP KV of `b` (see `SparseAttention::warm_up`):
    /// NVMe-only blocks into free RAM slots, the most recent blocks of each layer into free VRAM slots.
    pub fn warm_up(&mut self, a: SeqId, b: Option<SeqId>, s: &Stream) -> Result<(moe_kv::WarmUpReport, Option<moe_kv::WarmUpReport>)> {
        let (m, _) = self.ids(a)?;
        let AttnImpl::Sparse(sp) = &mut self.main else { anyhow::bail!("warm_up needs sparse attention") };
        let nl = sp.layers().len().max(1);
        // half of the hot pool for the most recent blocks; promotion fills the rest from real selections.
        // Round 4: when the whole KV fits in the hot pool (1/64 + 16 blocks to spare for decode), take all of it (sparse selections are spread
        // over the full context, so "recent" blocks miss most of what decode reads; the rest came zero-copy over PCIe)
        let total = sp.seq_blocks(m);
        let hot = if total > 0 && total + total / 64 + 16 <= sp.opts.hot_blocks { usize::MAX } else { sp.opts.hot_blocks / 2 / nl };
        let r1 = sp.warm_up(m, hot, s)?;
        let r2 = match (b, &mut self.mtp) {
            (Some(b), Some(AttnImpl::Sparse(mt))) => {
                let (_, q) = self.seqs.get(&b).copied().ok_or_else(|| anyhow::anyhow!("unknown attention seq {b}"))?;
                let q = q.unwrap();
                let total = mt.seq_blocks(q);
                let hot = if total > 0 && total + total / 64 + 16 <= mt.opts.hot_blocks { usize::MAX } else { mt.opts.hot_blocks / 2 };
                Some(mt.warm_up(q, hot, s)?)
            }
            _ => None,
        };
        Ok((r1, r2))
    }
    /// NVMe-only blocks of the main KV of `a` and the MTP KV of `b`.
    pub fn cold_blocks(&self, a: SeqId, b: Option<SeqId>) -> usize {
        let mut n = 0;
        if let (Ok((m, _)), AttnImpl::Sparse(sp)) = (self.ids(a), &self.main) {
            n += sp.cold_blocks(m);
        }
        if let (Some(b), Some(AttnImpl::Sparse(mt))) = (b, &self.mtp)
            && let Some((_, Some(q))) = self.seqs.get(&b).copied()
        {
            n += mt.cold_blocks(q);
        }
        n
    }
    pub fn refresh(&self) {
        let mut p = self.probe.lock();
        if let AttnImpl::Sparse(s) = &self.main {
            p.kv = Some(s.stats.clone());
            p.mem = Some(s.memory_report());
        }
        if let Some(AttnImpl::Sparse(s)) = &self.mtp {
            p.mtp_mem = Some(s.memory_report());
        }
    }
}

impl FullAttention for SplitAttention {
    fn forward(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, stream: &Stream) -> Result<()> {
        let t = Instant::now();
        let (m, q) = self.ids(seq)?;
        match (&mut self.mtp, q) {
            (Some(mt), Some(q)) if layer == self.mtp_layer => mt.a().forward(q, layer, x, pos0, out, stream)?,
            _ => self.main.a().forward(m, layer, x, pos0, out, stream)?,
        }
        let mut p = self.probe.lock();
        p.calls += 1;
        p.seconds += t.elapsed().as_secs_f64();
        Ok(())
    }
    /// Several sequences, one layer (round 3 batched decode): one call into the main or MTP instance with the
    /// inner sequence ids (moe-kv selects for all, then synchronizes at most once per layer).
    fn forward_multi(&mut self, layer: usize, items: &[moe_api::AttnItem], stream: &Stream) -> Result<()> {
        let t = Instant::now();
        let mtp = self.mtp.is_some() && layer == self.mtp_layer;
        let mut inner = Vec::with_capacity(items.len());
        for it in items {
            let (m, q) = self.ids(it.seq)?;
            let s = if mtp { q.ok_or_else(|| anyhow::anyhow!("no MTP attention sequence for {}", it.seq))? } else { m };
            inner.push(moe_api::AttnItem { seq: s, x: it.x, pos0: it.pos0, out: it.out });
        }
        if mtp {
            self.mtp.as_mut().unwrap().a().forward_multi(layer, &inner, stream)?;
        } else {
            self.main.a().forward_multi(layer, &inner, stream)?;
        }
        let mut p = self.probe.lock();
        p.calls += items.len() as u64;
        p.seconds += t.elapsed().as_secs_f64();
        Ok(())
    }
    fn forward_mrope(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, rope_pos: &[[i64; 3]], out: DevPtr, stream: &Stream) -> Result<()> {
        let t = Instant::now();
        let (m, q) = self.ids(seq)?;
        match (&mut self.mtp, q) {
            (Some(mt), Some(q)) if layer == self.mtp_layer => mt.a().forward_mrope(q, layer, x, pos0, rope_pos, out, stream)?,
            _ => self.main.a().forward_mrope(m, layer, x, pos0, rope_pos, out, stream)?,
        }
        let mut p = self.probe.lock();
        p.calls += 1;
        p.seconds += t.elapsed().as_secs_f64();
        Ok(())
    }
    fn graph_prepare(&mut self, seq: SeqId, layer: usize, pos0: usize, t: usize, stream: &Stream) -> Result<Option<u64>> {
        let (m, q) = self.ids(seq)?;
        match (&mut self.mtp, q) {
            (Some(mt), Some(q)) if layer == self.mtp_layer => mt.a().graph_prepare(q, layer, pos0, t, stream),
            _ => self.main.a().graph_prepare(m, layer, pos0, t, stream),
        }
    }
    fn graph_enqueue(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, stream: &Stream) -> Result<()> {
        let (m, q) = self.ids(seq)?;
        match (&mut self.mtp, q) {
            (Some(mt), Some(q)) if layer == self.mtp_layer => mt.a().graph_enqueue(q, layer, x, pos0, out, stream),
            _ => self.main.a().graph_enqueue(m, layer, x, pos0, out, stream),
        }
    }
    fn graph_finish(&mut self, seq: SeqId, layer: usize, stream: &Stream) -> Result<()> {
        let t = Instant::now();
        let (m, q) = self.ids(seq)?;
        match (&mut self.mtp, q) {
            (Some(mt), Some(q)) if layer == self.mtp_layer => mt.a().graph_finish(q, layer, stream)?,
            _ => self.main.a().graph_finish(m, layer, stream)?,
        }
        let mut p = self.probe.lock();
        p.calls += 1;
        p.seconds += t.elapsed().as_secs_f64();
        Ok(())
    }
    fn create_seq(&mut self) -> Result<SeqId> {
        let m = self.main.a().create_seq()?;
        let q = match &mut self.mtp {
            Some(mt) => Some(mt.a().create_seq()?),
            None => None,
        };
        let id = self.next;
        self.next += 1;
        self.seqs.insert(id, (m, q));
        Ok(id)
    }
    fn free_seq(&mut self, seq: SeqId) {
        if let Some((m, q)) = self.seqs.remove(&seq) {
            self.main.a().free_seq(m);
            if let (Some(mt), Some(q)) = (&mut self.mtp, q) {
                mt.a().free_seq(q);
            }
        }
    }
    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        let (m, q) = self.ids(seq)?;
        let lm = self.main.len(m);
        if len < lm {
            self.main.a().truncate(m, len)?;
        }
        if let (Some(mt), Some(q)) = (&mut self.mtp, q) {
            if len < mt.len(q) {
                mt.a().truncate(q, len)?;
            }
        }
        Ok(())
    }
    fn seq_len(&self, seq: SeqId) -> usize {
        let Ok((m, q)) = self.ids(seq) else { return 0 };
        let a = self.main.len(m);
        let b = match (&self.mtp, q) {
            (Some(mt), Some(q)) => mt.len(q),
            _ => 0,
        };
        a.max(b)
    }
}

/// `FullAttention` handle given to the model while the engine keeps access to the `SplitAttention`
/// (prefix persistence, tier warm-up).
pub struct SharedAttn(pub Arc<Mutex<SplitAttention>>);

impl FullAttention for SharedAttn {
    fn forward(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, stream: &Stream) -> Result<()> {
        self.0.lock().forward(seq, layer, x, pos0, out, stream)
    }
    fn forward_mrope(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, rope_pos: &[[i64; 3]], out: DevPtr, stream: &Stream) -> Result<()> {
        self.0.lock().forward_mrope(seq, layer, x, pos0, rope_pos, out, stream)
    }
    fn forward_multi(&mut self, layer: usize, items: &[moe_api::AttnItem], stream: &Stream) -> Result<()> {
        self.0.lock().forward_multi(layer, items, stream)
    }
    fn graph_prepare(&mut self, seq: SeqId, layer: usize, pos0: usize, t: usize, stream: &Stream) -> Result<Option<u64>> {
        self.0.lock().graph_prepare(seq, layer, pos0, t, stream)
    }
    fn graph_enqueue(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, stream: &Stream) -> Result<()> {
        self.0.lock().graph_enqueue(seq, layer, x, pos0, out, stream)
    }
    fn graph_finish(&mut self, seq: SeqId, layer: usize, stream: &Stream) -> Result<()> {
        self.0.lock().graph_finish(seq, layer, stream)
    }
    fn create_seq(&mut self) -> Result<SeqId> {
        self.0.lock().create_seq()
    }
    fn free_seq(&mut self, seq: SeqId) {
        self.0.lock().free_seq(seq)
    }
    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        self.0.lock().truncate(seq, len)
    }
    fn seq_len(&self, seq: SeqId) -> usize {
        self.0.lock().seq_len(seq)
    }
}

// ───────────────────────── CPU backend: inline small jobs ─────────────────────────

/// `CpuExpertBackend` wrapper: small jobs (decode, T <= `max_inline_tokens`) are run on the *calling* thread
/// when the hybrid layer waits for them (lazy `Pending`), instead of hopping through M2's dispatcher thread.
/// That removes two sleeping-thread wake-ups (dispatcher recv + condvar notify back) per layer, which cost
/// more than the expert math itself at batch 1. The GPU kernels for resident experts are already enqueued
/// when the hybrid layer waits, so the CPU/GPU overlap is unchanged. Large jobs (prefill) still go through
/// the async dispatcher so they overlap the synchronous PCIe fetches.
pub struct InlineSmallCpu {
    pub inner: Arc<moe_cpu::CpuBackend>,
    pub max_inline_tokens: usize,
}

struct LazyJob {
    cpu: Arc<moe_cpu::CpuBackend>,
    job: CpuMoeJob,
}

impl Pending<Vec<f32>> for LazyJob {
    fn is_ready(&self) -> bool {
        false
    }
    fn wait(self: Box<Self>) -> Result<Vec<f32>> {
        let j = &self.job;
        self.cpu.run_blocking(j.layer, j.n_tokens, &j.x, &j.work)
    }
}

impl CpuExpertBackend for InlineSmallCpu {
    fn submit(&self, job: CpuMoeJob) -> Box<dyn Pending<Vec<f32>>> {
        if job.n_tokens <= self.max_inline_tokens {
            Box::new(LazyJob { cpu: self.inner.clone(), job })
        } else {
            self.inner.submit(job)
        }
    }
}

/// Round 6 (MOE_SPLIT_SUBMIT=0 disables): the CPU-miss wait kernel of a layer is enqueued by the model at the
/// start of the next layer's graph instead of right after the host hand-off.
fn split_submit_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("MOE_SPLIT_SUBMIT").is_ok_and(|v| v == "0"))
}
