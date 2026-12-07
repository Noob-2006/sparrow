//! Offline cache simulator: replays a routing trace against the *same* residency policy code the GPU
//! cache uses (policy.rs: decayed LFU, admission, protection, pins) plus a model of the PCIe link
//! (single FIFO-ish DMA queue, demand pre-empts queued prefetches but not the chunk in flight) and
//! of GPU/CPU compute time, and reports hit rate, PCIe bytes and estimated decode tok/s.
use crate::policy::{DecayLfu, PosClock, SlotTable, POS_LAYER_BITS};
use crate::predictor::{merge_hints, DraftTokenPredictor, RoutingObserver, TemporalPredictor};
use crate::trace::{Rng, Trace};
use moe_api::ExpertId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissPolicy {
    /// Every miss is fetched over PCIe and computed on the GPU (blocking).
    GpuFetch,
    /// Misses run on the CPU concurrently with the GPU (M2 hybrid); missed experts are queued as
    /// low-priority background loads so hot experts still migrate into VRAM.
    CpuCompute,
}

#[derive(Debug, Clone)]
pub struct SimConfig {
    pub capacity_slots: usize,
    pub expert_bytes: usize,
    /// Pinned H2D bandwidth (GB/s = 1e9 B/s).
    pub pcie_gbps: f64,
    /// Non-routed-expert GPU time per token (attention, DeltaNet, shared experts, lm_head ...).
    pub gpu_dense_ms_per_token: f64,
    /// GPU time per routed expert per token (FP8 GEMV, bandwidth bound).
    pub gpu_expert_us: f64,
    /// CPU expert throughput (GB/s of expert weights) and per-layer hybrid overhead.
    pub cpu_gbps: f64,
    pub cpu_layer_overhead_us: f64,
    pub miss_policy: MissPolicy,
    pub lfu_decay: f64,
    pub prefetch_admission: bool,
    pub prefetch_weight: f64,
    pub min_prefetch_prob: f32,
    pub distance_decay: f32,
    pub queue_cap: usize,
    /// Predictors: temporal history, oracle-with-accuracy stand-in for the cross-layer router,
    /// MTP draft tokens with acceptance rate.
    pub use_temporal: bool,
    pub oracle_accuracy: Option<f64>,
    pub mtp_accuracy: Option<f64>,
    pub lookahead: usize,
    pub max_hints: usize,
    /// Static hot set (pinned) taken from the first `hot_warm_steps` steps of the trace.
    pub hot_slots: usize,
    pub hot_warm_steps: usize,
    /// Steps excluded from the statistics (cache warm-up).
    pub warmup_steps: usize,
    pub seed: u64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            capacity_slots: 2860,
            expert_bytes: 3_146_496,
            pcie_gbps: 13.0,
            gpu_dense_ms_per_token: 9.2,
            gpu_expert_us: 12.6,
            cpu_gbps: 45.0,
            cpu_layer_overhead_us: 30.0,
            miss_policy: MissPolicy::GpuFetch,
            lfu_decay: 0.995,
            prefetch_admission: true,
            prefetch_weight: 1.0,
            min_prefetch_prob: 0.05,
            distance_decay: 0.7,
            queue_cap: 256,
            use_temporal: false,
            oracle_accuracy: None,
            mtp_accuracy: None,
            lookahead: 2,
            max_hints: 32,
            hot_slots: 0,
            hot_warm_steps: 0,
            warmup_steps: 0,
            seed: 7,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SimResult {
    pub tokens: u64,
    pub accesses: u64,
    pub hits: u64,
    /// Hits whose prefetch had not finished yet (GPU waited for the remainder).
    pub late_hits: u64,
    pub misses: u64,
    pub demand_bytes: u64,
    pub prefetch_bytes: u64,
    pub prefetch_issued: u64,
    pub prefetch_useful: u64,
    pub evictions: u64,
    pub time_ms: f64,
    pub stall_ms: f64,
}

impl SimResult {
    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / self.accesses.max(1) as f64
    }
    pub fn tok_s(&self) -> f64 {
        self.tokens as f64 / (self.time_ms / 1000.0).max(1e-12)
    }
    pub fn pcie_mb_per_token(&self) -> f64 {
        (self.demand_bytes + self.prefetch_bytes) as f64 / 1e6 / self.tokens.max(1) as f64
    }
    pub fn prefetch_precision(&self) -> f64 {
        self.prefetch_useful as f64 / self.prefetch_issued.max(1) as f64
    }
}

#[derive(Default, Clone, Copy)]
struct SimSlot {
    arrival_ms: f64,
}

#[derive(Clone, Copy)]
struct Job {
    id: ExpertId,
    prob: f32,
    target: u64,
}

struct Sim<'a> {
    cfg: &'a SimConfig,
    nl: usize,
    table: SlotTable<SimSlot>,
    lfu: DecayLfu,
    clock: PosClock,
    queue: Vec<Job>,
    link_free_ms: f64,
    chunk_ms: f64,
    res: SimResult,
    counting: bool,
}

impl Sim<'_> {
    fn layer_distance(&self, target: u64) -> u64 {
        let now = self.clock.now();
        let d = target.saturating_sub(now);
        let rem = (target % POS_LAYER_BITS) as i64 - (now % POS_LAYER_BITS) as i64;
        ((d / POS_LAYER_BITS) as i64 * self.nl as i64 + rem).max(0) as u64
    }
    fn priority(&self, j: &Job) -> f32 {
        j.prob * self.cfg.distance_decay.powi(self.layer_distance(j.target).max(1) as i32 - 1)
    }
    fn alloc(&mut self, admit: Option<f64>, t_ms: f64) -> Option<usize> {
        if let Some(i) = self.table.pop_free() {
            return Some(i);
        }
        let now = self.clock.now();
        let i = self.table.victim(&self.lfu, now, admit, |s| s.payload.arrival_ms <= t_ms)?;
        self.table.evict(i);
        if self.counting {
            self.res.evictions += 1;
        }
        Some(i)
    }
    fn enqueue(&mut self, hints: &[(ExpertId, f32)]) {
        let now = self.clock.now();
        for &(id, p) in hints {
            if p < self.cfg.min_prefetch_prob || id.layer as usize >= self.nl {
                continue;
            }
            let target = self.clock.target(id.layer as usize);
            if target <= now {
                continue;
            }
            if let Some(i) = self.table.lookup(id) {
                let s = &mut self.table.slots[i];
                s.protect_until = s.protect_until.max(target);
                continue;
            }
            if let Some(j) = self.queue.iter_mut().find(|j| j.id == id) {
                j.prob = j.prob.max(p);
                j.target = j.target.min(target);
                continue;
            }
            self.queue.push(Job { id, prob: p, target });
        }
        self.queue.retain(|j| j.target > now);
        while self.queue.len() > self.cfg.queue_cap {
            let (mut wi, mut wp) = (0, f32::INFINITY);
            for (i, j) in self.queue.iter().enumerate() {
                let p = self.priority(j);
                if p < wp {
                    wp = p;
                    wi = i;
                }
            }
            self.queue.swap_remove(wi);
        }
    }
    /// Let the link work through queued prefetches until time `t`.
    fn advance_link(&mut self, t: f64) {
        while self.link_free_ms < t {
            let now = self.clock.now();
            self.queue.retain(|j| j.target > now);
            let mut best: Option<(f32, usize)> = None;
            for (i, j) in self.queue.iter().enumerate() {
                let p = self.priority(j);
                if best.is_none_or(|(bp, _)| p > bp) {
                    best = Some((p, i));
                }
            }
            let Some((_, bi)) = best else {
                self.link_free_ms = t;
                return;
            };
            let job = self.queue.swap_remove(bi);
            if self.table.lookup(job.id).is_some() {
                continue;
            }
            let admit = self
                .cfg
                .prefetch_admission
                .then(|| self.lfu.key(job.id) + self.lfu.key_of_amount(job.prob as f64 * self.cfg.prefetch_weight));
            let start = self.link_free_ms;
            let Some(i) = self.alloc(admit, start) else { continue };
            self.table.assign(i, job.id);
            let finish = start + self.chunk_ms;
            let s = &mut self.table.slots[i];
            s.payload.arrival_ms = finish;
            s.protect_until = job.target;
            s.prefetched_unused = true;
            self.link_free_ms = finish;
            if self.counting {
                self.res.prefetch_issued += 1;
                self.res.prefetch_bytes += self.cfg.expert_bytes as u64;
            }
        }
    }
}

pub fn simulate(trace: &Trace, cfg: &SimConfig) -> SimResult {
    let nl = trace.header.num_layers as usize;
    let ne = trace.header.num_experts as usize;
    let mut sim = Sim {
        cfg,
        nl,
        table: SlotTable::new(cfg.capacity_slots.max(1)),
        lfu: DecayLfu::new(nl, ne, cfg.lfu_decay),
        clock: PosClock::default(),
        queue: Vec::new(),
        link_free_ms: 0.0,
        chunk_ms: cfg.expert_bytes as f64 / (cfg.pcie_gbps * 1e9) * 1e3,
        res: SimResult::default(),
        counting: false,
    };
    // static hot set
    if cfg.hot_slots > 0 {
        let hot = crate::trace::hot_set_from_trace(trace, cfg.hot_warm_steps.max(1), cfg.hot_slots.min(cfg.capacity_slots - 1));
        for id in hot {
            let i = sim.table.pop_free().unwrap();
            sim.table.assign(i, id);
            sim.table.slots[i].pinned = true;
        }
    }
    let mut temporal = TemporalPredictor::new(nl, cfg.lookahead);
    let mut draft = DraftTokenPredictor::new(nl, cfg.lookahead, 1 << 20);
    let mut rng = Rng::new(cfg.seed);
    let dense_ms = cfg.gpu_dense_ms_per_token / nl as f64;
    let gpu_e_ms = cfg.gpu_expert_us / 1e3;
    let cpu_e_ms = cfg.expert_bytes as f64 / (cfg.cpu_gbps * 1e9) * 1e3;
    let mut t = 0.0f64;
    let mut t_start = 0.0f64;
    let n_steps = trace.steps.len();
    for (si, step) in trace.steps.iter().enumerate() {
        if si == cfg.warmup_steps {
            sim.counting = true;
            t_start = t;
        }
        draft.begin_step(&step.tokens);
        let n_tok = step.layers.first().map(|l| l.1.n_tokens).unwrap_or(0) as u64;
        for (li, (layer, routing)) in step.layers.iter().enumerate() {
            let layer = *layer;
            t += dense_ms * n_tok.max(1) as f64;
            sim.advance_link(t);
            // MoE of this layer
            sim.clock.advance(layer);
            sim.lfu.set_tick(sim.clock.token);
            let now = sim.clock.now();
            let mut ids: Vec<u16> = routing.ids.clone();
            ids.sort_unstable();
            ids.dedup();
            let mut ready = t;
            let mut n_hit = 0usize;
            let mut misses: Vec<ExpertId> = Vec::new();
            for &e in &ids {
                let id = ExpertId::new(layer, e as usize);
                if let Some(i) = sim.table.lookup(id) {
                    let s = &mut sim.table.slots[i];
                    s.protect_until = s.protect_until.max(now);
                    let late = s.payload.arrival_ms > t;
                    ready = ready.max(s.payload.arrival_ms);
                    if sim.counting {
                        sim.res.hits += 1;
                        sim.res.late_hits += late as u64;
                        if s.prefetched_unused {
                            sim.res.prefetch_useful += 1;
                        }
                    }
                    s.prefetched_unused = false;
                    n_hit += 1;
                } else {
                    misses.push(id);
                }
            }
            if sim.counting {
                sim.res.accesses += ids.len() as u64;
                sim.res.misses += misses.len() as u64;
            }
            let t_before = t;
            match cfg.miss_policy {
                MissPolicy::GpuFetch => {
                    // demand transfers go right after the chunk in flight
                    for &id in &misses {
                        let start = sim.link_free_ms.max(t);
                        let finish = start + sim.chunk_ms;
                        sim.link_free_ms = finish;
                        ready = ready.max(finish);
                        if sim.counting {
                            sim.res.demand_bytes += cfg.expert_bytes as u64;
                        }
                        if let Some(i) = sim.alloc(None, start) {
                            sim.table.assign(i, id);
                            let s = &mut sim.table.slots[i];
                            s.payload.arrival_ms = finish;
                            s.protect_until = now;
                        }
                    }
                    t = ready + ids.len() as f64 * gpu_e_ms * n_tok.max(1) as f64;
                }
                MissPolicy::CpuCompute => {
                    let gpu_done = ready + n_hit as f64 * gpu_e_ms * n_tok.max(1) as f64;
                    let cpu_done = if misses.is_empty() {
                        t
                    } else {
                        t + cfg.cpu_layer_overhead_us / 1e3 + misses.len() as f64 * cpu_e_ms
                    };
                    t = gpu_done.max(cpu_done);
                    // background fill of missed experts (next use of this layer)
                    let fill: Vec<(ExpertId, f32)> = misses.iter().map(|&id| (id, 0.5)).collect();
                    sim.enqueue(&fill);
                }
            }
            if sim.counting {
                let ideal = ids.len() as f64 * gpu_e_ms * n_tok.max(1) as f64;
                sim.res.stall_ms += (t - t_before - ideal).max(0.0);
            }
            // LFU / predictors learn
            for &e in &routing.ids {
                sim.lfu.touch(ExpertId::new(layer, e as usize), 1.0);
            }
            temporal.observe(layer, routing);
            draft.observe(layer, routing);
            // hints for upcoming layers
            let mut lists: Vec<(Vec<(ExpertId, f32)>, f32)> = Vec::new();
            if cfg.use_temporal {
                lists.push((temporal.hints(layer), 1.0));
            }
            if let Some(acc) = cfg.oracle_accuracy {
                let mut h = Vec::new();
                for d in 1..=cfg.lookahead {
                    let (s2, l2) = if li + d < step.layers.len() { (si, li + d) } else { (si + 1, li + d - step.layers.len()) };
                    if s2 >= n_steps || l2 >= trace.steps[s2].layers.len() {
                        continue;
                    }
                    let (tl, tr) = &trace.steps[s2].layers[l2];
                    let conf = (acc as f32) * 0.85f32.powi(d as i32 - 1);
                    for &e in tr.token(tr.n_tokens - 1).0 {
                        let e = if rng.f64() < acc { e as usize } else { rng.below(ne) };
                        h.push((ExpertId::new(*tl, e), conf));
                    }
                }
                lists.push((h, 1.0));
            }
            if cfg.mtp_accuracy.is_some() {
                lists.push((draft.hints(layer), 1.0));
            }
            if !lists.is_empty() {
                let h = merge_hints(&lists, cfg.max_hints);
                sim.enqueue(&h);
            }
        }
        // MTP draft for the next step's token
        if let Some(acc) = cfg.mtp_accuracy {
            if si + 1 < n_steps {
                let nt = trace.steps[si + 1].tokens.first().copied().unwrap_or(0);
                let tok = if rng.f64() < acc { nt } else { rng.below(4000) as u32 };
                draft.set_draft_tokens(&[(tok, acc as f32)]);
                // right after the draft (cache clock at the last layer) hint the first layers of the next step
                let h = draft.hints_for_next_step(cfg.lookahead);
                sim.enqueue(&h);
            }
        }
        if sim.counting {
            sim.res.tokens += n_tok.max(1);
        }
    }
    sim.res.time_ms = t - t_start;
    sim.res
}

/// Upper bound tok/s with every expert resident (pure GPU compute model).
pub fn ideal_tok_s(cfg: &SimConfig, num_layers: usize, top_k: usize) -> f64 {
    1000.0 / (cfg.gpu_dense_ms_per_token + (num_layers * top_k) as f64 * cfg.gpu_expert_us / 1e3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{synth_trace, SynthParams};

    #[test]
    fn bigger_cache_and_prefetch_help() {
        let tr = synth_trace(&SynthParams { tokens: 300, ..Default::default() });
        let base = SimConfig { warmup_steps: 50, ..Default::default() };
        let small = simulate(&tr, &SimConfig { capacity_slots: 1000, ..base.clone() });
        let big = simulate(&tr, &SimConfig { capacity_slots: 4000, ..base.clone() });
        assert!(big.hit_rate() > small.hit_rate());
        assert!(big.tok_s() > small.tok_s());
        let all = simulate(&tr, &SimConfig { capacity_slots: 41 * 256, ..base.clone() });
        // everything fits: only compulsory (first-touch) misses, no evictions
        assert_eq!(all.evictions, 0);
        assert!(all.hit_rate() > 0.9, "{}", all.hit_rate());
        let pf = simulate(&tr, &SimConfig { capacity_slots: 1000, oracle_accuracy: Some(0.9), ..base.clone() });
        assert!(pf.hit_rate() > small.hit_rate(), "{} vs {}", pf.hit_rate(), small.hit_rate());
        let cpu = simulate(&tr, &SimConfig { capacity_slots: 1000, miss_policy: MissPolicy::CpuCompute, ..base });
        assert!(cpu.tok_s() > 0.0);
    }
}
