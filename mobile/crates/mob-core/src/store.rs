//! Flash-backed routed-expert store.
//!
//! * `Mmap` mode: every expert is a zero-copy slice of the memory-mapped GGUF (unconstrained host runs).
//! * `Cached` mode: experts are read from flash with positioned reads into a RAM cache bounded by a byte budget.
//!   Eviction is LFU with exponential decay (score = Σ decay^(now - t_use)); entries in use are never evicted.
//!   An async prefetch queue (IO worker threads) is fed by router predictions (cross-layer) and MTP drafts;
//!   demand misses jump the queue (they are read by the calling thread).
use crate::backend::{HostBytes, WeightRef};
use crate::flash::Flash;
use crate::mem::{MemAccount, MemCat};
use crate::trace::Trace;
use mob_gguf::{GgufModel, QType, TensorInfo};
use parking_lot::{Condvar, Mutex};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub type ExpertKey = (u16, u16); // (layer, expert)

/// gate/up/down of one expert.
#[derive(Clone)]
pub struct ExpertW {
    pub gate: WeightRef,
    pub up: WeightRef,
    pub down: WeightRef,
    pub bytes: usize,
}

#[derive(Clone)]
struct LayerTensors {
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
    inter: usize,
    hidden: usize,
}

impl LayerTensors {
    fn per_expert(&self, t: &TensorInfo) -> u64 {
        t.nbytes / t.dims[2]
    }
    fn expert_bytes(&self) -> usize {
        (self.per_expert(&self.gate) + self.per_expert(&self.up) + self.per_expert(&self.down)) as usize
    }
}

enum Slot {
    Loading,
    Ready(Arc<ExpertW>),
}

struct Entry {
    slot: Slot,
    score: f64,
    last_tick: u64,
    prefetched: bool,
    used_since_load: bool,
    /// loaded by a speculative (predicted) request rather than a demand one
    spec: bool,
}

#[derive(Default)]
pub struct StoreStats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub prefetch_issued: AtomicU64,
    pub prefetch_useful: AtomicU64,
    pub prefetch_wasted: AtomicU64,
    pub evictions: AtomicU64,
    pub late_prefetch: AtomicU64,
    /// demand wait time (ns)
    pub stall_ns: AtomicU64,
    /// speculative (predicted) requests: queued, read from flash, read bytes, evicted-unused bytes
    pub spec_issued: AtomicU64,
    pub spec_reads: AtomicU64,
    pub spec_read_bytes: AtomicU64,
    pub spec_wasted: AtomicU64,
    pub spec_wasted_bytes: AtomicU64,
    /// speculative requests dropped before any I/O: router disagreed at that layer / layer already passed
    pub spec_cancelled: AtomicU64,
    pub spec_stale: AtomicU64,
    /// demand reads (selected experts not resident): count and bytes
    pub demand_reads: AtomicU64,
    pub demand_read_bytes: AtomicU64,
}

pub struct StoreConfig {
    pub budget_bytes: u64,
    pub decay: f64,
    pub io_threads: usize,
}

struct Inner {
    map: HashMap<ExpertKey, Entry>,
    used_bytes: u64,
    /// (expert, speculative) — demand requests are pushed at the front
    queue: std::collections::VecDeque<(ExpertKey, bool)>,
}

pub struct ExpertStore {
    model: Arc<GgufModel>,
    layers: Vec<Option<LayerTensors>>,
    mmap_mode: bool,
    cfg: StoreConfig,
    inner: Mutex<Inner>,
    cv: Condvar,
    qcv: Condvar,
    tick: AtomicU64,
    pub flash: Arc<Flash>,
    pub stats: StoreStats,
    mem: Arc<MemAccount>,
    trace: Option<Arc<Trace>>,
    stop: std::sync::atomic::AtomicBool,
    /// layer currently being computed (speculative requests for earlier layers are stale)
    cur_layer: AtomicU64,
}

impl ExpertStore {
    /// `n_layers_total` includes the MTP layer. `budget_bytes = None` => mmap mode (no cache, no reads).
    pub fn new(
        model: Arc<GgufModel>,
        n_layers_total: usize,
        budget_bytes: Option<u64>,
        flash: Arc<Flash>,
        mem: Arc<MemAccount>,
        trace: Option<Arc<Trace>>,
        io_threads: usize,
    ) -> Arc<ExpertStore> {
        let mut layers = Vec::new();
        for l in 0..n_layers_total {
            let g = model.tensor(&format!("blk.{l}.ffn_gate_exps.weight")).cloned();
            let u = model.tensor(&format!("blk.{l}.ffn_up_exps.weight")).cloned();
            let d = model.tensor(&format!("blk.{l}.ffn_down_exps.weight")).cloned();
            layers.push(match (g, u, d) {
                (Some(gate), Some(up), Some(down)) => {
                    let hidden = gate.dims[0] as usize;
                    let inter = gate.dims[1] as usize;
                    Some(LayerTensors { gate, up, down, inter, hidden })
                }
                _ => None,
            });
        }
        let s = Arc::new(ExpertStore {
            model,
            layers,
            mmap_mode: budget_bytes.is_none(),
            cfg: StoreConfig { budget_bytes: budget_bytes.unwrap_or(u64::MAX), decay: 0.95, io_threads },
            inner: Mutex::new(Inner { map: HashMap::new(), used_bytes: 0, queue: Default::default() }),
            cv: Condvar::new(),
            qcv: Condvar::new(),
            tick: AtomicU64::new(0),
            cur_layer: AtomicU64::new(0),
            flash,
            stats: StoreStats::default(),
            mem,
            trace,
            stop: false.into(),
        });
        if !s.mmap_mode {
            for i in 0..io_threads.max(1) {
                let me = s.clone();
                std::thread::Builder::new().name(format!("mob-io-{i}")).spawn(move || me.io_worker()).unwrap();
            }
        }
        s
    }

    pub fn is_mmap(&self) -> bool {
        self.mmap_mode
    }
    pub fn budget(&self) -> u64 {
        self.cfg.budget_bytes
    }
    pub fn set_decay(&mut self, d: f64) {
        self.cfg.decay = d;
    }
    pub fn expert_bytes(&self, layer: usize) -> usize {
        self.layers[layer].as_ref().map(|l| l.expert_bytes()).unwrap_or(0)
    }
    pub fn used_bytes(&self) -> u64 {
        self.inner.lock().used_bytes
    }
    pub fn qtypes(&self, layer: usize) -> Option<(QType, QType, QType)> {
        self.layers[layer].as_ref().map(|l| (l.gate.qtype, l.up.qtype, l.down.qtype))
    }

    /// Advance the decay clock (call once per decoded token).
    pub fn tick(&self) {
        self.tick.fetch_add(1, Ordering::Relaxed);
    }

    fn decayed(&self, e: &Entry, now: u64) -> f64 {
        e.score * self.cfg.decay.powi((now - e.last_tick) as i32)
    }

    fn mmap_expert(&self, layer: usize, e: usize) -> ExpertW {
        let lt = self.layers[layer].as_ref().expect("no experts in layer");
        let mk = |t: &TensorInfo, rows: usize, cols: usize, name: &str| {
            let pe = lt.per_expert(t) as usize;
            let all = self.model.tensor_bytes(t);
            let sl = &all[e * pe..(e + 1) * pe];
            let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(self.model.clone());
            let hb = unsafe { HostBytes::from_raw(owner, sl.as_ptr(), sl.len()) };
            WeightRef::host(&format!("blk.{layer}.{name}.{e}"), t.qtype, [rows, cols], hb)
        };
        ExpertW {
            gate: mk(&lt.gate, lt.inter, lt.hidden, "gate"),
            up: mk(&lt.up, lt.inter, lt.hidden, "up"),
            down: mk(&lt.down, lt.hidden, lt.inter, "down"),
            bytes: lt.expert_bytes(),
        }
    }

    fn read_expert(&self, key: ExpertKey) -> std::io::Result<ExpertW> {
        let (layer, e) = (key.0 as usize, key.1 as usize);
        let lt = self.layers[layer].as_ref().expect("no experts in layer");
        let pg = lt.per_expert(&lt.gate) as usize;
        let pu = lt.per_expert(&lt.up) as usize;
        let pd = lt.per_expert(&lt.down) as usize;
        let mut buf = vec![0u8; pg + pu + pd];
        let f = |t: &TensorInfo| &self.model.files[t.file].file;
        self.flash.read_at(f(&lt.gate), lt.gate.offset + (e * pg) as u64, &mut buf[..pg])?;
        self.flash.read_at(f(&lt.up), lt.up.offset + (e * pu) as u64, &mut buf[pg..pg + pu])?;
        self.flash.read_at(f(&lt.down), lt.down.offset + (e * pd) as u64, &mut buf[pg + pu..])?;
        let owner = Arc::new(buf);
        let p = owner.as_ptr();
        let o: Arc<dyn std::any::Any + Send + Sync> = owner;
        let mk = |off: usize, len: usize, t: &TensorInfo, rows: usize, cols: usize, nm: &str| unsafe {
            WeightRef::host(&format!("blk.{layer}.{nm}.{e}"), t.qtype, [rows, cols], HostBytes::from_raw(o.clone(), p.add(off), len))
        };
        Ok(ExpertW {
            gate: mk(0, pg, &lt.gate, lt.inter, lt.hidden, "gate"),
            up: mk(pg, pu, &lt.up, lt.inter, lt.hidden, "up"),
            down: mk(pg + pu, pd, &lt.down, lt.hidden, lt.inter, "down"),
            bytes: pg + pu + pd,
        })
    }

    /// Make room for `need` bytes. Called with the lock held.
    fn evict_for(&self, inner: &mut Inner, need: u64) {
        let now = self.tick.load(Ordering::Relaxed);
        while inner.used_bytes + need > self.cfg.budget_bytes {
            let victim = inner
                .map
                .iter()
                .filter_map(|(k, e)| match &e.slot {
                    Slot::Ready(a) if Arc::strong_count(a) == 1 => Some((*k, self.decayed(e, now))),
                    _ => None,
                })
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let Some((k, _)) = victim else { break };
            let e = inner.map.remove(&k).unwrap();
            if let Slot::Ready(a) = e.slot {
                inner.used_bytes -= a.bytes as u64;
                self.mem.add(MemCat::Experts, -(a.bytes as i64));
                if e.prefetched && !e.used_since_load {
                    self.stats.prefetch_wasted.fetch_add(1, Ordering::Relaxed);
                    if e.spec {
                        self.stats.spec_wasted.fetch_add(1, Ordering::Relaxed);
                        self.stats.spec_wasted_bytes.fetch_add(a.bytes as u64, Ordering::Relaxed);
                    }
                }
            }
            self.stats.evictions.fetch_add(1, Ordering::Relaxed);
            if let Some(t) = &self.trace {
                t.cache_event("evict", k.0, k.1);
            }
        }
    }

    /// Drop every resident, unpinned expert (cold cache), e.g. so A/B quality runs start from the same state.
    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.queue.clear();
        let keys: Vec<ExpertKey> = inner.map.iter().filter(|(_, e)| matches!(&e.slot, Slot::Ready(a) if Arc::strong_count(a) == 1)).map(|(k, _)| *k).collect();
        for k in keys {
            if let Some(Entry { slot: Slot::Ready(a), .. }) = inner.map.remove(&k) {
                inner.used_bytes -= a.bytes as u64;
                self.mem.add(MemCat::Experts, -(a.bytes as i64));
            }
        }
    }

    /// Is the expert resident (no I/O needed)?
    pub fn is_cached(&self, layer: usize, e: usize) -> bool {
        if self.mmap_mode {
            return true;
        }
        matches!(self.inner.lock().map.get(&(layer as u16, e as u16)).map(|x| &x.slot), Some(Slot::Ready(_)))
    }

    /// Get an expert, blocking on flash if missing (demand load).
    pub fn get(&self, layer: usize, e: usize) -> Arc<ExpertW> {
        if self.mmap_mode {
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
            return Arc::new(self.mmap_expert(layer, e));
        }
        let key = (layer as u16, e as u16);
        let now = self.tick.load(Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        let mut inner = self.inner.lock();
        let mut waited_inflight = false;
        loop {
            let decay = self.cfg.decay;
            match inner.map.get_mut(&key) {
                Some(ent) => match &ent.slot {
                    Slot::Ready(a) => {
                        let a = a.clone();
                        ent.score = ent.score * decay.powi((now - ent.last_tick) as i32) + 1.0;
                        ent.last_tick = now;
                        if ent.prefetched && !ent.used_since_load {
                            self.stats.prefetch_useful.fetch_add(1, Ordering::Relaxed);
                        }
                        ent.used_since_load = true;
                        let waited = t0.elapsed();
                        if waited_inflight {
                            self.stats.late_prefetch.fetch_add(1, Ordering::Relaxed);
                            self.stats.stall_ns.fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
                            self.stats.misses.fetch_add(1, Ordering::Relaxed);
                        } else {
                            self.stats.hits.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(t) = &self.trace {
                            t.cache_event(if waited_inflight { "late" } else { "hit" }, key.0, key.1);
                        }
                        return a;
                    }
                    Slot::Loading => {
                        // prefetch in flight: wait for it
                        waited_inflight = true;
                        self.cv.wait(&mut inner);
                        continue;
                    }
                },
                None => {
                    // demand miss: claim and read here
                    inner.map.insert(key, Entry { slot: Slot::Loading, score: 1.0, last_tick: now, prefetched: false, used_since_load: true, spec: false });
                    inner.queue.retain(|k| k.0 != key);
                    drop(inner);
                    if let Some(t) = &self.trace {
                        t.cache_event("miss", key.0, key.1);
                    }
                    let w = Arc::new(self.read_expert(key).expect("expert read failed"));
                    self.stats.demand_reads.fetch_add(1, Ordering::Relaxed);
                    self.stats.demand_read_bytes.fetch_add(w.bytes as u64, Ordering::Relaxed);
                    let mut g = self.inner.lock();
                    self.evict_for(&mut g, w.bytes as u64);
                    g.used_bytes += w.bytes as u64;
                    self.mem.add(MemCat::Experts, w.bytes as i64);
                    g.map.get_mut(&key).unwrap().slot = Slot::Ready(w.clone());
                    self.cv.notify_all();
                    self.stats.misses.fetch_add(1, Ordering::Relaxed);
                    self.stats.stall_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    return w;
                }
            }
        }
    }

    /// Queue experts predicted for a later layer (speculative, back of the queue).
    pub fn prefetch(&self, layer: usize, experts: &[usize]) {
        self.enqueue(layer, experts, true);
    }

    /// Queue experts the router selected for the layer being computed (front of the queue, read first).
    pub fn demand(&self, layer: usize, experts: &[usize]) {
        self.enqueue(layer, experts, false);
    }

    fn enqueue(&self, layer: usize, experts: &[usize], spec: bool) {
        if self.mmap_mode || self.layers.get(layer).map(|l| l.is_none()).unwrap_or(true) {
            return;
        }
        let mut inner = self.inner.lock();
        for &e in experts.iter().rev() {
            let key = (layer as u16, e as u16);
            if inner.map.contains_key(&key) {
                continue;
            }
            if let Some(i) = inner.queue.iter().position(|k| k.0 == key) {
                if spec || !inner.queue[i].1 {
                    continue;
                }
                // promote a queued speculative request to demand
                inner.queue.remove(i);
            }
            if spec {
                inner.queue.push_back((key, true));
                self.stats.spec_issued.fetch_add(1, Ordering::Relaxed);
            } else {
                inner.queue.push_front((key, false));
            }
            self.stats.prefetch_issued.fetch_add(1, Ordering::Relaxed);
            if let Some(t) = &self.trace {
                t.cache_event("prefetch", key.0, key.1);
            }
        }
        // bound the queue: drop the oldest speculative requests (they are stale)
        while inner.queue.len() > 128 {
            match inner.queue.iter().position(|k| k.1) {
                Some(i) => {
                    inner.queue.remove(i);
                }
                None => break,
            }
        }
        self.qcv.notify_all();
    }

    /// The router of `layer` chose `selected`: drop queued speculative requests for that layer it did not choose.
    pub fn cancel_unselected(&self, layer: usize, selected: &[usize]) {
        if self.mmap_mode {
            return;
        }
        let mut inner = self.inner.lock();
        let before = inner.queue.len();
        inner.queue.retain(|k| !(k.1 && k.0 .0 as usize == layer && !selected.contains(&(k.0 .1 as usize))));
        let n = (before - inner.queue.len()) as u64;
        self.stats.spec_cancelled.fetch_add(n, Ordering::Relaxed);
    }

    /// Mark the layer being computed (speculative requests for earlier layers are dropped unread).
    pub fn set_layer(&self, layer: usize) {
        self.cur_layer.store(layer as u64, Ordering::Relaxed);
    }

    /// How many of `experts` (layer `layer`) are not ready in RAM right now (loading counts as missing).
    pub fn count_not_ready(&self, layer: usize, experts: &[usize]) -> usize {
        if self.mmap_mode {
            return 0;
        }
        let inner = self.inner.lock();
        experts.iter().filter(|&&e| !matches!(inner.map.get(&(layer as u16, e as u16)).map(|x| &x.slot), Some(Slot::Ready(_)))).count()
    }

    /// Resident or already being read (no new I/O needed).
    pub fn is_resident_or_loading(&self, layer: usize, e: usize) -> bool {
        self.mmap_mode || self.inner.lock().map.contains_key(&(layer as u16, e as u16))
    }

    fn io_worker(self: Arc<Self>) {
        loop {
            let key = {
                let mut inner = self.inner.lock();
                loop {
                    if self.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    if let Some((k, spec)) = inner.queue.pop_front() {
                        if inner.map.contains_key(&k) {
                            continue;
                        }
                        if spec && (k.0 as u64) < self.cur_layer.load(Ordering::Relaxed) {
                            self.stats.spec_stale.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let now = self.tick.load(Ordering::Relaxed);
                        inner.map.insert(k, Entry { slot: Slot::Loading, score: 0.5, last_tick: now, prefetched: true, used_since_load: false, spec });
                        break (k, spec);
                    }
                    self.qcv.wait(&mut inner);
                }
            };
            let (key, spec) = key;
            let w = Arc::new(self.read_expert(key).expect("expert read failed"));
            if spec {
                self.stats.spec_reads.fetch_add(1, Ordering::Relaxed);
                self.stats.spec_read_bytes.fetch_add(w.bytes as u64, Ordering::Relaxed);
            } else {
                self.stats.demand_reads.fetch_add(1, Ordering::Relaxed);
                self.stats.demand_read_bytes.fetch_add(w.bytes as u64, Ordering::Relaxed);
            }
            let mut g = self.inner.lock();
            self.evict_for(&mut g, w.bytes as u64);
            g.used_bytes += w.bytes as u64;
            self.mem.add(MemCat::Experts, w.bytes as i64);
            if let Some(e) = g.map.get_mut(&key) {
                e.slot = Slot::Ready(w);
            }
            self.cv.notify_all();
        }
    }

    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
        let _g = self.inner.lock();
        self.qcv.notify_all();
    }

    pub fn summary(&self) -> String {
        let s = &self.stats;
        let h = s.hits.load(Ordering::Relaxed);
        let m = s.misses.load(Ordering::Relaxed);
        format!(
            "experts: hits={} misses={} hit_rate={:.3} prefetch issued={} useful={} wasted={} late={} evictions={} stall={:.1}ms resident={:.1}MB/{}",
            h,
            m,
            h as f64 / (h + m).max(1) as f64,
            s.prefetch_issued.load(Ordering::Relaxed),
            s.prefetch_useful.load(Ordering::Relaxed),
            s.prefetch_wasted.load(Ordering::Relaxed),
            s.late_prefetch.load(Ordering::Relaxed),
            s.evictions.load(Ordering::Relaxed),
            s.stall_ns.load(Ordering::Relaxed) as f64 / 1e6,
            self.used_bytes() as f64 / 1e6,
            if self.mmap_mode { "mmap".to_string() } else { format!("{:.1}MB", self.cfg.budget_bytes as f64 / 1e6) }
        )
    }

    /// Speculative-prefetch efficiency line (reads, used share, wasted bytes, cancelled/stale requests).
    pub fn prefetch_summary(&self) -> String {
        let s = &self.stats;
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let reads = g(&s.spec_reads);
        format!(
            "prefetch io: speculative issued={} read={} ({:.1} MB) wasted={} ({:.1} MB, {:.1}% of speculative bytes) cancelled={} stale={} | demand reads={} ({:.1} MB)",
            g(&s.spec_issued),
            reads,
            g(&s.spec_read_bytes) as f64 / 1e6,
            g(&s.spec_wasted),
            g(&s.spec_wasted_bytes) as f64 / 1e6,
            100.0 * g(&s.spec_wasted_bytes) as f64 / g(&s.spec_read_bytes).max(1) as f64,
            g(&s.spec_cancelled),
            g(&s.spec_stale),
            g(&s.demand_reads),
            g(&s.demand_read_bytes) as f64 / 1e6
        )
    }
}
