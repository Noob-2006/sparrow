//! `GpuExpertCache`: the VRAM expert cache (M3).
//!
//! * One `cudaMalloc` slot pool of `capacity_slots * ExpertSlotLayout::total` bytes.
//! * Prefetch path: a background **PCIe scheduler** thread owns a pinned staging ring and a dedicated
//!   non-blocking copy stream. It pops the best queued hint (nearest target layer x probability),
//!   drops hints whose target layer has already passed, packs the expert into a staging slot
//!   (`ExpertStore::pack_expert`) and issues one async H2D per expert with a per-slot `Event`.
//! * Demand path (`fetch_now`): runs on the caller thread with its own pinned staging buffers and its
//!   own copy stream. While a demand fetch is pending the scheduler issues no new prefetches
//!   (PreScope-style pre-emption: a demand waits at most for the one prefetch being packed).
//! * Eviction: LFU with exponential decay (per token step) over unpinned, unprotected slots whose
//!   H2D has completed and whose `mark_in_use` fences have all completed. Prefetches must pass an
//!   admission test (victim's score < incoming score + prob * prefetch_weight).
//! * Static hot set: `load_hot_set` pins experts (e.g. from `trace::hot_set_from_trace`).
use crate::policy::{DecayLfu, Pos, PosClock, Slot, SlotTable, POS_LAYER_BITS};
use anyhow::{anyhow, bail, Result};
use moe_api::cuda::{memcpy_h2d, set_device};
use moe_api::{
    CacheStats, DevPtr, DeviceBuffer, Event, ExpertCache, ExpertId, ExpertSlotLayout, ExpertStore, PinnedBuffer,
    ResidentExpert, Routing, Stream,
};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Number of expert slots in the VRAM pool.
    pub capacity_slots: usize,
    /// Pinned staging slots for the prefetch ring (= max prefetch copies in flight).
    pub prefetch_staging: usize,
    /// Pinned staging slots for the demand path (pack of fetch k+1 overlaps copy of fetch k).
    pub demand_staging: usize,
    /// Bounded prefetch queue; when full the lowest-priority hint is dropped.
    pub prefetch_queue_cap: usize,
    /// LFU decay per token step (0.995 => half-life ~140 tokens).
    pub lfu_decay: f64,
    /// Prefetch admission control (never evict a hotter expert for a speculative one).
    pub prefetch_admission: bool,
    /// LFU units a hint of probability 1 is worth in the admission test.
    pub prefetch_weight: f64,
    /// Hints below this probability are ignored.
    pub min_prefetch_prob: f32,
    /// Priority decay per layer of distance between now and the hint's target layer.
    pub distance_decay: f32,
    pub device: i32,
}

impl CacheConfig {
    pub fn with_capacity(capacity_slots: usize) -> Self {
        Self {
            capacity_slots,
            prefetch_staging: 4,
            demand_staging: 2,
            prefetch_queue_cap: 256,
            lfu_decay: 0.995,
            prefetch_admission: true,
            prefetch_weight: 1.0,
            min_prefetch_prob: 0.05,
            distance_decay: 0.7,
            device: 0,
        }
    }
    /// Capacity from a VRAM byte budget (e.g. 9 GiB => 3071 slots of 3,146,496 B).
    pub fn from_vram_budget(budget_bytes: usize, layout: &ExpertSlotLayout) -> Self {
        Self::with_capacity((budget_bytes / layout.total).max(1))
    }
}

/// Extended statistics (superset of the API `CacheStats`).
#[derive(Debug, Clone, Default)]
pub struct ExtStats {
    pub base: CacheStats,
    pub demand_fetches: u64,
    pub evictions: u64,
    pub prefetch_dropped_stale: u64,
    pub prefetch_dropped_full: u64,
    pub prefetch_rejected_admission: u64,
    pub prefetch_already_resident: u64,
    /// Times a demand fetch had to wait for an in-use fence / in-flight copy to free a slot.
    pub fence_waits: u64,
    /// Demand evictions that had to ignore position protection (see `alloc_slot`).
    pub protection_overrides: u64,
    /// Total wall time spent inside `fetch_now` (issue latency, not copy completion).
    pub demand_issue_us: u64,
    pub pinned: usize,
    pub queued: usize,
}

#[derive(Default)]
enum SlotState {
    #[default]
    Empty,
    /// Slot reserved, pack/copy being issued (no event yet).
    Loading,
    /// Copy issued; `done` caches a completed `ev`.
    Ready { ev: Arc<Event>, done: bool },
}

#[derive(Default)]
struct GpuSlot {
    state: SlotState,
    fences: Vec<Arc<Event>>,
}

#[derive(Debug, Clone, Copy)]
struct Job {
    id: ExpertId,
    prob: f32,
    target: Pos,
}

/// Debug (round 4): MOE_DRAIN_EXTRA=N delays the reuse of an evicted slot by N more device dispatches (and
/// disables the epoch shortcut), to test eviction races.
fn drain_extra() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MOE_DRAIN_EXTRA").ok().and_then(|x| x.parse().ok()).unwrap_or(0))
}

/// Device-visible residency table (round 2e): `tab[layer * E + e]` = slot index of a resident expert whose
/// copy has completed, or -1. Lives in pinned host memory (read by the GPU through UVA). Evictions invalidate
/// the entry first; the slot is reused only once no device dispatch can still use the old contents:
/// * GPU progress: the dispatch kernels count executed dispatches into a pinned word (`progress`). A dispatch
///   that read the table before the invalidation is at most the one executing then (number P + 1, P = the
///   progress read at invalidation; dispatches are stream-ordered on one stream); its expert kernels are done
///   once dispatch P + 2 has run. So `progress >= P + 2` frees the slot (latency ~1-2 layers).
/// * or an epoch (event recorded after the invalidation, or `EpochHandle::mark_idle` when the dispatching
///   stream is known to be idle) completed: covers phases without device dispatches (host paths, idle).
struct DevTab {
    tab: PinnedBuffer,
    prog: PinnedBuffer,
    n_experts: usize,
    /// filled slots whose copy may still be in flight (published once their event completed)
    unpublished: Vec<(usize, ExpertId)>,
    /// evicted slots: (slot, progress needed, epoch needed, LFU key of the evicted expert)
    draining: Vec<(usize, u32, u64, f64)>,
    /// drained (reusable) slots with the evicted expert's LFU key: a prefetch may take one only if it would
    /// have passed admission against that victim
    dfree: Vec<(usize, f64)>,
}

impl DevTab {
    fn progress(&self) -> u32 {
        unsafe { std::ptr::read_volatile(self.prog.as_ptr() as *const u32) }
    }
    fn set(&mut self, id: ExpertId, v: i32) {
        let i = id.layer as usize * self.n_experts + id.expert as usize;
        unsafe { std::ptr::write_volatile((self.tab.as_ptr() as *mut i32).add(i), v) };
    }
}

enum Alloc {
    Slot(usize),
    /// prefetch admission rejected / nothing evictable
    None,
    /// a victim was evicted but must drain (device table mode): retry later
    Draining,
}

struct Inner {
    dev: Option<DevTab>,
    /// device epochs: (number, event recorded under the lock after all earlier table invalidations)
    epochs: VecDeque<(u64, Arc<Event>)>,
    epoch_counter: u64,
    epoch_done: u64,
    epoch_pool: Vec<Arc<Event>>,
    table: SlotTable<GpuSlot>,
    lfu: DecayLfu,
    clock: PosClock,
    queue: Vec<Job>,
    demand_pending: usize,
    shutdown: bool,
    worker_error: Option<String>,
    stats: ExtStats,
    cfg: CacheConfig,
    num_layers: usize,
    slot_bytes: u64,
}

struct Shared {
    m: Mutex<Inner>,
    cv: Condvar,
}

fn lock(s: &Shared) -> MutexGuard<'_, Inner> {
    s.m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Copy finished and all in-use fences completed?
fn slot_evictable(s: &mut Slot<GpuSlot>) -> bool {
    match &mut s.payload.state {
        SlotState::Ready { ev, done } => {
            if !*done {
                if ev.is_done() {
                    *done = true;
                } else {
                    return false;
                }
            }
        }
        _ => return false,
    }
    s.payload.fences.retain(|f| !f.is_done());
    s.payload.fences.is_empty()
}

impl Inner {
    fn now(&self) -> Pos {
        self.clock.now()
    }

    /// Distance in layers between now and `target`.
    fn layer_distance(&self, target: Pos) -> u64 {
        let now = self.now();
        let d = target.saturating_sub(now);
        let tokens = d / POS_LAYER_BITS;
        let rem = (target % POS_LAYER_BITS) as i64 - (now % POS_LAYER_BITS) as i64;
        (tokens as i64 * self.num_layers as i64 + rem).max(0) as u64
    }

    fn priority(&self, j: &Job) -> f32 {
        let d = self.layer_distance(j.target).max(1) as i32;
        j.prob * self.cfg.distance_decay.powi(d - 1)
    }

    fn drop_stale(&mut self) {
        let now = self.now();
        let before = self.queue.len();
        self.queue.retain(|j| j.target > now);
        self.stats.prefetch_dropped_stale += (before - self.queue.len()) as u64;
    }

    fn pop_job(&mut self) -> Option<Job> {
        self.drop_stale();
        let mut best: Option<(f32, usize)> = None;
        for (i, j) in self.queue.iter().enumerate() {
            let p = self.priority(j);
            if best.is_none_or(|(bp, _)| p > bp) {
                best = Some((p, i));
            }
        }
        best.map(|(_, i)| self.queue.swap_remove(i))
    }

    /// Highest epoch known to be complete (queries the newest pending events; drops completed ones).
    fn completed_epoch(&mut self) -> u64 {
        let mut hit = None;
        for k in (0..self.epochs.len()).rev() {
            if self.epochs[k].1.is_done() {
                hit = Some(k);
                break;
            }
        }
        if let Some(k) = hit {
            self.epoch_done = self.epoch_done.max(self.epochs[k].0);
            for _ in 0..=k {
                let (_, ev) = self.epochs.pop_front().unwrap();
                if Arc::strong_count(&ev) == 1 {
                    self.epoch_pool.push(ev);
                }
            }
        }
        self.epoch_done
    }

    /// Record a device epoch on `s` (under the lock: ordered after every earlier invalidation).
    fn record_epoch(&mut self, s: &Stream) -> Result<Arc<Event>> {
        let ev = match self.epoch_pool.pop() {
            Some(e) => e,
            None => Arc::new(Event::new()?),
        };
        ev.record(s)?;
        self.epoch_counter += 1;
        self.epochs.push_back((self.epoch_counter, ev.clone()));
        if self.epochs.len() > 512 {
            // keep the newest ones (a later epoch implies the earlier ones)
            self.epochs.pop_front();
        }
        Ok(ev)
    }

    /// Return drained slots to the free list.
    fn reclaim_drained(&mut self) {
        if self.dev.as_ref().is_none_or(|d| d.draining.is_empty()) {
            return;
        }
        let prog = self.dev.as_ref().unwrap().progress();
        let prog_ok = |need: u32| (prog.wrapping_sub(need) as i32) >= 0;
        let need_events = self.dev.as_ref().unwrap().draining.iter().any(|d| !prog_ok(d.1) && d.2 > self.epoch_done);
        let done = if need_events { self.completed_epoch() } else { self.epoch_done };
        let dt = self.dev.as_mut().unwrap();
        let mut k = 0;
        let mut freed = Vec::new();
        while k < dt.draining.len() {
            let (_, np, ne, _) = dt.draining[k];
            if prog_ok(np) || (ne <= done && drain_extra() == 0) {
                let (i, _, _, key) = dt.draining.swap_remove(k);
                freed.push((i, key));
            } else {
                k += 1;
            }
        }
        dt.dfree.extend(freed);
    }

    /// Publish completed fills into the device table.
    fn publish_ready(&mut self) {
        let Some(dt) = self.dev.as_mut() else { return };
        if dt.unpublished.is_empty() {
            return;
        }
        let mut k = 0;
        while k < dt.unpublished.len() {
            let (i, id) = dt.unpublished[k];
            let s = &mut self.table.slots[i];
            if s.id != Some(id) {
                dt.unpublished.swap_remove(k);
                continue;
            }
            let ready = match &mut s.payload.state {
                SlotState::Ready { ev, done } => {
                    if !*done && ev.is_done() {
                        *done = true;
                    }
                    *done
                }
                _ => false,
            };
            if ready {
                dt.set(id, i as i32);
                dt.unpublished.swap_remove(k);
            } else {
                k += 1;
            }
        }
    }

    /// A fill of `slot` with `id` was issued: publish once it completes.
    fn note_filled(&mut self, slot: usize, id: ExpertId) {
        if let Some(dt) = self.dev.as_mut() {
            dt.unpublished.push((slot, id));
        }
    }

    /// Free slot or evict a victim. `admit_below`: prefetch admission key.
    fn alloc_slot2(&mut self, admit_below: Option<f64>) -> Alloc {
        if let Some(i) = self.table.pop_free() {
            return Alloc::Slot(i);
        }
        if self.dev.is_some() {
            self.reclaim_drained();
            let dt = self.dev.as_mut().unwrap();
            let pick = dt.dfree.iter().enumerate().filter(|(_, (_, k))| admit_below.is_none_or(|a| *k < a)).min_by(|a, b| a.1 .1.total_cmp(&b.1 .1)).map(|(j, _)| j);
            if let Some(j) = pick {
                return Alloc::Slot(dt.dfree.swap_remove(j).0);
            }
            if !dt.dfree.is_empty() && admit_below.is_some() {
                return Alloc::None;
            }
        }
        let now = self.now();
        let i = match self.table.victim(&self.lfu, now, admit_below, slot_evictable) {
            Some(i) => i,
            // Demand fetch and every unpinned slot is position-protected (used in the current layer
            // or reserved for an upcoming prefetch target): fall back to ignoring protection. Copy
            // completion and in-use fences are still honoured. Only happens if the caller never
            // calls `observe` or a single layer needs more experts than the cache has slots.
            None if admit_below.is_none() => {
                let Some(i) = self.table.victim(&self.lfu, Pos::MAX, None, slot_evictable) else {
                    return if self.dev.as_ref().is_some_and(|d| !d.draining.is_empty()) { Alloc::Draining } else { Alloc::None };
                };
                self.stats.protection_overrides += 1;
                i
            }
            // prefetch: no admissible victim among the resident slots, but a draining slot that would pass
            // admission frees up soon -> retry instead of rejecting (else evictions are wasted)
            None => {
                let wait = admit_below.is_some_and(|a| self.dev.as_ref().is_some_and(|d| d.draining.iter().any(|x| x.3 < a)));
                return if wait { Alloc::Draining } else { Alloc::None };
            }
        };
        if self.dev.is_some() {
            self.drain_slot(i);
            return Alloc::Draining;
        }
        self.table.evict(i);
        self.table.slots[i].payload = GpuSlot::default();
        self.stats.evictions += 1;
        Alloc::Slot(i)
    }

    /// Device-table mode: evict slot `i` (invalidate its table entry) and park it until it drained.
    fn drain_slot(&mut self, i: usize) {
        let vkey = self.table.slots[i].id.map_or(f64::NEG_INFINITY, |id| self.lfu.key(id));
        let old = self.table.evict(i);
        self.table.slots[i].payload = GpuSlot::default();
        self.stats.evictions += 1;
        let ec = self.epoch_counter + 1;
        let dt = self.dev.as_mut().unwrap();
        if let Some(old) = old {
            dt.set(old, -1);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let np = dt.progress().wrapping_add(2 + drain_extra());
        dt.unpublished.retain(|(s, _)| *s != i);
        dt.draining.push((i, np, ec, vkey));
    }

    /// Device-table mode: evict up to `n` more victims (admission key `admit_below`) ahead of demand.
    fn drain_extra(&mut self, admit_below: Option<f64>, n: usize) {
        for _ in 0..n {
            let now = self.now();
            match self.table.victim(&self.lfu, now, admit_below, slot_evictable) {
                Some(i) => self.drain_slot(i),
                None => break,
            }
        }
    }

    /// An event whose completion may free a slot (pending fence or in-flight copy), if any.
    fn blocking_event(&mut self) -> Option<Arc<Event>> {
        for s in self.table.slots.iter_mut() {
            if s.pinned || s.id.is_none() {
                continue;
            }
            if let SlotState::Ready { ev, done } = &s.payload.state {
                if !*done && !ev.is_done() {
                    return Some(ev.clone());
                }
            }
            s.payload.fences.retain(|f| !f.is_done());
            if let Some(f) = s.payload.fences.first() {
                return Some(f.clone());
            }
        }
        None
    }

    fn any_loading(&self) -> bool {
        self.table.slots.iter().any(|s| matches!(s.payload.state, SlotState::Loading))
    }
}

/// Records device epochs (see `GpuExpertCache::enable_device_table`). Call `record(stream)` after enqueueing
/// each device dispatch that read the table (cheap: one event record under the cache's inner lock).
#[derive(Clone)]
pub struct EpochHandle {
    shared: Arc<Shared>,
}

impl EpochHandle {
    /// The dispatching stream is idle (synchronized): every slot invalidated so far may be reused.
    pub fn mark_idle(&self) {
        let mut g = lock(&self.shared);
        if g.dev.is_none() {
            return;
        }
        g.epoch_counter += 1;
        g.epoch_done = g.epoch_counter;
        g.reclaim_drained();
        drop(g);
        self.shared.cv.notify_all();
    }

    pub fn record(&self, s: &Stream) -> Result<()> {
        let mut g = lock(&self.shared);
        if g.dev.is_none() {
            return Ok(());
        }
        g.record_epoch(s)?;
        let wake = g.dev.as_ref().is_some_and(|d| !d.draining.is_empty());
        drop(g);
        if wake {
            self.shared.cv.notify_all();
        }
        Ok(())
    }
}

pub struct GpuExpertCache {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    store: Arc<dyn ExpertStore>,
    layout: ExpertSlotLayout,
    pool: DeviceBuffer,
    demand_stream: Stream,
    demand_staging: Vec<(PinnedBuffer, Option<Arc<Event>>)>,
    demand_rr: usize,
}

impl GpuExpertCache {
    pub fn new(store: Arc<dyn ExpertStore>, cfg: CacheConfig) -> Result<Self> {
        set_device(cfg.device)?;
        let layout = store.layout();
        assert!(layout.total % 256 == 0);
        let cap = cfg.capacity_slots.max(1);
        let pool = DeviceBuffer::new(cap * layout.total)
            .map_err(|e| anyhow!("expert slot pool of {cap} x {} B: {e}", layout.total))?;
        let demand_stream = Stream::new()?;
        let mut demand_staging = Vec::new();
        for _ in 0..cfg.demand_staging.max(1) {
            demand_staging.push((PinnedBuffer::new(layout.total)?, None));
        }
        let mut prefetch_staging = Vec::new();
        for _ in 0..cfg.prefetch_staging.max(1) {
            prefetch_staging.push(PinnedBuffer::new(layout.total)?);
        }
        let num_layers = store.num_moe_layers();
        let inner = Inner {
            dev: None,
            epochs: VecDeque::new(),
            epoch_counter: 0,
            epoch_done: 0,
            epoch_pool: Vec::new(),
            table: SlotTable::new(cap),
            lfu: DecayLfu::new(num_layers, store.num_experts(), cfg.lfu_decay),
            clock: PosClock::default(),
            queue: Vec::new(),
            demand_pending: 0,
            shutdown: false,
            worker_error: None,
            stats: ExtStats { base: CacheStats { capacity: cap, ..Default::default() }, ..Default::default() },
            cfg: cfg.clone(),
            num_layers,
            slot_bytes: layout.total as u64,
        };
        let shared = Arc::new(Shared { m: Mutex::new(inner), cv: Condvar::new() });
        let worker = {
            let shared = shared.clone();
            let store = store.clone();
            let base = pool.ptr();
            let dev = cfg.device;
            std::thread::Builder::new()
                .name("moe-cache-pcie".into())
                .spawn(move || {
                    if let Err(e) = prefetch_worker(&shared, store.as_ref(), base, layout, prefetch_staging, dev) {
                        let mut g = lock(&shared);
                        g.worker_error = Some(e.to_string());
                        g.shutdown = true;
                        shared.cv.notify_all();
                    }
                })?
        };
        Ok(Self { shared, worker: Some(worker), store, layout, pool, demand_stream, demand_staging, demand_rr: 0 })
    }

    pub fn layout(&self) -> ExpertSlotLayout {
        self.layout
    }
    pub fn store(&self) -> Arc<dyn ExpertStore> {
        self.store.clone()
    }
    pub fn pool_ptr(&self) -> DevPtr {
        self.pool.ptr()
    }
    pub fn capacity(&self) -> usize {
        lock(&self.shared).table.capacity()
    }
    pub fn slot_ptr(&self, slot: usize) -> DevPtr {
        self.pool.ptr().offset(slot * self.layout.total)
    }
    /// Slot index of a resident (or in-flight) expert.
    pub fn slot_of(&self, id: ExpertId) -> Option<usize> {
        lock(&self.shared).table.lookup(id)
    }
    pub fn is_resident(&self, id: ExpertId) -> bool {
        self.slot_of(id).is_some()
    }
    pub fn resident_ids(&self) -> Vec<ExpertId> {
        lock(&self.shared).table.map.keys().copied().collect()
    }
    pub fn ext_stats(&self) -> ExtStats {
        let g = lock(&self.shared);
        let mut s = g.stats.clone();
        s.base.resident = g.table.resident();
        s.base.capacity = g.table.capacity();
        s.pinned = g.table.n_pinned();
        s.queued = g.queue.len();
        s
    }
    /// Round 2e: turn on the device-visible residency table and return its pointer (pinned host memory,
    /// i32 `[num_moe_layers * num_experts]`, slot index or -1; usable by kernels through UVA). From now on
    /// evicted slots drain until an epoch recorded after the eviction (`EpochHandle::record`, after every
    /// device dispatch) completed. Idempotent.
    pub fn enable_device_table(&self) -> Result<*const i32> {
        let mut g = lock(&self.shared);
        if g.dev.is_none() {
            let ne = self.store.num_experts();
            let n = g.num_layers * ne;
            let tab = PinnedBuffer::new(n * 4)?;
            unsafe { std::ptr::write_bytes(tab.as_ptr(), 0xff, n * 4) };
            let prog = PinnedBuffer::new(64)?;
            unsafe { std::ptr::write_bytes(prog.as_ptr(), 0, 64) };
            let mut dt = DevTab { tab, prog, n_experts: ne, unpublished: Vec::new(), draining: Vec::new(), dfree: Vec::new() };
            for (i, s) in g.table.slots.iter().enumerate() {
                if let (Some(id), SlotState::Ready { .. }) = (s.id, &s.payload.state) {
                    dt.unpublished.push((i, id));
                }
            }
            g.dev = Some(dt);
            g.publish_ready();
        }
        Ok(g.dev.as_ref().unwrap().tab.as_ptr() as *const i32)
    }

    /// Pinned u32 the dispatch kernels write their executed-dispatch count to (see `DevTab`). None before
    /// `enable_device_table`.
    pub fn device_progress_ptr(&self) -> Option<*mut u32> {
        lock(&self.shared).dev.as_ref().map(|d| d.prog.as_ptr() as *mut u32)
    }

    /// Handle for recording device epochs without the cache's outer lock.
    pub fn epoch_handle(&self) -> EpochHandle {
        EpochHandle { shared: self.shared.clone() }
    }

    /// Device table diagnostics: (published entries, unpublished fills, draining slots, epochs recorded).
    pub fn device_table_info(&self) -> Option<(usize, usize, usize, u64)> {
        let g = lock(&self.shared);
        let d = g.dev.as_ref()?;
        let n = d.n_experts * g.num_layers;
        let tab = unsafe { std::slice::from_raw_parts(d.tab.as_ptr() as *const i32, n) };
        Some((tab.iter().filter(|&&v| v >= 0).count(), d.unpublished.len(), d.draining.len(), g.epoch_counter))
    }

    pub fn worker_error(&self) -> Option<String> {
        lock(&self.shared).worker_error.clone()
    }
    /// Current decode position (token step, layer) as tracked from `observe`.
    pub fn position(&self) -> (u64, Option<usize>) {
        let g = lock(&self.shared);
        (g.clock.token, g.clock.layer)
    }

    /// Block until the prefetch queue is empty and no copy is being issued, then wait for all
    /// issued copies. For tests / benchmarks.
    pub fn wait_idle(&self, timeout: Duration) -> Result<()> {
        let t0 = Instant::now();
        let mut g = lock(&self.shared);
        loop {
            g.drop_stale();
            if g.queue.is_empty() && !g.any_loading() {
                break;
            }
            if t0.elapsed() > timeout {
                bail!("wait_idle timed out ({} queued)", g.queue.len());
            }
            g = self.shared.cv.wait_timeout(g, Duration::from_millis(5)).unwrap_or_else(|p| p.into_inner()).0;
        }
        let evs: Vec<Arc<Event>> = g
            .table
            .slots
            .iter()
            .filter_map(|s| match &s.payload.state {
                SlotState::Ready { ev, done: false } => Some(ev.clone()),
                _ => None,
            })
            .collect();
        drop(g);
        for e in evs {
            e.synchronize()?;
        }
        Ok(())
    }

    /// Load and pin a static hot set (synchronous). Pins are never evicted.
    /// Keeps at least `capacity/8` (min 1) dynamic slots.
    pub fn load_hot_set(&mut self, ids: &[ExpertId]) -> Result<usize> {
        let cap = self.capacity();
        let max_pins = cap - (cap / 8).max(1);
        let mut n = 0;
        let s = Stream::new()?;
        for &id in ids {
            if lock(&self.shared).table.n_pinned() >= max_pins {
                break;
            }
            self.fetch_now(id, &s)?;
            let mut g = lock(&self.shared);
            if let Some(i) = g.table.lookup(id) {
                if !g.table.slots[i].pinned {
                    g.table.slots[i].pinned = true;
                    n += 1;
                }
            }
        }
        s.synchronize()?;
        self.demand_stream.synchronize()?;
        Ok(n)
    }

    /// Round 7: lend up to `n` slots to an outside user (prefill expert staging): free slots first, then the
    /// lowest-LFU evictable residents (position protection ignored). Lent slots are out of the free list and
    /// the table until `return_slots`. Call only while no device dispatch can still read the table entries of
    /// the victims (the caller synchronizes the device first).
    /// `keep_from_layer`: experts of this layer and above are never taken (the MTP layer: its prefill pass runs
    /// last and should find the same residents as without lending).
    pub fn lend_slots(&self, n: usize, keep_from_layer: usize) -> (Vec<usize>, Vec<ExpertId>) {
        let mut guard = lock(&self.shared);
        let g = &mut *guard;
        let mut out = Vec::with_capacity(n);
        let mut evicted = Vec::new();
        // keep a working set: never lend more than half the slots
        let cap = g.table.capacity() / 2;
        let n = n.min(cap);
        if g.dev.is_some() {
            g.reclaim_drained();
        }
        while out.len() < n {
            if let Some(i) = g.table.pop_free() {
                out.push(i);
                continue;
            }
            if let Some(dt) = g.dev.as_mut() {
                if let Some((i, _)) = dt.dfree.pop() {
                    out.push(i);
                    continue;
                }
            }
            let Some(i) = g.table.victim(&g.lfu, Pos::MAX, None, |s| s.id.is_some_and(|id| (id.layer as usize) < keep_from_layer) && slot_evictable(s)) else { break };
            let old = g.table.evict(i);
            g.table.slots[i].payload = GpuSlot::default();
            g.stats.evictions += 1;
            if let Some(dt) = g.dev.as_mut() {
                if let Some(old) = old {
                    dt.set(old, -1);
                }
                dt.unpublished.retain(|(s, _)| *s != i);
            }
            evicted.extend(old);
            out.push(i);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        (out, evicted)
    }

    /// Give back slots from `lend_slots` (empty: the caller overwrote them).
    pub fn return_slots(&self, slots: &[usize]) {
        let mut g = lock(&self.shared);
        for &i in slots {
            g.table.slots[i].payload = GpuSlot::default();
            g.table.release(i);
        }
        drop(g);
        self.shared.cv.notify_all();
    }

    pub fn unpin_all(&mut self) {
        let mut g = lock(&self.shared);
        for s in g.table.slots.iter_mut() {
            s.pinned = false;
        }
    }

    fn resident_of(&self, slot: usize, ev: &Arc<Event>, done: bool) -> ResidentExpert {
        let dev = self.layout.dev_view(self.slot_ptr(slot));
        let ready = if done || ev.is_done() { None } else { Some(ev.clone()) };
        ResidentExpert { dev, ready }
    }

    /// Demand fetch body after a slot has been reserved (state Loading).
    fn issue_demand(&mut self, id: ExpertId, slot: usize) -> Result<Arc<Event>> {
        let k = self.demand_rr;
        self.demand_rr = (k + 1) % self.demand_staging.len();
        let ev = Arc::new(Event::new()?);
        // integrator: direct DMA from an already-packed pinned record (no staging copy) when the store has one
        if let Some(src) = self.store.host_contiguous(id) {
            memcpy_h2d(self.pool.ptr().offset(slot * self.layout.total), src, self.layout.total, &self.demand_stream)?;
            ev.record(&self.demand_stream)?;
            return Ok(ev);
        }
        let (buf, last) = &mut self.demand_staging[k];
        if let Some(e) = last.take() {
            e.synchronize()?;
        }
        self.store.pack_expert(id, &mut buf.as_mut_slice()[..self.layout.total]);
        memcpy_h2d(self.pool.ptr().offset(slot * self.layout.total), buf.as_ptr(), self.layout.total, &self.demand_stream)?;
        ev.record(&self.demand_stream)?;
        *last = Some(ev.clone());
        Ok(ev)
    }
}

fn prefetch_worker(
    shared: &Shared,
    store: &dyn ExpertStore,
    base: DevPtr,
    layout: ExpertSlotLayout,
    mut staging: Vec<PinnedBuffer>,
    device: i32,
) -> Result<()> {
    set_device(device)?;
    let stream = Stream::new()?;
    let mut last: Vec<Option<Arc<Event>>> = vec![None; staging.len()];
    let mut rr = 0usize;
    loop {
        // ---- pick a job and reserve a slot (under the lock) ----
        let (id, slot) = {
            let mut g = lock(shared);
            'pick: loop {
                if g.shutdown {
                    drop(g);
                    stream.synchronize()?;
                    return Ok(());
                }
                g.publish_ready();
                let mut retry = false;
                if g.demand_pending == 0 {
                    while let Some(job) = g.pop_job() {
                        if let Some(i) = g.table.lookup(job.id) {
                            let s = &mut g.table.slots[i];
                            s.protect_until = s.protect_until.max(job.target);
                            continue;
                        }
                        if g.dev.is_some() {
                            g.reclaim_drained();
                            if g.table.n_free() == 0 && g.dev.as_ref().is_some_and(|d| d.dfree.is_empty() && d.draining.len() >= 8) {
                                // victims are draining (waiting for the GPU to pass them): retry later
                                g.queue.push(job);
                                retry = true;
                                break;
                            }
                        }
                        let admit = if g.cfg.prefetch_admission {
                            Some(g.lfu.key(job.id) + g.lfu.key_of_amount(job.prob as f64 * g.cfg.prefetch_weight))
                        } else {
                            None
                        };
                        match g.alloc_slot2(admit) {
                            Alloc::Slot(i) => {
                                g.table.assign(i, job.id);
                                let s = &mut g.table.slots[i];
                                s.payload.state = SlotState::Loading;
                                s.protect_until = job.target;
                                break 'pick (job.id, i);
                            }
                            Alloc::Draining => {
                                // evict a few more now so the next prefetches find drained slots
                                // (few: drained free slots skip the admission test of later jobs)
                                let extra = 4usize.saturating_sub(g.dev.as_ref().map_or(0, |d| d.draining.len())).min(g.queue.len());
                                g.drain_extra(admit, extra);
                                g.queue.push(job);
                                retry = true;
                                break;
                            }
                            Alloc::None => g.stats.prefetch_rejected_admission += 1,
                        }
                    }
                }
                let poll = retry || g.dev.as_ref().is_some_and(|d| !d.unpublished.is_empty() || !d.draining.is_empty());
                g = if poll {
                    shared.cv.wait_timeout(g, Duration::from_micros(200)).unwrap_or_else(|p| p.into_inner()).0
                } else {
                    shared.cv.wait(g).unwrap_or_else(|p| p.into_inner())
                };
            }
        };
        // ---- pack into the staging ring and issue the H2D (outside the lock) ----
        let k = rr;
        rr = (rr + 1) % staging.len();
        let res: Result<Arc<Event>> = (|| {
            // integrator: direct DMA from an already-packed pinned record (no staging copy)
            if let Some(src) = store.host_contiguous(id) {
                let ev = Arc::new(Event::new()?);
                memcpy_h2d(base.offset(slot * layout.total), src, layout.total, &stream)?;
                ev.record(&stream)?;
                return Ok(ev);
            }
            if let Some(e) = last[k].take() {
                e.synchronize()?;
            }
            store.pack_expert(id, &mut staging[k].as_mut_slice()[..layout.total]);
            let ev = Arc::new(Event::new()?);
            memcpy_h2d(base.offset(slot * layout.total), staging[k].as_ptr(), layout.total, &stream)?;
            ev.record(&stream)?;
            last[k] = Some(ev.clone());
            Ok(ev)
        })();
        let mut g = lock(shared);
        match res {
            Ok(ev) => {
                let s = &mut g.table.slots[slot];
                s.payload.state = SlotState::Ready { ev, done: false };
                s.prefetched_unused = true;
                g.note_filled(slot, id);
                g.stats.base.prefetch_issued += 1;
                g.stats.base.bytes_h2d += g.slot_bytes;
                shared.cv.notify_all();
            }
            Err(e) => {
                g.table.slots[slot].payload = GpuSlot::default();
                g.table.release(slot);
                shared.cv.notify_all();
                return Err(e);
            }
        }
    }
}

impl ExpertCache for GpuExpertCache {
    fn get(&mut self, id: ExpertId) -> Option<ResidentExpert> {
        let mut g = lock(&self.shared);
        loop {
            let Some(i) = g.table.lookup(id) else {
                g.stats.base.misses += 1;
                return None;
            };
            match &g.table.slots[i].payload.state {
                SlotState::Loading => {
                    // being packed/issued right now (<1 ms): wait for the event to exist
                    g = self.shared.cv.wait(g).unwrap_or_else(|p| p.into_inner());
                }
                SlotState::Ready { ev, done } => {
                    let (ev, done) = (ev.clone(), *done);
                    let now = g.now();
                    g.stats.base.hits += 1;
                    let s = &mut g.table.slots[i];
                    s.protect_until = s.protect_until.max(now);
                    if s.prefetched_unused {
                        s.prefetched_unused = false;
                        g.stats.base.prefetch_useful += 1;
                    }
                    drop(g);
                    return Some(self.resident_of(i, &ev, done));
                }
                SlotState::Empty => unreachable!("mapped slot is empty"),
            }
        }
    }

    fn prefetch(&mut self, hints: &[(ExpertId, f32)]) {
        let mut g = lock(&self.shared);
        let now = g.now();
        let min_p = g.cfg.min_prefetch_prob;
        let cap = g.cfg.prefetch_queue_cap.max(1);
        for &(id, p) in hints {
            if p < min_p || id.layer as usize >= g.num_layers {
                continue;
            }
            let target = g.clock.target(id.layer as usize);
            if target <= now {
                continue;
            }
            if let Some(i) = g.table.lookup(id) {
                let s = &mut g.table.slots[i];
                s.protect_until = s.protect_until.max(target);
                g.stats.prefetch_already_resident += 1;
                continue;
            }
            if let Some(j) = g.queue.iter_mut().find(|j| j.id == id) {
                j.prob = j.prob.max(p);
                j.target = j.target.min(target);
                continue;
            }
            g.queue.push(Job { id, prob: p, target });
            if g.queue.len() > cap {
                g.drop_stale();
                if g.queue.len() > cap {
                    // drop the lowest-priority hint
                    let (mut wi, mut wp) = (0, f32::INFINITY);
                    for (i, j) in g.queue.iter().enumerate() {
                        let pr = g.priority(j);
                        if pr < wp {
                            wp = pr;
                            wi = i;
                        }
                    }
                    g.queue.swap_remove(wi);
                    g.stats.prefetch_dropped_full += 1;
                }
            }
        }
        drop(g);
        self.shared.cv.notify_all();
    }

    fn fetch_now(&mut self, id: ExpertId, stream: &Stream) -> Result<ResidentExpert> {
        let t0 = Instant::now();
        let shared = self.shared.clone();
        let mut g = lock(&shared);
        if let Some(e) = &g.worker_error {
            bail!("moe-cache PCIe worker failed: {e}");
        }
        g.demand_pending += 1;
        enum R {
            Hit(usize, Arc<Event>, bool),
            New(usize),
        }
        let r: Result<R> = loop {
            if let Some(i) = g.table.lookup(id) {
                match &g.table.slots[i].payload.state {
                    SlotState::Ready { ev, done } => break Ok(R::Hit(i, ev.clone(), *done)),
                    SlotState::Loading => {
                        g = shared.cv.wait(g).unwrap_or_else(|p| p.into_inner());
                        continue;
                    }
                    SlotState::Empty => unreachable!(),
                }
            }
            g.queue.retain(|j| j.id != id);
            match g.alloc_slot2(None) {
                Alloc::Slot(i) => {
                    let now = g.now();
                    g.table.assign(i, id);
                    let s = &mut g.table.slots[i];
                    s.payload.state = SlotState::Loading;
                    s.protect_until = now;
                    break Ok(R::New(i));
                }
                Alloc::Draining => {
                    // device table: the victim drains once the GPU passed every dispatch enqueued so far on
                    // this stream (and the other dispatching streams' recorded epochs)
                    match g.record_epoch(stream) {
                        Ok(ev) => {
                            drop(g);
                            let w = ev.synchronize();
                            g = lock(&shared);
                            if let Err(e) = w {
                                break Err(e.into());
                            }
                        }
                        Err(e) => break Err(e),
                    }
                }
                Alloc::None => {
                    g.stats.fence_waits += 1;
                    if let Some(e) = g.blocking_event() {
                        drop(g);
                        let w = e.synchronize();
                        g = lock(&shared);
                        if let Err(e) = w {
                            break Err(e.into());
                        }
                    } else if g.any_loading() {
                        g = shared.cv.wait(g).unwrap_or_else(|p| p.into_inner());
                    } else {
                        break Err(anyhow!("no evictable expert slot (capacity {} all pinned)", g.table.capacity()));
                    }
                }
            }
        };
        let r = match r {
            Ok(r) => r,
            Err(e) => {
                g.demand_pending -= 1;
                shared.cv.notify_all();
                return Err(e);
            }
        };
        match r {
            R::Hit(i, ev, done) => {
                let now = g.now();
                let s = &mut g.table.slots[i];
                s.protect_until = s.protect_until.max(now);
                if s.prefetched_unused {
                    s.prefetched_unused = false;
                    g.stats.base.prefetch_useful += 1;
                }
                g.demand_pending -= 1;
                drop(g);
                shared.cv.notify_all();
                let re = self.resident_of(i, &ev, done);
                if let Some(e) = &re.ready {
                    stream.wait(e)?;
                }
                Ok(re)
            }
            R::New(i) => {
                drop(g);
                let res = self.issue_demand(id, i);
                let mut g = lock(&shared);
                g.demand_pending -= 1;
                let out = match res {
                    Ok(ev) => {
                        g.table.slots[i].payload.state = SlotState::Ready { ev: ev.clone(), done: false };
                        g.note_filled(i, id);
                        g.stats.demand_fetches += 1;
                        g.stats.base.bytes_h2d += g.slot_bytes;
                        g.stats.demand_issue_us += t0.elapsed().as_micros() as u64;
                        Ok(ev)
                    }
                    Err(e) => {
                        g.table.slots[i].payload = GpuSlot::default();
                        g.table.release(i);
                        Err(e)
                    }
                };
                drop(g);
                shared.cv.notify_all();
                let ev = out?;
                stream.wait(&ev)?;
                Ok(ResidentExpert { dev: self.layout.dev_view(self.slot_ptr(i)), ready: Some(ev) })
            }
        }
    }

    fn mark_in_use(&mut self, ids: &[ExpertId], done: Arc<Event>) {
        let mut g = lock(&self.shared);
        for &id in ids {
            if let Some(i) = g.table.lookup(id) {
                let f = &mut g.table.slots[i].payload.fences;
                f.retain(|e| !e.is_done());
                f.push(done.clone());
            }
        }
    }

    fn observe(&mut self, layer: usize, routing: &Routing) {
        let mut g = lock(&self.shared);
        g.clock.advance(layer);
        let tick = g.clock.token;
        g.lfu.set_tick(tick);
        for &e in &routing.ids {
            g.lfu.touch(ExpertId::new(layer, e as usize), 1.0);
        }
        g.drop_stale();
        if g.dev.is_some() {
            g.publish_ready();
            g.reclaim_drained();
        }
    }

    fn stats(&self) -> CacheStats {
        self.ext_stats().base
    }
}

impl GpuExpertCache {
    /// Device dispatch does not call `get`: its caller reports the lookups (hits = experts found resident by the
    /// device, misses = experts computed elsewhere). `hit_ids` also feed the prefetch-usefulness counter.
    pub fn add_lookup_stats(&self, layer: usize, hit_ids: &[u16], misses: u64) {
        let mut g = lock(&self.shared);
        g.stats.base.hits += hit_ids.len() as u64;
        g.stats.base.misses += misses;
        for &e in hit_ids {
            if let Some(i) = g.table.lookup(ExpertId::new(layer, e as usize)) {
                let s = &mut g.table.slots[i];
                if s.prefetched_unused {
                    s.prefetched_unused = false;
                    g.stats.base.prefetch_useful += 1;
                }
            }
        }
    }
}

impl Drop for GpuExpertCache {
    fn drop(&mut self) {
        {
            let mut g = lock(&self.shared);
            g.shutdown = true;
        }
        self.shared.cv.notify_all();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        let _ = self.demand_stream.synchronize();
        // pool / staging buffers are freed after all their copies completed
    }
}
