//! Prefill MoE (T >= `min_tokens`): tokens grouped per expert, FP8 tensor-core grouped GEMMs
//! (moe-core `gemm8`: gate/up + SiLU + FP8 re-quantization, then down with a weighted scatter-add).
//!
//! * Experts resident in the VRAM cache (M3) are used in place (one grouped launch pair for all of them).
//! * Pre-staging: right after layer L's launches, the non-resident experts layer L+1 is predicted to use (its
//!   routing counts of the previous pass, most-used first) are copied from the pinned host copy
//!   (`ExpertStore::host_contiguous`) into the staging pool on a separate copy stream. These copies overlap
//!   layer L+1's dense part (attention / DeltaNet / shared expert), which otherwise leaves PCIe idle.
//! * Every other expert the routing needs is streamed on demand into a small ring of staging slots, `batch`
//!   experts per group, and computed as soon as its group has landed.
//! * Staged experts are not inserted into the cache (the decode-tuned hot set stays intact); instead the most
//!   used ones are given to the cache as prefetch hints (`warm_per_layer`).
//! * The staging pool is allocated at the first call (after the rest of the engine has its VRAM), sized
//!   `min(staging_slots, free VRAM - margin)`.
//! * Activations are quantized per (row, 128 columns) to FP8 (W8A8 block scheme of FP8 checkpoints).
use crate::adapters::SharedCache;
use anyhow::{Result, bail};
use moe_api::cuda::{DevPtr, DeviceBuffer, Event, PinnedBuffer, Stream, memcpy_h2d};
use moe_api::*;
use moe_core::ffi::{self, G8Args, G8Set, G8Tile};
use moe_core::gpu::{self, Q8};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Default)]
pub struct PrefillMoeStats {
    pub calls: u64,
    pub tokens: u64,
    pub resident_experts: u64,
    /// used from the pre-staged pool / streamed on demand
    pub prestaged_experts: u64,
    pub streamed_experts: u64,
    /// pre-staged but not routed to
    pub prestage_wasted: u64,
    /// H2D bytes (pre-staged + streamed)
    pub streamed_bytes: u64,
    pub staging_slots: u64,
    /// host time inside forward (enqueue only; the GPU runs asynchronously)
    pub host_s: f64,
}

struct PreStaged {
    layer: usize,
    /// expert id per pre-stage slot
    experts: Vec<usize>,
}

struct Group {
    silu: (usize, usize),
    scat: (usize, usize),
    /// pre-stage batch whose copy the compute stream waits on
    wait: Option<usize>,
}

pub struct PrefillMoe {
    cache: SharedCache,
    store: Arc<dyn ExpertStore>,
    lay: ExpertSlotLayout,
    hidden: usize,
    inter: usize,
    pub min_tokens: usize,
    /// after each call, hint the cache to fetch this many of the most-used staged experts
    pub warm_per_layer: usize,
    /// pre-stage the next layer's experts (off: on-demand streaming only)
    pub prestage: bool,
    /// VRAM left free when sizing the staging pool
    pub margin_bytes: usize,
    batch: usize,
    want_slots: usize,
    copy: Stream,
    stage: Option<DeviceBuffer>,
    pre_cap: usize,
    groups: usize,
    ready: Vec<Event>,
    free: Vec<Event>,
    free_used: Vec<bool>,
    pre_ready: Vec<Event>,
    pre: Option<PreStaged>,
    done: Event,
    last_counts: Vec<Vec<u32>>,
    num_main: usize,
    aq: DeviceBuffer,
    hq: DeviceBuffer,
    cap_rows: usize,
    meta_dev: DeviceBuffer,
    meta_pin: PinnedBuffer,
    meta_done: Event,
    meta_pending: bool,
    fence: Vec<Arc<Event>>,
    fence_next: usize,
    pub stats: PrefillMoeStats,
}

impl PrefillMoe {
    /// `staging_slots`: experts of staging VRAM wanted (pre-stage pool + on-demand ring of 2 x `batch`).
    pub fn new(cache: SharedCache, store: Arc<dyn ExpertStore>, min_tokens: usize, batch: usize, staging_slots: usize) -> Result<Self> {
        let lay = store.layout();
        if lay.hidden % 128 != 0 || lay.inter % 128 != 0 {
            bail!("prefill MoE needs expert dims that are multiples of 128");
        }
        let batch = batch.max(1);
        let mut fence = Vec::new();
        for _ in 0..8 {
            fence.push(Arc::new(Event::new()?));
        }
        let nl = store.num_moe_layers().max(1);
        Ok(Self {
            cache,
            lay,
            hidden: lay.hidden,
            inter: lay.inter,
            min_tokens,
            warm_per_layer: 16,
            prestage: true,
            margin_bytes: 768 << 20,
            batch,
            want_slots: staging_slots.max(2 * batch),
            copy: Stream::new()?,
            stage: None,
            pre_cap: 0,
            groups: 2,
            ready: Vec::new(),
            free: Vec::new(),
            free_used: Vec::new(),
            pre_ready: Vec::new(),
            pre: None,
            done: Event::new()?,
            last_counts: vec![Vec::new(); nl],
            // the MTP layer (last MoE layer) is not part of the main pass
            num_main: nl.saturating_sub(1).max(1),
            store,
            aq: DeviceBuffer::new(256)?,
            hq: DeviceBuffer::new(256)?,
            cap_rows: 0,
            meta_dev: DeviceBuffer::new(1 << 20)?,
            meta_pin: PinnedBuffer::new(1 << 20)?,
            meta_done: Event::new()?,
            meta_pending: false,
            fence,
            fence_next: 0,
            stats: PrefillMoeStats::default(),
        })
    }

    /// Free the staging pool (re-allocated by the next prefill call): decode then has its VRAM. Returns bytes freed.
    pub fn release_stage(&mut self) -> Result<usize> {
        let Some(st) = self.stage.as_ref() else { return Ok(0) };
        let n = st.len();
        self.copy.synchronize()?;
        moe_api::cuda::device_synchronize()?;
        self.stage = None;
        self.pre = None;
        self.pre_cap = 0;
        self.ready.clear();
        self.free.clear();
        self.free_used.clear();
        self.pre_ready.clear();
        Ok(n)
    }

    /// Staging VRAM (allocated, or wanted before the first call).
    pub fn staging_bytes(&self) -> usize {
        self.stage.as_ref().map(|s| s.len()).unwrap_or(self.want_slots * self.lay.total)
    }

    pub fn applies(&self, x: &Hidden) -> bool {
        x.n_tokens >= self.min_tokens && x.dim == self.hidden
    }

    fn ensure_stage(&mut self) -> Result<()> {
        if self.stage.is_some() {
            return Ok(());
        }
        let (free, _) = moe_api::cuda::mem_info()?;
        let ring = self.groups * self.batch;
        let fit = free.saturating_sub(self.margin_bytes) / self.lay.total;
        let slots = self.want_slots.min(fit).max(ring);
        self.stage = Some(DeviceBuffer::new(slots * self.lay.total)?);
        self.pre_cap = if self.prestage { slots - ring } else { 0 };
        for _ in 0..self.groups {
            self.ready.push(Event::new()?);
            self.free.push(Event::new()?);
            self.free_used.push(false);
        }
        for _ in 0..self.pre_cap.div_ceil(self.batch) {
            self.pre_ready.push(Event::new()?);
        }
        self.stats.staging_slots = slots as u64;
        Ok(())
    }

    fn slot_ptr(&self, slot: usize) -> DevPtr {
        self.stage.as_ref().unwrap().ptr().offset(slot * self.lay.total)
    }

    fn sets_of(&self, base: DevPtr) -> (G8Set, G8Set) {
        let l = &self.lay;
        (
            G8Set { w0: base.offset(l.gate_off).as_ptr(), s0: base.offset(l.gate_s_off).as_ptr(), w1: base.offset(l.up_off).as_ptr(), s1: base.offset(l.up_s_off).as_ptr() },
            G8Set { w0: base.offset(l.down_off).as_ptr(), s0: base.offset(l.down_s_off).as_ptr(), w1: std::ptr::null(), s1: std::ptr::null() },
        )
    }

    pub fn forward(&mut self, layer: usize, x: &Hidden, routing: &Routing, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let t0 = Instant::now();
        let (h, inter) = (self.hidden, self.inter);
        let t = x.n_tokens;
        let k = routing.top_k;
        let m_rows = t * k;
        let ne = self.store.num_experts();
        // ---- activation buffers first, then the staging pool from what is left
        if self.cap_rows < m_rows {
            let cap = m_rows.next_power_of_two();
            self.aq = DeviceBuffer::new(Q8::bytes(cap, h))?;
            self.hq = DeviceBuffer::new(Q8::bytes(cap, inter))?;
            self.cap_rows = cap;
        }
        self.ensure_stage()?;
        let ring0 = self.pre_cap;
        // ---- group (token, expert) items by expert
        let mut count = vec![0usize; ne];
        for &e in &routing.ids {
            count[e as usize] += 1;
        }
        let pre = self.pre.take().filter(|p| p.layer == layer);
        let mut pre_slot = vec![usize::MAX; ne];
        if let Some(p) = &pre {
            for (s, &e) in p.experts.iter().enumerate() {
                pre_slot[e] = s;
            }
            self.stats.prestage_wasted += p.experts.iter().filter(|&&e| count[e] == 0).count() as u64;
        }
        let mut resident: Vec<(usize, ExpertDev)> = Vec::new();
        let mut prestaged: Vec<(usize, usize)> = Vec::new();
        let mut streamed: Vec<usize> = Vec::new();
        let mut res_ids: Vec<ExpertId> = Vec::new();
        {
            let mut c = self.cache.0.lock();
            // one LFU touch per distinct expert (not per token): a long prompt must not pin its experts in the
            // decode cache through huge frequency counts (decode touches +1 per token and step)
            let distinct: Vec<u16> = (0..ne).filter(|&e| count[e] > 0).map(|e| e as u16).collect();
            c.observe(layer, &Routing { n_tokens: 1, top_k: distinct.len(), ids: distinct, weights: Vec::new() });
            for e in 0..ne {
                if count[e] == 0 {
                    continue;
                }
                if pre_slot[e] != usize::MAX {
                    prestaged.push((e, pre_slot[e]));
                    continue;
                }
                let id = ExpertId::new(layer, e);
                match c.get(id) {
                    Some(r) => {
                        if let Some(ev) = &r.ready {
                            stream.wait(ev)?;
                        }
                        resident.push((e, r.dev));
                        res_ids.push(id);
                    }
                    None => streamed.push(e),
                }
            }
        }
        if !streamed.is_empty() && self.store.host_contiguous(ExpertId::new(layer, streamed[0])).is_none() {
            bail!("prefill MoE: the expert store has no pinned host records (use --store pinned)");
        }
        // pre-staged experts in slot order (grouped by their copy batch)
        prestaged.sort_by_key(|p| p.1);
        // row order: resident, pre-staged, streamed
        let order: Vec<usize> = resident.iter().map(|r| r.0).chain(prestaged.iter().map(|p| p.0)).chain(streamed.iter().copied()).collect();
        let mut off = vec![0usize; ne];
        let mut acc = 0;
        for &e in &order {
            off[e] = acc;
            acc += count[e];
        }
        debug_assert_eq!(acc, m_rows);
        let mut perm = vec![0i32; m_rows];
        let mut wt = vec![0f32; m_rows];
        {
            let mut fill = off.clone();
            for tk in 0..t {
                let (ids, ws) = routing.token(tk);
                for j in 0..k {
                    let e = ids[j] as usize;
                    perm[fill[e]] = tk as i32;
                    wt[fill[e]] = ws[j];
                    fill[e] += 1;
                }
            }
        }
        // ---- weight sets + tile tables
        let mut sets: Vec<G8Set> = resident.iter().map(|(_, d)| G8Set { w0: d.gate.data.as_ptr(), s0: d.gate.scale_inv.as_ptr(), w1: d.up.data.as_ptr(), s1: d.up.scale_inv.as_ptr() }).collect();
        let mut down_sets: Vec<G8Set> = resident.iter().map(|(_, d)| G8Set { w0: d.down.data.as_ptr(), s0: d.down.scale_inv.as_ptr(), w1: std::ptr::null(), s1: std::ptr::null() }).collect();
        for &(_, s) in &prestaged {
            let (a, b) = self.sets_of(self.slot_ptr(s));
            sets.push(a);
            down_sets.push(b);
        }
        let nbatches = streamed.len().div_ceil(self.batch);
        for i in 0..streamed.len() {
            let (b, j) = (i / self.batch, i % self.batch);
            let (a, d) = self.sets_of(self.slot_ptr(ring0 + (b % self.groups) * self.batch + j));
            sets.push(a);
            down_sets.push(d);
        }
        let (bm_s, bm_d) = (gpu::g8_bm(ffi::G8_SILU_Q), gpu::g8_bm(ffi::G8_SCATTER));
        let mut tiles: Vec<G8Tile> = Vec::new();
        let mut groups: Vec<Group> = Vec::new();
        let push_group = |experts: std::ops::Range<usize>, wait: Option<usize>, tiles: &mut Vec<G8Tile>| {
            let mut g = Group { silu: (0, 0), scat: (0, 0), wait };
            for (bm, which) in [(bm_s, 0), (bm_d, 1)] {
                let start = tiles.len();
                for si in experts.clone() {
                    let e = order[si];
                    let mut r = 0;
                    while r < count[e] {
                        let rows = (count[e] - r).min(bm);
                        tiles.push(G8Tile { row0: (off[e] + r) as i32, rows: rows as i32, set: si as i32, pad: 0 });
                        r += rows;
                    }
                }
                if which == 0 {
                    g.silu = (start, tiles.len() - start);
                } else {
                    g.scat = (start, tiles.len() - start);
                }
            }
            g
        };
        if !resident.is_empty() {
            groups.push(push_group(0..resident.len(), None, &mut tiles));
        }
        {
            // one group per pre-stage copy batch
            let a = resident.len();
            let mut i = 0;
            while i < prestaged.len() {
                let b = prestaged[i].1 / self.batch;
                let mut j = i;
                while j < prestaged.len() && prestaged[j].1 / self.batch == b {
                    j += 1;
                }
                groups.push(push_group(a + i..a + j, Some(b), &mut tiles));
                i = j;
            }
        }
        let n_first = groups.len();
        for b in 0..nbatches {
            let a = resident.len() + prestaged.len() + b * self.batch;
            groups.push(push_group(a..(a + self.batch).min(order.len()), None, &mut tiles));
        }
        // ---- meta upload: [perm][wt][sets][down_sets][tiles]
        let setb = std::mem::size_of::<G8Set>();
        let al = |n: usize| n.div_ceil(256) * 256;
        let o_wt = al(m_rows * 4);
        let o_sets = o_wt + al(m_rows * 4);
        let o_dsets = o_sets + al(sets.len() * setb);
        let o_tiles = o_dsets + al(down_sets.len() * setb);
        let total = o_tiles + tiles.len() * std::mem::size_of::<G8Tile>();
        if self.meta_pending {
            self.meta_done.synchronize()?;
            self.meta_pending = false;
        }
        if self.meta_pin.len() < total {
            self.meta_pin = PinnedBuffer::new(total * 2)?;
            self.meta_dev = DeviceBuffer::new(total * 2)?;
        }
        unsafe {
            let p = self.meta_pin.as_ptr();
            std::ptr::copy_nonoverlapping(perm.as_ptr() as *const u8, p, m_rows * 4);
            std::ptr::copy_nonoverlapping(wt.as_ptr() as *const u8, p.add(o_wt), m_rows * 4);
            std::ptr::copy_nonoverlapping(sets.as_ptr() as *const u8, p.add(o_sets), sets.len() * setb);
            std::ptr::copy_nonoverlapping(down_sets.as_ptr() as *const u8, p.add(o_dsets), down_sets.len() * setb);
            std::ptr::copy_nonoverlapping(tiles.as_ptr() as *const u8, p.add(o_tiles), tiles.len() * std::mem::size_of::<G8Tile>());
        }
        let md = self.meta_dev.ptr();
        memcpy_h2d(md, self.meta_pin.as_ptr(), total, stream)?;
        self.meta_done.record(stream)?;
        self.meta_pending = true;
        // ---- activations
        let aq = Q8::view(self.aq.ptr(), self.cap_rows, h);
        let hq = Q8::view(self.hq.ptr(), self.cap_rows, inter);
        gpu::fill_f32(out_f32, 0.0, t * h, stream)?;
        gpu::quant_rows(x.ptr, x.dim, Some(md), m_rows, h, &aq, stream)?;
        let tile_ptr = |i: usize| -> *const G8Tile { md.offset(o_tiles + i * std::mem::size_of::<G8Tile>()).as_ptr() };
        let launch = |g: &Group, s: &Stream| -> Result<()> {
            let a = G8Args {
                a: aq.q.as_ptr(),
                lda: h as i32,
                sa: aq.s.as_ptr(),
                ldsa: (h / 128) as i32,
                m: m_rows as i32,
                n: inter as i32,
                k: h as i32,
                sets: md.offset(o_sets).as_ptr(),
                tiles: tile_ptr(g.silu.0),
                mode: ffi::G8_SILU_Q,
                hq: hq.q.as_mut_ptr(),
                ldh: inter as i32,
                hs: hq.s.as_mut_ptr(),
                ldhs: (inter / 128) as i32,
                ..Default::default()
            };
            gpu::gemm8(&a, g.silu.1, s)?;
            let d = G8Args {
                a: hq.q.as_ptr(),
                lda: inter as i32,
                sa: hq.s.as_ptr(),
                ldsa: (inter / 128) as i32,
                m: m_rows as i32,
                n: h as i32,
                k: inter as i32,
                sets: md.offset(o_dsets).as_ptr(),
                tiles: tile_ptr(g.scat.0),
                mode: ffi::G8_SCATTER,
                y: out_f32.as_mut_ptr(),
                ldy: h as i32,
                idx: md.as_ptr(),
                wt: md.offset(o_wt).as_ptr(),
                ..Default::default()
            };
            gpu::gemm8(&d, g.scat.1, s)
        };
        // resident and pre-staged groups
        for g in &groups[..n_first] {
            if let Some(b) = g.wait {
                stream.wait(&self.pre_ready[b])?;
            }
            launch(g, stream)?;
        }
        // on-demand groups: the copy stream fills ring slot groups, compute waits per group
        for b in 0..nbatches {
            let sg = b % self.groups;
            if self.free_used[sg] {
                self.copy.wait(&self.free[sg])?;
            }
            for j in 0..self.batch {
                let i = b * self.batch + j;
                if i >= streamed.len() {
                    break;
                }
                let src = self.store.host_contiguous(ExpertId::new(layer, streamed[i])).unwrap();
                memcpy_h2d(self.slot_ptr(ring0 + sg * self.batch + j), src, self.lay.total, &self.copy)?;
            }
            self.ready[sg].record(&self.copy)?;
            stream.wait(&self.ready[sg])?;
            launch(&groups[n_first + b], stream)?;
            self.free[sg].record(stream)?;
            self.free_used[sg] = true;
        }
        self.done.record(stream)?;
        if !res_ids.is_empty() {
            let f = self.fence[self.fence_next].clone();
            self.fence_next = (self.fence_next + 1) % self.fence.len();
            f.record(stream)?;
            self.cache.0.lock().mark_in_use(&res_ids, f);
        }
        // ---- cache warming hints: the most used staged experts
        if self.warm_per_layer > 0 && (!streamed.is_empty() || !prestaged.is_empty()) {
            let mut w: Vec<(ExpertId, f32)> = streamed.iter().copied().chain(prestaged.iter().map(|p| p.0)).map(|e| (ExpertId::new(layer, e), count[e] as f32 / t as f32)).collect();
            w.sort_by(|a, b| b.1.total_cmp(&a.1));
            w.truncate(self.warm_per_layer);
            self.cache.0.lock().prefetch(&w);
        }
        // ---- remember the routing, pre-stage the next layer of the pass
        let li = layer.min(self.last_counts.len() - 1);
        self.last_counts[li] = count.iter().map(|&c| c as u32).collect();
        if self.pre_cap > 0 && layer < self.num_main {
            let next = if layer + 1 < self.num_main { layer + 1 } else { 0 };
            let hist = &self.last_counts[next];
            let mut cand: Vec<(usize, u32)> = {
                let c = self.cache.0.lock();
                // no history yet: every expert is a candidate (big passes use nearly all of them)
                (0..ne).filter(|&e| !c.is_resident(ExpertId::new(next, e))).map(|e| (e, hist.get(e).copied().unwrap_or(1))).filter(|p| p.1 > 0).collect()
            };
            cand.sort_by(|a, b| b.1.cmp(&a.1));
            cand.truncate(self.pre_cap);
            if !cand.is_empty() {
                // the pool is reused: wait until this layer's compute (which reads pre-staged slots) is done
                self.copy.wait(&self.done)?;
                let experts: Vec<usize> = cand.iter().map(|c| c.0).collect();
                for (s, &e) in experts.iter().enumerate() {
                    let src = self.store.host_contiguous(ExpertId::new(next, e)).unwrap();
                    memcpy_h2d(self.slot_ptr(s), src, self.lay.total, &self.copy)?;
                    if (s + 1) % self.batch == 0 || s + 1 == experts.len() {
                        self.pre_ready[s / self.batch].record(&self.copy)?;
                    }
                }
                self.stats.streamed_bytes += (experts.len() * self.lay.total) as u64;
                self.pre = Some(PreStaged { layer: next, experts });
            }
        }
        let st = &mut self.stats;
        st.calls += 1;
        st.tokens += t as u64;
        st.resident_experts += resident.len() as u64;
        st.prestaged_experts += prestaged.len() as u64;
        st.streamed_experts += streamed.len() as u64;
        st.streamed_bytes += (streamed.len() * self.lay.total) as u64;
        st.host_s += t0.elapsed().as_secs_f64();
        Ok(())
    }
}
