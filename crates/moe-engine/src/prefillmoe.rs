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
//!   `min(staging_slots, free VRAM - margin)`. Round 7: when that is short (VRAM is full at 256K, so pre-staging
//!   never ran), the rest is borrowed from the expert cache (lowest-LFU slots, MTP layer excluded) and given back,
//!   with the evicted experts reloaded, at the first decode step (`release_stage`). 256K prefill 149 s -> 122 s.
//! * Row order: residents first, then the others ascending, whatever was pre-staged (bit-identical to no
//!   pre-staging; before round 7 pre-staged experts went first in copy order, which changed the scatter-add order).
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
}

/// where a routed expert's weights come from
enum Src {
    Res(ExpertDev),
    /// pre-stage slot
    Pre(usize),
    /// on-demand ring
    Stream,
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
    /// round 7: expert-cache slots borrowed for the pre-stage pool (VRAM is full at 256K), and the device
    /// address of every staging slot (borrowed first, then the own buffer)
    lent: Vec<usize>,
    /// experts the lent slots held: loaded back when the slots are returned (decode keeps its resident set)
    lent_ids: Vec<ExpertId>,
    slot_ptrs: Vec<DevPtr>,
    /// borrow cache slots when free VRAM cannot hold `staging_slots` (MOE_PF_LEND=0: off)
    pub lend: bool,
    /// row order as before round 7 (residents first; MOE_PF_ORDER=canonical: ascending ids, cache-state independent)
    pub legacy_order: bool,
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
            lent: Vec::new(),
            lent_ids: Vec::new(),
            slot_ptrs: Vec::new(),
            lend: std::env::var("MOE_PF_LEND").map(|v| v != "0").unwrap_or(true),
            legacy_order: !std::env::var("MOE_PF_ORDER").is_ok_and(|v| v == "canonical"),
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
        if !self.lent.is_empty() {
            let mut c = self.cache.0.lock();
            c.return_slots(&self.lent);
            self.lent.clear();
            // reload the evicted experts (most valuable first) unless prefill warming brought them back
            for &id in self.lent_ids.iter().rev() {
                if !c.is_resident(id) {
                    c.fetch_now(id, &self.copy)?;
                }
            }
            drop(c);
            self.lent_ids.clear();
            self.copy.synchronize()?;
            moe_api::cuda::device_synchronize()?;
        }
        self.slot_ptrs.clear();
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
        let own = self.want_slots.min(fit).max(ring);
        self.stage = Some(DeviceBuffer::new(own * self.lay.total)?);
        if self.lend && self.prestage && own < self.want_slots {
            // no device dispatch may still read the victims' table entries
            moe_api::cuda::device_synchronize()?;
            (self.lent, self.lent_ids) = self.cache.0.lock().lend_slots(self.want_slots - own, self.num_main);
        }
        self.slot_ptrs.clear();
        {
            let c = self.cache.0.lock();
            for &i in &self.lent {
                self.slot_ptrs.push(c.slot_ptr(i));
            }
        }
        let base = self.stage.as_ref().unwrap().ptr();
        for i in 0..own {
            self.slot_ptrs.push(base.offset(i * self.lay.total));
        }
        let slots = self.slot_ptrs.len();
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
        if std::env::var_os("MOE_PF_DEBUG").is_some() {
            eprintln!("[pf] staging: free {:.0} MB, margin {:.0} MB, slots {slots} ({} lent from the cache, pre-stage {}, ring {ring})", free as f64 / 1e6, self.margin_bytes as f64 / 1e6, self.lent.len(), self.pre_cap);
        }
        Ok(())
    }

    fn slot_ptr(&self, slot: usize) -> DevPtr {
        self.slot_ptrs[slot]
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
        // Round 7: row / launch order. The scatter-add order fixes the output bits, and FP8 re-quantization turns
        // any reordering into visible drift. Default: the order before round 7 (all residents in one group, then
        // every other expert ascending, `batch` per group, whether pre-staged or streamed), so pre-staging does not
        // change any bit. MOE_PF_ORDER=canonical: every routed expert ascending, `batch` per group, which makes the
        // prefill independent of the cache state (cache size, borrowed slots, prefetch timing). Note: the cache
        // state changes the outputs anyway (base binary, --vram-cache-gb 7.0 vs default: spec ids differ).
        let legacy = self.legacy_order;
        // (expert, source)
        let mut items: Vec<(usize, Src)> = Vec::new();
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
                let id = ExpertId::new(layer, e);
                match c.get(id) {
                    Some(r) => {
                        if let Some(ev) = &r.ready {
                            stream.wait(ev)?;
                        }
                        items.push((e, Src::Res(r.dev)));
                        res_ids.push(id);
                    }
                    None if pre_slot[e] != usize::MAX => items.push((e, Src::Pre(pre_slot[e]))),
                    None => items.push((e, Src::Stream)),
                }
            }
        }
        let n_res = res_ids.len();
        let n_pre = items.iter().filter(|x| matches!(x.1, Src::Pre(_))).count();
        let n_str = items.len() - n_res - n_pre;
        if legacy {
            // stable: residents first, each part ascending
            items.sort_by_key(|x| !matches!(x.1, Src::Res(_)));
        }
        if let Some(&(e, _)) = items.iter().find(|x| matches!(x.1, Src::Stream)) {
            if self.store.host_contiguous(ExpertId::new(layer, e)).is_none() {
                bail!("prefill MoE: the expert store has no pinned host records (use --store pinned)");
            }
        }
        // group ranges over `items`
        let mut granges: Vec<std::ops::Range<usize>> = Vec::new();
        {
            let mut i = 0;
            if legacy && n_res > 0 {
                granges.push(0..n_res);
                i = n_res;
            }
            while i < items.len() {
                let j = (i + self.batch).min(items.len());
                granges.push(i..j);
                i = j;
            }
        }
        let order: Vec<usize> = items.iter().map(|x| x.0).collect();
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
        // a group with streamed members gets the next ring slot group (member j -> ring slot j of it)
        let mut ring_of: Vec<Option<usize>> = vec![None; granges.len()];
        {
            let mut rg = 0;
            for (gi, r) in granges.iter().enumerate() {
                if items[r.clone()].iter().any(|x| matches!(x.1, Src::Stream)) {
                    ring_of[gi] = Some(rg);
                    rg += 1;
                }
            }
        }
        // ---- weight sets + tile tables
        let mut sets: Vec<G8Set> = Vec::with_capacity(items.len());
        let mut down_sets: Vec<G8Set> = Vec::with_capacity(items.len());
        for (gi, r) in granges.iter().enumerate() {
            for i in r.clone() {
                let (a, d) = match &items[i].1 {
                    Src::Res(d) => (
                        G8Set { w0: d.gate.data.as_ptr(), s0: d.gate.scale_inv.as_ptr(), w1: d.up.data.as_ptr(), s1: d.up.scale_inv.as_ptr() },
                        G8Set { w0: d.down.data.as_ptr(), s0: d.down.scale_inv.as_ptr(), w1: std::ptr::null(), s1: std::ptr::null() },
                    ),
                    Src::Pre(ps) => self.sets_of(self.slot_ptr(*ps)),
                    Src::Stream => self.sets_of(self.slot_ptr(ring0 + (ring_of[gi].unwrap() % self.groups) * self.batch + (i - r.start))),
                };
                sets.push(a);
                down_sets.push(d);
            }
        }
        let (bm_s, bm_d) = (gpu::g8_bm(ffi::G8_SILU_Q), gpu::g8_bm(ffi::G8_SCATTER));
        let mut tiles: Vec<G8Tile> = Vec::new();
        let mut groups: Vec<Group> = Vec::new();
        for r in &granges {
            let mut g = Group { silu: (0, 0), scat: (0, 0) };
            for (bm, which) in [(bm_s, 0), (bm_d, 1)] {
                let start = tiles.len();
                for si in r.clone() {
                    let e = order[si];
                    let mut rr = 0;
                    while rr < count[e] {
                        let rows = (count[e] - rr).min(bm);
                        tiles.push(G8Tile { row0: (off[e] + rr) as i32, rows: rows as i32, set: si as i32, pad: 0 });
                        rr += rows;
                    }
                }
                if which == 0 {
                    g.silu = (start, tiles.len() - start);
                } else {
                    g.scat = (start, tiles.len() - start);
                }
            }
            groups.push(g);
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
        // groups in order: wait for the pre-stage batches of pre-staged members; streamed members are copied into
        // a ring slot group by the copy stream (behind this layer's pre-stage copies)
        for (gi, r) in granges.iter().enumerate() {
            let m = &items[r.clone()];
            let mut waited: Vec<usize> = Vec::new();
            for x in m {
                if let Src::Pre(ps) = x.1 {
                    let b = ps / self.batch;
                    if !waited.contains(&b) {
                        stream.wait(&self.pre_ready[b])?;
                        waited.push(b);
                    }
                }
            }
            let sg = ring_of[gi].map(|q| q % self.groups);
            if let Some(sg) = sg {
                if self.free_used[sg] {
                    self.copy.wait(&self.free[sg])?;
                }
                for (j, x) in m.iter().enumerate() {
                    if matches!(x.1, Src::Stream) {
                        let src = self.store.host_contiguous(ExpertId::new(layer, x.0)).unwrap();
                        memcpy_h2d(self.slot_ptr(ring0 + sg * self.batch + j), src, self.lay.total, &self.copy)?;
                    }
                }
                self.ready[sg].record(&self.copy)?;
                stream.wait(&self.ready[sg])?;
            }
            launch(&groups[gi], stream)?;
            if let Some(sg) = sg {
                self.free[sg].record(stream)?;
                self.free_used[sg] = true;
            }
        }
        self.done.record(stream)?;
        if !res_ids.is_empty() {
            let f = self.fence[self.fence_next].clone();
            self.fence_next = (self.fence_next + 1) % self.fence.len();
            f.record(stream)?;
            self.cache.0.lock().mark_in_use(&res_ids, f);
        }
        // ---- cache warming hints: the most used staged experts
        if self.warm_per_layer > 0 && n_pre + n_str > 0 {
            // ascending expert order (stable sort below keeps ties in it)
            let mut nr: Vec<usize> = items.iter().filter(|x| !matches!(x.1, Src::Res(_))).map(|x| x.0).collect();
            nr.sort_unstable();
            let mut w: Vec<(ExpertId, f32)> = nr.iter().copied().map(|e| (ExpertId::new(layer, e), count[e] as f32 / t as f32)).collect();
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
        st.resident_experts += n_res as u64;
        st.prestaged_experts += n_pre as u64;
        st.streamed_experts += n_str as u64;
        st.streamed_bytes += (n_str * self.lay.total) as u64;
        st.host_s += t0.elapsed().as_secs_f64();
        Ok(())
    }
}
