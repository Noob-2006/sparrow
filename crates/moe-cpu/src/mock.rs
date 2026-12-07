//! Mocks of the traits M2 consumes (M1's ExpertStore / GpuExpertKernels, M3's ExpertCache),
//! a synthetic FP8 expert generator and an f32 reference implementation.
use crate::ffi;
use crate::fp8::{dequant_matrix, f32_to_fp8};
use anyhow::{Result, anyhow, ensure};
use moe_api::cuda::{DeviceBuffer, Event, Stream, memcpy_h2d};
use moe_api::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Small deterministic RNG (xorshift64*).
#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Synthetic FP8 experts in the canonical `ExpertSlotLayout`, all in one host buffer.
/// Weights look like a real checkpoint: per 128x128 block, values ~ N(0, sigma) quantized to E4M3
/// with scale_inv = block_amax / 448 (sigma varies per block).
pub struct SyntheticExpertStore {
    layout: ExpertSlotLayout,
    n_layers: usize,
    n_experts: usize,
    data: Vec<u8>,
}

impl SyntheticExpertStore {
    pub fn new(n_layers: usize, n_experts: usize, hidden: usize, inter: usize, seed: u64) -> Self {
        let layout = ExpertSlotLayout::new(hidden, inter);
        let n = n_layers * n_experts;
        let mut data = vec![0u8; n * layout.total];
        // table of E4M3 codes of N(0,1)*448/4 (clipped): fast realistic sampling
        let mut rng = Rng::new(seed ^ 0xABCD);
        let codes: Vec<u8> = (0..65536).map(|_| f32_to_fp8((rng.normal() * 112.0).clamp(-448.0, 448.0))).collect();
        let codes = &codes;
        let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8).min(16);
        let per = n.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in data.chunks_mut(per * layout.total).enumerate() {
                s.spawn(move || {
                    for (k, rec) in chunk.chunks_mut(layout.total).enumerate() {
                        let idx = ci * per + k;
                        let mut r = Rng::new(seed.wrapping_add(idx as u64 * 7919));
                        fill_expert(rec, &layout, &mut r, codes);
                    }
                });
            }
        });
        Self { layout, n_layers, n_experts, data }
    }
    fn rec(&self, id: ExpertId) -> &[u8] {
        let i = id.layer as usize * self.n_experts + id.expert as usize;
        assert!(i < self.n_layers * self.n_experts, "expert {id:?} out of range");
        &self.data[i * self.layout.total..(i + 1) * self.layout.total]
    }
}

fn fill_expert(rec: &mut [u8], l: &ExpertSlotLayout, r: &mut Rng, codes: &[u8]) {
    let m = l.hidden * l.inter;
    for b in rec[..3 * m].iter_mut() {
        *b = codes[(r.next_u64() >> 48) as usize];
    }
    // scale_inv: amax(N(0,sigma)) / 448 with amax ~ 4 sigma; sigma in [0.01, 0.04] (gate/up) / smaller for down
    let ns = l.hidden.div_ceil(BLOCK) * l.inter.div_ceil(BLOCK);
    for (mi, off) in [l.gate_s_off, l.up_s_off, l.down_s_off].into_iter().enumerate() {
        for k in 0..ns {
            let sigma = if mi < 2 { 0.01 + 0.03 * r.uniform() } else { 0.005 + 0.02 * r.uniform() };
            let s = sigma * 4.0 / 448.0;
            rec[off + 4 * k..off + 4 * k + 4].copy_from_slice(&(s as f32).to_le_bytes());
        }
    }
}

impl ExpertStore for SyntheticExpertStore {
    fn expert_host(&self, id: ExpertId) -> ExpertHost {
        unsafe { self.layout.host_view(self.rec(id).as_ptr()) }
    }
    fn pack_expert(&self, id: ExpertId, dst: &mut [u8]) {
        dst[..self.layout.total].copy_from_slice(self.rec(id));
    }
    fn layout(&self) -> ExpertSlotLayout {
        self.layout
    }
    fn num_moe_layers(&self) -> usize {
        self.n_layers
    }
    fn num_experts(&self) -> usize {
        self.n_experts
    }
}

// ───────────────────────────── f32 reference ─────────────────────────────

/// f32 (f64-accumulated) reference of Σ work(t,e,w): w * down(silu(gate x_t) * up x_t) over FP8-dequantized weights.
pub fn reference_moe(store: &dyn ExpertStore, layer: usize, n_tokens: usize, x: &[f32], work: &[ExpertWork]) -> Vec<f32> {
    let l = store.layout();
    let (h, i) = (l.hidden, l.inter);
    let mut out = vec![0f32; n_tokens * h];
    let mut cache: HashMap<u16, (Vec<f32>, Vec<f32>, Vec<f32>)> = HashMap::new();
    for w in work {
        let (g, u, d) = cache.entry(w.expert).or_insert_with(|| {
            let e = store.expert_host(ExpertId::new(layer, w.expert as usize));
            unsafe { (dequant_matrix(&e.gate), dequant_matrix(&e.up), dequant_matrix(&e.down)) }
        });
        let xt = &x[w.token as usize * h..(w.token as usize + 1) * h];
        let hv: Vec<f64> = (0..i)
            .map(|r| {
                let gs: f64 = g[r * h..(r + 1) * h].iter().zip(xt).map(|(a, b)| *a as f64 * *b as f64).sum();
                let us: f64 = u[r * h..(r + 1) * h].iter().zip(xt).map(|(a, b)| *a as f64 * *b as f64).sum();
                gs / (1.0 + (-gs).exp()) * us
            })
            .collect();
        let o = &mut out[w.token as usize * h..(w.token as usize + 1) * h];
        for r in 0..h {
            let s: f64 = d[r * i..(r + 1) * i].iter().zip(&hv).map(|(a, b)| *a as f64 * b).sum();
            o[r] += (w.weight as f64 * s) as f32;
        }
    }
    out
}

pub fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

/// Random top-k routing (distinct experts per token, softmax-like weights summing to 1).
pub fn random_routing(rng: &mut Rng, n_tokens: usize, top_k: usize, n_experts: usize) -> Routing {
    let mut ids = Vec::with_capacity(n_tokens * top_k);
    let mut weights = Vec::with_capacity(n_tokens * top_k);
    for _ in 0..n_tokens {
        let mut sel: Vec<u16> = Vec::new();
        while sel.len() < top_k {
            let e = (rng.next_u64() % n_experts as u64) as u16;
            if !sel.contains(&e) {
                sel.push(e);
            }
        }
        let raw: Vec<f32> = (0..top_k).map(|_| rng.uniform() + 0.05).collect();
        let s: f32 = raw.iter().sum();
        ids.extend(sel);
        weights.extend(raw.iter().map(|v| v / s));
    }
    Routing { n_tokens, top_k, ids, weights }
}

pub fn routing_to_work(r: &Routing) -> Vec<ExpertWork> {
    let mut v = Vec::with_capacity(r.ids.len());
    for t in 0..r.n_tokens {
        let (ids, ws) = r.token(t);
        for (e, w) in ids.iter().zip(ws) {
            v.push(ExpertWork { token: t as u32, expert: *e, weight: *w });
        }
    }
    v
}

// ───────────────────────────── mock GPU expert kernels ─────────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct RefItem {
    gate: u64,
    gate_s: u64,
    up: u64,
    up_s: u64,
    down: u64,
    down_s: u64,
    token: i32,
    weight: f32,
}

/// `GpuExpertKernels` over a simple reference CUDA kernel (warp-per-row FP8 dequant GEMV).
pub struct MockGpuExpertKernels {
    hidden: usize,
    inter: usize,
    /// grow-only device scratch (descriptor array, intermediate h); stream-ordered reuse
    scratch: Mutex<(Option<DeviceBuffer>, Option<DeviceBuffer>)>,
}
impl MockGpuExpertKernels {
    pub fn new(hidden: usize, inter: usize) -> Self {
        assert_eq!(unsafe { ffi::moe_cpu_cuda_ref_item_size() }, std::mem::size_of::<RefItem>());
        Self { hidden, inter, scratch: Mutex::new((None, None)) }
    }
}
impl GpuExpertKernels for MockGpuExpertKernels {
    fn run(&self, x: &Hidden, out_f32: DevPtr, items: &[(ExpertWork, ExpertDev)], stream: &Stream) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        ensure!(x.dim == self.hidden);
        let host: Vec<RefItem> = items
            .iter()
            .map(|(w, d)| RefItem {
                gate: d.gate.data.0,
                gate_s: d.gate.scale_inv.0,
                up: d.up.data.0,
                up_s: d.up.scale_inv.0,
                down: d.down.data.0,
                down_s: d.down.scale_inv.0,
                token: w.token as i32,
                weight: w.weight,
            })
            .collect();
        let bytes = std::mem::size_of_val(host.as_slice());
        let mut sc = self.scratch.lock().unwrap();
        if sc.0.as_ref().is_none_or(|b| b.len() < bytes) {
            sc.0 = Some(DeviceBuffer::new(bytes * 2)?);
        }
        let hb = items.len() * self.inter * 4;
        if sc.1.as_ref().is_none_or(|b| b.len() < hb) {
            sc.1 = Some(DeviceBuffer::new(hb * 2)?);
        }
        let (dbuf, hbuf) = (sc.0.as_ref().unwrap(), sc.1.as_ref().unwrap());
        memcpy_h2d(dbuf.ptr(), host.as_ptr() as *const u8, bytes, stream)?;
        let rc = unsafe {
            ffi::moe_cpu_cuda_ref_experts(
                dbuf.ptr().as_ptr(),
                items.len() as i32,
                x.ptr.as_ptr(),
                self.hidden as i32,
                self.inter as i32,
                hbuf.ptr().as_mut_ptr(),
                out_f32.as_mut_ptr(),
                stream.raw(),
            )
        };
        ensure!(rc == 0, "ref expert kernel launch failed: {rc}");
        Ok(())
    }
}

// ───────────────────────────── mock expert cache ─────────────────────────────

/// `ExpertCache` mock: one DeviceBuffer per resident expert, LRU eviction honoring in-use fences.
pub struct MockExpertCache {
    store: Arc<dyn ExpertStore>,
    capacity: usize,
    slots: HashMap<ExpertId, (DeviceBuffer, u64)>,
    in_use: HashMap<ExpertId, Arc<Event>>,
    tick: u64,
    stats: CacheStats,
    pub observed: Vec<(usize, usize)>,
    pub prefetch_hints: usize,
    staging: Mutex<Vec<u8>>,
}

impl MockExpertCache {
    pub fn new(store: Arc<dyn ExpertStore>, capacity: usize) -> Self {
        let total = store.layout().total;
        Self {
            store,
            capacity,
            slots: HashMap::new(),
            in_use: HashMap::new(),
            tick: 0,
            stats: CacheStats { capacity, ..Default::default() },
            observed: Vec::new(),
            prefetch_hints: 0,
            staging: Mutex::new(vec![0u8; total]),
        }
    }
    /// Make experts resident up front (synchronously).
    pub fn preload(&mut self, ids: &[ExpertId], stream: &Stream) -> Result<()> {
        for &id in ids {
            self.load(id, stream)?;
        }
        stream.synchronize()?;
        Ok(())
    }
    pub fn is_resident(&self, id: ExpertId) -> bool {
        self.slots.contains_key(&id)
    }
    fn load(&mut self, id: ExpertId, stream: &Stream) -> Result<DevPtr> {
        if let Some((b, t)) = self.slots.get_mut(&id) {
            self.tick += 1;
            *t = self.tick;
            return Ok(b.ptr());
        }
        while self.slots.len() >= self.capacity {
            // evict LRU among experts not fenced by unfinished work
            let victim = self
                .slots
                .iter()
                .filter(|(k, _)| self.in_use.get(*k).is_none_or(|e| e.is_done()))
                .min_by_key(|(_, (_, t))| *t)
                .map(|(k, _)| *k)
                .ok_or_else(|| anyhow!("mock cache full of in-use experts"))?;
            self.slots.remove(&victim);
            self.in_use.remove(&victim);
        }
        let total = self.store.layout().total;
        let buf = DeviceBuffer::new(total)?;
        {
            let mut st = self.staging.lock().unwrap();
            self.store.pack_expert(id, &mut st);
            buf.upload(&st[..total], stream)?;
            stream.synchronize()?;
        }
        self.stats.bytes_h2d += total as u64;
        self.tick += 1;
        let p = buf.ptr();
        self.slots.insert(id, (buf, self.tick));
        self.stats.resident = self.slots.len();
        Ok(p)
    }
}

impl ExpertCache for MockExpertCache {
    fn get(&mut self, id: ExpertId) -> Option<ResidentExpert> {
        let layout = self.store.layout();
        match self.slots.get_mut(&id) {
            Some((b, t)) => {
                self.tick += 1;
                *t = self.tick;
                self.stats.hits += 1;
                Some(ResidentExpert { dev: layout.dev_view(b.ptr()), ready: None })
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }
    fn prefetch(&mut self, hints: &[(ExpertId, f32)]) {
        self.prefetch_hints += hints.len();
    }
    fn fetch_now(&mut self, id: ExpertId, stream: &Stream) -> Result<ResidentExpert> {
        let p = self.load(id, stream)?;
        Ok(ResidentExpert { dev: self.store.layout().dev_view(p), ready: None })
    }
    fn mark_in_use(&mut self, ids: &[ExpertId], done: Arc<Event>) {
        for id in ids {
            self.in_use.insert(*id, done.clone());
        }
    }
    fn observe(&mut self, layer: usize, routing: &Routing) {
        self.observed.push((layer, routing.n_tokens));
    }
    fn stats(&self) -> CacheStats {
        self.stats.clone()
    }
}
