//! Lean decode MoE path (T <= `max_tokens`): used when M1 hands over a host copy of the MoE input
//! (`MoeLayer::forward_host`), which it copies together with the routing *before* the shared expert, so
//! the CPU-miss experts can start as soon as the routing is on the host.
//!
//! Compared with M2's `HybridMoeLayer` this removes, per layer:
//! * the D2H of x queued behind the shared expert and the wait for it (`d2h_wait_s`),
//! * the hop through the CPU dispatcher thread + condvar wake-up (CPU experts run on the calling thread,
//!   after the GPU experts are queued, so they still overlap the GPU work),
//! * per-layer allocations (BTreeMap, Arc<[f32]>, result Vec, a new CUDA event per fence).
//!
//! Misses are always computed on the CPU (with T <= 8 M2's `FetchIfTokensAtLeast(12)` never fetches).
use crate::adapters::SharedCache;
use anyhow::{Result, ensure};
use moe_api::cuda::{DeviceBuffer, Event, PinnedBuffer, Stream, memcpy_h2d};
use moe_api::*;
use moe_cpu::{CpuBackend, HybridStats};
use std::sync::Arc;
use std::time::Instant;

const EV_POOL: usize = 64;

pub struct FastMoe {
    cache: SharedCache,
    gpu: Arc<dyn GpuExpertKernels>,
    cpu: Arc<CpuBackend>,
    hidden: usize,
    pub max_tokens: usize,
    xf: Vec<f32>,
    res_host: PinnedBuffer,
    res_dev: DeviceBuffer,
    res_copied: Event,
    res_pending: bool,
    /// read CPU results from pinned memory in the add kernel (MOE_FAST_NO_ZC=1 disables)
    zero_copy: bool,
    evs: Vec<Arc<Event>>,
    ev_next: usize,
    // scratch
    experts: Vec<(u16, Vec<ExpertWork>)>,
    gpu_items: Vec<(ExpertWork, ExpertDev)>,
    gpu_ids: Vec<ExpertId>,
    cpu_work: Vec<ExpertWork>,
    pub stats: HybridStats,
    /// diagnostics: (calls with CPU work, CPU experts, s before CPU start, s in CPU, s after CPU)
    pub diag: (u64, u64, f64, f64, f64),
    /// per-call section times (all calls): zero+group, lock+observe, gets, gpu.run, fence+mark
    pub sect: [f64; 5],
    /// CPU time of single-item jobs (count, s)
    pub one: (u64, f64),
    /// CPU jobs slower than 2 ms (count, s): scheduler stalls (a worker descheduled for a quantum)
    pub slow: (u64, f64),
    one_lat: Vec<f32>,
}

impl Drop for FastMoe {
    fn drop(&mut self) {
        if std::env::var_os("MOE_FAST_STATS").is_some() {
            let (n, e, a, b, c) = self.diag;
            let n1 = n.max(1) as f64;
            eprintln!("[fastmoe] {} calls, {n} with CPU work ({e} experts): pre {:.1} us, cpu {:.1} us ({:.1} us/expert), post {:.1} us per CPU call",
                self.stats.forwards, a / n1 * 1e6, b / n1 * 1e6, b / (e.max(1) as f64) * 1e6, c / n1 * 1e6);
            let f = self.stats.forwards.max(1) as f64;
            eprintln!("[fastmoe] single-item CPU jobs: {} x {:.1} us; jobs > 2 ms: {} ({:.1} ms total)", self.one.0, self.one.1 / self.one.0.max(1) as f64 * 1e6, self.slow.0, self.slow.1 * 1e3);
            let mut l = self.one_lat.clone();
            l.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if !l.is_empty() {
                let q = |f: f64| l[((l.len() - 1) as f64 * f) as usize];
                eprintln!("[fastmoe] single-item quantiles us: p10 {:.0} p25 {:.0} p50 {:.0} p75 {:.0} p90 {:.0} p99 {:.0}", q(0.1), q(0.25), q(0.5), q(0.75), q(0.9), q(0.99));
            }
            eprintln!("[fastmoe] per call: zero+group {:.1} us, lock+observe {:.1}, gets {:.1}, gpu.run {:.1}, fence {:.1}",
                self.sect[0] / f * 1e6, self.sect[1] / f * 1e6, self.sect[2] / f * 1e6, self.sect[3] / f * 1e6, self.sect[4] / f * 1e6);
        }
    }
}

impl FastMoe {
    pub fn new(cache: SharedCache, gpu: Arc<dyn GpuExpertKernels>, cpu: Arc<CpuBackend>, hidden: usize, max_tokens: usize) -> Result<Self> {
        if let Some(v) = std::env::var_os("MOE_CPU_SELFTEST") {
            let layers: usize = v.to_string_lossy().parse().unwrap_or(40);
            let x = vec![0.01f32; hidden];
            let mut out = vec![0f32; hidden];
            let mut seed = 99u64;
            let mut lat = Vec::new();
            for it in 0..400 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let l = (seed >> 40) as usize % layers;
                let e = (seed >> 20) as usize % 256;
                let w = [ExpertWork { token: 0, expert: e as u16, weight: 0.1 }];
                let t0 = Instant::now();
                while t0.elapsed().as_micros() < 300 {}
                let t1 = Instant::now();
                cpu.run_into(l, 1, &x, &w, &mut out)?;
                if it >= 20 {
                    lat.push(t1.elapsed().as_secs_f64() * 1e6);
                }
            }
            lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!("[fastmoe] selftest single expert on the real store ({layers} layers): median {:.1} us p90 {:.1} us", lat[lat.len() / 2], lat[lat.len() * 9 / 10]);
        }
        let rb = max_tokens * hidden * 4;
        let mut evs = Vec::with_capacity(EV_POOL);
        for _ in 0..EV_POOL {
            evs.push(Arc::new(Event::new()?));
        }
        Ok(Self {
            cache,
            gpu,
            cpu,
            hidden,
            max_tokens,
            xf: vec![0.0; max_tokens * hidden],
            res_host: PinnedBuffer::new(rb)?,
            res_dev: DeviceBuffer::new(rb)?,
            res_copied: Event::new()?,
            res_pending: false,
            zero_copy: std::env::var_os("MOE_FAST_NO_ZC").is_none(),
            evs,
            ev_next: 0,
            experts: Vec::new(),
            gpu_items: Vec::new(),
            gpu_ids: Vec::new(),
            cpu_work: Vec::new(),
            stats: HybridStats::default(),
            diag: Default::default(),
            sect: [0.0; 5],
            one: (0, 0.0),
            slow: (0, 0.0),
            one_lat: Vec::new(),
        })
    }

    /// Fence event for `mark_in_use`. Re-recording an event the cache still holds is safe: the new record
    /// is later in the same stream, so "complete" still implies the earlier use is complete.
    fn fence(&mut self) -> Arc<Event> {
        // prefer an event the cache no longer references
        for i in 0..EV_POOL {
            let j = (self.ev_next + i) % EV_POOL;
            if Arc::strong_count(&self.evs[j]) == 1 {
                self.ev_next = (j + 1) % EV_POOL;
                return self.evs[j].clone();
            }
        }
        let j = self.ev_next;
        self.ev_next = (j + 1) % EV_POOL;
        self.evs[j].clone()
    }

    pub fn applies(&self, x: &Hidden, x_host: Option<&[u16]>) -> bool {
        x.n_tokens <= self.max_tokens && x_host.is_some_and(|h| h.len() >= x.n_tokens * x.dim)
    }

    pub fn forward(&mut self, layer: usize, x: &Hidden, x_host: &[u16], routing: &Routing, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let t_in = Instant::now();
        let t_n = x.n_tokens;
        let h = self.hidden;
        ensure!(x.dim == h && routing.n_tokens == t_n && t_n <= self.max_tokens, "FastMoe shape mismatch");
        self.stats.forwards += 1;
        let rc = unsafe { moe_cpu::ffi::moe_cpu_cuda_zero_f32(out_f32.as_mut_ptr(), t_n * h, stream.raw()) };
        ensure!(rc == 0, "zero kernel failed: {rc}");
        if t_n == 0 {
            self.cache.0.lock().observe(layer, routing);
            return Ok(());
        }
        // group by expert (tiny: <= 8 tokens x top-k)
        for (_, v) in self.experts.iter_mut() {
            v.clear();
        }
        let mut ne = 0usize;
        for t in 0..t_n {
            let (ids, ws) = routing.token(t);
            for (&e, &w) in ids.iter().zip(ws) {
                let wk = ExpertWork { token: t as u32, expert: e, weight: w };
                match self.experts[..ne].iter_mut().find(|(id, _)| *id == e) {
                    Some((_, v)) => v.push(wk),
                    None => {
                        if ne == self.experts.len() {
                            self.experts.push((e, Vec::with_capacity(8)));
                        }
                        self.experts[ne].0 = e;
                        self.experts[ne].1.push(wk);
                        ne += 1;
                    }
                }
            }
        }
        self.experts[..ne].sort_unstable_by_key(|(e, _)| *e);
        self.gpu_items.clear();
        self.gpu_ids.clear();
        self.cpu_work.clear();
        let tb;
        {
            let ta = Instant::now();
            self.sect[0] += (ta - t_in).as_secs_f64();
            let mut c = self.cache.0.lock();
            c.observe(layer, routing);
            tb = Instant::now();
            self.sect[1] += (tb - ta).as_secs_f64();
            for (e, works) in &self.experts[..ne] {
                let id = ExpertId::new(layer, *e as usize);
                match c.get(id) {
                    Some(r) => {
                        if let Some(ev) = &r.ready {
                            stream.wait(ev)?;
                        }
                        self.gpu_ids.push(id);
                        self.gpu_items.extend(works.iter().map(|w| (*w, r.dev)));
                    }
                    None => {
                        self.stats.cpu_experts += 1;
                        self.diag.1 += 1;
                        self.cpu_work.extend_from_slice(works);
                    }
                }
            }
        }
        let tc = Instant::now();
        self.sect[2] += (tc - tb).as_secs_f64();
        // GPU experts first (queued behind the shared expert), fenced against eviction
        if !self.gpu_items.is_empty() {
            self.stats.gpu_experts += self.gpu_ids.len() as u64;
            self.stats.gpu_items += self.gpu_items.len() as u64;
            self.gpu.run(x, out_f32, &self.gpu_items, stream)?;
            let td = Instant::now();
            self.sect[3] += (td - tc).as_secs_f64();
            let ev = self.fence();
            ev.record(stream)?;
            self.cache.0.lock().mark_in_use(&self.gpu_ids, ev);
            self.sect[4] += td.elapsed().as_secs_f64();
        }
        // CPU misses on this thread while the GPU runs the shared + resident experts
        if !self.cpu_work.is_empty() {
            self.stats.cpu_items += self.cpu_work.len() as u64;
            let n = t_n * h;
            for (d, &b) in self.xf[..n].iter_mut().zip(&x_host[..n]) {
                *d = half::bf16::from_bits(b).to_f32();
            }
            if self.res_pending {
                self.res_copied.synchronize()?; // previous upload from res_host (long done in practice)
            }
            let t = Instant::now();
            let out: &mut [f32] = bytemuck::cast_slice_mut(&mut self.res_host.as_mut_slice()[..n * 4]);
            self.cpu.run_into(layer, t_n, &self.xf[..n], &self.cpu_work, out)?;
            let t2 = Instant::now();
            self.stats.cpu_wait_s += (t2 - t).as_secs_f64();
            self.diag.0 += 1;
            self.diag.2 += (t - t_in).as_secs_f64();
            self.diag.3 += (t2 - t).as_secs_f64();
            if (t2 - t).as_secs_f64() > 2e-3 {
                self.slow.0 += 1;
                self.slow.1 += (t2 - t).as_secs_f64();
            }
            if self.cpu_work.len() == 1 {
                self.one.0 += 1;
                self.one.1 += (t2 - t).as_secs_f64();
                if self.one_lat.len() < 1 << 20 {
                    self.one_lat.push(((t2 - t).as_secs_f64() * 1e6) as f32);
                }
            }
            // the add kernel reads the pinned result directly (UVA zero-copy; no memcpy bubble on the stream)
            let src: *const f32 = if self.zero_copy {
                self.res_host.as_ptr() as *const f32
            } else {
                memcpy_h2d(self.res_dev.ptr(), self.res_host.as_ptr(), n * 4, stream)?;
                self.res_dev.ptr().as_ptr()
            };
            let rc = unsafe { moe_cpu::ffi::moe_cpu_cuda_add_f32(out_f32.as_mut_ptr(), src, n, stream.raw()) };
            ensure!(rc == 0, "add kernel failed: {rc}");
            self.res_copied.record(stream)?;
            self.res_pending = true;
            self.diag.4 += t2.elapsed().as_secs_f64();
        }
        Ok(())
    }
}

pub fn add_stats(a: &HybridStats, b: &HybridStats) -> HybridStats {
    HybridStats {
        forwards: a.forwards + b.forwards,
        gpu_items: a.gpu_items + b.gpu_items,
        cpu_items: a.cpu_items + b.cpu_items,
        gpu_experts: a.gpu_experts + b.gpu_experts,
        cpu_experts: a.cpu_experts + b.cpu_experts,
        fetched: a.fetched + b.fetched,
        cpu_wait_s: a.cpu_wait_s + b.cpu_wait_s,
        d2h_wait_s: a.d2h_wait_s + b.d2h_wait_s,
    }
}
