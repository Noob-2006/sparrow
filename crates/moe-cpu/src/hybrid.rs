//! `HybridMoeLayer`: GPU-resident experts via `ExpertCache` + `GpuExpertKernels`, cache misses on the
//! CPU backend (or fetched synchronously, per policy), both running concurrently; results summed into out_f32.
use crate::ffi;
use anyhow::{Result, ensure};
use moe_api::cuda::{DeviceBuffer, Event, PinnedBuffer, Stream, memcpy_d2h, memcpy_h2d};
use moe_api::*;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

/// What to do with an expert that is not resident in VRAM.
pub enum MissPolicy {
    /// Always compute misses on the CPU (default).
    Cpu,
    /// Always `fetch_now` into VRAM and compute on the GPU.
    FetchNow,
    /// `fetch_now` if the expert has at least this many tokens in the batch (prefill), else CPU.
    FetchIfTokensAtLeast(usize),
    /// Custom decision: return true to fetch to GPU. Args: expert id, number of tokens routed to it.
    Custom(Box<dyn FnMut(ExpertId, usize) -> bool + Send>),
}

pub struct HybridConfig {
    pub policy: MissPolicy,
    /// "Expert deferral" (approximation, OFF by default): CPU results of layer L are not awaited
    /// inside layer L; they are added into the output of the NEXT `forward` call (layer L+1).
    /// Call `flush_deferred` after the last layer.
    pub deferral: bool,
}
impl Default for HybridConfig {
    fn default() -> Self {
        Self { policy: MissPolicy::Cpu, deferral: false }
    }
}

#[derive(Debug, Clone, Default)]
pub struct HybridStats {
    pub forwards: u64,
    pub gpu_items: u64,
    pub cpu_items: u64,
    pub gpu_experts: u64,
    pub cpu_experts: u64,
    pub fetched: u64,
    /// time the host thread spent waiting for CPU results (s)
    pub cpu_wait_s: f64,
    /// time waiting for x to arrive on the host (s)
    pub d2h_wait_s: f64,
}

pub struct HybridMoeLayer {
    cache: Box<dyn ExpertCache>,
    gpu: Arc<dyn GpuExpertKernels>,
    cpu: Arc<dyn CpuExpertBackend>,
    hidden: usize,
    cfg: HybridConfig,
    x_host: Option<PinnedBuffer>,
    res_host: Option<PinnedBuffer>,
    res_dev: Option<DeviceBuffer>,
    x_ready: Event,
    res_copied: Event,
    deferred: Option<(Box<dyn Pending<Vec<f32>>>, usize)>,
    pub stats: HybridStats,
}

impl HybridMoeLayer {
    pub fn new(
        cache: Box<dyn ExpertCache>,
        gpu: Arc<dyn GpuExpertKernels>,
        cpu: Arc<dyn CpuExpertBackend>,
        hidden: usize,
        cfg: HybridConfig,
    ) -> Result<Self> {
        Ok(Self {
            cache,
            gpu,
            cpu,
            hidden,
            cfg,
            x_host: None,
            res_host: None,
            res_dev: None,
            x_ready: Event::new()?,
            res_copied: Event::new()?,
            deferred: None,
            stats: HybridStats::default(),
        })
    }
    pub fn cache(&self) -> &dyn ExpertCache {
        self.cache.as_ref()
    }
    pub fn cache_mut(&mut self) -> &mut dyn ExpertCache {
        self.cache.as_mut()
    }
    pub fn set_policy(&mut self, p: MissPolicy) {
        self.cfg.policy = p;
    }

    fn ensure_buffers(&mut self, n_tokens: usize) -> Result<()> {
        let xb = n_tokens * self.hidden * 2;
        let rb = n_tokens * self.hidden * 4;
        // previous async H2D from res_host must be done before reallocation / reuse
        self.res_copied.synchronize()?;
        if self.x_host.as_ref().is_none_or(|b| b.len() < xb) {
            self.x_host = Some(PinnedBuffer::new(xb)?);
        }
        if self.res_host.as_ref().is_none_or(|b| b.len() < rb) {
            self.res_host = Some(PinnedBuffer::new(rb)?);
        }
        if self.res_dev.as_ref().is_none_or(|b| b.len() < rb) {
            self.res_dev = Some(DeviceBuffer::new(rb)?);
        }
        Ok(())
    }

    /// Upload a CPU result and add it into out_f32 (stream ordered).
    fn add_cpu_result(&mut self, res: &[f32], out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let n = res.len();
        self.res_copied.synchronize()?;
        if self.res_host.as_ref().is_none_or(|b| b.len() < n * 4) {
            self.res_host = Some(PinnedBuffer::new(n * 4)?);
        }
        if self.res_dev.as_ref().is_none_or(|b| b.len() < n * 4) {
            self.res_dev = Some(DeviceBuffer::new(n * 4)?);
        }
        let rh = self.res_host.as_mut().unwrap();
        rh.as_mut_slice()[..n * 4].copy_from_slice(bytemuck_f32(res));
        let rd = self.res_dev.as_ref().unwrap();
        memcpy_h2d(rd.ptr(), rh.as_ptr(), n * 4, stream)?;
        let rc = unsafe { ffi::moe_cpu_cuda_add_f32(out_f32.as_mut_ptr(), rd.ptr().as_ptr(), n, stream.raw()) };
        ensure!(rc == 0, "add kernel failed: {rc}");
        self.res_copied.record(stream)?;
        Ok(())
    }

    /// Add the CPU result deferred from the previous layer into `out_f32` (deferral mode only).
    pub fn flush_deferred(&mut self, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        if let Some((p, n)) = self.deferred.take() {
            let t = Instant::now();
            let r = p.wait()?;
            self.stats.cpu_wait_s += t.elapsed().as_secs_f64();
            ensure!(r.len() >= n * self.hidden);
            self.add_cpu_result(&r[..n * self.hidden], out_f32, stream)?;
        }
        Ok(())
    }
}

fn bytemuck_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

impl MoeLayer for HybridMoeLayer {
    fn forward(&mut self, layer: usize, x: &Hidden, routing: &Routing, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let t_n = x.n_tokens;
        let h = self.hidden;
        ensure!(x.dim == h, "hidden mismatch");
        ensure!(routing.n_tokens == t_n, "routing / x token count mismatch");
        self.stats.forwards += 1;

        let rc = unsafe { ffi::moe_cpu_cuda_zero_f32(out_f32.as_mut_ptr(), t_n * h, stream.raw()) };
        ensure!(rc == 0, "zero kernel failed: {rc}");
        self.cache.observe(layer, routing);
        if t_n == 0 {
            return Ok(());
        }

        // group routed work by expert
        let mut by_expert: BTreeMap<u16, Vec<ExpertWork>> = BTreeMap::new();
        for t in 0..t_n {
            let (ids, ws) = routing.token(t);
            for (&e, &w) in ids.iter().zip(ws) {
                by_expert.entry(e).or_default().push(ExpertWork { token: t as u32, expert: e, weight: w });
            }
        }

        // pass 1: resident -> GPU now; misses -> CPU or fetch list (per policy)
        let mut gpu_items: Vec<(ExpertWork, ExpertDev)> = Vec::new();
        let mut gpu_ids: Vec<ExpertId> = Vec::new();
        let mut cpu_work: Vec<ExpertWork> = Vec::new();
        let mut fetch: Vec<(ExpertId, &Vec<ExpertWork>)> = Vec::new();
        for (&e, works) in &by_expert {
            let id = ExpertId::new(layer, e as usize);
            match self.cache.get(id) {
                Some(r) => {
                    if let Some(ev) = &r.ready {
                        stream.wait(ev)?;
                    }
                    gpu_ids.push(id);
                    gpu_items.extend(works.iter().map(|w| (*w, r.dev)));
                }
                None => {
                    let f = match &mut self.cfg.policy {
                        MissPolicy::Cpu => false,
                        MissPolicy::FetchNow => true,
                        MissPolicy::FetchIfTokensAtLeast(n) => works.len() >= *n,
                        MissPolicy::Custom(f) => f(id, works.len()),
                    };
                    if f {
                        fetch.push((id, works));
                    } else {
                        self.stats.cpu_experts += 1;
                        cpu_work.extend_from_slice(works);
                    }
                }
            }
        }

        // 1) start the D2H of x first (tiny), so the CPU can start while the GPU computes
        let need_host_x = !cpu_work.is_empty() || !fetch.is_empty();
        if need_host_x {
            self.ensure_buffers(t_n)?;
            let xh = self.x_host.as_ref().unwrap();
            memcpy_d2h(xh.as_ptr(), x.ptr, t_n * h * 2, stream)?;
            self.x_ready.record(stream)?;
        }
        // 2) GPU experts already resident. Launch + fence them BEFORE any fetch_now, so a fetch can
        //    never evict an expert this layer still needs.
        if !gpu_items.is_empty() {
            self.stats.gpu_experts += gpu_ids.len() as u64;
            self.stats.gpu_items += gpu_items.len() as u64;
            self.gpu.run(x, out_f32, &gpu_items, stream)?;
            let done = Arc::new(Event::new()?);
            done.record(stream)?;
            self.cache.mark_in_use(&gpu_ids, done);
        }
        // 3) CPU misses start now (concurrent with the GPU work above and the fetches below)
        let mut xf: Option<Arc<[f32]>> = None;
        let mut pendings: Vec<Box<dyn Pending<Vec<f32>>>> = Vec::new();
        if !cpu_work.is_empty() {
            let xv = self.host_x(t_n)?;
            xf = Some(xv.clone());
            self.stats.cpu_items += cpu_work.len() as u64;
            pendings.push(self.cpu.submit(CpuMoeJob { layer, n_tokens: t_n, x: xv, work: cpu_work }));
        }
        // 4) synchronous fetches: each fetched expert is launched and fenced immediately
        let mut fallback: Vec<ExpertWork> = Vec::new();
        for (id, works) in fetch {
            match self.cache.fetch_now(id, stream) {
                Ok(r) => {
                    if let Some(ev) = &r.ready {
                        stream.wait(ev)?;
                    }
                    self.stats.fetched += 1;
                    self.stats.gpu_experts += 1;
                    self.stats.gpu_items += works.len() as u64;
                    let items: Vec<(ExpertWork, ExpertDev)> = works.iter().map(|w| (*w, r.dev)).collect();
                    self.gpu.run(x, out_f32, &items, stream)?;
                    let done = Arc::new(Event::new()?);
                    done.record(stream)?;
                    self.cache.mark_in_use(&[id], done);
                }
                Err(_) => {
                    // cache could not make room (e.g. everything fenced): compute on the CPU instead
                    self.stats.cpu_experts += 1;
                    fallback.extend_from_slice(works);
                }
            }
        }
        if !fallback.is_empty() {
            let xv = match xf {
                Some(v) => v,
                None => self.host_x(t_n)?,
            };
            self.stats.cpu_items += fallback.len() as u64;
            pendings.push(self.cpu.submit(CpuMoeJob { layer, n_tokens: t_n, x: xv, work: fallback }));
        }
        let pending: Option<Box<dyn Pending<Vec<f32>>>> = match pendings.len() {
            0 => None,
            1 => pendings.pop(),
            _ => Some(Box::new(SumPending(pendings))),
        };
        // 5) deferred result of the previous layer (deferral mode) goes into this output
        if self.cfg.deferral {
            self.flush_deferred(out_f32, stream)?;
            if let Some(p) = pending {
                self.deferred = Some((p, t_n));
            }
        } else if let Some(p) = pending {
            let t = Instant::now();
            let r = p.wait()?;
            self.stats.cpu_wait_s += t.elapsed().as_secs_f64();
            ensure!(r.len() >= t_n * h, "CPU result too short");
            self.add_cpu_result(&r[..t_n * h], out_f32, stream)?;
        }
        Ok(())
    }
}

/// Element-wise sum of several pending CPU results.
struct SumPending(Vec<Box<dyn Pending<Vec<f32>>>>);
impl Pending<Vec<f32>> for SumPending {
    fn is_ready(&self) -> bool {
        self.0.iter().all(|p| p.is_ready())
    }
    fn wait(self: Box<Self>) -> Result<Vec<f32>> {
        let mut it = self.0.into_iter();
        let mut acc = it.next().map(|p| p.wait()).transpose()?.unwrap_or_default();
        for p in it {
            for (a, b) in acc.iter_mut().zip(p.wait()?) {
                *a += b;
            }
        }
        Ok(acc)
    }
}

impl HybridMoeLayer {
    /// Wait for the D2H of x and convert bf16 -> f32.
    fn host_x(&mut self, t_n: usize) -> Result<Arc<[f32]>> {
        let t = Instant::now();
        self.x_ready.synchronize()?;
        self.stats.d2h_wait_s += t.elapsed().as_secs_f64();
        let xh = self.x_host.as_ref().unwrap();
        let bits = unsafe { std::slice::from_raw_parts(xh.as_ptr() as *const u16, t_n * self.hidden) };
        Ok(bits.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect())
    }
}
