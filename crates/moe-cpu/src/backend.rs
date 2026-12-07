//! `CpuExpertBackend` implementation over the C++ kernels.
use crate::ffi::{self, MoeCpuExpert, MoeCpuJob, MoeCpuPool, MoeCpuPoolInfo};
use crate::repack::Int8Experts;
use anyhow::{Result, anyhow, bail, ensure};
use moe_api::{CpuExpertBackend, CpuMoeJob, ExpertId, ExpertStore, ExpertWork, Pending};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};

/// Which weights the CPU computes from.
#[derive(Clone)]
pub enum CpuWeights {
    /// INT8 repacked (AVX-VNNI vpdpbusd, or AVX2 maddubs fallback). Production path.
    Int8(Arc<Int8Experts>),
    /// FP8 directly from an `ExpertStore` (dequant on the fly, f32 FMA). Comparison path.
    Fp8(Arc<dyn ExpertStore>),
}

#[derive(Debug, Clone)]
pub struct CpuBackendConfig {
    /// Worker threads on P-cores (-1 = all P-cores).
    pub p_threads: i32,
    /// Worker threads on E-cores (0 = none, -1 = all E-cores but 2, kept free for the caller / driver / OS).
    /// Optional knob, default off: decode is DRAM-bound and 8 P-cores already saturate it.
    pub e_threads: i32,
    /// Busy-wait time before workers / the caller go to sleep (繕s). Decode jobs arrive every
    /// ~0.5-1 ms, so ~1 ms of spinning keeps wake-up latency at ~1 繕s.
    pub spin_us: i32,
    /// Disable the AVX-VNNI path (test / compare the AVX2 fallback).
    pub force_avx2: bool,
    /// Pin each worker to one core.
    pub pin: bool,
    /// INT8 path: two-level (residual) quantization of the gate/up input x (~15-bit activations; default on,
    /// free in DRAM-bound decode, doubles gate/up integer work for large batches).
    pub x_residual: bool,
    /// INT8 path: two-level quantization of the down input h = silu(g)*u (heavy-tailed; default on).
    pub h_residual: bool,
}
impl Default for CpuBackendConfig {
    fn default() -> Self {
        Self { p_threads: -1, e_threads: 0, spin_us: 1000, force_avx2: false, pin: true, x_residual: true, h_residual: true }
    }
}

struct PoolHandle(*mut MoeCpuPool);
unsafe impl Send for PoolHandle {}
unsafe impl Sync for PoolHandle {}
impl Drop for PoolHandle {
    fn drop(&mut self) {
        unsafe { ffi::moe_cpu_pool_destroy(self.0) };
    }
}

struct Inner {
    pool: PoolHandle,
    weights: CpuWeights,
    hidden: usize,
    inter: usize,
    n_layers: usize,
    n_experts: usize,
    flags: i32,
}

type Slot = Arc<(Mutex<Option<Result<Vec<f32>>>>, Condvar)>;

pub struct CpuBackend {
    inner: Arc<Inner>,
    tx: Mutex<Option<mpsc::Sender<(CpuMoeJob, Slot)>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl CpuBackend {
    pub fn new(weights: CpuWeights, cfg: &CpuBackendConfig) -> Result<Self> {
        let (hidden, inter, n_layers, n_experts) = match &weights {
            CpuWeights::Int8(w) => (w.layout.hidden, w.layout.inter, w.n_layers, w.n_experts),
            CpuWeights::Fp8(s) => (s.layout().hidden, s.layout().inter, s.num_moe_layers(), s.num_experts()),
        };
        ensure!(hidden % 128 == 0 && inter % 128 == 0, "hidden/inter must be multiples of 128");
        let p = unsafe {
            ffi::moe_cpu_pool_create(cfg.p_threads, cfg.e_threads, cfg.spin_us, cfg.force_avx2 as i32, cfg.pin as i32)
        };
        if p.is_null() {
            bail!("CPU lacks AVX2 (required)");
        }
        let flags = (if cfg.x_residual { ffi::FLAG_X_RESIDUAL } else { 0 }) | (if cfg.h_residual { ffi::FLAG_H_RESIDUAL } else { 0 });
        let inner = Arc::new(Inner { pool: PoolHandle(p), weights, hidden, inter, n_layers, n_experts, flags });
        let (tx, rx) = mpsc::channel::<(CpuMoeJob, Slot)>();
        let inn = inner.clone();
        let worker = std::thread::Builder::new()
            .name("moe-cpu-dispatch".into())
            .spawn(move || {
                while let Ok((job, slot)) = rx.recv() {
                    let r = inn.run(job.layer, job.n_tokens, &job.x, &job.work);
                    let (m, cv) = &*slot;
                    *m.lock().unwrap() = Some(r);
                    cv.notify_all();
                }
            })?;
        Ok(Self { inner, tx: Mutex::new(Some(tx)), worker: Some(worker) })
    }

    pub fn pool_info(&self) -> MoeCpuPoolInfo {
        let mut i = MoeCpuPoolInfo::default();
        unsafe { ffi::moe_cpu_pool_get_info(self.inner.pool.0, &mut i) };
        i
    }
    pub fn hidden(&self) -> usize {
        self.inner.hidden
    }

    /// Synchronous compute on the calling thread (no dispatcher hop).
    pub fn run_blocking(&self, layer: usize, n_tokens: usize, x: &[f32], work: &[ExpertWork]) -> Result<Vec<f32>> {
        self.inner.run(layer, n_tokens, x, work)
    }
    pub fn run_into(&self, layer: usize, n_tokens: usize, x: &[f32], work: &[ExpertWork], out: &mut [f32]) -> Result<()> {
        self.inner.run_into(layer, n_tokens, x, work, out)
    }
    /// Empty pool round trip (wake-up + barriers) in the pool, for overhead measurement.
    pub fn noop(&self) {
        unsafe { ffi::moe_cpu_noop(self.inner.pool.0) };
    }
}

impl Drop for CpuBackend {
    fn drop(&mut self) {
        self.tx.lock().unwrap().take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

impl Inner {
    fn run(&self, layer: usize, n_tokens: usize, x: &[f32], work: &[ExpertWork]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; n_tokens * self.hidden];
        self.run_into(layer, n_tokens, x, work, &mut out)?;
        Ok(out)
    }

    fn run_into(&self, layer: usize, n_tokens: usize, x: &[f32], work: &[ExpertWork], out: &mut [f32]) -> Result<()> {
        let h = self.hidden;
        ensure!(x.len() >= n_tokens * h, "x too short");
        ensure!(out.len() >= n_tokens * h, "out too short");
        ensure!(layer < self.n_layers, "layer {layer} out of range");
        if n_tokens == 0 {
            return Ok(());
        }
        if work.is_empty() {
            out[..n_tokens * h].fill(0.0);
            return Ok(());
        }
        // group work by expert (CSR)
        let mut order: Vec<&ExpertWork> = work.iter().collect();
        for w in &order {
            ensure!((w.token as usize) < n_tokens, "work token {} >= n_tokens {n_tokens}", w.token);
            ensure!((w.expert as usize) < self.n_experts, "expert {} out of range", w.expert);
        }
        order.sort_by_key(|w| (w.expert, w.token));
        let mut experts: Vec<MoeCpuExpert> = Vec::new();
        let mut tok_off: Vec<i32> = Vec::new();
        let mut tok_idx = Vec::with_capacity(order.len());
        let mut tok_w = Vec::with_capacity(order.len());
        let mut cur: Option<u16> = None;
        for w in &order {
            if cur != Some(w.expert) {
                cur = Some(w.expert);
                tok_off.push(tok_idx.len() as i32);
                experts.push(self.expert_ref(ExpertId::new(layer, w.expert as usize)));
            }
            tok_idx.push(w.token as i32);
            tok_w.push(w.weight);
        }
        tok_off.push(tok_idx.len() as i32);
        let job = MoeCpuJob {
            mode: matches!(self.weights, CpuWeights::Fp8(_)) as i32,
            hidden: h as i32,
            inter: self.inter as i32,
            n_tokens: n_tokens as i32,
            n_experts: experts.len() as i32,
            x: x.as_ptr(),
            experts: experts.as_ptr(),
            tok_off: tok_off.as_ptr(),
            tok_idx: tok_idx.as_ptr(),
            tok_w: tok_w.as_ptr(),
            out: out.as_mut_ptr(),
            flags: self.flags,
        };
        let rc = unsafe { ffi::moe_cpu_run(self.pool.0, &job) };
        if rc != 0 {
            return Err(anyhow!("moe_cpu_run failed: {rc}"));
        }
        Ok(())
    }

    fn expert_ref(&self, id: ExpertId) -> MoeCpuExpert {
        match &self.weights {
            CpuWeights::Int8(w) => {
                let r = w.record(id);
                MoeCpuExpert {
                    gu: r,
                    up: std::ptr::null(),
                    down: unsafe { r.add(w.layout.down_off) },
                    gs: std::ptr::null(),
                    us: std::ptr::null(),
                    ds: std::ptr::null(),
                }
            }
            CpuWeights::Fp8(s) => {
                let e = s.expert_host(id);
                MoeCpuExpert {
                    gu: e.gate.data,
                    up: e.up.data,
                    down: e.down.data,
                    gs: e.gate.scale_inv,
                    us: e.up.scale_inv,
                    ds: e.down.scale_inv,
                }
            }
        }
    }
}

struct PendingCpu(Slot);
impl Pending<Vec<f32>> for PendingCpu {
    fn is_ready(&self) -> bool {
        self.0.0.lock().unwrap().is_some()
    }
    fn wait(self: Box<Self>) -> Result<Vec<f32>> {
        let (m, cv) = &*self.0;
        let mut g = m.lock().unwrap();
        while g.is_none() {
            g = cv.wait(g).unwrap();
        }
        g.take().unwrap()
    }
}

impl CpuExpertBackend for CpuBackend {
    fn submit(&self, job: CpuMoeJob) -> Box<dyn Pending<Vec<f32>>> {
        let slot: Slot = Arc::new((Mutex::new(None), Condvar::new()));
        let sent = match self.tx.lock().unwrap().as_ref() {
            Some(tx) => tx.send((job, slot.clone())).is_ok(),
            None => false,
        };
        if !sent {
            *slot.0.lock().unwrap() = Some(Err(anyhow!("CPU backend shut down")));
        }
        Box::new(PendingCpu(slot))
    }
}
