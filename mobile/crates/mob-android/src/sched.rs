//! Heterogeneous scheduler: one `mob_core::Backend` that places work on the Adreno GPU, the Hexagon NPU and the
//! Oryon CPU, with automatic CPU fallback on `MobError::Unsupported`.
//!
//! Placement policy (decode, batch 1):
//! * dense projections (attention, DeltaNet in/out, shared expert, hc, router, lm_head) -> GPU (OpenCL)
//! * routed experts whose bytes are in the GPU-visible expert-cache arena (`WeightData::Device`) -> GPU
//! * routed-expert **misses** (`WeightData::Host`: bytes just read from flash into a CPU buffer, or an mmap
//!   view) -> CPU prime/performance cores, *concurrently* with the GPU batch; the CPU part is folded into `y`
//!   afterwards. This avoids a second copy of a cold expert and overlaps flash latency with GPU work.
//! * elementwise / attention / DeltaNet -> GPU when supported, else CPU.
//!
//! Prefill (n_tok >= `npu_min_tok`): dense projections -> NPU (QNN HTP, w8a16 repack) when present, else GPU
//! GEMM. Routed experts in prefill stay on GPU/CPU (HTP graphs are static-shape; per-expert token counts vary).
use mob_core::backend::{Backend, BackendCaps, Buf, ExpertJob, MemKind, Op, ResOp, WeightData, WeightRef};
use mob_core::error::{MobError, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Placement counters (shared: `HeteroBackend::stats` is an `Arc`, so a CLI can keep a handle and print the
/// GPU/NPU/CPU split after the run).
#[derive(Default)]
pub struct SchedStats {
    pub gpu_matvec: AtomicU64,
    pub npu_matvec: AtomicU64,
    pub cpu_matvec: AtomicU64,
    /// weight bytes streamed per device (matvec + experts)
    pub gpu_bytes: AtomicU64,
    pub npu_bytes: AtomicU64,
    pub cpu_bytes: AtomicU64,
    pub gpu_expert_jobs: AtomicU64,
    pub cpu_expert_jobs: AtomicU64,
    pub gpu_shexp_jobs: AtomicU64,
    pub gpu_ops: AtomicU64,
    pub cpu_ops: AtomicU64,
    pub fallbacks: AtomicU64,
    /// wall ns: CPU expert compute (overlapped with queued GPU work), waiting for the GPU afterwards, matvec calls
    pub cpu_expert_ns: AtomicU64,
    pub gpu_wait_ns: AtomicU64,
    pub matvec_ns: AtomicU64,
    pub moe_ns: AtomicU64,
}
impl SchedStats {
    pub fn report(&self) -> String {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let (gb, nb, cb) = (g(&self.gpu_bytes) as f64, g(&self.npu_bytes) as f64, g(&self.cpu_bytes) as f64);
        let tot = (gb + nb + cb).max(1.0);
        format!(
            "sched: weight bytes gpu {:.2} GB ({:.0}%) npu {:.2} GB ({:.0}%) cpu {:.2} GB ({:.0}%) | matvec gpu={} npu={} cpu={} \
             | experts gpu={} (+{} shared) cpu={} | ops gpu={} cpu={} | fallbacks={} | time: matvec {:.2}s moe {:.2}s \
             (cpu experts {:.2}s overlapped with gpu, then gpu wait {:.2}s)",
            gb / 1e9, 100.0 * gb / tot, nb / 1e9, 100.0 * nb / tot, cb / 1e9, 100.0 * cb / tot,
            g(&self.gpu_matvec), g(&self.npu_matvec), g(&self.cpu_matvec), g(&self.gpu_expert_jobs), g(&self.gpu_shexp_jobs),
            g(&self.cpu_expert_jobs), g(&self.gpu_ops), g(&self.cpu_ops), g(&self.fallbacks),
            g(&self.matvec_ns) as f64 / 1e9, g(&self.moe_ns) as f64 / 1e9, g(&self.cpu_expert_ns) as f64 / 1e9,
            g(&self.gpu_wait_ns) as f64 / 1e9
        )
    }
}

pub struct HeteroBackend {
    pub gpu: Option<Box<dyn Backend>>,
    pub npu: Option<Box<dyn Backend>>,
    pub cpu: Mutex<Box<dyn Backend>>,
    pub npu_min_tok: usize,
    pub stats: Arc<SchedStats>,
    gpu_caps: Option<BackendCaps>,
    /// grow-only GPU scratch for the shared-expert path and the CPU fold
    scratch: Mutex<HashMap<&'static str, Buf>>,
    /// typed handle on the OpenCL GPU (fused kernels), when built with `with_opencl`
    pub cl: Option<Arc<crate::cl::ClBackend>>,
}

fn is_unsup<T>(r: &Result<T>) -> bool {
    matches!(r, Err(MobError::Unsupported(_)))
}

fn jobs_bytes(jobs: &[ExpertJob]) -> u64 {
    jobs.iter().map(|j| (j.gate.nbytes() + j.up.nbytes() + j.down.nbytes()) as u64).sum()
}

impl HeteroBackend {
    pub fn new(gpu: Option<Box<dyn Backend>>, npu: Option<Box<dyn Backend>>, cpu: Box<dyn Backend>) -> HeteroBackend {
        let gpu_caps = gpu.as_ref().map(|g| g.caps());
        HeteroBackend {
            gpu,
            npu,
            cpu: Mutex::new(cpu),
            npu_min_tok: std::env::var("MOB_NPU_MIN_TOK").ok().and_then(|v| v.parse().ok()).unwrap_or(32),
            stats: Arc::new(SchedStats::default()),
            gpu_caps,
            scratch: Mutex::new(HashMap::new()),
            cl: None,
        }
    }

    /// GPU = the given OpenCL backend (shared handle so the scheduler can use its fused kernels).
    pub fn with_opencl(cl: Arc<crate::cl::ClBackend>, npu: Option<Box<dyn Backend>>, cpu: Box<dyn Backend>) -> HeteroBackend {
        let mut h = HeteroBackend::new(Some(Box::new(crate::cl::backend::ClShared(cl.clone()))), npu, cpu);
        h.cl = Some(cl);
        h
    }

    fn gscratch(&self, key: &'static str, bytes: usize) -> Result<Buf> {
        let g = self.gpu.as_ref().unwrap();
        let mut s = self.scratch.lock().unwrap();
        if s.get(key).map(|b| b.len < bytes).unwrap_or(true) {
            s.insert(key, g.alloc(bytes.next_power_of_two().max(4096), MemKind::DeviceLocal)?);
        }
        Ok(s[key].slice(0, bytes))
    }

    /// Shared expert (dense, read every token) on the GPU from the cached device weights:
    /// y[t] += wt_t * down(silu(gate x_t) * up x_t). Enqueued only (no sync) so the CPU can work meanwhile.
    fn gpu_shared_expert(&self, jobs: &[&ExpertJob], x: &Buf, y: &Buf) -> Result<()> {
        let g = self.gpu.as_ref().unwrap();
        let j0 = jobs[0];
        let (inter, hidden) = (j0.gate.shape[0], j0.gate.shape[1]);
        let nt = jobs.iter().map(|j| j.token as usize + 1).max().unwrap();
        let xs = x.slice(0, nt * hidden * 4);
        let gb = self.gscratch("sh_g", nt * inter * 4)?;
        let ub = self.gscratch("sh_u", nt * inter * 4)?;
        let db = self.gscratch("sh_d", nt * hidden * 4)?;
        let fused = match &self.cl {
            Some(cl) if std::env::var("MOB_HETERO_FUSE").as_deref() != Ok("0") => !is_unsup(&cl.gate_up_silu(&j0.gate, &j0.up, &xs, &gb, nt)),
            _ => false,
        };
        if !fused {
            g.matvec(&j0.gate, &xs, &gb, nt)?;
            g.matvec(&j0.up, &xs, &ub, nt)?;
            g.op(&Op::SiluMul { n: nt * inter }, &[&gb, &ub, &gb])?;
        }
        g.matvec(&j0.down, &gb, &db, nt)?;
        for j in jobs {
            let t = j.token as usize;
            g.op(&Op::Axpy { n: hidden, alpha: j.weight }, &[&db.slice(t * hidden * 4, hidden * 4), &y.slice(t * hidden * 4, hidden * 4)])?;
        }
        Ok(())
    }

    /// Run `f` on the CPU backend with host copies of `bufs` (zero-copy when the buffers are host visible,
    /// e.g. HostShared on a unified-memory GPU), writing back the indices in `outs`.
    fn on_cpu(&self, bufs: &[&Buf], outs: &[usize], f: impl FnOnce(&dyn Backend, &[&Buf]) -> Result<()>) -> Result<()> {
        let cpu = self.cpu.lock().unwrap();
        if bufs.iter().all(|b| b.host_ptr().is_some()) {
            if let Some(g) = &self.gpu {
                g.sync()?;
            }
            return f(cpu.as_ref(), bufs);
        }
        let g = self.gpu.as_ref().ok_or_else(|| MobError::Other("non-host buffer without gpu".into()))?;
        let mut tmp = Vec::with_capacity(bufs.len());
        for b in bufs {
            let t = cpu.alloc(b.len, MemKind::HostShared)?;
            let mut v = vec![0u8; b.len];
            g.download(b, 0, &mut v)?;
            cpu.upload(&t, 0, &v)?;
            tmp.push(t);
        }
        let refs: Vec<&Buf> = tmp.iter().collect();
        f(cpu.as_ref(), &refs)?;
        for &i in outs {
            let mut v = vec![0u8; bufs[i].len];
            cpu.download(&tmp[i], 0, &mut v)?;
            g.upload(bufs[i], 0, &v)?;
        }
        Ok(())
    }
}

impl Backend for HeteroBackend {
    fn name(&self) -> &str {
        "hetero"
    }
    fn caps(&self) -> BackendCaps {
        let mut c = self.cpu.lock().unwrap().caps();
        if let Some(g) = &self.gpu_caps {
            c.unified_memory = g.unified_memory;
        }
        c
    }
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf> {
        match &self.gpu {
            Some(g) => g.alloc(bytes, kind),
            None => self.cpu.lock().unwrap().alloc(bytes, kind),
        }
    }
    fn upload(&self, dst: &Buf, off: usize, src: &[u8]) -> Result<()> {
        match &self.gpu {
            Some(g) => g.upload(dst, off, src),
            None => self.cpu.lock().unwrap().upload(dst, off, src),
        }
    }
    fn download(&self, src: &Buf, off: usize, dst: &mut [u8]) -> Result<()> {
        match &self.gpu {
            Some(g) => g.download(src, off, dst),
            None => self.cpu.lock().unwrap().download(src, off, dst),
        }
    }
    fn matvec(&self, w: &WeightRef, x: &Buf, y: &Buf, n_tok: usize) -> Result<()> {
        let t0 = Instant::now();
        let r = self.matvec_inner(w, x, y, n_tok);
        self.stats.matvec_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }
    fn moe_experts(&self, jobs: &[ExpertJob], x: &Buf, y: &Buf) -> Result<()> {
        let t0 = Instant::now();
        let r = self.moe_inner(jobs, x, y);
        self.stats.moe_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }
    fn op(&self, op: &Op, args: &[&Buf]) -> Result<()> {
        if let Op::Custom(name) = op {
            if name == "stats" {
                eprintln!("{}", self.stats.report());
                return Ok(());
            }
        }
        if let Some(g) = &self.gpu {
            let r = g.op(op, args);
            if !is_unsup(&r) {
                self.stats.gpu_ops.fetch_add(1, Ordering::Relaxed);
                return r;
            }
            self.stats.fallbacks.fetch_add(1, Ordering::Relaxed);
        }
        self.stats.cpu_ops.fetch_add(1, Ordering::Relaxed);
        let all: Vec<usize> = (0..args.len()).collect();
        self.on_cpu(args, &all, |c, b| c.op(op, b))
    }
    fn op_res(&self, op: &ResOp, args: &[&Buf]) -> Result<()> {
        if let Some(g) = &self.gpu {
            let r = g.op_res(op, args);
            if !is_unsup(&r) {
                self.stats.gpu_ops.fetch_add(1, Ordering::Relaxed);
                return r;
            }
            self.stats.fallbacks.fetch_add(1, Ordering::Relaxed);
        }
        self.stats.cpu_ops.fetch_add(1, Ordering::Relaxed);
        let outs: &[usize] = match op {
            ResOp::CopyRows { .. } | ResOp::GateMul { .. } => &[1],
            ResOp::Scale { .. } | ResOp::Fill { .. } => &[0],
            ResOp::HcPreAct { .. } => &[1, 2],
            ResOp::DeltaNetGates { .. } => &[3, 4],
            ResOp::PleGate { .. } => &[3],
        };
        self.on_cpu(args, outs, |c, b| c.op_res(op, b))
    }
    fn owned_weights(&self) -> Vec<u64> {
        let mut v = self.gpu.as_ref().map(|g| g.owned_weights()).unwrap_or_default();
        if let Some(n) = &self.npu {
            v.extend(n.owned_weights());
        }
        v
    }
    fn sync(&self) -> Result<()> {
        if let Some(g) = &self.gpu {
            g.sync()?;
        }
        if let Some(n) = &self.npu {
            n.sync()?;
        }
        Ok(())
    }
}

impl HeteroBackend {
    fn matvec_inner(&self, w: &WeightRef, x: &Buf, y: &Buf, n_tok: usize) -> Result<()> {
        let nb = w.nbytes() as u64;
        if n_tok >= self.npu_min_tok {
            if let Some(n) = &self.npu {
                let r = n.matvec(w, x, y, n_tok);
                if !is_unsup(&r) {
                    self.stats.npu_matvec.fetch_add(1, Ordering::Relaxed);
                    self.stats.npu_bytes.fetch_add(nb, Ordering::Relaxed);
                    return r;
                }
                self.stats.fallbacks.fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Some(g) = &self.gpu {
            let r = g.matvec(w, x, y, n_tok);
            if !is_unsup(&r) {
                self.stats.gpu_matvec.fetch_add(1, Ordering::Relaxed);
                self.stats.gpu_bytes.fetch_add(nb, Ordering::Relaxed);
                return r;
            }
            self.stats.fallbacks.fetch_add(1, Ordering::Relaxed);
        }
        self.stats.cpu_matvec.fetch_add(1, Ordering::Relaxed);
        self.stats.cpu_bytes.fetch_add(nb, Ordering::Relaxed);
        self.on_cpu(&[x, y], &[1], |c, b| c.matvec(w, b[0], b[1], n_tok))
    }

    /// GPU: experts already in the GPU-visible cache arena (`WeightData::Device`) and the shared expert (dense,
    /// device-cached like every dense weight). CPU: routed-expert misses (host bytes from the flash read /
    /// mmap), computed while the GPU work is in flight, then folded into `y` with one Axpy.
    fn moe_inner(&self, jobs: &[ExpertJob], x: &Buf, y: &Buf) -> Result<()> {
        let Some(g) = &self.gpu else {
            self.stats.cpu_expert_jobs.fetch_add(jobs.len() as u64, Ordering::Relaxed);
            self.stats.cpu_bytes.fetch_add(jobs_bytes(jobs), Ordering::Relaxed);
            return self.cpu.lock().unwrap().moe_experts(jobs, x, y);
        };
        let resident = |j: &ExpertJob| [&j.gate, &j.up, &j.down].iter().all(|w| matches!(w.data, WeightData::Device(_)));
        let shared_on_gpu = std::env::var("MOB_HETERO_SHEXP").as_deref() != Ok("cpu");
        let mut hits: Vec<ExpertJob> = Vec::new();
        let mut shared: Vec<&ExpertJob> = Vec::new();
        let mut misses: Vec<ExpertJob> = Vec::new();
        for j in jobs {
            if resident(j) {
                hits.push(j.clone());
            } else if j.expert == u16::MAX && shared_on_gpu {
                shared.push(j);
            } else {
                misses.push(j.clone());
            }
        }
        // 0. host copy of x for the CPU misses, taken BEFORE the GPU expert work is queued. On the resident path
        //    x was produced by queued GPU kernels: the read (or the sync for a host-visible x) waits for those
        //    only, so the CPU then overlaps with the GPU hits / shared expert queued below (in-order queue).
        let n_tok_all = jobs.iter().map(|j| j.token as usize + 1).max().unwrap_or(1);
        let hidden = jobs[0].gate.shape[1];
        let xh_bytes = n_tok_all * hidden * 4;
        let fetch_x = || -> Result<Vec<u8>> {
            let mut xh = vec![0u8; xh_bytes];
            if let Some(p) = x.host_ptr() {
                g.sync()?;
                xh.copy_from_slice(unsafe { std::slice::from_raw_parts(p, xh_bytes) });
            } else {
                g.download(x, 0, &mut xh)?;
            }
            Ok(xh)
        };
        let t_x = Instant::now();
        let mut xh = if misses.is_empty() { None } else { Some(fetch_x()?) };
        self.stats.gpu_wait_ns.fetch_add(t_x.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // 1. enqueue all GPU work (async)
        if !hits.is_empty() {
            g.moe_experts(&hits, x, y)?;
            self.stats.gpu_expert_jobs.fetch_add(hits.len() as u64, Ordering::Relaxed);
            self.stats.gpu_bytes.fetch_add(jobs_bytes(&hits), Ordering::Relaxed);
        }
        // shared expert(s): one weight read serves all tokens using the same weights
        let mut groups: Vec<Vec<&ExpertJob>> = Vec::new();
        for j in shared {
            match groups.iter_mut().find(|g| g[0].gate.id == j.gate.id && g[0].up.id == j.up.id && g[0].down.id == j.down.id) {
                Some(g) => g.push(j),
                None => groups.push(vec![j]),
            }
        }
        for grp in groups {
            let r = self.gpu_shared_expert(&grp, x, y);
            if is_unsup(&r) {
                self.stats.fallbacks.fetch_add(1, Ordering::Relaxed);
                misses.extend(grp.iter().map(|j| (*j).clone()));
            } else {
                r?;
                self.stats.gpu_shexp_jobs.fetch_add(grp.len() as u64, Ordering::Relaxed);
                let j = grp[0];
                self.stats.gpu_bytes.fetch_add((j.gate.nbytes() + j.up.nbytes() + j.down.nbytes()) as u64, Ordering::Relaxed);
            }
        }
        if misses.is_empty() {
            return Ok(());
        }
        // submit the queued GPU work now so it runs while the CPU computes
        if let Some(cl) = &self.cl {
            cl.flush()?;
        }
        if xh.is_none() {
            xh = Some(fetch_x()?);
        }
        let xh = xh.unwrap();
        // 2. CPU misses, overlapped with the queued GPU kernels
        let t0 = Instant::now();
        let n_tok = misses.iter().map(|j| j.token as usize + 1).max().unwrap_or(1);
        let cpu = self.cpu.lock().unwrap();
        let cx = cpu.alloc(n_tok * hidden * 4, MemKind::HostShared)?;
        let cy = cpu.alloc(n_tok * hidden * 4, MemKind::HostShared)?;
        cpu.upload(&cx, 0, &xh[..n_tok * hidden * 4])?;
        let r = cpu.moe_experts(&misses, &cx, &cy);
        self.stats.cpu_expert_jobs.fetch_add(misses.len() as u64, Ordering::Relaxed);
        self.stats.cpu_bytes.fetch_add(jobs_bytes(&misses), Ordering::Relaxed);
        r?;
        let mut part = vec![0u8; n_tok * hidden * 4];
        cpu.download(&cy, 0, &mut part)?;
        drop(cpu);
        self.stats.cpu_expert_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // 3. fold: y += part (GPU Axpy, ordered after the queued GPU expert work; the upload is the only wait)
        let t1 = Instant::now();
        let pb = self.gscratch("fold", part.len())?;
        g.upload(&pb, 0, &part)?;
        g.op(&Op::Axpy { n: n_tok * hidden, alpha: 1.0 }, &[&pb, &y.slice(0, n_tok * hidden * 4)])?;
        self.stats.gpu_wait_ns.fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }
}

/// Static per-layer decode placement + cost estimate (input for MD's simulator; times in microseconds from a
/// per-device bytes/s table, see COSTS.md).
#[derive(Clone, Debug)]
pub struct OpCost {
    pub name: &'static str,
    pub device: &'static str,
    pub bytes: f64,
    pub us: f64,
}

/// Kind of decoder layer (Qwen4-35B-A3B: 30 Gated-DeltaNet + 10 sparse-attention layers, plus MTP blk.40).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayerKind {
    DeltaNet,
    Attention,
}

/// Per-token weight bytes of one decoder layer, from the UD-IQ3_S GGUF tensor table (see COSTS.md section 2).
/// Returns (dense bytes read every token, bytes of ONE routed expert gate+up+down averaged over the qtype mix).
pub fn layer_bytes(kind: LayerKind) -> (f64, f64) {
    // every layer: shared expert (Q6_K 3x0.86 MB) + router F32 2.10 MB + shexp gate 8 KB
    //              + hc_attn/ffn_up (Q6_K 2x1.72 MB) + hc_*_down_inject (Q8_0 2x2.26 MB)
    let common = 2.58e6 + 2.10e6 + 0.008e6 + 3.44e6 + 4.53e6;
    let mix = match kind {
        // attn_qkv_gate Q5_K 17.30 MB + ssm_out Q5_K 5.77 MB + ssm_beta_alpha Q8_0 0.14 MB + conv/norm F32 0.13 MB
        LayerKind::DeltaNet => 17.30e6 + 5.77e6 + 0.14e6 + 0.13e6,
        // attn_q Q6_K 13.76 + attn_output Q6_K 6.88 + attn_k/v Q6_K 2x0.86 + indexer q/k BF16 2.10+0.52 MB
        LayerKind::Attention => 13.76e6 + 6.88e6 + 1.72e6 + 2.62e6,
    };
    // 15.97 GB of expert stacks / 41 layers / 256 experts
    (common + mix, 1.52e6)
}

/// Bytes outside the layers read per token: output head Q6_K 417.2 MB + output_hc_up/down Q8_0 4.5 MB.
pub const HEAD_BYTES: f64 = 417.2e6 + 4.46e6;

/// `gpu_gbs`: achieved GPU weight-streaming GB/s; `cpu_gbs`: CPU expert-matmul GB/s; `miss`: expert miss rate;
/// `flash_gbs`: random-read flash GB/s. Returns the ops of one decoder layer at decode (one token).
pub fn decode_layer_costs(kind: LayerKind, gpu_gbs: f64, cpu_gbs: f64, flash_gbs: f64, miss: f64) -> Vec<OpCost> {
    let (dense, expert) = layer_bytes(kind);
    let routed = 8.0 * expert;
    let mut v = vec![
        OpCost { name: "dense projections", device: "gpu", bytes: dense, us: dense / gpu_gbs / 1e3 },
        OpCost { name: "routed experts (hits)", device: "gpu", bytes: routed * (1.0 - miss), us: routed * (1.0 - miss) / gpu_gbs / 1e3 },
    ];
    if miss > 0.0 {
        let b = routed * miss;
        v.push(OpCost { name: "routed experts (misses, flash read)", device: "io", bytes: b, us: b / flash_gbs / 1e3 });
        v.push(OpCost { name: "routed experts (misses, compute)", device: "cpu", bytes: b, us: b / cpu_gbs / 1e3 });
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn per_token_bytes_match_tensor_table() {
        let (d, _) = layer_bytes(LayerKind::DeltaNet);
        let (a, e) = layer_bytes(LayerKind::Attention);
        let dense = 30.0 * d + 10.0 * a + HEAD_BYTES;
        let experts = 40.0 * 8.0 * e;
        // tensor table: 1885 MB dense (incl. head, excl. MTP) and ~487 MB routed per token
        assert!((dense / 1e6 - 1885.0).abs() < 40.0, "dense {}", dense / 1e6);
        assert!((experts / 1e6 - 487.0).abs() < 10.0, "experts {}", experts / 1e6);
    }
}
