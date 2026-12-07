//! Reference CPU backend: multithreaded quantized matvec (mob-gguf kernels) + elementwise ops.
use crate::backend::*;
use crate::error::Result;
use crate::quant::{QAct, QTensorView, QType};
use mob_gguf::quants::{self, DotFn, Isa};
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Copy, Clone)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    pub unsafe fn add(self, i: usize) -> *mut T {
        unsafe { self.0.add(i) }
    }
}

pub struct Cpu {
    pub pool: Arc<rayon::ThreadPool>,
    pub isa: Isa,
    pub threads: usize,
    /// Exact reference mode (`MOB_EXACT_ACTS=1`): no activation quantization; quantized weight rows are
    /// dequantized (ggml-exact) and dotted with f32 activations in f64. Slow; for validating accelerators.
    pub exact: bool,
}

/// Dot of one weight row with one activation row; handles exact mode (F32 activations on quantized weights).
#[inline]
fn row_dot(qt: QType, cols: usize, row: &[u8], a: &QAct, dot: DotFn) -> f32 {
    if let QAct::F32(x) = a {
        if !matches!(qt, QType::F32 | QType::F16 | QType::BF16) {
            let mut tmp = vec![0.0f32; cols];
            quants::dequant_row(qt, row, &mut tmp);
            return tmp.iter().zip(x).map(|(w, v)| *w as f64 * *v as f64).sum::<f64>() as f32;
        }
    }
    dot(cols, row, a)
}

/// Multi-activation kernel usable for these activations (not for exact-mode f32 acts on quantized weights).
#[inline]
fn multi_for(qt: QType, acts: &[QAct], isa: quants::Isa) -> Option<quants::DotMultiFn> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if acts.len() < 2 || *OFF.get_or_init(|| std::env::var("MOB_NO_MULTI").map(|v| v == "1").unwrap_or(false)) {
        return None;
    }
    if matches!(acts[0], QAct::F32(_)) && !matches!(qt, QType::F32 | QType::F16 | QType::BF16) {
        return None;
    }
    quants::dot_multi_fn(qt, isa)
}

/// One weight row against all activation rows; writes y[ti * rows + r].
#[inline(always)]
unsafe fn row_all(qt: QType, cols: usize, row: &[u8], acts: &[QAct], dot: DotFn, multi: Option<quants::DotMultiFn>, yp: SyncPtr<f32>, rows: usize, r: usize) {
    if let Some(m) = multi {
        let mut buf = [0.0f32; 16];
        let mut i = 0;
        while i < acts.len() {
            let n = (acts.len() - i).min(16);
            m(cols, row, &acts[i..i + n], &mut buf[..n]);
            for k in 0..n {
                unsafe { *yp.add((i + k) * rows + r) = buf[k] };
            }
            i += n;
        }
    } else {
        for (ti, a) in acts.iter().enumerate() {
            unsafe { *yp.add(ti * rows + r) = row_dot(qt, cols, row, a, dot) };
        }
    }
}

impl Cpu {
    pub fn new(threads: usize) -> Cpu {
        let threads = threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("mob-cpu-{i}"))
            .build()
            .expect("thread pool");
        let exact = std::env::var("MOB_EXACT_ACTS").map(|v| v == "1").unwrap_or(false);
        Cpu { pool: Arc::new(pool), isa: quants::best_isa(), threads, exact }
    }

    pub fn dot(&self, qt: QType) -> DotFn {
        quants::dot_fn(qt, self.isa)
    }

    /// Quantize T activation rows of `cols` for weight type `qt`.
    pub fn quantize_acts(&self, qt: QType, x: &[f32], cols: usize) -> Vec<QAct> {
        let vdt = if self.exact { QType::F32 } else { qt.vec_dot_type() };
        let t = x.len() / cols;
        if t >= 4 {
            self.pool.install(|| (0..t).into_par_iter().map(|i| QAct::quantize(vdt, &x[i * cols..(i + 1) * cols])).collect())
        } else {
            (0..t).map(|i| QAct::quantize(vdt, &x[i * cols..(i + 1) * cols])).collect()
        }
    }

    /// y[T×rows] = x[T×cols] · Wᵀ
    pub fn matmul(&self, w: &QTensorView, x: &[f32], y: &mut [f32]) {
        let cols = w.cols();
        let acts = self.quantize_acts(w.qtype, x, cols);
        self.matmul_q(w, &acts, y);
    }

    /// Same with pre-quantized activations (one QAct per token).
    pub fn matmul_q(&self, w: &QTensorView, acts: &[QAct], y: &mut [f32]) {
        let rows = w.rows();
        let cols = w.cols();
        let t = acts.len();
        assert_eq!(y.len(), t * rows);
        let dot = self.dot(w.qtype);
        let rb = w.row_bytes();
        let data = w.data;
        let yp = SyncPtr(y.as_mut_ptr());
        let chunk = (rows / (self.threads * 4)).clamp(8, 256);
        let nchunks = rows.div_ceil(chunk);
        let multi = multi_for(w.qtype, acts, self.isa);
        let body = |c: usize| {
            let r0 = c * chunk;
            let r1 = (r0 + chunk).min(rows);
            for r in r0..r1 {
                let row = &data[r * rb..(r + 1) * rb];
                unsafe { row_all(w.qtype, cols, row, acts, dot, multi, yp, rows, r) };
            }
        };
        if nchunks == 1 || rows * cols < 32768 {
            (0..nchunks).for_each(body);
        } else {
            self.pool.install(|| (0..nchunks).into_par_iter().for_each(body));
        }
    }

    /// Several independent matvecs in one parallel region. Each task: (weight, acts, output (T×rows)).
    pub fn matmul_many(&self, tasks: &mut [(QTensorView<'_>, &[QAct], &mut [f32])]) {
        struct Piece {
            task: usize,
            r0: usize,
            r1: usize,
        }
        let mut pieces = Vec::new();
        let total_rows: usize = tasks.iter().map(|t| t.0.rows()).sum();
        let chunk = (total_rows / (self.threads * 4)).clamp(8, 256);
        for (i, t) in tasks.iter().enumerate() {
            let rows = t.0.rows();
            let mut r = 0;
            while r < rows {
                pieces.push(Piece { task: i, r0: r, r1: (r + chunk).min(rows) });
                r += chunk;
            }
        }
        let meta: Vec<(QTensorView, &[QAct], SyncPtr<f32>, DotFn, Option<quants::DotMultiFn>)> = tasks
            .iter_mut()
            .map(|t| (t.0, t.1, SyncPtr(t.2.as_mut_ptr()), self.dot(t.0.qtype), multi_for(t.0.qtype, t.1, self.isa)))
            .collect();
        self.pool.install(|| {
            pieces.par_iter().for_each(|p| {
                let (w, acts, yp, dot, multi) = &meta[p.task];
                let rows = w.rows();
                let cols = w.cols();
                let rb = w.row_bytes();
                for r in p.r0..p.r1 {
                    let row = &w.data[r * rb..(r + 1) * rb];
                    unsafe { row_all(w.qtype, cols, row, acts, *dot, *multi, *yp, rows, r) };
                }
            })
        });
    }
}

// ---------------- elementwise helpers (single-threaded; small) ----------------

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// y = x * rsqrt(mean(x²)+eps) * w, per group of `group` (w length = x row length).
pub fn rmsnorm(x: &[f32], w: &[f32], group: usize, eps: f32, y: &mut [f32]) {
    let n = w.len();
    for (xr, yr) in x.chunks_exact(n).zip(y.chunks_exact_mut(n)) {
        for g in 0..n / group {
            let xs = &xr[g * group..(g + 1) * group];
            let ss: f32 = xs.iter().map(|v| v * v).sum::<f32>() / group as f32;
            let r = 1.0 / (ss + eps).sqrt();
            for i in 0..group {
                yr[g * group + i] = xs[i] * r * w[g * group + i];
            }
        }
    }
}
pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], group: usize, eps: f32) {
    let n = w.len();
    for xr in x.chunks_exact_mut(n) {
        for g in 0..n / group {
            let xs = &mut xr[g * group..(g + 1) * group];
            let ss: f32 = xs.iter().map(|v| v * v).sum::<f32>() / group as f32;
            let r = 1.0 / (ss + eps).sqrt();
            for i in 0..group {
                xs[i] = xs[i] * r * w[g * group + i];
            }
        }
    }
}
pub fn l2norm_inplace(x: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let r = 1.0 / (ss + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= r);
}

/// NeoX rotate-half RoPE over the first `rot` dims of one head vector.
pub fn rope_head(x: &mut [f32], pos: f32, rot: usize, inv_freq: &[f32]) {
    let h = rot / 2;
    for i in 0..h {
        let f = pos * inv_freq[i];
        let (s, c) = f.sin_cos();
        let a = x[i];
        let b = x[i + h];
        x[i] = a * c - b * s;
        x[i + h] = b * c + a * s;
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    let inv = 1.0 / s;
    x.iter_mut().for_each(|v| *v *= inv);
}

/// indices of the k largest values (descending; ties -> lower index first, like a stable sort)
pub fn topk(x: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[b].partial_cmp(&x[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

// ---------------- Backend trait implementation ----------------

pub struct CpuBackend {
    pub cpu: Cpu,
}

impl CpuBackend {
    pub fn new(threads: usize) -> Self {
        CpuBackend { cpu: Cpu::new(threads) }
    }
}

fn host<'a>(b: &'a Buf) -> &'a [f32] {
    unsafe { b.as_f32() }
}
#[allow(clippy::mut_from_ref)]
fn host_mut<'a>(b: &'a Buf) -> &'a mut [f32] {
    unsafe { b.as_f32_mut() }
}
fn host_i32(b: &Buf) -> &[i32] {
    unsafe { std::slice::from_raw_parts(b.host_ptr().unwrap() as *const i32, b.len / 4) }
}

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }
    fn caps(&self) -> BackendCaps {
        BackendCaps {
            matvec_qtypes: QType::ALL.iter().copied().filter(|q| !matches!(q, QType::IQ1_M | QType::Q8_K | QType::I8 | QType::I16 | QType::I32 | QType::I64 | QType::F64)).collect(),
            moe_qtypes: QType::ALL.to_vec(),
            ops: vec![
                "RmsNorm", "RmsNormGated", "L2Norm", "Rope", "SiluMul", "Sigmoid", "Axpy", "Softmax", "TopK", "Conv1dCausal",
                "DeltaNet", "QsaIndexerScore", "QsaAttention", "HcMix", "HcInject", "CopyRows", "Scale", "Fill", "GateMul",
                "HcPreAct", "DeltaNetGates", "PleGate",
            ],
            max_buffer: usize::MAX,
            unified_memory: true,
            max_batch: 4096,
        }
    }
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf> {
        Ok(Buf::new(Arc::new(HostStorage::new(bytes, kind))))
    }
    fn upload(&self, dst: &Buf, off: usize, src: &[u8]) -> Result<()> {
        unsafe { dst.as_bytes_mut()[off..off + src.len()].copy_from_slice(src) };
        Ok(())
    }
    fn download(&self, src: &Buf, off: usize, dst: &mut [u8]) -> Result<()> {
        dst.copy_from_slice(unsafe { &src.as_bytes()[off..off + dst.len()] });
        Ok(())
    }
    fn matvec(&self, w: &WeightRef, x: &Buf, y: &Buf, n_tok: usize) -> Result<()> {
        let v = w.view().ok_or_else(|| crate::MobError::Unsupported("device weight on cpu".into()))?;
        let xs = &host(x)[..n_tok * v.cols()];
        let ys = &mut host_mut(y)[..n_tok * v.rows()];
        self.cpu.matmul(&v, xs, ys);
        Ok(())
    }
    fn moe_experts(&self, jobs: &[ExpertJob], x: &Buf, y: &Buf) -> Result<()> {
        let xs = host(x);
        let ys = host_mut(y);
        for j in jobs {
            let g = j.gate.view().unwrap();
            let u = j.up.view().unwrap();
            let d = j.down.view().unwrap();
            let h = g.cols();
            let xt = &xs[j.token as usize * h..(j.token as usize + 1) * h];
            let mut a = vec![0.0; g.rows()];
            let mut b = vec![0.0; u.rows()];
            self.cpu.matmul(&g, xt, &mut a);
            self.cpu.matmul(&u, xt, &mut b);
            for i in 0..a.len() {
                a[i] = silu(a[i]) * b[i];
            }
            let mut o = vec![0.0; d.rows()];
            self.cpu.matmul(&d, &a, &mut o);
            let yt = &mut ys[j.token as usize * h..(j.token as usize + 1) * h];
            for i in 0..h {
                yt[i] += j.weight * o[i];
            }
        }
        Ok(())
    }
    fn op(&self, op: &Op, a: &[&Buf]) -> Result<()> {
        match *op {
            Op::RmsNorm { rows, n, group, eps } => {
                rmsnorm(&host(a[0])[..rows * n], &host(a[1])[..n], group, eps, &mut host_mut(a[2])[..rows * n])
            }
            Op::RmsNormGated { rows, n, eps, act } => {
                let (x, z, w, y) = (host(a[0]), host(a[1]), host(a[2]), host_mut(a[3]));
                for r in 0..rows {
                    let xs = &x[r * n..(r + 1) * n];
                    let ss: f32 = xs.iter().map(|v| v * v).sum::<f32>() / n as f32;
                    let inv = 1.0 / (ss + eps).sqrt();
                    for i in 0..n {
                        let g = z[r * n + i];
                        let ga = match act {
                            GateAct::Sigmoid => sigmoid(g),
                            GateAct::Silu => silu(g),
                        };
                        y[r * n + i] = w[i] * (xs[i] * inv) * ga;
                    }
                }
            }
            Op::L2Norm { rows, n, eps } => {
                for r in host_mut(a[0])[..rows * n].chunks_exact_mut(n) {
                    l2norm_inplace(r, eps)
                }
            }
            Op::Rope { n_tok, n_heads, head_dim, rot_dims, theta } => {
                let inv: Vec<f32> = (0..rot_dims / 2).map(|i| 1.0 / theta.powf(2.0 * i as f32 / rot_dims as f32)).collect();
                let x = host_mut(a[0]);
                let pos = host_i32(a[1]);
                for t in 0..n_tok {
                    for h in 0..n_heads {
                        let o = (t * n_heads + h) * head_dim;
                        rope_head(&mut x[o..o + head_dim], pos[t] as f32, rot_dims, &inv);
                    }
                }
            }
            Op::SiluMul { n } => {
                let (x, g, y) = (host(a[0]), host(a[1]), host_mut(a[2]));
                for i in 0..n {
                    y[i] = silu(x[i]) * g[i];
                }
            }
            Op::Sigmoid { n } => host_mut(a[0])[..n].iter_mut().for_each(|v| *v = sigmoid(*v)),
            Op::Axpy { n, alpha } => {
                let (x, y) = (host(a[0]), host_mut(a[1]));
                for i in 0..n {
                    y[i] += alpha * x[i];
                }
            }
            Op::Softmax { rows, n } => host_mut(a[0])[..rows * n].chunks_exact_mut(n).for_each(softmax_inplace),
            Op::TopK { rows, n, k } => {
                let x = host(a[0]);
                let idx = unsafe { std::slice::from_raw_parts_mut(a[1].host_ptr().unwrap() as *mut i32, rows * k) };
                let val = host_mut(a[2]);
                for r in 0..rows {
                    let xs = &x[r * n..(r + 1) * n];
                    for (j, i) in topk(xs, k).into_iter().enumerate() {
                        idx[r * k + j] = i as i32;
                        val[r * k + j] = xs[i];
                    }
                }
            }
            Op::Conv1dCausal { n_tok, channels, kernel, dilation, silu: act } => {
                let (x, w, st, y) = (host(a[0]), host(a[1]), host_mut(a[2]), host_mut(a[3]));
                conv1d_causal(&x[..n_tok * channels], w, st, &mut y[..n_tok * channels], channels, kernel, dilation, act);
            }
            Op::DeltaNet { n_tok, n_v_heads, dk, dv } => {
                let (q, k, v, g, b) = (host(a[0]), host(a[1]), host(a[2]), host(a[3]), host(a[4]));
                // heads are independent: parallel over heads, tokens sequential inside (same math as serial)
                let (stp, outp) = (host_mut(a[5]).as_mut_ptr() as usize, host_mut(a[6]).as_mut_ptr() as usize);
                let body = |h: usize| {
                    for t in 0..n_tok {
                        let o = (t * n_v_heads + h) * dk;
                        let ov = (t * n_v_heads + h) * dv;
                        // SAFETY: head h owns state slice h and output rows (t, h): disjoint across h
                        let (st, out) = unsafe {
                            (
                                std::slice::from_raw_parts_mut((stp as *mut f32).add(h * dk * dv), dk * dv),
                                std::slice::from_raw_parts_mut((outp as *mut f32).add(ov), dv),
                            )
                        };
                        deltanet_step(&q[o..o + dk], &k[o..o + dk], &v[ov..ov + dv], g[t * n_v_heads + h], b[t * n_v_heads + h], st, out);
                    }
                };
                self.cpu.pool.install(|| (0..n_v_heads).into_par_iter().for_each(body));
            }
            Op::QsaIndexerScore { n_tok, heads, d, n_groups } => {
                let (q, kc, sc) = (host(a[0]), host(a[1]), host_mut(a[2]));
                let s = 1.0 / (d as f32).sqrt();
                for t in 0..n_tok {
                    for g in 0..n_groups {
                        let kg = &kc[g * d..(g + 1) * d];
                        let mut acc = 0.0;
                        for h in 0..heads {
                            let qh = &q[(t * heads + h) * d..(t * heads + h + 1) * d];
                            let dot: f32 = qh.iter().zip(kg).map(|(a, b)| a * b).sum();
                            acc += dot.max(0.0);
                        }
                        sc[t * n_groups + g] = acc * s;
                    }
                }
            }
            Op::QsaAttention { n_tok, n_q, n_kv, head_dim, n_sel, kv_len: _ } => {
                let (q, k, v) = (host(a[0]), host(a[1]), host(a[2]));
                let idx = host_i32(a[3]);
                let out = host_mut(a[4]);
                let rep = n_q / n_kv;
                let scale = 1.0 / (head_dim as f32).sqrt();
                for t in 0..n_tok {
                    let sel: Vec<usize> = idx[t * n_sel..(t + 1) * n_sel].iter().filter(|&&i| i >= 0).map(|&i| i as usize).collect();
                    for h in 0..n_q {
                        let kh = h / rep;
                        let qh = &q[(t * n_q + h) * head_dim..(t * n_q + h + 1) * head_dim];
                        let mut sc: Vec<f32> = sel
                            .iter()
                            .map(|&j| {
                                let kk = &k[(j * n_kv + kh) * head_dim..(j * n_kv + kh + 1) * head_dim];
                                qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() * scale
                            })
                            .collect();
                        softmax_inplace(&mut sc);
                        let o = &mut out[(t * n_q + h) * head_dim..(t * n_q + h + 1) * head_dim];
                        o.fill(0.0);
                        for (p, &j) in sc.iter().zip(&sel) {
                            let vv = &v[(j * n_kv + kh) * head_dim..(j * n_kv + kh + 1) * head_dim];
                            for i in 0..head_dim {
                                o[i] += p * vv[i];
                            }
                        }
                    }
                }
            }
            Op::HcMix { n_tok, streams, hidden } => {
                let (xn, m, mixed) = (host(a[0]), host(a[1]), host_mut(a[2]));
                for t in 0..n_tok {
                    for i in 0..hidden {
                        let mut s = 0.0;
                        for st in 0..streams {
                            let o = (t * streams + st) * hidden + i;
                            s += xn[o] * m[o];
                        }
                        mixed[t * hidden + i] = s / streams as f32;
                    }
                }
            }
            Op::HcInject { n_tok, streams, hidden } => {
                let (av, inj, x) = (host(a[0]), host(a[1]), host_mut(a[2]));
                for t in 0..n_tok {
                    for st in 0..streams {
                        let c = inj[t * streams + st];
                        for i in 0..hidden {
                            x[(t * streams + st) * hidden + i] += c * av[t * hidden + i];
                        }
                    }
                }
            }
            Op::Custom(ref s) => return unsupported(format!("cpu: custom op {s}")),
        }
        Ok(())
    }
    fn op_res(&self, op: &ResOp, a: &[&Buf]) -> Result<()> {
        match *op {
            ResOp::CopyRows { rows, n, src_stride, dst_stride } => {
                let (x, y) = (host(a[0]), host_mut(a[1]));
                for r in 0..rows {
                    y[r * dst_stride..r * dst_stride + n].copy_from_slice(&x[r * src_stride..r * src_stride + n]);
                }
            }
            ResOp::Scale { n, alpha } => host_mut(a[0])[..n].iter_mut().for_each(|v| *v *= alpha),
            ResOp::Fill { n, value } => host_mut(a[0])[..n].fill(value),
            ResOp::GateMul { n } => {
                let (g, x) = (host(a[0]), host_mut(a[1]));
                for i in 0..n {
                    x[i] *= sigmoid(g[i]);
                }
            }
            ResOp::HcPreAct { n_tok, dr, rank, streams, inject } => {
                let (dm, m, inj) = (host(a[0]), host_mut(a[1]), host_mut(a[2]));
                let sf = streams as f32;
                for t in 0..n_tok {
                    for r in 0..rank {
                        m[t * rank + r] = silu(dm[t * dr + r] / sf);
                    }
                    if inject {
                        for k in 0..streams {
                            inj[t * streams + k] = 2.0 * sigmoid(dm[t * dr + rank + k] / sf);
                        }
                    }
                }
            }
            ResOp::DeltaNetGates { n_tok, n_v_heads: nv } => {
                let (ba, av, dtb) = (host(a[0]), host(a[1]), host(a[2]));
                let (g, beta) = (host_mut(a[3]), host_mut(a[4]));
                for t in 0..n_tok {
                    for h in 0..nv {
                        beta[t * nv + h] = sigmoid(ba[t * 2 * nv + h]);
                        g[t * nv + h] = av[h] * softplus(ba[t * 2 * nv + nv + h] + dtb[h]);
                    }
                }
            }
            ResOp::PleGate { n_tok, streams, hidden: h } => {
                let (key, qn, val, gv) = (host(a[0]), host(a[1]), host(a[2]), host_mut(a[3]));
                for t in 0..n_tok {
                    for k in 0..streams {
                        let o = (t * streams + k) * h;
                        let dot: f32 = (0..h).map(|i| key[o + i] * qn[o + i]).sum::<f32>() / (h as f32).sqrt();
                        let sg = sigmoid(dot.abs().max(1e-6).sqrt() * dot.signum());
                        for i in 0..h {
                            gv[o + i] = sg * val[t * h + i];
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

/// Depthwise causal conv. `w` is ggml `[kernel, ch]` (taps contiguous per channel, last tap = current input).
/// `state` holds the previous `(kernel-1)*dilation` inputs (oldest first), updated in place.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_causal(x: &[f32], w: &[f32], state: &mut [f32], y: &mut [f32], ch: usize, kernel: usize, dil: usize, act: bool) {
    let hist = (kernel - 1) * dil;
    let t = x.len() / ch;
    // window = state ++ x  (time-major)
    let at = |i: isize, c: usize, x: &[f32], state: &[f32]| -> f32 {
        if i < hist as isize { state[i as usize * ch + c] } else { x[(i as usize - hist) * ch + c] }
    };
    for ti in 0..t {
        let cur = (ti + hist) as isize;
        for c in 0..ch {
            let mut s = 0.0;
            for k in 0..kernel {
                let src = cur - ((kernel - 1 - k) * dil) as isize;
                s += w[c * kernel + k] * at(src, c, x, state);
            }
            y[ti * ch + c] = if act { silu(s) } else { s };
        }
    }
    // update state: last `hist` inputs of window
    let total = hist + t;
    let mut ns = vec![0.0f32; hist * ch];
    for i in 0..hist {
        let src = (total - hist + i) as isize;
        for c in 0..ch {
            ns[i * ch + c] = at(src, c, x, state);
        }
    }
    state.copy_from_slice(&ns);
}

/// One Gated-DeltaNet step for one v-head (HF torch_recurrent_gated_delta_rule):
/// S = S·exp(g); kv = Sᵀk; δ = (v − kv)·β; S += k δᵀ; o = Sᵀq.  S is [dk][dv].
pub fn deltanet_step(q: &[f32], k: &[f32], v: &[f32], g: f32, beta: f32, s: &mut [f32], out: &mut [f32]) {
    let dk = q.len();
    let dv = v.len();
    let decay = g.exp();
    let mut kv = vec![0.0f32; dv];
    for i in 0..dk {
        let row = &mut s[i * dv..(i + 1) * dv];
        let ki = k[i];
        for j in 0..dv {
            row[j] *= decay;
            kv[j] += row[j] * ki;
        }
    }
    for j in 0..dv {
        kv[j] = (v[j] - kv[j]) * beta;
    }
    out.fill(0.0);
    for i in 0..dk {
        let row = &mut s[i * dv..(i + 1) * dv];
        let ki = k[i];
        let qi = q[i];
        for j in 0..dv {
            row[j] += ki * kv[j];
            out[j] += row[j] * qi;
        }
    }
}
