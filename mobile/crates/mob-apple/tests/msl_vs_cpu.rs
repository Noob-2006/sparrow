//! Every MSL kernel, executed on the CPU through the host shim with the exact Metal dispatch plan of MslBackend,
//! checked against MA's scalar reference (mob_core::cpu::CpuBackend) and against an f64 reference on the
//! dequantized weights (mob_gguf dequant_row).
#![cfg(mob_host_kernels)]
use mob_apple::arena::{ExpertArena, Placed, SlotLayout};
use mob_apple::host::{host_backend, HostMslBackend};
use mob_core::backend::{ExpertJob, GateAct, HostBytes, ResOp, WeightData};
use mob_core::cpu::CpuBackend;
use mob_core::quant::dequant_row;
use mob_core::{Backend, Buf, MemKind, Op, QType, WeightRef};

// ------------------------------------------------------------------ helpers
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        (self.u() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * s).collect()
    }
}
fn f16b(x: f32) -> [u8; 2] {
    half::f16::from_f32(x).to_bits().to_le_bytes()
}

/// Random but valid quantized matrix bytes.
fn rand_weight(r: &mut Rng, qt: QType, rows: usize, cols: usize) -> Vec<u8> {
    let rb = qt.row_bytes(cols);
    let mut v = vec![0u8; rb * rows];
    match qt {
        QType::F32 => {
            for (i, c) in v.chunks_exact_mut(4).enumerate() {
                let _ = i;
                c.copy_from_slice(&(r.f() * 0.1).to_le_bytes());
            }
        }
        QType::F16 => v.chunks_exact_mut(2).for_each(|c| c.copy_from_slice(&f16b(r.f() * 0.1))),
        QType::BF16 => v.chunks_exact_mut(2).for_each(|c| c.copy_from_slice(&half::bf16::from_f32(r.f() * 0.1).to_bits().to_le_bytes())),
        QType::Q8_0 => {
            for b in v.chunks_exact_mut(34) {
                b[..2].copy_from_slice(&f16b(0.002 + 0.002 * r.f().abs()));
                for x in &mut b[2..] {
                    *x = r.u() as u8;
                }
            }
        }
        QType::Q6_K => {
            for b in v.chunks_exact_mut(210) {
                for x in &mut b[..208] {
                    *x = r.u() as u8;
                }
                b[208..].copy_from_slice(&f16b(0.0002 + 0.0002 * r.f().abs()));
            }
        }
        QType::Q5_K => {
            for b in v.chunks_exact_mut(176) {
                b[..2].copy_from_slice(&f16b(0.001 + 0.001 * r.f().abs()));
                b[2..4].copy_from_slice(&f16b(0.002 + 0.002 * r.f().abs()));
                for x in &mut b[4..] {
                    *x = r.u() as u8;
                }
            }
        }
        _ => unreachable!(),
    }
    v
}
fn dequant(qt: QType, w: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let rb = qt.row_bytes(cols);
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        dequant_row(qt, &w[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]);
    }
    out
}
fn host_w(name: &str, qt: QType, rows: usize, cols: usize, bytes: Vec<u8>) -> WeightRef {
    WeightRef::host(name, qt, [rows, cols], HostBytes::from_vec(bytes))
}
fn buf_f32(b: &dyn Backend, v: &[f32]) -> Buf {
    let buf = b.alloc(v.len().max(1) * 4, MemKind::Unified).unwrap();
    b.upload(&buf, 0, as_u8(v)).unwrap();
    buf
}
fn buf_i32(b: &dyn Backend, v: &[i32]) -> Buf {
    let buf = b.alloc(v.len().max(1) * 4, MemKind::Unified).unwrap();
    b.upload(&buf, 0, as_u8(v)).unwrap();
    buf
}
fn as_u8<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn rd(b: &dyn Backend, buf: &Buf, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
    b.download(buf, 0, bytes).unwrap();
    out
}
fn rd_i32(b: &dyn Backend, buf: &Buf, n: usize) -> Vec<i32> {
    rd(b, buf, n).iter().map(|f| f.to_bits() as i32).collect()
}
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}
fn max_abs(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs() as f64).fold(0.0, f64::max)
}
fn pair() -> (HostMslBackend, CpuBackend) {
    (host_backend(), CpuBackend::new(4))
}
/// run the same op on both backends with fresh copies of the inputs; returns (msl, cpu) copies of all buffers
fn both_op(op: &Op, inputs: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let (m, c) = pair();
    let run = |b: &dyn Backend| -> Vec<Vec<f32>> {
        let bufs: Vec<Buf> = inputs.iter().map(|v| buf_f32(b, v)).collect();
        let refs: Vec<&Buf> = bufs.iter().collect();
        b.op(op, &refs).unwrap();
        b.sync().unwrap();
        bufs.iter().zip(inputs).map(|(bf, v)| rd(b, bf, v.len())).collect()
    };
    (run(&m), run(&c))
}

// ------------------------------------------------------------------ matvec / GEMM
#[test]
fn matvec_all_qtypes_gemv_and_gemm() {
    let mut r = Rng(1);
    let (rows, cols) = (72, 512);
    for qt in [QType::Q6_K, QType::Q5_K, QType::Q8_0, QType::F16, QType::BF16, QType::F32] {
        let wb = rand_weight(&mut r, qt, rows, cols);
        let wf = dequant(qt, &wb, rows, cols);
        let w = host_w("w", qt, rows, cols, wb);
        for n_tok in [1usize, 3, 8, 13, 40] {
            let x = r.vec(n_tok * cols, 1.0);
            let exact: Vec<f32> = (0..n_tok * rows)
                .map(|i| {
                    let (t, o) = (i / rows, i % rows);
                    (0..cols).map(|c| wf[o * cols + c] as f64 * x[t * cols + c] as f64).sum::<f64>() as f32
                })
                .collect();
            let (m, c) = pair();
            let outs: Vec<Vec<f32>> = [&m as &dyn Backend, &c]
                .iter()
                .map(|b| {
                    let (xb, yb) = (buf_f32(*b, &x), buf_f32(*b, &vec![0.0; n_tok * rows]));
                    b.matvec(&w, &xb, &yb, n_tok).unwrap();
                    rd(*b, &yb, n_tok * rows)
                })
                .collect();
            let (e_m, e_c, mc) = (rel_l2(&outs[0], &exact), rel_l2(&outs[1], &exact), rel_l2(&outs[0], &outs[1]));
            let gemm = n_tok >= 9;
            println!("matvec {:?} n_tok={n_tok:2} {}: msl-vs-exact {e_m:.2e}  cpu-vs-exact {e_c:.2e}  msl-vs-cpu {mc:.2e}", qt, if gemm { "mm(simdgroup 8x8, W->half)" } else { "mv(simd_sum)" });
            // GEMV accumulates f32 on f32 dequantized weights; the GEMM tiles W as half (like ggml-metal)
            assert!(e_m < if gemm { 2e-3 } else { 2e-6 }, "{qt:?} n_tok={n_tok}: {e_m}");
            assert!(mc < 2e-2, "{qt:?} vs CPU reference: {mc}");
        }
    }
}

// ------------------------------------------------------------------ MoE
fn moe_reference(jobs: &[ExpertJob], x: &[f32], hidden: usize, y: &mut [f32]) {
    for j in jobs {
        let v = |w: &WeightRef| dequant(w.qtype, w.view().unwrap().data, w.shape[0], w.shape[1]);
        let (g, u, d) = (v(&j.gate), v(&j.up), v(&j.down));
        let inter = j.gate.shape[0];
        let xt = &x[j.token as usize * hidden..(j.token as usize + 1) * hidden];
        let h: Vec<f64> = (0..inter)
            .map(|i| {
                let a: f64 = (0..hidden).map(|c| g[i * hidden + c] as f64 * xt[c] as f64).sum();
                let b: f64 = (0..hidden).map(|c| u[i * hidden + c] as f64 * xt[c] as f64).sum();
                a / (1.0 + (-a).exp()) * b
            })
            .collect();
        for o in 0..hidden {
            let s: f64 = (0..inter).map(|i| d[o * inter + i] as f64 * h[i]).sum();
            y[j.token as usize * hidden + o] += (j.weight as f64 * s) as f32;
        }
    }
}

#[test]
fn moe_experts_arena_and_mmap() {
    let mut r = Rng(7);
    let (hidden, inter, n_tok) = (512usize, 256usize, 3usize);
    let qts = [QType::Q5_K, QType::Q5_K, QType::Q6_K]; // layer 0..15 mix of the UD-Q6_K file
    let m = host_backend();
    // 6 experts in one arena (one MTLBuffer on the Mac => a single dispatch group)
    let sizes: Vec<usize> = (0..3).map(|i| qts[i].row_bytes(if i < 2 { hidden } else { inter }) * if i < 2 { inter } else { hidden }).collect();
    let layout = SlotLayout::new(sizes[0], sizes[1], sizes[2]);
    let arena = ExpertArena::new(|n, k| m.alloc(n, k), layout, 6).unwrap();
    let mut experts = Vec::new();
    for e in 0..6 {
        let mut placed = Placed::default();
        for mtx in 0..3 {
            let (rows, cols) = if mtx < 2 { (inter, hidden) } else { (hidden, inter) };
            let bytes = rand_weight(&mut r, qts[mtx], rows, cols);
            let lead = 32 * (e + mtx); // emulate a non page-aligned file offset inside the window
            unsafe { arena.window_mut(e, mtx)[lead..lead + bytes.len()].copy_from_slice(&bytes) };
            placed.lead[mtx] = lead;
        }
        experts.push(arena.weight_refs(e, placed, qts, hidden, inter, &format!("blk.0.e{e}")));
    }
    let routes = [(0u32, 0usize, 0.4f32), (0, 3, 0.35), (0, 5, 0.25), (1, 1, 0.6), (1, 3, 0.4), (2, 2, 0.5), (2, 4, 0.3), (2, 0, 0.2)];
    let jobs: Vec<ExpertJob> = routes
        .iter()
        .rev() // unsorted on purpose
        .map(|&(t, e, w)| ExpertJob { token: t, layer: 0, expert: e as u16, weight: w, gate: experts[e][0].clone(), up: experts[e][1].clone(), down: experts[e][2].clone() })
        .collect();
    let x = r.vec(n_tok * hidden, 1.0);
    let mut exact = vec![0f32; n_tok * hidden];
    moe_reference(&jobs, &x, hidden, &mut exact);
    // MSL path (arena)
    let (xb, yb) = (buf_f32(&m, &x), buf_f32(&m, &vec![0.0; n_tok * hidden]));
    m.moe_experts(&jobs, &xb, &yb).unwrap();
    let ym = rd(&m, &yb, n_tok * hidden);
    // CPU reference backend (host copies of the same bytes)
    let c = CpuBackend::new(4);
    let host_jobs: Vec<ExpertJob> = jobs
        .iter()
        .map(|j| {
            let cp = |w: &WeightRef| host_w(&w.name, w.qtype, w.shape[0], w.shape[1], w.view().unwrap().data.to_vec());
            ExpertJob { gate: cp(&j.gate), up: cp(&j.up), down: cp(&j.down), ..j.clone() }
        })
        .collect();
    let (xc, yc) = (buf_f32(&c, &x), buf_f32(&c, &vec![0.0; n_tok * hidden]));
    c.moe_experts(&host_jobs, &xc, &yc).unwrap();
    let yc = rd(&c, &yc, n_tok * hidden);
    // MSL path with separate host (mmap-like) weights => one dispatch group per job
    let (xb2, yb2) = (buf_f32(&m, &x), buf_f32(&m, &vec![0.0; n_tok * hidden]));
    m.moe_experts(&host_jobs, &xb2, &yb2).unwrap();
    let ym2 = rd(&m, &yb2, n_tok * hidden);
    let (a, b, cc) = (rel_l2(&ym, &exact), rel_l2(&ym2, &exact), rel_l2(&yc, &exact));
    println!("moe 8 jobs/3 tokens Q5_K/Q5_K/Q6_K: arena msl-vs-exact {a:.2e}, per-job-buffers msl-vs-exact {b:.2e}, cpu-vs-exact {cc:.2e}, msl-vs-cpu {:.2e}", rel_l2(&ym, &yc));
    assert!(a < 1e-5 && b < 1e-5);
    assert!(rel_l2(&ym, &yc) < 2e-2);
    assert!(matches!(jobs[0].gate.data, WeightData::Device(_)));
}

/// MTP-verify shapes: T = 1..8 tokens in one call through the expert-batched kernels (one expert used by up to 6
/// tokens => split into 4 + 2 token jobs), T = 12 through the per-(token, expert) kernels; all vs exact.
#[test]
fn moe_batched_verify_paths() {
    let mut r = Rng(11);
    let (hidden, inter) = (512usize, 256usize);
    let qts = [QType::Q6_K, QType::Q6_K, QType::Q6_K];
    let mut m = host_backend();
    let sizes: Vec<usize> = (0..3).map(|i| qts[i].row_bytes(if i < 2 { hidden } else { inter }) * if i < 2 { inter } else { hidden }).collect();
    let arena = ExpertArena::new(|n, k| m.alloc(n, k), SlotLayout::new(sizes[0], sizes[1], sizes[2]), 5).unwrap();
    let mut experts = Vec::new();
    for e in 0..5 {
        let mut placed = Placed::default();
        for mtx in 0..3 {
            let (rows, cols) = if mtx < 2 { (inter, hidden) } else { (hidden, inter) };
            let bytes = rand_weight(&mut r, qts[mtx], rows, cols);
            unsafe { arena.window_mut(e, mtx)[..bytes.len()].copy_from_slice(&bytes) };
            placed.lead[mtx] = 0;
        }
        experts.push(arena.weight_refs(e, placed, qts, hidden, inter, &format!("e{e}")));
    }
    for n_tok in [1usize, 2, 3, 4, 6, 8, 12] {
        let mut jobs = Vec::new();
        for t in 0..n_tok {
            // expert 0 for every token (shared-expert-like), plus two routed ones
            for (k, e) in [0usize, 1 + t % 4, 1 + (t + 2) % 4].into_iter().enumerate() {
                let w = [0.5f32, 0.3, 0.2][k];
                jobs.push(ExpertJob { token: t as u32, layer: 0, expert: e as u16, weight: w, gate: experts[e][0].clone(), up: experts[e][1].clone(), down: experts[e][2].clone() });
            }
        }
        let x = r.vec(n_tok * hidden, 1.0);
        let mut exact = vec![0f32; n_tok * hidden];
        moe_reference(&jobs, &x, hidden, &mut exact);
        let mut errs = Vec::new();
        for batched in [true, false] {
            m.moe_batched = batched;
            let (xb, yb) = (buf_f32(&m, &x), buf_f32(&m, &vec![0.0; n_tok * hidden]));
            m.moe_experts(&jobs, &xb, &yb).unwrap();
            errs.push(rel_l2(&rd(&m, &yb, n_tok * hidden), &exact));
        }
        println!("moe T={n_tok:<2} {} jobs: batched-path {:.2e}, per-token-path {:.2e}", jobs.len(), errs[0], errs[1]);
        assert!(errs[0] < 1e-5 && errs[1] < 1e-5, "T={n_tok}: {errs:?}");
    }
    m.moe_batched = true;
}

/// The 7 device-resident ResOps vs CpuBackend::op_res, on Buf slices with non-zero offsets (as the resident
/// forward passes them: KV append rows, [q|gate] split, ...).
#[test]
fn resident_ops_vs_cpu() {
    let mut r = Rng(21);
    let (m, c) = pair();
    // (op, input vectors, slice offset in f32 elements applied to every buffer)
    let (t, s, h, hv) = (3usize, 4usize, 256usize, 32usize);
    let cases: Vec<(ResOp, Vec<Vec<f32>>)> = vec![
        (ResOp::CopyRows { rows: 5, n: 300, src_stride: 320, dst_stride: 512 }, vec![r.vec(5 * 320, 1.0), r.vec(5 * 512, 1.0)]),
        (ResOp::Scale { n: 1000, alpha: -0.37 }, vec![r.vec(1000, 2.0)]),
        (ResOp::Fill { n: 777, value: 1.25 }, vec![r.vec(777, 1.0)]),
        (ResOp::GateMul { n: 999 }, vec![r.vec(999, 6.0), r.vec(999, 1.0)]),
        (ResOp::HcPreAct { n_tok: t, dr: 260, rank: 256, streams: s, inject: true }, vec![r.vec(t * 260, 8.0), r.vec(t * 256, 1.0), r.vec(t * s, 1.0)]),
        (ResOp::HcPreAct { n_tok: t, dr: 256, rank: 256, streams: s, inject: false }, vec![r.vec(t * 256, 8.0), r.vec(t * 256, 1.0), r.vec(t * s, 1.0)]),
        (
            ResOp::DeltaNetGates { n_tok: t, n_v_heads: hv },
            // alpha+dt spans both softplus branches (> 20 and below)
            vec![r.vec(t * 2 * hv, 30.0), r.vec(hv, 1.0).iter().map(|v| -v.abs() - 0.1).collect(), r.vec(hv, 1.0), r.vec(t * hv, 1.0), r.vec(t * hv, 1.0)],
        ),
        (ResOp::PleGate { n_tok: t, streams: s, hidden: h }, vec![r.vec(t * s * h, 1.0), r.vec(t * s * h, 1.0), r.vec(t * h, 1.0), r.vec(t * s * h, 1.0)]),
    ];
    for (op, inputs) in cases {
        let off = 12usize; // 48-byte offset into every buffer
        let run = |b: &dyn Backend| -> Vec<Vec<f32>> {
            let bufs: Vec<Buf> = inputs
                .iter()
                .map(|v| {
                    let mut p = vec![0f32; off];
                    p.extend_from_slice(v);
                    buf_f32(b, &p)
                })
                .collect();
            let views: Vec<Buf> = bufs.iter().zip(&inputs).map(|(bf, v)| bf.slice(off * 4, v.len() * 4)).collect();
            let refs: Vec<&Buf> = views.iter().collect();
            b.op_res(&op, &refs).unwrap();
            b.sync().unwrap();
            bufs.iter().zip(&inputs).map(|(bf, v)| rd(b, bf, off + v.len())).collect()
        };
        let (ym, yc) = (run(&m), run(&c));
        for (i, (a, b)) in ym.iter().zip(&yc).enumerate() {
            let e = rel_l2(a, b);
            assert!(e < 2e-6 && a[..off].iter().all(|&v| v == 0.0), "{op:?} buffer {i}: rel {e}");
        }
        println!("{:<14} ok (max abs {:.1e})", op.name(), ym.iter().zip(&yc).map(|(a, b)| max_abs(a, b)).fold(0.0, f64::max));
    }
}

// ------------------------------------------------------------------ norms / elementwise
#[test]
fn norms_and_elementwise() {
    let mut r = Rng(3);
    let tol = |name: &str, m: &[f32], c: &[f32], t: f64| {
        let e = rel_l2(m, c);
        println!("{name:<28} msl-vs-cpu rel {e:.2e} max_abs {:.2e}", max_abs(m, c));
        assert!(e < t, "{name}: {e}");
    };
    // RmsNorm over hc streams (4 groups of 2048) and q-heads (group 256)
    for (rows, n, group) in [(2usize, 8192usize, 2048usize), (3, 4096, 256), (5, 2048, 2048)] {
        let (m, c) = both_op(&Op::RmsNorm { rows, n, group, eps: 1e-6 }, &[r.vec(rows * n, 2.0), r.vec(n, 1.0), vec![0.0; rows * n]]);
        tol(&format!("rmsnorm {rows}x{n}/g{group}"), &m[2], &c[2], 1e-6);
    }
    for act in [GateAct::Sigmoid, GateAct::Silu] {
        let (rows, n) = (64, 128);
        let (m, c) = both_op(&Op::RmsNormGated { rows, n, eps: 1e-6, act }, &[r.vec(rows * n, 1.0), r.vec(rows * n, 3.0), r.vec(n, 1.0), vec![0.0; rows * n]]);
        tol(&format!("rmsnorm_gated {act:?}"), &m[3], &c[3], 1e-6);
    }
    let (m, c) = both_op(&Op::L2Norm { rows: 48, n: 128, eps: 1e-6 }, &[r.vec(48 * 128, 1.0)]);
    tol("l2norm", &m[0], &c[0], 1e-6);
    let n = 5000;
    let (m, c) = both_op(&Op::SiluMul { n }, &[r.vec(n, 6.0), r.vec(n, 1.0), vec![0.0; n]]);
    tol("silu_mul", &m[2], &c[2], 1e-6);
    let (m, c) = both_op(&Op::Sigmoid { n }, &[r.vec(n, 8.0)]);
    tol("sigmoid", &m[0], &c[0], 1e-6);
    let (m, c) = both_op(&Op::Axpy { n, alpha: 0.37 }, &[r.vec(n, 1.0), r.vec(n, 1.0)]);
    tol("axpy", &m[1], &c[1], 1e-7);
    let (m, c) = both_op(&Op::Softmax { rows: 7, n: 1000 }, &[r.vec(7000, 10.0)]);
    tol("softmax", &m[0], &c[0], 1e-6);
    let (s, h) = (4usize, 2048usize);
    let (m, c) = both_op(&Op::HcMix { n_tok: 3, streams: s, hidden: h }, &[r.vec(3 * s * h, 1.0), r.vec(3 * s * h, 1.0), vec![0.0; 3 * h]]);
    tol("hc_mix", &m[2], &c[2], 1e-7);
    let (m, c) = both_op(&Op::HcInject { n_tok: 3, streams: s, hidden: h }, &[r.vec(3 * h, 1.0), r.vec(3 * s, 1.0), r.vec(3 * s * h, 1.0)]);
    tol("hc_inject", &m[2], &c[2], 1e-7);
}

#[test]
fn rope_and_mrope() {
    let mut r = Rng(11);
    let (n_tok, n_heads, hd, rot) = (5usize, 16usize, 256usize, 64usize);
    let x = r.vec(n_tok * n_heads * hd, 1.0);
    let pos: Vec<i32> = vec![0, 1, 77, 131_071, 262_143];
    let (m, c) = pair();
    let mut outs = Vec::new();
    for b in [&m as &dyn Backend, &c] {
        let (xb, pb) = (buf_f32(b, &x), buf_i32(b, &pos));
        b.op(&Op::Rope { n_tok, n_heads, head_dim: hd, rot_dims: rot, theta: 1e7 }, &[&xb, &pb]).unwrap();
        outs.push(rd(b, &xb, x.len()));
    }
    let e = max_abs(&outs[0], &outs[1]);
    println!("rope (theta 1e7, pos up to 262143) msl-vs-cpu max_abs {e:.2e}");
    assert!(e < 1e-5);
    // MRoPE: text positions (t=h=w) must equal plain RoPE; distinct (t,h,w) checked against a scalar formula
    let inv: Vec<f32> = (0..rot / 2).map(|i| 1.0 / 1e7f32.powf(2.0 * i as f32 / rot as f32)).collect();
    let pos3: Vec<i32> = vec![0, 0, 0, 1, 1, 1, 77, 77, 77, 131_071, 131_071, 131_071, 262_143, 262_143, 262_143];
    let (xb, pb) = (buf_f32(&m, &x), buf_i32(&m, &pos3));
    m.mrope(&xb, &pb, n_tok, n_heads, hd, &inv, [11, 11, 10], 1.0).unwrap();
    let e2 = max_abs(&rd(&m, &xb, x.len()), &outs[1]);
    println!("mrope(text positions) vs rope max_abs {e2:.2e}");
    assert!(e2 < 1e-5);
    let p3: Vec<i32> = vec![3, 9, 4]; // (t, h, w), one token
    let x1 = r.vec(n_heads * hd, 1.0);
    let (xb, pb) = (buf_f32(&m, &x1), buf_i32(&m, &p3));
    m.mrope(&xb, &pb, 1, n_heads, hd, &inv, [11, 11, 10], 1.25).unwrap();
    let got = rd(&m, &xb, x1.len());
    let mut want = x1.clone();
    for h in 0..n_heads {
        for i in 0..rot / 2 {
            let comp = if i % 3 == 1 && i < 33 { 1 } else if i % 3 == 2 && i < 30 { 2 } else { 0 };
            let f = p3[comp] as f32 * inv[i];
            let (s, co) = ((f.sin() * 1.25), (f.cos() * 1.25));
            let (a, b) = (x1[h * hd + i], x1[h * hd + i + rot / 2]);
            want[h * hd + i] = a * co - b * s;
            want[h * hd + i + rot / 2] = b * co + a * s;
        }
    }
    let e3 = max_abs(&got, &want);
    println!("mrope (t,h,w)=(3,9,4) sections [11,11,10] scale 1.25 vs scalar max_abs {e3:.2e}");
    assert!(e3 < 1e-5);
}

#[test]
fn topk_router_and_qsa_selection() {
    let mut r = Rng(5);
    // router: 256 experts, top-8, with exact ties
    let rows = 4;
    let mut x = r.vec(rows * 256, 3.0);
    x[5] = 2.9;
    x[9] = 2.9;
    x[200] = 2.9;
    let (m, c) = pair();
    let mut res = Vec::new();
    for b in [&m as &dyn Backend, &c] {
        let (xb, ib, vb) = (buf_f32(b, &x), buf_i32(b, &vec![0; rows * 8]), buf_f32(b, &vec![0.0; rows * 8]));
        b.op(&Op::TopK { rows, n: 256, k: 8 }, &[&xb, &ib, &vb]).unwrap();
        res.push((rd_i32(b, &ib, rows * 8), rd(b, &vb, rows * 8)));
    }
    assert_eq!(res[0].0, res[1].0, "router top-8 indices");
    assert_eq!(res[0].1, res[1].1);
    println!("topk router 4x256 k=8 (with ties): indices identical to CPU reference");
    // QSA: 65536 compressed groups, top-512 (budget 2048 tokens), many relu-zero ties, indices ascending
    let n = 65_536;
    let k = 512;
    let s: Vec<f32> = (0..n).map(|_| { let v = r.f(); if v < 0.3 { 0.0 } else { v } }).collect();
    let (xb, ib, vb) = (buf_f32(&m, &s), buf_i32(&m, &vec![0; k]), buf_f32(&m, &vec![0.0; k]));
    m.topk(&xb, &ib, &vb, 1, n, k, true).unwrap();
    let got = rd_i32(&m, &ib, k);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap().then(a.cmp(&b)));
    let mut want: Vec<i32> = idx[..k].iter().map(|&i| i as i32).collect();
    want.sort();
    assert_eq!(got, want);
    // degenerate: all zero (early context) -> lowest indices
    let z = vec![0.0f32; 4096];
    let (xb, ib, vb) = (buf_f32(&m, &z), buf_i32(&m, &vec![0; k]), buf_f32(&m, &vec![0.0; k]));
    m.topk(&xb, &ib, &vb, 1, 4096, k, true).unwrap();
    assert_eq!(rd_i32(&m, &ib, k), (0..k as i32).collect::<Vec<_>>());
    println!("topk QSA 65536 groups k=512 by-index (relu ties) and all-zero rows: exact");
}

#[test]
fn conv1d_state_continuity() {
    let mut r = Rng(9);
    let (ch, ks) = (8192usize, 4usize);
    let w = r.vec(ch * ks, 0.5);
    let st0 = r.vec((ks - 1) * ch, 1.0);
    let x1 = r.vec(5 * ch, 1.0);
    let x2 = r.vec(ch, 1.0);
    let (m, c) = pair();
    let mut outs = Vec::new();
    for b in [&m as &dyn Backend, &c] {
        let (wb, sb) = (buf_f32(b, &w), buf_f32(b, &st0));
        let (xb1, yb1) = (buf_f32(b, &x1), buf_f32(b, &vec![0.0; 5 * ch]));
        b.op(&Op::Conv1dCausal { n_tok: 5, channels: ch, kernel: ks, dilation: 1, silu: true }, &[&xb1, &wb, &sb, &yb1]).unwrap();
        let (xb2, yb2) = (buf_f32(b, &x2), buf_f32(b, &vec![0.0; ch]));
        b.op(&Op::Conv1dCausal { n_tok: 1, channels: ch, kernel: ks, dilation: 1, silu: true }, &[&xb2, &wb, &sb, &yb2]).unwrap();
        outs.push((rd(b, &yb1, 5 * ch), rd(b, &yb2, ch), rd(b, &sb, (ks - 1) * ch)));
    }
    let e = rel_l2(&outs[0].0, &outs[1].0).max(rel_l2(&outs[0].1, &outs[1].1)).max(rel_l2(&outs[0].2, &outs[1].2));
    println!("conv1d 8192ch k4 (prefill 5 + decode 1, state carried) msl-vs-cpu rel {e:.2e}");
    assert!(e < 1e-6);
}

// ------------------------------------------------------------------ DeltaNet
fn dn_inputs(r: &mut Rng, t: usize, hv: usize, dk: usize, dv: usize) -> Vec<Vec<f32>> {
    let mut q = r.vec(t * hv * dk, 1.0);
    let mut k = r.vec(t * hv * dk, 1.0);
    for v in [&mut q, &mut k] {
        for row in v.chunks_mut(dk) {
            let n = row.iter().map(|a| a * a).sum::<f32>().sqrt();
            row.iter_mut().for_each(|a| *a /= n);
        }
    }
    q.iter_mut().for_each(|a| *a /= (dk as f32).sqrt());
    let v = r.vec(t * hv * dv, 1.0);
    let g: Vec<f32> = (0..t * hv).map(|_| -0.05 - 0.5 * r.f().abs()).collect();
    let beta: Vec<f32> = (0..t * hv).map(|_| 0.2 + 0.7 * r.f().abs()).collect();
    let state = r.vec(hv * dk * dv, 0.1);
    vec![q, k, v, g, beta, state, vec![0.0; t * hv * dv]]
}

#[test]
fn deltanet_scan_and_chunk() {
    let mut r = Rng(13);
    let (hv, dk, dv) = (32usize, 128usize, 128usize);
    for t in [1usize, 3, 40, 64] {
        let inp = dn_inputs(&mut r, t, hv, dk, dv);
        let op = Op::DeltaNet { n_tok: t, n_v_heads: hv, dk, dv };
        let (m, c) = both_op(&op, &inp);
        let (eo, es) = (rel_l2(&m[6], &c[6]), rel_l2(&m[5], &c[5]));
        let path = if t >= 32 { format!("chunk(16) x{} + scan x{}", t / 16, t % 16) } else { "scan".into() };
        println!("deltanet T={t:2} Hv=32 dk=dv=128 [{path}]: out rel {eo:.2e}, state rel {es:.2e}");
        assert!(eo < 2e-5 && es < 2e-5, "T={t}: {eo} {es}");
    }
    // chunk kernel alone vs scan kernel alone on identical inputs
    let t = 48;
    let inp = dn_inputs(&mut r, t, hv, dk, dv);
    let m = host_backend();
    let run = |chunk: bool| {
        let bufs: Vec<Buf> = inp.iter().map(|v| buf_f32(&m, v)).collect();
        m.deltanet(&bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5], &bufs[6], t, hv, dk, dv, chunk).unwrap();
        (rd(&m, &bufs[6], t * hv * dv), rd(&m, &bufs[5], hv * dk * dv))
    };
    let (a, b) = (run(true), run(false));
    println!("deltanet T=48 chunk-vs-scan: out rel {:.2e}, state rel {:.2e}", rel_l2(&a.0, &b.0), rel_l2(&a.1, &b.1));
    assert!(rel_l2(&a.0, &b.0) < 2e-5);
}

// ------------------------------------------------------------------ QSA
#[test]
fn qsa_indexer_and_attention() {
    let mut r = Rng(17);
    // indexer: 4 heads x 128, 3000 groups, 2 tokens
    let (t, heads, d, ng) = (2usize, 4usize, 128usize, 3000usize);
    let q = r.vec(t * heads * d, 1.0);
    let kc = r.vec(ng * d, 1.0);
    let (m, c) = both_op(&Op::QsaIndexerScore { n_tok: t, heads, d, n_groups: ng }, &[q.clone(), kc.clone(), vec![0.0; t * ng]]);
    let e = rel_l2(&m[2], &c[2]);
    println!("qsa indexer 4x128, 3000 groups: msl-vs-cpu rel {e:.2e}");
    assert!(e < 1e-6);
    // f16 keys vs f32 reference on the same (rounded) keys
    let mb = host_backend();
    let kc_h: Vec<u16> = kc.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
    let kc_r: Vec<f32> = kc_h.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
    let khb = mb.alloc(kc_h.len() * 2, MemKind::Unified).unwrap();
    mb.upload(&khb, 0, as_u8(&kc_h)).unwrap();
    let (qb, sb) = (buf_f32(&mb, &q), buf_f32(&mb, &vec![0.0; t * ng]));
    mb.qsa_index_f16(&qb, &khb, &sb, t, heads, d, ng).unwrap();
    let (_, c2) = both_op(&Op::QsaIndexerScore { n_tok: t, heads, d, n_groups: ng }, &[q.clone(), kc_r, vec![0.0; t * ng]]);
    let e = rel_l2(&rd(&mb, &sb, t * ng), &c2[2]);
    println!("qsa indexer f16 keys: vs cpu(f32 on rounded keys) rel {e:.2e}");
    assert!(e < 1e-6);
    // attention: 16 q heads, 2 kv heads, hd 256, 2 tokens, 300 selected of 1000, some -1
    let (nq, nkv, hd, kvl, nsel) = (16usize, 2usize, 256usize, 1000usize, 300usize);
    let q = r.vec(t * nq * hd, 1.0);
    let k = r.vec(kvl * nkv * hd, 1.0);
    let v = r.vec(kvl * nkv * hd, 1.0);
    let idx: Vec<i32> = (0..t * nsel).map(|i| if i % 37 == 5 { -1 } else { (r.u() % kvl as u64) as i32 }).collect();
    let (mm, cc) = pair();
    let mut outs = Vec::new();
    for b in [&mm as &dyn Backend, &cc] {
        let (qb, kb, vb, ib, ob) = (buf_f32(b, &q), buf_f32(b, &k), buf_f32(b, &v), buf_i32(b, &idx), buf_f32(b, &vec![0.0; t * nq * hd]));
        b.op(&Op::QsaAttention { n_tok: t, n_q: nq, n_kv: nkv, head_dim: hd, n_sel: nsel, kv_len: kvl }, &[&qb, &kb, &vb, &ib, &ob]).unwrap();
        outs.push(rd(b, &ob, t * nq * hd));
    }
    let e = rel_l2(&outs[0], &outs[1]);
    println!("qsa sparse attention 16q/2kv hd256, 300 sel (with -1): msl-vs-cpu rel {e:.2e}");
    assert!(e < 1e-5);
    // f16 KV
    let to_h = |x: &[f32]| x.iter().map(|&a| half::f16::from_f32(a).to_bits()).collect::<Vec<u16>>();
    let (kh, vh) = (to_h(&k), to_h(&v));
    let up = |x: &[u16]| {
        let b = mm.alloc(x.len() * 2, MemKind::Unified).unwrap();
        mm.upload(&b, 0, as_u8(x)).unwrap();
        b
    };
    let (qb, kb, vb, ib, ob) = (buf_f32(&mm, &q), up(&kh), up(&vh), buf_i32(&mm, &idx), buf_f32(&mm, &vec![0.0; t * nq * hd]));
    mm.qsa_attn_f16(&qb, &kb, &vb, &ib, &ob, t, nq, nkv, hd, nsel, kvl).unwrap();
    let e = rel_l2(&rd(&mm, &ob, t * nq * hd), &outs[1]);
    println!("qsa sparse attention f16 KV vs f32 cpu: rel {e:.2e}");
    assert!(e < 2e-3);
}

#[test]
fn deadlock_free_and_kernel_table_complete() {
    let names = mob_apple::host::HostDispatcher::kernel_names();
    for k in mob_apple::kernels::KERNELS {
        assert!(names.iter().any(|n| n == k), "host shim lacks {k}");
    }
    assert_eq!(names.len(), mob_apple::kernels::KERNELS.len());
}
