//! OpenCL backend functional tests + kernel efficiency bench.
//!   mb-cltest test      op-by-op parity vs the CPU reference (mob-gguf dequant + scalar Rust refs of mob_core::Op)
//!   mb-cltest bench     bandwidth probe + per-qtype matvec / MoE efficiency (bytes/s) -> COSTS.md numbers
//! Env: MOB_CL_GRID=0|1|2, MOB_CL_SUBGROUPS=0|1, MOB_CL_LWS, MOB_CL_DEVICE=<name substring>.
use mob_android::cl::{ClBackend, Layout};
use mob_android::testdata::*;
use mob_core::backend::{Backend, Buf, ExpertJob, GateAct, HostBytes, MemKind, Op, ResOp, WeightData, WeightRef};
use mob_core::quant::QType;
use std::time::Instant;

const QTS: &[QType] = &[
    QType::F32, QType::F16, QType::BF16, QType::Q8_0, QType::Q4_K, QType::Q5_K, QType::Q6_K, QType::IQ3_XXS,
    QType::IQ3_S, QType::IQ4_NL, QType::IQ4_XS,
];

struct T<'a> {
    be: &'a ClBackend,
    pass: usize,
    fail: usize,
}
impl T<'_> {
    fn buf(&self, v: &[f32]) -> Buf {
        let b = self.be.alloc(v.len() * 4, MemKind::DeviceLocal).unwrap();
        self.be.upload(&b, 0, f32_bytes(v)).unwrap();
        b
    }
    fn bufi(&self, v: &[i32]) -> Buf {
        let b = self.be.alloc(v.len() * 4, MemKind::DeviceLocal).unwrap();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.be.upload(&b, 0, &bytes).unwrap();
        b
    }
    fn get(&self, b: &Buf) -> Vec<f32> {
        let mut out = vec![0u8; b.len];
        self.be.download(b, 0, &mut out).unwrap();
        bytes_f32(&out)
    }
    fn geti(&self, b: &Buf) -> Vec<i32> {
        let mut out = vec![0u8; b.len];
        self.be.download(b, 0, &mut out).unwrap();
        out.chunks(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
    fn check(&mut self, name: &str, got: &[f32], want: &[f32], tol: f32) {
        let e = rel_err(got, want);
        let ok = e <= tol && got.iter().all(|v| v.is_finite());
        println!("  {:<46} rel_err {:>9.2e}  {}", name, e, if ok { "ok" } else { "FAIL" });
        if ok { self.pass += 1 } else { self.fail += 1 }
    }
}

fn wref(name: &str, qt: QType, rows: usize, cols: usize, seed: u64) -> WeightRef {
    WeightRef::host(name, qt, [rows, cols], HostBytes::from_vec(random_weight(qt, rows, cols, seed)))
}

fn test_matvec(t: &mut T) {
    println!("[matvec] y = x.W^T vs mob-gguf dequant_row reference (f64 accumulate)");
    for &qt in QTS {
        let (rows, cols) = (96, if qt.block_size() == 256 { 1024 } else { 512 });
        let w = random_weight(qt, rows, cols, 7 + qt.ggml_id() as u64);
        for &nt in &[1usize, 2, 3, 4, 8, 9, 20] {
            let x = random_f32(nt * cols, 11, 1.0);
            let want = ref_matvec(qt, &w, rows, cols, &x, nt);
            for layout in [Layout::Aos, Layout::Bi, Layout::Soa] {
                if layout == Layout::Bi && nt >= t.be.gemm_min_tok {
                    continue;
                }
                if layout == Layout::Soa && !mob_android::repack::soa_supported(qt) {
                    continue;
                }
                if layout != Layout::Soa && ![1usize, 3, 20].contains(&nt) {
                    continue;
                }
                // SAFETY of the cast: the test owns the backend exclusively
                let be = t.be as *const ClBackend as *mut ClBackend;
                unsafe { (*be).layout = layout };
                let wr = WeightRef::host("w", qt, [rows, cols], HostBytes::from_vec(w.clone()));
                let xb = t.buf(&x);
                let yb = t.be.alloc(nt * rows * 4, MemKind::DeviceLocal).unwrap();
                t.be.matvec(&wr, &xb, &yb, nt).unwrap();
                let got = t.get(&yb);
                let path = match (nt >= t.be.gemm_min_tok, layout) {
                    (true, Layout::Soa) => "SOA gemm-f16",
                    (true, _) => "gemm-f16",
                    (_, Layout::Bi) => "BI",
                    (_, Layout::Soa) => "SOA",
                    _ => "AOS",
                };
                // f16 GEMM operand rounding: ~1e-3 relative
                let tol = if nt >= t.be.gemm_min_tok { 4e-3 } else { 2e-5 };
                t.check(&format!("{qt:?} {rows}x{cols} ntok={nt} {path}"), &got, &want, tol);
                t.be.evict_weight(wr.id);
            }
        }
    }
    let be = t.be as *const ClBackend as *mut ClBackend;
    unsafe { (*be).layout = Layout::Aos };
}

fn ref_moe(jobs: &[(u32, f32, QType, Vec<u8>, Vec<u8>, QType, Vec<u8>)], x: &[f32], hidden: usize, inter: usize, ntok: usize) -> Vec<f32> {
    let mut y = vec![0f32; ntok * hidden];
    for (tok, wt, gq, g, u, dq, d) in jobs {
        let xt = &x[*tok as usize * hidden..][..hidden];
        let gg = ref_matvec(*gq, g, inter, hidden, xt, 1);
        let uu = ref_matvec(*gq, u, inter, hidden, xt, 1);
        let h: Vec<f32> = gg.iter().zip(&uu).map(|(a, b)| a / (1.0 + (-a).exp()) * b).collect();
        let o = ref_matvec(*dq, d, hidden, inter, &h, 1);
        for i in 0..hidden {
            y[*tok as usize * hidden + i] += wt * o[i];
        }
    }
    y
}

fn test_moe(t: &mut T) {
    println!("[moe] routed experts (gate/up IQ3_S|IQ3_XXS|IQ4_XS|Q4_K, down IQ3_S|IQ4_XS|Q4_K) + shared expert (Q6_K)");
    let (hidden, inter, ntok) = (512usize, 256usize, 3usize);
    let combos = [(QType::IQ3_S, QType::IQ4_XS), (QType::IQ3_XXS, QType::IQ3_S), (QType::IQ4_XS, QType::Q4_K), (QType::Q4_K, QType::Q4_K)];
    for (ci, &(gq, dq)) in combos.iter().enumerate() {
        let mut jobs_raw = Vec::new();
        for tok in 0..ntok as u32 {
            for k in 0..4u64 {
                let s = 1000 * ci as u64 + 10 * tok as u64 + k;
                jobs_raw.push((tok, 0.1 + 0.05 * k as f32, gq, random_weight(gq, inter, hidden, s), random_weight(gq, inter, hidden, s + 500),
                    dq, random_weight(dq, hidden, inter, s + 900)));
            }
            // shared expert
            let s = 77_000 + tok as u64;
            jobs_raw.push((tok, 0.7, QType::Q6_K, random_weight(QType::Q6_K, inter, hidden, s), random_weight(QType::Q6_K, inter, hidden, s + 1),
                QType::Q6_K, random_weight(QType::Q6_K, hidden, inter, s + 2)));
        }
        let x = random_f32(ntok * hidden, 5, 1.0);
        let want = ref_moe(&jobs_raw, &x, hidden, inter, ntok);
        for arena in [true, false] {
            // arena = expert-cache arena: all expert bytes in ONE HostShared backend buffer (zero-copy path)
            let total: usize = jobs_raw.iter().map(|j| j.3.len() + j.4.len() + j.6.len() + 192).sum();
            let ab = t.be.alloc(total, MemKind::HostShared).unwrap();
            let mut off = 0usize;
            let mut place = |bytes: &[u8], qt: QType, shape: [usize; 2]| -> WeightRef {
                if arena {
                    off = off.div_ceil(64) * 64;
                    t.be.upload(&ab, off, bytes).unwrap();
                    let w = WeightRef { id: mob_core::backend::new_weight_id(), name: "e".into(), qtype: qt, shape, data: WeightData::Device(ab.slice(off, bytes.len())) };
                    off += bytes.len();
                    w
                } else {
                    WeightRef::host("e", qt, shape, HostBytes::from_vec(bytes.to_vec()))
                }
            };
            let jobs: Vec<ExpertJob> = jobs_raw.iter().map(|(tok, wt, gq, g, u, dq, d)| ExpertJob {
                token: *tok, layer: 0, expert: 0, weight: *wt,
                gate: place(g, *gq, [inter, hidden]), up: place(u, *gq, [inter, hidden]), down: place(d, *dq, [hidden, inter]),
            }).collect();
            let xb = t.buf(&x);
            let yb = t.be.alloc(ntok * hidden * 4, MemKind::DeviceLocal).unwrap();
            t.be.moe_experts(&jobs, &xb, &yb).unwrap();
            let got = t.get(&yb);
            t.check(&format!("moe {gq:?}/{dq:?}+shQ6_K ntok={ntok} {}", if arena { "arena(zero-copy)" } else { "host(staged)" }), &got, &want, 3e-5);
        }
    }
}

/// HeteroBackend (OpenCL GPU + CPU): routed host experts on the CPU, the shared expert (same weights for all
/// tokens, expert id u16::MAX) on the GPU via the fused gate/up kernel, CPU part folded into y.
fn test_hetero(t: &mut T) {
    println!("[hetero] GPU shared expert (fused gate/up) + CPU routed misses, folded");
    let (hidden, inter, ntok) = (512usize, 256usize, 3usize);
    let cl = std::sync::Arc::new(ClBackend::new().unwrap());
    let cpu: Box<dyn Backend> = Box::new(mob_core::cpu::CpuBackend::new(4));
    let h = mob_android::sched::HeteroBackend::with_opencl(cl, None, cpu);
    for &(gq, dq, sq) in &[(QType::IQ3_S, QType::IQ4_XS, QType::Q6_K), (QType::Q4_K, QType::Q4_K, QType::Q5_K)] {
        let mut jobs_raw = Vec::new();
        let (sg, su, sd) = (random_weight(sq, inter, hidden, 1), random_weight(sq, inter, hidden, 2), random_weight(sq, hidden, inter, 3));
        for tok in 0..ntok as u32 {
            for k in 0..4u64 {
                let s = 10 * tok as u64 + k + 100;
                jobs_raw.push((tok, 0.1 + 0.05 * k as f32, gq, random_weight(gq, inter, hidden, s), random_weight(gq, inter, hidden, s + 500),
                    dq, random_weight(dq, hidden, inter, s + 900)));
            }
            jobs_raw.push((tok, 0.3 + 0.2 * tok as f32, sq, sg.clone(), su.clone(), sq, sd.clone()));
        }
        let x = random_f32(ntok * hidden, 5, 1.0);
        let want = ref_moe(&jobs_raw, &x, hidden, inter, ntok);
        let (wg, wu, wd) = (WeightRef::host("sg", sq, [inter, hidden], HostBytes::from_vec(sg.clone())),
            WeightRef::host("su", sq, [inter, hidden], HostBytes::from_vec(su.clone())), WeightRef::host("sd", sq, [hidden, inter], HostBytes::from_vec(sd.clone())));
        let jobs: Vec<ExpertJob> = jobs_raw.iter().enumerate().map(|(i, (tok, wt, gq, g, u, dq, d))| {
            if i % 5 == 4 {
                ExpertJob { token: *tok, layer: 0, expert: u16::MAX, weight: *wt, gate: wg.clone(), up: wu.clone(), down: wd.clone() }
            } else {
                ExpertJob { token: *tok, layer: 0, expert: i as u16, weight: *wt,
                    gate: WeightRef::host("g", *gq, [inter, hidden], HostBytes::from_vec(g.clone())),
                    up: WeightRef::host("u", *gq, [inter, hidden], HostBytes::from_vec(u.clone())),
                    down: WeightRef::host("d", *dq, [hidden, inter], HostBytes::from_vec(d.clone())) }
            }
        }).collect();
        let xb = h.alloc(ntok * hidden * 4, MemKind::HostShared).unwrap();
        h.upload(&xb, 0, f32_bytes(&x)).unwrap();
        let yb = h.alloc(ntok * hidden * 4, MemKind::HostShared).unwrap();
        h.moe_experts(&jobs, &xb, &yb).unwrap();
        h.sync().unwrap();
        let mut out = vec![0u8; ntok * hidden * 4];
        h.download(&yb, 0, &mut out).unwrap();
        // CPU routed path uses MA's quantized-activation kernels unless MOB_EXACT_ACTS=1
        let tol = if std::env::var("MOB_EXACT_ACTS").as_deref() == Ok("1") { 3e-5 } else { 2e-2 };
        t.check(&format!("hetero {gq:?}/{dq:?} + shared {sq:?} (gpu fused) ntok={ntok}"), &bytes_f32(&out), &want, tol);
    }
    println!("  {}", h.stats.report());
}

fn sigm(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
fn silu(x: f32) -> f32 { x * sigm(x) }

fn test_ops(t: &mut T) {
    println!("[ops] mob_core::Op variants vs scalar references");
    let be = t.be;
    // RmsNorm grouped
    {
        let (rows, n, group) = (3, 512, 128);
        let x = random_f32(rows * n, 1, 2.0);
        let w = random_f32(n, 2, 1.0);
        let mut want = vec![0f32; rows * n];
        for g in 0..rows * n / group {
            let s = &x[g * group..][..group];
            let rs = 1.0 / (s.iter().map(|v| v * v).sum::<f32>() / group as f32 + 1e-6).sqrt();
            for i in 0..group { want[g * group + i] = s[i] * rs * w[(g * group + i) % n]; }
        }
        let (xb, wb, yb) = (t.buf(&x), t.buf(&w), t.buf(&vec![0.0; rows * n]));
        be.op(&Op::RmsNorm { rows, n, group, eps: 1e-6 }, &[&xb, &wb, &yb]).unwrap();
        t.check("RmsNorm rows=3 n=512 group=128", &t.get(&yb), &want, 1e-5);
    }
    // RmsNormGated
    for act in [GateAct::Sigmoid, GateAct::Silu] {
        let (rows, n) = (32, 128);
        let x = random_f32(rows * n, 3, 2.0);
        let z = random_f32(rows * n, 4, 2.0);
        let w = random_f32(n, 5, 1.0);
        let mut want = vec![0f32; rows * n];
        for r in 0..rows {
            let s = &x[r * n..][..n];
            let rs = 1.0 / (s.iter().map(|v| v * v).sum::<f32>() / n as f32 + 1e-6).sqrt();
            for i in 0..n {
                let g = z[r * n + i];
                want[r * n + i] = w[i] * s[i] * rs * if act == GateAct::Sigmoid { sigm(g) } else { silu(g) };
            }
        }
        let (xb, zb, wb, yb) = (t.buf(&x), t.buf(&z), t.buf(&w), t.buf(&vec![0.0; rows * n]));
        be.op(&Op::RmsNormGated { rows, n, eps: 1e-6, act }, &[&xb, &zb, &wb, &yb]).unwrap();
        t.check(&format!("RmsNormGated {act:?}"), &t.get(&yb), &want, 1e-5);
    }
    // L2Norm
    {
        let (rows, n) = (16, 128);
        let x = random_f32(rows * n, 6, 1.0);
        let mut want = x.clone();
        for r in 0..rows {
            let s: f32 = x[r * n..][..n].iter().map(|v| v * v).sum();
            for i in 0..n { want[r * n + i] = x[r * n + i] / (s + 1e-6).sqrt(); }
        }
        let xb = t.buf(&x);
        be.op(&Op::L2Norm { rows, n, eps: 1e-6 }, &[&xb]).unwrap();
        t.check("L2Norm", &t.get(&xb), &want, 1e-5);
    }
    // Rope
    {
        let (nt, nh, hd, rot, theta) = (3, 4, 256, 64, 1e7f32);
        let x = random_f32(nt * nh * hd, 7, 1.0);
        let pos = [5i32, 1000, 131071];
        let mut want = x.clone();
        for ti in 0..nt { for h in 0..nh { for i in 0..rot / 2 {
            let f = theta.powf(-2.0 * i as f32 / rot as f32);
            let ang = pos[ti] as f32 * f;
            let (c, s) = (ang.cos(), ang.sin());
            let b = (ti * nh + h) * hd;
            let (a0, b0) = (x[b + i], x[b + i + rot / 2]);
            want[b + i] = a0 * c - b0 * s;
            want[b + i + rot / 2] = b0 * c + a0 * s;
        }}}
        let (xb, pb) = (t.buf(&x), t.bufi(&pos));
        be.op(&Op::Rope { n_tok: nt, n_heads: nh, head_dim: hd, rot_dims: rot, theta }, &[&xb, &pb]).unwrap();
        // large positions: f32 angle reduction differs between libm and OpenCL cos/sin -> looser tol
        t.check("Rope (NeoX partial 64/256, pos up to 131071)", &t.get(&xb), &want, 2e-3);
    }
    // SiluMul / Sigmoid / Axpy / Softmax
    {
        let n = 1000;
        let a = random_f32(n, 8, 4.0);
        let b = random_f32(n, 9, 1.0);
        let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| silu(*x) * y).collect();
        let (ab, bb, yb) = (t.buf(&a), t.buf(&b), t.buf(&vec![0.0; n]));
        be.op(&Op::SiluMul { n }, &[&ab, &bb, &yb]).unwrap();
        t.check("SiluMul", &t.get(&yb), &want, 1e-6);
        let want: Vec<f32> = a.iter().map(|x| sigm(*x)).collect();
        be.op(&Op::Sigmoid { n }, &[&ab]).unwrap();
        t.check("Sigmoid", &t.get(&ab), &want, 1e-6);
        let mut want = b.clone();
        let xx = random_f32(n, 10, 1.0);
        for i in 0..n { want[i] += 0.37 * xx[i]; }
        let xb = t.buf(&xx);
        be.op(&Op::Axpy { n, alpha: 0.37 }, &[&xb, &bb]).unwrap();
        t.check("Axpy", &t.get(&bb), &want, 1e-6);
        let (rows, n2) = (4, 256);
        let s = random_f32(rows * n2, 12, 8.0);
        let mut want = s.clone();
        for r in 0..rows {
            let row = &mut want[r * n2..][..n2];
            let m = row.iter().cloned().fold(f32::MIN, f32::max);
            let sum: f32 = row.iter().map(|v| (v - m).exp()).sum();
            for v in row.iter_mut() { *v = (*v - m).exp() / sum; }
        }
        let sb = t.buf(&s);
        be.op(&Op::Softmax { rows, n: n2 }, &[&sb]).unwrap();
        t.check("Softmax rows=4 n=256", &t.get(&sb), &want, 1e-5);
    }
    // TopK (router: 256 experts, top-8)
    {
        let (rows, n, k) = (3, 256, 8);
        let s = random_f32(rows * n, 13, 1.0);
        let (sb, ib, vb) = (t.buf(&s), t.bufi(&vec![0; rows * k]), t.buf(&vec![0.0; rows * k]));
        be.op(&Op::TopK { rows, n, k }, &[&sb, &ib, &vb]).unwrap();
        let (gi, gv) = (t.geti(&ib), t.get(&vb));
        let mut ok = true;
        let mut wantv = Vec::new();
        for r in 0..rows {
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| s[r * n + b].partial_cmp(&s[r * n + a]).unwrap().then(a.cmp(&b)));
            for j in 0..k {
                ok &= gi[r * k + j] == idx[j] as i32;
                wantv.push(s[r * n + idx[j]]);
            }
        }
        t.check(&format!("TopK 256->8 (indices {})", if ok { "match" } else { "MISMATCH" }), &gv, &wantv, if ok { 0.0 } else { -1.0 });
    }
    // Conv1dCausal (DeltaNet conv: 8192 ch, kernel 4)
    for nt in [1usize, 5] {
        let (c, k) = (8192usize, 4usize);
        let x = random_f32(nt * c, 14, 1.0);
        let w = random_f32(c * k, 15, 0.5);
        let st = random_f32((k - 1) * c, 16, 1.0);
        let mut want = vec![0f32; nt * c];
        let mut want_st = st.clone();
        for ch in 0..c {
            let mut hist: Vec<f32> = (0..k - 1).map(|j| st[j * c + ch]).collect();
            for ti in 0..nt { hist.push(x[ti * c + ch]); }
            for ti in 0..nt {
                let mut acc = 0f32;
                for kk in 0..k { acc += w[ch * k + kk] * hist[ti + kk]; }
                want[ti * c + ch] = silu(acc);
            }
            for j in 0..k - 1 { want_st[j * c + ch] = hist[hist.len() - (k - 1) + j]; }
        }
        let (xb, wb, sb, yb) = (t.buf(&x), t.buf(&w), t.buf(&st), t.buf(&vec![0.0; nt * c]));
        be.op(&Op::Conv1dCausal { n_tok: nt, channels: c, kernel: k, dilation: 1, silu: true }, &[&xb, &wb, &sb, &yb]).unwrap();
        t.check(&format!("Conv1dCausal T={nt} out"), &t.get(&yb), &want, 1e-5);
        t.check(&format!("Conv1dCausal T={nt} state"), &t.get(&sb), &want_st, 0.0);
    }
    // DeltaNet (Hv=32, dk=dv=128)
    for nt in [1usize, 4] {
        let (h, dk, dv) = (32usize, 128usize, 128usize);
        let mut q = random_f32(nt * h * dk, 17, 1.0);
        let mut k = random_f32(nt * h * dk, 18, 1.0);
        for v in [&mut q, &mut k] {
            for r in 0..nt * h {
                let s: f32 = v[r * dk..][..dk].iter().map(|a| a * a).sum::<f32>().sqrt();
                for i in 0..dk { v[r * dk + i] /= s; }
            }
        }
        let v = random_f32(nt * h * dv, 19, 1.0);
        let g: Vec<f32> = random_f32(nt * h, 20, 1.0).iter().map(|a| -0.1 - a.abs()).collect();
        let beta: Vec<f32> = random_f32(nt * h, 21, 1.0).iter().map(|a| sigm(*a)).collect();
        let st0 = random_f32(h * dk * dv, 22, 0.1);
        let mut st = st0.clone();
        let mut want = vec![0f32; nt * h * dv];
        for ti in 0..nt { for hh in 0..h {
            let s = &mut st[hh * dk * dv..][..dk * dv];
            let decay = g[ti * h + hh].exp();
            for e in s.iter_mut() { *e *= decay; }
            let kk = &k[(ti * h + hh) * dk..][..dk];
            let qq = &q[(ti * h + hh) * dk..][..dk];
            for c in 0..dv {
                let kvm: f32 = (0..dk).map(|i| s[i * dv + c] * kk[i]).sum();
                let delta = (v[(ti * h + hh) * dv + c] - kvm) * beta[ti * h + hh];
                for i in 0..dk { s[i * dv + c] += kk[i] * delta; }
                want[(ti * h + hh) * dv + c] = (0..dk).map(|i| s[i * dv + c] * qq[i]).sum();
            }
        }}
        let bufs = [t.buf(&q), t.buf(&k), t.buf(&v), t.buf(&g), t.buf(&beta), t.buf(&st0), t.buf(&vec![0.0; nt * h * dv])];
        let refs: Vec<&Buf> = bufs.iter().collect();
        be.op(&Op::DeltaNet { n_tok: nt, n_v_heads: h, dk, dv }, &refs).unwrap();
        t.check(&format!("DeltaNet T={nt} out"), &t.get(&bufs[6]), &want, 1e-4);
        t.check(&format!("DeltaNet T={nt} state"), &t.get(&bufs[5]), &st, 1e-4);
    }
    // QsaIndexerScore (4 heads x 128, n_groups compressed keys)
    {
        let (nt, heads, d, ng) = (2usize, 4usize, 128usize, 3000usize);
        let q = random_f32(nt * heads * d, 23, 1.0);
        let kc = random_f32(ng * d, 24, 1.0);
        let mut want = vec![0f32; nt * ng];
        for ti in 0..nt { for gi in 0..ng {
            let mut s = 0f32;
            for hh in 0..heads {
                let a: f32 = (0..d).map(|i| q[(ti * heads + hh) * d + i] * kc[gi * d + i]).sum();
                s += a.max(0.0);
            }
            want[ti * ng + gi] = s / (d as f32).sqrt();
        }}
        let (qb, kb, sb) = (t.buf(&q), t.buf(&kc), t.buf(&vec![0.0; nt * ng]));
        be.op(&Op::QsaIndexerScore { n_tok: nt, heads, d, n_groups: ng }, &[&qb, &kb, &sb]).unwrap();
        t.check("QsaIndexerScore T=2 4x128 groups=3000", &t.get(&sb), &want, 1e-5);
    }
    // QsaAttention (16 q heads, 2 kv heads, hd 256, n_sel selected of kv_len, with -1 holes)
    for (nt, n_sel, kv_len) in [(1usize, 2048usize, 8192usize), (2, 300, 1000), (1, 7, 7)] {
        let (nq, nkv, hd) = (16usize, 2usize, 256usize);
        let q = random_f32(nt * nq * hd, 25, 1.0);
        let kk = random_f32(kv_len * nkv * hd, 26, 1.0);
        let vv = random_f32(kv_len * nkv * hd, 27, 1.0);
        let mut rng = Rng::new(28);
        let idx: Vec<i32> = (0..nt * n_sel).map(|i| if i % 17 == 5 { -1 } else { (rng.u64() % kv_len as u64) as i32 }).collect();
        let mut want = vec![0f32; nt * nq * hd];
        for ti in 0..nt { for h in 0..nq {
            let kvh = h / (nq / nkv);
            let qq = &q[(ti * nq + h) * hd..][..hd];
            let sc: Vec<f32> = (0..n_sel).map(|j| {
                let p = idx[ti * n_sel + j];
                if p < 0 { f32::NEG_INFINITY } else {
                    (0..hd).map(|i| qq[i] * kk[(p as usize * nkv + kvh) * hd + i]).sum::<f32>() / (hd as f32).sqrt()
                }
            }).collect();
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|s| if s.is_finite() { (s - m).exp() } else { 0.0 }).collect();
            let l: f32 = e.iter().sum();
            for dd in 0..hd {
                let mut a = 0f32;
                for j in 0..n_sel {
                    let p = idx[ti * n_sel + j];
                    if p >= 0 { a += e[j] * vv[(p as usize * nkv + kvh) * hd + dd]; }
                }
                want[(ti * nq + h) * hd + dd] = a / l;
            }
        }}
        let (qb, kb, vb, ib, ob) = (t.buf(&q), t.buf(&kk), t.buf(&vv), t.bufi(&idx), t.buf(&vec![0.0; nt * nq * hd]));
        be.op(&Op::QsaAttention { n_tok: nt, n_q: nq, n_kv: nkv, head_dim: hd, n_sel, kv_len }, &[&qb, &kb, &vb, &ib, &ob]).unwrap();
        t.check(&format!("QsaAttention T={nt} sel={n_sel} kv_len={kv_len}"), &t.get(&ob), &want, 1e-5);
    }
    // HcMix / HcInject (4 streams x 2048)
    {
        let (nt, s, h) = (2usize, 4usize, 2048usize);
        let xn = random_f32(nt * s * h, 29, 1.0);
        let m: Vec<f32> = random_f32(nt * s * h, 30, 2.0).iter().map(|v| sigm(*v)).collect();
        let mut want = vec![0f32; nt * h];
        for ti in 0..nt { for hh in 0..h {
            want[ti * h + hh] = (0..s).map(|ss| m[(ti * s + ss) * h + hh] * xn[(ti * s + ss) * h + hh]).sum::<f32>() / s as f32;
        }}
        let (xb, mb, ob) = (t.buf(&xn), t.buf(&m), t.buf(&vec![0.0; nt * h]));
        be.op(&Op::HcMix { n_tok: nt, streams: s, hidden: h }, &[&xb, &mb, &ob]).unwrap();
        t.check("HcMix", &t.get(&ob), &want, 1e-6);
        let a = random_f32(nt * h, 31, 1.0);
        let inj = random_f32(nt * s, 32, 1.0);
        let mut want = xn.clone();
        for ti in 0..nt { for ss in 0..s { for hh in 0..h {
            want[(ti * s + ss) * h + hh] += inj[ti * s + ss] * a[ti * h + hh];
        }}}
        let (ab, ib) = (t.buf(&a), t.buf(&inj));
        be.op(&Op::HcInject { n_tok: nt, streams: s, hidden: h }, &[&ab, &ib, &xb]).unwrap();
        t.check("HcInject", &t.get(&xb), &want, 1e-6);
    }
    // Buf slices with odd byte offsets (engine passes sub-ranges of a big activation buffer)
    {
        let n = 300;
        let big = t.be.alloc(4096, MemKind::DeviceLocal).unwrap();
        let a = random_f32(n, 33, 3.0);
        let b = random_f32(n, 34, 1.0);
        t.be.upload(&big, 4, f32_bytes(&a)).unwrap();
        t.be.upload(&big, 1204, f32_bytes(&b)).unwrap();
        let (sa, sb, sy) = (big.slice(4, n * 4), big.slice(1204, n * 4), big.slice(2408, n * 4));
        be.op(&Op::SiluMul { n }, &[&sa, &sb, &sy]).unwrap();
        let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| silu(*x) * y).collect();
        t.check("SiluMul on Buf slices (offsets 4/1204/2408)", &t.get(&sy), &want, 1e-6);
    }
}

/// ResOps vs `CpuBackend::op_res`, every argument a Buf slice at an odd offset inside one big buffer.
fn test_res_ops(t: &mut T) {
    println!("[res ops] mob_core::ResOp vs CpuBackend::op_res (Buf slices)");
    let cpu = mob_core::cpu::CpuBackend::new(2);
    // (name, op, arg lengths in f32, indices of outputs)
    let (nt, hv, s, h) = (3usize, 32usize, 4usize, 2048usize);
    let (rank, dr) = (24usize, 40usize);
    let cases: Vec<(String, ResOp, Vec<usize>, Vec<usize>)> = vec![
        ("CopyRows 5x300 strides 320/310".into(), ResOp::CopyRows { rows: 5, n: 300, src_stride: 320, dst_stride: 310 }, vec![5 * 320, 5 * 310], vec![1]),
        ("Scale n=1000".into(), ResOp::Scale { n: 1000, alpha: -0.37 }, vec![1000], vec![0]),
        ("Fill n=777".into(), ResOp::Fill { n: 777, value: 1.25 }, vec![777], vec![0]),
        ("GateMul n=4100".into(), ResOp::GateMul { n: 4100 }, vec![4100, 4100], vec![1]),
        ("HcPreAct inject".into(), ResOp::HcPreAct { n_tok: nt, dr, rank, streams: s, inject: true }, vec![nt * dr, nt * rank, nt * s], vec![1, 2]),
        ("HcPreAct no-inject".into(), ResOp::HcPreAct { n_tok: nt, dr, rank, streams: s, inject: false }, vec![nt * dr, nt * rank, nt * s], vec![1, 2]),
        ("DeltaNetGates T=3 Hv=32".into(), ResOp::DeltaNetGates { n_tok: nt, n_v_heads: hv }, vec![nt * 2 * hv, hv, hv, nt * hv, nt * hv], vec![3, 4]),
        ("PleGate T=3 S=4 H=2048".into(), ResOp::PleGate { n_tok: nt, streams: s, hidden: h }, vec![nt * s * h, nt * s * h, nt * h, nt * s * h], vec![3]),
    ];
    for (ci, (name, op, lens, outs)) in cases.into_iter().enumerate() {
        let mut data: Vec<Vec<f32>> = lens.iter().enumerate().map(|(i, &n)| random_f32(n, 100 + ci as u64 * 10 + i as u64, 25.0)).collect();
        if matches!(op, ResOp::DeltaNetGates { .. }) {
            // include the softplus x>20 branch
            data[0][2 * hv + 1] = 40.0;
        }
        // GPU: one buffer, slices at offsets 4 + 4*i*(prev lens)
        let total: usize = lens.iter().map(|n| n + 3).sum::<usize>() + 1;
        let big = t.be.alloc(total * 4, MemKind::DeviceLocal).unwrap();
        let mut off = 4usize;
        let mut gs = Vec::new();
        for d in &data {
            t.be.upload(&big, off, f32_bytes(d)).unwrap();
            gs.push(big.slice(off, d.len() * 4));
            off += (d.len() + 3) * 4;
        }
        let cs: Vec<Buf> = data.iter().map(|d| {
            let b = cpu.alloc(d.len() * 4, MemKind::HostShared).unwrap();
            cpu.upload(&b, 0, f32_bytes(d)).unwrap();
            b
        }).collect();
        let gr: Vec<&Buf> = gs.iter().collect();
        let cr: Vec<&Buf> = cs.iter().collect();
        cpu.op_res(&op, &cr).unwrap();
        t.be.op_res(&op, &gr).unwrap();
        for &o in &outs {
            let mut w = vec![0u8; cs[o].len];
            cpu.download(&cs[o], 0, &mut w).unwrap();
            t.check(&format!("{name} out{o}"), &t.get(&gs[o]), &bytes_f32(&w), 1e-6);
        }
    }
}

fn bench(be: &ClBackend) {
    println!("[bench] {}", be.describe());
    // 1. raw read bandwidth
    let n = 256usize << 20; // 256 MB
    let src = be.alloc(n, MemKind::DeviceLocal).unwrap();
    let out = be.alloc(4 << 20, MemKind::DeviceLocal).unwrap();
    let (sm, _) = be.bm(&src).unwrap();
    let (om, _) = be.bm(&out).unwrap();
    use mob_android::cl::runtime::Arg;
    let k = be.rt.kernel("ops", "bw_read").unwrap();
    let gs = 1usize << 20;
    let mut best = 0f64;
    for _ in 0..5 {
        let ns = be.rt.launch(k, &[Arg::Mem(sm), Arg::U32((n / 16) as u32), Arg::Mem(om)], &[gs], Some(&[256]), true).unwrap().unwrap();
        best = best.max(n as f64 / ns as f64);
    }
    println!("  bw_read 256MB: {:.1} GB/s (device memory read roofline for these kernels)", best);
    drop(src);
    // 2. matvec per qtype at real Qwen4 shapes
    *be.timing.lock().unwrap() = Some(Default::default());
    let shapes: &[(&str, QType, usize, usize)] = &[
        ("attn_qkv_gate Q5_K 12288x2048", QType::Q5_K, 12288, 2048),
        ("attn_q Q6_K 8192x2048", QType::Q6_K, 8192, 2048),
        ("ssm_out Q5_K 2048x4096", QType::Q5_K, 2048, 4096),
        ("hc_up Q6_K 8192x256", QType::Q6_K, 8192, 256),
        ("hc_down_inject Q8_0 264x8192", QType::Q8_0, 264, 8192),
        ("attn_output Q6_K 2048x4096", QType::Q6_K, 2048, 4096),
        ("shexp gate Q6_K 512x2048", QType::Q6_K, 512, 2048),
        ("shexp down Q6_K 2048x512", QType::Q6_K, 2048, 512),
        ("router F32 256x2048", QType::F32, 256, 2048),
        ("output Q6_K 248320x2048", QType::Q6_K, 248320, 2048),
        ("expert gate IQ3_S 512x2048 (x64 stacked)", QType::IQ3_S, 512 * 64, 2048),
        ("expert gate IQ3_XXS 512x2048 (x64)", QType::IQ3_XXS, 512 * 64, 2048),
        ("expert gate IQ4_XS 512x2048 (x64)", QType::IQ4_XS, 512 * 64, 2048),
        ("expert gate Q4_K 512x2048 (x64)", QType::Q4_K, 512 * 64, 2048),
        ("expert down IQ3_S 2048x512 (x64)", QType::IQ3_S, 2048 * 64, 512),
        ("engram IQ4_NL 128-wide rows", QType::IQ4_NL, 65536, 128),
        ("indexer BF16 640x2048", QType::BF16, 640, 2048),
    ];
    println!("  {:<44} {:>9} {:>10} {:>10} {:>8}", "matvec (decode, 1 token)", "MB", "us", "GB/s", "%bw");
    let only = std::env::var("MB_BENCH_ONLY").ok();
    for &(name, qt, rows, cols) in shapes {
        if let Some(o) = &only { if !name.contains(o.as_str()) { continue; } }
        for layout in [Layout::Aos, Layout::Bi, Layout::Soa] {
            if layout == Layout::Soa && !mob_android::repack::soa_supported(qt) { continue; }
            let bep = be as *const ClBackend as *mut ClBackend;
            unsafe { (*bep).layout = layout };
            // rotate over enough distinct copies (>= 128 MB) that the GPU's L2 (32 MB on the 4060 Ti) cannot
            // serve repeated reads: the numbers are DRAM streaming rates, as on the phone
            let nb0 = qt.row_bytes(cols) * rows;
            let copies = (128usize << 20).div_ceil(nb0).clamp(1, 96);
            let ws: Vec<WeightRef> = (0..copies).map(|i| wref(name, qt, rows, cols, 3 + i as u64)).collect();
            let tlist: &[usize] = if layout == Layout::Soa { &[1, 2, 4, 8] } else { &[1] };
            let x = be.alloc(cols * 4 * 8, MemKind::DeviceLocal).unwrap();
            let y = be.alloc(rows * 4 * 8, MemKind::DeviceLocal).unwrap();
            for &nt in tlist {
                for w in &ws { be.matvec(w, &x, &y, nt).unwrap(); }
                be.sync().unwrap();
                be.timing.lock().unwrap().as_mut().unwrap().clear();
                let iters = copies.max(20);
                for i in 0..iters { be.matvec(&ws[i % copies], &x, &y, nt).unwrap(); }
                be.sync().unwrap();
                let tm = be.timing.lock().unwrap().as_ref().unwrap().values().map(|v| v.0).sum::<u64>() as f64 / iters as f64;
                let mb = nb0 as f64 / 1e6;
                let gbs = nb0 as f64 / tm;
                println!("  {:<44} {:>9.2} {:>10.1} {:>10.1} {:>7.0}%  [{:?} T={}]", name, mb, tm / 1e3, gbs, 100.0 * gbs / best, layout, nt);
            }
            for w in &ws { be.evict_weight(w.id); }
        }
    }
    if std::env::var("MB_BENCH_MV_ONLY").is_ok() { return; }
    let bep = be as *const ClBackend as *mut ClBackend;
    unsafe { (*bep).layout = Layout::Aos };
    // 3. MoE decode step: 8 routed (IQ3_S gate/up, IQ4_XS down) + shared (Q6_K) from one arena
    let (hidden, inter) = (2048usize, 512usize);
    let mut bytes = Vec::new();
    let mut place = Vec::new();
    for e in 0..9u64 {
        let (gq, dq) = if e < 8 { (QType::IQ3_S, QType::IQ4_XS) } else { (QType::Q6_K, QType::Q6_K) };
        for (qt, r, c, s) in [(gq, inter, hidden, e), (gq, inter, hidden, e + 100), (dq, hidden, inter, e + 200)] {
            while bytes.len() % 64 != 0 { bytes.push(0); }
            let w = random_weight(qt, r, c, s);
            place.push((bytes.len(), w.len(), qt, [r, c]));
            bytes.extend_from_slice(&w);
        }
    }
    let arena = be.alloc(bytes.len(), MemKind::HostShared).unwrap();
    be.upload(&arena, 0, &bytes).unwrap();
    let mk = |i: usize| { let (o, l, qt, sh) = place[i]; WeightRef { id: mob_core::backend::new_weight_id(), name: "e".into(), qtype: qt, shape: sh, data: WeightData::Device(arena.slice(o, l)) } };
    let jobs: Vec<ExpertJob> = (0..9).map(|e| ExpertJob { token: 0, layer: 0, expert: e as u16, weight: 0.1, gate: mk(3 * e), up: mk(3 * e + 1), down: mk(3 * e + 2) }).collect();
    let x = be.alloc(hidden * 4, MemKind::DeviceLocal).unwrap();
    let y = be.alloc(hidden * 4, MemKind::DeviceLocal).unwrap();
    be.moe_experts(&jobs, &x, &y).unwrap();
    be.sync().unwrap();
    be.timing.lock().unwrap().as_mut().unwrap().clear();
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters { be.moe_experts(&jobs, &x, &y).unwrap(); }
    be.sync().unwrap();
    let wall = t0.elapsed().as_secs_f64() / iters as f64;
    let tm: u64 = be.timing.lock().unwrap().as_ref().unwrap().values().map(|v| v.0).sum();
    let tm = tm as f64 / iters as f64;
    println!("  moe layer step (8x IQ3_S/IQ4_XS + shared Q6_K, {:.2} MB): kernels {:.1} us = {:.1} GB/s ({:.0}% bw); wall incl. table upload {:.1} us",
        bytes.len() as f64 / 1e6, tm / 1e3, bytes.len() as f64 / tm, 100.0 * bytes.len() as f64 / tm / best, wall * 1e6);
    for (k, v) in be.timing.lock().unwrap().as_ref().unwrap() { println!("    {k}: {:.1} us/call", v.0 as f64 / v.1 as f64 / 1e3); }
    // 4. ops at decode shapes
    be.timing.lock().unwrap().as_mut().unwrap().clear();
    let mkb = |n: usize| be.alloc(n * 4, MemKind::DeviceLocal).unwrap();
    let (q, kk, vv, g, bt, st, o) = (mkb(32 * 128), mkb(32 * 128), mkb(32 * 128), mkb(32), mkb(32), mkb(32 * 128 * 128), mkb(32 * 128));
    for _ in 0..10 { be.op(&Op::DeltaNet { n_tok: 1, n_v_heads: 32, dk: 128, dv: 128 }, &[&q, &kk, &vv, &g, &bt, &st, &o]).unwrap(); }
    let kvl = 32768usize;
    let (aq, ak, av, ai, ao) = (mkb(16 * 256), mkb(kvl * 2 * 256), mkb(kvl * 2 * 256), mkb(2048), mkb(16 * 256));
    let idx: Vec<u8> = (0..2048i32).flat_map(|i| (i * 13 % kvl as i32).to_le_bytes()).collect();
    be.upload(&ai, 0, &idx).unwrap();
    for _ in 0..10 { be.op(&Op::QsaAttention { n_tok: 1, n_q: 16, n_kv: 2, head_dim: 256, n_sel: 2048, kv_len: kvl }, &[&aq, &ak, &av, &ai, &ao]).unwrap(); }
    let (iq, ik, is) = (mkb(4 * 128), mkb(32768 * 128), mkb(32768));
    for _ in 0..10 { be.op(&Op::QsaIndexerScore { n_tok: 1, heads: 4, d: 128, n_groups: 32768 }, &[&iq, &ik, &is]).unwrap(); }
    let (rx, rw, ry) = (mkb(4 * 2048), mkb(2048), mkb(4 * 2048));
    for _ in 0..10 { be.op(&Op::RmsNorm { rows: 4, n: 2048, group: 2048, eps: 1e-6 }, &[&rx, &rw, &ry]).unwrap(); }
    be.sync().unwrap();
    println!("  ops (decode shapes, device time per call):");
    let mut v: Vec<_> = be.timing.lock().unwrap().as_ref().unwrap().iter().map(|(k, v)| (k.clone(), v.0 as f64 / v.1 as f64 / 1e3)).collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    for (k, us) in v { println!("    {k:<22} {us:>8.1} us"); }
    *be.timing.lock().unwrap() = None;
    println!("  {}", be.stats.report());
}

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "test".into());
    let be = match ClBackend::new() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("OpenCL unavailable: {e}");
            std::process::exit(2);
        }
    };
    println!("device: {}", be.describe());
    match cmd.as_str() {
        "test" => {
            let mut t = T { be: &be, pass: 0, fail: 0 };
            test_matvec(&mut t);
            test_moe(&mut t);
            test_hetero(&mut t);
            test_ops(&mut t);
            test_res_ops(&mut t);
            println!("{}", be.stats.report());
            println!("RESULT: {} passed, {} failed", t.pass, t.fail);
            std::process::exit(if t.fail == 0 { 0 } else { 1 });
        }
        "bench" => bench(&be),
        _ => eprintln!("usage: mb-cltest test|bench"),
    }
}
