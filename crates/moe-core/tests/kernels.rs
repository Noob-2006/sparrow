//! Kernel unit tests against CPU (f64/f32) references. Tolerances per SPEC: FP8 GEMV vs f32 rel <= 2e-2,
//! bf16 elementwise <= 1e-2.
mod common;
use common::*;
use moe_api::cuda::{DevPtr, DeviceBuffer};
use moe_api::{ExpertDev, ExpertSlotLayout, ExpertWork, GpuExpertKernels, Hidden};
use moe_core::fp8;
use moe_core::gpu::{self, ConvArgs, DenseFormat, DevLinear, NormArgs, ScanArgs};

fn check(name: &str, got: &[f32], want: &[f32], tol: f32) {
    let e = rel_err(got, want);
    println!("{name}: rel_err {e:.3e} (tol {tol:.0e}), max_abs {:.3e}", max_abs(got, want));
    assert!(e <= tol, "{name}: rel err {e} > {tol}");
}

#[test]
fn linear_bf16_and_fp8_all_paths() {
    let s = setup();
    let mut rng = Rng::new(1);
    for &(rows, cols) in &[(384usize, 512usize), (200, 256), (4, 1024), (1, 128), (640, 2048)] {
        let w = rng.vec(rows * cols, 0.05);
        let wb = rbf_vec(&w);
        let lin_b = DevLinear::from_bf16(&to_bf16_bytes(&w), rows, cols, DenseFormat::Bf16, &s).unwrap();
        let lin_f = DevLinear::from_bf16(&to_bf16_bytes(&w), rows, cols, DenseFormat::Fp8, &s).unwrap();
        // CPU fp8 quantization of the same bf16 weights must match the GPU quantizer (dequantized values)
        let (q, sc) = fp8::quantize_block(&wb, rows, cols);
        let wq = fp8::dequantize_block(&q, &sc, rows, cols);
        let mut gq = vec![0u8; rows * cols];
        lin_f.data.download(&mut gq, &s).unwrap();
        let gs = down_f32(lin_f.scale.as_ref().unwrap().ptr(), sc.len(), &s);
        let gwq = fp8::dequantize_block(&gq, &gs, rows, cols);
        for i in (0..rows * cols).filter(|&i| q[i] != gq[i]).take(5) {
            println!("mismatch i={i} r={} c={} w={} cpu={:#x} gpu={:#x} s={}", i / cols, i % cols, wb[i], q[i], gq[i], sc[(i / cols / 128) * cols.div_ceil(128) + (i % cols) / 128]);
        }
        check(&format!("quantize {rows}x{cols}"), &gwq, &wq, 1e-6);
        for &t in &[1usize, 2, 3, 5, 8, 9, 33, 70] {
            let x = rbf_vec(&rng.vec(t * cols, 1.0));
            let xd = up_bf16(&x, &s);
            let yd = zeros(t * rows * 4, &s);
            let want_b = matmul_ref(&wb, rows, cols, &x, t);
            let want_f = matmul_ref(&wq, rows, cols, &x, t);
            let want_true = matmul_ref(&w, rows, cols, &x, t);
            gpu::linear(&lin_b.lin(), xd.ptr(), cols, yd.ptr(), rows, t, false, &s).unwrap();
            let got = down_f32(yd.ptr(), t * rows, &s);
            check(&format!("bf16 {rows}x{cols} T={t}"), &got, &want_b, if t > 8 { 4e-3 } else { 1e-5 });
            gpu::linear(&lin_f.lin(), xd.ptr(), cols, yd.ptr(), rows, t, false, &s).unwrap();
            let got = down_f32(yd.ptr(), t * rows, &s);
            check(&format!("fp8 {rows}x{cols} T={t} (vs dequant)"), &got, &want_f, if t > 8 { 4e-3 } else { 1e-5 });
            check(&format!("fp8 {rows}x{cols} T={t} (vs f32 weights, FP8 weight rounding)"), &got, &want_true, if rows * t < 64 { 8e-2 } else { 4e-2 });
            // accumulate flag
            gpu::linear(&lin_f.lin(), xd.ptr(), cols, yd.ptr(), rows, t, true, &s).unwrap();
            let got2 = down_f32(yd.ptr(), t * rows, &s);
            let dbl: Vec<f32> = got.iter().map(|v| 2.0 * v).collect();
            check("accumulate", &got2, &dbl, 1e-5);
            // forced GEMM path for small T equals GEMV
            if t <= 8 {
                gpu::linear_mode(&lin_f.lin(), xd.ptr(), cols, yd.ptr(), rows, t, false, 1, &s).unwrap();
                let g3 = down_f32(yd.ptr(), t * rows, &s);
                check("gemm==gemv", &g3, &got, 4e-3);
            }
        }
    }
}

#[test]
fn rmsnorm_variants() {
    let s = setup();
    let mut rng = Rng::new(2);
    let (t, g, d) = (5usize, 4usize, 256usize);
    let x = rng.vec(t * g * d, 2.0);
    let w = rbf_vec(&rng.vec(g * d, 0.3));
    let xd = up_f32(&x, &s);
    let wd = up_bf16(&w, &s);
    let ob = zeros(t * g * d * 2, &s);
    gpu::group_norm_f32_to_bf16(xd.ptr(), t, g, d, wd.ptr(), 1e-6, ob.ptr(), &s).unwrap();
    let got = down_bf16(ob.ptr(), t * g * d, &s);
    let mut want = vec![0f32; t * g * d];
    for r in 0..t * g {
        let row = &x[r * d..(r + 1) * d];
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let rs = 1.0 / (ms + 1e-6).sqrt();
        for i in 0..d {
            want[r * d + i] = row[i] * rs * (1.0 + w[(r % g) * d + i]);
        }
    }
    check("group rmsnorm (1+w)", &got, &want, 1e-2);
    // gated rmsnorm
    let z = rng.vec(t * g * d, 1.0);
    let zd = up_f32(&z, &s);
    let wv = rbf_vec(&rng.vec(d, 1.0));
    let wvd = up_bf16(&wv, &s);
    for sig in [false, true] {
        gpu::gated_rmsnorm(xd.ptr(), zd.ptr(), t * g, d, wvd.ptr(), 1e-6, sig, ob.ptr(), &s).unwrap();
        let got = down_bf16(ob.ptr(), t * g * d, &s);
        for r in 0..t * g {
            let row = &x[r * d..(r + 1) * d];
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let rs = 1.0 / (ms + 1e-6).sqrt();
            for i in 0..d {
                let zz = z[r * d + i];
                want[r * d + i] = wv[i] * row[i] * rs * if sig { sigmoid(zz) } else { silu(zz) };
            }
        }
        check(if sig { "gated rmsnorm (sigmoid)" } else { "gated rmsnorm (silu)" }, &got, &want, 1e-2);
    }
}

#[test]
fn router_topk_matches_cpu() {
    let s = setup();
    let mut rng = Rng::new(3);
    let (t, e, k) = (7usize, 256usize, 8usize);
    let l = rbf_vec(&rng.vec(t * e, 2.0));
    let ld = up_f32(&l, &s);
    let ids = zeros(t * k * 4, &s);
    let wts = zeros(t * k * 4, &s);
    gpu::router_topk(ld.ptr(), e, t, e, k, true, false, ids.ptr(), wts.ptr(), &s).unwrap();
    let gi = down_i32(ids.ptr(), t * k, &s);
    let gw = down_f32(wts.ptr(), t * k, &s);
    for ti in 0..t {
        let row = &l[ti * e..(ti + 1) * e];
        let mx = row.iter().cloned().fold(f32::MIN, f32::max);
        let ex: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
        let sum: f32 = ex.iter().sum();
        let mut idx: Vec<usize> = (0..e).collect();
        idx.sort_by(|&a, &b| ex[b].partial_cmp(&ex[a]).unwrap().then(a.cmp(&b)));
        let top: Vec<usize> = idx[..k].to_vec();
        let ts: f32 = top.iter().map(|&i| ex[i] / sum).sum();
        for j in 0..k {
            assert_eq!(gi[ti * k + j] as usize, top[j], "token {ti} rank {j}");
            let w = ex[top[j]] / sum / ts;
            assert!((gw[ti * k + j] - w).abs() < 1e-5, "weight {} vs {w}", gw[ti * k + j]);
        }
    }
    println!("router top-k OK");
}

fn conv_ref(x: &[f32], t: usize, c: usize, w: &[f32], k: usize, dil: usize, state: &[f32]) -> (Vec<f32>, Vec<f32>) {
    // state [SL][C]; returns (out [t][c], new state)
    let sl = (k - 1) * dil;
    let xe = |i: isize, ch: usize| -> f32 { if i >= 0 { rbf(x[i as usize * c + ch]) } else { state[(sl as isize + i) as usize * c + ch] } };
    let mut out = vec![0f32; t * c];
    for ti in 0..t {
        for ch in 0..c {
            let mut acc = 0f32;
            for kk in 0..k {
                acc += w[ch * k + kk] * xe(ti as isize - ((k - 1 - kk) * dil) as isize, ch);
            }
            out[ti * c + ch] = silu(rbf(acc));
        }
    }
    let mut ns = vec![0f32; sl * c];
    for j in 0..sl {
        for ch in 0..c {
            ns[j * c + ch] = xe(t as isize - sl as isize + j as isize, ch);
        }
    }
    (out, ns)
}

#[test]
fn conv1d_state_ring_and_rollback() {
    let s = setup();
    let mut rng = Rng::new(4);
    for &(k, dil) in &[(4usize, 1usize), (4, 3)] {
        let (c, t) = (96usize, 13usize);
        let sl = (k - 1) * dil;
        let ring = 4;
        let x = rng.vec(t * c, 1.0);
        let w = rbf_vec(&rng.vec(c * k, 0.5));
        let xd = up_f32(&x, &s);
        let wd = up_bf16(&w, &s);
        let st = zeros(ring * sl * c * 4, &s);
        let od = zeros(t * c * 4, &s);
        let (want, _) = conv_ref(&x, t, c, &w, k, dil, &vec![0.0; sl * c]);
        let mk = |xp: DevPtr, tt: usize, l: usize, keep: usize, out: DevPtr| ConvArgs {
            x: xp,
            ldx: c,
            t: tt,
            c,
            w: wd.ptr(),
            k,
            dil,
            state: st.ptr(),
            ring,
            l,
            keep,
            zero_init: l == 0,
            out,
            ldo: c,
            silu: true,
            round_in: true,
            dl: None,
        };
        gpu::conv1d(&mk(xd.ptr(), t, 0, 3, od.ptr()), &s).unwrap();
        let got = down_f32(od.ptr(), t * c, &s);
        check(&format!("conv k{k} d{dil} one-shot"), &got, &want, 1e-2);
        // chunked: 5 + 1 + 7 tokens
        let mut l = 0;
        for &n in &[5usize, 1, 7] {
            gpu::conv1d(&mk(xd.ptr().offset(l * c * 4), n, l, n.min(ring - 1), od.ptr().offset(l * c * 4)), &s).unwrap();
            l += n;
        }
        let got = down_f32(od.ptr(), t * c, &s);
        check(&format!("conv k{k} d{dil} chunked"), &got, &want, 1e-6 + 1e-2);
        // rollback: state for length 11 (= 13-2) is in the ring; recompute tokens 11..13 from it
        gpu::conv1d(&mk(xd.ptr().offset(11 * c * 4), 2, 11, 2, od.ptr().offset(11 * c * 4)), &s).unwrap();
        let got = down_f32(od.ptr(), t * c, &s);
        check(&format!("conv k{k} d{dil} rollback"), &got, &want, 1e-2);
    }
}

#[allow(clippy::too_many_arguments)]
fn deltanet_ref(x: &[f32], a: &[f32], b: &[f32], t: usize, nk: usize, nv: usize, dk: usize, dv: usize, alog: &[f32], dtb: &[f32], s0: &mut [f32]) -> Vec<f32> {
    let key_dim = nk * dk;
    let ld = 2 * key_dim + nv * dv;
    let mut out = vec![0f32; t * nv * dv];
    for h in 0..nv {
        let kh = h / (nv / nk);
        let st = &mut s0[h * dk * dv..(h + 1) * dk * dv];
        for ti in 0..t {
            let row = &x[ti * ld..(ti + 1) * ld];
            let mut q: Vec<f32> = (0..dk).map(|i| rbf(row[kh * dk + i])).collect();
            let mut k: Vec<f32> = (0..dk).map(|i| rbf(row[key_dim + kh * dk + i])).collect();
            let nq = 1.0 / (q.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            let nkk = 1.0 / (k.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            for v in q.iter_mut() {
                *v *= nq / (dk as f32).sqrt();
            }
            for v in k.iter_mut() {
                *v *= nkk;
            }
            let av = rbf(a[ti * nv + h]);
            let sp = if av + dtb[h] > 20.0 { av + dtb[h] } else { (1.0 + (av + dtb[h]).exp()).ln() };
            let g = -alog[h].exp() * sp;
            let beta = rbf(sigmoid(rbf(b[ti * nv + h])));
            let dec = g.exp();
            for vi in 0..dv {
                let vv = rbf(row[2 * key_dim + h * dv + vi]);
                let mut kv = 0f32;
                for ki in 0..dk {
                    st[ki * dv + vi] *= dec;
                    kv += st[ki * dv + vi] * k[ki];
                }
                let delta = (vv - kv) * beta;
                let mut o = 0f32;
                for ki in 0..dk {
                    st[ki * dv + vi] += k[ki] * delta;
                    o += st[ki * dv + vi] * q[ki];
                }
                out[ti * nv * dv + h * dv + vi] = o;
            }
        }
    }
    out
}

#[test]
fn deltanet_scan_chunked_and_rollback() {
    let s = setup();
    let mut rng = Rng::new(5);
    for &(nk, nv, dk, dv) in &[(2usize, 4usize, 128usize, 64usize), (1, 2, 64, 32)] {
        let t = 40usize;
        let key_dim = nk * dk;
        let ld = 2 * key_dim + nv * dv;
        let ring = 4;
        let x = rng.vec(t * ld, 1.0);
        let a = rng.vec(t * nv, 1.0);
        let b = rng.vec(t * nv, 1.0);
        let alog: Vec<f32> = (0..nv).map(|i| ((i as f32 + 1.0) * 0.7).ln()).collect();
        let dtb: Vec<f32> = (0..nv).map(|i| 0.5 + 0.1 * i as f32).collect();
        let mut s0 = vec![0f32; nv * dk * dv];
        let want = deltanet_ref(&x, &a, &b, t, nk, nv, dk, dv, &alog, &dtb, &mut s0);
        let (xd, ad, bd) = (up_f32(&x, &s), up_f32(&a, &s), up_f32(&b, &s));
        let (ald, dtd) = (up_f32(&alog, &s), up_f32(&dtb, &s));
        let slot = nv * dk * dv;
        let st = zeros(ring * slot * 4, &s);
        let od = zeros(t * nv * dv * 4, &s);
        let mk = |l: usize, n: usize, keep: usize| ScanArgs {
            x: xd.ptr().offset(l * ld * 4),
            ldx: ld,
            key_dim,
            a: ad.ptr().offset(l * nv * 4),
            b: bd.ptr().offset(l * nv * 4),
            ldab: nv,
            a_log: ald.ptr(),
            dt_bias: dtd.ptr(),
            state: st.ptr(),
            ring,
            l,
            keep,
            zero_init: l == 0,
            out: od.ptr().offset(l * nv * dv * 4),
            ldo: nv * dv,
            t: n,
            nk,
            nv,
            dk,
            dv,
            dl: None,
        };
        gpu::deltanet_scan(&mk(0, t, 3), &s).unwrap();
        let got = down_f32(od.ptr(), t * nv * dv, &s);
        check(&format!("deltanet {nk}/{nv}x{dk}/{dv} one-shot"), &got, &want, 2e-4);
        let fin = down_f32(st.ptr().offset((t % ring) * slot * 4), slot, &s);
        check("deltanet final state", &fin, &s0, 2e-4);
        // chunked 1 + 17 + 1 + 21
        let mut l = 0;
        for &n in &[1usize, 17, 1, 21] {
            gpu::deltanet_scan(&mk(l, n, n.min(ring - 1)), &s).unwrap();
            l += n;
        }
        let got = down_f32(od.ptr(), t * nv * dv, &s);
        check("deltanet chunked", &got, &want, 2e-4);
        // rollback to length t-3, recompute last 3 tokens one by one (decode path)
        for l in t - 2..t {
            gpu::deltanet_scan(&mk(l, 1, 1), &s).unwrap();
        }
        let got = down_f32(od.ptr(), t * nv * dv, &s);
        check("deltanet rollback+decode", &got, &want, 2e-4);
    }
}

#[test]
fn attention_prep_and_dense_attention() {
    let s = setup();
    let mut rng = Rng::new(6);
    for &(nh, nkv, hd) in &[(4usize, 2usize, 128usize), (16, 2, 256), (2, 1, 64)] {
        let rot = hd / 4;
        let (pos0, t) = (150usize, 6usize); // spans 3 split-KV chunks of 64
        let total = pos0 + t;
        let qg = rng.vec(total * nh * hd * 2, 1.0);
        let kp = rng.vec(total * nkv * hd, 1.0);
        let vp = rng.vec(total * nkv * hd, 1.0);
        let qn = rbf_vec(&rng.vec(hd, 0.2));
        let kn = rbf_vec(&rng.vec(hd, 0.2));
        let theta = 1.0e7f32;
        let inv: Vec<f32> = (0..rot / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / rot as f32)).collect();
        // CPU reference (f32, bf16 roundings ignored)
        let norm_rope = |x: &[f32], w: &[f32], pos: usize| -> Vec<f32> {
            let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / hd as f32;
            let rs = 1.0 / (ms + 1e-6).sqrt();
            let y: Vec<f32> = (0..hd).map(|i| x[i] * rs * (1.0 + w[i])).collect();
            let mut o = y.clone();
            for i in 0..rot / 2 {
                let ang = pos as f32 * inv[i];
                let (c, sn) = (ang.cos(), ang.sin());
                o[i] = y[i] * c - y[i + rot / 2] * sn;
                o[i + rot / 2] = y[i + rot / 2] * c + y[i] * sn;
            }
            o
        };
        let mut kc = vec![0f32; total * nkv * hd];
        for p in 0..total {
            for j in 0..nkv {
                let r = norm_rope(&kp[(p * nkv + j) * hd..(p * nkv + j + 1) * hd], &kn, p);
                kc[(p * nkv + j) * hd..(p * nkv + j + 1) * hd].copy_from_slice(&r);
            }
        }
        let mut want = vec![0f32; t * nh * hd];
        for ti in 0..t {
            let p = pos0 + ti;
            for hh in 0..nh {
                let j = hh / (nh / nkv);
                let base = (p * nh + hh) * 2 * hd;
                let q = norm_rope(&qg[base..base + hd], &qn, p);
                let mut sc: Vec<f32> = (0..=p).map(|kpos| (0..hd).map(|i| q[i] * kc[(kpos * nkv + j) * hd + i]).sum::<f32>() / (hd as f32).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
                let mut sum = 0f32;
                for v in sc.iter_mut() {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                for i in 0..hd {
                    let mut o = 0f32;
                    for (kpos, w) in sc.iter().enumerate() {
                        o += w / sum * vp[(kpos * nkv + j) * hd + i];
                    }
                    want[(ti * nh + hh) * hd + i] = o * sigmoid(qg[base + hd + i]);
                }
            }
        }
        // GPU: prefill positions 0..pos0 then the chunk pos0..total
        let qgd = up_f32(&qg, &s);
        let kpd = up_f32(&kp, &s);
        let vpd = up_f32(&vp, &s);
        let (qnd, knd, invd) = (up_bf16(&qn, &s), up_bf16(&kn, &s), up_f32(&inv, &s));
        let qd = zeros(total * nh * hd * 2, &s);
        let kcd = zeros(total * nkv * hd * 2, &s);
        let vcd = zeros(total * nkv * hd * 2, &s);
        let od = zeros(total * nh * hd * 2, &s);
        for &(p0, n) in &[(0usize, pos0), (pos0, t)] {
            unsafe {
                moe_core::ffi::moe_core_attn_prep(
                    qgd.ptr().offset(p0 * nh * hd * 2 * 4).as_ptr(),
                    (nh * hd * 2) as i32,
                    kpd.ptr().offset(p0 * nkv * hd * 4).as_ptr(),
                    vpd.ptr().offset(p0 * nkv * hd * 4).as_ptr(),
                    (nkv * hd) as i32,
                    qnd.ptr().as_ptr(),
                    knd.ptr().as_ptr(),
                    1e-6,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    rot as i32,
                    invd.ptr().as_ptr(),
                    p0 as i64,
                    0,
                    n as i32,
                    qd.ptr().as_mut_ptr(),
                    kcd.ptr().as_mut_ptr(),
                    vcd.ptr().as_mut_ptr(),
                    std::ptr::null(),
                    0,
                    0,
                    s.raw(),
                );
                let r = moe_core::ffi::moe_core_attention(
                    qd.ptr().as_ptr(),
                    kcd.ptr().as_ptr(),
                    vcd.ptr().as_ptr(),
                    qgd.ptr().offset(p0 * nh * hd * 2 * 4).as_ptr(),
                    (nh * hd * 2) as i32,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    p0 as i64,
                    n as i32,
                    1.0 / (hd as f32).sqrt(),
                    od.ptr().as_mut_ptr(),
                    s.raw(),
                );
                assert_eq!(r, 0);
            }
            moe_api::cuda::last_error("attn").unwrap();
        }
        let got = down_bf16(od.ptr(), t * nh * hd, &s);
        check(&format!("attention nh{nh} nkv{nkv} hd{hd}"), &got, &want, 2e-2);
        let gk = down_bf16(kcd.ptr(), total * nkv * hd, &s);
        check("k cache (norm+rope)", &gk, &kc, 1e-2);
    }
}

#[test]
fn expert_kernels_match_cpu() {
    let s = setup();
    let mut rng = Rng::new(7);
    let (h, inter) = (256usize, 128usize);
    let layout = ExpertSlotLayout::new(h, inter);
    let ne = 5;
    let mut slots = vec![0u8; layout.total * ne];
    let mut deq = Vec::new();
    for e in 0..ne {
        let g = rng.vec(inter * h, 0.05);
        let u = rng.vec(inter * h, 0.05);
        let d = rng.vec(h * inter, 0.05);
        let (gq, gs) = fp8::quantize_block(&g, inter, h);
        let (uq, us) = fp8::quantize_block(&u, inter, h);
        let (dq, ds) = fp8::quantize_block(&d, h, inter);
        let b = &mut slots[e * layout.total..(e + 1) * layout.total];
        b[layout.gate_off..layout.gate_off + gq.len()].copy_from_slice(&gq);
        b[layout.up_off..layout.up_off + uq.len()].copy_from_slice(&uq);
        b[layout.down_off..layout.down_off + dq.len()].copy_from_slice(&dq);
        b[layout.gate_s_off..layout.gate_s_off + gs.len() * 4].copy_from_slice(bytemuck::cast_slice(&gs));
        b[layout.up_s_off..layout.up_s_off + us.len() * 4].copy_from_slice(bytemuck::cast_slice(&us));
        b[layout.down_s_off..layout.down_s_off + ds.len() * 4].copy_from_slice(bytemuck::cast_slice(&ds));
        deq.push((fp8::dequantize_block(&gq, &gs, inter, h), fp8::dequantize_block(&uq, &us, inter, h), fp8::dequantize_block(&dq, &ds, h, inter)));
    }
    let pool = up_bytes(&slots, &s);
    let devs: Vec<ExpertDev> = (0..ne).map(|e| layout.dev_view(pool.ptr().offset(e * layout.total))).collect();
    let k = moe_core::CudaExpertKernels::new(h, inter).unwrap();
    for &t in &[1usize, 3, 12] {
        let x = rbf_vec(&rng.vec(t * h, 1.0));
        let xd = up_bf16(&x, &s);
        let mut items = Vec::new();
        let mut want = vec![0f32; t * h];
        for ti in 0..t {
            for j in 0..3 {
                let e = (ti * 7 + j * 2) % ne;
                let w = 0.2 + 0.1 * j as f32;
                items.push((ExpertWork { token: ti as u32, expert: e as u16, weight: w }, devs[e]));
                let (g, u, d) = &deq[e];
                let xs = &x[ti * h..(ti + 1) * h];
                let gv = matmul_ref(g, inter, h, xs, 1);
                let uv = matmul_ref(u, inter, h, xs, 1);
                let hv: Vec<f32> = gv.iter().zip(&uv).map(|(a, b)| rbf(rbf(silu(rbf(*a))) * rbf(*b))).collect();
                let o = matmul_ref(d, h, inter, &hv, 1);
                for i in 0..h {
                    want[ti * h + i] += w * o[i];
                }
            }
        }
        let out = zeros(t * h * 4, &s);
        let hid = Hidden { ptr: xd.ptr(), n_tokens: t, dim: h };
        k.run(&hid, out.ptr(), &items, &s).unwrap();
        let got = down_f32(out.ptr(), t * h, &s);
        check(&format!("experts T={t}"), &got, &want, 1e-2);
    }
}

#[test]
fn hc_kernels() {
    let s = setup();
    let mut rng = Rng::new(8);
    let (t, ns, h, r) = (3usize, 4usize, 256usize, 64usize);
    // hc_act
    let d = rng.vec(t * r, 3.0);
    let dd = up_f32(&d, &s);
    let ab = zeros(t * r * 2, &s);
    gpu::hc_act(dd.ptr(), r, r, ns, t, ab.ptr(), &s).unwrap();
    let got = down_bf16(ab.ptr(), t * r, &s);
    let want: Vec<f32> = d.iter().map(|v| silu(v / ns as f32)).collect();
    check("hc_act", &got, &want, 1e-2);
    // hc_mix
    let u = rng.vec(t * ns * h, 2.0);
    let xn = rbf_vec(&rng.vec(t * ns * h, 1.0));
    let (ud, xnd) = (up_f32(&u, &s), up_bf16(&xn, &s));
    let mb = zeros(t * h * 2, &s);
    gpu::hc_mix(ud.ptr(), xnd.ptr(), h, ns, t, mb.ptr(), h, &s).unwrap();
    let got = down_bf16(mb.ptr(), t * h, &s);
    let mut want = vec![0f32; t * h];
    for ti in 0..t {
        for i in 0..h {
            let mut a = 0f32;
            for si in 0..ns {
                let idx = ti * ns * h + si * h + i;
                a += sigmoid(u[idx]) * xn[idx];
            }
            want[ti * h + i] = a / ns as f32;
        }
    }
    check("hc_mix", &got, &want, 1e-2);
    // hc_inject
    let x0 = rng.vec(t * ns * h, 1.0);
    let y = rng.vec(t * h, 1.0);
    let raw = rng.vec(t * ns, 2.0);
    let (xd, yd, rd) = (up_f32(&x0, &s), up_f32(&y, &s), up_f32(&raw, &s));
    gpu::hc_inject(xd.ptr(), Some(yd.ptr()), None, h, rd.ptr(), ns, h, ns, t, &s).unwrap();
    let got = down_f32(xd.ptr(), t * ns * h, &s);
    let mut want = x0.clone();
    for ti in 0..t {
        for si in 0..ns {
            let inj = 2.0 * sigmoid(raw[ti * ns + si] / ns as f32);
            for i in 0..h {
                want[ti * ns * h + si * h + i] += y[ti * h + i] * inj;
            }
        }
    }
    check("hc_inject", &got, &want, 1e-2);
    // ple gate
    let kn = rbf_vec(&rng.vec(t * ns * h, 1.0));
    let qn = rbf_vec(&rng.vec(t * ns * h, 1.0));
    let val = rng.vec(t * h, 1.0);
    let (knd, qnd, vd) = (up_bf16(&kn, &s), up_bf16(&qn, &s), up_f32(&val, &s));
    let gd = zeros(t * ns * h * 4, &s);
    gpu::ple_gate(knd.ptr(), qnd.ptr(), vd.ptr(), h, h, ns, t, gd.ptr(), &s).unwrap();
    let got = down_f32(gd.ptr(), t * ns * h, &s);
    let mut want = vec![0f32; t * ns * h];
    for ti in 0..t {
        for si in 0..ns {
            let b = ti * ns * h + si * h;
            let dot: f32 = (0..h).map(|i| kn[b + i] * qn[b + i]).sum::<f32>() / (h as f32).sqrt();
            let g = dot.abs().max(1e-6).sqrt() * dot.signum();
            for i in 0..h {
                want[b + i] = sigmoid(g) * val[ti * h + i];
            }
        }
    }
    check("ple_gate", &got, &want, 1e-2);
    // plain rmsnorm with bf16 input
    let xb = rbf_vec(&rng.vec(t * h, 1.0));
    let w = rbf_vec(&rng.vec(h, 0.1));
    let (xbd, wd) = (up_bf16(&xb, &s), up_bf16(&w, &s));
    let o = zeros(t * h * 4, &s);
    gpu::rmsnorm(
        &NormArgs { in_f: None, in_b: Some(xbd.ptr()), in_stride: h, nrows: t, d: h, w: Some(wd.ptr()), wgroups: 1, add_one: true, eps: 1e-6, out_f: Some(o.ptr()), out_stride_f: h, out_b: None, out_stride_b: 0 },
        &s,
    )
    .unwrap();
    let got = down_f32(o.ptr(), t * h, &s);
    let mut want = vec![0f32; t * h];
    for ti in 0..t {
        let row = &xb[ti * h..(ti + 1) * h];
        let rs = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / h as f32 + 1e-6).sqrt();
        for i in 0..h {
            want[ti * h + i] = row[i] * rs * (1.0 + w[i]);
        }
    }
    check("rmsnorm bf16-in", &got, &want, 1e-5);
}

#[test]
fn quant_debug_partial_blocks() {
    let s = setup();
    let mut rng = Rng::new(11);
    let (rows, cols) = (200usize, 256usize);
    let w = rbf_vec(&rng.vec(rows * cols, 0.05));
    let lin = DevLinear::from_bf16(&to_bf16_bytes(&w), rows, cols, DenseFormat::Fp8, &s).unwrap();
    let (q, sc) = fp8::quantize_block(&w, rows, cols);
    let mut gq = vec![0u8; rows * cols];
    lin.data.download(&mut gq, &s).unwrap();
    let gs = down_f32(lin.scale.as_ref().unwrap().ptr(), sc.len(), &s);
    println!("scales cpu {:?}\nscales gpu {:?}", sc, gs);
    let bad: Vec<usize> = (0..rows * cols).filter(|&i| q[i] != gq[i]).take(10).collect();
    for i in &bad {
        println!("i={i} r={} c={} w={} cpu={:#x} gpu={:#x}", i / cols, i % cols, w[*i], q[*i], gq[*i]);
    }
}

/// Chunked (WY) DeltaNet prefill == sequential scan: outputs, final state and the per-token rollback snapshots.
#[test]
fn deltanet_chunked_matches_scan() {
    let s = setup();
    let mut rng = Rng::new(15);
    for &(nk, nv, dk, dv, t) in &[(2usize, 4usize, 128usize, 128usize, 200usize), (1, 2, 64, 32, 70), (16, 32, 128, 128, 97)] {
        let key_dim = nk * dk;
        let ld = 2 * key_dim + nv * dv;
        let ring = 4;
        let x = rng.vec(t * ld, 1.0);
        let a = rng.vec(t * nv, 1.0);
        let b = rng.vec(t * nv, 1.0);
        let alog: Vec<f32> = (0..nv).map(|i| ((i as f32 % 7.0 + 1.0) * 0.7).ln()).collect();
        let dtb: Vec<f32> = (0..nv).map(|i| 0.5 + 0.1 * (i % 5) as f32).collect();
        let (xd, ad, bd) = (up_f32(&x, &s), up_f32(&a, &s), up_f32(&b, &s));
        let (ald, dtd) = (up_f32(&alog, &s), up_f32(&dtb, &s));
        let slot = nv * dk * dv;
        let init = rng.vec(slot, 0.3);
        let mk = |st: &moe_api::cuda::DeviceBuffer, od: &moe_api::cuda::DeviceBuffer, l: usize, n: usize, keep: usize, zero: bool| ScanArgs {
            x: xd.ptr().offset((l - 5) * ld * 4),
            ldx: ld,
            key_dim,
            a: ad.ptr().offset((l - 5) * nv * 4),
            b: bd.ptr().offset((l - 5) * nv * 4),
            ldab: nv,
            a_log: ald.ptr(),
            dt_bias: dtd.ptr(),
            state: st.ptr(),
            ring,
            l,
            keep,
            zero_init: zero,
            out: od.ptr().offset((l - 5) * nv * dv * 4),
            ldo: nv * dv,
            t: n,
            nk,
            nv,
            dk,
            dv,
            dl: None,
        };
        for zero in [false, true] {
            // reference: scan from position 5 with the initial state in slot 5 % ring
            let mut ring_init = vec![0f32; ring * slot];
            ring_init[(5 % ring) * slot..(5 % ring + 1) * slot].copy_from_slice(&init);
            let st_a = up_f32(&ring_init, &s);
            let st_b = up_f32(&ring_init, &s);
            let od_a = zeros(t * nv * dv * 4, &s);
            let od_b = zeros(t * nv * dv * 4, &s);
            gpu::deltanet_scan(&mk(&st_a, &od_a, 5, t, 3, zero), &s).unwrap();
            let ws = moe_core::dnchunk::DnChunkWs::new(t, nv, dk, dv).unwrap();
            let args = mk(&st_b, &od_b, 5, t, 3, zero);
            assert!(moe_core::dnchunk::supported(&args));
            moe_core::dnchunk::run(&args, &ws, &s).unwrap();
            let (ga, gb) = (down_f32(od_a.ptr(), t * nv * dv, &s), down_f32(od_b.ptr(), t * nv * dv, &s));
            check(&format!("chunked deltanet {nk}/{nv}x{dk}/{dv} T={t} zero={zero} out"), &gb, &ga, 1e-4);
            for k in 0..3 {
                let p = 5 + t - k;
                let sa = down_f32(st_a.ptr().offset((p % ring) * slot * 4), slot, &s);
                let sb = down_f32(st_b.ptr().offset((p % ring) * slot * 4), slot, &s);
                check(&format!("  snapshot pos {p}"), &sb, &sa, 1e-4);
            }
        }
    }
}

/// Chunked DeltaNet vs sequential scan time at the prefill sub-chunk shape (run with --release --ignored --nocapture).
#[test]
#[ignore]
fn deltanet_chunked_bench() {
    let s = setup();
    let mut rng = Rng::new(16);
    let (nk, nv, dk, dv, t) = (16usize, 32usize, 128usize, 128usize, 512usize);
    let key_dim = nk * dk;
    let ld = 2 * key_dim + nv * dv;
    let xd = up_f32(&rng.vec(t * ld, 1.0), &s);
    let ad = up_f32(&rng.vec(t * nv, 1.0), &s);
    let bd = up_f32(&rng.vec(t * nv, 1.0), &s);
    let ald = up_f32(&vec![0.5f32.ln(); nv], &s);
    let dtd = up_f32(&vec![0.5f32; nv], &s);
    let st = zeros(4 * nv * dk * dv * 4, &s);
    let od = zeros(t * nv * dv * 4, &s);
    let args = ScanArgs { x: xd.ptr(), ldx: ld, key_dim, a: ad.ptr(), b: bd.ptr(), ldab: nv, a_log: ald.ptr(), dt_bias: dtd.ptr(), state: st.ptr(), ring: 4, l: 0, keep: 3, zero_init: true, out: od.ptr(), ldo: nv * dv, t, nk, nv, dk, dv, dl: None };
    let ws = moe_core::dnchunk::DnChunkWs::new(t, nv, dk, dv).unwrap();
    let time = |f: &dyn Fn()| {
        f();
        s.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            f();
        }
        s.synchronize().unwrap();
        t0.elapsed().as_secs_f64() / 20.0 * 1e3
    };
    let tc = time(&|| moe_core::dnchunk::run(&args, &ws, &s).unwrap());
    let ts = time(&|| gpu::deltanet_scan(&args, &s).unwrap());
    println!("deltanet T={t} nv={nv}: chunked {tc:.3} ms, scan {ts:.3} ms");
}

/// Round 2e device-side dispatch: residency table lookup on the GPU, resident experts + folded shared expert in
/// the expert kernels, CPU-computed misses published through the pinned mailbox / done flag and added by
/// `dd_wait_add_kernel`. Compared against an all-reference computation (two dispatches to check the sequence
/// numbers, with a different residency set each time).
#[test]
fn device_dispatch_matches_reference() {
    use moe_api::cuda::PinnedBuffer;
    use moe_core::ffi::{DdArgs, DdMail, ExpTask, EXP_MAXTOK};
    let s = setup();
    moe_core::moe::dd::check_layout().unwrap();
    let mut rng = Rng::new(11);
    let (h, inter, ne, nl) = (256usize, 128usize, 8usize, 2usize);
    let layout = ExpertSlotLayout::new(h, inter);
    let mk = |rng: &mut Rng| {
        let g = rng.vec(inter * h, 0.05);
        let u = rng.vec(inter * h, 0.05);
        let d = rng.vec(h * inter, 0.05);
        let (gq, gs) = fp8::quantize_block(&g, inter, h);
        let (uq, us) = fp8::quantize_block(&u, inter, h);
        let (dq, ds) = fp8::quantize_block(&d, h, inter);
        let deq = (fp8::dequantize_block(&gq, &gs, inter, h), fp8::dequantize_block(&uq, &us, inter, h), fp8::dequantize_block(&dq, &ds, h, inter));
        ((gq, gs, uq, us, dq, ds), deq)
    };
    // expert e lives in slot (ne - 1 - e) of the pool
    let mut slots = vec![0u8; layout.total * ne];
    let mut deq = vec![(vec![], vec![], vec![]); ne];
    for e in 0..ne {
        let ((gq, gs, uq, us, dq, ds), dd) = mk(&mut rng);
        let b = &mut slots[(ne - 1 - e) * layout.total..(ne - e) * layout.total];
        b[layout.gate_off..layout.gate_off + gq.len()].copy_from_slice(&gq);
        b[layout.up_off..layout.up_off + uq.len()].copy_from_slice(&uq);
        b[layout.down_off..layout.down_off + dq.len()].copy_from_slice(&dq);
        b[layout.gate_s_off..layout.gate_s_off + gs.len() * 4].copy_from_slice(bytemuck::cast_slice(&gs));
        b[layout.up_s_off..layout.up_s_off + us.len() * 4].copy_from_slice(bytemuck::cast_slice(&us));
        b[layout.down_s_off..layout.down_s_off + ds.len() * 4].copy_from_slice(bytemuck::cast_slice(&ds));
        deq[e] = dd;
    }
    let pool = up_bytes(&slots, &s);
    // shared expert (FP8) + FP8 gate row
    let ((sgq, sgs, suq, sus, sdq, sds), sdeq) = mk(&mut rng);
    let gw = rng.vec(h, 0.05);
    let (gwq, gws) = fp8::quantize_block(&gw, 1, h);
    let gwd = fp8::dequantize_block(&gwq, &gws, 1, h);
    let dsh: Vec<DeviceBuffer> = vec![up_bytes(&sgq, &s), up_f32(&sgs, &s), up_bytes(&suq, &s), up_f32(&sus, &s), up_bytes(&sdq, &s), up_f32(&sds, &s), up_bytes(&gwq, &s), up_f32(&gws, &s)];

    let expert = |(g, u, d): &(Vec<f32>, Vec<f32>, Vec<f32>), xs: &[f32]| -> Vec<f32> {
        let gv = matmul_ref(g, inter, h, xs, 1);
        let uv = matmul_ref(u, inter, h, xs, 1);
        let hv: Vec<f32> = gv.iter().zip(&uv).map(|(a, b)| rbf(rbf(silu(rbf(*a))) * rbf(*b))).collect();
        matmul_ref(d, h, inter, &hv, 1)
    };

    let table = PinnedBuffer::new(nl * ne * 4).unwrap();
    let mail = PinnedBuffer::new(std::mem::size_of::<DdMail>()).unwrap();
    let (t, k, layer) = (3usize, 4usize, 1usize);
    let xpin = PinnedBuffer::new(t * h * 2).unwrap();
    let res = PinnedBuffer::new(t * h * 4).unwrap();
    let done = PinnedBuffer::new(64).unwrap();
    let err = PinnedBuffer::new(64).unwrap();
    unsafe {
        std::ptr::write_bytes(done.as_ptr(), 0, 64);
        std::ptr::write_bytes(err.as_ptr(), 0, 64);
    }
    let ctl = zeros(64, &s);
    let tasks = zeros((k * t + 1) * std::mem::size_of::<ExpTask>(), &s);
    let hbuf = zeros((k * t + 1) * EXP_MAXTOK * inter * 2, &s);
    let out = zeros(t * h * 4, &s);
    for (round, resident) in [[true, false, true, true, false, true, false, false], [false, true, false, true, true, false, true, true]].iter().enumerate() {
        let tab: Vec<i32> = (0..nl * ne).map(|i| if i / ne == layer && resident[i % ne] { (ne - 1 - i % ne) as i32 } else { -1 }).collect();
        unsafe { std::ptr::copy_nonoverlapping(tab.as_ptr() as *const u8, table.as_ptr(), tab.len() * 4) };
        let x = rbf_vec(&rng.vec(t * h, 1.0));
        let xd = up_bf16(&x, &s);
        // routing with repeats across tokens (expert 3 for every token, 1 for two)
        let ids: Vec<i32> = vec![3, 0, 5, 1, 3, 1, 6, 2, 7, 3, 4, 0];
        let wts: Vec<f32> = (0..t * k).map(|i| 0.1 + 0.05 * i as f32).collect();
        let mut tk = ids.iter().map(|v| *v as u32).collect::<Vec<u32>>();
        tk.extend(wts.iter().map(|w| w.to_bits()));
        let topk = up_bytes(bytemuck::cast_slice(&tk), &s);
        let a = DdArgs {
            topk: topk.ptr().as_ptr(), t: t as i32, k: k as i32, layer: layer as i32, e: ne as i32,
            table: table.as_ptr() as *const i32, pool: pool.ptr().as_ptr(), slot_bytes: layout.total as i64,
            off_gate: layout.gate_off as i64, off_gs: layout.gate_s_off as i64, off_up: layout.up_off as i64,
            off_us: layout.up_s_off as i64, off_down: layout.down_off as i64, off_ds: layout.down_s_off as i64,
            tasks: tasks.ptr().as_mut_ptr(), ctl: ctl.ptr().as_mut_ptr(), mail: mail.as_ptr() as *mut _,
            x: xd.ptr().as_ptr(), h: h as i32, xpin: xpin.as_ptr() as *mut _, out: out.ptr().as_mut_ptr(),
            gctr: std::ptr::null_mut(), progress: std::ptr::null_mut(),
            sh_gate: dsh[0].ptr().as_ptr(), sh_gs: dsh[1].ptr().as_ptr(), sh_up: dsh[2].ptr().as_ptr(),
            sh_us: dsh[3].ptr().as_ptr(), sh_down: dsh[4].ptr().as_ptr(), sh_ds: dsh[5].ptr().as_ptr(),
            sh_gw: dsh[6].ptr().as_ptr(), sh_gws: dsh[7].ptr().as_ptr(),
        };
        let hb = hbuf.ptr().as_mut_ptr();
        unsafe { moe_core::moe::dd::dispatch(&a, inter, hb, done.as_ptr() as *const u32, res.as_ptr() as *const f32, err.as_ptr() as *mut u32, 1, &s).unwrap() };
        s.synchronize().unwrap();
        // the "service thread": read the mailbox, compute the misses on the host, publish
        let m: DdMail = unsafe { std::ptr::read_volatile(mail.as_ptr() as *const DdMail) };
        assert_eq!(m.ready, round as u32 + 1, "dispatch sequence number");
        assert_eq!(m.ntok as usize, t);
        assert_eq!(m.k as usize, k);
        let want_miss = ids.iter().filter(|&&e| !resident[e as usize]).count();
        assert_eq!(m.nmiss as usize, want_miss);
        let xp: Vec<f32> = unsafe { std::slice::from_raw_parts(xpin.as_ptr() as *const u16, t * h) }.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect();
        assert_eq!(xp, x, "x copied to the pinned buffer");
        let mut cpu = vec![0f32; t * h];
        let mut want = vec![0f32; t * h];
        for i in 0..t * k {
            assert_eq!(m.ids[i], ids[i]);
            assert_eq!(m.w[i], wts[i]);
            let e = ids[i] as usize;
            assert_eq!(m.miss[i] != 0, !resident[e]);
            let ti = i / k;
            let o = expert(&deq[e], &x[ti * h..(ti + 1) * h]);
            for c in 0..h {
                want[ti * h + c] += wts[i] * o[c];
                if !resident[e] {
                    cpu[ti * h + c] += wts[i] * o[c];
                }
            }
        }
        for ti in 0..t {
            let xs = &x[ti * h..(ti + 1) * h];
            let g = rbf(sigmoid(rbf(gwd.iter().zip(xs).map(|(a, b)| a * b).sum::<f32>())));
            let o = expert(&sdeq, xs);
            for c in 0..h {
                want[ti * h + c] += g * o[c];
            }
        }
        unsafe {
            std::ptr::copy_nonoverlapping(cpu.as_ptr() as *const u8, res.as_ptr(), t * h * 4);
            std::ptr::write_volatile(done.as_ptr() as *mut u32, m.ready);
        }
        unsafe { moe_core::moe::dd::dispatch(&a, inter, hb, done.as_ptr() as *const u32, res.as_ptr() as *const f32, err.as_ptr() as *mut u32, 2, &s).unwrap() };
        s.synchronize().unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile(err.as_ptr() as *const u32) }, 0, "wait kernel timed out");
        let got = down_f32(out.ptr(), t * h, &s);
        check(&format!("device dispatch round {round}"), &got, &want, 1e-2);
    }
}
