//! Sparse-QSA check against the REAL HF modules: a bundle from `crates/moe-kv/scripts/hf_reference.py`
//! (dumped to raw f32 files by `scripts/bundle_dump.py`), compared with mob-core's `qsa_compress_key` /
//! `qsa_indexer_score` / `qsa_select` plus the same q/k norm + RoPE + gated attention math as `Model::attention`.
//! usage: cargo run --release -p mob-core --example qsa_hf_check -- DUMP_DIR BUDGET_TOKENS
use mob_core::cpu::{self, Cpu};
use mob_core::model::{qsa_compress_key, qsa_indexer_score, qsa_select, rope_inv_freq};
use mob_core::quant::{QTensorView, QType};
use std::collections::BTreeSet;

fn rd(dir: &str, n: &str) -> Vec<f32> {
    let b = std::fs::read(format!("{dir}/{n}.f32")).unwrap_or_else(|_| panic!("{n}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = &a[0];
    let budget: usize = a[1].parse().unwrap();
    let (h, nq, nkv, hd, ih, idim, g, rot, eps, theta) = (2048usize, 16usize, 2usize, 256usize, 4usize, 128usize, 4usize, 64usize, 1e-6f32, 1e7f32);
    let cpu = Cpu::new(std::thread::available_parallelism().unwrap().get());
    let x = rd(dir, "x");
    let t = x.len() / h;
    let w = |n: &str| rd(dir, n);
    let one_plus = |v: Vec<f32>| v.into_iter().map(|x| 1.0 + x).collect::<Vec<f32>>();
    let (wq, wk, wv, wo, wqk) = (w("q_proj.weight"), w("k_proj.weight"), w("v_proj.weight"), w("o_proj.weight"), w("indexer.index_qk_proj.weight"));
    let (qn, kn, iqn, ikn) = (one_plus(w("q_norm.weight")), one_plus(w("k_norm.weight")), one_plus(w("indexer.q_layernorm.weight")), one_plus(w("indexer.k_layernorm.weight")));
    let mm = |wt: &[f32], rows: usize, cols: usize, xin: &[f32]| {
        let bytes = unsafe { std::slice::from_raw_parts(wt.as_ptr() as *const u8, wt.len() * 4) };
        let v = QTensorView { qtype: QType::F32, shape: [rows, cols], data: bytes };
        let mut y = vec![0.0f32; xin.len() / cols * rows];
        cpu.matmul(&v, xin, &mut y);
        y
    };
    let qg = mm(&wq, 2 * nq * hd, h, &x);
    let mut k = mm(&wk, nkv * hd, h, &x);
    let v = mm(&wv, nkv * hd, h, &x);
    let qk = mm(&wqk, (ih + 1) * idim, h, &x);
    let inv = rope_inv_freq(theta, rot);
    let mut q = vec![0.0f32; t * nq * hd];
    let mut gate = vec![0.0f32; t * nq * hd];
    let mut iq = vec![0.0f32; t * ih * idim];
    let mut ik = vec![0.0f32; t * idim];
    for ti in 0..t {
        let p = ti as f32;
        for hh in 0..nq {
            let src = &qg[(ti * nq + hh) * 2 * hd..(ti * nq + hh + 1) * 2 * hd];
            gate[(ti * nq + hh) * hd..(ti * nq + hh + 1) * hd].copy_from_slice(&src[hd..]);
            let d = &mut q[(ti * nq + hh) * hd..(ti * nq + hh + 1) * hd];
            d.copy_from_slice(&src[..hd]);
            cpu::rmsnorm_inplace(d, &qn, hd, eps);
            cpu::rope_head(d, p, rot, &inv);
        }
        for hh in 0..nkv {
            let d = &mut k[(ti * nkv + hh) * hd..(ti * nkv + hh + 1) * hd];
            cpu::rmsnorm_inplace(d, &kn, hd, eps);
            cpu::rope_head(d, p, rot, &inv);
        }
        let r = &qk[ti * (ih + 1) * idim..(ti + 1) * (ih + 1) * idim];
        for hh in 0..ih {
            let d = &mut iq[(ti * ih + hh) * idim..(ti * ih + hh + 1) * idim];
            d.copy_from_slice(&r[hh * idim..(hh + 1) * idim]);
            cpu::rmsnorm_inplace(d, &iqn, idim, eps);
            cpu::rope_head(d, p, rot, &inv);
        }
        ik[ti * idim..(ti + 1) * idim].copy_from_slice(&r[ih * idim..]);
    }
    let sel_ref = rd(dir, "sel_f32");
    let out_ref = rd(dir, "out_f32");
    let wsel = sel_ref.len() / t;
    let bg = budget / g;
    let mut kc: Vec<Vec<f32>> = Vec::new();
    let mut identical_row = vec![true; t];
    let mut zero_ties = 0;
    let (mut same, mut tie_only, mut differ, mut sparse_rows) = (0, 0, 0, 0);
    let mut attn = vec![0.0f32; t * nq * hd];
    let mut worst_out = 0.0f64;
    let mut sum_out = 0.0f64;
    for p in 0..t {
        let count = p + 1;
        if count % g == 0 {
            let f = count - g;
            kc.push(qsa_compress_key(&ik[f * idim..count * idim], idim, &ikn, eps, f, rot, &inv));
        }
        let complete = count / g;
        let qv = &iq[p * ih * idim..(p + 1) * ih * idim];
        let scores: Vec<f32> = if complete > bg { kc.iter().map(|c| qsa_indexer_score(qv, c, ih, idim)).collect() } else { vec![] };
        let sel = qsa_select(complete, g, count, bg, &scores);
        if complete > bg {
            sparse_rows += 1;
        }
        let mine: BTreeSet<usize> = sel.iter().copied().collect();
        let theirs: BTreeSet<usize> = sel_ref[p * wsel..(p + 1) * wsel].iter().filter(|&&v| v >= 0.0).map(|&v| v as usize).collect();
        if mine == theirs {
            same += 1;
        } else {
            // groups only in one set: are their scores tied with the boundary?
            let only: Vec<usize> = mine.symmetric_difference(&theirs).map(|&i| i / g).collect::<BTreeSet<_>>().into_iter().collect();
            let mut s: Vec<f32> = scores.clone();
            s.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let kth = if s.len() >= bg { s[bg - 1] } else { f32::NAN };
            let scale = s.first().copied().unwrap_or(1.0).abs().max(1e-6);
            let tied = only.iter().all(|&gi| gi < scores.len() && ((scores[gi] - kth).abs() / scale) < 1e-3);
            if tied {
                tie_only += 1;
                identical_row[p] = false;
                if kth == 0.0 {
                    zero_ties += 1;
                }
            } else {
                differ += 1;
                identical_row[p] = false;
                if differ <= 5 {
                    println!("row {p}: differing groups {:?} scores {:?} kth {kth}", only, only.iter().map(|&gi| scores.get(gi)).collect::<Vec<_>>());
                }
            }
        }
        // gated attention over the selected tokens (same math as Model::attend)
        let rep = nq / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        for hh in 0..nq {
            let kh = hh / rep;
            let qh = &q[(p * nq + hh) * hd..(p * nq + hh + 1) * hd];
            let lg: Vec<f32> = sel.iter().map(|&j| qh.iter().zip(&k[(j * nkv + kh) * hd..(j * nkv + kh + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
            let mx = lg.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let e: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect();
            let z: f32 = e.iter().sum();
            let o = &mut attn[(p * nq + hh) * hd..(p * nq + hh + 1) * hd];
            for (ei, &j) in e.iter().zip(&sel) {
                let vv = &v[(j * nkv + kh) * hd..(j * nkv + kh + 1) * hd];
                for i in 0..hd {
                    o[i] += ei / z * vv[i];
                }
            }
            for i in 0..hd {
                o[i] *= cpu::sigmoid(gate[(p * nq + hh) * hd + i]);
            }
        }
    }
    let out = mm(&wo, h, nq * hd, &attn);
    for p in 0..t {
        let a = &out[p * h..(p + 1) * h];
        let b = &out_ref[p * h..(p + 1) * h];
        let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        let r = (num / den).sqrt();
        if identical_row[p] {
            worst_out = worst_out.max(r);
            sum_out += r;
        }
    }
    println!(
        "tokens {t} budget {budget} ({bg} groups) sparse rows {sparse_rows} | selection vs HF-f32: identical {same}, differ-only-by-ties {tie_only}, real differences {differ} | tie rows with k-th score == 0: {zero_ties} | output rel-L2 vs HF-f32 on identical-selection rows: worst {worst_out:.2e} mean {:.2e}",
        sum_out / same as f64
    );
}
