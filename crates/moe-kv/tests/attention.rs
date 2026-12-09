//! End-to-end sparse attention vs the independent CPU reference (HF math, f64 accumulation).
//! "same math": reference applies the engine's FP8 K/V (and FP8 indexer-key) storage quantisation,
//! "hf-bf16":   reference keeps the bf16 KV cache of HF (measures the cost of FP8 KV storage).
mod common;
use common::*;
use moe_api::{FullAttention, Stream};
use moe_kv::reference::{max_abs, rel_l2};

const TOL_SAME: f64 = 1e-2; // same math: only bf16 rounding-order / fp32-vs-f64 differences
const TOL_HF: f64 = 6e-2; // FP8 E4M3 K/V storage vs bf16 KV (random weights, ~3.5% expected)

fn short_vs_reference(idx_fp8: bool, ckpt_fp8: bool) {
    short_vs_reference_opts(idx_fp8, ckpt_fp8, None, false, false)
}

fn short_vs_reference_opts(idx_fp8: bool, ckpt_fp8: bool, yarn: Option<f64>, idx_q4: bool, rerank: bool) {
    short_vs_reference_full(idx_fp8, ckpt_fp8, yarn, idx_q4, rerank, false)
}

/// hf tolerance by K/V format (random weights): FP8 ~3.5%; TurboQuant formats are bounded loosely here (their
/// real-model cost is measured in hf_parity / moe compare), the same-math tolerance is identical for all formats.
fn tol_hf() -> f64 {
    use moe_kv::KvFormat::*;
    match kvf() {
        Fp8 => TOL_HF,
        K8V4 | K6V4 | Tq5 | K4V6 | K5V4 | Tq4 => 0.2,
        K8V3 | K4V3 | Tq3 => 0.35,
    }
}

fn short_vs_reference_full(idx_fp8: bool, ckpt_fp8: bool, yarn: Option<f64>, idx_q4: bool, rerank: bool, idx_tq4: bool) {
    let dir = fast_dir(if idx_tq4 { "shortt4" } else if idx_q4 { "short4" } else if idx_fp8 { "short8" } else if rerank { "short16r" } else { "short16" });
    let _c = CleanDir(dir.clone());
    let hw = host_weights(7, &[LAYER], ckpt_fp8, true);
    let mut o = opts_small(&dir);
    o.idx_fp8 = idx_fp8;
    o.idx_q4 = idx_q4;
    o.idx_tq4 = idx_tq4;
    o.idx_rerank = rerank;
    o.yarn_factor = yarn;
    let mut e = engine(&hw, &[LAYER], o);
    if let Some(f) = yarn {
        assert!(e.rope.yarn.is_some() && (e.rope.attention_scaling as f64 - (0.1 * f.ln() + 1.0)).abs() < 1e-6);
    }
    let s = Stream::new().unwrap();
    let seq = e.create_seq().unwrap();
    let l = 2300;
    let ndec = 6;
    let x = xs(11, 0, l + ndec);
    let t0 = std::time::Instant::now();
    let out = run(&mut e, seq, LAYER, &x[..l], 0, &s);
    println!("engine prefill {l} tokens: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let t0 = std::time::Instant::now();
    let mut r = RefSeq::new(&hw[0], e.rope.clone());
    r.push(&x);
    println!("reference projections: {:.1} s", t0.elapsed().as_secs_f64());

    // prefill rows with <= 512 visible groups: selection = all, dense causal attention
    let (mut worst_same, mut worst_hf): (f64, f64) = (0.0, 0.0);
    for &p in &[0usize, 1, 2, 3, 4, 5, 63, 64, 100, 511, 1000, 2047, 2050] {
        let sel = r.select(p);
        let eo = &out[p * 2048..(p + 1) * 2048];
        r.kv_fp8 = true;
        let same = r.output(p, &sel);
        r.kv_fp8 = false;
        let hf = r.output(p, &sel);
        let (es, eh) = (rel_l2(eo, &same), rel_l2(eo, &hf));
        worst_same = worst_same.max(es);
        worst_hf = worst_hf.max(eh);
        println!("prefill row {p:5}: same-math rel_l2 {es:.3e} (max_abs {:.2e}) | vs hf-bf16 {eh:.3e}", max_abs(eo, &same));
    }
    assert!(worst_same < TOL_SAME, "dense prefill rows same-math error {worst_same}");
    assert!(worst_hf < tol_hf(), "dense prefill rows hf error {worst_hf}");

    // sparse rows (vis > 512): last prefill row + decode steps, compared with the engine's own selection
    let check_sparse = |e: &moe_kv::SparseAttention, r: &mut RefSeq, p: usize, eo: &[f32]| {
        let se = e.last_selection(seq, LAYER).unwrap();
        r.idx_fp8 = idx_fp8;
        r.idx_q4 = idx_q4;
        r.idx_tq4 = idx_tq4;
        let scores = r.scores(p);
        r.idx_q4 = false;
        r.idx_tq4 = false;
        let sr = moe_kv::reference::topk(&scores, (p + 1) / 4, 512);
        let (ov, gap) = sel_quality(&scores, &se, &sr);
        r.idx_fp8 = false;
        let scores_hf = r.scores(p);
        let sr_hf = moe_kv::reference::topk(&scores_hf, (p + 1) / 4, 512);
        let (ov_hf, gap_hf) = sel_quality(&scores_hf, &se, &sr_hf);
        r.kv_fp8 = true;
        let o_same = r.output(p, &se);
        r.kv_fp8 = false;
        let o_hf = r.output(p, &sr_hf);
        let o_hf_se = r.output(p, &se);
        let (es, eh) = (rel_l2(eo, &o_same), rel_l2(eo, &o_hf));
        let eh_se = rel_l2(eo, &o_hf_se);
        println!(
            "sparse row {p}: sel overlap same-math {ov:.4} (gap {gap:.1e}), vs hf-bf16-keys {ov_hf:.4} (gap {gap_hf:.1e}) | out same-math {es:.3e}, vs hf-bf16-KV (engine sel) {eh_se:.3e}, vs hf (own selection) {eh:.3e}"
        );
        assert_eq!(se.len(), 512);
        assert!(se.windows(2).all(|w| w[0] < w[1]));
        assert!(ov > 0.99 && gap < 1e-3, "selection vs same-math reference: ov {ov} gap {gap}");
        if idx_q4 || idx_tq4 {
            // 4-bit keys: approximate selection vs bf16 keys (measured; see kv_compression_accuracy)
            assert!(ov_hf > 0.85, "q4 indexer keys vs bf16: ov {ov_hf} gap {gap_hf}");
        } else if !idx_fp8 {
            assert!(ov_hf > 0.99);
        } else {
            // FP8 compressed keys flip a few boundary groups vs bf16 keys (informational: gap printed)
            assert!(ov_hf > 0.98, "fp8 indexer keys vs bf16: ov {ov_hf} gap {gap_hf}");
        }
        assert!(es < TOL_SAME, "sparse row same-math error {es}");
        assert!(eh_se < tol_hf(), "sparse row FP8-KV vs bf16-KV error {eh_se}");
    };
    check_sparse(&e, &mut r, l - 1, &out[(l - 1) * 2048..]);
    for i in 0..ndec {
        let p = l + i;
        let o1 = run(&mut e, seq, LAYER, &x[p..p + 1], p, &s);
        check_sparse(&e, &mut r, p, &o1);
    }
    assert_eq!(e.seq_len(seq), l + ndec);
    println!("stats {:?}", e.stats);
}

#[test]
fn short_vs_reference_idx_bf16() {
    short_vs_reference(false, false);
}

#[test]
fn short_vs_reference_idx_fp8() {
    short_vs_reference(true, false);
}

#[test]
fn short_vs_reference_fp8_checkpoint() {
    short_vs_reference(true, true);
}

/// YaRN factor 4 (the 4M configuration): same tables must drive attention AND indexer rope.
#[test]
fn short_vs_reference_yarn4() {
    short_vs_reference_opts(true, false, Some(4.0), false, false);
}

/// Whole-chunk prefill selection (sampled threshold + tensor-core scores) vs the sequential warm-start path,
/// on i.i.d. random inputs (uncorrelated queries: the hardest case for any threshold). Both are exact top-512
/// selections; they may only differ where two groups' scores tie within fp32 summation-order noise.
#[test]
fn chunk_select_matches_sequential() {
    chunk_select_vs_sequential(false);
}

#[test]
fn chunk_select_matches_sequential_q4() {
    chunk_select_vs_sequential(true);
}

fn chunk_select_vs_sequential(q4: bool) {
    chunk_select_vs_sequential_full(q4, false)
}

fn chunk_select_vs_sequential_full(q4: bool, tq4: bool) {
    let dir = fast_dir(if tq4 { "chunkselt4" } else if q4 { "chunksel4" } else { "chunksel" });
    let _c = CleanDir(dir.clone());
    let hw = host_weights(5, &[LAYER], false, true);
    let s = Stream::new().unwrap();
    let n = 40960;
    let x = xs(23, 0, n);
    let mut sels = Vec::new();
    let mut outs = Vec::new();
    for chunk_select in [true, false] {
        let mut o = opts_small(&dir);
        o.chunk_select = chunk_select;
        o.idx_q4 = q4;
        o.idx_tq4 = tq4;
        let mut e = engine(&hw, &[LAYER], o);
        let seq = e.create_seq().unwrap();
        let t0 = std::time::Instant::now();
        let mut out = Vec::new();
        for c0 in (0..n).step_by(512) {
            out = run(&mut e, seq, LAYER, &x[c0..c0 + 512], c0, &s);
        }
        println!("chunk_select={chunk_select}: {n} tokens in {:.2}s, stats {:?}", t0.elapsed().as_secs_f64(), e.stats);
        if chunk_select {
            assert_eq!(e.stats.chunk_rows as usize, n);
        }
        sels.push((0..512).map(|r| e.last_chunk_selection(r).unwrap()).collect::<Vec<_>>());
        outs.push(out);
        e.free_seq(seq);
    }
    let mut diff = 0usize;
    let mut worst = 0usize;
    for r in 0..512 {
        let a: std::collections::HashSet<i32> = sels[0][r].iter().copied().collect();
        assert_eq!(sels[0][r].len(), 512);
        assert_eq!(sels[1][r].len(), 512);
        let d = sels[1][r].iter().filter(|g| !a.contains(g)).count();
        diff += d;
        worst = worst.max(d);
    }
    let rl = rel_l2(&outs[0], &outs[1]);
    println!("selection differences: {diff} of {} (worst row {worst}); output rel-L2 {rl:.2e}", 512 * 512);
    assert!(diff * 1000 <= 512 * 512, "too many selection differences: {diff}");
    assert!(rl < 2e-3, "outputs differ: {rl}");
}

/// Tensor-core prefill attention vs the scalar kernel: same selection, outputs equal up to fp32 summation order.
#[test]
fn mma_attention_matches_scalar() {
    mma_vs_scalar()
}

fn mma_vs_scalar() {
    let dir = fast_dir("mmaattn");
    let _c = CleanDir(dir.clone());
    let hw = host_weights(9, &[LAYER], false, true);
    let s = Stream::new().unwrap();
    let n = 12288;
    let x = xs(31, 0, n);
    let mut outs = Vec::new();
    for mma in [true, false] {
        let mut o = opts_small(&dir);
        o.mma_attention = mma;
        let mut e = engine(&hw, &[LAYER], o);
        let seq = e.create_seq().unwrap();
        let mut all = Vec::new();
        for c0 in (0..n).step_by(512) {
            all.extend(run(&mut e, seq, LAYER, &x[c0..c0 + 512], c0, &s));
        }
        outs.push(all);
        e.free_seq(seq);
    }
    let rl = rel_l2(&outs[0], &outs[1]);
    let ma = max_abs(&outs[0], &outs[1]);
    println!("mma vs scalar attention over {n} rows: rel-L2 {rl:.2e}, max abs {ma:.2e}");
    assert!(rl < 2e-3, "rel-L2 {rl}");
}

/// 4-bit (g32) compressed indexer keys: engine selection must equal the reference with the same q4 keys.
#[test]
fn short_vs_reference_idx_q4() {
    short_vs_reference_opts(true, false, None, true, false);
}

/// Larger internal chunks (up to 2048) give the same results as 512-token chunks.
#[test]
fn chunk_size_invariance() {
    let dir = fast_dir("chunksize");
    let _c = CleanDir(dir.clone());
    let hw = host_weights(13, &[LAYER], false, true);
    let s = Stream::new().unwrap();
    let n = 21000;
    let x = xs(37, 0, n + 3);
    let mut outs = Vec::new();
    for chunk in [512usize, 2048] {
        let mut o = opts_small(&dir);
        o.chunk = chunk;
        let mut e = engine(&hw, &[LAYER], o);
        let seq = e.create_seq().unwrap();
        let mut all = run(&mut e, seq, LAYER, &x[..n], 0, &s);
        for p in n..n + 3 {
            all.extend(run(&mut e, seq, LAYER, &x[p..p + 1], p, &s));
        }
        println!("chunk {chunk}: stats {:?}", e.stats);
        outs.push(all);
        e.free_seq(seq);
    }
    // Rows in launches of <= 8 rows (a short tail chunk, decode) use the scalar attention kernel, larger launches
    // the mma kernel (bf16-rounding-level difference, ~1e-3). Here only the 8-row tail chunk of the 512 run differs.
    let rows = n + 3;
    let differ: Vec<usize> = (0..rows).filter(|&r| outs[0][r * 2048..(r + 1) * 2048] != outs[1][r * 2048..(r + 1) * 2048]).collect();
    let worst = differ.iter().map(|&r| rel_l2(&outs[0][r * 2048..(r + 1) * 2048], &outs[1][r * 2048..(r + 1) * 2048])).fold(0f64, f64::max);
    println!("chunk 512 vs 2048: {} of {rows} rows differ (worst rel-L2 {worst:.2e}), first {:?}", differ.len(), &differ[..differ.len().min(8)]);
    assert!(differ.len() * 100 <= rows, "too many rows differ: {}", differ.len());
}

/// bf16 indexer keys with FP8-scan + bf16-rerank on the decode rows: the selection must still match the bf16
/// reference (overlap > 0.99, same tolerance as plain bf16 keys).
#[test]
fn short_vs_reference_idx_rerank() {
    short_vs_reference_opts(false, false, None, false, true);
}

// ---- round 3: TurboQuant / mixed K/V formats and TurboQuant indexer keys ----
fn with_fmt(f: moe_kv::KvFormat, body: impl FnOnce()) {
    set_kvf(f);
    body();
}
#[test]
fn short_vs_reference_tq4() {
    with_fmt(moe_kv::KvFormat::Tq4, || short_vs_reference(false, false));
}
#[test]
fn short_vs_reference_tq3() {
    with_fmt(moe_kv::KvFormat::Tq3, || short_vs_reference(false, false));
}
#[test]
fn short_vs_reference_k8v4() {
    with_fmt(moe_kv::KvFormat::K8V4, || short_vs_reference(false, false));
}
#[test]
fn short_vs_reference_k5v4() {
    with_fmt(moe_kv::KvFormat::K5V4, || short_vs_reference(false, true));
}
#[test]
fn short_vs_reference_k4v3_idx_fp8() {
    with_fmt(moe_kv::KvFormat::K4V3, || short_vs_reference(true, false));
}
#[test]
fn short_vs_reference_k8v3() {
    with_fmt(moe_kv::KvFormat::K8V3, || short_vs_reference(false, false));
}
/// TurboQuant 4-bit indexer keys: engine selection equals the reference with the same tq4 keys (bit-exact codes)
#[test]
fn short_vs_reference_idx_tq4() {
    short_vs_reference_full(false, false, None, false, false, true);
}
#[test]
fn short_vs_reference_idx_tq4_kv_tq4() {
    with_fmt(moe_kv::KvFormat::Tq4, || short_vs_reference_full(false, false, None, false, false, true));
}
#[test]
fn chunk_select_matches_sequential_tq4() {
    chunk_select_vs_sequential_full(false, true);
}
#[test]
fn mma_attention_matches_scalar_tq4() {
    with_fmt(moe_kv::KvFormat::Tq4, mma_vs_scalar);
}
#[test]
fn mma_attention_matches_scalar_k5v4() {
    with_fmt(moe_kv::KvFormat::K5V4, mma_vs_scalar);
}
#[test]
fn mma_attention_matches_scalar_k8v3() {
    with_fmt(moe_kv::KvFormat::K8V3, mma_vs_scalar);
}
#[test]
fn short_vs_reference_k6v4() {
    with_fmt(moe_kv::KvFormat::K6V4, || short_vs_reference(false, true));
}
#[test]
fn mma_attention_matches_scalar_k6v4() {
    with_fmt(moe_kv::KvFormat::K6V4, mma_vs_scalar);
}
#[test]
fn short_vs_reference_tq5() {
    with_fmt(moe_kv::KvFormat::Tq5, || short_vs_reference(false, false));
}
#[test]
fn short_vs_reference_k4v6() {
    with_fmt(moe_kv::KvFormat::K4V6, || short_vs_reference(false, false));
}
#[test]
fn mma_attention_matches_scalar_k4v6() {
    with_fmt(moe_kv::KvFormat::K4V6, mma_vs_scalar);
}
