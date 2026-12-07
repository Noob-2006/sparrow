//! >= 256K-token synthetic sequence (1 layer), tiered over VRAM / pinned RAM / NVMe, vs the CPU reference.
//! Tokens are drawn from 64 basis hidden states (id = hash(t) % 64) so the reference can reproduce all
//! 256K keys cheaply (projection per id, rope + FP8 per position), while every position still differs
//! through RoPE and the indexer groups mix ids.
mod common;
use common::*;
use half::bf16;
use moe_api::{FullAttention, Stream};
use moe_kv::mock::{synth_x, Rng};
use moe_kv::reference::{self as rf, rel_l2};
use moe_kv::KvOptions;

const NB: u64 = 64;
fn id_of(t: usize) -> u64 {
    Rng::new(t as u64 * 7919 + 1).next_u64() % NB
}

#[test]
#[ignore = "long: ~4 min (256K-token prefill); run with --ignored"]
fn long_256k_tiered_vs_reference() {
    let dir = fast_dir("long");
    let _c = CleanDir(dir.clone());
    let n: usize = 1 << 18;
    let ndec = 4;
    let hw = host_weights(77, &[LAYER], false, true);
    let opts = KvOptions {
        max_context: n + 1024,
        hot_blocks: 1024,
        warm_blocks: 1536,
        warm_chunk_blocks: 512,
        cold_dir: dir.clone(),
        ..Default::default()
    };
    let mut e = engine(&hw, &[LAYER], opts);
    let s = Stream::new().unwrap();
    let basis: Vec<Vec<bf16>> = (0..NB).map(|i| synth_x(4242, i, 2048, 1.0)).collect();
    let x_at = |t: usize| basis[id_of(t) as usize].clone();
    let seq = e.create_seq().unwrap();
    let t0 = std::time::Instant::now();
    let batch = 8192;
    let mut p = 0;
    while p < n {
        let xs: Vec<Vec<bf16>> = (p..p + batch).map(x_at).collect();
        run(&mut e, seq, LAYER, &xs, p, &s);
        p += batch;
    }
    let pre = t0.elapsed().as_secs_f64();
    println!("engine prefill {n} tokens (1 layer): {pre:.1} s ({:.0} tok/s); tiers (hot,warm,cold) {:?}; {:?}", n as f64 / pre, e.tier_counts(seq, LAYER), e.stats);
    let mr = e.memory_report();
    println!("memory: {mr:?} (VRAM context {:.1} MB)", mr.vram_context() as f64 / 1e6);

    // reference state
    let w = rf::RefWeights::from_host(&hw[0]);
    let rope = e.rope.clone();
    let norms: Vec<rf::TokNorm> = (0..NB as usize)
        .map(|i| rf::normalize(&w, 1e-6, &rf::project(&w, &basis[i].iter().map(|v| v.to_f32()).collect::<Vec<f32>>())))
        .collect();
    let kv = |t: usize| {
        let nm = &norms[id_of(t) as usize];
        (rf::fp8_qdq_heads(&rf::key_at(nm, &rope, t), 256), rf::fp8_qdq_heads(&nm.v, 256))
    };
    let comp = |g: usize| {
        let raw = [
            &norms[id_of(4 * g) as usize].ikraw[..],
            &norms[id_of(4 * g + 1) as usize].ikraw[..],
            &norms[id_of(4 * g + 2) as usize].ikraw[..],
            &norms[id_of(4 * g + 3) as usize].ikraw[..],
        ];
        rf::fp8_qdq(&rf::compress(&w, &rope, 1e-6, raw, g))
    };
    let t0 = std::time::Instant::now();
    let comps: Vec<Vec<f32>> = (0..(n + ndec) / 4).map(comp).collect();
    println!("reference compressed keys: {:.1} s", t0.elapsed().as_secs_f64());

    let mut outs = Vec::new();
    for i in 0..ndec {
        let pp = n + i;
        let t1 = std::time::Instant::now();
        let o = run(&mut e, seq, LAYER, &[x_at(pp)], pp, &s);
        let dt = t1.elapsed().as_secs_f64() * 1e3;
        let se = e.last_selection(seq, LAYER).unwrap();
        let qp = rf::at_pos(&norms[id_of(pp) as usize], &rope, pp);
        let vis = (pp + 1) / 4;
        let scores: Vec<f64> = (0..vis).map(|g| rf::index_score(&qp.iq, &comps[g])).collect();
        let sr = rf::topk(&scores, vis, 512);
        let (ov, gap) = sel_quality(&scores, &se, &sr);
        let toks = rf::tokens_for(&se, pp);
        let a = rf::attend(&qp, &toks, &kv);
        let refo = rf::o_proj(&w, &a);
        let err = rel_l2(&o, &refo);
        let span = (se.first().copied().unwrap_or(0) as usize * 4, se.last().copied().unwrap_or(0) as usize * 4);
        println!("decode pos {pp}: {dt:.2} ms wall; sel overlap {ov:.4} gap {gap:.1e} token span {span:?}; out vs same-math ref {err:.3e}");
        assert!(ov > 0.99 && gap < 1e-3);
        assert!(err < 1e-2);
        outs.push(o);
    }
    println!("tiers after decode {:?}; stats {:?}", e.tier_counts(seq, LAYER), e.stats);
    // identical results when every block has to come from NVMe
    e.truncate(seq, n).unwrap();
    e.demote_all(seq, true, &s).unwrap();
    let (h, wm, c) = e.tier_counts(seq, LAYER);
    assert!(c > 4000 && wm == 0 && h <= 1);
    for i in 0..ndec {
        let pp = n + i;
        let o = run(&mut e, seq, LAYER, &[x_at(pp)], pp, &s);
        assert!(o.iter().zip(&outs[i]).all(|(a, b)| a.to_bits() == b.to_bits()), "NVMe-only decode differs at {pp}");
    }
    println!("NVMe-only re-decode identical; stats {:?}", e.stats);
}
