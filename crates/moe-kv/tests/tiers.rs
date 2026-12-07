//! Tiering correctness: results must be bit-identical whether KV blocks are read from VRAM, pinned RAM
//! (zero-copy) or NVMe; truncate == fresh prefill; prefix persist/load == original.
mod common;
use common::*;
use moe_api::{FullAttention, Stream};
use moe_kv::KvOptions;

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|v| v.to_bits()).collect()
}

/// All copies of every block (VRAM / RAM / NVMe) and the device block table must agree.
fn check_copies(e: &mut moe_kv::SparseAttention, seq: moe_api::SeqId, label: &str) {
    let bad = e.verify_copies(seq).unwrap();
    assert!(bad.is_empty(), "{label}: {} inconsistencies, e.g. {:?}", bad.len(), &bad[..bad.len().min(6)]);
}

#[test]
fn tier_results_identical() {
    let dir = fast_dir("tiers");
    let _c = CleanDir(dir.clone());
    let hw = host_weights(21, &[LAYER], false, true);
    let n = 6000;
    let k = 4;
    let x = xs(5, 0, n + k);
    let s = Stream::new().unwrap();

    // A: everything in VRAM
    let mut big = engine(&hw, &[LAYER], KvOptions { max_context: 1 << 16, hot_blocks: 256, warm_blocks: 256, cold_dir: dir.clone(), ..Default::default() });
    let sa = big.create_seq().unwrap();
    let pa = run(&mut big, sa, LAYER, &x[..n], 0, &s);
    let mut da = Vec::new();
    let mut dsel = Vec::new();
    for i in 0..k {
        da.push(run(&mut big, sa, LAYER, &x[n + i..n + i + 1], n + i, &s));
        dsel.push(big.last_selection(sa, LAYER).unwrap());
    }
    println!("A (all VRAM) tiers {:?} stats {:?}", big.tier_counts(sa, LAYER), big.stats);
    drop(big);

    // B: tiny VRAM + tiny RAM pools -> blocks spill to NVMe during prefill
    let mut e = engine(&hw, &[LAYER], KvOptions { max_context: 1 << 16, hot_blocks: 32, warm_blocks: 80, warm_chunk_blocks: 80, cold_dir: dir.clone(), ..Default::default() });
    let sb = e.create_seq().unwrap();
    let pb = run(&mut e, sb, LAYER, &x[..n], 0, &s);
    println!("B after prefill tiers (hot, warm, cold) {:?} stats {:?}", e.tier_counts(sb, LAYER), e.stats);
    assert_eq!(bits(&pa), bits(&pb), "prefill output differs between tier configurations");
    check_copies(&mut e, sb, "B after prefill");
    let run_decode = |e: &mut moe_kv::SparseAttention, label: &str| {
        let mut outs = Vec::new();
        let mut sels = Vec::new();
        for i in 0..k {
            outs.push(run(e, sb, LAYER, &x[n + i..n + i + 1], n + i, &s));
            sels.push(e.last_selection(sb, LAYER).unwrap());
        }
        for i in 0..k {
            if bits(&da[i]) != bits(&outs[i]) {
                let nd = da[i].iter().zip(&outs[i]).filter(|(a, b)| a != b).count();
                let md = da[i].iter().zip(&outs[i]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                let a: std::collections::HashSet<i32> = dsel[i].iter().copied().collect();
                let only_a: Vec<i32> = dsel[i].iter().copied().filter(|g| !sels[i].contains(g)).collect();
                let only_b: Vec<i32> = sels[i].iter().copied().filter(|g| !a.contains(g)).collect();
                println!("DIAG {label} step {i}: {nd} elems differ, max {md:e}; sel len {} vs {}; onlyA {:?} onlyB {:?}; stats {:?}", dsel[i].len(), sels[i].len(), only_a, only_b, e.stats);
            }
        }
        check_copies(e, sb, &format!("{label} after decode"));
        for i in 0..k {
            assert_eq!(bits(&da[i]), bits(&outs[i]), "{label}: decode step {i} differs from all-VRAM result");
        }
        println!("{label}: identical; tiers {:?}", e.tier_counts(sb, LAYER));
        check_copies(e, sb, label);
    };
    run_decode(&mut e, "B mixed tiers");
    // C: drop all VRAM copies -> zero-copy reads from pinned RAM (+ NVMe where RAM is full)
    e.truncate(sb, n).unwrap();
    check_copies(&mut e, sb, "C after truncate");
    e.demote_all(sb, false, &s).unwrap();
    check_copies(&mut e, sb, "C after demote");
    println!("C before decode tiers {:?}", e.tier_counts(sb, LAYER));
    run_decode(&mut e, "C RAM/NVMe");
    // D: everything on NVMe
    e.truncate(sb, n).unwrap();
    e.demote_all(sb, true, &s).unwrap();
    let (h, w, c) = e.tier_counts(sb, LAYER);
    println!("D before decode tiers {:?}", (h, w, c));
    assert!(c >= 90 && w == 0);
    run_decode(&mut e, "D NVMe only");
    println!("stats {:?}", e.stats);
    assert!(e.stats.cold_loads > 0 && e.stats.spills > 0);
    // E: everything on NVMe, then warm_up (span reads into free RAM slots + recent blocks into VRAM)
    e.truncate(sb, n).unwrap();
    e.demote_all(sb, true, &s).unwrap();
    let rep = e.warm_up(sb, 8, &s).unwrap();
    println!("E warm_up {rep:?}; tiers {:?}", e.tier_counts(sb, LAYER));
    assert!(rep.loaded > 0 && rep.promoted > 0);
    assert_eq!(e.cold_blocks(sb), rep.left_cold);
    check_copies(&mut e, sb, "E after warm_up");
    run_decode(&mut e, "E warm_up");
}

#[test]
fn truncate_equals_fresh_prefill() {
    let dir = fast_dir("trunc");
    let _c = CleanDir(dir.clone());
    let hw = host_weights(33, &[LAYER], false, true);
    let mut e = engine(&hw, &[LAYER], KvOptions { max_context: 1 << 16, hot_blocks: 48, warm_blocks: 64, warm_chunk_blocks: 64, cold_dir: dir.clone(), ..Default::default() });
    let s = Stream::new().unwrap();
    let x = xs(9, 0, 5000);
    let y = xs(1234, 0, 6); // continuation tokens after truncation
    for &len in &[3001usize, 2944, 4998] {
        let a = e.create_seq().unwrap();
        run(&mut e, a, LAYER, &x[..5000], 0, &s);
        e.truncate(a, len).unwrap();
        assert_eq!(e.seq_len(a), len);
        let b = e.create_seq().unwrap();
        run(&mut e, b, LAYER, &x[..len], 0, &s);
        for i in 0..y.len() {
            let oa = run(&mut e, a, LAYER, &y[i..i + 1], len + i, &s);
            let ob = run(&mut e, b, LAYER, &y[i..i + 1], len + i, &s);
            assert_eq!(bits(&oa), bits(&ob), "truncate({len}) step {i}");
        }
        // multi-token chunk after truncation as well
        e.truncate(a, len + 2).unwrap();
        e.truncate(b, len + 2).unwrap();
        let oa = run(&mut e, a, LAYER, &y[2..6], len + 2, &s);
        let ob = run(&mut e, b, LAYER, &y[2..6], len + 2, &s);
        assert_eq!(bits(&oa), bits(&ob), "truncate({len}) chunk");
        println!("truncate to {len}: identical to fresh prefill");
        e.free_seq(a);
        e.free_seq(b);
    }
}

#[test]
fn prefix_persist_load() {
    let dir = fast_dir("prefix");
    let _c = CleanDir(dir.clone());
    let hw = host_weights(44, &[LAYER, 7], false, true);
    let mut e = engine(&hw, &[LAYER, 7], KvOptions { max_context: 1 << 16, hot_blocks: 64, warm_blocks: 64, warm_chunk_blocks: 64, cold_dir: dir.clone(), ..Default::default() });
    let s = Stream::new().unwrap();
    let n = 4003;
    let x = xs(17, 0, n + 5);
    let a = e.create_seq().unwrap();
    for &l in &[LAYER, 7] {
        run(&mut e, a, l, &x[..n], 0, &s);
    }
    let path = dir.join("prefix.kv");
    let t0 = std::time::Instant::now();
    e.persist_prefix(a, &path).unwrap();
    let sz = std::fs::metadata(&path).unwrap().len();
    println!("persisted {n} tokens x 2 layers: {:.1} MB in {:.1} ms", sz as f64 / 1e6, t0.elapsed().as_secs_f64() * 1e3);
    let t0 = std::time::Instant::now();
    let b = e.load_prefix(&path).unwrap();
    println!("loaded in {:.1} ms; tiers {:?}", t0.elapsed().as_secs_f64() * 1e3, e.tier_counts(b, LAYER));
    assert_eq!(e.seq_len(b), n);
    for i in 0..5 {
        for &l in &[LAYER, 7] {
            let oa = run(&mut e, a, l, &x[n + i..n + i + 1], n + i, &s);
            let ob = run(&mut e, b, l, &x[n + i..n + i + 1], n + i, &s);
            assert_eq!(bits(&oa), bits(&ob), "layer {l} step {i}");
        }
    }
    println!("loaded prefix decodes identically; stats {:?}", e.stats);
    e.free_seq(b);
    // loaded again + warm_up: same results, blocks read with span reads from the prefix file
    let c = e.load_prefix(&path).unwrap();
    let rep = e.warm_up(c, 4, &s).unwrap();
    println!("warm_up of a loaded prefix: {rep:?}");
    assert!(rep.loaded > 0);
    e.truncate(a, n).unwrap();
    for i in 0..3 {
        for &l in &[LAYER, 7] {
            let oa = run(&mut e, a, l, &x[n + i..n + i + 1], n + i, &s);
            let oc = run(&mut e, c, l, &x[n + i..n + i + 1], n + i, &s);
            assert_eq!(bits(&oa), bits(&oc), "warm_up: layer {l} step {i}");
        }
    }
    e.free_seq(c);
    drop(e);
    std::fs::remove_file(&path).unwrap();
}

/// Fill freed device memory with junk so that buffers allocated next start with non-zero bytes.
fn poison_device_allocator() {
    let s = Stream::new().unwrap();
    let junk = vec![0x01u8; 1 << 20];
    let bufs: Vec<moe_api::DeviceBuffer> = (0..48)
        .map(|i| {
            let b = moe_api::DeviceBuffer::new(if i % 2 == 0 { 128 << 10 } else { 1 << 20 }).unwrap();
            b.upload(&junk[..b.len()], &s).unwrap();
            b
        })
        .collect();
    s.synchronize().unwrap();
    drop(bufs);
}

/// Regression: the first fallback (cold, no warm start) top-k of a fresh engine must not depend on what
/// the allocator handed out (workspace histograms used to be assumed zero-initialised).
#[test]
fn fallback_select_independent_of_allocator_state() {
    let dir = fast_dir("poison");
    let _c = CleanDir(dir.clone());
    let hw = host_weights(55, &[LAYER], false, true);
    let n = 2300;
    let x = xs(8, 0, n);
    let s = Stream::new().unwrap();
    let opts = || KvOptions { max_context: 1 << 14, hot_blocks: 64, warm_blocks: 64, warm_chunk_blocks: 64, cold_dir: dir.clone(), ..Default::default() };
    let go = |e: &mut moe_kv::SparseAttention| -> (Vec<Vec<u32>>, Vec<Vec<i32>>) {
        let a = e.create_seq().unwrap();
        let mut outs = vec![bits(&run(e, a, LAYER, &x[..n], 0, &s))];
        let mut sels = vec![e.last_selection(a, LAYER).unwrap()];
        e.truncate(a, n - 4).unwrap(); // resets the warm start -> next selection takes the fallback path
        for p in n - 4..n {
            outs.push(bits(&run(e, a, LAYER, &x[p..p + 1], p, &s)));
            sels.push(e.last_selection(a, LAYER).unwrap());
        }
        (outs, sels)
    };
    let mut clean = engine(&hw, &[LAYER], opts());
    let (oa, sa) = go(&mut clean);
    drop(clean);
    for round in 0..3 {
        poison_device_allocator();
        let mut e = engine(&hw, &[LAYER], opts());
        let (ob, sb) = go(&mut e);
        for i in 0..oa.len() {
            if sa[i] != sb[i] || oa[i] != ob[i] {
                let only_a: Vec<i32> = sa[i].iter().copied().filter(|g| !sb[i].contains(g)).collect();
                let only_b: Vec<i32> = sb[i].iter().copied().filter(|g| !sa[i].contains(g)).collect();
                let nd = oa[i].iter().zip(&ob[i]).filter(|(a, b)| a != b).count();
                println!("DIAG round {round} stage {i}: sel equal {} (len {} vs {}, onlyA {:?} onlyB {:?}), out diff elems {nd}", sa[i] == sb[i], sa[i].len(), sb[i].len(), only_a, only_b);
            }
        }
        assert_eq!(sa, sb, "round {round}: selection depends on allocator state");
        assert_eq!(oa, ob, "round {round}: output depends on allocator state");
    }
    println!("fallback selection identical across poisoned allocations");
}

/// MRoPE prefixes: the rotary positions of group starts are persisted with the KV, so a loaded multimodal
/// prefix continues bit-identically (also checks truncate inside an image and continuing with forward_mrope).
#[test]
fn mrope_prefix_persist_load() {
    let dir = fast_dir("prefix_mrope");
    let _c = CleanDir(dir.clone());
    let hw = host_weights(45, &[LAYER], false, true);
    let mut e = engine(&hw, &[LAYER], KvOptions { max_context: 1 << 16, hot_blocks: 64, warm_blocks: 64, warm_chunk_blocks: 64, cold_dir: dir.clone(), ..Default::default() });
    let s = Stream::new().unwrap();
    let n = 3003;
    let x = xs(19, 0, n + 5);
    // text [0,700) | image 1x30x40 at 700 (positions t=700, h=700+i, w=700+j) | text continuing at 740
    let mut rp: Vec<[i64; 3]> = (0..700).map(|p| [p; 3]).collect();
    for i in 0..30i64 {
        for j in 0..40i64 {
            rp.push([700, 700 + i, 700 + j]);
        }
    }
    let mut cur = 740;
    while rp.len() < n + 5 {
        rp.push([cur; 3]);
        cur += 1;
    }
    let a = e.create_seq().unwrap();
    let full = run_mrope(&mut e, a, LAYER, &x[..n], 0, &rp[..n], &s);
    // the positions matter: a text-position run differs
    let t = e.create_seq().unwrap();
    let plain = run(&mut e, t, LAYER, &x[..n], 0, &s);
    assert_ne!(bits(&full[800 * 2048..801 * 2048]), bits(&plain[800 * 2048..801 * 2048]));
    assert_eq!(bits(&full[..700 * 2048]), bits(&plain[..700 * 2048]), "text prefix must match the text path");
    e.free_seq(t);
    let path = dir.join("prefix_mrope.kv");
    e.persist_prefix(a, &path).unwrap();
    let b = e.load_prefix(&path).unwrap();
    for i in 0..5 {
        let p = n + i;
        let oa = run_mrope(&mut e, a, LAYER, &x[p..p + 1], p, &rp[p..p + 1], &s);
        let ob = run_mrope(&mut e, b, LAYER, &x[p..p + 1], p, &rp[p..p + 1], &s);
        assert_eq!(bits(&oa), bits(&ob), "step {i}");
    }
    // truncate into the image and re-run: equals the original rows
    e.truncate(b, 1501).unwrap();
    let again = run_mrope(&mut e, b, LAYER, &x[1501..n], 1501, &rp[1501..n], &s);
    assert_eq!(bits(&again), bits(&full[1501 * 2048..n * 2048]), "truncate + re-run inside the image");
    println!("MRoPE prefix persist/load/truncate bit-identical");
    e.free_seq(b);
    e.free_seq(a);
    drop(e);
    std::fs::remove_file(&path).unwrap();
}
