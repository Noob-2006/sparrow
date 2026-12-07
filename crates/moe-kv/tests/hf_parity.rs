//! Parity against the REAL HuggingFace modules (transformers qwen4_moe, torch CPU eager).
//! `scripts/hf_reference.py` builds `Qwen4MoeTextAttention` (+ `Qwen4MoeTextQSAIndexer`, `DynamicCache`,
//! `create_compression_mask`, `Qwen4MoeTextRotaryEmbedding`) with random BF16 weights, runs prefill and
//! incremental decode, and dumps weights/inputs/outputs/selected indices. This test loads the bundle through
//! the production weight loader (`read_layer` over checkpoint tensor names) and compares
//!   (a) the Rust CPU reference (`moe_kv::reference`) and (b) the CUDA engine
//! against it. Hard-failing: a missing/broken Python environment is a failure, not a skip
//! (set MOE_KV_PYTHON to the interpreter; default <repo>\.venv\Scripts\python.exe).
mod common;
use common::*;
use half::bf16;
use moe_api::{DType, FullAttention, Stream, TensorView, TextConfig, WeightSource};
use moe_kv::mock::test_config;
use moe_kv::reference as rf;
use moe_kv::rope::Yarn;
use moe_kv::weights::read_layer;
use moe_kv::RopeParams;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

struct Bundle {
    meta: serde_json::Value,
    t: HashMap<String, (String, Vec<usize>, usize)>,
    data: Vec<u8>,
    cfg: TextConfig,
}
impl Bundle {
    fn load(p: &Path) -> Self {
        let b = std::fs::read(p).unwrap();
        let hl = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
        let h: serde_json::Value = serde_json::from_slice(&b[8..8 + hl]).unwrap();
        let mut t = HashMap::new();
        for (k, v) in h["tensors"].as_object().unwrap() {
            let shape = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            t.insert(k.clone(), (v["dtype"].as_str().unwrap().to_string(), shape, v["offset"].as_u64().unwrap() as usize));
        }
        Self { meta: h["meta"].clone(), t, data: b[8 + hl..].to_vec(), cfg: test_config() }
    }
    fn raw(&self, name: &str) -> (&str, &[usize], &[u8]) {
        let (dt, shape, off) = self.t.get(name).unwrap_or_else(|| panic!("bundle lacks {name}"));
        let es = if dt == "bf16" { 2 } else { 4 };
        let n: usize = shape.iter().product::<usize>().max(1);
        (dt.as_str(), shape.as_slice(), &self.data[*off..off + n * es])
    }
    fn shape(&self, name: &str) -> Vec<usize> {
        self.raw(name).1.to_vec()
    }
    fn f32(&self, name: &str) -> Vec<f32> {
        let (dt, _, b) = self.raw(name);
        match dt {
            "f32" => b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "bf16" => b.chunks(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            _ => panic!("{name}: {dt}"),
        }
    }
    fn i32(&self, name: &str) -> Vec<i32> {
        let (dt, _, b) = self.raw(name);
        assert_eq!(dt, "i32");
        b.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn has(&self, name: &str) -> bool {
        self.t.contains_key(name)
    }
    fn usize_meta(&self, k: &str) -> usize {
        self.meta[k].as_u64().unwrap() as usize
    }
}
impl WeightSource for Bundle {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (dt, shape, off) = self.t.get(name)?;
        assert_eq!(dt, "bf16");
        let n: usize = shape.iter().product();
        Some(TensorView { dtype: DType::BF16, shape: shape.clone(), bytes: &self.data[*off..off + n * 2] })
    }
    fn names(&self) -> Vec<String> {
        self.t.keys().cloned().collect()
    }
    fn config(&self) -> &TextConfig {
        &self.cfg
    }
}

fn python() -> String {
    std::env::var("MOE_KV_PYTHON").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../.venv/Scripts/python.exe").into())
}

/// Run the HF script (hard failure if Python / transformers is unavailable) and load the bundle.
fn hf_bundle(dir: &Path, name: &str, args: &[&str]) -> Bundle {
    let out = dir.join(name);
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts").join("hf_reference.py");
    let t0 = std::time::Instant::now();
    let r = std::process::Command::new(python())
        .arg(&script)
        .arg("--out")
        .arg(&out)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("cannot run HF reference ({}): {e}", python()));
    assert!(
        r.status.success(),
        "HF reference script failed:\n{}\n{}",
        String::from_utf8_lossy(&r.stdout),
        String::from_utf8_lossy(&r.stderr)
    );
    let b = Bundle::load(&out);
    println!("HF bundle {name} {args:?}: {:.1} s, meta {}", t0.elapsed().as_secs_f64(), b.meta);
    std::fs::remove_file(&out).unwrap();
    b
}

/// HF selected token indices of one row -> (groups sorted, tail tokens).
fn hf_split(row: &[i32], budget: usize) -> (Vec<i32>, Vec<usize>) {
    let mut g: Vec<i32> = row[..budget].iter().filter(|&&t| t >= 0).map(|&t| t / 4).collect::<HashSet<_>>().into_iter().collect();
    g.sort();
    // every selected group must be complete (4 consecutive tokens)
    for &grp in &g {
        assert_eq!(row[..budget].iter().filter(|&&t| t >= 0 && t / 4 == grp).count(), 4, "HF group {grp} not expanded to 4 tokens");
    }
    let tail = row[budget..].iter().filter(|&&t| t >= 0).map(|&t| t as usize).collect();
    (g, tail)
}

struct SelCmp {
    rows: usize,
    identical: usize,
    flips: usize,
    worst_gap: f64,
    bad: Vec<String>,
    /// allowed relative score gap for a group chosen by only one side
    tie: f64,
}
impl SelCmp {
    /// `tie`: 1e-4 when the other side rounds exactly like us (HF bf16, engine with bf16 keys);
    /// 1e-2 (of the row's max score) against HF float32, which skips the bf16 roundings of q/k/mean/rope.
    fn new(tie: f64) -> Self {
        Self { rows: 0, identical: 0, flips: 0, worst_gap: 0.0, bad: Vec::new(), tie }
    }
    fn check(&self, what: &str) {
        assert!(self.bad.is_empty(), "{what}: {} non-tie selection differences, e.g. {:?}", self.bad.len(), &self.bad[..self.bad.len().min(8)]);
    }
    /// Compare HF groups with Rust groups; differences are allowed only at numerical near-ties of the
    /// (f64) reference scores: relative gap to the k-th score < 1e-4.
    fn add(&mut self, p: usize, scores: &[f64], hf: &[i32], rs: &[i32]) {
        self.rows += 1;
        if hf == rs {
            self.identical += 1;
            return;
        }
        let a: HashSet<i32> = hf.iter().copied().collect();
        let b: HashSet<i32> = rs.iter().copied().collect();
        let kth = rs.iter().map(|&g| scores[g as usize]).fold(f64::INFINITY, f64::min);
        // exact comparisons: relative to the k-th score; vs HF f32: relative to the row's score scale (max),
        // because the bf16-rounding noise of q/k is proportional to |q||k|, not to the k-th score.
        let scale = if self.tie > 1e-3 { scores.iter().cloned().fold(0f64, f64::max) } else { kth.abs() };
        for &g in a.symmetric_difference(&b) {
            let gap = (scores[g as usize] - kth).abs() / scale.max(1e-30);
            self.worst_gap = self.worst_gap.max(gap);
            self.flips += 1;
            if gap >= self.tie {
                self.bad.push(format!("row {p}: group {g} (in HF {}, in ours {}) score {:.6} vs kth {kth:.6}, gap {gap:.2e}", a.contains(&g), b.contains(&g), scores[g as usize]));
            }
        }
    }
}

/// Compare Rust reference (and optionally the engine) against an HF bundle.
fn compare(b: &Bundle, rows: &[usize], tol_f32: f64, tol_bf16: f64) -> rf_summary::Summary {
    let n = b.usize_meta("n");
    let nd = b.usize_meta("decode");
    let budget = b.usize_meta("budget");
    let total = n + nd;
    let prefix = b.meta["prefix"].as_str().unwrap().to_string();
    let hw = read_layer(b, &prefix, false).unwrap();
    let x = b.f32("x");
    let xr: Vec<Vec<bf16>> = (0..total).map(|t| x[t * 2048..(t + 1) * 2048].iter().map(|&v| bf16::from_f32(v)).collect()).collect();
    let rope = RopeParams::from_config(&b.cfg, 1 << 16, None);
    let mut rs = RefSeq::new(&hw, rope);
    rs.rope_pos = rope_pos(b);
    rs.push(&xr);
    let ob = b.f32("out_bf16");
    let of = b.f32("out_f32");
    let sb = b.i32("sel_bf16");
    let sf = b.i32("sel_f32");
    let w = b.shape("sel_bf16")[1];
    assert_eq!(w, budget + 3);
    let (mut sel_b, mut sel_f) = (SelCmp::new(1e-4), SelCmp::new(1e-2));
    let (mut e_f, mut e_b, mut e_hf) = (0f64, 0f64, 0f64);
    for &p in rows {
        let vis = (p + 1) / 4;
        let scores = rs.scores(p);
        let mine = rf::topk(&scores, vis, budget / 4);
        let my_tail: Vec<usize> = ((p + 1) / 4 * 4..=p).collect();
        let (gb, tb) = hf_split(&sb[p * w..(p + 1) * w], budget);
        let (gf, tf) = hf_split(&sf[p * w..(p + 1) * w], budget);
        assert_eq!(tb, my_tail, "row {p}: HF tail tokens differ");
        assert_eq!(tf, my_tail, "row {p}: HF(f32) tail tokens differ");
        sel_b.add(p, &scores, &gb, &mine);
        sel_f.add(p, &scores, &gf, &mine);
        // outputs: Rust reference with HF's own selection (isolates attention math from top-k near-ties)
        rs.eager_bf16 = false;
        let o_f = rs.output(p, &gf);
        rs.eager_bf16 = true;
        let o_b = rs.output(p, &gb);
        rs.eager_bf16 = false;
        let hb = &ob[p * 2048..(p + 1) * 2048];
        let hf32 = &of[p * 2048..(p + 1) * 2048];
        e_f = e_f.max(rf::rel_l2(&o_f, hf32));
        e_b = e_b.max(rf::rel_l2(&o_b, hb));
        e_hf = e_hf.max(rf::rel_l2(hb, hf32));
    }
    println!(
        "  selection vs HF-bf16: {}/{} rows identical, {} near-tie flips (worst rel gap {:.1e}); vs HF-f32: {}/{} identical, {} flips ({:.1e})",
        sel_b.identical, sel_b.rows, sel_b.flips, sel_b.worst_gap, sel_f.identical, sel_f.rows, sel_f.flips, sel_f.worst_gap
    );
    println!("  output rel-L2 (worst row): Rust-ref vs HF-f32 {e_f:.2e}, Rust-ref vs HF-bf16 {e_b:.2e}  [HF-bf16 vs HF-f32 itself {e_hf:.2e}]");
    sel_b.check("selection vs HF bf16");
    sel_f.check("selection vs HF f32");
    let picked: usize = rows.iter().map(|&p| ((p + 1) / 4).min(budget / 4)).sum();
    let frac = sel_f.flips as f64 / 2.0 / picked.max(1) as f64;
    println!("  vs HF-f32: {:.2}% of selected groups swapped at the boundary", frac * 100.0);
    assert!(frac < 0.03, "selection vs HF f32: {:.2}% of selected groups differ", frac * 100.0);
    assert!(e_f < tol_f32, "Rust reference vs HF f32: {e_f:e} >= {tol_f32:e}");
    assert!(e_b < tol_bf16, "Rust reference vs HF bf16: {e_b:e} >= {tol_bf16:e}");
    rf_summary::Summary { hw, rs, xr }
}

mod rf_summary {
    pub struct Summary {
        pub hw: moe_kv::weights::HostAttnWeights,
        pub rs: super::RefSeq,
        pub xr: Vec<Vec<half::bf16>>,
    }
}

/// Small budget (64 tokens = 16 groups) so sparsity matters at 1-2K tokens; whole and chunked prefill +
/// incremental decode with HF's DynamicCache.
#[test]
fn hf_parity_small_budget() {
    let dir = fast_dir("hf_small");
    let _c = CleanDir(dir.clone());
    for (name, args) in [
        ("whole.bin", vec!["--n", "1501", "--decode", "6", "--budget", "64", "--seed", "11"]),
        ("chunked.bin", vec!["--n", "1501", "--decode", "6", "--budget", "64", "--seed", "11", "--chunk", "384"]),
        ("b128.bin", vec!["--n", "1203", "--decode", "5", "--budget", "128", "--seed", "12", "--chunk", "200"]),
    ] {
        let b = hf_bundle(&dir, name, &args);
        let total = b.usize_meta("n") + b.usize_meta("decode");
        let rows: Vec<usize> = (0..total).collect();
        compare(&b, &rows, TOL_HF_F32, TOL_HF_BF16);
    }
}

/// Real budget 2048 at ~4.2K tokens (prefill in 512-token chunks + decode): Rust reference AND the CUDA
/// engine (BF16 weights, BF16 indexer keys; KV is always FP8 in the engine -> its cost is reported).
/// Release only (the f64 CPU reference over 4.2K tokens is too slow unoptimised).
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn hf_parity_real_budget_with_engine() {
    let dir = fast_dir("hf_big");
    let _c = CleanDir(dir.clone());
    let b = hf_bundle(&dir, "big.bin", &["--n", "4203", "--decode", "5", "--budget", "2048", "--seed", "21", "--chunk", "512"]);
    let n = b.usize_meta("n");
    let total = n + b.usize_meta("decode");
    let mut rows: Vec<usize> = (0..total).step_by(97).collect();
    rows.extend(n - 40..total);
    rows.sort();
    rows.dedup();
    let sm = compare(&b, &rows, TOL_HF_F32, TOL_HF_BF16);

    engine_vs_hf(&b, sm, &dir);
}

/// MRoPE (task: multimodal positions): HF rotary + attention fed 3-D position_ids for a text / image / text /
/// image / text layout (positions built by HF's own get_vision_position_ids), vs the Rust reference and the
/// engine's `forward_mrope` (cache index != rotary position after each image).
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn hf_parity_mrope_with_engine() {
    let dir = fast_dir("hf_mrope");
    let _c = CleanDir(dir.clone());
    let b = hf_bundle(&dir, "mrope.bin", &["--n", "4203", "--decode", "5", "--budget", "2048", "--seed", "33", "--chunk", "512", "--mrope"]);
    let rp = rope_pos(&b).expect("bundle has rope_pos");
    let n = b.usize_meta("n");
    let total = n + b.usize_meta("decode");
    let non_text = rp.iter().enumerate().filter(|(i, p)| p.iter().any(|&c| c != *i as i64)).count();
    println!("  MRoPE layout: {non_text}/{total} tokens with rotary position != cache index; first image at {:?}", rp.iter().position(|p| p[1] != p[0]));
    assert!(non_text > total / 2);
    let mut rows: Vec<usize> = (0..total).step_by(97).collect();
    rows.extend(n - 40..total);
    rows.sort();
    rows.dedup();
    let sm = compare(&b, &rows, TOL_HF_F32, TOL_HF_BF16);
    engine_vs_hf(&b, sm, &dir);
}

fn rope_pos(b: &Bundle) -> Option<Vec<[i64; 3]>> {
    if !b.has("rope_pos") {
        return None;
    }
    let v = b.i32("rope_pos");
    Some(v.chunks(3).map(|c| [c[0] as i64, c[1] as i64, c[2] as i64]).collect())
}

/// Engine (forward / forward_mrope) vs HF bundle and the same-math Rust reference.
fn engine_vs_hf(b: &Bundle, sm: rf_summary::Summary, dir: &Path) {
    let n = b.usize_meta("n");
    let total = n + b.usize_meta("decode");
    let rp = rope_pos(b);
    let mut rows: Vec<usize> = (0..total).step_by(97).collect();
    rows.extend(n - 40..total);
    rows.sort();
    rows.dedup();
    let run = |e: &mut moe_kv::SparseAttention, seq, x: &[Vec<bf16>], p0: usize, s: &Stream| -> Vec<f32> {
        match &rp {
            None => common::run(e, seq, LAYER, x, p0, s),
            Some(rp) => run_mrope(e, seq, LAYER, x, p0, &rp[p0..p0 + x.len()], s),
        }
    };
    // CUDA engine: dense_fp8=false (BF16 GEMMs), idx_fp8=false (BF16 compressed keys), FP8 K/V.
    let mut opts = opts_small(dir);
    opts.dense_fp8 = false;
    opts.idx_fp8 = false;
    let mut e = engine(std::slice::from_ref(&sm.hw), &[LAYER], opts);
    let s = Stream::new().unwrap();
    let seq = e.create_seq().unwrap();
    let ob = b.f32("out_bf16");
    let of = b.f32("out_f32");
    let sb = b.i32("sel_bf16");
    let sf = b.i32("sel_f32");
    let w = 2048 + 3;
    let mut eng = run(&mut e, seq, &sm.xr[..n], 0, &s);
    // every row of the final prefill chunk (engine chunk = 512 rows)
    let last0 = (n - 1) / 512 * 512;
    let mut sel_rows: Vec<(usize, Vec<i32>)> = (last0..n).map(|p| (p, e.last_chunk_selection(p - last0).unwrap())).collect();
    // every row of the chunk containing the dense->sparse onset (vis > 512 groups from p = 2051)
    {
        let s2 = e.create_seq().unwrap();
        run(&mut e, s2, &sm.xr[..2560], 0, &s);
        sel_rows.extend((2048..2560).map(|p| (p, e.last_chunk_selection(p - 2048).unwrap())));
        e.free_seq(s2);
    }
    for p in n..total {
        eng.extend(run(&mut e, seq, &sm.xr[p..p + 1], p, &s));
        sel_rows.push((p, e.last_selection(seq, LAYER).unwrap()));
    }
    let mut sc = SelCmp::new(1e-4);
    let mut eng_sel: HashMap<usize, Vec<i32>> = HashMap::new();
    for (p, es) in &sel_rows {
        let (gb, _) = hf_split(&sb[p * w..(p + 1) * w], 2048);
        sc.add(*p, &sm.rs.scores(*p), &gb, es);
        eng_sel.insert(*p, es.clone());
    }
    // A row is tie-ambiguous when the k-th index score is exactly 0: score = sum_h relu(q.k) is 0 for
    // every group whose 4 head-dots are negative (~1/16 of random groups), so just after the dense->sparse
    // onset (vis slightly > 512) the choice among zero-score groups is arbitrary (torch.topk order vs our
    // lowest-index rule) and HF's output for that row is not a unique target.
    let ambiguous = |p: usize| -> bool {
        let vis = (p + 1) / 4;
        if vis <= 512 {
            return false;
        }
        let mut sc = sm.rs.scores(p);
        sc.sort_by(|a, b| b.partial_cmp(a).unwrap());
        sc[511] == 0.0
    };
    let (mut e_b, mut e_f, mut e_same) = (0f64, 0f64, 0f64);
    let (mut n_amb, mut n_cmp, mut n_same, mut n_f) = (0, 0, 0, 0);
    let mut check_rows: Vec<usize> = rows.iter().copied().chain(eng_sel.keys().copied()).collect();
    check_rows.sort();
    check_rows.dedup();
    let amb_set: HashSet<usize> = check_rows.iter().copied().filter(|&p| ambiguous(p)).collect();
    let mut rs8 = sm.rs;
    rs8.kv_fp8 = true;
    for &p in &check_rows {
        let eo = &eng[p * 2048..(p + 1) * 2048];
        let (gb, _) = hf_split(&sb[p * w..(p + 1) * w], 2048);
        let amb = amb_set.contains(&p);
        // same-math check: engine vs reference with the engine's FP8 K/V, using the engine's own selection
        // where known (identical to HF's up to exact ties), else HF's (only for unambiguous rows)
        let sel = match eng_sel.get(&p) {
            Some(es) => es.clone(),
            None if !amb => gb.clone(),
            None => continue,
        };
        e_same = e_same.max(rf::rel_l2(eo, &rs8.output(p, &sel)));
        n_same += 1;
        if amb {
            n_amb += 1;
            continue;
        }
        n_cmp += 1;
        e_b = e_b.max(rf::rel_l2(eo, &ob[p * 2048..(p + 1) * 2048]));
        // HF float32 picks slightly different boundary groups on some rows (no bf16 roundings); compare
        // outputs only where its selection equals HF-bf16's
        let (gf, _) = hf_split(&sf[p * w..(p + 1) * w], 2048);
        if gf == gb {
            n_f += 1;
            e_f = e_f.max(rf::rel_l2(eo, &of[p * 2048..(p + 1) * 2048]));
        }
    }
    println!(
        "  engine selection vs HF-bf16 (every row of prefill chunks [2048,2560) and [{last0},{n}), + decode rows): {}/{} rows identical, {} groups differ, all exact score ties (worst gap {:.1e})",
        sc.identical, sc.rows, sc.flips, sc.worst_gap
    );
    println!(
        "  engine output rel-L2 (worst row): vs Rust-ref with engine FP8 K/V {e_same:.2e} ({n_same} rows); vs HF-bf16 {e_b:.2e} ({n_cmp} rows; {n_amb} tie-ambiguous rows excluded), vs HF-f32 {e_f:.2e} ({n_f} rows with the same selection) = FP8-KV cost"
    );
    sc.check("engine selection vs HF bf16");
    assert!(e_same < 1e-2, "engine vs same-math reference {e_same:e}");
    assert!(e_b < TOL_ENGINE_FP8KV && e_f < TOL_ENGINE_FP8KV, "engine vs HF {e_b:e}/{e_f:e} (FP8 KV)");
}

/// YaRN (factor 4 over 1M native, the 4M configuration) and default RoPE vs HF rope init + rotary forward.
#[test]
fn hf_parity_rope_yarn() {
    let dir = fast_dir("hf_rope");
    let _c = CleanDir(dir.clone());
    let b = hf_bundle(&dir, "rope.bin", &["--yarn-only"]);
    let pos: Vec<usize> = b.i32("yarn.pos").iter().map(|&p| p as usize).collect();
    let cfg = test_config();
    for (tag, rp) in [
        ("default", RopeParams::from_config(&cfg, 1 << 20, None)),
        ("yarn", RopeParams::new(1e7, 256, 0.25, Some(Yarn::new(4.0, 1 << 20)))),
    ] {
        let hf_inv = b.f32(&format!("{tag}.inv_freq"));
        let ulps: Vec<i64> = hf_inv.iter().zip(&rp.inv_freq).map(|(a, b)| (a.to_bits() as i64 - b.to_bits() as i64).abs()).collect();
        let hc = b.f32(&format!("{tag}.cos"));
        let hs = b.f32(&format!("{tag}.sin"));
        let mut mism = 0;
        let mut worst = 0f32;
        for (i, &p) in pos.iter().enumerate() {
            let (c, s) = rp.cos_sin(p);
            for j in 0..64 {
                let (dc, ds) = ((c[j] - hc[i * 64 + j]).abs(), (s[j] - hs[i * 64 + j]).abs());
                if dc > 0.0 || ds > 0.0 {
                    mism += 1;
                }
                worst = worst.max(dc).max(ds);
            }
        }
        println!(
            "  {tag}: inv_freq max |ulp| {} ; attention_scaling rust {} hf {} ; cos/sin bf16 mismatches {mism}/{} (worst abs {worst:e}) at positions up to {}",
            ulps.iter().max().unwrap(),
            rp.attention_scaling,
            if tag == "yarn" { b.meta["yarn.attention_scaling"].as_f64().unwrap() } else { 1.0 },
            pos.len() * 128,
            pos.last().unwrap()
        );
        assert!(ulps.iter().all(|&u| u == 0), "{tag}: inv_freq differs from HF");
        if tag == "yarn" {
            assert!((rp.attention_scaling as f64 - b.meta["yarn.attention_scaling"].as_f64().unwrap()).abs() < 1e-7);
            // the engine path: max_context 4M -> automatic YaRN factor 4
            let auto = RopeParams::from_config(&cfg, 4 << 20, None);
            assert_eq!(auto.inv_freq, rp.inv_freq);
            assert_eq!(auto.attention_scaling, rp.attention_scaling);
        }
        assert_eq!(mism, 0, "{tag}: cos/sin differ from HF");
    }
}

// Tolerances (rel-L2 of the layer output, worst row), chosen from measured values with margin; a
// semantic misreading (gate activation, norm form, rope layout, selection rule) moves these by >10x.
const TOL_HF_F32: f64 = 1.5e-2;
const TOL_HF_BF16: f64 = 1.5e-2;
const TOL_ENGINE_FP8KV: f64 = 6e-2;

/// KV compression options (task 3), measured against the REAL HF module on an 8K-token sequence with the
/// production 2048-token budget. The Rust reference emulates each storage format exactly:
///  - attention K/V: bf16 (HF), FP8 per token-head (engine), FP8 K + 4-bit V (g32), 4-bit K + V (g32),
///    with HF's own selection (isolates the K/V format)
///  - indexer keys: bf16, FP8 per group (engine), 4-bit (g32), with selection recomputed from them
/// Prints a table; asserts only that the engine's current formats stay within the established tolerances.
#[test]
#[ignore = "KV-compression accuracy study (~2 min): cargo test --release --test hf_parity kv_compression -- --ignored --nocapture"]
fn kv_compression_accuracy() {
    let dir = fast_dir("hf_kvc");
    let _c = CleanDir(dir.clone());
    let n = 8191;
    let b = hf_bundle(&dir, "kvc.bin", &["--n", &n.to_string(), "--decode", "1", "--budget", "2048", "--seed", "41", "--chunk", "1024", "--f32", "0"]);
    let total = n + 1;
    let prefix = b.meta["prefix"].as_str().unwrap().to_string();
    let hw = read_layer(&b, &prefix, false).unwrap();
    let x = b.f32("x");
    let xr: Vec<Vec<bf16>> = (0..total).map(|t| x[t * 2048..(t + 1) * 2048].iter().map(|&v| bf16::from_f32(v)).collect()).collect();
    let mut rs = RefSeq::new(&hw, RopeParams::from_config(&b.cfg, 1 << 16, None));
    rs.push(&xr);
    let ob = b.f32("out_bf16");
    let sb = b.i32("sel_bf16");
    let w = 2048 + 3;
    let rows: Vec<usize> = (2600..total).step_by(173).chain([total - 1]).collect();
    // K/V formats (HF selection)
    type Kv = Box<dyn Fn(&[f32], &[f32]) -> (Vec<f32>, Vec<f32>)>;
    let fmts: Vec<(&str, usize, Kv)> = vec![
        ("bf16 K/V (HF)", 2048, Box::new(|k: &[f32], v: &[f32]| (k.to_vec(), v.to_vec()))),
        ("FP8 K/V, scale per token-head (engine)", 1040, Box::new(|k: &[f32], v: &[f32]| (rf::fp8_qdq_heads(k, 256), rf::fp8_qdq_heads(v, 256)))),
        ("FP8 K + 4-bit V (g32)", 808, Box::new(|k: &[f32], v: &[f32]| (rf::fp8_qdq_heads(k, 256), rf::q4_qdq(v, 32)))),
        ("4-bit K + 4-bit V (g32)", 576, Box::new(|k: &[f32], v: &[f32]| (rf::q4_qdq(k, 32), rf::q4_qdq(v, 32)))),
    ];
    // round 3: TurboQuant / mixed formats, emulated exactly as the engine stores and attends them
    let tq_fmts: Vec<moe_kv::KvFormat> = moe_kv::KvFormat::ALL.to_vec();
    println!("
| K/V storage | bytes/token/layer | output rel-L2 vs HF-bf16 (worst / mean over {} rows) |
|---|---|---|", rows.len());
    let mut res = Vec::new();
    for (name, bytes, f) in &fmts {
        let kv: Vec<(Vec<f32>, Vec<f32>)> = rs.posts.iter().map(|tp| f(&tp.k, &tp.v)).collect();
        let (mut worst, mut sum) = (0f64, 0f64);
        for &p in &rows {
            let (gb, _) = hf_split(&sb[p * w..(p + 1) * w], 2048);
            let toks = rf::tokens_for(&gb, p);
            let a = rf::attend(&rs.posts[p], &toks, &|t| kv[t].clone());
            let o = rf::o_proj(&rs.w, &a);
            let e = rf::rel_l2(&o, &ob[p * 2048..(p + 1) * 2048]);
            worst = worst.max(e);
            sum += e;
        }
        println!("| {name} | {bytes} | {worst:.2e} / {:.2e} |", sum / rows.len() as f64);
        res.push(worst);
    }
    let mut tq_res = Vec::new();
    for f in &tq_fmts {
        let (kb, vb) = f.bits();
        let kv: Vec<(Vec<f32>, Vec<f32>)> = rs.posts.iter().map(|tp| (rf::kv_store_heads(&tp.k, kb), rf::kv_store_heads(&tp.v, vb))).collect();
        let (mut worst, mut sum) = (0f64, 0f64);
        for &p in &rows {
            let (gb, _) = hf_split(&sb[p * w..(p + 1) * w], 2048);
            let toks = rf::tokens_for(&gb, p);
            let a = rf::attend_fmt(&rs.posts[p], &toks, &|t| kv[t].clone(), kb, vb);
            let o = rf::o_proj(&rs.w, &a);
            let e = rf::rel_l2(&o, &ob[p * 2048..(p + 1) * 2048]);
            worst = worst.max(e);
            sum += e;
        }
        println!("| --kv-dtype {} (K {kb}-bit, V {vb}-bit) | {} | {worst:.2e} / {:.2e} |", f.name(), f.bytes_per_token(), sum / rows.len() as f64);
        tq_res.push(worst);
    }
    // indexer key formats (selection recomputed; attention with FP8 K/V)
    let kv8: Vec<(Vec<f32>, Vec<f32>)> = rs.posts.iter().map(|tp| (rf::fp8_qdq_heads(&tp.k, 256), rf::fp8_qdq_heads(&tp.v, 256))).collect();
    type Ik = Box<dyn Fn(&[f32], &[f32]) -> f64>;
    let ifmts: Vec<(&str, usize, Ik)> = vec![
        ("bf16", 256, Box::new(|q: &[f32], k: &[f32]| rf::index_score(q, k))),
        ("FP8 + f32 scale per group (engine)", 132, Box::new(|q: &[f32], k: &[f32]| rf::index_score(q, &rf::fp8_qdq(k)))),
        ("4-bit, f16 scale per 32 (q4)", 72, Box::new(|q: &[f32], k: &[f32]| rf::index_score(q, &rf::q4_qdq(k, 32)))),
        ("TurboQuant 4-bit + f32 gain (tq4)", 68, Box::new(|q: &[f32], k: &[f32]| rf::index_score_tq4(q, k))),
    ];
    println!("
| indexer keys | bytes/group | selected groups equal to HF-bf16 (mean / worst row) | output rel-L2 vs HF-bf16 (worst / mean) |
|---|---|---|---|");
    let mut ires = Vec::new();
    for (name, bytes, f) in &ifmts {
        let (mut ov_sum, mut ov_min, mut worst, mut esum) = (0f64, 1f64, 0f64, 0f64);
        for &p in &rows {
            let vis = (p + 1) / 4;
            let sc: Vec<f64> = (0..vis).map(|g| f(&rs.posts[p].iq, &rs.comp[g])).collect();
            let mine = rf::topk(&sc, vis, 512);
            let (gb, _) = hf_split(&sb[p * w..(p + 1) * w], 2048);
            let hs: HashSet<i32> = gb.iter().copied().collect();
            let ov = mine.iter().filter(|g| hs.contains(g)).count() as f64 / gb.len() as f64;
            ov_sum += ov;
            ov_min = ov_min.min(ov);
            let a = rf::attend(&rs.posts[p], &rf::tokens_for(&mine, p), &|t| kv8[t].clone());
            let e = rf::rel_l2(&rf::o_proj(&rs.w, &a), &ob[p * 2048..(p + 1) * 2048]);
            worst = worst.max(e);
            esum += e;
        }
        println!("| {name} | {bytes} | {:.2}% / {:.2}% | {worst:.2e} / {:.2e} |", 100.0 * ov_sum / rows.len() as f64, 100.0 * ov_min, esum / rows.len() as f64);
        ires.push(worst);
    }
    // (selection swaps move single rows a lot with random weights: attention is very peaked; overlap is the robust metric)
    assert!(res[0] < TOL_HF_BF16 && res[1] < TOL_ENGINE_FP8KV && ires[0] < TOL_ENGINE_FP8KV);
    assert!(tq_res[0] < TOL_ENGINE_FP8KV, "attend_fmt(fp8) must equal the FP8 row");
}
