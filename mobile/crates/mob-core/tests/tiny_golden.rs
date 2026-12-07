//! Full-graph parity against the HF-verified fp32 goldens of the PC engine's tiny Qwen4 checkpoint.
//! Needs `target/MA/tiny.gguf` (or `MOB_TINY_GGUF`), produced by `scripts/tiny_to_gguf.py`; skipped if absent.
use mob_core::generate::{generate, GenOpts};
use mob_core::kv::KvDtype;
use mob_core::model::{Model, ModelOptions};
use std::collections::HashMap;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn tiny_gguf() -> Option<PathBuf> {
    let p = std::env::var("MOB_TINY_GGUF").map(PathBuf::from).unwrap_or_else(|_| root().join("mobile/target/MA/tiny.gguf"));
    p.exists().then_some(p)
}

/// minimal safetensors reader (F32 / I32 only)
fn golden() -> HashMap<String, (Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(root().join("crates/moe-core/tests/tiny/golden.safetensors")).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let hdr = std::str::from_utf8(&b[8..8 + n]).unwrap();
    let mut out = HashMap::new();
    // tiny hand parser: "name":{"dtype":"F32","shape":[a,b],"data_offsets":[s,e]}
    for part in hdr.split("},").map(|s| s.trim_start_matches(['{', ','])) {
        let Some(q) = part.find("\":{") else { continue };
        let name = part[..q].trim_matches(|c| c == '"' || c == '{').to_string();
        if name == "__metadata__" {
            continue;
        }
        let field = |k: &str| -> &str {
            let i = part.find(k).unwrap() + k.len();
            let j = part[i..].find(']').unwrap();
            &part[i..i + j]
        };
        let shape: Vec<usize> = field("\"shape\":[").split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse().unwrap()).collect();
        let off: Vec<usize> = field("\"data_offsets\":[").split(',').map(|s| s.trim().parse().unwrap()).collect();
        let raw = &b[8 + n + off[0]..8 + n + off[1]];
        let is_i32 = part.contains("\"I32\"");
        let v: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3]];
                if is_i32 { i32::from_le_bytes(a) as f32 } else { f32::from_le_bytes(a) }
            })
            .collect();
        out.insert(name, (shape, v));
    }
    out
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let m = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0.0f32, |e, (x, y)| e.max((x - y).abs())) / m
}

fn load(trait_backend: bool) -> Option<Model> {
    let p = tiny_gguf()?;
    let mut m = Model::load(&p, ModelOptions { threads: 4, kv_dtype: KvDtype::F16, ..Default::default() }).unwrap();
    if trait_backend {
        m.set_backend(Box::new(mob_core::cpu::CpuBackend::new(4)));
    }
    Some(m)
}

#[test]
fn tiny_logits_mtp_and_chain_match_hf_golden() {
    for tb in [false, true] {
        let Some(m) = load(tb) else {
            eprintln!("skipped: no tiny.gguf");
            return;
        };
        let g = golden();
        let ids: Vec<u32> = g["prompt"].1.iter().map(|&x| x as u32).collect();
        let v = m.cfg.vocab;
        let mut st = m.new_state();
        let o = m.forward(&mut st, &ids, true, false);
        let e = rel(&o.logits, &g["logits"].1);
        let n = ids.len() - 1;
        let sh = m.cfg.hc * m.cfg.hidden;
        let ml = m.mtp_score(&mut st, &o.hidden[..n * sh], &ids[1..], 0);
        let em = rel(&ml, &g["mtp_logits"].1);
        // chained drafts
        let (mut lg, xs) = m.mtp_forward(&mut st, &o.hidden[..n * sh], &ids[1..], 0);
        let mut h = xs[(n - 1) * sh..].to_vec();
        let mut ec = 0.0f32;
        for j in 1..=2 {
            let d = Model::argmax(&lg);
            assert_eq!(d as f32, g["mtp_chain_tokens"].1[j - 1], "chain token {j}");
            let (l, x) = m.mtp_forward(&mut st, &h, &[d], n - 1 + j);
            ec = ec.max(rel(&l, &g["mtp_chain_logits"].1[(j - 1) * v..j * v]));
            lg = l;
            h = x;
        }
        println!("trait_backend={tb}: logits rel {e:.2e} | mtp rel {em:.2e} | chain rel {ec:.2e}");
        assert!(e < 1e-3 && em < 1e-3 && ec < 1e-3);
        for t in 0..ids.len() {
            assert_eq!(Model::argmax(&o.logits[t * v..(t + 1) * v]), Model::argmax(&g["logits"].1[t * v..(t + 1) * v]));
        }
    }
}

#[test]
fn tiny_mtp_k_drafts_are_exact_greedy() {
    let Some(m) = load(false) else { return };
    let prompt = [7u32, 99, 23, 401, 55, 3, 500, 12, 12, 12, 87, 300];
    let run = |spec: bool, k: usize, adaptive: bool| {
        let mut st = m.new_state();
        generate(&m, &mut st, &prompt, &GenOpts { max_new: 60, spec, k, adaptive, prefill_chunk: 5, stop: vec![] }, |_| {}).0
    };
    let base = run(false, 1, false);
    for k in 1..=3 {
        assert_eq!(run(true, k, false), base, "mtp k={k} diverged from greedy");
    }
    assert_eq!(run(true, 3, true), base, "adaptive k diverged from greedy");
}

#[test]
fn tiny_kv_dtypes_close_to_f32() {
    let Some(p) = tiny_gguf() else { return };
    let ids: Vec<u32> = (0..40).map(|i| (i * 37 % 500) as u32).collect();
    let run = |dt: KvDtype| {
        let m = Model::load(&p, ModelOptions { threads: 4, kv_dtype: dt, ..Default::default() }).unwrap();
        let mut st = m.new_state();
        m.forward(&mut st, &ids, true, false).logits
    };
    let r = run(KvDtype::F32);
    for (dt, tol) in [(KvDtype::F16, 1e-2), (KvDtype::Bf16, 3e-2), (KvDtype::F8, 0.1), (KvDtype::I8, 5e-2), (KvDtype::I4, 0.3)] {
        let e = rel(&run(dt), &r);
        println!("{dt:?}: logits rel err vs f32 KV {e:.2e}");
        assert!(e < tol, "{dt:?} {e}");
    }
}

#[test]
fn tiny_mtp_resident_cut_under_budget_is_exact_greedy() {
    let Some(p) = tiny_gguf() else { return };
    let prompt = [7u32, 99, 23, 401, 55, 3, 500, 12, 12, 12, 87, 300];
    let run = |spec: bool, k: usize, budget: Option<u64>, resident: bool| {
        let o = ModelOptions { threads: 4, kv_dtype: KvDtype::F16, expert_budget: budget, mtp_resident: resident, prefetch_min_p: 0.02, ..Default::default() };
        let m = Model::load(&p, o).unwrap();
        let mut st = m.new_state();
        let out = generate(&m, &mut st, &prompt, &GenOpts { max_new: 60, spec, k, adaptive: false, prefill_chunk: 5, stop: vec![] }, |_| {}).0;
        let cuts = m.stats.lock().trunc_batches;
        if budget.is_some() { println!("{}", m.store.summary()); }
        (out, cuts)
    };
    let (base, _) = run(false, 1, None, false);
    // tiny experts are ~0.2-0.4 MB (f32): 1-4 MB forces misses and cuts, 1 GB holds everything
    for budget in [1_000_000u64, 4_000_000, 1_000_000_000] {
        let (o, cuts) = run(true, 3, Some(budget), true);
        assert_eq!(o, base, "mtp_resident (budget {budget}) diverged from greedy");
        println!("budget {budget}: verify cuts {cuts}");
    }
}

#[test]
fn tiny_device_resident_forward_matches_host_path() {
    let Some(p) = tiny_gguf() else { return };
    let g = golden();
    let ids: Vec<u32> = g["prompt"].1.iter().map(|&x| x as u32).collect();
    let prompt = [7u32, 99, 23, 401, 55, 3, 500, 12, 12, 12, 87, 300];
    let mk = |resident: bool, budget: Option<u64>| {
        let mut m = Model::load(&p, ModelOptions { threads: 4, kv_dtype: KvDtype::F32, resident, expert_budget: budget, ..Default::default() }).unwrap();
        m.set_backend(Box::new(mob_core::cpu::CpuBackend::new(4)));
        m
    };
    // full-prompt logits + hidden vs the HF golden and the host (trait) path
    let (host, res) = (mk(false, None), mk(true, None));
    let (mut s0, mut s1) = (host.new_state(), res.new_state());
    let o0 = host.forward(&mut s0, &ids, true, false);
    let o1 = res.forward(&mut s1, &ids, true, false);
    assert!(s1.dev_active(), "resident path not taken");
    let (e, eh) = (rel(&o1.logits, &g["logits"].1), rel(&o1.hidden, &o0.hidden));
    // then 20 single-token decode steps
    let mut ed = 0.0f32;
    let mut t = Model::argmax(&o0.logits[(ids.len() - 1) * host.cfg.vocab..]) as u32;
    let (y0, y1) = (host.stats.lock().bk_syncs, res.stats.lock().bk_syncs);
    let steps = 20usize.max(host.cfg.idx_topk + 12); // past the QSA selection budget (catches group-compression bugs)
    for _ in 0..steps {
        let a = host.forward(&mut s0, &[t], false, false);
        let b = res.forward(&mut s1, &[t], false, false);
        ed = ed.max(rel(&b.logits, &a.logits));
        t = Model::argmax(&a.logits) as u32;
    }
    let (d0, d1) = (host.stats.lock().bk_syncs - y0, res.stats.lock().bk_syncs - y1);
    println!("resident: prompt logits rel {e:.2e} | hidden vs host {eh:.2e} | decode logits vs host {ed:.2e} | syncs/decode token host {} resident {} ({steps} steps, idx_topk {})", d0 / steps as u64, d1 / steps as u64, host.cfg.idx_topk);
    assert!(e < 1e-3 && eh < 1e-3 && ed < 1e-3);
    assert!(d1 < d0);
    // MTP (checkpoint + rollback on device) and an expert budget: greedy-exact
    let run = |m: &Model, spec: bool, k: usize| {
        let mut st = m.new_state();
        generate(m, &mut st, &prompt, &GenOpts { max_new: 60, spec, k, adaptive: false, prefill_chunk: 5, stop: vec![] }, |_| {}).0
    };
    let base = run(&host, false, 1);
    for k in 1..=3 {
        assert_eq!(run(&res, true, k), base, "resident mtp k={k} diverged from greedy");
    }
    assert_eq!(run(&mk(true, Some(2_000_000)), true, 2), base, "resident under budget diverged");
}

/// A backend that claims to own copies of every dense weight: their mmap pages get released and the
/// output must not change (pages fault back in from the file if the CPU backend reads them).
struct OwningCpu(mob_core::cpu::CpuBackend, Vec<u64>);
impl mob_core::backend::Backend for OwningCpu {
    fn name(&self) -> &str { "owning-cpu" }
    fn caps(&self) -> mob_core::backend::BackendCaps { self.0.caps() }
    fn alloc(&self, b: usize, k: mob_core::backend::MemKind) -> mob_core::error::Result<mob_core::backend::Buf> { self.0.alloc(b, k) }
    fn upload(&self, d: &mob_core::backend::Buf, o: usize, s: &[u8]) -> mob_core::error::Result<()> { self.0.upload(d, o, s) }
    fn download(&self, s: &mob_core::backend::Buf, o: usize, d: &mut [u8]) -> mob_core::error::Result<()> { self.0.download(s, o, d) }
    fn matvec(&self, w: &mob_core::backend::WeightRef, x: &mob_core::backend::Buf, y: &mob_core::backend::Buf, t: usize) -> mob_core::error::Result<()> { self.0.matvec(w, x, y, t) }
    fn moe_experts(&self, j: &[mob_core::backend::ExpertJob], x: &mob_core::backend::Buf, y: &mob_core::backend::Buf) -> mob_core::error::Result<()> { self.0.moe_experts(j, x, y) }
    fn op(&self, op: &mob_core::backend::Op, a: &[&mob_core::backend::Buf]) -> mob_core::error::Result<()> { self.0.op(op, a) }
    fn op_res(&self, op: &mob_core::backend::ResOp, a: &[&mob_core::backend::Buf]) -> mob_core::error::Result<()> { self.0.op_res(op, a) }
    fn sync(&self) -> mob_core::error::Result<()> { self.0.sync() }
    fn owned_weights(&self) -> Vec<u64> { self.1.clone() }
}

#[test]
fn tiny_backend_owned_weights_are_released_and_output_unchanged() {
    let Some(p) = tiny_gguf() else { return };
    let ids: Vec<u32> = (0..24).map(|i| (i * 37 % 500) as u32).collect();
    let r = load(true).unwrap();
    let mut s = r.new_state();
    let want = r.forward(&mut s, &ids, true, false).logits;
    let mut m = Model::load(&p, ModelOptions { threads: 4, kv_dtype: KvDtype::F16, ..Default::default() }).unwrap();
    let owned: Vec<u64> = m.dense_weights().iter().map(|w| w.id).collect();
    m.set_backend(Box::new(OwningCpu(mob_core::cpu::CpuBackend::new(4), owned)));
    let rel_bytes = m.stats.lock().owned_bytes;
    assert!(rel_bytes > 0);
    assert_eq!(m.release_backend_copies(), (0, 0), "second release must be a no-op");
    let mut s = m.new_state();
    assert_eq!(m.forward(&mut s, &ids, true, false).logits, want);
    println!("owned/released {:.2} MB", rel_bytes as f64 / 1e6);
}
