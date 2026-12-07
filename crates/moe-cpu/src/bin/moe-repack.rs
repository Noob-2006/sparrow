//! Offline FP8 -> INT8 expert repack (one file on NVMe).
//!
//!   moe-repack --checkpoint D:\models\Qwen4-35B-A3B-FP8 [--hidden-layers 40] [--out C:\dev\moe-engine\fast\experts_int8.bin]
//!   moe-repack --synthetic 2,16,2048,512 [--seed 1] [--out ...]       (layers,experts,hidden,inter)
//! Options: --batch N (experts repacked in parallel per write batch, default 64), --verify (reopen + compare 16 experts)
//! The input can be any `ExpertStore`; the library entry point is `moe_cpu::repack_store_to_file`.
use anyhow::{Result, bail};
use moe_api::{ExpertId, ExpertStore};
use moe_cpu::checkpoint::CheckpointExpertStore;
use moe_cpu::mock::SyntheticExpertStore;
use moe_cpu::repack::{Int8Experts, Int8Layout, repack_expert};
use std::io::Write;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let fast = std::env::var("MOE_FAST_DIR").unwrap_or_else(|_| r"C:\dev\moe-engine\fast".into());
    let out = get("--out").unwrap_or_else(|| format!(r"{fast}\experts_int8.bin"));
    let batch: usize = get("--batch").and_then(|v| v.parse().ok()).unwrap_or(64);

    let store: Box<dyn ExpertStore> = if let Some(dir) = get("--checkpoint") {
        let nl: usize = get("--hidden-layers").and_then(|v| v.parse().ok()).unwrap_or(40);
        let s = CheckpointExpertStore::open(&dir, nl)?;
        println!("checkpoint {dir}: {} shards", s.shard_count());
        Box::new(s)
    } else if let Some(spec) = get("--synthetic") {
        let v: Vec<usize> = spec.split(',').filter_map(|x| x.parse().ok()).collect();
        if v.len() != 4 {
            bail!("--synthetic layers,experts,hidden,inter");
        }
        let seed = get("--seed").and_then(|v| v.parse().ok()).unwrap_or(1);
        Box::new(SyntheticExpertStore::new(v[0], v[1], v[2], v[3], seed))
    } else {
        bail!("usage: moe-repack (--checkpoint DIR | --synthetic L,E,H,I) [--out FILE] [--batch N] [--verify]");
    };
    let sl = store.layout();
    let lay = Int8Layout::new(sl.hidden, sl.inter)?;
    let n = store.num_moe_layers() * store.num_experts();
    println!(
        "{} layers x {} experts (hidden {}, inter {}): FP8 {:.2} GB -> INT8 {:.2} GB, record {} B -> {out}",
        store.num_moe_layers(),
        store.num_experts(),
        sl.hidden,
        sl.inter,
        n as f64 * sl.total as f64 / 1e9,
        n as f64 * lay.record as f64 / 1e9,
        lay.record
    );
    let mut last = std::time::Instant::now();
    let t0 = std::time::Instant::now();
    let rep = moe_cpu::repack_store_to_file(store.as_ref(), &out, batch, |d, n| {
        if last.elapsed().as_secs_f64() > 2.0 || d == n {
            last = std::time::Instant::now();
            let el = t0.elapsed().as_secs_f64();
            print!("\r  {d}/{n} experts  {:.0} MB/s  ", d as f64 * lay.record as f64 / el / 1e6);
            let _ = std::io::stdout().flush();
        }
    })?;
    println!();
    println!(
        "wrote {:.2} GB in {:.1} s; repack error vs FP8 dequant: rel Frobenius {:.5}, worst matrix {:.5}, max |err|/row-block amax {:.5} ({} matrices)",
        rep.bytes_written as f64 / 1e9,
        rep.seconds,
        rep.error.rel_frobenius(),
        rep.error.worst_matrix_rel,
        rep.error.max_err_rel_amax,
        rep.error.matrices
    );
    if args.iter().any(|a| a == "--verify") {
        let f = Int8Experts::open(&out, true)?;
        let mut buf = vec![0u8; lay.record];
        let step = (n / 16).max(1);
        for i in (0..n).step_by(step) {
            let id = ExpertId::new(i / store.num_experts(), i % store.num_experts());
            repack_expert(&store.expert_host(id), &lay, &mut buf);
            if f.record_slice(id) != buf.as_slice() {
                bail!("verify failed at {id:?}");
            }
        }
        println!("verify: OK");
    }
    Ok(())
}
