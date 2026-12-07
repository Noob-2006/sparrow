//! moe-pack: one-time packer, checkpoint routed experts (FP8 + scale_inv) -> experts_fp8.bin on NVMe.
//!
//! usage: moe-pack [--model DIR] [--out FILE] [--verify N]   (verify only if FILE exists and --verify given)
use anyhow::{Result, anyhow, ensure};
use moe_api::{ExpertId, ExpertStore, WeightSource};
use moe_core::{CheckpointExpertStore, SafeTensorsDir};
use moe_engine::store::{PinnedExpertStore, pack_to_file, read_header};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<()> {
    let mut model = std::env::var("MOE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8").into());
    let mut out = PathBuf::from(moe_engine::default_expert_pack());
    let mut verify = 0usize;
    let mut verify_only = false;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" => model = it.next().ok_or_else(|| anyhow!("--model DIR"))?,
            "--out" => out = it.next().ok_or_else(|| anyhow!("--out FILE"))?.into(),
            "--verify" => verify = it.next().ok_or_else(|| anyhow!("--verify N"))?.parse()?,
            "--verify-only" => verify_only = true,
            _ => anyhow::bail!("usage: moe-pack [--model DIR] [--out FILE] [--verify N] [--verify-only]"),
        }
    }
    ensure!(!out.to_string_lossy().to_ascii_uppercase().starts_with("D:"), "D: is USB; put the pack on the NVMe (C:)");
    let st = Arc::new(SafeTensorsDir::open(&model)?);
    let ws: Arc<dyn WeightSource> = st;
    let src = CheckpointExpertStore::new(ws)?;
    eprintln!("[moe-pack] {} layers x {} experts, record {} B", src.num_moe_layers(), src.num_experts(), src.layout().total);
    if !verify_only {
        let t0 = Instant::now();
        let h = pack_to_file(&src, &out, true)?;
        eprintln!("[moe-pack] wrote {} ({:.2} GB) in {:.1}s", out.display(), h.file_len() as f64 / 1e9, t0.elapsed().as_secs_f64());
    }
    if verify > 0 {
        let h = read_header(&out)?;
        ensure!(h.complete == 1, "pack incomplete");
        let p = PinnedExpertStore::open(&out, false)?;
        eprintln!("[moe-pack] loaded pack in {:.1}s ({:.2} GB/s)", p.load_seconds, p.bytes() as f64 / 1e9 / p.load_seconds);
        let n = h.n_records();
        let mut a = vec![0u8; src.layout().total];
        let mut x = 0x9E3779B97F4A7C15u64;
        for k in 0..verify {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let i = if k == 0 { n - 1 } else { (x as usize) % n };
            let id = ExpertId::new(i / h.n_experts as usize, i % h.n_experts as usize);
            src.pack_expert(id, &mut a);
            let b = unsafe { std::slice::from_raw_parts(p.host_record(id), a.len()) };
            ensure!(a == b, "expert {id:?} differs");
        }
        eprintln!("[moe-pack] verified {verify} random experts byte-exact (incl. the last MTP expert)");
    }
    Ok(())
}
