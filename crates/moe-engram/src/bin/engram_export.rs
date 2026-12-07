//! engram-export: checkpoint n-gram table -> NVMe table file.
//!
//!   engram-export --model-dir D:\models\Qwen4-35B-A3B-FP8 --out C:\dev\moe-engine\fast\ngram.engram
//!                 [--max-parts N] [--verify-samples K]
//!
//! Streams with a 16 MiB buffer. Hash parameters are derived from config.json and cross-checked against the
//! checkpoint's layer_multipliers / ngram_heads_* buffers when those shards are present.
use anyhow::{bail, Context, Result};
use moe_engram::export::{export_table, find_tensors, ExportOptions};
use moe_engram::synth::Rng;
use moe_engram::NgramHashParams;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut model_dir: Option<PathBuf> = std::env::var("MOE_MODEL_DIR").ok().map(Into::into);
    let mut out: Option<PathBuf> = None;
    let mut max_parts = None;
    let mut verify = 2000usize;
    let mut a = std::env::args().skip(1);
    while let Some(k) = a.next() {
        match k.as_str() {
            "--model-dir" => model_dir = Some(a.next().context("value")?.into()),
            "--out" => out = Some(a.next().context("value")?.into()),
            "--max-parts" => max_parts = Some(a.next().context("value")?.parse()?),
            "--verify-samples" => verify = a.next().context("value")?.parse()?,
            _ => bail!("unknown arg {k}\nusage: engram-export --model-dir DIR --out FILE [--max-parts N] [--verify-samples K]"),
        }
    }
    let model_dir = model_dir.context("--model-dir")?;
    let out = out.unwrap_or_else(|| moe_engram::synth::fast_dir().join("ngram.engram"));
    if out.to_string_lossy().to_ascii_uppercase().starts_with("D:") {
        bail!("D: is a USB disk and must not be used as a runtime tier");
    }
    let cfg = moe_api::ModelConfig::load(model_dir.join("config.json"))?;
    let hash = NgramHashParams::from_text_config(&cfg.text_config);
    let parts = cfg.text_config.split_ngram_parts;
    let all = moe_engram::safetensors::scan_dir(&model_dir)?;
    let t = find_tensors(&all, parts)?;
    let present = t.parts.iter().filter(|p| p.is_some()).count();
    eprintln!("found {present}/{parts} table parts; padded rows {}", hash.padded_rows);
    let t0 = std::time::Instant::now();
    let hdr = export_table(&t, &ExportOptions { out: out.clone(), hash, max_parts, chunk_bytes: 16 << 20, verbose: true })?;
    eprintln!(
        "wrote {} ({} of {} rows, scale {} = bf16 {:#06x}) in {:.1} s",
        out.display(),
        hdr.n_rows_stored,
        hdr.n_rows,
        hdr.scale,
        hdr.scale_bf16_bits,
        t0.elapsed().as_secs_f64()
    );
    // verify random rows against the source shards
    let mut rng = Rng(0x5eed);
    let mut fo = File::open(&out)?;
    let rb = hdr.row_bytes as u64;
    let (mut a, mut b) = (vec![0u8; rb as usize], vec![0u8; rb as usize]);
    for _ in 0..verify {
        let r = rng.below(hdr.n_rows_stored);
        let (part, local) = (r / hdr.rows_per_part, r % hdr.rows_per_part);
        let src = t.parts[part as usize].as_ref().unwrap();
        let mut fs = File::open(&src.file)?;
        fs.seek(SeekFrom::Start(src.offset + local * rb))?;
        fs.read_exact(&mut a)?;
        fo.seek(SeekFrom::Start(hdr.row_offset(r)))?;
        fo.read_exact(&mut b)?;
        if a != b {
            bail!("verify failed at row {r}");
        }
    }
    eprintln!("verified {verify} random rows byte-exact against the checkpoint");
    Ok(())
}
