//! Checkpoint n-gram table (128 safetensors parts) -> one row-addressable NVMe file. Streams with a fixed
//! 16 MiB buffer (RAM use is independent of table size).
use crate::format::{TableHeader, DATA_OFFSET};
use crate::hash::NgramHashParams;
use crate::safetensors::{read_tensor_bytes, TensorLoc};
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const SHARD_MARK: &str = "ple_embedding.ngram_embedding.shard_";

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub out: PathBuf,
    /// Hash parameters (derived from config). Cross-checked against the checkpoint's I64 buffers when present.
    pub hash: NgramHashParams,
    /// Export only the first `max_parts` parts (partial file for testing; header marks n_rows_stored).
    pub max_parts: Option<usize>,
    pub chunk_bytes: usize,
    pub verbose: bool,
}

#[derive(Debug, Clone)]
pub struct NgramTensors {
    /// parts in numeric order (shard_0, shard_1, ...)
    pub parts: Vec<Option<TensorLoc>>,
    pub scale: Option<TensorLoc>,
    pub layer_multipliers: Option<TensorLoc>,
    pub head_offsets: Option<TensorLoc>,
    pub head_sizes: Option<TensorLoc>,
    pub prefix: String,
}

/// Locate the table tensors in a checkpoint tensor map (names discovered by suffix; the module lives at
/// `model.language_model.layers.1.ple.` because `ple_layer_ids` is 1-based: `layer_idx + 1 in ple_layer_ids`).
pub fn find_tensors(all: &BTreeMap<String, TensorLoc>, n_parts_expected: usize) -> Result<NgramTensors> {
    let mut parts: Vec<Option<TensorLoc>> = vec![None; n_parts_expected];
    let mut prefix = None;
    for (k, t) in all {
        if let Some(i) = k.find(SHARD_MARK) {
            let rest = &k[i + SHARD_MARK.len()..];
            let Some(num) = rest.strip_suffix(".weight") else { continue };
            let idx: usize = num.parse().with_context(|| format!("bad shard name {k}"))?;
            ensure!(idx < n_parts_expected, "shard index {idx} >= split_ngram_parts {n_parts_expected}");
            let p = k[..i].to_string();
            if let Some(q) = &prefix {
                ensure!(*q == p, "two different n-gram tables: {q} vs {p} (multiple PLE layers unsupported)");
            }
            prefix = Some(p);
            parts[idx] = Some(t.clone());
        }
    }
    let prefix = prefix.context("no ngram_embedding.shard_* tensors found")?;
    let g = |s: &str| all.get(&format!("{prefix}{s}")).cloned();
    Ok(NgramTensors {
        parts,
        scale: g("ple_embedding.ngram_embedding.weight_scale"),
        layer_multipliers: g("ple_embedding.layer_multipliers"),
        head_offsets: g("ple_embedding.ngram_heads_offsets"),
        head_sizes: g("ple_embedding.ngram_heads_vocab_sizes"),
        prefix,
    })
}

fn read_i64s(t: &TensorLoc) -> Result<Vec<i64>> {
    ensure!(t.dtype == "I64");
    Ok(read_tensor_bytes(t)?.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Cross-check derived hash parameters with the checkpoint buffers that are available. Returns the list of checks done.
pub fn crosscheck_hash(t: &NgramTensors, h: &NgramHashParams) -> Result<Vec<&'static str>> {
    let mut done = vec![];
    if let Some(m) = &t.layer_multipliers {
        ensure!(read_i64s(m)? == h.multipliers, "layer_multipliers mismatch: checkpoint vs derived");
        done.push("layer_multipliers");
    }
    if let Some(o) = &t.head_offsets {
        let v: Vec<u64> = read_i64s(o)?.into_iter().map(|x| x as u64).collect();
        ensure!(v == h.head_offsets, "ngram_heads_offsets mismatch");
        done.push("ngram_heads_offsets");
    }
    if let Some(s) = &t.head_sizes {
        let v: Vec<u64> = read_i64s(s)?.into_iter().map(|x| x as u64).collect();
        ensure!(v == h.head_sizes, "ngram_heads_vocab_sizes mismatch");
        done.push("ngram_heads_vocab_sizes");
    }
    Ok(done)
}

pub fn read_scale(t: &TensorLoc) -> Result<(f32, u16)> {
    let b = read_tensor_bytes(t)?;
    match t.dtype.as_str() {
        "BF16" => {
            let bits = u16::from_le_bytes([b[0], b[1]]);
            Ok((half::bf16::from_bits(bits).to_f32(), bits))
        }
        "F32" => {
            let v = f32::from_le_bytes(b[0..4].try_into().unwrap());
            Ok((v, half::bf16::from_f32(v).to_bits()))
        }
        d => bail!("unsupported weight_scale dtype {d}"),
    }
}

/// Export. Returns the header written.
pub fn export_table(t: &NgramTensors, opt: &ExportOptions) -> Result<TableHeader> {
    let h = &opt.hash;
    h.validate()?;
    let checks = crosscheck_hash(t, h)?;
    if opt.verbose {
        eprintln!("table prefix: {}  hash cross-checked against checkpoint: {:?}", t.prefix, checks);
    }
    let n_parts = t.parts.len();
    let first = t.parts.iter().flatten().next().context("no parts")?;
    ensure!(first.dtype == "F8_E4M3", "table dtype {} (expected F8_E4M3)", first.dtype);
    ensure!(first.shape.len() == 2, "table part must be 2-D");
    let (rows_per_part, row_elems) = (first.shape[0] as u64, first.shape[1] as u64);
    ensure!(rows_per_part * n_parts as u64 == h.padded_rows, "parts*rows {} != padded vocab {}", rows_per_part * n_parts as u64, h.padded_rows);
    let row_bytes = row_elems; // fp8
    ensure!(4096 % row_bytes == 0, "row bytes {row_bytes} must divide 4096");
    let (scale, scale_bits) = match &t.scale {
        Some(s) => read_scale(s)?,
        None => bail!("ngram_embedding.weight_scale not found (is its shard downloaded?)"),
    };
    let use_parts = opt.max_parts.unwrap_or(n_parts).min(n_parts);
    for (i, p) in t.parts.iter().take(use_parts).enumerate() {
        let p = p.as_ref().with_context(|| format!("part shard_{i} missing (not downloaded?)"))?;
        ensure!(p.dtype == "F8_E4M3" && p.shape == first.shape, "shard_{i}: unexpected {} {:?}", p.dtype, p.shape);
        ensure!(p.len == rows_per_part * row_bytes);
    }
    let mut hdr = TableHeader {
        row_bytes: row_bytes as u32,
        row_elems: row_elems as u32,
        n_rows: h.padded_rows,
        n_rows_stored: rows_per_part * use_parts as u64,
        scale,
        scale_bf16_bits: scale_bits,
        parts: n_parts as u32,
        rows_per_part,
        complete: 0,
        hash: h.clone(),
    };
    let mut out = File::create(&opt.out).with_context(|| format!("create {}", opt.out.display()))?;
    out.set_len(hdr.file_len().next_multiple_of(4096))?; // preallocate; 4 KiB multiple so unbuffered reads never hit EOF mid-unit
    out.write_all(&hdr.encode())?;
    let mut buf = vec![0u8; opt.chunk_bytes.max(1 << 20)];
    let t0 = std::time::Instant::now();
    let mut done_bytes = 0u64;
    for (i, p) in t.parts.iter().take(use_parts).enumerate() {
        let p = p.as_ref().unwrap();
        let mut f = File::open(&p.file)?;
        f.seek(SeekFrom::Start(p.offset))?;
        out.seek(SeekFrom::Start(DATA_OFFSET + i as u64 * rows_per_part * row_bytes))?;
        let mut left = p.len;
        while left > 0 {
            let n = (left as usize).min(buf.len());
            f.read_exact(&mut buf[..n])?;
            out.write_all(&buf[..n])?;
            left -= n as u64;
            done_bytes += n as u64;
        }
        if opt.verbose {
            let s = t0.elapsed().as_secs_f64();
            eprintln!("part {i:3}/{use_parts}  {:.2} GB  {:.0} MB/s", done_bytes as f64 / 1e9, done_bytes as f64 / 1e6 / s);
        }
    }
    out.sync_all()?;
    hdr.complete = 1;
    out.seek(SeekFrom::Start(0))?;
    out.write_all(&hdr.encode())?;
    out.sync_all()?;
    Ok(hdr)
}

/// Convenience: export from a checkpoint directory (+ its config.json).
pub fn export_from_dir(model_dir: &Path, opt: &ExportOptions, n_parts: usize) -> Result<TableHeader> {
    let all = crate::safetensors::scan_dir(model_dir)?;
    let t = find_tensors(&all, n_parts)?;
    export_table(&t, opt)
}
