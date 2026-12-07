//! Synthetic checkpoints for tests and benchmarks (same tensor names/dtypes as the real model, scaled sizes).
use crate::hash::NgramHashParams;
use crate::safetensors::write_file;
use anyhow::Result;
use std::path::Path;

pub const PREFIX: &str = "model.language_model.layers.1.ple.";

/// xorshift64* RNG (deterministic, dependency-free).
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    pub fn fill_fp8(&mut self, buf: &mut [u8]) {
        for c in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            for (d, s) in c.iter_mut().zip(v) {
                // avoid the two NaN encodings so comparisons are numeric
                *d = if s & 0x7F == 0x7F { s & 0xFE } else { s };
            }
        }
    }
}

/// Small hashing config: `vocab_base` ~ rows per head.
pub fn small_params(vocab_size: usize, vocab_base: u64, eos: u32) -> NgramHashParams {
    NgramHashParams::derive(vocab_size, 3, 8, vocab_base, 512, eos, crate::hash::DEFAULT_SEED, 0)
}

/// Write a synthetic checkpoint into `dir` (parts spread over `n_files` files, scale + I64 buffers in the last one).
/// Returns the full FP8 table (row-major) — keep the table small when calling this.
pub fn write_checkpoint(
    dir: &Path,
    p: &NgramHashParams,
    parts: usize,
    row_elems: usize,
    scale_bf16: u16,
    n_files: usize,
    seed: u64,
) -> Result<Vec<u8>> {
    std::fs::create_dir_all(dir)?;
    assert_eq!(p.padded_rows % parts as u64, 0);
    let rpp = (p.padded_rows / parts as u64) as usize;
    let mut rng = Rng(seed | 1);
    let mut table = vec![0u8; p.padded_rows as usize * row_elems];
    rng.fill_fp8(&mut table);
    let per_file = parts.div_ceil(n_files);
    for f in 0..n_files {
        let mut ts: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![];
        for k in f * per_file..((f + 1) * per_file).min(parts) {
            let b = table[k * rpp * row_elems..(k + 1) * rpp * row_elems].to_vec();
            ts.push((format!("{PREFIX}ple_embedding.ngram_embedding.shard_{k}.weight"), "F8_E4M3", vec![rpp, row_elems], b));
        }
        if f == n_files - 1 {
            ts.push((format!("{PREFIX}ple_embedding.ngram_embedding.weight_scale"), "BF16", vec![1], scale_bf16.to_le_bytes().to_vec()));
            let i64s = |v: Vec<i64>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            ts.push((format!("{PREFIX}ple_embedding.layer_multipliers"), "I64", vec![3], i64s(p.multipliers.clone())));
            ts.push((format!("{PREFIX}ple_embedding.ngram_heads_offsets"), "I64", vec![p.n_heads()], i64s(p.head_offsets.iter().map(|&x| x as i64).collect())));
            ts.push((format!("{PREFIX}ple_embedding.ngram_heads_vocab_sizes"), "I64", vec![p.n_heads()], i64s(p.head_sizes.iter().map(|&x| x as i64).collect())));
        }
        write_file(&dir.join(format!("model-{:05}-of-{:05}.safetensors", f + 1, n_files)), &ts)?;
    }
    Ok(table)
}

/// Directory for test files on the NVMe tier.
pub fn fast_dir() -> std::path::PathBuf {
    std::env::var("MOE_FAST_DIR").map(Into::into).unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../fast").into())
}
