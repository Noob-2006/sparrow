//! Per-layer n-gram embedding (PLE) hashing, exactly as `Qwen4MoeTextNGramEmbedding`, and a naive
//! mmap-backed `NgramStore` that reads the FP8 table shards straight from the checkpoint.
//!
//! Row ids for token position p (absolute, virtual EOS before position 0):
//!   tok(p, s) = EOS if p-s < 0 or an EOS occurs in history[p-s .. p-1], else history[p-s]   (s = 0..ngram_size-1)
//!   for order n in 2..=ngram_size:  mixed = XOR_{s<n} tok(p,s) * mult[s]   (int64, never overflows)
//!   for head j of that order:       row = mixed % vocab[j] + offset[j]
//! Output vector = concat over heads (order 2 heads first) of table[row] (head_dim each).
use crate::fp8;
use crate::st::Prefixes;
use anyhow::{Result, anyhow, bail};
use moe_api::{DType, NgramRows, NgramStore, Pending, TextConfig, WeightSource};
use std::sync::Arc;

const MASK64: u128 = (1u128 << 64) - 1;
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn splitmix64(v: u64) -> u64 {
    let mut v = v.wrapping_add(GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(M1);
    v = (v ^ (v >> 27)).wrapping_mul(M2);
    v ^ (v >> 31)
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: u64) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

#[derive(Debug, Clone)]
pub struct NgramHasher {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub eos: u32,
    pub multipliers: Vec<i64>,
    pub vocab_sizes: Vec<i64>,
    pub offsets: Vec<i64>,
    pub total_vocab: i64,
    pub padded_vocab: i64,
}

impl NgramHasher {
    /// `ple_layer_index` = position of this layer in `ple_layer_ids` (0 for the single PLE layer).
    pub fn new(cfg: &TextConfig, ple_layer_index: usize, seed: u64) -> Result<Self> {
        let ngram_size = cfg.ngram_size;
        let hpn = cfg.heads_per_ngram;
        let n_heads = (ngram_size - 1) * hpn;
        let eos = cfg.eos_token_id.ok_or_else(|| anyhow!("PLE needs eos_token_id"))?;
        let mut vocab_sizes = Vec::new();
        let mut offsets = Vec::new();
        let mut total: i64 = 0;
        for h in 0..n_heads {
            let g = (ple_layer_index * n_heads + h) as u64;
            let size = nth_prime_after(cfg.ngram_vocab_size_base as u64 - 1, g + 1) as i64;
            vocab_sizes.push(size);
            offsets.push(total);
            total += size;
        }
        let div = cfg.make_ngram_vocab_size_divisible_by as i64;
        let padded = (total + div - 1) / div * div;
        // multipliers
        let max_long: u64 = (1u64 << 63) - 1;
        let mult_max = max_long / (cfg.vocab_size.max(1) as u64);
        let half = (mult_max / 2).max(1);
        let base_seed = seed + PRIME_1 * ple_layer_index as u64;
        let mut multipliers = Vec::new();
        for i in 0..ngram_size {
            let v = ((base_seed as u128 + GAMMA as u128 * (i as u128 + 1)) & MASK64) as u64;
            multipliers.push((2 * (splitmix64(v) % half) + 1) as i64);
        }
        Ok(Self {
            ngram_size,
            heads_per_ngram: hpn,
            n_heads,
            head_dim: cfg.ple_embed_dim / n_heads,
            eos,
            multipliers,
            vocab_sizes,
            offsets,
            total_vocab: total,
            padded_vocab: padded,
        })
    }

    /// Override hash parameters with the buffers stored in the checkpoint (if present).
    pub fn with_checkpoint(mut self, ws: &dyn WeightSource, emb_prefix: &str) -> Result<Self> {
        let read_i64 = |n: &str| -> Option<Vec<i64>> {
            let t = ws.tensor(&format!("{emb_prefix}{n}"))?;
            if t.dtype != DType::I64 {
                return None;
            }
            Some(t.bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
        };
        if let Some(m) = read_i64("layer_multipliers") {
            if m != self.multipliers {
                bail!("checkpoint layer_multipliers {m:?} != computed {:?}", self.multipliers);
            }
        }
        if let Some(v) = read_i64("ngram_heads_vocab_sizes") {
            self.vocab_sizes = v;
        }
        if let Some(o) = read_i64("ngram_heads_offsets") {
            self.offsets = o;
        }
        Ok(self)
    }

    fn tok(&self, hist: &[u32], p: usize, s: usize) -> i64 {
        if s > p {
            return self.eos as i64;
        }
        for q in (p - s)..p {
            if hist[q] == self.eos {
                return self.eos as i64;
            }
        }
        hist[p - s] as i64
    }

    /// Table rows (n_heads of them) for position `p` of `hist`.
    pub fn rows(&self, hist: &[u32], p: usize, out: &mut Vec<i64>) {
        let toks: Vec<i64> = (0..self.ngram_size).map(|s| self.tok(hist, p, s)).collect();
        for n in 2..=self.ngram_size {
            let mut mixed = toks[0].wrapping_mul(self.multipliers[0]);
            for (s, t) in toks.iter().enumerate().take(n).skip(1) {
                mixed ^= t.wrapping_mul(self.multipliers[s]);
            }
            let start = (n - 2) * self.heads_per_ngram;
            for j in start..start + self.heads_per_ngram {
                out.push(mixed.rem_euclid(self.vocab_sizes[j]) + self.offsets[j]);
            }
        }
    }
}

struct Ready(NgramRows);
impl Pending<NgramRows> for Ready {
    fn is_ready(&self) -> bool {
        true
    }
    fn wait(self: Box<Self>) -> Result<NgramRows> {
        Ok(self.0)
    }
}

/// Naive `NgramStore`: synchronous row gathers from the mmap'd checkpoint shards.
pub struct MmapNgramStore {
    _ws: Arc<dyn WeightSource>,
    pub hasher: NgramHasher,
    shards: Vec<(*const u8, usize)>, // (ptr, rows)
    rows_per_shard: usize,
    dtype: DType,
    scale: f32,
}
unsafe impl Send for MmapNgramStore {}
unsafe impl Sync for MmapNgramStore {}

impl MmapNgramStore {
    /// `layer` = 0-based decoder layer that owns the PLE module (ple_layer_ids are 1-based).
    pub fn new(ws: Arc<dyn WeightSource>, layer: usize, seed: u64) -> Result<Self> {
        let cfg = ws.config().clone();
        let pre = Prefixes::detect(ws.as_ref())?;
        let ple_index = cfg.ple_layer_ids.iter().position(|&x| x == layer + 1).ok_or_else(|| anyhow!("layer {layer} has no PLE"))?;
        let ep = format!("{}ple.ple_embedding.", pre.layer(layer, cfg.num_hidden_layers));
        let hasher = NgramHasher::new(&cfg, ple_index, seed)?.with_checkpoint(ws.as_ref(), &ep)?;
        let mut shards = Vec::new();
        let mut dtype = DType::F8E4M3;
        let mut rows_per_shard = 0;
        // sharded (`ngram_embedding.shard_{i}.weight`) or single (`ngram_embedding.weight`)
        let mut i = 0;
        loop {
            let n = format!("{ep}ngram_embedding.shard_{i}.weight");
            let Some(t) = ws.tensor(&n) else { break };
            if i == 0 {
                rows_per_shard = t.shape[0];
                dtype = t.dtype;
            }
            if t.shape[0] != rows_per_shard || t.shape[1] != hasher.head_dim {
                bail!("{n}: unexpected shape {:?}", t.shape);
            }
            shards.push((t.bytes.as_ptr(), t.shape[0]));
            i += 1;
        }
        if shards.is_empty() {
            let n = format!("{ep}ngram_embedding.weight");
            let t = ws.tensor(&n).ok_or_else(|| anyhow!("no n-gram table ({n})"))?;
            rows_per_shard = t.shape[0];
            dtype = t.dtype;
            shards.push((t.bytes.as_ptr(), t.shape[0]));
        }
        if !matches!(dtype, DType::F8E4M3 | DType::BF16 | DType::F32) {
            bail!("n-gram table dtype {dtype:?} unsupported");
        }
        let total_rows: usize = shards.iter().map(|s| s.1).sum();
        if (total_rows as i64) < hasher.total_vocab {
            bail!("n-gram table has {total_rows} rows < hashed vocab {}", hasher.total_vocab);
        }
        let scale = match ws.tensor(&format!("{ep}ngram_embedding.weight_scale")) {
            Some(_) => crate::gpu::host_f32(ws.as_ref(), &format!("{ep}ngram_embedding.weight_scale"))?[0],
            None => 1.0,
        };
        Ok(Self { _ws: ws, hasher, shards, rows_per_shard, dtype, scale })
    }

    fn row_into(&self, row: i64, out: &mut [half::bf16]) {
        let row = row as usize;
        let (ptr, _) = self.shards[row / self.rows_per_shard];
        let r = row % self.rows_per_shard;
        let d = self.hasher.head_dim;
        unsafe {
            match self.dtype {
                DType::F8E4M3 => {
                    let src = std::slice::from_raw_parts(ptr.add(r * d), d);
                    for (o, &b) in out.iter_mut().zip(src) {
                        *o = half::bf16::from_f32(fp8::fp8_to_f32(b) * self.scale);
                    }
                }
                DType::BF16 => {
                    let src = std::slice::from_raw_parts(ptr.add(r * d * 2) as *const half::bf16, d);
                    for (o, &b) in out.iter_mut().zip(src) {
                        *o = half::bf16::from_f32(b.to_f32() * self.scale);
                    }
                }
                _ => {
                    let src = std::slice::from_raw_parts(ptr.add(r * d * 4) as *const f32, d);
                    for (o, &b) in out.iter_mut().zip(src) {
                        *o = half::bf16::from_f32(b * self.scale);
                    }
                }
            }
        }
    }

    pub fn gather(&self, history: &[u32], pos0: usize, n_new: usize) -> NgramRows {
        let dim = self.embed_dim();
        let d = self.hasher.head_dim;
        let mut data = vec![half::bf16::ZERO; n_new * dim];
        let mut rows = Vec::with_capacity(self.hasher.n_heads);
        for i in 0..n_new {
            rows.clear();
            self.hasher.rows(history, pos0 + i, &mut rows);
            for (h, &r) in rows.iter().enumerate() {
                self.row_into(r, &mut data[i * dim + h * d..i * dim + (h + 1) * d]);
            }
        }
        NgramRows { n_tokens: n_new, data }
    }
}

impl NgramStore for MmapNgramStore {
    fn embed_dim(&self) -> usize {
        self.hasher.n_heads * self.hasher.head_dim
    }
    fn fetch(&self, history: &[u32], pos0: usize, n_new: usize) -> Box<dyn Pending<NgramRows>> {
        Box::new(Ready(self.gather(history, pos0, n_new)))
    }
}
