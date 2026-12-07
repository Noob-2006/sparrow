//! Exact n-gram hashing of `Qwen4MoeTextNGramEmbedding` (transformers `modeling_qwen4_moe.py`).
//!
//! For token position `p` of a sequence (batch 1):
//!   s_k(p) = h[p-k]  if p-k >= 0 and no EOS among h[p-k ..= p-1], else EOS      (k = 0..ngram_size)
//!   (= `_shift_right_ignore_eos`; a token that *is* EOS still sees its predecessors; the token after an EOS
//!    starts a new segment; positions before the sequence start are EOS, as in the eos-filled initial context.)
//!   for order n = 2..=ngram_size, head j (0..heads_per_ngram), global head g = (n-2)*heads_per_ngram + j:
//!     mixed_n = (s_0*m_0) ^ (s_1*m_1) ^ ... ^ (s_{n-1}*m_{n-1})       (int64, wrapping)
//!     row[g]  = remainder(mixed_n, size[g]) + offset[g]
//! Output of the embedding for position p: concat_g table[row[g]] (g = 0..16) -> [16 * 128 = 2048].
use anyhow::{ensure, Result};
use moe_api::TextConfig;

const MASK_GAMMA: u64 = 0x9E3779B97F4A7C15;
const M1: u64 = 0xBF58476D1CE4E5B9;
const M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;
/// Default `seed` of Qwen4MoeTextConfig (the shipped config.json does not override it).
pub const DEFAULT_SEED: u64 = 1234;

pub fn splitmix64(v: u64) -> u64 {
    let mut v = v.wrapping_add(MASK_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(M1);
    v = (v ^ (v >> 27)).wrapping_mul(M2);
    v ^ (v >> 31)
}

/// `_build_layer_multipliers`.
pub fn build_layer_multipliers(unigram_vocab: u64, ngram_size: usize, ple_layer_index: u64, seed: u64) -> Vec<i64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / unigram_vocab.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    // Python ints: seed + PRIME_1*idx is small; `& MASK64` after adding GAMMA*(index+1) == wrapping arithmetic.
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size as u64)
        .map(|i| {
            let v = base_seed.wrapping_add(MASK_GAMMA.wrapping_mul(i + 1));
            (2 * (splitmix64(v) % half_bound) + 1) as i64
        })
        .collect()
}

pub fn is_prime(v: u64) -> bool {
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

pub fn find_nth_prime_after(start: u64, count: u64) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

/// Everything needed to map token history -> table rows. Stored verbatim in the exported file header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHashParams {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub eos: u32,
    /// [ngram_size]
    pub multipliers: Vec<i64>,
    /// [(ngram_size-1)*heads_per_ngram]
    pub head_sizes: Vec<u64>,
    pub head_offsets: Vec<u64>,
    /// Rows of the (padded) table.
    pub padded_rows: u64,
}

impl NgramHashParams {
    /// Derive exactly as `Qwen4MoeTextNGramEmbedding.__init__` does.
    pub fn derive(
        vocab_size: usize,
        ngram_size: usize,
        heads_per_ngram: usize,
        vocab_base: u64,
        divisor: u64,
        eos: u32,
        seed: u64,
        ple_layer_index: u64,
    ) -> Self {
        let n_heads = (ngram_size - 1) * heads_per_ngram;
        let mut head_sizes = Vec::with_capacity(n_heads);
        let mut head_offsets = Vec::with_capacity(n_heads);
        let mut total = 0u64;
        // successive primes: find_nth_prime_after(base-1, g+1) == next prime after the previous one
        let mut prev = vocab_base - 1;
        let first_global = ple_layer_index * n_heads as u64;
        if first_global > 0 {
            prev = find_nth_prime_after(vocab_base - 1, first_global);
        }
        for _ in 0..n_heads {
            let size = find_nth_prime_after(prev, 1);
            prev = size;
            head_sizes.push(size);
            head_offsets.push(total);
            total += size;
        }
        let padded_rows = total.div_ceil(divisor) * divisor;
        Self {
            ngram_size,
            heads_per_ngram,
            eos,
            multipliers: build_layer_multipliers(vocab_size as u64, ngram_size, ple_layer_index, seed),
            head_sizes,
            head_offsets,
            padded_rows,
        }
    }

    /// The real model (ple_layer_index 0 = the only PLE layer; seed = config default 1234).
    pub fn from_text_config(c: &TextConfig) -> Self {
        Self::derive(
            c.vocab_size,
            c.ngram_size,
            c.heads_per_ngram,
            c.ngram_vocab_size_base as u64,
            c.make_ngram_vocab_size_divisible_by as u64,
            c.eos_token_id.unwrap_or(248044),
            DEFAULT_SEED,
            0,
        )
    }

    /// Hard-coded Qwen4-35B-A3B values (identical to `from_text_config` on the shipped config).
    pub fn qwen4_35b() -> Self {
        Self::derive(248320, 3, 8, 10_000_000, 512, 248044, DEFAULT_SEED, 0)
    }

    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.ngram_size >= 2 && self.ngram_size <= 8, "ngram_size {}", self.ngram_size);
        ensure!(self.multipliers.len() == self.ngram_size);
        ensure!(self.head_sizes.len() == self.n_heads() && self.head_offsets.len() == self.n_heads());
        let last = self.n_heads() - 1;
        ensure!(self.head_offsets[last] + self.head_sizes[last] <= self.padded_rows);
        ensure!(self.padded_rows <= u32::MAX as u64, "row ids must fit u32");
        Ok(())
    }

    /// Row ids (n_heads per position, head-major order = the PLE output order) for positions
    /// `pos0..pos0+n` of `history` (which must contain at least pos0+n tokens). Appends to `out`.
    pub fn row_ids(&self, history: &[u32], pos0: usize, n: usize, out: &mut Vec<u32>) {
        assert!(pos0 + n <= history.len(), "history too short");
        let ns = self.ngram_size;
        let hp = self.heads_per_ngram;
        out.reserve(n * self.n_heads());
        let mut s = [0i64; 8];
        for p in pos0..pos0 + n {
            // shifted tokens with EOS segment reset
            s[0] = history[p] as i64;
            let mut broken = false;
            for k in 1..ns {
                // valid iff p-k >= 0 and no EOS in h[p-k ..= p-1]; once invalid, all larger k are invalid too
                if !broken && p >= k && history[p - k] != self.eos {
                    s[k] = history[p - k] as i64;
                } else {
                    broken = true;
                    s[k] = self.eos as i64;
                }
            }
            let mut mixed = s[0].wrapping_mul(self.multipliers[0]);
            for order in 2..=ns {
                mixed ^= s[order - 1].wrapping_mul(self.multipliers[order - 1]);
                let g0 = (order - 2) * hp;
                for g in g0..g0 + hp {
                    let r = mixed.rem_euclid(self.head_sizes[g] as i64) as u64 + self.head_offsets[g];
                    out.push(r as u32);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoint_constants() {
        let p = NgramHashParams::qwen4_35b();
        assert_eq!(p.multipliers, vec![23703573157769, 20109073645365, 8052911324071]);
        assert_eq!(p.head_sizes[0], 10000019);
        assert_eq!(p.head_offsets[15], 150002747);
        assert_eq!(p.head_sizes[15], 10000339);
        assert_eq!(p.padded_rows, 128 * 1250028);
        p.validate().unwrap();
    }
}
