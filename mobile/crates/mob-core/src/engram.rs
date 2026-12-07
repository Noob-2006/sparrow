//! Engram (per-layer n-gram embedding table) read from flash with a small RAM row cache.
//! Table: `per_layer_token_embd.weight` [dim=128, rows≈160M] (Q8_0 in UD-Q6_K, IQ4_NL in UD-IQ3_S), 2nd GGUF split.
use crate::flash::Flash;
use crate::mem::{MemAccount, MemCat};
use crate::trace::Trace;
use mob_gguf::{GgufModel, QType, TensorInfo};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Exact n-gram hashing of HF `Qwen4MoeTextNGramEmbedding` (ids of the 16 rows for one token).
#[derive(Clone)]
pub struct NgramHasher {
    pub mults: Vec<i64>,
    pub offsets: Vec<i64>,
    pub sizes: Vec<i64>,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub eos: u32,
}

impl NgramHasher {
    /// `hist` = previous ngram-1 tokens (oldest first), `t` = current token.
    /// Returns rows for n = 2..=ngram, heads_per_ngram each.
    pub fn rows(&self, hist: &[u32], t: u32) -> Vec<u64> {
        // window = hist ++ [t]; shifted_s at the last position, with EOS segment rule.
        let mut win: Vec<u32> = hist.to_vec();
        win.push(t);
        let p = win.len() - 1;
        // previous EOS strictly before p
        let mut prev_eos: isize = -1;
        for (i, &v) in win.iter().enumerate().take(p) {
            if v == self.eos {
                prev_eos = i as isize;
            }
        }
        let seg_start = (prev_eos + 1) as usize;
        let shifted = |s: usize| -> i64 {
            if s == 0 {
                return win[p] as i64;
            }
            let valid = p >= s && (p - seg_start) >= s;
            if valid { win[p - s] as i64 } else { self.eos as i64 }
        };
        let mut out = Vec::with_capacity((self.ngram - 1) * self.heads_per_ngram);
        for n in 2..=self.ngram {
            let mut m = shifted(0).wrapping_mul(self.mults[0]);
            for q in 1..n {
                m ^= shifted(q).wrapping_mul(self.mults[q]);
            }
            let st = (n - 2) * self.heads_per_ngram;
            for j in st..st + self.heads_per_ngram {
                out.push((m.rem_euclid(self.sizes[j]) + self.offsets[j]) as u64);
            }
        }
        out
    }
}

pub struct EngramStore {
    model: Arc<GgufModel>,
    t: TensorInfo,
    pub dim: usize,
    row_bytes: usize,
    use_mmap: bool,
    cache: Mutex<(HashMap<u64, (Vec<f32>, u64)>, u64)>,
    cap_rows: usize,
    pub flash: Arc<Flash>,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    mem: Arc<MemAccount>,
}

impl EngramStore {
    pub fn new(model: Arc<GgufModel>, name: &str, cache_bytes: u64, use_mmap: bool, flash: Arc<Flash>, mem: Arc<MemAccount>) -> Option<EngramStore> {
        let t = model.tensor(name)?.clone();
        let dim = t.dims[0] as usize;
        let row_bytes = t.qtype.row_bytes(dim);
        let cap_rows = (cache_bytes as usize / (dim * 4 + 48)).max(64);
        Some(EngramStore {
            model,
            t,
            dim,
            row_bytes,
            use_mmap,
            cache: Mutex::new((HashMap::new(), 0)),
            cap_rows,
            flash,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            mem,
        })
    }
    pub fn qtype(&self) -> QType {
        self.t.qtype
    }
    pub fn n_rows(&self) -> u64 {
        self.t.dims[1]
    }

    fn fetch_raw(&self, row: u64, buf: &mut [u8]) {
        if self.use_mmap {
            let all = self.model.tensor_bytes(&self.t);
            let o = row as usize * self.row_bytes;
            buf.copy_from_slice(&all[o..o + self.row_bytes]);
        } else {
            let f = &self.model.files[self.t.file].file;
            self.flash.read_at(f, self.t.offset + row * self.row_bytes as u64, buf).expect("engram read");
        }
    }

    /// Dequantized rows concatenated into `out` (rows.len() * dim). Returns per-row hit flags.
    pub fn gather(&self, rows: &[u64], out: &mut [f32], trace: Option<(&Trace, usize)>) -> Vec<bool> {
        let mut hits = vec![false; rows.len()];
        let mut missing = Vec::new();
        {
            let mut g = self.cache.lock();
            g.1 += 1;
            let tick = g.1;
            for (i, &r) in rows.iter().enumerate() {
                if let Some((v, t)) = g.0.get_mut(&r) {
                    out[i * self.dim..(i + 1) * self.dim].copy_from_slice(v);
                    *t = tick;
                    hits[i] = true;
                } else {
                    missing.push(i);
                }
            }
        }
        self.hits.fetch_add((rows.len() - missing.len()) as u64, Ordering::Relaxed);
        self.misses.fetch_add(missing.len() as u64, Ordering::Relaxed);
        if !missing.is_empty() {
            // concurrent reads (queue depth = #missing rows, up to 16)
            let mut raws: Vec<Vec<u8>> = vec![vec![0u8; self.row_bytes]; missing.len()];
            if self.use_mmap || missing.len() == 1 {
                for (k, &i) in missing.iter().enumerate() {
                    self.fetch_raw(rows[i], &mut raws[k]);
                }
            } else {
                std::thread::scope(|s| {
                    for (k, buf) in raws.iter_mut().enumerate() {
                        let r = rows[missing[k]];
                        s.spawn(move || self.fetch_raw(r, buf));
                    }
                });
            }
            let mut g = self.cache.lock();
            let tick = g.1;
            for (k, &i) in missing.iter().enumerate() {
                let o = &mut out[i * self.dim..(i + 1) * self.dim];
                mob_gguf::quants::dequant_row(self.t.qtype, &raws[k], o);
                if g.0.len() >= self.cap_rows {
                    // evict the least recently used ~1/8 of the cache
                    let mut v: Vec<(u64, u64)> = g.0.iter().map(|(k, (_, t))| (*k, *t)).collect();
                    v.sort_by_key(|x| x.1);
                    let n = (self.cap_rows / 8).max(1);
                    for (k, _) in v.into_iter().take(n) {
                        g.0.remove(&k);
                    }
                    self.mem.add(MemCat::Engram, -((n * self.dim * 4) as i64));
                }
                g.0.insert(rows[i], (o.to_vec(), tick));
                self.mem.add(MemCat::Engram, (self.dim * 4) as i64);
            }
        }
        if let Some((t, tok)) = trace {
            let v: Vec<(u64, bool)> = rows.iter().copied().zip(hits.iter().copied()).collect();
            t.engram(tok, &v);
        }
        hits
    }

    pub fn summary(&self) -> String {
        let h = self.hits.load(Ordering::Relaxed);
        let m = self.misses.load(Ordering::Relaxed);
        format!("engram: rows hit={h} miss={m} hit_rate={:.3} table={} {}", h as f64 / (h + m).max(1) as f64, self.t.qtype, if self.use_mmap { "mmap" } else { "flash" })
    }
}
