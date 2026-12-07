//! Synthetic quantized tensors with valid scale fields (random payload bits, sane fp16 scales), for kernel tests
//! and benchmarks when the real GGUF is not at hand.
use half::{bf16, f16};
use mob_core::quant::QType;

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// uniform in [-1, 1)
    pub fn f32(&mut self) -> f32 {
        ((self.u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    pub fn fill(&mut self, b: &mut [u8]) {
        for c in b.chunks_mut(8) {
            let v = self.u64().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
}

fn put_f16(b: &mut [u8], off: usize, v: f32) {
    b[off..off + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
}

/// Random `[rows, cols]` weight of type `qt` in GGUF byte layout.
pub fn random_weight(qt: QType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng::new(seed);
    let n = qt.row_bytes(cols) * rows;
    let mut b = vec![0u8; n];
    match qt {
        QType::F32 => {
            for c in b.chunks_mut(4) {
                c.copy_from_slice(&(r.f32() * 0.1).to_le_bytes());
            }
            return b;
        }
        QType::F16 => {
            for c in b.chunks_mut(2) {
                c.copy_from_slice(&f16::from_f32(r.f32() * 0.1).to_le_bytes());
            }
            return b;
        }
        QType::BF16 => {
            for c in b.chunks_mut(2) {
                c.copy_from_slice(&bf16::from_f32(r.f32() * 0.1).to_le_bytes());
            }
            return b;
        }
        _ => {}
    }
    r.fill(&mut b);
    let ts = qt.type_size();
    for blk in b.chunks_mut(ts) {
        let mut sc = || 0.002 + 0.01 * (r.f32().abs());
        match qt {
            QType::Q8_0 | QType::IQ4_NL | QType::IQ3_XXS | QType::IQ3_S | QType::IQ4_XS => put_f16(blk, 0, sc()),
            QType::Q4_K | QType::Q5_K => {
                put_f16(blk, 0, sc());
                put_f16(blk, 2, sc() * 0.5);
            }
            QType::Q6_K => put_f16(blk, 208, sc()),
            _ => panic!("random_weight: {qt:?} not supported"),
        }
    }
    b
}

pub fn random_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.f32() * scale).collect()
}

pub fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
pub fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Reference y = x . W^T in f64 using mob-gguf's scalar dequant (MA's CPU reference).
pub fn ref_matvec(qt: QType, w: &[u8], rows: usize, cols: usize, x: &[f32], n_tok: usize) -> Vec<f32> {
    let rb = qt.row_bytes(cols);
    let mut row = vec![0f32; cols];
    let mut y = vec![0f32; n_tok * rows];
    for r in 0..rows {
        mob_core::quant::dequant_row(qt, &w[r * rb..(r + 1) * rb], &mut row);
        for t in 0..n_tok {
            let mut acc = 0f64;
            for c in 0..cols {
                acc += row[c] as f64 * x[t * cols + c] as f64;
            }
            y[t * rows + r] = acc as f32;
        }
    }
    y
}

/// max |a-b| / max(|b|) (scale-relative error)
pub fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let mx = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-20);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / mx
}
