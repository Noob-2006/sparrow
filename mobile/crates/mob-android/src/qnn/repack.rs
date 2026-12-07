//! GGUF -> HTP weight repacks (load time) and their quality cost.
//!
//! HTP's matmul engines (HMX on v73+) want integer weights with float scales:
//! * **w8 per-channel** (`SFIXED_POINT_8`, axis scale-offset, offset 0): one f32 scale per output row,
//!   activations fp16 ("w8a16"). Lossy for K-quants because their 16/32-element sub-block scales collapse into
//!   one per-row scale.
//! * **w4 block** (LPBQ-style "blockwise expansion": per-row f32 scale x per-32-block 4-bit integer scale,
//!   int4 weights). Structurally close to Q4_K / IQ4_XS (32-element blocks with integer sub-scales), so it is
//!   the closest HTP format to the GGUF data and half the bytes of w8.
//! Both start from the dequantised GGUF row (mob-gguf `dequant_row`), so the error reported here is the error
//! added on top of the GGUF quantisation.
use mob_core::quant::{dequant_row, QType};

/// int8 weights [rows][cols] + per-row scale: w ~= q * scale[r]
pub struct W8 {
    pub rows: usize,
    pub cols: usize,
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
}

/// int4 weights (one per i8, -8..7) + per-row f32 scale + per-(row, 32-block) u4 scale (1..15):
/// w ~= q * (bscale[r][b] / 15) * scale[r]
pub struct W4Block {
    pub rows: usize,
    pub cols: usize,
    pub q: Vec<i8>,
    pub bscale: Vec<u8>,
    pub scale: Vec<f32>,
}

pub fn dequant(qt: QType, rows: usize, cols: usize, data: &[u8]) -> Vec<f32> {
    let rb = qt.row_bytes(cols);
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        dequant_row(qt, &data[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]);
    }
    out
}

pub fn to_w8(w: &[f32], rows: usize, cols: usize) -> W8 {
    let mut q = vec![0i8; rows * cols];
    let mut scale = vec![0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        scale[r] = s;
        for c in 0..cols {
            q[r * cols + c] = (row[c] / s).round().clamp(-127.0, 127.0) as i8;
        }
    }
    W8 { rows, cols, q, scale }
}

pub fn to_w4_block(w: &[f32], rows: usize, cols: usize) -> W4Block {
    assert!(cols % 32 == 0);
    let nb = cols / 32;
    let mut q = vec![0i8; rows * cols];
    let mut bscale = vec![0u8; rows * nb];
    let mut scale = vec![0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        // per-block step = amax_b / 7 ; row scale = max step / 15 * 15 -> bscale in 1..15
        let steps: Vec<f32> = (0..nb).map(|b| row[b * 32..(b + 1) * 32].iter().fold(0f32, |m, v| m.max(v.abs())) / 7.0).collect();
        let smax = steps.iter().cloned().fold(0f32, f32::max);
        let rs = if smax > 0.0 { smax } else { 1.0 };
        scale[r] = rs;
        for b in 0..nb {
            let bs = ((steps[b] / rs) * 15.0).round().clamp(1.0, 15.0);
            bscale[r * nb + b] = bs as u8;
            let step = bs / 15.0 * rs;
            for i in 0..32 {
                q[r * cols + b * 32 + i] = (row[b * 32 + i] / step).round().clamp(-8.0, 7.0) as i8;
            }
        }
    }
    W4Block { rows, cols, q, bscale, scale }
}

impl W8 {
    pub fn dequant(&self) -> Vec<f32> {
        (0..self.rows * self.cols).map(|i| self.q[i] as f32 * self.scale[i / self.cols]).collect()
    }
    pub fn bytes(&self) -> usize {
        self.rows * self.cols + 4 * self.rows
    }
}
impl W4Block {
    pub fn dequant(&self) -> Vec<f32> {
        let nb = self.cols / 32;
        (0..self.rows * self.cols)
            .map(|i| {
                let (r, c) = (i / self.cols, i % self.cols);
                self.q[i] as f32 * (self.bscale[r * nb + c / 32] as f32 / 15.0) * self.scale[r]
            })
            .collect()
    }
    pub fn bytes(&self) -> usize {
        self.rows * self.cols / 2 + self.rows * self.cols / 64 + 4 * self.rows
    }
}

/// Quality of a repack: relative RMS weight error and the relative error of y = W x on random activations.
#[derive(Debug, Clone)]
pub struct RepackErr {
    pub weight_rel_rms: f64,
    pub out_rel_rms: f64,
}

pub fn measure(orig: &[f32], approx: &[f32], rows: usize, cols: usize, x: &[f32]) -> RepackErr {
    let (mut e, mut s) = (0f64, 0f64);
    for i in 0..orig.len() {
        e += ((orig[i] - approx[i]) as f64).powi(2);
        s += (orig[i] as f64).powi(2);
    }
    let (mut eo, mut so) = (0f64, 0f64);
    for r in 0..rows {
        let (mut a, mut b) = (0f64, 0f64);
        for c in 0..cols {
            a += orig[r * cols + c] as f64 * x[c] as f64;
            b += approx[r * cols + c] as f64 * x[c] as f64;
        }
        eo += (a - b).powi(2);
        so += a * a;
    }
    RepackErr { weight_rel_rms: (e / s.max(1e-30)).sqrt(), out_rel_rms: (eo / so.max(1e-30)).sqrt() }
}
