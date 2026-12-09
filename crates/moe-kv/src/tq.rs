//! Round 3: TurboQuant-style KV formats (CPU side).
//!
//! A vector x of D = 256 (attention K/V head) or 128 (compressed indexer key) dims is stored as
//!   y' = WHT(sign o x)        (unnormalised Walsh-Hadamard transform, fixed seeded random signs)
//!   u  = y' / rms(y')         (~ N(0,1) per coordinate for any input distribution)
//!   c  = Lloyd-Max N(0,1) centroid index per coordinate (3/4/5 bits, bf16-exact codebook)
//!   G  = (|y'|^2 / <y', cb[c]>) / sqrt(D)   (one f32 per vector)
//! so that the rotated, normalised vector y = WHT(sign o x)/sqrt(D) is reconstructed as G * cb[c] with
//! <y, G cb[c]> = |y|^2 ("projection-unbiased" gain: no shrinkage of q.k). No QJL residual.
//! `encode` replicates the CUDA warp encoder (`warp_tq_encode` in cuda/kv.cu) operation for operation, so
//! codes and gains are bit-identical (tested in tests/kernels.rs).
use anyhow::{bail, Result};

pub const SALT_KV: u32 = 0x7a3b9c1d;
pub const SALT_IDX: u32 = 0x51c2e8f3;

pub const CB3: [f32; 8] = [-2.15625, -1.34375, -0.75390625, -0.24511719, 0.24511719, 0.75390625, 1.34375, 2.15625];
pub const CB4: [f32; 16] = [
    -2.734375, -2.0625, -1.6171875, -1.2578125, -0.94140625, -0.65625, -0.38671875, -0.12792969, 0.12792969, 0.38671875, 0.65625, 0.94140625,
    1.2578125, 1.6171875, 2.0625, 2.734375,
];
pub const CB5: [f32; 32] = [
    -3.1875, -2.59375, -2.21875, -1.9296875, -1.6875, -1.4765625, -1.2890625, -1.1171875, -0.9609375, -0.8125, -0.67578125, -0.546875, -0.41796875,
    -0.296875, -0.17675781, -0.058837891, 0.058837891, 0.17675781, 0.296875, 0.41796875, 0.546875, 0.67578125, 0.8125, 0.9609375, 1.1171875,
    1.2890625, 1.4765625, 1.6875, 1.9296875, 2.21875, 2.59375, 3.1875,
];

/// Round 8: 6-bit N(0,1) Lloyd-Max codebook (bf16-exact; rel-L2 0.0254, about FP8 E4M3's 0.026).
pub const CB6: [f32; 64] = [
    -3.75, -3.234375, -2.921875, -2.671875, -2.46875, -2.296875, -2.140625, -2.015625, -1.8828125, -1.765625, -1.65625, -1.5546875, -1.4609375, -1.3671875, -1.2734375, -1.1875, -1.109375, -1.0234375, -0.94921875, -0.87109375, -0.796875, -0.72265625, -0.6484375, -0.578125, -0.5078125, -0.439453125, -0.37109375, -0.302734375, -0.234375, -0.1669921875, -0.10009765625, -0.033447265625, 0.033447265625, 0.10009765625, 0.1669921875, 0.234375, 0.302734375, 0.37109375, 0.439453125, 0.5078125, 0.578125, 0.6484375, 0.72265625, 0.796875, 0.87109375, 0.94921875, 1.0234375, 1.109375, 1.1875, 1.2734375, 1.3671875, 1.4609375, 1.5546875, 1.65625, 1.765625, 1.8828125, 2.015625, 2.140625, 2.296875, 2.46875, 2.671875, 2.921875, 3.234375, 3.75,
];

pub fn codebook(bits: u32) -> &'static [f32] {
    match bits {
        3 => &CB3,
        4 => &CB4,
        5 => &CB5,
        6 => &CB6,
        _ => panic!("no codebook for {bits} bits"),
    }
}

/// Bytes of one stored 256-dim vector: FP8 (bits 8) 256, tq3 96, tq4 128, tq5 160, tq6 192.
pub const fn vec_bytes(bits: u32) -> usize {
    match bits {
        8 => 256,
        3 => 96,
        4 => 128,
        6 => 192,
        _ => 160,
    }
}

fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}
pub fn sign(i: usize, salt: u32) -> f32 {
    if hash32((i as u32).wrapping_mul(0x9E3779B9) ^ salt) & 1 != 0 {
        -1.0
    } else {
        1.0
    }
}

/// In-place unnormalised WHT, stages h = 1, 2, .. D/2 (same order and roundings as `warp_fwht`).
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        for i in 0..n {
            if i & h == 0 {
                let (a, b) = (x[i], x[i + h]);
                x[i] = a + b;
                x[i + h] = a - b;
            }
        }
        h <<= 1;
    }
}

/// warp_tree: 32 lane partials, xor butterfly 16..1
fn tree(mut s: [f32; 32]) -> f32 {
    let mut o = 16;
    while o > 0 {
        let prev = s;
        for l in 0..32 {
            s[l] = prev[l] + prev[l ^ o];
        }
        o >>= 1;
    }
    s[0]
}

/// TurboQuant encode (bit-identical to the CUDA encoder). Returns (codes, gain).
pub fn encode(x: &[f32], bits: u32, salt: u32) -> (Vec<u8>, f32) {
    let d = x.len();
    assert!(d == 256 || d == 128);
    let npl = d / 32;
    let mut y: Vec<f32> = x.iter().enumerate().map(|(i, &v)| v * sign(i, salt)).collect();
    fwht(&mut y);
    let mut part = [0f32; 32];
    for l in 0..32 {
        let mut s = 0f32;
        for k in 0..npl {
            let v = y[l * npl + k];
            s += v * v;
        }
        part[l] = s;
    }
    let n2 = tree(part);
    let cb = codebook(bits);
    let r = if n2 > 0.0 { 1.0f32 / (n2 / d as f32).sqrt() } else { 0.0 };
    let mut codes = vec![0u8; d];
    let mut part = [0f32; 32];
    for l in 0..32 {
        let mut s = 0f32;
        for k in 0..npl {
            let i = l * npl + k;
            let u = y[i] * r;
            let mut c = 0usize;
            for j in 0..cb.len() - 1 {
                if u > (cb[j] + cb[j + 1]) * 0.5 {
                    c += 1;
                }
            }
            codes[i] = c as u8;
            s += y[i] * cb[c];
        }
        part[l] = s;
    }
    let dot = tree(part);
    let inv = if d == 256 { 0.0625f32 } else { 0.088388347648315f32 };
    let g = if n2 > 0.0 && dot > 0.0 { (n2 / dot) * inv } else { 0.0 };
    (codes, g)
}

/// Rotated-domain reconstruction G * cb[c] (exact f32 products).
pub fn decode_rot(codes: &[u8], gain: f32, bits: u32) -> Vec<f32> {
    let cb = codebook(bits);
    codes.iter().map(|&c| cb[c as usize] * gain).collect()
}

/// Inverse rotation of a rotated-domain vector: x = sign o WHT(y) / sqrt(D) (f64 accumulation).
pub fn unrotate_f64(y: &[f64], salt: u32) -> Vec<f64> {
    let n = y.len();
    let mut x = y.to_vec();
    let mut h = 1;
    while h < n {
        for i in 0..n {
            if i & h == 0 {
                let (a, b) = (x[i], x[i + h]);
                x[i] = a + b;
                x[i + h] = a - b;
            }
        }
        h <<= 1;
    }
    let s = 1.0 / (n as f64).sqrt();
    x.iter().enumerate().map(|(i, &v)| v * s * sign(i, salt) as f64).collect()
}

/// Forward rotation as the kernels apply it to queries: WHT(sign o q) * (1/sqrt(D)) in f32.
pub fn rotate_f32(q: &[f32], salt: u32) -> Vec<f32> {
    let mut y: Vec<f32> = q.iter().enumerate().map(|(i, &v)| v * sign(i, salt)).collect();
    fwht(&mut y);
    let inv = if q.len() == 256 { 0.0625f32 } else { 0.088388347648315f32 };
    y.iter().map(|&v| v * inv).collect()
}

/// Quantise -> dequantise in the original domain (for accuracy studies / the format-agnostic reference).
pub fn qdq(x: &[f32], bits: u32, salt: u32) -> Vec<f32> {
    let (c, g) = encode(x, bits, salt);
    let y: Vec<f64> = decode_rot(&c, g, bits).iter().map(|&v| v as f64).collect();
    unrotate_f64(&y, salt).iter().map(|&v| v as f32).collect()
}

/// Pack the codes of one 256-dim vector (layout of `tq_store256`).
pub fn pack256(codes: &[u8], bits: u32, out: &mut [u8]) {
    assert_eq!(codes.len(), 256);
    assert_eq!(out.len(), vec_bytes(bits));
    out.fill(0);
    for (i, &c) in codes.iter().enumerate() {
        let c = c as usize;
        if bits == 3 {
            out[i / 4] |= ((c & 3) << (2 * (i % 4))) as u8;
            out[64 + i / 8] |= (((c >> 2) & 1) << (i % 8)) as u8;
        } else {
            out[i / 2] |= ((c & 15) << (4 * (i % 2))) as u8;
            if bits == 5 {
                out[128 + i / 8] |= (((c >> 4) & 1) << (i % 8)) as u8;
            }
            if bits == 6 {
                out[128 + i / 4] |= (((c >> 4) & 3) << (2 * (i % 4))) as u8;
            }
        }
    }
}
pub fn unpack256(v: &[u8], bits: u32) -> Vec<u8> {
    (0..256)
        .map(|i| {
            if bits == 3 {
                ((v[i / 4] >> (2 * (i % 4))) & 3) | (((v[64 + i / 8] >> (i % 8)) & 1) << 2)
            } else {
                let lo = (v[i / 2] >> (4 * (i % 2))) & 15;
                if bits == 5 {
                    lo | (((v[128 + i / 8] >> (i % 8)) & 1) << 4)
                } else if bits == 6 {
                    lo | (((v[128 + i / 4] >> (2 * (i % 4))) & 3) << 4)
                } else {
                    lo
                }
            }
        })
        .collect()
}
/// tq4 indexer-key row (128 dims -> 64 B; dim 2i in the low nibble of byte i).
pub fn pack128_4(codes: &[u8]) -> [u8; 64] {
    let mut o = [0u8; 64];
    for (i, &c) in codes.iter().enumerate() {
        o[i / 2] |= (c & 15) << (4 * (i % 2));
    }
    o
}

/// K/V storage format of a KV block (round 3). `(k_bits, v_bits)`: 8 = FP8 E4M3 + f32 scale per
/// (token, kv head), 3/4/5 = TurboQuant codes + f32 gain per (token, kv head).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFormat {
    /// FP8 K and V (1040 B/token/layer)
    #[default]
    Fp8,
    /// FP8 K + tq4 V (784 B)
    K8V4,
    /// FP8 K + tq3 V (720 B)
    K8V3,
    /// round 8: tq6 K (about FP8-grade K error) + tq4 V (656 B)
    K6V4,
    /// round 8: tq5 K + tq5 V (656 B, the same bytes as k6v4)
    Tq5,
    /// round 8: tq4 K + tq6 V (656 B; V precision dominates the real-model error)
    K4V6,
    /// tq5 K + tq4 V (592 B)
    K5V4,
    /// tq4 K + tq4 V (528 B)
    Tq4,
    /// tq4 K + tq3 V (464 B)
    K4V3,
    /// tq3 K + tq3 V (400 B)
    Tq3,
}
impl KvFormat {
    pub const ALL: [KvFormat; 10] = [KvFormat::Fp8, KvFormat::K8V4, KvFormat::K8V3, KvFormat::K6V4, KvFormat::Tq5, KvFormat::K4V6, KvFormat::K5V4, KvFormat::Tq4, KvFormat::K4V3, KvFormat::Tq3];
    pub fn bits(self) -> (u32, u32) {
        match self {
            KvFormat::Fp8 => (8, 8),
            KvFormat::K8V4 => (8, 4),
            KvFormat::K8V3 => (8, 3),
            KvFormat::K6V4 => (6, 4),
            KvFormat::Tq5 => (5, 5),
            KvFormat::K4V6 => (4, 6),
            KvFormat::K5V4 => (5, 4),
            KvFormat::Tq4 => (4, 4),
            KvFormat::K4V3 => (4, 3),
            KvFormat::Tq3 => (3, 3),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            KvFormat::Fp8 => "fp8",
            KvFormat::K8V4 => "k8v4",
            KvFormat::K8V3 => "k8v3",
            KvFormat::K6V4 => "k6v4",
            KvFormat::Tq5 => "tq5",
            KvFormat::K4V6 => "k4v6",
            KvFormat::K5V4 => "k5v4",
            KvFormat::Tq4 => "tq4",
            KvFormat::K4V3 => "k4v3",
            KvFormat::Tq3 => "tq3",
        }
    }
    /// Bytes of one 64-token block in VRAM / pinned RAM / NVMe spill (K, V, scales; no raw indexer keys).
    pub fn hot_bytes(self) -> usize {
        let (k, v) = self.bits();
        crate::tier::BT * 2 * (vec_bytes(k) + vec_bytes(v)) + 2 * crate::tier::BT * 2 * 4
    }
    /// K/V bytes per token and layer.
    pub fn bytes_per_token(self) -> usize {
        self.hot_bytes() / crate::tier::BT
    }
    /// Bytes of one staged 4-token group (prefill group staging).
    pub fn group_bytes(self) -> usize {
        let (k, v) = self.bits();
        4 * 2 * (vec_bytes(k) + vec_bytes(v)) + 2 * 4 * 2 * 4
    }
    /// Byte offsets inside a block: (V, K scales, V scales).
    pub fn offsets(self) -> (usize, usize, usize) {
        let (k, v) = self.bits();
        let bt = crate::tier::BT;
        let vo = bt * 2 * vec_bytes(k);
        let ks = vo + bt * 2 * vec_bytes(v);
        (vo, ks, ks + bt * 2 * 4)
    }
}
impl std::str::FromStr for KvFormat {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        for f in KvFormat::ALL {
            if f.name() == s {
                return Ok(f);
            }
        }
        bail!("unknown KV format {s} (fp8|k8v4|k8v3|k6v4|tq5|k4v6|k5v4|tq4|k4v3|tq3)")
    }
}
impl std::fmt::Display for KvFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Store one K or V head vector (256 values, already bf16-rounded like the post kernel's input) in `bits`.
/// Returns (stored bytes, scale/gain) exactly as the CUDA post kernel writes them.
pub fn store_vec(x: &[f32], bits: u32) -> (Vec<u8>, f32) {
    if bits == 8 {
        let m = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let sc = if m > 0.0 { m / 448.0 } else { 1.0 };
        (x.iter().map(|&v| crate::fp8::f32_to_e4m3(v / sc)).collect(), sc)
    } else {
        let (c, g) = encode(x, bits, SALT_KV);
        let mut o = vec![0u8; vec_bytes(bits)];
        pack256(&c, bits, &mut o);
        (o, g)
    }
}
/// Decoded values of a stored vector WITHOUT the scale: FP8 values, or codebook values in the rotated domain.
pub fn load_vec(v: &[u8], bits: u32) -> Vec<f32> {
    if bits == 8 {
        v.iter().map(|&b| crate::fp8::e4m3_to_f32(b)).collect()
    } else {
        let cb = codebook(bits);
        unpack256(v, bits).iter().map(|&c| cb[c as usize]).collect()
    }
}
