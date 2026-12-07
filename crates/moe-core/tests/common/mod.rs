#![allow(dead_code)]
use half::bf16;
use moe_api::cuda::{DevPtr, DeviceBuffer, Stream};

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// uniform in [-1, 1)
    pub fn uni(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    pub fn normal(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 40) as f32 + 1.0) / ((1u64 << 24) as f32 + 1.0);
        let u2 = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * scale).collect()
    }
}

pub fn rbf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}
pub fn rbf_vec(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| rbf(x)).collect()
}
pub fn to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    moe_core::fp8::f32_to_bf16_bytes(v)
}

pub fn up_f32(v: &[f32], s: &Stream) -> DeviceBuffer {
    let d = DeviceBuffer::new(v.len() * 4).unwrap();
    d.upload(bytemuck::cast_slice(v), s).unwrap();
    s.synchronize().unwrap();
    d
}
pub fn up_bf16(v: &[f32], s: &Stream) -> DeviceBuffer {
    let b = to_bf16_bytes(v);
    let d = DeviceBuffer::new(b.len()).unwrap();
    d.upload(&b, s).unwrap();
    s.synchronize().unwrap();
    d
}
pub fn up_bytes(b: &[u8], s: &Stream) -> DeviceBuffer {
    let d = DeviceBuffer::new(b.len()).unwrap();
    d.upload(b, s).unwrap();
    s.synchronize().unwrap();
    d
}
pub fn zeros(bytes: usize, s: &Stream) -> DeviceBuffer {
    let d = DeviceBuffer::new(bytes).unwrap();
    d.zero(s).unwrap();
    s.synchronize().unwrap();
    d
}
pub fn down_f32(p: DevPtr, n: usize, s: &Stream) -> Vec<f32> {
    let mut v = vec![0f32; n];
    moe_api::cuda::memcpy_d2h(v.as_mut_ptr() as *mut u8, p, n * 4, s).unwrap();
    s.synchronize().unwrap();
    v
}
pub fn down_bf16(p: DevPtr, n: usize, s: &Stream) -> Vec<f32> {
    let mut v = vec![0u8; n * 2];
    moe_api::cuda::memcpy_d2h(v.as_mut_ptr(), p, n * 2, s).unwrap();
    s.synchronize().unwrap();
    moe_core::fp8::bf16_bytes_to_f32(&v)
}
pub fn down_i32(p: DevPtr, n: usize, s: &Stream) -> Vec<i32> {
    let mut v = vec![0i32; n];
    moe_api::cuda::memcpy_d2h(v.as_mut_ptr() as *mut u8, p, n * 4, s).unwrap();
    s.synchronize().unwrap();
    v
}

/// ||a-b|| / ||b||
pub fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut num = 0f64;
    let mut den = 0f64;
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    ((num / den.max(1e-30)).sqrt()) as f32
}
pub fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

pub fn setup() -> Stream {
    moe_api::cuda::set_device(0).unwrap();
    Stream::new().unwrap()
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// y[t][r] = sum_c w[r][c] x[t][c]
pub fn matmul_ref(w: &[f32], rows: usize, cols: usize, x: &[f32], t: usize) -> Vec<f32> {
    let mut y = vec![0f32; t * rows];
    for ti in 0..t {
        for r in 0..rows {
            let mut acc = 0f64;
            for c in 0..cols {
                acc += w[r * cols + c] as f64 * x[ti * cols + c] as f64;
            }
            y[ti * rows + r] = acc as f32;
        }
    }
    y
}
