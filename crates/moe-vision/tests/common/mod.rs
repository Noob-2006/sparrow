#![allow(dead_code)]
use moe_vision::weights::SafeTensors;
use std::path::PathBuf;

pub fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("data").join(name)
}

pub fn fixture(name: &str) -> SafeTensors {
    SafeTensors::open_file(data(name)).unwrap_or_else(|e| panic!("fixture {name}: {e:#} (run scripts/hf_reference.py)"))
}

pub fn u8s(st: &SafeTensors, name: &str) -> (Vec<usize>, Vec<u8>) {
    let (_, shape, b) = st.get(name).unwrap_or_else(|| panic!("missing {name}"));
    (shape.to_vec(), b.to_vec())
}

pub fn i64s(st: &SafeTensors, name: &str) -> Vec<usize> {
    let (_, _, b) = st.get(name).unwrap_or_else(|| panic!("missing {name}"));
    b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as usize).collect()
}

/// ||a - b|| / ||b||
pub fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

pub fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

pub fn model_dir() -> PathBuf {
    std::env::var_os("MOE_MODEL_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8")))
}
