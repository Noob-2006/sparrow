//! Minimal safetensors reader for the `model.visual.*` tensors (sharded checkpoint with
//! `model.safetensors.index.json`, or a single file). Shards are memory-mapped; only the shards holding
//! vision tensors are opened. A `moe_api::WeightSource` can be used instead (see `VisionWeights::from_source`).
use anyhow::{Context, Result, anyhow, bail};
use moe_api::{DType, WeightSource};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const PREFIX: &str = "model.visual.";

struct Entry {
    shard: usize,
    dtype: Option<DType>,
    raw_dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct SafeTensors {
    maps: Vec<memmap2::Mmap>,
    entries: HashMap<String, Entry>,
}

impl SafeTensors {
    /// Open one safetensors file (all tensors).
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_files(&[path.as_ref().to_path_buf()], "")
    }

    /// Open the shards of `dir` that contain tensors whose name starts with `prefix`.
    pub fn open_prefix(dir: impl AsRef<Path>, prefix: &str) -> Result<Self> {
        let dir = dir.as_ref();
        let index = dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index.exists() {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&index)?)?;
            let map = v["weight_map"].as_object().ok_or_else(|| anyhow!("index without weight_map"))?;
            let mut f: Vec<String> =
                map.iter().filter(|(k, _)| k.starts_with(prefix)).filter_map(|(_, v)| v.as_str().map(String::from)).collect();
            f.sort();
            f.dedup();
            f.into_iter().map(|s| dir.join(s)).collect()
        } else {
            vec![dir.join("model.safetensors")]
        };
        if files.is_empty() {
            bail!("no tensors with prefix {prefix} in {}", dir.display());
        }
        Self::open_files(&files, prefix)
    }

    fn open_files(files: &[PathBuf], prefix: &str) -> Result<Self> {
        let mut maps = vec![];
        let mut entries = HashMap::new();
        for (si, path) in files.iter().enumerate() {
            let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
            let m = unsafe { memmap2::Mmap::map(&f)? };
            let n = u64::from_le_bytes(m[..8].try_into().unwrap()) as usize;
            let hdr: serde_json::Value = serde_json::from_slice(&m[8..8 + n])?;
            for (name, info) in hdr.as_object().unwrap() {
                if name == "__metadata__" || !name.starts_with(prefix) {
                    continue;
                }
                let raw_dtype = info["dtype"].as_str().unwrap_or("").to_string();
                let dtype = DType::from_safetensors(&raw_dtype);
                let shape = info["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                let off = info["data_offsets"].as_array().unwrap();
                let (s, e) = (off[0].as_u64().unwrap() as usize + 8 + n, off[1].as_u64().unwrap() as usize + 8 + n);
                entries.insert(name.clone(), Entry { shard: si, dtype, raw_dtype, shape, start: s, end: e });
            }
            maps.push(m);
        }
        Ok(Self { maps, entries })
    }

    pub fn get(&self, name: &str) -> Option<(DType, &[usize], &[u8])> {
        let e = self.entries.get(name)?;
        Some((e.dtype?, &e.shape, &self.maps[e.shard][e.start..e.end]))
    }

    /// Tensor converted to f32 (F32 / BF16 / F16 / I64 / I32 / U8 sources).
    pub fn f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (dt, shape, b) = self.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        let v: Vec<f32> = match dt {
            DType::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            DType::BF16 => b.chunks_exact(2).map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            DType::F16 => b.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            DType::I64 => b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            DType::I32 => b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            DType::U8 => b.iter().map(|&x| x as f32).collect(),
            DType::F8E4M3 => bail!("{name}: fp8 not supported here"),
        };
        Ok((shape.to_vec(), v))
    }

    /// F64 tensor (not representable in `moe_api::DType`).
    pub fn f64(&self, name: &str) -> Result<Vec<f64>> {
        let e = self.entries.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        if e.raw_dtype != "F64" {
            bail!("{name}: dtype {} is not F64", e.raw_dtype);
        }
        Ok(self.maps[e.shard][e.start..e.end].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn names(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }
}

/// Source of vision tensors (names WITHOUT the `model.visual.` prefix are accepted by `tensor`).
pub enum VisionWeights<'a> {
    Files(SafeTensors),
    Source(&'a dyn WeightSource),
}

impl<'a> VisionWeights<'a> {
    pub fn open(model_dir: impl AsRef<Path>) -> Result<VisionWeights<'static>> {
        Ok(VisionWeights::Files(SafeTensors::open_prefix(model_dir, PREFIX)?))
    }
    pub fn from_source(ws: &'a dyn WeightSource) -> Self {
        VisionWeights::Source(ws)
    }
    /// `name` relative to `model.visual.`; returns (dtype, shape, bytes).
    pub fn tensor(&self, name: &str) -> Result<(DType, Vec<usize>, &[u8])> {
        let full = format!("{PREFIX}{name}");
        match self {
            VisionWeights::Files(st) => {
                st.get(&full).map(|(d, s, b)| (d, s.to_vec(), b)).ok_or_else(|| anyhow!("missing tensor {full}"))
            }
            VisionWeights::Source(ws) => {
                let t = ws.tensor(&full).ok_or_else(|| anyhow!("missing tensor {full}"))?;
                Ok((t.dtype, t.shape, t.bytes))
            }
        }
    }
}
