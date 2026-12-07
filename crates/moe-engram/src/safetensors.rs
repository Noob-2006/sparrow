//! Minimal safetensors header reader (no mmap of data; the exporter streams tensor bytes with plain reads).
use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TensorLoc {
    pub file: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Absolute byte offset of the tensor data in `file`.
    pub offset: u64,
    pub len: u64,
}

pub fn read_header(path: &Path) -> Result<BTreeMap<String, TensorLoc>> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let n = u64::from_le_bytes(n);
    if n > 100 << 20 {
        bail!("{}: header too large ({n})", path.display());
    }
    let mut h = vec![0u8; n as usize];
    f.read_exact(&mut h)?;
    let v: serde_json::Value = serde_json::from_slice(&h).with_context(|| format!("parse header {}", path.display()))?;
    let mut out = BTreeMap::new();
    for (k, t) in v.as_object().context("header not an object")? {
        if k == "__metadata__" {
            continue;
        }
        let dtype = t["dtype"].as_str().context("dtype")?.to_string();
        let shape = t["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let off = t["data_offsets"].as_array().context("data_offsets")?;
        let (a, b) = (off[0].as_u64().unwrap(), off[1].as_u64().unwrap());
        out.insert(k.clone(), TensorLoc { file: path.to_path_buf(), dtype, shape, offset: 8 + n + a, len: b - a });
    }
    Ok(out)
}

/// Headers of every `*.safetensors` file in `dir` that can be read (incomplete downloads are skipped with a warning).
pub fn scan_dir(dir: &Path) -> Result<BTreeMap<String, TensorLoc>> {
    let mut all = BTreeMap::new();
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "safetensors").unwrap_or(false))
        .collect();
    files.sort();
    for p in files {
        match read_header(&p) {
            Ok(h) => {
                let flen = std::fs::metadata(&p)?.len();
                for (k, t) in h {
                    if t.offset + t.len > flen {
                        eprintln!("warning: {} truncated, skipping {k}", p.display());
                        continue;
                    }
                    all.insert(k, t);
                }
            }
            Err(e) => eprintln!("warning: skipping {}: {e:#}", p.display()),
        }
    }
    Ok(all)
}

pub fn read_tensor_bytes(t: &TensorLoc) -> Result<Vec<u8>> {
    let mut f = File::open(&t.file)?;
    f.seek(SeekFrom::Start(t.offset))?;
    let mut v = vec![0u8; t.len as usize];
    f.read_exact(&mut v)?;
    Ok(v)
}

/// Write a safetensors file (used by tests / synthetic tables). `tensors`: (name, dtype, shape, bytes).
pub fn write_file(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) -> Result<()> {
    use std::io::Write;
    let mut hdr = serde_json::Map::new();
    let mut off = 0u64;
    for (name, dt, shape, bytes) in tensors {
        hdr.insert(
            name.clone(),
            serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + bytes.len() as u64]}),
        );
        off += bytes.len() as u64;
    }
    let h = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
    let mut f = std::io::BufWriter::new(File::create(path)?);
    f.write_all(&(h.len() as u64).to_le_bytes())?;
    f.write_all(&h)?;
    for (_, _, _, b) in tensors {
        f.write_all(b)?;
    }
    f.flush()?;
    Ok(())
}
