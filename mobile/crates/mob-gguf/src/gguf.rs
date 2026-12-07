//! GGUF v2/v3 reader with split-file support (`*-00001-of-0000N.gguf`).
//!
//! Tensor data can be accessed zero-copy through a memory map ([`GgufModel::tensor_bytes`]) or with positioned
//! reads ([`GgufModel::read_tensor_range`]) for flash-streaming stores that must not rely on the page cache.

use crate::qtype::{QTensorView, QType};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::I8(v) if v >= 0 => v as u64,
            Value::U16(v) => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::U32(v) => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::U64(v) => v,
            Value::I64(v) if v >= 0 => v as u64,
            Value::Bool(b) => b as u64,
            _ => return None,
        })
    }
    pub fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            Value::I8(v) => v as i64,
            Value::I16(v) => v as i64,
            Value::I32(v) => v as i64,
            Value::I64(v) => v,
            _ => return self.as_u64().map(|v| v as i64),
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        Some(match *self {
            Value::F32(v) => v as f64,
            Value::F64(v) => v,
            _ => return self.as_i64().map(|v| v as f64),
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => self.as_u64().map(|v| v != 0),
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self { Some(a) } else { None }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] = ne0 (innermost / contiguous).
    pub dims: Vec<u64>,
    pub qtype: QType,
    /// index into [`GgufModel::files`]
    pub file: usize,
    /// absolute byte offset in that file
    pub offset: u64,
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
    /// Rows x cols for a matrix: cols = ne0, rows = product of the rest.
    pub fn as_matrix(&self) -> [usize; 2] {
        let cols = self.dims[0] as usize;
        [(self.n_elements() as usize) / cols.max(1), cols]
    }
}

pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub file: File,
    pub len: u64,
    pub data_offset: u64,
    pub alignment: u64,
    pub kv: Vec<(String, Value)>,
    pub mmap: Option<memmap2::Mmap>,
}

fn rd_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn rd_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn rd_str<R: Read>(r: &mut R) -> io::Result<String> {
    let n = rd_u64(r)? as usize;
    if n > (1 << 30) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "gguf string too long"));
    }
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

fn rd_val<R: Read>(r: &mut R, t: u32) -> io::Result<Value> {
    let mut b8 = [0u8; 8];
    Ok(match t {
        0 => { r.read_exact(&mut b8[..1])?; Value::U8(b8[0]) }
        1 => { r.read_exact(&mut b8[..1])?; Value::I8(b8[0] as i8) }
        2 => { r.read_exact(&mut b8[..2])?; Value::U16(u16::from_le_bytes([b8[0], b8[1]])) }
        3 => { r.read_exact(&mut b8[..2])?; Value::I16(i16::from_le_bytes([b8[0], b8[1]])) }
        4 => Value::U32(rd_u32(r)?),
        5 => Value::I32(rd_u32(r)? as i32),
        6 => Value::F32(f32::from_bits(rd_u32(r)?)),
        7 => { r.read_exact(&mut b8[..1])?; Value::Bool(b8[0] != 0) }
        8 => Value::Str(rd_str(r)?),
        9 => {
            let et = rd_u32(r)?;
            let n = rd_u64(r)? as usize;
            let mut v = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                v.push(rd_val(r, et)?);
            }
            Value::Arr(v)
        }
        10 => Value::U64(rd_u64(r)?),
        11 => Value::I64(rd_u64(r)? as i64),
        12 => Value::F64(f64::from_bits(rd_u64(r)?)),
        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("bad gguf value type {t}"))),
    })
}

impl GgufFile {
    /// Parse the header of one GGUF file. Returns the file and its tensor infos (offsets absolute).
    pub fn open(path: &Path, file_idx: usize) -> io::Result<(GgufFile, Vec<TensorInfo>)> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut r = BufReader::with_capacity(1 << 20, file.try_clone()?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: not a GGUF file", path.display())));
        }
        let version = rd_u32(&mut r)?;
        if !(2..=3).contains(&version) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsupported GGUF version {version}")));
        }
        let n_tensors = rd_u64(&mut r)? as usize;
        let n_kv = rd_u64(&mut r)? as usize;
        let mut kv = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            let k = rd_str(&mut r)?;
            let t = rd_u32(&mut r)?;
            kv.push((k, rd_val(&mut r, t)?));
        }
        let alignment = kv.iter().find(|(k, _)| k == "general.alignment").and_then(|(_, v)| v.as_u64()).unwrap_or(32);
        let mut infos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = rd_str(&mut r)?;
            let nd = rd_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(rd_u64(&mut r)?);
            }
            let tid = rd_u32(&mut r)?;
            let qtype = QType::from_ggml_id(tid)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("{name}: unknown ggml type {tid}")))?;
            let off = rd_u64(&mut r)?;
            let n: u64 = dims.iter().product();
            let nbytes = n / qtype.block_size() as u64 * qtype.type_size() as u64;
            infos.push(TensorInfo { name, dims, qtype, file: file_idx, offset: off, nbytes });
        }
        let pos = r.stream_position()?;
        let data_offset = pos.div_ceil(alignment) * alignment;
        for t in &mut infos {
            t.offset += data_offset;
        }
        Ok((GgufFile { path: path.to_path_buf(), version, file, len, data_offset, alignment, kv, mmap: None }, infos))
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

/// All files of a (possibly split) GGUF model, with a merged tensor index and merged metadata
/// (the first file's keys win).
pub struct GgufModel {
    pub files: Vec<GgufFile>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
}

/// Find the sibling split files of `path` (`name-0000K-of-0000N.gguf`). Returns just `[path]` if not split.
pub fn split_paths(path: &Path) -> Vec<PathBuf> {
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    // pattern: <prefix>-NNNNN-of-MMMMM.gguf
    if let Some(stem) = fname.strip_suffix(".gguf") {
        let parts: Vec<&str> = stem.rsplitn(4, '-').collect();
        if parts.len() == 4 && parts[1] == "of" && parts[0].len() == 5 && parts[2].len() == 5 {
            if let Ok(n) = parts[0].parse::<usize>() {
                let prefix = parts[3];
                let dir = path.parent().unwrap_or(Path::new("."));
                return (1..=n).map(|k| dir.join(format!("{prefix}-{k:05}-of-{n:05}.gguf"))).collect();
            }
        }
    }
    vec![path.to_path_buf()]
}

impl GgufModel {
    /// Open a model; split siblings are discovered automatically. Missing or truncated split files are an error.
    pub fn open(path: impl AsRef<Path>) -> io::Result<GgufModel> {
        Self::open_paths(&split_paths(path.as_ref()))
    }

    /// Metadata + tensor index only (no bounds check, no data access): works on header snapshots / partial files.
    pub fn open_header(path: impl AsRef<Path>) -> io::Result<GgufModel> {
        let (f, tensors) = GgufFile::open(path.as_ref(), 0)?;
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(GgufModel { files: vec![f], tensors, index })
    }

    pub fn open_paths(paths: &[PathBuf]) -> io::Result<GgufModel> {
        let mut files = Vec::new();
        let mut tensors = Vec::new();
        for (i, p) in paths.iter().enumerate() {
            let (f, infos) = GgufFile::open(p, i)?;
            for t in &infos {
                if t.offset + t.nbytes > f.len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("{}: tensor {} extends past end of file (incomplete download?)", p.display(), t.name),
                    ));
                }
            }
            files.push(f);
            tensors.extend(infos);
        }
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(GgufModel { files, tensors, index })
    }

    /// Memory-map every file (read-only). Needed for [`Self::tensor_bytes`].
    pub fn mmap_all(&mut self) -> io::Result<()> {
        for f in &mut self.files {
            if f.mmap.is_none() {
                // SAFETY: read-only map of a file we do not modify.
                f.mmap = Some(unsafe { memmap2::MmapOptions::new().map(&f.file)? });
            }
        }
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.files.iter().find_map(|f| f.get(key))
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|v| v.as_u64())
    }
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(|v| v.as_f64())
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| v.as_str())
    }
    pub fn arch(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("")
    }
    /// `<arch>.<key>`
    pub fn arch_get(&self, key: &str) -> Option<&Value> {
        self.get(&format!("{}.{}", self.arch(), key))
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// Zero-copy bytes of a tensor (requires [`Self::mmap_all`]).
    pub fn tensor_bytes(&self, t: &TensorInfo) -> &[u8] {
        let m = self.files[t.file].mmap.as_ref().expect("GgufModel::mmap_all not called");
        &m[t.offset as usize..(t.offset + t.nbytes) as usize]
    }

    /// 2-D view (rows = product of dims[1..], cols = dims[0]).
    pub fn view(&self, name: &str) -> Option<QTensorView<'_>> {
        let t = self.tensor(name)?;
        Some(QTensorView::new(t.qtype, t.as_matrix(), self.tensor_bytes(t)))
    }

    /// Positioned read of `buf.len()` bytes at `off` inside tensor `t` (no mmap, no shared file cursor).
    pub fn read_tensor_range(&self, t: &TensorInfo, off: u64, buf: &mut [u8]) -> io::Result<()> {
        assert!(off + buf.len() as u64 <= t.nbytes);
        read_exact_at(&self.files[t.file].file, t.offset + off, buf)
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.nbytes).sum()
    }
}

/// Positioned read without moving a shared cursor (pread / ReadFile with OVERLAPPED offset).
pub fn read_exact_at(f: &File, mut off: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(f, buf, off)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(f, buf, off)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "read_exact_at: EOF"));
        }
        off += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// Shared handle used by stores.
pub type SharedModel = Arc<GgufModel>;

