//! FP8 (128x128 block) -> INT8 (per row x 128-col block scales) repack in the VNNI tile layout
//! described in `cpp/moe_cpu.h`, plus the on-disk container (one file for all experts).
//!
//! File format (little endian):
//! ```text
//! [0..4096)  header: magic "MOECPUI8", u32 version=1, u32 hidden, u32 inter, u32 n_layers, u32 n_experts,
//!            u64 record_bytes, u64 data_offset (=4096), f64 mean_rel_err, f64 max_rel_err
//! [4096..)   records, index = layer * n_experts + expert, each `record_bytes` (multiple of 4096)
//! ```
use crate::fp8::fp8_table;
use anyhow::{Context, Result, bail, ensure};
use moe_api::{BLOCK, ExpertHost, ExpertId, ExpertStore, Fp8MatHost};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"MOECPUI8";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 4096;
pub const TILE: usize = 1024;
/// bytes per 128-col block inside a row-group chunk: 1024 B of tiles + 8 f32 scales
pub const BLK_BYTES: usize = TILE + 32;

/// Byte layout of one repacked expert record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Int8Layout {
    pub hidden: usize,
    pub inter: usize,
    /// bytes of one row-group chunk of gate (or up): (hidden/128) * 1056
    pub chunk_h: usize,
    /// bytes of one row-group chunk of down: (inter/128) * 1056
    pub chunk_i: usize,
    pub gu_bytes: usize,
    pub down_off: usize,
    pub down_bytes: usize,
    /// padded to 4096
    pub record: usize,
}

impl Int8Layout {
    pub fn new(hidden: usize, inter: usize) -> Result<Self> {
        ensure!(hidden % BLOCK == 0 && inter % BLOCK == 0, "hidden/inter must be multiples of 128");
        let chunk_h = hidden / BLOCK * BLK_BYTES;
        let chunk_i = inter / BLOCK * BLK_BYTES;
        let gu_bytes = inter / 8 * 2 * chunk_h;
        let down_bytes = hidden / 8 * chunk_i;
        let record = (gu_bytes + down_bytes).div_ceil(4096) * 4096;
        Ok(Self { hidden, inter, chunk_h, chunk_i, gu_bytes, down_off: gu_bytes, down_bytes, record })
    }
    /// Weight bytes actually streamed per expert (excludes padding).
    pub fn streamed_bytes(&self) -> usize {
        self.gu_bytes + self.down_bytes
    }
}

/// Accumulated repack error statistics (vs the FP8-dequantized f32 weights).
#[derive(Debug, Clone, Default)]
pub struct RepackError {
    pub sum_sq_err: f64,
    pub sum_sq_ref: f64,
    /// max |err| / (block-row absmax)
    pub max_err_rel_amax: f64,
    pub matrices: usize,
    /// worst per-matrix relative Frobenius error
    pub worst_matrix_rel: f64,
}
impl RepackError {
    pub fn rel_frobenius(&self) -> f64 {
        if self.sum_sq_ref == 0.0 { 0.0 } else { (self.sum_sq_err / self.sum_sq_ref).sqrt() }
    }
    pub fn merge(&mut self, o: &RepackError) {
        self.sum_sq_err += o.sum_sq_err;
        self.sum_sq_ref += o.sum_sq_ref;
        self.max_err_rel_amax = self.max_err_rel_amax.max(o.max_err_rel_amax);
        self.matrices += o.matrices;
        self.worst_matrix_rel = self.worst_matrix_rel.max(o.worst_matrix_rel);
    }
}

/// Quantize one FP8 block matrix into `rows/8` row-group chunks written at `dst + rg * rg_stride`
/// (rg_stride lets gate and up interleave).
fn repack_matrix(m: &Fp8MatHost, dst: &mut [u8], rg_stride: usize, err: &mut RepackError) {
    let (rows, cols) = (m.rows as usize, m.cols as usize);
    let nblk = cols / BLOCK;
    let nbs = cols.div_ceil(BLOCK);
    let t = fp8_table();
    let data = unsafe { std::slice::from_raw_parts(m.data, rows * cols) };
    let sc = unsafe { std::slice::from_raw_parts(m.scale_inv, m.scale_count()) };
    let (mut se, mut sr) = (0f64, 0f64);
    let mut vals = [0f32; BLOCK];
    for rg in 0..rows / 8 {
        let chunk = &mut dst[rg * rg_stride..rg * rg_stride + nblk * BLK_BYTES];
        for b in 0..nblk {
            for r in 0..8 {
                let row = rg * 8 + r;
                let s_fp8 = sc[(row / BLOCK) * nbs + b];
                let src = &data[row * cols + b * BLOCK..row * cols + (b + 1) * BLOCK];
                let mut amax = 0f32;
                for (v, &c) in vals.iter_mut().zip(src) {
                    *v = t[c as usize] * s_fp8;
                    amax = amax.max(v.abs());
                }
                let s = amax / 127.0;
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                for (c, &v) in vals.iter().enumerate() {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i32;
                    let (k4, j) = (c / 4, c % 4);
                    chunk[b * TILE + k4 * 32 + r * 4 + j] = (q + 128) as u8;
                    let e = (q as f32 * s - v) as f64;
                    se += e * e;
                    sr += (v as f64) * (v as f64);
                    if amax > 0.0 {
                        err.max_err_rel_amax = err.max_err_rel_amax.max(e.abs() / amax as f64);
                    }
                }
                let so = nblk * TILE + (b * 8 + r) * 4;
                chunk[so..so + 4].copy_from_slice(&s.to_le_bytes());
            }
        }
    }
    err.sum_sq_err += se;
    err.sum_sq_ref += sr;
    err.matrices += 1;
    if sr > 0.0 {
        err.worst_matrix_rel = err.worst_matrix_rel.max((se / sr).sqrt());
    }
}

/// Repack one expert into `dst` (len >= layout.record).
pub fn repack_expert(e: &ExpertHost, lay: &Int8Layout, dst: &mut [u8]) -> RepackError {
    assert!(dst.len() >= lay.record);
    assert_eq!(e.gate.rows as usize, lay.inter);
    assert_eq!(e.gate.cols as usize, lay.hidden);
    assert_eq!(e.down.rows as usize, lay.hidden);
    assert_eq!(e.down.cols as usize, lay.inter);
    let mut err = RepackError::default();
    repack_matrix(&e.gate, &mut dst[..lay.gu_bytes], 2 * lay.chunk_h, &mut err);
    repack_matrix(&e.up, &mut dst[lay.chunk_h..lay.gu_bytes], 2 * lay.chunk_h, &mut err);
    repack_matrix(&e.down, &mut dst[lay.down_off..lay.down_off + lay.down_bytes], lay.chunk_i, &mut err);
    dst[lay.gu_bytes + lay.down_bytes..lay.record].fill(0);
    err
}

/// Dequantize a repacked matrix back to f32 (for tests / error analysis).
pub fn unpack_matrix(chunks: &[u8], rows: usize, cols: usize, rg_stride: usize) -> Vec<f32> {
    let nblk = cols / BLOCK;
    let mut out = vec![0f32; rows * cols];
    for rg in 0..rows / 8 {
        let ch = &chunks[rg * rg_stride..];
        for b in 0..nblk {
            for r in 0..8 {
                let so = nblk * TILE + (b * 8 + r) * 4;
                let s = f32::from_le_bytes(ch[so..so + 4].try_into().unwrap());
                for c in 0..BLOCK {
                    let q = ch[b * TILE + (c / 4) * 32 + r * 4 + c % 4] as i32 - 128;
                    out[(rg * 8 + r) * cols + b * BLOCK + c] = q as f32 * s;
                }
            }
        }
    }
    out
}

// ───────────────────────────── storage ─────────────────────────────

/// 4096-aligned heap buffer.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}
impl AlignedBuf {
    pub fn zeroed(len: usize) -> Self {
        let lay = std::alloc::Layout::from_size_align(len.max(4096), 4096).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(lay) };
        assert!(!ptr.is_null(), "allocation of {len} bytes failed");
        Self { ptr, len }
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let lay = std::alloc::Layout::from_size_align(self.len.max(4096), 4096).unwrap();
        unsafe { std::alloc::dealloc(self.ptr, lay) };
    }
}

enum Storage {
    Heap(AlignedBuf),
    Mmap(memmap2::Mmap),
}

/// All repacked experts of a model (or a synthetic subset), in RAM or memory-mapped.
pub struct Int8Experts {
    pub layout: Int8Layout,
    pub n_layers: usize,
    pub n_experts: usize,
    data_offset: usize,
    storage: Storage,
    pub error: RepackError,
}

impl Int8Experts {
    fn base(&self) -> *const u8 {
        match &self.storage {
            Storage::Heap(b) => b.as_slice().as_ptr(),
            Storage::Mmap(m) => m.as_ptr(),
        }
    }
    /// Pointer to the repacked record of `id`.
    pub fn record(&self, id: ExpertId) -> *const u8 {
        let (l, e) = (id.layer as usize, id.expert as usize);
        assert!(l < self.n_layers && e < self.n_experts, "expert {id:?} out of range");
        unsafe { self.base().add(self.data_offset + (l * self.n_experts + e) * self.layout.record) }
    }
    pub fn record_slice(&self, id: ExpertId) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.record(id), self.layout.record) }
    }

    /// Repack every expert of `store` in memory (threads: 0 = all cores).
    pub fn from_store(store: &dyn ExpertStore, threads: usize) -> Result<Self> {
        let sl = store.layout();
        let lay = Int8Layout::new(sl.hidden, sl.inter)?;
        let (nl, ne) = (store.num_moe_layers(), store.num_experts());
        let n = nl * ne;
        let mut buf = AlignedBuf::zeroed(n * lay.record);
        let threads = if threads == 0 { std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8) } else { threads };
        let mut error = RepackError::default();
        {
            let recs: Vec<&mut [u8]> = buf.as_mut_slice().chunks_mut(lay.record).collect();
            let per = n.div_ceil(threads).max(1);
            let mut groups: Vec<Vec<(usize, &mut [u8])>> = Vec::new();
            let mut it = recs.into_iter().enumerate().peekable();
            while it.peek().is_some() {
                groups.push(it.by_ref().take(per).collect());
            }
            let errs: Vec<RepackError> = std::thread::scope(|s| {
                let hs: Vec<_> = groups
                    .into_iter()
                    .map(|g| {
                        s.spawn(move || {
                            let mut err = RepackError::default();
                            for (i, rec) in g {
                                let id = ExpertId::new(i / ne, i % ne);
                                err.merge(&repack_expert(&store.expert_host(id), &lay, rec));
                            }
                            err
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for e in &errs {
                error.merge(e);
            }
        }
        Ok(Self { layout: lay, n_layers: nl, n_experts: ne, data_offset: 0, storage: Storage::Heap(buf), error })
    }

    /// Open a repacked file. `mmap=true` maps it (page cache, lazily faulted); otherwise reads it
    /// fully into an aligned heap buffer.
    pub fn open(path: impl AsRef<Path>, mmap: bool) -> Result<Self> {
        let path = path.as_ref();
        let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut hdr = [0u8; 64];
        f.read_exact(&mut hdr)?;
        let h = parse_header(&hdr)?;
        let total = h.data_offset + h.n_layers * h.n_experts * h.layout.record;
        let flen = f.metadata()?.len() as usize;
        ensure!(flen >= total, "file truncated: {flen} < {total}");
        let storage = if mmap {
            Storage::Mmap(unsafe { memmap2::Mmap::map(&f)? })
        } else {
            let mut buf = AlignedBuf::zeroed(total - h.data_offset);
            f.seek(SeekFrom::Start(h.data_offset as u64))?;
            f.read_exact(buf.as_mut_slice())?;
            return Ok(Self {
                layout: h.layout,
                n_layers: h.n_layers,
                n_experts: h.n_experts,
                data_offset: 0,
                storage: Storage::Heap(buf),
                error: h.error,
            });
        };
        Ok(Self { layout: h.layout, n_layers: h.n_layers, n_experts: h.n_experts, data_offset: h.data_offset, storage, error: h.error })
    }

    /// Touch every page (so later compute runs at DRAM speed instead of page-fault speed).
    pub fn prefault(&self) -> u64 {
        let base = self.base();
        let len = self.data_offset + self.n_layers * self.n_experts * self.layout.record;
        let mut acc = 0u64;
        let mut off = self.data_offset;
        while off < len {
            acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(base.add(off)) } as u64);
            off += 4096;
        }
        acc
    }
}

struct Header {
    layout: Int8Layout,
    n_layers: usize,
    n_experts: usize,
    data_offset: usize,
    error: RepackError,
}

fn header_bytes(lay: &Int8Layout, n_layers: usize, n_experts: usize, err: &RepackError) -> Vec<u8> {
    let mut h = Vec::with_capacity(HEADER_BYTES);
    h.extend_from_slice(MAGIC);
    h.extend_from_slice(&VERSION.to_le_bytes());
    h.extend_from_slice(&(lay.hidden as u32).to_le_bytes());
    h.extend_from_slice(&(lay.inter as u32).to_le_bytes());
    h.extend_from_slice(&(n_layers as u32).to_le_bytes());
    h.extend_from_slice(&(n_experts as u32).to_le_bytes());
    h.extend_from_slice(&(lay.record as u64).to_le_bytes());
    h.extend_from_slice(&(HEADER_BYTES as u64).to_le_bytes());
    h.extend_from_slice(&err.rel_frobenius().to_le_bytes());
    h.extend_from_slice(&err.worst_matrix_rel.to_le_bytes());
    h.resize(HEADER_BYTES, 0);
    h
}

fn parse_header(h: &[u8]) -> Result<Header> {
    if &h[0..8] != MAGIC {
        bail!("not a moe-cpu INT8 expert file");
    }
    let u32_at = |o: usize| u32::from_le_bytes(h[o..o + 4].try_into().unwrap()) as usize;
    let u64_at = |o: usize| u64::from_le_bytes(h[o..o + 8].try_into().unwrap()) as usize;
    let f64_at = |o: usize| f64::from_le_bytes(h[o..o + 8].try_into().unwrap());
    ensure!(u32_at(8) as u32 == VERSION, "unsupported version");
    let layout = Int8Layout::new(u32_at(12), u32_at(16))?;
    ensure!(u64_at(28) == layout.record, "record size mismatch");
    let mean = f64_at(44);
    let error = RepackError { worst_matrix_rel: f64_at(52), sum_sq_err: mean * mean, sum_sq_ref: 1.0, ..Default::default() };
    Ok(Header { layout, n_layers: u32_at(20), n_experts: u32_at(24), data_offset: u64_at(36), error })
}

/// Summary of an offline repack run.
#[derive(Debug, Clone)]
pub struct RepackReport {
    pub experts: usize,
    pub bytes_written: u64,
    pub seconds: f64,
    pub error: RepackError,
}

/// Offline tool core: repack all experts of `store` into one file at `path`.
/// Works in batches (`batch` experts in parallel) so RAM stays at ~batch * 3.2 MB.
pub fn repack_store_to_file(
    store: &dyn ExpertStore,
    path: impl AsRef<Path>,
    batch: usize,
    mut progress: impl FnMut(usize, usize),
) -> Result<RepackReport> {
    let t0 = std::time::Instant::now();
    let sl = store.layout();
    let lay = Int8Layout::new(sl.hidden, sl.inter)?;
    let (nl, ne) = (store.num_moe_layers(), store.num_experts());
    let n = nl * ne;
    let path = path.as_ref();
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension("partial");
    let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
    f.write_all(&header_bytes(&lay, nl, ne, &RepackError::default()))?;
    let batch = batch.max(1);
    let mut buf = AlignedBuf::zeroed(batch * lay.record);
    let mut error = RepackError::default();
    let mut done = 0;
    while done < n {
        let cnt = batch.min(n - done);
        let errs: Vec<RepackError> = std::thread::scope(|s| {
            let hs: Vec<_> = buf.as_mut_slice()[..cnt * lay.record]
                .chunks_mut(lay.record)
                .enumerate()
                .map(|(k, rec)| {
                    let i = done + k;
                    s.spawn(move || repack_expert(&store.expert_host(ExpertId::new(i / ne, i % ne)), &lay, rec))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for e in &errs {
            error.merge(e);
        }
        f.write_all(&buf.as_slice()[..cnt * lay.record])?;
        done += cnt;
        progress(done, n);
    }
    let mut file = f.into_inner().map_err(|e| e.into_error())?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header_bytes(&lay, nl, ne, &error))?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp, path)?;
    Ok(RepackReport {
        experts: n,
        bytes_written: (HEADER_BYTES + n * lay.record) as u64,
        seconds: t0.elapsed().as_secs_f64(),
        error,
    })
}
