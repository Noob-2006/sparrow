//! KV block tiers: VRAM hot slot pool, pinned-RAM warm slot pool, NVMe cold files.
//!
//! Block payload (one sequence x one layer x 64 tokens):
//!   [K fp8 64x2x256][V fp8 64x2x256][K scale f32 64x2][V scale f32 64x2]  = HOT_BYTES (66,560)
//!   [raw indexer keys bf16 64x128]                                          = RAW_BYTES (16,384)
//! Hot (VRAM) slots, warm (pinned RAM) slots and NVMe spill records hold only the HOT part. The raw indexer
//! keys are only needed to rebuild the compression tail after a deep `truncate` / for `persist_prefix`, so
//! (round 2c) they live in a separate NVMe raw-key file (`ColdStore::write_raw`), never in RAM: 20 % more
//! blocks per GB of pinned RAM. Prefix files keep the full BLOCK_BYTES payload per block.
//! Round 3: the HOT part depends on the K/V format (`KvFormat::hot_bytes`: FP8 66,560 B, tq4 33,792 B, ...);
//! the constants below are the FP8 values, the pools take their slot size at construction.
use anyhow::{anyhow, bail, Context, Result};
use moe_api::{DeviceBuffer, PinnedBuffer, SeqId};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

pub const BT: usize = 64;
pub const HOT_BYTES: usize = 2 * BT * 2 * 256 + 2 * BT * 2 * 4;
pub const RAW_BYTES: usize = BT * 128 * 2;
pub const BLOCK_BYTES: usize = HOT_BYTES + RAW_BYTES;
/// bytes of a warm (pinned RAM) slot and of an NVMe spill record: the HOT part only
pub const WARM_BYTES: usize = HOT_BYTES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockRef {
    pub seq: SeqId,
    pub layer: u16,
    pub block: u32,
}

/// CLOCK replacement over a fixed set of slots.
pub struct Clock {
    pub owner: Vec<Option<BlockRef>>,
    pub refbit: Vec<bool>,
    pub free: Vec<u32>,
    hand: usize,
}
impl Clock {
    pub fn new(n: usize) -> Self {
        Self { owner: vec![None; n], refbit: vec![false; n], free: (0..n as u32).rev().collect(), hand: 0 }
    }
    pub fn len(&self) -> usize {
        self.owner.len()
    }
    pub fn used(&self) -> usize {
        self.owner.len() - self.free.len()
    }
    pub fn take_free(&mut self, r: BlockRef) -> Option<u32> {
        let s = self.free.pop()?;
        self.owner[s as usize] = Some(r);
        self.refbit[s as usize] = true;
        Some(s)
    }
    pub fn release(&mut self, s: u32) {
        debug_assert!(self.owner[s as usize].is_some());
        self.owner[s as usize] = None;
        self.free.push(s);
    }
    pub fn touch(&mut self, s: u32) {
        self.refbit[s as usize] = true;
    }
    /// Find a victim slot among occupied, evictable slots (second-chance). Does not modify ownership.
    pub fn victim(&mut self, mut evictable: impl FnMut(u32, BlockRef) -> bool) -> Option<u32> {
        let n = self.owner.len();
        if n == 0 {
            return None;
        }
        for _ in 0..(2 * n + 1) {
            let s = self.hand;
            self.hand = (self.hand + 1) % n;
            if let Some(r) = self.owner[s] {
                if !evictable(s as u32, r) {
                    continue;
                }
                if self.refbit[s] {
                    self.refbit[s] = false;
                    continue;
                }
                return Some(s as u32);
            }
        }
        None
    }
}

pub struct HotPool {
    pub buf: Option<DeviceBuffer>,
    pub clock: Clock,
    /// slot bytes (format dependent)
    pub slot: usize,
}
impl HotPool {
    pub fn new(n: usize, slot: usize) -> Result<Self> {
        let buf = if n > 0 { Some(DeviceBuffer::new(n * slot).context("hot KV pool")?) } else { None };
        Ok(Self { buf, clock: Clock::new(n), slot })
    }
    pub fn ptr(&self, s: u32) -> u64 {
        self.buf.as_ref().unwrap().ptr().0 + (s as u64) * self.slot as u64
    }
    pub fn bytes(&self) -> usize {
        self.clock.len() * self.slot
    }
}

pub struct WarmPool {
    chunks: Vec<PinnedBuffer>,
    dev: Vec<u64>,
    per_chunk: usize,
    pub clock: Clock,
    /// write-back epoch of the data in each slot (see SparseAttention::wb_epoch)
    pub epoch: Vec<u64>,
    /// slot bytes (format dependent)
    pub slot: usize,
}
impl WarmPool {
    pub fn new(n: usize, per_chunk: usize, slot: usize) -> Result<Self> {
        let per_chunk = per_chunk.max(1);
        let mut chunks = Vec::new();
        let mut dev = Vec::new();
        let mut left = n;
        while left > 0 {
            let k = left.min(per_chunk);
            let b = PinnedBuffer::new(k * slot).map_err(|e| anyhow!("pinned warm KV chunk ({} MB): {e}", k * slot >> 20))?;
            dev.push(crate::ffi::host_dev_ptr(b.as_ptr())?);
            chunks.push(b);
            left -= k;
        }
        Ok(Self { chunks, dev, per_chunk, clock: Clock::new(n), epoch: vec![0; n], slot })
    }
    pub fn host(&self, s: u32) -> *mut u8 {
        let (c, i) = (s as usize / self.per_chunk, s as usize % self.per_chunk);
        unsafe { self.chunks[c].as_ptr().add(i * self.slot) }
    }
    pub fn slice(&self, s: u32) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host(s), self.slot) }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn slice_mut(&self, s: u32) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host(s), self.slot) }
    }
    /// device-usable (zero-copy) address of the slot
    pub fn dev(&self, s: u32) -> u64 {
        let (c, i) = (s as usize / self.per_chunk, s as usize % self.per_chunk);
        self.dev[c] + (i * self.slot) as u64
    }
    pub fn bytes(&self) -> usize {
        self.clock.len() * self.slot
    }
}

pub struct ColdFile {
    pub file: File,
    pub path: PathBuf,
    pub delete_on_drop: bool,
}
impl Drop for ColdFile {
    fn drop(&mut self) {
        if self.delete_on_drop {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(windows)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        let n = f.seek_read(&mut buf[done..], off + done as u64)?;
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"));
        }
        done += n;
    }
    Ok(())
}
#[cfg(windows)]
fn pwrite(f: &File, buf: &[u8], off: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        done += f.seek_write(&buf[done..], off + done as u64)?;
    }
    Ok(())
}
#[cfg(unix)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, off)
}
#[cfg(unix)]
fn pwrite(f: &File, buf: &[u8], off: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.write_all_at(buf, off)
}

/// NVMe tier: one spill file (WARM_BYTES records with a free list), one raw-indexer-key file (RAW_BYTES
/// records with a free list) plus read-only prefix files.
pub struct ColdStore {
    pub files: Vec<Option<ColdFile>>,
    spill: Option<usize>,
    free: Vec<u64>,
    next: u64,
    raw: Option<usize>,
    raw_free: Vec<u64>,
    raw_next: u64,
    dir: PathBuf,
    pub bytes_written: u64,
    pub bytes_read: u64,
    /// spill record bytes (= the format's hot bytes)
    rec: usize,
}
impl ColdStore {
    pub fn new(dir: &Path, rec: usize) -> Self {
        Self { files: Vec::new(), spill: None, free: Vec::new(), next: 0, raw: None, raw_free: Vec::new(), raw_next: 0, dir: dir.to_path_buf(), bytes_written: 0, bytes_read: 0, rec }
    }
    fn new_file(&mut self, kind: &str) -> Result<usize> {
        std::fs::create_dir_all(&self.dir)?;
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = self.dir.join(format!(
            "kv_{kind}_{}_{}.bin",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).with_context(|| format!("{path:?}"))?;
        self.files.push(Some(ColdFile { file, path, delete_on_drop: true }));
        Ok(self.files.len() - 1)
    }
    fn spill_id(&mut self) -> Result<usize> {
        if let Some(i) = self.spill {
            return Ok(i);
        }
        let i = self.new_file("spill")?;
        self.spill = Some(i);
        Ok(i)
    }
    /// Spill the HOT part (`data[..rec]`) of a block.
    pub fn write_block(&mut self, data: &[u8]) -> Result<(u32, u64)> {
        let id = self.spill_id()?;
        let rec = self.rec;
        let off = self.free.pop().unwrap_or_else(|| {
            let o = self.next;
            self.next += rec as u64;
            o
        });
        pwrite(&self.files[id].as_ref().unwrap().file, &data[..rec], off)?;
        self.bytes_written += rec as u64;
        Ok((id as u32, off))
    }
    /// Store the raw indexer keys (`data[..RAW_BYTES]`) of a block in the raw-key file.
    pub fn write_raw(&mut self, data: &[u8]) -> Result<(u32, u64)> {
        let id = match self.raw {
            Some(i) => i,
            None => {
                let i = self.new_file("raw")?;
                self.raw = Some(i);
                i
            }
        };
        let off = self.raw_free.pop().unwrap_or_else(|| {
            let o = self.raw_next;
            self.raw_next += RAW_BYTES as u64;
            o
        });
        pwrite(&self.files[id].as_ref().unwrap().file, &data[..RAW_BYTES], off)?;
        self.bytes_written += RAW_BYTES as u64;
        Ok((id as u32, off))
    }
    pub fn free_raw(&mut self, loc: (u32, u64)) {
        if Some(loc.0 as usize) == self.raw {
            self.raw_free.push(loc.1);
        }
    }
    pub fn read(&self, loc: (u32, u64), buf: &mut [u8]) -> Result<()> {
        let f = self.files[loc.0 as usize].as_ref().ok_or_else(|| anyhow!("cold file closed"))?;
        pread(&f.file, buf, loc.1)?;
        Ok(())
    }
    pub fn file(&self, id: u32) -> &File {
        &self.files[id as usize].as_ref().unwrap().file
    }
    pub fn free(&mut self, loc: (u32, u64)) {
        if Some(loc.0 as usize) == self.spill {
            self.free.push(loc.1);
        }
    }
    pub fn open_readonly(&mut self, path: &Path) -> Result<u32> {
        let file = File::open(path).with_context(|| format!("{path:?}"))?;
        self.files.push(Some(ColdFile { file, path: path.to_path_buf(), delete_on_drop: false }));
        Ok((self.files.len() - 1) as u32)
    }
    pub fn spill_bytes(&self) -> u64 {
        self.next - self.free.len() as u64 * self.rec as u64
    }
    pub fn raw_bytes(&self) -> u64 {
        self.raw_next - self.raw_free.len() as u64 * RAW_BYTES as u64
    }
}

pub fn read_at(f: &File, buf: &mut [u8], off: u64) -> Result<()> {
    pread(f, buf, off)?;
    Ok(())
}
pub fn write_at(f: &File, buf: &[u8], off: u64) -> Result<()> {
    pwrite(f, buf, off)?;
    Ok(())
}

pub fn check_layout() -> Result<()> {
    let hb = unsafe { crate::ffi::moe_kv_hot_bytes() } as usize;
    if hb != HOT_BYTES {
        bail!("HOT_BYTES mismatch: cuda {hb} vs rust {HOT_BYTES}");
    }
    for f in crate::tq::KvFormat::ALL {
        let (k, v) = f.bits();
        let c = unsafe { crate::ffi::moe_kv_hot_bytes_fmt(k as i32, v as i32) } as usize;
        if c != f.hot_bytes() {
            bail!("{f}: hot bytes cuda {c} vs rust {}", f.hot_bytes());
        }
    }
    if crate::tq::KvFormat::Fp8.hot_bytes() != HOT_BYTES {
        bail!("FP8 format size");
    }
    Ok(())
}
