//! Pinned FP8 expert store: ONE copy of all 41x256 routed experts in page-locked host RAM, in the
//! canonical `ExpertSlotLayout` (one record per expert).
//!
//! File format (`experts_fp8.bin`, built once by `moe-pack` from the checkpoint):
//!   [4096 B header][record 0][record 1]...   record i = expert (layer = i / E, expert = i % E)
//!   record size = ExpertSlotLayout::total (3,146,496 B), file padded to a 4 KiB multiple.
//! At startup the whole file is read with unbuffered I/O (no page-cache copy) into one VirtualAlloc
//! region, which is then registered with `cudaHostRegister`, so:
//!   * the CPU backend (M2 FP8-direct) computes straight from the records,
//!   * the GPU cache (M3) can DMA a record without staging (`host_record`).
use anyhow::{Context, Result, anyhow, bail, ensure};
use moe_api::{ExpertHost, ExpertId, ExpertSlotLayout, ExpertStore, PinnedBuffer};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

pub const MAGIC: &[u8; 8] = b"MOEXFP8\x01";
pub const HEADER: usize = 4096;
const ALIGN: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackHeader {
    pub version: u32,
    pub n_layers: u32,
    pub n_experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub record: u64,
    pub complete: u32,
}

impl PackHeader {
    pub fn encode(&self) -> Vec<u8> {
        let mut b = vec![0u8; HEADER];
        b[..8].copy_from_slice(MAGIC);
        let mut o = 8;
        for v in [self.version, self.n_layers, self.n_experts, self.hidden, self.inter] {
            b[o..o + 4].copy_from_slice(&v.to_le_bytes());
            o += 4;
        }
        b[o..o + 8].copy_from_slice(&self.record.to_le_bytes());
        o += 8;
        b[o..o + 4].copy_from_slice(&self.complete.to_le_bytes());
        b
    }
    pub fn decode(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= 40 && &b[..8] == MAGIC, "not a moe-engine expert pack (bad magic)");
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        Ok(Self {
            version: u(8),
            n_layers: u(12),
            n_experts: u(16),
            hidden: u(20),
            inter: u(24),
            record: u64::from_le_bytes(b[28..36].try_into().unwrap()),
            complete: u(36),
        })
    }
    pub fn n_records(&self) -> usize {
        self.n_layers as usize * self.n_experts as usize
    }
    pub fn file_len(&self) -> usize {
        (HEADER + self.n_records() * self.record as usize).div_ceil(ALIGN) * ALIGN
    }
}

pub fn read_header(path: &Path) -> Result<PackHeader> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut b = vec![0u8; HEADER];
    f.read_exact(&mut b)?;
    PackHeader::decode(&b)
}

/// Build the pack file from any `ExpertStore` (normally M1's checkpoint store over the safetensors mmap).
pub fn pack_to_file(src: &dyn ExpertStore, path: &Path, progress: bool) -> Result<PackHeader> {
    use rayon::prelude::*;
    let lay = src.layout();
    let hdr = PackHeader {
        version: 1,
        n_layers: src.num_moe_layers() as u32,
        n_experts: src.num_experts() as u32,
        hidden: lay.hidden as u32,
        inter: lay.inter as u32,
        record: lay.total as u64,
        complete: 0,
    };
    let tmp = path.with_extension("bin.partial");
    let mut f = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    f.write_all(&hdr.encode())?;
    let n = hdr.n_records();
    let batch = 64usize;
    let t0 = Instant::now();
    let mut buf = vec![0u8; batch * lay.total];
    let ne = hdr.n_experts as usize;
    let mut i = 0;
    while i < n {
        let m = (n - i).min(batch);
        buf[..m * lay.total].par_chunks_mut(lay.total).enumerate().for_each(|(j, dst)| {
            let r = i + j;
            src.pack_expert(ExpertId::new(r / ne, r % ne), dst);
        });
        f.write_all(&buf[..m * lay.total])?;
        i += m;
        if progress && (i % 1024 == 0 || i == n) {
            let s = t0.elapsed().as_secs_f64();
            eprintln!("[moe-pack] {i}/{n} experts, {:.1} GB, {:.2} GB/s", (i * lay.total) as f64 / 1e9, (i * lay.total) as f64 / 1e9 / s);
        }
    }
    let len = (HEADER + n * lay.total) as u64;
    let padded = hdr.file_len() as u64;
    if padded > len {
        f.write_all(&vec![0u8; (padded - len) as usize])?;
    }
    f.sync_all()?;
    let done = PackHeader { complete: 1, ..hdr };
    f.seek(SeekFrom::Start(0))?;
    f.write_all(&done.encode())?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(done)
}

/// Page-aligned committed host memory (VirtualAlloc on Windows).
pub struct HostRegion {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for HostRegion {}
unsafe impl Sync for HostRegion {}

impl HostRegion {
    pub fn new(len: usize) -> Result<Self> {
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            let p = VirtualAlloc(std::ptr::null(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
            if p.is_null() {
                bail!("VirtualAlloc({len} B) failed: {}", std::io::Error::last_os_error());
            }
            Ok(Self { ptr: p, len })
        }
        #[cfg(not(windows))]
        {
            let layout = std::alloc::Layout::from_size_align(len, ALIGN)?;
            let p = unsafe { std::alloc::alloc_zeroed(layout) };
            ensure!(!p.is_null(), "alloc failed");
            Ok(Self { ptr: p, len })
        }
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
impl Drop for HostRegion {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            VirtualFree(self.ptr as _, 0, MEM_RELEASE);
        }
        #[cfg(not(windows))]
        unsafe {
            std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, ALIGN).unwrap());
        }
    }
}

/// Read `len` bytes of `path` from offset 0 into `dst` with unbuffered I/O on `threads` threads.
fn read_unbuffered(path: &Path, dst: *mut u8, len: usize, threads: usize) -> Result<()> {
    #[cfg(windows)]
    use std::os::windows::fs::{FileExt, OpenOptionsExt};
    const CHUNK: usize = 32 << 20;
    let n_chunks = len.div_ceil(CHUNK);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let base = dst as usize;
    let err: parking_lot::Mutex<Option<anyhow::Error>> = parking_lot::Mutex::new(None);
    std::thread::scope(|sc| {
        for _ in 0..threads.max(1) {
            sc.spawn(|| {
                let r: Result<()> = (|| {
                    let mut o = std::fs::OpenOptions::new();
                    o.read(true);
                    #[cfg(windows)]
                    o.custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING);
                    let f = o.open(path)?;
                    loop {
                        let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if c >= n_chunks {
                            return Ok(());
                        }
                        let off = c * CHUNK;
                        let n = (len - off).min(CHUNK);
                        let buf = unsafe { std::slice::from_raw_parts_mut((base + off) as *mut u8, n) };
                        let mut got = 0;
                        while got < n {
                            #[cfg(windows)]
                            let k = f.seek_read(&mut buf[got..], (off + got) as u64)?;
                            #[cfg(not(windows))]
                            let k = std::os::unix::fs::FileExt::read_at(&f, &mut buf[got..], (off + got) as u64)?;
                            ensure!(k > 0, "unexpected EOF at {}", off + got);
                            got += k;
                        }
                    }
                })();
                if let Err(e) = r {
                    *err.lock() = Some(e);
                }
            });
        }
    });
    match err.into_inner() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// The pinned FP8 expert store.
pub struct PinnedExpertStore {
    region: HostRegion,
    pinned: Option<PinnedBuffer>,
    hdr: PackHeader,
    layout: ExpertSlotLayout,
    pub load_seconds: f64,
    pub pin_seconds: f64,
    /// expose records via `host_contiguous` (direct DMA by the GPU cache)
    pub direct_dma: bool,
}

impl PinnedExpertStore {
    /// Load the pack file into RAM and (if `pin`) register it with CUDA.
    pub fn open(path: &Path, pin: bool) -> Result<Self> {
        let hdr = read_header(path)?;
        ensure!(hdr.complete == 1, "{} is incomplete (packing was interrupted) - rerun moe-pack", path.display());
        ensure!(hdr.version == 1, "unsupported pack version {}", hdr.version);
        let layout = ExpertSlotLayout::new(hdr.hidden as usize, hdr.inter as usize);
        ensure!(layout.total as u64 == hdr.record, "record size mismatch");
        let flen = std::fs::metadata(path)?.len() as usize;
        ensure!(flen >= hdr.file_len(), "{} is truncated ({flen} < {})", path.display(), hdr.file_len());
        let len = hdr.file_len();
        let region = HostRegion::new(len)?;
        let t0 = Instant::now();
        read_unbuffered(path, region.as_ptr(), len, 8)?;
        let load_seconds = t0.elapsed().as_secs_f64();
        let back = PackHeader::decode(unsafe { std::slice::from_raw_parts(region.as_ptr(), HEADER) })?;
        ensure!(back == hdr, "header changed while reading");
        let t1 = Instant::now();
        let pinned = if pin {
            Some(unsafe { PinnedBuffer::register(region.as_ptr(), len) }.map_err(|e| anyhow!("cudaHostRegister of {:.1} GB failed: {e}", len as f64 / 1e9))?)
        } else {
            None
        };
        Ok(Self { region, pinned, hdr, layout, load_seconds, pin_seconds: t1.elapsed().as_secs_f64(), direct_dma: true })
    }

    pub fn header(&self) -> &PackHeader {
        &self.hdr
    }
    pub fn bytes(&self) -> usize {
        self.region.len()
    }
    pub fn is_pinned(&self) -> bool {
        self.pinned.is_some()
    }
    /// Pointer to the packed (canonical layout) record of `id`, page-locked if `is_pinned()`.
    pub fn host_record(&self, id: ExpertId) -> *const u8 {
        let i = id.layer as usize * self.hdr.n_experts as usize + id.expert as usize;
        assert!(i < self.hdr.n_records(), "expert {id:?} out of range");
        unsafe { self.region.as_ptr().add(HEADER + i * self.layout.total) }
    }
}

impl ExpertStore for PinnedExpertStore {
    fn expert_host(&self, id: ExpertId) -> ExpertHost {
        unsafe { self.layout.host_view(self.host_record(id)) }
    }
    fn pack_expert(&self, id: ExpertId, dst: &mut [u8]) {
        let n = self.layout.total;
        assert!(dst.len() >= n);
        unsafe { std::ptr::copy_nonoverlapping(self.host_record(id), dst.as_mut_ptr(), n) };
    }
    fn layout(&self) -> ExpertSlotLayout {
        self.layout
    }
    fn num_moe_layers(&self) -> usize {
        self.hdr.n_layers as usize
    }
    fn num_experts(&self) -> usize {
        self.hdr.n_experts as usize
    }
    fn host_contiguous(&self, id: ExpertId) -> Option<*const u8> {
        if self.pinned.is_some() && self.direct_dma { Some(self.host_record(id)) } else { None }
    }
}
