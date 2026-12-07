//! Direct (unbuffered) random-read engine.
//!
//! Windows: `CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)` + one I/O completion port per engine,
//! `ReadFile` with OVERLAPPED into page-aligned (VirtualAlloc) buffers, `GetQueuedCompletionStatusEx` to reap
//! completions in bulk, keeping up to `qd` reads in flight. Offsets and sizes must be multiples of the volume's
//! logical sector size (512 B on the XPG MARS 980 Blade; its physical sector is 4 KiB).
//! An engine is used by one thread at a time (`&mut self`); the store runs several engines on several threads.
//!
//! Non-Windows: a portable positional-read fallback so the crate still builds.
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct IoOptions {
    /// Bytes per read (multiple of the logical sector size).
    pub read_size: usize,
    /// Max reads in flight.
    pub qd: usize,
    /// FILE_FLAG_NO_BUFFERING (bypass the OS page cache). false = buffered overlapped reads (for comparison).
    pub unbuffered: bool,
    /// Busy-poll the completion port instead of sleeping in it (lower latency at low QD, burns a core while
    /// reads are in flight).
    pub poll: bool,
}
impl Default for IoOptions {
    fn default() -> Self {
        Self { read_size: 512, qd: 64, unbuffered: true, poll: false }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct IoRunStats {
    pub reads: u64,
    pub bytes: u64,
    pub secs: f64,
}

/// Page-aligned heap buffer.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for AlignedBuf {}
impl AlignedBuf {
    pub fn new(len: usize) -> Result<Self> {
        let len = len.max(4096).next_multiple_of(4096);
        #[cfg(windows)]
        let ptr = unsafe {
            use windows_sys::Win32::System::Memory::*;
            VirtualAlloc(std::ptr::null(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8
        };
        #[cfg(not(windows))]
        let ptr = unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(len, 4096).unwrap()) };
        ensure!(!ptr.is_null(), "aligned alloc of {len} bytes failed");
        Ok(Self { ptr, len })
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            windows_sys::Win32::System::Memory::VirtualFree(self.ptr as _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
        }
        #[cfg(not(windows))]
        unsafe {
            std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, 4096).unwrap())
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::*;
    use windows_sys::Win32::Storage::FileSystem::*;
    use windows_sys::Win32::System::IO::*;

    pub struct IoEngine {
        file: HANDLE,
        iocp: HANDLE,
        opts: IoOptions,
        sector: usize,
        phys_sector: usize,
        file_len: u64,
        bufs: AlignedBuf,
        ovl: Box<[OVERLAPPED]>,
        slot_req: Vec<usize>,
        slot_t0: Vec<Instant>,
        free: Vec<usize>,
        entries: Vec<OVERLAPPED_ENTRY>,
    }
    unsafe impl Send for IoEngine {}

    impl IoEngine {
        pub fn open(path: &Path, opts: IoOptions) -> Result<Self> {
            ensure!(opts.qd >= 1 && opts.read_size >= 512);
            let w: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
            let mut flags = FILE_FLAG_OVERLAPPED;
            if opts.unbuffered {
                flags |= FILE_FLAG_NO_BUFFERING;
            }
            let file = unsafe {
                CreateFileW(w.as_ptr(), GENERIC_READ, FILE_SHARE_READ, std::ptr::null(), OPEN_EXISTING, flags, std::ptr::null_mut())
            };
            if file == INVALID_HANDLE_VALUE {
                bail!("CreateFileW({}) failed: {}", path.display(), std::io::Error::last_os_error());
            }
            let iocp = unsafe { CreateIoCompletionPort(file, std::ptr::null_mut(), FILE_KEY, 1) };
            if iocp.is_null() {
                let e = std::io::Error::last_os_error();
                unsafe { CloseHandle(file) };
                bail!("CreateIoCompletionPort: {e}");
            }
            // sector sizes
            let mut si: FILE_STORAGE_INFO = unsafe { std::mem::zeroed() };
            let ok = unsafe {
                GetFileInformationByHandleEx(file, FileStorageInfo, &mut si as *mut _ as *mut _, std::mem::size_of::<FILE_STORAGE_INFO>() as u32)
            };
            let (sector, phys_sector) = if ok != 0 {
                (si.LogicalBytesPerSector as usize, si.PhysicalBytesPerSectorForPerformance as usize)
            } else {
                (4096, 4096)
            };
            let mut size: i64 = 0;
            unsafe { GetFileSizeEx(file, &mut size) };
            if opts.unbuffered {
                ensure!(opts.read_size % sector == 0, "read_size {} not a multiple of sector {}", opts.read_size, sector);
            }
            let bufs = AlignedBuf::new(opts.qd * opts.read_size)?;
            let ovl: Box<[OVERLAPPED]> = (0..opts.qd).map(|_| unsafe { std::mem::zeroed() }).collect();
            Ok(Self {
                file,
                iocp,
                opts,
                sector,
                phys_sector,
                file_len: size as u64,
                bufs,
                ovl,
                slot_req: vec![0; opts.qd],
                slot_t0: vec![Instant::now(); opts.qd],
                free: (0..opts.qd).rev().collect(),
                entries: vec![unsafe { std::mem::zeroed() }; opts.qd],
            })
        }
        pub fn sector_size(&self) -> usize {
            self.sector
        }
        pub fn physical_sector_size(&self) -> usize {
            self.phys_sector
        }
        pub fn file_len(&self) -> u64 {
            self.file_len
        }
        pub fn opts(&self) -> IoOptions {
            self.opts
        }

        fn submit(&mut self, slot: usize, off: u64) -> Result<()> {
            let o = &mut self.ovl[slot];
            *o = unsafe { std::mem::zeroed() };
            o.Anonymous.Anonymous.Offset = off as u32;
            o.Anonymous.Anonymous.OffsetHigh = (off >> 32) as u32;
            let buf = unsafe { self.bufs.as_mut_ptr().add(slot * self.opts.read_size) };
            let ok = unsafe { ReadFile(self.file, buf, self.opts.read_size as u32, std::ptr::null_mut(), o) };
            if ok == 0 {
                let e = unsafe { GetLastError() };
                if e != ERROR_IO_PENDING {
                    bail!("ReadFile @{off}: {}", std::io::Error::from_raw_os_error(e as i32));
                }
            }
            Ok(())
        }

        /// Read `read_size` bytes at each offset (aligned), up to `qd` in flight. `on_done(i, bytes)` is called
        /// once per request (in completion order) with the bytes read (may be short at EOF).
        /// If `lat_ns` is given, per-request latencies (submit -> reap) are pushed.
        pub fn run(
            &mut self,
            offsets: &[u64],
            mut on_done: impl FnMut(usize, &[u8]),
            mut lat_ns: Option<&mut Vec<u32>>,
        ) -> Result<IoRunStats> {
            let t0 = Instant::now();
            let mut next = 0usize;
            let mut inflight = 0usize;
            let mut bytes = 0u64;
            let mut err: Option<anyhow::Error> = None;
            let rs = self.opts.read_size;
            while next < offsets.len() || inflight > 0 {
                while err.is_none() && next < offsets.len() && !self.free.is_empty() {
                    let slot = self.free.pop().unwrap();
                    let off = offsets[next];
                    if self.opts.unbuffered && off % self.sector as u64 != 0 {
                        err = Some(anyhow::anyhow!("unaligned offset {off}"));
                        self.free.push(slot);
                        break;
                    }
                    self.slot_req[slot] = next;
                    if lat_ns.is_some() {
                        self.slot_t0[slot] = Instant::now();
                    }
                    match self.submit(slot, off) {
                        Ok(()) => {
                            inflight += 1;
                            next += 1;
                        }
                        Err(e) => {
                            self.free.push(slot);
                            err = Some(e);
                        }
                    }
                }
                if err.is_some() && inflight == 0 {
                    break;
                }
                if inflight == 0 {
                    continue;
                }
                let mut n = 0u32;
                let timeout = if self.opts.poll { 0 } else { u32::MAX };
                let ok = unsafe {
                    GetQueuedCompletionStatusEx(self.iocp, self.entries.as_mut_ptr(), self.entries.len() as u32, &mut n, timeout, 0)
                };
                if ok == 0 {
                    let e = unsafe { GetLastError() };
                    if self.opts.poll && e == WAIT_TIMEOUT {
                        std::hint::spin_loop();
                        continue;
                    }
                    bail!("GetQueuedCompletionStatusEx: {}", std::io::Error::from_raw_os_error(e as i32));
                }
                let base = self.ovl.as_ptr() as usize;
                for e in &self.entries[..n as usize] {
                    let slot = (e.lpOverlapped as usize - base) / std::mem::size_of::<OVERLAPPED>();
                    inflight -= 1;
                    let status = self.ovl[slot].Internal; // NTSTATUS
                    let got = e.dwNumberOfBytesTransferred as usize;
                    let req = self.slot_req[slot];
                    if let Some(l) = lat_ns.as_deref_mut() {
                        l.push(self.slot_t0[slot].elapsed().as_nanos().min(u32::MAX as u128) as u32);
                    }
                    if status != 0 && got == 0 && err.is_none() {
                        // 0xC0000011 = STATUS_END_OF_FILE
                        err = Some(anyhow::anyhow!("read #{req} @{} failed: NTSTATUS {:#x}", offsets[req], status));
                    } else {
                        bytes += got as u64;
                        let b = &self.bufs.as_slice()[slot * rs..slot * rs + got];
                        on_done(req, b);
                    }
                    self.free.push(slot);
                }
            }
            if let Some(e) = err {
                return Err(e);
            }
            Ok(IoRunStats { reads: offsets.len() as u64, bytes, secs: t0.elapsed().as_secs_f64() })
        }
    }

    // ---- event-loop primitives (used by the store's I/O threads; do not mix with `run` on one engine) ----
    impl IoEngine {
        pub fn free_slots(&self) -> usize {
            self.free.len()
        }
        pub fn in_flight(&self) -> usize {
            self.opts.qd - self.free.len()
        }
        /// Start one read; returns its slot.
        pub fn submit_one(&mut self, off: u64) -> Result<usize> {
            let slot = self.free.pop().context("no free I/O slot")?;
            if let Err(e) = self.submit(slot, off) {
                self.free.push(slot);
                return Err(e);
            }
            Ok(slot)
        }
        /// A handle other threads use to post messages into this engine's completion port.
        pub fn poster(&self) -> Poster {
            Poster(self.iocp as usize)
        }
        /// Wait up to `wait_ms` (0 = poll, u32::MAX = forever) for completed reads and posted messages.
        /// Reads: `on_read(slot, bytes, ok)` (the slot is free again afterwards). Messages: `on_msg(key, ptr)`.
        pub fn wait_events(
            &mut self,
            wait_ms: u32,
            mut on_read: impl FnMut(usize, &[u8], bool),
            mut on_msg: impl FnMut(usize, usize),
        ) -> Result<usize> {
            let mut n = 0u32;
            let ok = unsafe {
                GetQueuedCompletionStatusEx(self.iocp, self.entries.as_mut_ptr(), self.entries.len() as u32, &mut n, wait_ms, 0)
            };
            if ok == 0 {
                let e = unsafe { GetLastError() };
                if e == WAIT_TIMEOUT {
                    return Ok(0);
                }
                bail!("GetQueuedCompletionStatusEx: {}", std::io::Error::from_raw_os_error(e as i32));
            }
            let base = self.ovl.as_ptr() as usize;
            let rs = self.opts.read_size;
            for i in 0..n as usize {
                let e = self.entries[i];
                if e.lpCompletionKey != FILE_KEY {
                    on_msg(e.lpCompletionKey, e.lpOverlapped as usize);
                    continue;
                }
                let slot = (e.lpOverlapped as usize - base) / std::mem::size_of::<OVERLAPPED>();
                let got = e.dwNumberOfBytesTransferred as usize;
                let okr = !(self.ovl[slot].Internal != 0 && got == 0);
                on_read(slot, &self.bufs.as_slice()[slot * rs..slot * rs + got], okr);
                self.free.push(slot);
            }
            Ok(n as usize)
        }
    }

    pub const FILE_KEY: usize = 1;

    /// Posts (key, pointer-sized payload) messages to an engine's completion port. Keys must be >= 2.
    #[derive(Clone, Copy)]
    pub struct Poster(usize);
    impl Poster {
        pub fn post(&self, key: usize, payload: usize) -> Result<()> {
            assert!(key != FILE_KEY);
            let ok = unsafe { PostQueuedCompletionStatus(self.0 as HANDLE, 0, key, payload as *mut OVERLAPPED) };
            ensure!(ok != 0, "PostQueuedCompletionStatus: {}", std::io::Error::last_os_error());
            Ok(())
        }
    }

    impl Drop for IoEngine {
        fn drop(&mut self) {
            unsafe {
                CancelIo(self.file);
                CloseHandle(self.file);
                CloseHandle(self.iocp);
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;
    use std::os::unix::fs::FileExt;
    pub struct IoEngine {
        f: std::fs::File,
        opts: IoOptions,
        buf: Vec<u8>,
        file_len: u64,
        done: Vec<(usize, Vec<u8>)>,
    }
    impl IoEngine {
        pub fn open(path: &Path, opts: IoOptions) -> Result<Self> {
            let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
            let file_len = f.metadata()?.len();
            Ok(Self { f, opts, buf: vec![0; opts.read_size], file_len, done: vec![] })
        }
        pub fn sector_size(&self) -> usize {
            512
        }
        pub fn physical_sector_size(&self) -> usize {
            4096
        }
        pub fn file_len(&self) -> u64 {
            self.file_len
        }
        pub fn opts(&self) -> IoOptions {
            self.opts
        }
        pub fn run(&mut self, offsets: &[u64], mut on_done: impl FnMut(usize, &[u8]), mut lat_ns: Option<&mut Vec<u32>>) -> Result<IoRunStats> {
            let t0 = Instant::now();
            let mut bytes = 0;
            for (i, &o) in offsets.iter().enumerate() {
                let t = Instant::now();
                let n = self.f.read_at(&mut self.buf, o)?;
                bytes += n as u64;
                if let Some(l) = lat_ns.as_deref_mut() {
                    l.push(t.elapsed().as_nanos() as u32);
                }
                on_done(i, &self.buf[..n]);
            }
            Ok(IoRunStats { reads: offsets.len() as u64, bytes, secs: t0.elapsed().as_secs_f64() })
        }
    }
}

pub use imp::IoEngine;
#[cfg(windows)]
pub use imp::{Poster, FILE_KEY};

#[allow(unused_imports)]
use Context as _;
