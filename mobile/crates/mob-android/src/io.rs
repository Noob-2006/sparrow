//! UFS-friendly flash IO for expert / Engram / cold-KV reads ("flash is home").
//!
//! * [`FlashFile`] opens a file for **direct** reads (Linux/Android `O_DIRECT`, Windows `FILE_FLAG_NO_BUFFERING`)
//!   so expert bytes go UFS -> DMA -> the expert-cache arena without polluting the page cache (which on Android
//!   would otherwise double the RAM footprint and get the app killed by lmkd), or buffered with
//!   `posix_fadvise(RANDOM)` (no readahead waste on 1-3 MB random reads) as the fallback.
//! * Direct IO needs 4 KiB-aligned file offset, length and destination. [`FlashFile::read_expert`] reads the
//!   aligned superset straight into an aligned arena slot and returns where the payload starts (no bounce copy).
//! * [`IoPool`] is a fixed pool of reader threads doing positioned reads (`pread`) - the shipping path, since
//!   Android's app seccomp/SELinux policy denies `io_uring` to apps (see [`io_uring_probe`]). UFS 4.x needs a
//!   queue depth of ~8-32 outstanding 128 KiB+ requests to reach its sequential-class bandwidth on random 1-3 MB
//!   reads; we split each expert read into `chunk` sized requests across the pool.
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;

pub const ALIGN: usize = 4096;

pub struct FlashFile {
    pub file: File,
    pub direct: bool,
    pub len: u64,
}

impl FlashFile {
    /// Open read-only. `direct` requests O_DIRECT / NO_BUFFERING; falls back to buffered + fadvise(RANDOM).
    pub fn open(path: &Path, direct: bool) -> io::Result<FlashFile> {
        let mut used_direct = false;
        let file = if direct {
            match open_direct(path) {
                Ok(f) => {
                    used_direct = true;
                    f
                }
                Err(_) => File::open(path)?,
            }
        } else {
            File::open(path)?
        };
        let len = file.metadata()?.len();
        let ff = FlashFile { file, direct: used_direct, len };
        if !used_direct {
            ff.advise_random();
        }
        Ok(ff)
    }

    /// posix_fadvise(RANDOM): disable kernel readahead for the scattered expert reads.
    pub fn advise_random(&self) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            use std::os::unix::io::AsRawFd;
            libc::posix_fadvise(self.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
        }
    }
    /// Hint an upcoming read (prefetch of a predicted expert in buffered mode): POSIX_FADV_WILLNEED.
    pub fn advise_willneed(&self, off: u64, len: usize) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            use std::os::unix::io::AsRawFd;
            libc::posix_fadvise(self.file.as_raw_fd(), off as i64, len as i64, libc::POSIX_FADV_WILLNEED);
        }
        let _ = (off, len);
    }
    /// Drop cached pages of a range (after a buffered read was consumed into the arena).
    pub fn advise_dontneed(&self, off: u64, len: usize) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            use std::os::unix::io::AsRawFd;
            libc::posix_fadvise(self.file.as_raw_fd(), off as i64, len as i64, libc::POSIX_FADV_DONTNEED);
        }
        let _ = (off, len);
    }

    pub fn read_at(&self, off: u64, dst: &mut [u8]) -> io::Result<usize> {
        let mut done = 0;
        while done < dst.len() {
            let n = pread(&self.file, &mut dst[done..], off + done as u64)?;
            if n == 0 {
                break;
            }
            done += n;
        }
        Ok(done)
    }

    /// Read `len` payload bytes at file offset `off` into `slot` (which must be ALIGN-aligned and at least
    /// `slot_len(off, len)` bytes). Returns the payload offset inside `slot`. In direct mode the read is the
    /// aligned superset (no bounce buffer); in buffered mode the payload lands at slot[0].
    pub fn read_expert(&self, off: u64, len: usize, slot: &mut [u8]) -> io::Result<usize> {
        if !self.direct {
            self.read_at(off, &mut slot[..len])?;
            return Ok(0);
        }
        assert_eq!(slot.as_ptr() as usize % ALIGN, 0, "slot must be {ALIGN}-aligned for O_DIRECT");
        let a0 = off & !(ALIGN as u64 - 1);
        let head = (off - a0) as usize;
        let mut total = (head + len).div_ceil(ALIGN) * ALIGN;
        if a0 + total as u64 > self.len {
            // the tail of the file: O_DIRECT allows a short read at EOF as long as the request is aligned
            total = total.min(slot.len());
        }
        let n = self.read_at(a0, &mut slot[..total])?;
        if n < head + len {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short direct read"));
        }
        Ok(head)
    }
}

/// Slot size needed by [`FlashFile::read_expert`] for a payload of `len` bytes at any offset.
pub fn slot_len(len: usize) -> usize {
    (len + 2 * ALIGN).div_ceil(ALIGN) * ALIGN
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path)
}
#[cfg(windows)]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path)
}
#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
fn open_direct(path: &Path) -> io::Result<File> {
    File::open(path)
}

#[cfg(unix)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    f.read_at(buf, off)
}
#[cfg(windows)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    f.seek_read(buf, off)
}

/// 4 KiB-aligned heap buffer (stand-in for an arena slot in tests; the real arena is a backend HostShared Buf).
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}
impl AlignedBuf {
    pub fn new(len: usize) -> AlignedBuf {
        let l = std::alloc::Layout::from_size_align(len.max(ALIGN), ALIGN).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(l) };
        assert!(!ptr.is_null());
        AlignedBuf { ptr, len }
    }
    pub fn as_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len.max(ALIGN), ALIGN).unwrap()) }
    }
}

/// A positioned read request: read `len` bytes at `off` of `file` into `dst` (raw pointer into an arena slot
/// that stays valid until the completion is observed).
pub struct ReadReq {
    pub file: Arc<FlashFile>,
    pub off: u64,
    pub len: usize,
    pub dst: *mut u8,
    pub done: Arc<Completion>,
}
unsafe impl Send for ReadReq {}

/// Countdown completion for a split read.
pub struct Completion {
    left: Mutex<usize>,
    cv: std::sync::Condvar,
    pub err: Mutex<Option<io::Error>>,
}
impl Completion {
    pub fn new(parts: usize) -> Arc<Completion> {
        Arc::new(Completion { left: Mutex::new(parts), cv: std::sync::Condvar::new(), err: Mutex::new(None) })
    }
    fn part_done(&self, e: Option<io::Error>) {
        if let Some(e) = e {
            *self.err.lock().unwrap() = Some(e);
        }
        let mut l = self.left.lock().unwrap();
        *l -= 1;
        if *l == 0 {
            self.cv.notify_all();
        }
    }
    pub fn is_done(&self) -> bool {
        *self.left.lock().unwrap() == 0
    }
    pub fn wait(&self) -> io::Result<()> {
        let mut l = self.left.lock().unwrap();
        while *l > 0 {
            l = self.cv.wait(l).unwrap();
        }
        match self.err.lock().unwrap().take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// Thread-pool reader. Workers may be pinned to given CPUs (Android: the performance cluster, leaving the
/// prime cores for compute).
pub struct IoPool {
    tx: Option<mpsc::Sender<ReadReq>>,
    workers: Vec<thread::JoinHandle<()>>,
    pub bytes: Arc<AtomicU64>,
    pub chunk: usize,
}

impl IoPool {
    pub fn new(threads: usize, chunk: usize, pin: Option<Vec<usize>>) -> IoPool {
        let (tx, rx) = mpsc::channel::<ReadReq>();
        let rx = Arc::new(Mutex::new(rx));
        let bytes = Arc::new(AtomicU64::new(0));
        let workers = (0..threads.max(1))
            .map(|i| {
                let rx = rx.clone();
                let bytes = bytes.clone();
                let pin = pin.clone();
                thread::Builder::new()
                    .name(format!("mob-io{i}"))
                    .spawn(move || {
                        if let Some(p) = pin {
                            let _ = crate::affinity::pin_current_thread(&p);
                        }
                        loop {
                            let req = match rx.lock().unwrap().recv() {
                                Ok(r) => r,
                                Err(_) => break,
                            };
                            let dst = unsafe { std::slice::from_raw_parts_mut(req.dst, req.len) };
                            let r = req.file.read_at(req.off, dst);
                            match r {
                                Ok(n) if n == req.len => {
                                    bytes.fetch_add(n as u64, Ordering::Relaxed);
                                    req.done.part_done(None)
                                }
                                Ok(n) => req.done.part_done(Some(io::Error::new(io::ErrorKind::UnexpectedEof, format!("short read {n}/{}", req.len)))),
                                Err(e) => req.done.part_done(Some(e)),
                            }
                        }
                    })
                    .unwrap()
            })
            .collect();
        IoPool { tx: Some(tx), workers, bytes, chunk: chunk.max(ALIGN) }
    }

    /// Submit a read of `len` bytes at `off` into `dst`, split into `chunk`-sized requests (aligned so each piece
    /// stays O_DIRECT-legal when off/dst/len are aligned). Returns the completion to wait on.
    ///
    /// # Safety
    /// `dst..dst+len` must stay valid and not be accessed until the completion reports done.
    pub unsafe fn submit(&self, file: &Arc<FlashFile>, off: u64, len: usize, dst: *mut u8) -> Arc<Completion> {
        let n = len.div_ceil(self.chunk).max(1);
        let done = Completion::new(n);
        for i in 0..n {
            let o = i * self.chunk;
            let l = self.chunk.min(len - o);
            let req = ReadReq { file: file.clone(), off: off + o as u64, len: l, dst: unsafe { dst.add(o) }, done: done.clone() };
            self.tx.as_ref().unwrap().send(req).unwrap();
        }
        done
    }
}
impl Drop for IoPool {
    fn drop(&mut self) {
        self.tx.take();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Is io_uring usable here? Linux/Android only. On Android **apps** the seccomp filter traps io_uring_setup
/// with SIGSYS (process kill), so this only probes when `MOB_IO_URING=1` is set explicitly (adb-shell CLI,
/// where SELinux usually returns EACCES instead). The engine ships the [`IoPool`] path either way.
pub fn io_uring_probe() -> Result<(), String> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if std::env::var("MOB_IO_URING").as_deref() != Ok("1") {
            return Err("not probed (set MOB_IO_URING=1; never probe inside an Android app: seccomp SIGSYS)".into());
        }
        let mut params = [0u8; 120]; // struct io_uring_params
        let fd = unsafe { libc::syscall(425 /* __NR_io_uring_setup (aarch64/x86_64) */, 4u32, params.as_mut_ptr()) };
        if fd < 0 {
            return Err(format!("io_uring_setup failed: {}", io::Error::last_os_error()));
        }
        unsafe { libc::close(fd as i32) };
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        Err("io_uring: not Linux/Android".into())
    }
}
