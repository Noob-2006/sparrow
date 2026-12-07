//! SSD reads for experts, Engram rows and cold KV, straight into their RAM destination (expert arena slot, Engram row
//! cache, KV tier) without a second copy in the OS file cache.
//!
//! macOS: `fcntl(F_NOCACHE, 1)` on the fd (data bypasses the unified buffer cache, so a cached expert exists once),
//! `fcntl(F_RDAHEAD, 0)` (random access), `fcntl(F_RDADVISE, radvisory{off, count})` as an asynchronous prefetch hint
//! issued by the router/MTP predictor ahead of the demand read, and `pread` from a small thread pool (Apple NVMe
//! needs several reads in flight to reach its sequential rate; experts are ~0.7-0.86 MB matrices).
//! Reads are widened to 16 KiB page boundaries (GGUF tensors are 32-byte aligned) so F_NOCACHE takes the direct path.
//! Elsewhere (Windows/Linux test hosts) the same API runs on positional reads without the cache hints.
use crate::arena::PAGE;
use std::fs::File;
use std::io;
use std::path::Path;

pub struct SsdReader {
    file: File,
    pub nocache: bool,
}

#[cfg(target_os = "macos")]
mod mac {
    // <sys/fcntl.h> (xnu bsd/sys/fcntl.h)
    pub const F_RDADVISE: libc::c_int = 44;
    pub const F_RDAHEAD: libc::c_int = 45;
    pub const F_NOCACHE: libc::c_int = 48;
    #[repr(C, packed(4))]
    pub struct Radvisory {
        pub ra_offset: libc::off_t,
        pub ra_count: libc::c_int,
    }
}

impl SsdReader {
    pub fn open(path: &Path, nocache: bool) -> io::Result<Self> {
        let file = File::open(path)?;
        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            let fd = file.as_raw_fd();
            unsafe {
                if nocache && libc::fcntl(fd, mac::F_NOCACHE, 1) == -1 {
                    return Err(io::Error::last_os_error());
                }
                libc::fcntl(fd, mac::F_RDAHEAD, 0);
            }
        }
        Ok(SsdReader { file, nocache })
    }

    /// Asynchronous read-ahead hint (prefetch) for [off, off+len). No-op off macOS.
    pub fn advise(&self, off: u64, len: usize) {
        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            let ra = mac::Radvisory { ra_offset: off as libc::off_t, ra_count: len.min(i32::MAX as usize) as libc::c_int };
            unsafe { libc::fcntl(self.file.as_raw_fd(), mac::F_RDADVISE, &ra as *const mac::Radvisory) };
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (off, len);
    }

    pub fn read_at(&self, off: u64, dst: &mut [u8]) -> io::Result<()> {
        mob_gguf::gguf::read_exact_at(&self.file, off, dst)
    }

    /// Page-aligned read of [off, off+len) into `window` (len + PAGE bytes or more); returns the lead-in, i.e. the
    /// data starts at window[lead..lead+len].
    pub fn read_aligned(&self, off: u64, len: usize, window: &mut [u8]) -> io::Result<usize> {
        let a0 = off & !(PAGE as u64 - 1);
        let lead = (off - a0) as usize;
        let total = crate::arena::round_up(lead + len, PAGE);
        let file_len = self.file.metadata()?.len();
        let total = total.min((file_len - a0) as usize);
        if window.len() < total {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "window too small for aligned read"));
        }
        self.read_at(a0, &mut window[..total])?;
        Ok(lead)
    }

    /// Many reads with `threads` in flight (one demand batch = 3 matrices x top-8 experts of a layer).
    pub fn read_batch(&self, jobs: &mut [(u64, &mut [u8])], threads: usize) -> io::Result<()> {
        let threads = threads.max(1).min(jobs.len().max(1));
        let per = jobs.len().div_ceil(threads);
        let mut res = Ok(());
        std::thread::scope(|s| {
            let hs: Vec<_> = jobs
                .chunks_mut(per.max(1))
                .map(|ch| s.spawn(move || -> io::Result<()> { ch.iter_mut().try_for_each(|(o, b)| self.read_at(*o, b)) }))
                .collect();
            for h in hs {
                if let Err(e) = h.join().unwrap() {
                    res = Err(e);
                }
            }
        });
        res
    }
}

/// Random-read throughput microbenchmark (block size, in-flight threads): GB/s and average latency per block.
/// Used to calibrate this PC's NVMe in COSTS.md; on a Mac the same function measures the internal SSD.
pub fn bench_random_reads(path: &Path, block: usize, threads: usize, n: usize, nocache: bool) -> io::Result<(f64, f64)> {
    let r = SsdReader::open(path, nocache)?;
    let len = r.file.metadata()?.len();
    let blocks = (len / block as u64).max(1);
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut offs = Vec::with_capacity(n);
    for _ in 0..n {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        offs.push((seed % blocks) * block as u64);
    }
    let mut bufs: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; block]).collect();
    let mut jobs: Vec<(u64, &mut [u8])> = offs.iter().copied().zip(bufs.iter_mut().map(|b| b.as_mut_slice())).collect();
    let t = std::time::Instant::now();
    r.read_batch(&mut jobs, threads)?;
    let dt = t.elapsed().as_secs_f64();
    Ok(((n * block) as f64 / dt / 1e9, dt / n as f64 * threads as f64 * 1e6))
}
