//! `EngramStore`: the `NgramStore` implementation (NVMe table file + RAM row cache + async I/O threads).
//!
//! fetch(history, pos0, n):
//!   1. hash -> n*16 row ids (caller thread, ~2 ns/row),
//!   2. probe the row cache; hits are dequantized straight into the output,
//!   3. misses: sort + dedupe, coalesce rows sharing an aligned read unit, and post the job to the I/O threads
//!      (small jobs -> one thread, large prefill jobs -> split over all threads),
//!   4. the thread completing the last read dequantizes the missing slots and completes the `Pending`.
//! Decode (n=1) is the same path: its 16 reads are issued at once (QD16).
//! `prefetch*` warms the cache for likely next tokens (sampling candidates / MTP drafts) without output.
//!
//! I/O threads: each owns one `IoEngine` (own handle + IOCP). Jobs are delivered with
//! `PostQueuedCompletionStatus` into the same completion port the reads complete on, so a thread sleeping in
//! `GetQueuedCompletionStatusEx` wakes for either. Reads are *issued by the I/O thread* on purpose: on Windows the
//! final stage of an overlapped read's completion runs in the context of the issuing thread (APC) — when the
//! issuer is a busy compute thread making no syscalls, completions were measured to be delayed to the next
//! ~1 ms clock tick (see NOTES.md). Demand reads are always queued before prefetch reads.
use crate::cache::{RowCache, RowCacheStats};
use crate::format::TableHeader;
use crate::fp8::scaled_lut;
use crate::io::{IoEngine, IoOptions, Poster};
use anyhow::{anyhow, bail, ensure, Context, Result};
use crossbeam_channel::{bounded, Receiver, Sender, TryRecvError};
use half::bf16;
use moe_api::{NgramRows, NgramStore, Pending};
use parking_lot::Mutex;
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct EngramStoreConfig {
    pub path: PathBuf,
    /// RAM row-cache budget (bytes of row data). 1–2 GiB in production.
    pub cache_bytes: usize,
    pub cache_shards: usize,
    /// Bytes per read: 512 (logical sector, default) or 4096 (physical sector). Same IOPS on the MARS 980 Blade.
    pub read_size: usize,
    /// Reads in flight per I/O thread.
    pub qd: usize,
    pub io_threads: usize,
    pub unbuffered: bool,
    /// While reads are in flight, I/O threads busy-poll their completion port instead of sleeping in it.
    pub poll: bool,
    /// Jobs with more reads than this are split over all I/O threads.
    pub split_threshold: usize,
    /// Optional CPU affinity mask for the I/O threads (e.g. E-cores); None = OS default.
    pub io_affinity: Option<usize>,
    /// Benchmark aid for partial table files: map rows >= n_rows_stored to row % n_rows_stored instead of failing.
    pub wrap_absent_rows: bool,
}

impl EngramStoreConfig {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            cache_bytes: 1 << 30,
            cache_shards: 64,
            read_size: 512,
            qd: 32,
            io_threads: 4,
            unbuffered: true,
            poll: true,
            split_threshold: 256,
            io_affinity: None,
            wrap_absent_rows: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StoreStats {
    pub fetches: u64,
    pub rows_requested: u64,
    pub rows_unique_missed: u64,
    pub reads_issued: u64,
    pub reads_skipped_cached: u64,
    pub bytes_read: u64,
    pub prefetch_rows_issued: u64,
    pub cache: RowCacheStats,
}

/// Byte buffer written concurrently at disjoint ranges (each uniq row index is written by exactly one read).
struct SyncBuf(UnsafeCell<Vec<u8>>);
unsafe impl Sync for SyncBuf {}
impl SyncBuf {
    /// Safety: callers write disjoint ranges; reads happen after all writes (remaining counter, AcqRel).
    unsafe fn write(&self, off: usize, src: &[u8]) {
        unsafe { (&mut *self.0.get())[off..off + src.len()].copy_from_slice(src) }
    }
    unsafe fn get(&self) -> &[u8] {
        unsafe { &*self.0.get() }
    }
}

struct Job {
    /// Sorted unique missing rows.
    uniq: Vec<u32>,
    /// (file offset, first uniq index, count) — one aligned read each.
    reads: Vec<(u64, u32, u32)>,
    fetched: SyncBuf,
    /// Reads not yet completed.
    remaining: AtomicUsize,
    error: Mutex<Option<anyhow::Error>>,
    out: Mutex<Option<OutAsm>>,
    demand: bool,
}

struct OutAsm {
    data: Vec<bf16>,
    /// (output row slot = token*n_heads + head, uniq index)
    missing: Vec<(u32, u32)>,
    n_tokens: usize,
    tx: Sender<Result<NgramRows>>,
}

/// A slice of a job's reads posted to one I/O thread (boxed; the pointer travels through the IOCP).
struct SubBatch {
    job: Arc<Job>,
    range: std::ops::Range<usize>,
}

const KEY_WORK: usize = 2;
const KEY_QUIT: usize = 3;

struct Inner {
    hdr: TableHeader,
    lut: [bf16; 256],
    cache: RowCache,
    cfg: EngramStoreConfig,
    row_bytes: usize,
    embed_dim: usize,
    fetches: AtomicU64,
    rows_requested: AtomicU64,
    rows_unique_missed: AtomicU64,
    reads_issued: AtomicU64,
    reads_skipped: AtomicU64,
    bytes_read: AtomicU64,
    prefetch_rows: AtomicU64,
}

pub struct EngramStore {
    inner: Arc<Inner>,
    posters: Vec<Poster>,
    rr: AtomicUsize,
    threads: Vec<JoinHandle<()>>,
}

/// Read and validate a table header.
pub fn read_header(path: &Path) -> Result<TableHeader> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut b = vec![0u8; crate::format::HEADER_BYTES as usize];
    f.read_exact(&mut b)?;
    TableHeader::decode(&b)
}

impl EngramStore {
    pub fn open(cfg: EngramStoreConfig) -> Result<Self> {
        let hdr = read_header(&cfg.path)?;
        ensure!(hdr.complete == 1, "table file {} is incomplete (export interrupted)", cfg.path.display());
        let rb = hdr.row_bytes as usize;
        ensure!(cfg.read_size % 512 == 0 && cfg.read_size % rb == 0 && cfg.read_size <= 1 << 20, "bad read_size");
        let n_heads = hdr.hash.n_heads();
        let inner = Arc::new(Inner {
            embed_dim: n_heads * hdr.row_elems as usize,
            row_bytes: rb,
            lut: scaled_lut(hdr.scale),
            cache: RowCache::new(cfg.cache_bytes, rb, cfg.cache_shards),
            hdr,
            cfg: cfg.clone(),
            fetches: AtomicU64::new(0),
            rows_requested: AtomicU64::new(0),
            rows_unique_missed: AtomicU64::new(0),
            reads_issued: AtomicU64::new(0),
            reads_skipped: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            prefetch_rows: AtomicU64::new(0),
        });
        let io_opts = IoOptions { read_size: cfg.read_size, qd: cfg.qd, unbuffered: cfg.unbuffered, poll: cfg.poll };
        let mut threads = vec![];
        let mut posters = vec![];
        for t in 0..cfg.io_threads.max(1) {
            let eng = IoEngine::open(&cfg.path, io_opts)?; // opened here so errors surface from open()
            posters.push(eng.poster());
            let inner = inner.clone();
            threads.push(std::thread::Builder::new().name(format!("engram-io-{t}")).spawn(move || io_thread(inner, eng))?);
        }
        Ok(Self { inner, posters, rr: AtomicUsize::new(0), threads })
    }

    pub fn header(&self) -> &TableHeader {
        &self.inner.hdr
    }

    pub fn stats(&self) -> StoreStats {
        let i = &self.inner;
        StoreStats {
            fetches: i.fetches.load(Relaxed),
            rows_requested: i.rows_requested.load(Relaxed),
            rows_unique_missed: i.rows_unique_missed.load(Relaxed),
            reads_issued: i.reads_issued.load(Relaxed),
            reads_skipped_cached: i.reads_skipped.load(Relaxed),
            bytes_read: i.bytes_read.load(Relaxed),
            prefetch_rows_issued: i.prefetch_rows.load(Relaxed),
            cache: i.cache.stats(),
        }
    }

    /// True if `row` is resident in the RAM cache (does not count as a hit).
    pub fn is_row_cached(&self, row: u32) -> bool {
        self.inner.cache.contains(row)
    }

    pub fn clear_cache(&self) {
        self.inner.cache.clear();
    }

    /// Row ids (n_heads per position) for positions pos0..pos0+n, mapped for partial files if configured.
    pub fn row_ids(&self, history: &[u32], pos0: usize, n: usize) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        self.inner.hdr.hash.row_ids(history, pos0, n, &mut ids);
        self.inner.map_rows(&mut ids)?;
        Ok(ids)
    }

    /// Warm the cache for rows of positions pos0..pos0+n of `history` (e.g. MTP draft tokens appended to it).
    pub fn prefetch(&self, history: &[u32], pos0: usize, n: usize) {
        if let Ok(ids) = self.row_ids(history, pos0, n) {
            self.prefetch_ids(&ids);
        }
    }

    /// Warm the cache for the position after `history` for each candidate next token (sampling top-k / drafts).
    pub fn prefetch_candidates(&self, history: &[u32], candidates: &[u32]) {
        // hashing looks back at most ngram_size-1 tokens, and a history shorter than that hits the
        // start-of-sequence rule identically, so the tail suffices
        let ctx = self.inner.hdr.hash.ngram_size - 1;
        let mut h: Vec<u32> = history[history.len().saturating_sub(ctx)..].to_vec();
        let p = h.len();
        let mut ids = Vec::new();
        for &c in candidates {
            h.truncate(p);
            h.push(c);
            self.inner.hdr.hash.row_ids(&h, p, 1, &mut ids);
        }
        if self.inner.map_rows(&mut ids).is_ok() {
            self.prefetch_ids(&ids);
        }
    }

    fn prefetch_ids(&self, ids: &[u32]) {
        let mut miss: Vec<u32> = ids.iter().copied().filter(|&r| !self.inner.cache.contains(r)).collect();
        if miss.is_empty() {
            return;
        }
        miss.sort_unstable();
        miss.dedup();
        self.inner.prefetch_rows.fetch_add(miss.len() as u64, Relaxed);
        let job = self.inner.make_job(miss, None, false);
        self.dispatch(job);
    }

    fn dispatch(&self, job: Arc<Job>) {
        let n = job.reads.len();
        job.remaining.store(n, Release);
        let nt = self.posters.len();
        let nsub = if n > self.inner.cfg.split_threshold { nt.min(n) } else { 1 };
        let first = self.rr.fetch_add(1, Relaxed);
        for i in 0..nsub {
            let sb = Box::new(SubBatch { job: job.clone(), range: i * n / nsub..(i + 1) * n / nsub });
            let p = Box::into_raw(sb) as usize;
            if let Err(e) = self.posters[(first + i) % nt].post(KEY_WORK, p) {
                // reclaim and fail the reads of this sub-batch
                let sb = unsafe { Box::from_raw(p as *mut SubBatch) };
                sb.job.error.lock().get_or_insert(e);
                let cnt = sb.range.len();
                if sb.job.remaining.fetch_sub(cnt, AcqRel) == cnt {
                    self.inner.finish(&sb.job);
                }
            }
        }
    }

    /// Synchronous convenience wrapper.
    pub fn fetch_sync(&self, history: &[u32], pos0: usize, n_new: usize) -> Result<NgramRows> {
        self.fetch(history, pos0, n_new).wait()
    }
}

impl Inner {
    fn map_rows(&self, ids: &mut [u32]) -> Result<()> {
        let stored = self.hdr.n_rows_stored;
        if stored == self.hdr.n_rows {
            return Ok(());
        }
        for r in ids.iter_mut() {
            if *r as u64 >= stored {
                if self.cfg.wrap_absent_rows && stored > 0 {
                    *r = (*r as u64 % stored) as u32;
                } else {
                    bail!("row {} not stored in partial table file (n_rows_stored {stored})", *r);
                }
            }
        }
        Ok(())
    }

    fn make_job(&self, uniq: Vec<u32>, out: Option<OutAsm>, demand: bool) -> Arc<Job> {
        let rs = self.cfg.read_size as u64;
        let mut reads: Vec<(u64, u32, u32)> = Vec::with_capacity(uniq.len());
        for (i, &r) in uniq.iter().enumerate() {
            let unit = self.hdr.row_offset(r as u64) / rs * rs;
            match reads.last_mut() {
                Some(last) if last.0 == unit => last.2 += 1,
                _ => reads.push((unit, i as u32, 1)),
            }
        }
        Arc::new(Job {
            fetched: SyncBuf(UnsafeCell::new(vec![0u8; uniq.len() * self.row_bytes])),
            uniq,
            reads,
            remaining: AtomicUsize::new(0),
            error: Mutex::new(None),
            out: Mutex::new(out),
            demand,
        })
    }

    #[inline]
    fn dequant_row(&self, src: &[u8], dst: &mut [bf16]) {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = self.lut[s as usize];
        }
    }

    /// Copy the rows of read `ri` (`bytes` = the aligned read unit) into the job and the cache.
    fn complete_read(&self, job: &Job, ri: usize, bytes: &[u8]) {
        let rb = self.row_bytes;
        let (off, first, cnt) = job.reads[ri];
        for u in first as usize..(first + cnt) as usize {
            let row = job.uniq[u];
            let ro = (self.hdr.row_offset(row as u64) - off) as usize;
            if ro + rb > bytes.len() {
                job.error.lock().get_or_insert_with(|| anyhow!("short read for row {row}"));
                continue;
            }
            let src = &bytes[ro..ro + rb];
            unsafe { job.fetched.write(u * rb, src) };
            self.cache.insert(row, src);
        }
    }

    /// If every row of read `ri` is already cached (e.g. it arrived via a prefetch), complete it from the cache.
    fn complete_from_cache(&self, job: &Job, ri: usize, tmp: &mut [u8]) -> bool {
        let rb = self.row_bytes;
        let (_, first, cnt) = job.reads[ri];
        if !(first..first + cnt).all(|u| self.cache.contains(job.uniq[u as usize])) {
            return false;
        }
        for u in first as usize..(first + cnt) as usize {
            if !self.cache.peek(job.uniq[u], tmp) {
                return false; // evicted meanwhile; rows copied so far get overwritten by the real read
            }
            unsafe { job.fetched.write(u * rb, &tmp[..rb]) };
        }
        true
    }

    /// Account one finished read; the last one assembles and delivers the result.
    fn read_done(&self, job: &Job) {
        if job.remaining.fetch_sub(1, AcqRel) == 1 {
            self.finish(job);
        }
    }

    fn finish(&self, job: &Job) {
        let Some(mut out) = job.out.lock().take() else { return };
        if let Some(e) = job.error.lock().take() {
            let _ = out.tx.send(Err(e));
            return;
        }
        let fetched = unsafe { job.fetched.get() };
        let (rb, re) = (self.row_bytes, self.hdr.row_elems as usize);
        for &(slot, u) in &out.missing {
            let (slot, u) = (slot as usize, u as usize);
            self.dequant_row(&fetched[u * rb..(u + 1) * rb], &mut out.data[slot * re..(slot + 1) * re]);
        }
        let rows = NgramRows { n_tokens: out.n_tokens, data: std::mem::take(&mut out.data) };
        let _ = out.tx.send(Ok(rows));
    }
}

fn io_thread(inner: Arc<Inner>, mut eng: IoEngine) {
    if let Some(mask) = inner.cfg.io_affinity {
        unsafe {
            windows_sys::Win32::System::Threading::SetThreadAffinityMask(windows_sys::Win32::System::Threading::GetCurrentThread(), mask);
        }
    }
    let qd = eng.opts().qd;
    let mut owners: Vec<Option<(Arc<Job>, u32)>> = (0..qd).map(|_| None).collect();
    let mut q_demand: VecDeque<(Arc<Job>, u32)> = VecDeque::new();
    let mut q_pref: VecDeque<(Arc<Job>, u32)> = VecDeque::new();
    let mut tmp = vec![0u8; inner.row_bytes];
    let mut quit = false;
    loop {
        // issue: demand first, then prefetch
        while eng.free_slots() > 0 {
            let Some((job, ri)) = q_demand.pop_front().or_else(|| q_pref.pop_front()) else { break };
            if inner.complete_from_cache(&job, ri as usize, &mut tmp) {
                inner.reads_skipped.fetch_add(1, Relaxed);
                inner.read_done(&job);
                continue;
            }
            match eng.submit_one(job.reads[ri as usize].0) {
                Ok(slot) => {
                    inner.reads_issued.fetch_add(1, Relaxed);
                    owners[slot] = Some((job, ri));
                }
                Err(e) => {
                    job.error.lock().get_or_insert(e);
                    inner.read_done(&job);
                }
            }
        }
        let busy = eng.in_flight() > 0;
        if quit && !busy && q_demand.is_empty() && q_pref.is_empty() {
            break;
        }
        let wait = if busy && inner.cfg.poll { 0 } else { u32::MAX };
        let r = eng.wait_events(
            wait,
            |slot, bytes, ok| {
                let Some((job, ri)) = owners[slot].take() else { return };
                if ok {
                    inner.bytes_read.fetch_add(bytes.len() as u64, Relaxed);
                    inner.complete_read(&job, ri as usize, bytes);
                } else {
                    job.error.lock().get_or_insert_with(|| anyhow!("read at {} failed", job.reads[ri as usize].0));
                }
                inner.read_done(&job);
            },
            |key, payload| match key {
                KEY_WORK => {
                    let sb = unsafe { Box::from_raw(payload as *mut SubBatch) };
                    let q = if sb.job.demand { &mut q_demand } else { &mut q_pref };
                    for ri in sb.range.clone() {
                        q.push_back((sb.job.clone(), ri as u32));
                    }
                }
                KEY_QUIT => quit = true,
                _ => {}
            },
        );
        if let Err(e) = r {
            eprintln!("engram-io: {e:#}");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

impl Drop for EngramStore {
    fn drop(&mut self) {
        for p in &self.posters {
            let _ = p.post(KEY_QUIT, 0);
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

struct PendingRows {
    rx: Receiver<Result<NgramRows>>,
    /// Spin (yielding) this long before blocking; decode results normally arrive within ~100-200 us.
    spin_us: u64,
}
impl Pending<NgramRows> for PendingRows {
    fn is_ready(&self) -> bool {
        !self.rx.is_empty()
    }
    fn wait(self: Box<Self>) -> Result<NgramRows> {
        let t = Instant::now();
        loop {
            match self.rx.try_recv() {
                Ok(r) => return r,
                Err(TryRecvError::Disconnected) => bail!("engram job dropped"),
                Err(TryRecvError::Empty) => {
                    if t.elapsed().as_micros() as u64 >= self.spin_us {
                        return self.rx.recv().map_err(|_| anyhow!("engram job dropped"))?;
                    }
                    std::hint::spin_loop();
                }
            }
        }
    }
}

impl NgramStore for EngramStore {
    fn embed_dim(&self) -> usize {
        self.inner.embed_dim
    }

    fn fetch(&self, history: &[u32], pos0: usize, n_new: usize) -> Box<dyn Pending<NgramRows>> {
        let (tx, rx) = bounded(1);
        let inner = &self.inner;
        let pending = Box::new(PendingRows { rx, spin_us: if n_new <= 16 { 3000 } else { 0 } });
        if pos0 + n_new > history.len() {
            let _ = tx.send(Err(anyhow!("fetch: pos0+n_new {} > history {}", pos0 + n_new, history.len())));
            return pending;
        }
        let ids = match self.row_ids(history, pos0, n_new) {
            Ok(v) => v,
            Err(e) => {
                let _ = tx.send(Err(e));
                return pending;
            }
        };
        inner.fetches.fetch_add(1, Relaxed);
        inner.rows_requested.fetch_add(ids.len() as u64, Relaxed);
        let re = inner.hdr.row_elems as usize;
        let mut data = vec![bf16::ZERO; ids.len() * re];
        let mut tmp = vec![0u8; inner.row_bytes];
        let mut missing: Vec<(u32, u32)> = Vec::new(); // (slot, row) for now
        for (slot, &r) in ids.iter().enumerate() {
            if inner.cache.get(r, &mut tmp) {
                inner.dequant_row(&tmp, &mut data[slot * re..(slot + 1) * re]);
            } else {
                missing.push((slot as u32, r));
            }
        }
        if missing.is_empty() {
            let _ = tx.send(Ok(NgramRows { n_tokens: n_new, data }));
            return pending;
        }
        let mut uniq: Vec<u32> = missing.iter().map(|m| m.1).collect();
        uniq.sort_unstable();
        uniq.dedup();
        inner.rows_unique_missed.fetch_add(uniq.len() as u64, Relaxed);
        for m in missing.iter_mut() {
            m.1 = uniq.binary_search(&m.1).unwrap() as u32;
        }
        let job = inner.make_job(uniq, Some(OutAsm { data, missing, n_tokens: n_new, tx }), true);
        self.dispatch(job);
        pending
    }
}
