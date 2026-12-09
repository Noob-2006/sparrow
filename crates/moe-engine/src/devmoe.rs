//! Device-side MoE dispatch for decode (round 2e).
//!
//! Before: every MoE layer of a decode step synchronized the host with the GPU (routing D2H, host lookup of
//! the resident experts, expert-kernel launch, CPU misses, add). The GPU idled for the whole round trip and
//! the host could never run ahead of the GPU.
//!
//! Now (`MoeLayer::device_dispatch`): the model enqueues per layer `dd_build` (top-k + the cache's
//! device-visible residency table -> task list of the resident experts, routing + miss flags + x to a pinned
//! per-layer mailbox), the expert kernels and `dd_wait_add` (waits for the CPU result only if the layer had
//! misses). The host never waits for the routing; it only submits a job per layer to the service thread here,
//! which polls the mailbox, computes the misses on the CPU (`CpuBackend::run_into`, overlapping the GPU's
//! shared + resident experts), publishes the result (pinned flag) and then does the bookkeeping (trace,
//! predictor observe / predict -> prefetch, cache observe, stats).
//!
//! Correctness of eviction: the cache invalidates a table entry before the slot is reused and waits for an
//! epoch event recorded after the invalidation (`EpochHandle::record` after each dispatch here).
use crate::adapters::{Hooks, SharedCache};
use anyhow::{Result, anyhow, bail};
use moe_api::cuda::{DevPtr, DeviceBuffer, PinnedBuffer, Stream};
use moe_api::*;
use moe_cache::EpochHandle;
use moe_core::ffi::{DD_MAXITEMS, DdArgs, DdMail, EXP_MAXTOK, ExpTask};
use moe_core::moe::dd;
use moe_cpu::CpuBackend;
use parking_lot::{Condvar, Mutex};
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const MAIL_STRIDE: usize = 1024;
/// tasks per dispatch: T*K routed + 1 shared
const MAX_TASKS: usize = DD_MAXITEMS + 1;
const DONE_STRIDE: usize = 64;

/// Diagnostics of the device-dispatch path.
#[derive(Debug, Clone, Default)]
pub struct DevStats {
    pub calls: u64,
    pub calls_with_misses: u64,
    pub cpu_items: u64,
    pub cpu_experts: u64,
    pub gpu_experts: u64,
    /// service thread: time spent polling for the mailbox (GPU not there yet)
    pub poll_s: f64,
    /// CPU expert compute (incl. x conversion), result publication
    pub cpu_s: f64,
    /// bookkeeping after the result was published (trace, predictor, prefetch, cache observe)
    pub book_s: f64,
    /// max distinct experts of a CPU job
    pub max_cpu_experts: u64,
}

struct Bufs {
    mail: PinnedBuffer,
    xpin: PinnedBuffer,
    res: PinnedBuffer,
    done: PinnedBuffer,
    err: PinnedBuffer,
}

#[derive(Clone, Copy)]
struct Ptrs {
    mail: *mut u8,
    xpin: *mut u8,
    res: *mut u8,
    done: *mut u8,
}
unsafe impl Send for Ptrs {}

enum Job {
    Begin(Vec<u32>),
    Layer { layer: usize, seq: u32, t: usize },
}

#[derive(Default)]
struct Status {
    pending: usize,
    error: Option<String>,
    stats: DevStats,
}

type Shared = Arc<(Mutex<Status>, Condvar)>;

pub struct DevMoe {
    table: *const i32,
    progress: *mut u32,
    pool: DevPtr,
    layout: ExpertSlotLayout,
    n_experts: usize,
    n_layers: usize,
    hidden: usize,
    inter: usize,
    pub max_t: usize,
    top_k: usize,
    epochs: EpochHandle,
    ctl: DeviceBuffer,
    tasks: DeviceBuffer,
    hbuf: DeviceBuffer,
    bufs: Arc<Bufs>,
    seq: Vec<u32>,
    /// MOE_DD_CHECK (round 4 debug): expected slot checksums [layers * E] (device) + pinned {count, layer, e, slot}
    check: Option<(DeviceBuffer, PinnedBuffer)>,
    tx: Option<mpsc::Sender<Job>>,
    th: Option<std::thread::JoinHandle<()>>,
    st: Shared,
}

unsafe impl Send for DevMoe {}

impl DevMoe {
    /// `hooks`: trace / predictor shared with the host MoE path; `n_layers` includes the MTP layer.
    pub fn new(cache: SharedCache, hooks: Arc<Mutex<Hooks>>, cpu: Arc<CpuBackend>, n_layers: usize, n_experts: usize, top_k: usize, max_t: usize) -> Result<Self> {
        dd::check_layout()?;
        let (table, progress, pool, layout, n_experts, epochs, store) = {
            let c = cache.0.lock();
            let t = c.enable_device_table()?;
            let p = c.device_progress_ptr().ok_or_else(|| anyhow!("no device progress word"))?;
            (t, p, c.pool_ptr(), c.layout(), n_experts, c.epoch_handle(), c.store())
        };
        let check = if std::env::var_os("MOE_DD_CHECK").is_some() {
            let mut ck = vec![0u32; n_layers * n_experts];
            let mut buf = vec![0u8; layout.total];
            for l in 0..n_layers.min(store.num_moe_layers()) {
                for e in 0..n_experts {
                    let id = ExpertId::new(l, e);
                    let rec = match store.host_contiguous(id) {
                        Some(p) => p,
                        None => {
                            store.pack_expert(id, &mut buf);
                            buf.as_ptr()
                        }
                    };
                    ck[l * n_experts + e] = unsafe { moe_core::ffi::moe_core_dd_ck_host(rec, layout.total as i64) };
                }
            }
            let d = DeviceBuffer::new(ck.len() * 4)?;
            let s = Stream::new()?;
            moe_api::cuda::memcpy_h2d(d.ptr(), ck.as_ptr() as *const u8, ck.len() * 4, &s)?;
            s.synchronize()?;
            let e = PinnedBuffer::new(32)?;
            unsafe { std::ptr::write_bytes(e.as_ptr(), 0, 32) };
            eprintln!("[devmoe] MOE_DD_CHECK: slot checksums after every dispatch");
            Some((d, e))
        } else {
            None
        };
        let hidden = layout.hidden;
        let inter = layout.inter;
        let max_t = max_t.min(EXP_MAXTOK).min(DD_MAXITEMS / top_k.max(1)).max(1);
        if std::mem::size_of::<DdMail>() > MAIL_STRIDE {
            bail!("DdMail too large");
        }
        // per layer [ntasks, nmiss, dispatch counter, -]; then the global dispatch counter
        let ctl = DeviceBuffer::new(n_layers * 4 * 4 + 16)?;
        let s = Stream::new()?;
        ctl.zero(&s)?;
        s.synchronize()?;
        let tasks = DeviceBuffer::new(n_layers * MAX_TASKS * std::mem::size_of::<ExpTask>())?;
        let hbuf = DeviceBuffer::new(MAX_TASKS * EXP_MAXTOK * inter * 2)?;
        let bufs = Arc::new(Bufs {
            mail: PinnedBuffer::new(n_layers * MAIL_STRIDE)?,
            xpin: PinnedBuffer::new(n_layers * max_t * hidden * 2)?,
            res: PinnedBuffer::new(n_layers * max_t * hidden * 4)?,
            done: PinnedBuffer::new(n_layers * DONE_STRIDE)?,
            err: PinnedBuffer::new(64)?,
        });
        unsafe {
            std::ptr::write_bytes(bufs.mail.as_ptr(), 0, n_layers * MAIL_STRIDE);
            std::ptr::write_bytes(bufs.done.as_ptr(), 0, n_layers * DONE_STRIDE);
            std::ptr::write_bytes(bufs.err.as_ptr(), 0, 64);
        }
        let ptrs = Ptrs { mail: bufs.mail.as_ptr(), xpin: bufs.xpin.as_ptr(), res: bufs.res.as_ptr(), done: bufs.done.as_ptr() };
        let st: Shared = Arc::new((Mutex::new(Status::default()), Condvar::new()));
        let (tx, rx) = mpsc::channel::<Job>();
        let th = {
            let st = st.clone();
            let bufs2 = bufs.clone();
            std::thread::Builder::new().name("moe-dev-dispatch".into()).spawn(move || {
                let _keep = bufs2;
                crate::boost_thread("MOE_SVC_PRIO", 0);
                service(rx, ptrs, st, hooks, cache, cpu, hidden, top_k, max_t);
            })?
        };
        Ok(Self { table, progress, pool, layout, n_experts, n_layers, hidden, inter, max_t, top_k, epochs, ctl, tasks, hbuf, bufs, seq: vec![0; n_layers], check, tx: Some(tx), th: Some(th), st })
    }

    pub fn applies(&self, layer: usize, t: usize, top_k: usize) -> bool {
        layer < self.n_layers && t >= 1 && t <= self.max_t && top_k == self.top_k
    }

    pub fn stats(&self) -> DevStats {
        self.st.0.lock().stats.clone()
    }

    fn args(&self, layer: usize, x: &Hidden, topk: DevPtr, top_k: usize, shared: Option<&SharedExpertDev>, out_f32: DevPtr) -> DdArgs {
        let null8 = std::ptr::null::<u8>();
        let nullf = std::ptr::null::<f32>();
        let sp = |m: &Fp8MatDev| (m.data.as_ptr::<u8>(), m.scale_inv.as_ptr::<f32>());
        let ((g, gs), (u, us), (dn, ds), (gw, gws)) = match shared {
            Some(sh) => (sp(&sh.gate), sp(&sh.up), sp(&sh.down), sp(&sh.gate_w)),
            None => ((null8, nullf), (null8, nullf), (null8, nullf), (null8, nullf)),
        };
        let t = x.n_tokens;
        let l = &self.layout;
        let h = self.hidden;
        DdArgs {
            topk: topk.as_ptr(),
            t: t as i32,
            k: top_k as i32,
            layer: layer as i32,
            e: self.n_experts as i32,
            table: self.table,
            pool: self.pool.as_ptr(),
            slot_bytes: l.total as i64,
            off_gate: l.gate_off as i64,
            off_gs: l.gate_s_off as i64,
            off_up: l.up_off as i64,
            off_us: l.up_s_off as i64,
            off_down: l.down_off as i64,
            off_ds: l.down_s_off as i64,
            tasks: self.tasks.ptr().offset(layer * MAX_TASKS * std::mem::size_of::<ExpTask>()).as_mut_ptr(),
            ctl: self.ctl.ptr().offset(layer * 16).as_mut_ptr(),
            mail: unsafe { self.bufs.mail.as_ptr().add(layer * MAIL_STRIDE) } as *mut _,
            x: x.ptr.as_ptr(),
            h: h as i32,
            xpin: unsafe { self.bufs.xpin.as_ptr().add(layer * self.max_t * h * 2) } as *mut _,
            out: out_f32.as_mut_ptr(),
            gctr: self.ctl.ptr().offset(self.n_layers * 16).as_mut_ptr(),
            progress: self.progress,
            sh_gate: g,
            sh_gs: gs,
            sh_up: u,
            sh_us: us,
            sh_down: dn,
            sh_ds: ds,
            sh_gw: gw,
            sh_gws: gws,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(&self, layer: usize, x: &Hidden, topk: DevPtr, top_k: usize, shared: Option<&SharedExpertDev>, out_f32: DevPtr, part: i32, stream: &Stream) -> Result<()> {
        let t = x.n_tokens;
        if !self.applies(layer, t, top_k) || x.dim != self.hidden {
            bail!("device dispatch: unsupported call (layer {layer}, T {t}, k {top_k}, dim {})", x.dim);
        }
        if let Some(sh) = shared {
            let (h, i) = (self.hidden as u32, self.inter as u32);
            if (sh.gate.rows, sh.gate.cols, sh.up.rows, sh.up.cols, sh.down.rows, sh.down.cols, sh.gate_w.rows, sh.gate_w.cols) != (i, h, i, h, h, i, 1, h) {
                bail!("device dispatch: shared expert shape does not match the routed experts");
            }
        }
        let h = self.hidden;
        let a = self.args(layer, x, topk, top_k, shared, out_f32);
        let done = unsafe { self.bufs.done.as_ptr().add(layer * DONE_STRIDE) } as *const u32;
        let res = unsafe { self.bufs.res.as_ptr().add(layer * self.max_t * h * 4) } as *const f32;
        unsafe { dd::dispatch(&a, self.inter, self.hbuf.ptr().as_mut_ptr(), done, res, self.bufs.err.as_ptr() as *mut u32, part, stream) }
    }

    /// Enqueue build + resident experts (graph-capturable).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(&mut self, layer: usize, x: &Hidden, topk: DevPtr, top_k: usize, shared: Option<&SharedExpertDev>, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let Some((ck, err)) = &self.check else {
            return self.launch(layer, x, topk, top_k, shared, out_f32, 1, stream);
        };
        // checker: build, checksum the slots it picked, then the expert kernels, then checksum again
        let mail = unsafe { self.bufs.mail.as_ptr().add(layer * MAIL_STRIDE) };
        let errp = err.as_ptr() as *mut u32;
        self.launch(layer, x, topk, top_k, shared, out_f32, 1 | 8, stream)?;
        unsafe { moe_core::ffi::moe_core_dd_check(mail, layer as i32, self.n_experts as i32, self.pool.as_ptr(), self.layout.total as i64, ck.ptr().as_ptr(), errp, stream.raw()) };
        self.launch(layer, x, topk, top_k, shared, out_f32, 1 | 16, stream)?;
        unsafe { moe_core::ffi::moe_core_dd_check(mail, layer as i32, self.n_experts as i32, self.pool.as_ptr(), self.layout.total as i64, ck.ptr().as_ptr(), errp.wrapping_add(4), stream.raw()) };
        Ok(())
    }

    /// MOE_DD_CHECK result: (mismatches, first layer, expert, slot).
    pub fn check_report(&self) -> Option<[u32; 8]> {
        self.check.as_ref().map(|(_, e)| unsafe { std::ptr::read_volatile(e.as_ptr() as *const [u32; 8]) })
    }

    /// Host side of one executed dispatch. `begin`: tokens of a new step (layer 0).
    pub fn submit(&mut self, layer: usize, x: &Hidden, out_f32: DevPtr, stream: &Stream, begin: Option<Vec<u32>>) -> Result<()> {
        // the CPU-result wait + add (after whatever the caller enqueued since the dispatch)
        self.submit_wait(layer, x, out_f32, stream)?;
        self.submit_host(layer, x, begin)
    }

    /// The wait + add kernel of one dispatch (graph-capturable; round 6 split of `submit`).
    pub fn submit_wait(&mut self, layer: usize, x: &Hidden, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        self.launch(layer, x, DevPtr::NULL, self.top_k, None, out_f32, 2, stream)
    }

    /// Host hand-off of one executed dispatch (round 6 split of `submit`).
    pub fn submit_host(&mut self, layer: usize, x: &Hidden, begin: Option<Vec<u32>>) -> Result<()> {
        let t = x.n_tokens;
        self.seq[layer] = self.seq[layer].wrapping_add(1);
        let seq = self.seq[layer];
        let tx = self.tx.as_ref().ok_or_else(|| anyhow!("device dispatch service stopped"))?;
        let n = 1 + begin.is_some() as usize;
        self.st.0.lock().pending += n;
        if let Some(toks) = begin {
            tx.send(Job::Begin(toks)).map_err(|_| anyhow!("device dispatch service stopped"))?;
        }
        tx.send(Job::Layer { layer, seq, t }).map_err(|_| anyhow!("device dispatch service stopped"))?;
        Ok(())
    }

    /// Wait for the service thread to finish every submitted job; report its errors and GPU wait timeouts.
    /// `idle`: the dispatching stream is synchronized (lets the cache reuse every invalidated slot).
    pub fn drain(&self, idle: bool) -> Result<()> {
        if idle {
            self.epochs.mark_idle();
        }
        let (m, cv) = &*self.st;
        let mut g = m.lock();
        let t0 = Instant::now();
        while g.pending > 0 {
            if cv.wait_for(&mut g, Duration::from_millis(500)).timed_out() && t0.elapsed() > Duration::from_secs(10) {
                bail!("device dispatch service stuck ({} jobs pending)", g.pending);
            }
        }
        if let Some(e) = g.error.take() {
            bail!("device dispatch: {e}");
        }
        drop(g);
        let err = unsafe { std::ptr::read_volatile(self.bufs.err.as_ptr() as *const u32) };
        if err != 0 {
            unsafe { std::ptr::write_volatile(self.bufs.err.as_ptr() as *mut u32, 0) };
            bail!("device dispatch: the GPU timed out waiting for a CPU expert result");
        }
        Ok(())
    }
}

impl Drop for DevMoe {
    fn drop(&mut self) {
        let _ = self.drain(false);
        if let Some(r) = self.check_report() {
            eprintln!("[devmoe] MOE_DD_CHECK before experts: {} mismatches (first: layer {} expert {} slot {}); after: {} (first: layer {} expert {} slot {})", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        }
        self.tx.take();
        if let Some(t) = self.th.take() {
            let _ = t.join();
        }
    }
}

/// Bookkeeping job (second thread): everything that touches the predictor / trace / cache locks.
enum Book {
    Begin(Vec<u32>),
    Layer { layer: usize, routing: Routing, hit_ids: Vec<u16>, misses: u64 },
}

fn finish(st: &Shared, r: Result<()>, f: impl FnOnce(&mut Status)) {
    let (m, cv) = &**st;
    let mut g = m.lock();
    if let Err(e) = r
        && g.error.is_none()
    {
        g.error = Some(format!("{e:#}"));
    }
    f(&mut g);
    g.pending -= 1;
    cv.notify_all();
}

/// Compute thread: waits for each dispatch's mailbox, runs the CPU misses, publishes the result. Never takes a
/// cache / predictor lock, so the GPU (which waits for the result at the end of the layer) cannot be held up by
/// bookkeeping (the cache worker can block in CUDA calls while the GPU spins on a wait kernel). Bookkeeping is
/// handed to `bookkeeper` in order.
#[allow(clippy::too_many_arguments)]
fn service(rx: mpsc::Receiver<Job>, p: Ptrs, st: Shared, hooks: Arc<Mutex<Hooks>>, cache: SharedCache, cpu: Arc<CpuBackend>, hidden: usize, top_k: usize, max_t: usize) {
    let (btx, brx) = mpsc::channel::<Book>();
    let bst = st.clone();
    let book = std::thread::Builder::new().name("moe-dev-book".into()).spawn(move || bookkeeper(brx, bst, hooks, cache, hidden));
    let Ok(book) = book else {
        while let Ok(_job) = rx.recv() {
            finish(&st, Err(anyhow!("device dispatch bookkeeping thread failed to start")), |_| {});
        }
        return;
    };
    let mut xf = vec![0f32; max_t * hidden];
    let mut work: Vec<ExpertWork> = Vec::with_capacity(DD_MAXITEMS);
    let mut local = DevStats::default();
    let dbg = std::env::var_os("MOE_DEV_DEBUG").is_some();
    while let Ok(job) = rx.recv() {
        let r: Result<Option<Book>> = (|| {
            match job {
                Job::Begin(toks) => Ok(Some(Book::Begin(toks))),
                Job::Layer { layer, seq, t } => {
                    let mail = unsafe { p.mail.add(layer * MAIL_STRIDE) } as *const DdMail;
                    let t0 = Instant::now();
                    let mut spins = 0u64;
                    loop {
                        let r = unsafe { std::ptr::read_volatile(&(*mail).ready) };
                        if r == seq {
                            break;
                        }
                        spins += 1;
                        if spins & 0xfff == 0 {
                            if t0.elapsed() > Duration::from_secs(5) {
                                bail!("layer {layer}: GPU never published dispatch {seq} (mailbox {r})");
                            }
                            if spins > 1 << 20 {
                                std::thread::yield_now();
                            }
                        }
                        std::hint::spin_loop();
                    }
                    fence(Ordering::Acquire);
                    let m: DdMail = unsafe { std::ptr::read_volatile(mail) };
                    let t1 = Instant::now();
                    local.poll_s += (t1 - t0).as_secs_f64();
                    local.calls += 1;
                    let n = t * top_k;
                    if m.ntok as usize != t || m.k as usize != top_k {
                        bail!("layer {layer}: mailbox shape {}x{} != {t}x{top_k}", m.ntok, m.k);
                    }
                    work.clear();
                    let mut hit_ids: Vec<u16> = Vec::with_capacity(n);
                    let mut miss_ids: Vec<u16> = Vec::with_capacity(n);
                    for i in 0..n {
                        let e = m.ids[i] as u16;
                        if m.miss[i] != 0 {
                            work.push(ExpertWork { token: (i / top_k) as u32, expert: e, weight: m.w[i] });
                            if !miss_ids.contains(&e) {
                                miss_ids.push(e);
                            }
                        } else if !hit_ids.contains(&e) {
                            hit_ids.push(e);
                        }
                    }
                    if m.nmiss > 0 {
                        let nx = t * hidden;
                        let xs = unsafe { std::slice::from_raw_parts(p.xpin.add(layer * max_t * hidden * 2) as *const u16, nx) };
                        for (d, &b) in xf[..nx].iter_mut().zip(xs) {
                            *d = half::bf16::from_bits(b).to_f32();
                        }
                        let out = unsafe { std::slice::from_raw_parts_mut(p.res.add(layer * max_t * hidden * 4) as *mut f32, nx) };
                        let r = cpu.run_into(layer, t, &xf[..nx], &work, out);
                        if r.is_err() {
                            out.fill(0.0);
                        }
                        fence(Ordering::Release);
                        unsafe { std::ptr::write_volatile(p.done.add(layer * DONE_STRIDE) as *mut u32, seq) };
                        r?;
                        local.calls_with_misses += 1;
                        local.cpu_items += work.len() as u64;
                        local.cpu_experts += miss_ids.len() as u64;
                        local.max_cpu_experts = local.max_cpu_experts.max(miss_ids.len() as u64);
                    }
                    local.gpu_experts += hit_ids.len() as u64;
                    let t2 = Instant::now();
                    local.cpu_s += (t2 - t1).as_secs_f64();
                    if dbg && t2 - t1 > Duration::from_millis(50) {
                        eprintln!("[devmoe] layer {layer} seq {seq}: cpu {:.1} ms ({} items)", (t2 - t1).as_secs_f64() * 1e3, work.len());
                    }
                    let routing = Routing { n_tokens: t, top_k, ids: m.ids[..n].iter().map(|&i| i as u16).collect(), weights: m.w[..n].to_vec() };
                    Ok(Some(Book::Layer { layer, routing, hit_ids, misses: miss_ids.len() as u64 }))
                }
            }
        })();
        // hand over (the bookkeeper finishes the job) or finish here on error
        match r {
            Ok(Some(b)) => {
                {
                    let mut g = st.0.lock();
                    let bs = g.stats.book_s;
                    g.stats = local.clone();
                    g.stats.book_s = bs;
                }
                if btx.send(b).is_err() {
                    finish(&st, Err(anyhow!("device dispatch bookkeeping thread stopped")), |_| {});
                }
            }
            Ok(None) => finish(&st, Ok(()), |_| {}),
            Err(e) => finish(&st, Err(e), |_| {}),
        }
    }
    drop(btx);
    let _ = book.join();
}

/// Bookkeeping thread: trace, predictor observe / predict -> prefetch, cache lookup stats and observe, in
/// dispatch order (same order as the host path).
fn bookkeeper(rx: mpsc::Receiver<Book>, st: Shared, hooks: Arc<Mutex<Hooks>>, mut cache: SharedCache, hidden: usize) {
    let dummy_stream = Stream::new().ok();
    let dbg = std::env::var_os("MOE_DEV_DEBUG").is_some();
    while let Ok(job) = rx.recv() {
        let t0 = Instant::now();
        let r: Result<()> = (|| {
            match job {
                Book::Begin(toks) => {
                    let mut h = hooks.lock();
                    if let Some(pr) = &mut h.predictor {
                        pr.begin_step(&toks);
                    }
                    if let Some(tr) = &mut h.trace {
                        tr.begin_step(&toks)?;
                    }
                }
                Book::Layer { layer, routing, hit_ids, misses } => {
                    {
                        let mut h = hooks.lock();
                        if let Some(tr) = &mut h.trace {
                            tr.record(layer, &routing)?;
                        }
                        if let Some(pr) = &mut h.predictor {
                            pr.observe(layer, &routing);
                            if let Some(ds) = &dummy_stream {
                                let hid = Hidden { ptr: DevPtr(0), n_tokens: routing.n_tokens, dim: hidden };
                                let hints = pr.predict(layer, &hid, ds)?;
                                if !hints.is_empty() {
                                    cache.prefetch(&hints);
                                }
                            }
                        }
                    }
                    cache.0.lock().add_lookup_stats(layer, &hit_ids, misses);
                    cache.observe(layer, &routing);
                    if dbg && t0.elapsed() > Duration::from_millis(50) {
                        eprintln!("[devmoe] layer {layer}: bookkeeping {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            Ok(())
        })();
        let dt = t0.elapsed().as_secs_f64();
        finish(&st, r, |g| g.stats.book_s += dt);
    }
}
