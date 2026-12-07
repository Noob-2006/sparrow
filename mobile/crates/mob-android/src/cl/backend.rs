//! `mob_core::Backend` on OpenCL (Adreno target; functionally tested on the PC's NVIDIA OpenCL).
//!
//! Memory design ("flash is home, RAM holds the working set"):
//! * `alloc(HostShared|Unified)` = `CL_MEM_ALLOC_HOST_PTR` + persistent map. On Adreno (unified memory) that is
//!   the zero-copy path: the expert-cache arena is allocated this way, the expert store `pread`s / O_DIRECT-reads
//!   expert bytes straight into it and the MoE kernels read the same pages - no CPU->GPU copy.
//! * Host weights (`WeightData::Host`, i.e. mmap of the GGUF) on a unified-memory device are wrapped with
//!   `CL_MEM_USE_HOST_PTR` over the page-aligned span (no copy; the pages stay file-backed page cache).
//!   On a discrete GPU (the PC test box) they are copied once and accounted as device-resident.
//! * The optional BI repack (`MOB_CL_LAYOUT=bi`) makes a device copy of a dense weight; it is only meant for the
//!   ~1 GB of always-hot dense weights, never for streamed experts.
use super::ffi::*;
use super::runtime::{Arg, Runtime};
use crate::repack;
use mob_core::backend::{Backend, BackendCaps, Buf, BufStorage, ExpertJob, MemKind, Op, ResOp, WeightData, WeightRef};
use mob_core::error::{MobError, Result};
use mob_core::quant::QType;
use std::any::Any;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

fn e2m(e: String) -> MobError {
    MobError::Other(e)
}
fn unsup<T>(s: impl Into<String>) -> Result<T> {
    Err(MobError::Unsupported(s.into()))
}

/// OpenCL memory object behind a `mob_core::Buf`.
pub struct ClStorage {
    rt: Arc<Runtime>,
    pub mem: cl_mem,
    len: usize,
    kind: MemKind,
    host: Option<*mut u8>,
    mem_stats: Arc<ClMemStats>,
    acct: i64,
}
unsafe impl Send for ClStorage {}
unsafe impl Sync for ClStorage {}
impl BufStorage for ClStorage {
    fn len(&self) -> usize {
        self.len
    }
    fn kind(&self) -> MemKind {
        self.kind
    }
    fn host_ptr(&self) -> Option<*mut u8> {
        self.host
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
impl Drop for ClStorage {
    fn drop(&mut self) {
        if let Some(p) = self.host {
            unsafe { (self.rt.api.clEnqueueUnmapMemObject)(self.rt.queue, self.mem, p as *mut c_void, 0, std::ptr::null(), std::ptr::null_mut()) };
        }
        self.rt.release(self.mem);
        let c = if self.kind == MemKind::DeviceLocal { &self.mem_stats.device } else { &self.mem_stats.host_shared };
        c.fetch_sub(self.acct, Ordering::Relaxed);
    }
}

/// Resident bytes owned by this backend, by kind.
#[derive(Default)]
pub struct ClMemStats {
    /// `alloc(DeviceLocal)` buffers (activations, KV, state ...)
    pub device: AtomicI64,
    /// `alloc(HostShared/Unified)` buffers (expert arena, staging) - on Adreno this IS the RAM copy, no duplicate
    pub host_shared: AtomicI64,
    /// weights copied to device memory (discrete GPU, or BI repack)
    pub weight_copies: AtomicI64,
    /// weights wrapped zero-copy (CL_MEM_USE_HOST_PTR over mmap pages) - not an extra copy
    pub weight_zero_copy: AtomicI64,
    /// internal scratch (MoE tables / h, attention partials, f16 GEMM tiles)
    pub scratch: AtomicI64,
}
impl ClMemStats {
    pub fn report(&self) -> String {
        let mb = |a: &AtomicI64| a.load(Ordering::Relaxed) as f64 / 1e6;
        format!(
            "opencl resident: device={:.1}MB host_shared={:.1}MB weight_copies={:.1}MB weight_zero_copy(no extra)={:.1}MB scratch={:.1}MB",
            mb(&self.device), mb(&self.host_shared), mb(&self.weight_copies), mb(&self.weight_zero_copy), mb(&self.scratch)
        )
    }
    /// Extra RAM this backend adds on a unified-memory device (everything except zero-copy wraps).
    pub fn extra_bytes(&self) -> i64 {
        self.device.load(Ordering::Relaxed) + self.weight_copies.load(Ordering::Relaxed) + self.scratch.load(Ordering::Relaxed)
            + self.host_shared.load(Ordering::Relaxed)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Layout {
    Aos,
    Bi,
    /// split-plane decode layout (kernels/soa.cl); dense F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K only
    Soa,
}

struct WeightEntry {
    mem: cl_mem,
    off: u64,
    layout: Layout,
    owned: bool,
    acct: (u8, i64),
}

struct Scratch {
    mem: cl_mem,
    cap: usize,
}

pub struct ClBackend {
    pub rt: Arc<Runtime>,
    grid_buf: cl_mem,
    grid_img: cl_mem,
    weights: Mutex<HashMap<u64, WeightEntry>>,
    scratch: Mutex<HashMap<&'static str, Scratch>>,
    pub stats: Arc<ClMemStats>,
    pub layout: Layout,
    pub zero_copy: bool,
    /// tokens above which matvec switches to dequant-f16 + tiled GEMM
    pub gemm_min_tok: usize,
    /// mv_soa: minimum work-groups per launch before the columns are split (MOB_CL_WG_TARGET)
    pub wg_target: usize,
    /// collect per-launch device time (ns) by kernel name when Some
    pub timing: Mutex<Option<HashMap<String, (u64, u64)>>>,
}
unsafe impl Send for ClBackend {}
unsafe impl Sync for ClBackend {}

pub const CL_QTYPES: &[QType] = &[
    QType::F32,
    QType::F16,
    QType::BF16,
    QType::Q8_0,
    QType::Q4_K,
    QType::Q5_K,
    QType::Q6_K,
    QType::IQ3_XXS,
    QType::IQ3_S,
    QType::IQ4_NL,
    QType::IQ4_XS,
];

impl ClBackend {
    pub fn new() -> Result<ClBackend> {
        let rt = Runtime::new().map_err(e2m)?;
        let mut grid: Vec<u32> = crate::tables::IQ3S_GRID.to_vec();
        grid.extend_from_slice(&crate::tables::IQ3XXS_GRID);
        // GRID_MODE 3 (local-memory tables) also needs kvalues_iq4nl and ksigns_iq2xs
        grid.extend(crate::tables::KVALUES_IQ4NL.iter().map(|&v| v as i32 as u32));
        grid.extend(crate::tables::KSIGNS_IQ2XS.iter().map(|&v| v as u32));
        let bytes: Vec<u8> = grid.iter().flat_map(|v| v.to_le_bytes()).collect();
        let grid_buf = rt.create_buffer(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes.len(), bytes.as_ptr() as *mut c_void).map_err(e2m)?;
        let grid_img = if rt.opts.grid_mode == 2 { rt.image_u32(grid_buf, grid.len()).map_err(e2m)? } else { std::ptr::null_mut() };
        let env = |k: &str| std::env::var(k).ok();
        let layout = match env("MOB_CL_LAYOUT").as_deref() {
            Some("bi") => Layout::Bi,
            Some("aos") => Layout::Aos,
            _ => Layout::Soa,
        };
        let zero_copy = rt.info.unified_memory && env("MOB_CL_ZEROCOPY").as_deref() != Some("0");
        let wg_target = env("MOB_CL_WG_TARGET").and_then(|v| v.parse().ok()).unwrap_or(rt.info.compute_units as usize * 16);
        Ok(ClBackend {
            rt,
            grid_buf,
            grid_img,
            weights: Mutex::new(HashMap::new()),
            scratch: Mutex::new(HashMap::new()),
            stats: Arc::new(ClMemStats::default()),
            layout,
            zero_copy,
            gemm_min_tok: env("MOB_CL_GEMM_MIN").and_then(|v| v.parse().ok()).unwrap_or(16),
            wg_target,
            timing: Mutex::new(None),
        })
    }

    pub fn describe(&self) -> String {
        let i = &self.rt.info;
        format!(
            "{} | {} | {} | CUs={} {}MHz | unified={} | grid_mode={} subgroups={} lws={} layout={:?} zero_copy={}",
            i.platform, i.name, i.version, i.compute_units, i.clock_mhz, i.unified_memory, self.rt.opts.grid_mode,
            self.rt.opts.subgroups, self.rt.opts.lws, self.layout, self.zero_copy
        )
    }

    fn grid_arg(&self) -> Arg {
        Arg::Mem(if self.rt.opts.grid_mode == 2 { self.grid_img } else { self.grid_buf })
    }

    pub fn bm(&self, b: &Buf) -> Result<(cl_mem, u64)> {
        match b.downcast::<ClStorage>() {
            Some(s) => Ok((s.mem, b.off as u64)),
            None => unsup("buffer not allocated by the OpenCL backend"),
        }
    }

    fn launch(&self, prog: &str, name: &str, args: &[Arg], global: &[usize], local: Option<&[usize]>) -> Result<()> {
        let k = self.rt.kernel(prog, name).map_err(e2m)?;
        let timed = self.timing.lock().unwrap().is_some();
        let t = self.rt.launch(k, args, global, local, timed).map_err(e2m)?;
        if let Some(ns) = t {
            if let Some(m) = self.timing.lock().unwrap().as_mut() {
                let e = m.entry(name.to_string()).or_insert((0, 0));
                e.0 += ns;
                e.1 += 1;
            }
        }
        Ok(())
    }

    /// Grow-only internal scratch buffer.
    fn scratch(&self, key: &'static str, bytes: usize) -> Result<cl_mem> {
        let mut s = self.scratch.lock().unwrap();
        if let Some(e) = s.get(key) {
            if e.cap >= bytes {
                return Ok(e.mem);
            }
        }
        let cap = bytes.next_power_of_two().max(4096);
        let mem = self.rt.create_buffer(CL_MEM_READ_WRITE, cap, std::ptr::null_mut()).map_err(e2m)?;
        if let Some(old) = s.insert(key, Scratch { mem, cap }) {
            self.rt.release(old.mem);
            self.stats.scratch.fetch_sub(old.cap as i64, Ordering::Relaxed);
        }
        self.stats.scratch.fetch_add(cap as i64, Ordering::Relaxed);
        Ok(mem)
    }
    fn scratch_upload(&self, key: &'static str, data: &[u8]) -> Result<cl_mem> {
        let m = self.scratch(key, data.len())?;
        self.rt.write(m, 0, data).map_err(e2m)?;
        Ok(m)
    }

    /// Resolve a weight to (cl_mem, byte offset, layout), uploading / wrapping on first use (cached by id).
    pub fn weight(&self, w: &WeightRef) -> Result<(cl_mem, u64, Layout)> {
        if !CL_QTYPES.contains(&w.qtype) {
            return unsup(format!("opencl: qtype {:?}", w.qtype));
        }
        if w.shape[1] % 32 != 0 || w.shape[1] % w.qtype.block_size() != 0 {
            return unsup(format!("opencl: cols {} not a multiple of the block", w.shape[1]));
        }
        if let WeightData::Device(b) = &w.data {
            let (m, o) = self.bm(b)?;
            return Ok((m, o, Layout::Aos));
        }
        let mut cache = self.weights.lock().unwrap();
        if let Some(e) = cache.get(&w.id) {
            return Ok((e.mem, e.off, e.layout));
        }
        let WeightData::Host(hb) = &w.data else { unreachable!() };
        let bytes = hb.bytes();
        let n = w.nbytes();
        let soa = if self.layout == Layout::Soa && repack::soa_supported(w.qtype) {
            if matches!(w.qtype, QType::F32 | QType::F16 | QType::BF16) { Some(None) } else { repack::repack_soa(w.qtype, w.shape[0], w.shape[1], &bytes[..n]).map(Some) }
        } else {
            None
        };
        let entry = if let Some(Some(rp)) = soa {
            // quantized SOA planes: an owned copy (replaces, not duplicates, the mmap pages once the engine
            // drops them; same byte count as the GGUF tensor)
            let mem = self.rt.create_buffer(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, rp.len(), rp.as_ptr() as *mut c_void).map_err(e2m)?;
            self.stats.weight_copies.fetch_add(n as i64, Ordering::Relaxed);
            WeightEntry { mem, off: 0, layout: Layout::Soa, owned: true, acct: (0, n as i64) }
        } else if soa.is_some() && self.zero_copy {
            let p = bytes.as_ptr() as usize;
            let base = p & !4095usize;
            let end = (p + n + 4095) & !4095usize;
            let mem = self.rt.create_buffer(CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, end - base, base as *mut c_void).map_err(e2m)?;
            self.stats.weight_zero_copy.fetch_add(n as i64, Ordering::Relaxed);
            WeightEntry { mem, off: (p - base) as u64, layout: Layout::Soa, owned: true, acct: (1, n as i64) }
        } else if soa.is_some() {
            let mem = self.rt.create_buffer(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n, bytes.as_ptr() as *mut c_void).map_err(e2m)?;
            self.stats.weight_copies.fetch_add(n as i64, Ordering::Relaxed);
            WeightEntry { mem, off: 0, layout: Layout::Soa, owned: true, acct: (0, n as i64) }
        } else if self.layout == Layout::Bi {
            let rp = repack::repack_bi(w.qtype, w.shape[0], w.shape[1], &bytes[..n]);
            let mem = self.rt.create_buffer(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, rp.len(), rp.as_ptr() as *mut c_void).map_err(e2m)?;
            self.stats.weight_copies.fetch_add(n as i64, Ordering::Relaxed);
            WeightEntry { mem, off: 0, layout: Layout::Bi, owned: true, acct: (0, n as i64) }
        } else if self.zero_copy {
            let p = bytes.as_ptr() as usize;
            let base = p & !4095usize;
            let end = (p + n + 4095) & !4095usize;
            let mem = self.rt.create_buffer(CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, end - base, base as *mut c_void).map_err(e2m)?;
            self.stats.weight_zero_copy.fetch_add(n as i64, Ordering::Relaxed);
            WeightEntry { mem, off: (p - base) as u64, layout: Layout::Aos, owned: true, acct: (1, n as i64) }
        } else {
            let mem = self.rt.create_buffer(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n, bytes.as_ptr() as *mut c_void).map_err(e2m)?;
            self.stats.weight_copies.fetch_add(n as i64, Ordering::Relaxed);
            WeightEntry { mem, off: 0, layout: Layout::Aos, owned: true, acct: (0, n as i64) }
        };
        let r = (entry.mem, entry.off, entry.layout);
        cache.insert(w.id, entry);
        Ok(r)
    }

    /// Drop a cached weight upload (e.g. when the expert store evicts it).
    pub fn evict_weight(&self, id: u64) {
        if let Some(e) = self.weights.lock().unwrap().remove(&id) {
            if e.owned {
                self.rt.release(e.mem);
            }
            let c = if e.acct.0 == 0 { &self.stats.weight_copies } else { &self.stats.weight_zero_copy };
            c.fetch_sub(e.acct.1, Ordering::Relaxed);
        }
    }

    /// y[t, :] (n_tok x rows) = x (n_tok x cols) . W^T  with explicit row strides (used by tests/bench too).
    pub fn matvec_raw(&self, w: &WeightRef, x: (cl_mem, u64), y: (cl_mem, u64), n_tok: usize, beta: f32) -> Result<()> {
        let (wm, wo, layout) = self.weight(w)?;
        let [rows, cols] = w.shape;
        let prog = format!("q{}", w.qtype.ggml_id());
        if layout == Layout::Soa {
            return self.matvec_soa(w, wm, wo, x, y, n_tok, beta);
        }
        if n_tok >= self.gemm_min_tok {
            // prefill: dequantise row tiles to f16, tiled GEMM. Tile size bounded to 32 MB of f16.
            if layout != Layout::Aos {
                return unsup("gemm path needs AOS weights");
            }
            let tile = ((32usize << 20) / (cols * 2)).max(16).min(rows) / 16 * 16;
            let tile = tile.max(16).min(rows);
            let wf16 = self.scratch("gemm_w16", tile * cols * 2)?;
            let mut r0 = 0;
            while r0 < rows {
                let nr = tile.min(rows - r0);
                self.launch(&prog, "dequant_f16", &[Arg::Mem(wm), Arg::U64(wo), Arg::U32(cols as u32), Arg::U32(r0 as u32), Arg::Mem(wf16), self.grid_arg()],
                    &[cols / 32, nr], None)?;
                self.launch("ops", "gemm_f16w", &[Arg::Mem(wf16), Arg::U32(nr as u32), Arg::U32(cols as u32), Arg::Mem(x.0), Arg::U64(x.1),
                    Arg::U32(n_tok as u32), Arg::Mem(y.0), Arg::U64(y.1 + 4 * r0 as u64), Arg::U32(rows as u32), Arg::F32(beta)],
                    &[nr.div_ceil(16) * 16, n_tok.div_ceil(16) * 16], Some(&[16, 16]))?;
                r0 += nr;
            }
            return Ok(());
        }
        let maxt = self.rt.opts.maxt;
        let mut t0 = 0;
        while t0 < n_tok {
            let nt = maxt.min(n_tok - t0);
            let xo = x.1 + (t0 * cols * 4) as u64;
            let yo = y.1 + (t0 * rows * 4) as u64;
            let args = [Arg::Mem(wm), Arg::U64(wo), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::Mem(x.0), Arg::U64(xo), Arg::U32(cols as u32),
                Arg::Mem(y.0), Arg::U64(yo), Arg::U32(rows as u32), Arg::U32(nt as u32), Arg::F32(beta), self.grid_arg()];
            match layout {
                Layout::Aos => {
                    let (al, arw) = (self.rt.opts.al, self.rt.opts.arw);
                    self.launch(&prog, "mv_aos", &args, &[al, rows.div_ceil(arw) * arw], Some(&[al, arw]))?
                }
                Layout::Bi => {
                    let (sp, rpg) = (self.rt.opts.split, self.rt.opts.rpg);
                    self.launch(&prog, "mv_bi", &args, &[sp, rows.div_ceil(rpg) * rpg], Some(&[sp, rpg]))?
                }
                Layout::Soa => unreachable!(),
            }
            t0 += nt;
        }
        Ok(())
    }

    fn matvec_soa(&self, w: &WeightRef, wm: cl_mem, wo: u64, x: (cl_mem, u64), y: (cl_mem, u64), n_tok: usize, beta: f32) -> Result<()> {
        let [rows, cols] = w.shape;
        let prog = format!("q{}", w.qtype.ggml_id());
        if x.1 % 16 != 0 || wo % 16 != 0 {
            return unsup("soa matvec needs 16-byte aligned x / weight");
        }
        if n_tok >= self.gemm_min_tok {
            let tile = ((32usize << 20) / (cols * 2)).max(16).min(rows) / 16 * 16;
            let tile = tile.max(16).min(rows);
            let wf16 = self.scratch("gemm_w16", tile * cols * 2)?;
            let mut r0 = 0;
            while r0 < rows {
                let nr = tile.min(rows - r0);
                self.launch(&prog, "soa_dequant_f16", &[Arg::Mem(wm), Arg::U64(wo), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(r0 as u32), Arg::Mem(wf16)],
                    &[cols / 8, nr], None)?;
                self.launch("ops", "gemm_f16w", &[Arg::Mem(wf16), Arg::U32(nr as u32), Arg::U32(cols as u32), Arg::Mem(x.0), Arg::U64(x.1),
                    Arg::U32(n_tok as u32), Arg::Mem(y.0), Arg::U64(y.1 + 4 * r0 as u64), Arg::U32(rows as u32), Arg::F32(beta)],
                    &[nr.div_ceil(16) * 16, n_tok.div_ceil(16) * 16], Some(&[16, 16]))?;
                r0 += nr;
            }
            return Ok(());
        }
        let o = &self.rt.opts;
        let rows_per_wg = o.srl * o.srw;
        let wgs = rows.div_ceil(rows_per_wg);
        // enough work-groups in flight to cover DRAM latency: split the columns when there are few rows
        let target = self.wg_target;
        // (measured on the PC: worth a second launch only for >= 1 MB matrices with very few rows, e.g. the F32
        // router 256x2048: 109 -> 25 us; below that the fixed launch cost dominates)
        let ksplit = if wgs * 4 >= target || w.nbytes() < (1 << 20) { 1 } else { target.div_ceil(wgs).min((cols / 8 / o.sl).max(1)).min(64) };
        let part = if ksplit > 1 { self.scratch("soa_part", ksplit * o.smaxt.min(n_tok) * rows * 4)? } else { self.grid_buf };
        let mut t0 = 0;
        while t0 < n_tok {
            let nt = o.smaxt.min(n_tok - t0);
            let xo = x.1 + (t0 * cols * 4) as u64;
            let yo = y.1 + (t0 * rows * 4) as u64;
            self.launch(&prog, "mv_soa", &[Arg::Mem(wm), Arg::U64(wo), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::Mem(x.0), Arg::U64(xo),
                Arg::U32(cols as u32), Arg::Mem(y.0), Arg::U64(yo), Arg::U32(rows as u32), Arg::U32(nt as u32), Arg::F32(beta),
                Arg::U32(ksplit as u32), Arg::Mem(part)],
                &[o.sl * ksplit, wgs * o.srw], Some(&[o.sl, o.srw]))?;
            if ksplit > 1 {
                self.launch(&prog, "soa_reduce", &[Arg::Mem(part), Arg::U32(ksplit as u32), Arg::U32(rows as u32), Arg::U32(nt as u32),
                    Arg::Mem(y.0), Arg::U64(yo), Arg::U32(rows as u32), Arg::F32(beta)], &[rows.div_ceil(64) * 64, nt], Some(&[64, 1]))?;
            }
            t0 += nt;
        }
        Ok(())
    }

    /// Fused h = silu(G x) * (U x) (both SOA, same qtype/shape): one launch, x read once.
    /// Submit the queued kernels (no wait): lets the GPU run while the caller computes on the CPU.
    pub fn flush(&self) -> Result<()> {
        self.rt.flush().map_err(e2m)
    }

    pub fn gate_up_silu(&self, g: &WeightRef, u: &WeightRef, x: &Buf, h: &Buf, n_tok: usize) -> Result<()> {
        if g.qtype != u.qtype || g.shape != u.shape {
            return unsup("gate_up_silu: gate/up differ");
        }
        let (gm, go, gl) = self.weight(g)?;
        let (um, uo, ul) = self.weight(u)?;
        if gl != Layout::Soa || ul != Layout::Soa {
            return unsup("gate_up_silu needs SOA weights");
        }
        let (xm, xo) = self.bm(x)?;
        let (hm, ho) = self.bm(h)?;
        if xo % 16 != 0 {
            return unsup("gate_up_silu: x alignment");
        }
        let [rows, cols] = g.shape;
        let o = &self.rt.opts;
        let prog = format!("q{}", g.qtype.ggml_id());
        let mut t0 = 0;
        while t0 < n_tok {
            let nt = o.smaxt.min(n_tok - t0);
            self.launch(&prog, "mv_soa_gu", &[Arg::Mem(gm), Arg::U64(go), Arg::Mem(um), Arg::U64(uo), Arg::U32(rows as u32), Arg::U32(cols as u32),
                Arg::Mem(xm), Arg::U64(xo + (t0 * cols * 4) as u64), Arg::U32(cols as u32), Arg::Mem(hm), Arg::U64(ho + (t0 * rows * 4) as u64), Arg::U32(nt as u32)],
                &[o.sl, rows.div_ceil(o.srw) * o.srw], Some(&[o.sl, o.srw]))?;
            t0 += nt;
        }
        Ok(())
    }

    fn moe_group(&self, jobs: &[&ExpertJob], x: (cl_mem, u64), y: (cl_mem, u64)) -> Result<()> {
        let gq = jobs[0].gate.qtype;
        let dq = jobs[0].down.qtype;
        let inter = jobs[0].gate.shape[0];
        let hidden = jobs[0].gate.shape[1];
        // Arena: all expert matrices must live in one cl_mem (expert-cache arena or one stacked tensor).
        let mut arena: Option<cl_mem> = None;
        let mut offs: Vec<u64> = Vec::with_capacity(jobs.len() * 3);
        let mut same = true;
        for j in jobs {
            for w in [&j.gate, &j.up, &j.down] {
                match &w.data {
                    WeightData::Device(b) => {
                        let (m, o) = self.bm(b)?;
                        if arena.is_some() && arena != Some(m) {
                            same = false;
                        }
                        arena = Some(m);
                        offs.push(o);
                    }
                    WeightData::Host(_) => same = false,
                }
            }
        }
        let arena = if same && arena.is_some() {
            arena.unwrap()
        } else {
            // slow path: stage the expert bytes into one scratch arena (a CPU->GPU copy per call)
            offs.clear();
            let mut staged: Vec<u8> = Vec::new();
            for j in jobs {
                for w in [&j.gate, &j.up, &j.down] {
                    let v = w.view().ok_or_else(|| MobError::Unsupported("expert not host-visible".into()))?;
                    while staged.len() % 64 != 0 {
                        staged.push(0);
                    }
                    offs.push(staged.len() as u64);
                    staged.extend_from_slice(&v.data[..w.nbytes()]);
                }
            }
            self.scratch_upload("moe_stage", &staged)?
        };
        // group by token
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&i| jobs[i].token);
        let mut offs_s = Vec::with_capacity(offs.len());
        let mut tok = Vec::new();
        let mut wt = Vec::new();
        let mut starts = vec![0i32];
        let mut tid = Vec::new();
        for (n, &i) in order.iter().enumerate() {
            offs_s.extend_from_slice(&offs[3 * i..3 * i + 3]);
            tok.push(jobs[i].token as i32);
            wt.push(jobs[i].weight);
            if n > 0 && jobs[i].token != jobs[order[n - 1]].token {
                starts.push(n as i32);
            }
            if n == 0 || jobs[i].token != jobs[order[n - 1]].token {
                tid.push(jobs[i].token as i32);
            }
        }
        starts.push(order.len() as i32);
        let b = |v: &[u8]| v.to_vec();
        let m_offs = self.scratch_upload("moe_offs", &b(bytemuck_u64(&offs_s)))?;
        let m_tok = self.scratch_upload("moe_tok", &b(bytemuck_i32(&tok)))?;
        let m_wt = self.scratch_upload("moe_wt", &b(bytemuck_f32(&wt)))?;
        let m_st = self.scratch_upload("moe_starts", &b(bytemuck_i32(&starts)))?;
        let m_tid = self.scratch_upload("moe_tid", &b(bytemuck_i32(&tid)))?;
        let m_h = self.scratch("moe_h", jobs.len() * inter * 4)?;
        let (al, arw) = (self.rt.opts.al, self.rt.opts.arw);
        self.launch(&format!("q{}", gq.ggml_id()), "moe_gate_up",
            &[Arg::Mem(arena), Arg::Mem(m_offs), Arg::Mem(m_tok), Arg::U32(inter as u32), Arg::U32(hidden as u32), Arg::Mem(x.0), Arg::U64(x.1),
              Arg::U32(hidden as u32), Arg::Mem(m_h), self.grid_arg()],
            &[al, inter.div_ceil(arw) * arw, jobs.len()], Some(&[al, arw, 1]))?;
        self.launch(&format!("q{}", dq.ggml_id()), "moe_down",
            &[Arg::Mem(arena), Arg::Mem(m_offs), Arg::Mem(m_wt), Arg::Mem(m_st), Arg::Mem(m_tid), Arg::U32(hidden as u32), Arg::U32(inter as u32),
              Arg::Mem(m_h), Arg::Mem(y.0), Arg::U64(y.1), Arg::U32(hidden as u32), Arg::F32(1.0), self.grid_arg()],
            &[al, hidden.div_ceil(arw) * arw, tid.len()], Some(&[al, arw, 1]))?;
        // tables/h are reused by the next call: make sure this one has consumed them (in-order queue -> no-op
        // ordering-wise, but scratch_upload uses blocking writes that already serialise).
        Ok(())
    }
}

fn bytemuck_u64(v: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) }
}
fn bytemuck_i32(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn bytemuck_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

impl Drop for ClBackend {
    fn drop(&mut self) {
        for (_, e) in self.weights.lock().unwrap().drain() {
            if e.owned {
                self.rt.release(e.mem);
            }
        }
        for (_, s) in self.scratch.lock().unwrap().drain() {
            self.rt.release(s.mem);
        }
        self.rt.release(self.grid_img);
        self.rt.release(self.grid_buf);
    }
}

const OPS: &[&str] = &[
    "RmsNorm", "RmsNormGated", "L2Norm", "Rope", "SiluMul", "Sigmoid", "Axpy", "Softmax", "TopK", "Conv1dCausal",
    "DeltaNet", "QsaIndexerScore", "QsaAttention", "HcMix", "HcInject",
    // device-resident forward (ResOp)
    "CopyRows", "Scale", "Fill", "GateMul", "HcPreAct", "DeltaNetGates", "PleGate",
];

impl Backend for ClBackend {
    fn name(&self) -> &str {
        "opencl"
    }
    fn caps(&self) -> BackendCaps {
        BackendCaps {
            matvec_qtypes: CL_QTYPES.to_vec(),
            moe_qtypes: CL_QTYPES.to_vec(),
            ops: OPS.to_vec(),
            max_buffer: self.rt.info.max_alloc as usize,
            unified_memory: self.rt.info.unified_memory,
            max_batch: 512,
        }
    }
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf> {
        let (flags, host) = match kind {
            MemKind::DeviceLocal => (CL_MEM_READ_WRITE, false),
            MemKind::HostShared | MemKind::Unified => (CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, self.rt.info.unified_memory),
        };
        let mem = self.rt.create_buffer(flags, bytes, std::ptr::null_mut()).map_err(e2m)?;
        // Host pointer only where it is the same memory the GPU reads (unified memory). On a discrete GPU the
        // engine must go through upload()/download().
        let hp = if host && std::env::var("MOB_CL_HOSTPTR").as_deref() != Ok("0") { Some(self.rt.map(mem, bytes.max(4)).map_err(e2m)?) } else { None };
        let c = if kind == MemKind::DeviceLocal { &self.stats.device } else { &self.stats.host_shared };
        c.fetch_add(bytes as i64, Ordering::Relaxed);
        // zero-fill (ops never allocate; callers expect zeroed state buffers like HostStorage)
        if hp.is_none() && bytes > 0 {
            self.rt.write(mem, 0, &vec![0u8; bytes]).map_err(e2m)?;
        } else if let Some(p) = hp {
            unsafe { std::ptr::write_bytes(p, 0, bytes) };
        }
        Ok(Buf::new(Arc::new(ClStorage { rt: self.rt.clone(), mem, len: bytes, kind, host: hp, mem_stats: self.stats.clone(), acct: bytes as i64 })))
    }
    fn upload(&self, dst: &Buf, off: usize, src: &[u8]) -> Result<()> {
        let (m, o) = self.bm(dst)?;
        if let Some(p) = dst.host_ptr() {
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), p.add(off), src.len()) };
            return Ok(());
        }
        self.rt.write(m, o as usize + off, src).map_err(e2m)
    }
    fn download(&self, src: &Buf, off: usize, dst: &mut [u8]) -> Result<()> {
        let (m, o) = self.bm(src)?;
        if let Some(p) = src.host_ptr() {
            self.rt.finish().map_err(e2m)?;
            unsafe { std::ptr::copy_nonoverlapping(p.add(off), dst.as_mut_ptr(), dst.len()) };
            return Ok(());
        }
        self.rt.read(m, o as usize + off, dst).map_err(e2m)
    }
    fn matvec(&self, w: &WeightRef, x: &Buf, y: &Buf, n_tok: usize) -> Result<()> {
        let xm = self.bm(x)?;
        let ym = self.bm(y)?;
        self.matvec_raw(w, xm, ym, n_tok, 0.0)
    }
    fn moe_experts(&self, jobs: &[ExpertJob], x: &Buf, y: &Buf) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let xm = self.bm(x)?;
        let ym = self.bm(y)?;
        for j in jobs {
            for w in [&j.gate, &j.up, &j.down] {
                if !CL_QTYPES.contains(&w.qtype) || w.shape[1] % 32 != 0 {
                    return unsup(format!("opencl moe: {:?} {:?}", w.qtype, w.shape));
                }
            }
            if j.gate.qtype != j.up.qtype {
                return unsup("opencl moe: gate/up qtypes differ");
            }
        }
        // group by (gate type, down type, shapes)
        let mut groups: Vec<(QType, QType, [usize; 2], Vec<&ExpertJob>)> = Vec::new();
        for j in jobs {
            match groups.iter_mut().find(|g| g.0 == j.gate.qtype && g.1 == j.down.qtype && g.2 == j.gate.shape) {
                Some(g) => g.3.push(j),
                None => groups.push((j.gate.qtype, j.down.qtype, j.gate.shape, vec![j])),
            }
        }
        for (_, _, _, g) in &groups {
            self.moe_group(g, xm, ym)?;
            if groups.len() > 1 {
                // scratch tables are shared between groups
                self.rt.finish().map_err(e2m)?;
            }
        }
        Ok(())
    }
    fn op(&self, op: &Op, args: &[&Buf]) -> Result<()> {
        let a: Vec<(cl_mem, u64)> = args.iter().map(|b| self.bm(b)).collect::<Result<_>>()?;
        let m = |i: usize| [Arg::Mem(a[i].0), Arg::U64(a[i].1)];
        let lws = self.rt.opts.lws;
        let cat = |parts: &[&[Arg]]| -> Vec<Arg> { parts.iter().flat_map(|p| p.iter().copied()).collect() };
        match *op {
            Op::RmsNorm { rows, n, group, eps } => {
                let group = if group == 0 { n } else { group };
                if n % group != 0 {
                    return unsup("rmsnorm group");
                }
                let ng = rows * n / group;
                self.launch("ops", "rmsnorm", &cat(&[&m(0), &m(1), &m(2), &[Arg::U32(n as u32), Arg::U32(group as u32), Arg::F32(eps)]]), &[ng * lws], Some(&[lws]))
            }
            Op::RmsNormGated { rows, n, eps, act } => {
                let s = matches!(act, mob_core::backend::GateAct::Sigmoid) as u32;
                self.launch("ops", "rmsnorm_gated", &cat(&[&m(0), &m(1), &m(2), &m(3), &[Arg::U32(n as u32), Arg::F32(eps), Arg::U32(s)]]), &[rows * lws], Some(&[lws]))
            }
            Op::L2Norm { rows, n, eps } => self.launch("ops", "l2norm", &cat(&[&m(0), &[Arg::U32(n as u32), Arg::F32(eps)]]), &[rows * lws], Some(&[lws])),
            Op::Rope { n_tok, n_heads, head_dim, rot_dims, theta } => self.launch(
                "ops", "rope_neox",
                &cat(&[&m(0), &m(1), &[Arg::U32(n_heads as u32), Arg::U32(head_dim as u32), Arg::U32(rot_dims as u32), Arg::F32(theta)]]),
                &[rot_dims / 2, n_heads, n_tok], None),
            Op::SiluMul { n } => self.launch("ops", "silu_mul", &cat(&[&m(0), &m(1), &m(2), &[Arg::U32(n as u32)]]), &[n.div_ceil(64) * 64], Some(&[64])),
            Op::Sigmoid { n } => self.launch("ops", "sigmoid_ip", &cat(&[&m(0), &[Arg::U32(n as u32)]]), &[n.div_ceil(64) * 64], Some(&[64])),
            Op::Axpy { n, alpha } => self.launch("ops", "axpy", &cat(&[&m(0), &m(1), &[Arg::U32(n as u32), Arg::F32(alpha)]]), &[n.div_ceil(64) * 64], Some(&[64])),
            Op::Softmax { rows, n } => self.launch("ops", "softmax_rows", &cat(&[&m(0), &[Arg::U32(n as u32)]]), &[rows * lws], Some(&[lws])),
            Op::TopK { rows, n, k } => {
                if n > 1024 || k > 64 {
                    return unsup("topk n>1024 or k>64");
                }
                self.launch("ops", "topk_rows", &cat(&[&m(0), &m(1), &m(2), &[Arg::U32(n as u32), Arg::U32(k as u32)]]), &[rows * lws], Some(&[lws]))
            }
            Op::Conv1dCausal { n_tok, channels, kernel, dilation, silu } => self.launch(
                "ops", "conv1d_causal",
                &cat(&[&m(0), &m(1), &m(2), &m(3), &[Arg::U32(n_tok as u32), Arg::U32(channels as u32), Arg::U32(kernel as u32), Arg::U32(dilation as u32), Arg::U32(silu as u32)]]),
                &[channels.div_ceil(64) * 64], Some(&[64])),
            Op::DeltaNet { n_tok, n_v_heads, dk, dv } => {
                if dk > 128 || dv > self.rt.info.max_wg {
                    return unsup("deltanet dk>128");
                }
                self.launch("ops", "deltanet",
                    &cat(&[&m(0), &m(1), &m(2), &m(3), &m(4), &m(5), &m(6), &[Arg::U32(n_tok as u32), Arg::U32(n_v_heads as u32), Arg::U32(dk as u32)]]),
                    &[n_v_heads * dv], Some(&[dv]))
            }
            Op::QsaIndexerScore { n_tok, heads, d, n_groups } => {
                if d % 4 != 0 {
                    return unsup("indexer d%4");
                }
                self.launch("ops", "qsa_indexer_score",
                    &cat(&[&m(0), &m(1), &m(2), &[Arg::U32(heads as u32), Arg::U32(d as u32), Arg::U32(n_groups as u32), Arg::U32(0)]]),
                    &[n_groups.div_ceil(64) * 64, n_tok], Some(&[64, 1]))
            }
            Op::QsaAttention { n_tok, n_q, n_kv, head_dim, n_sel, kv_len: _ } => {
                let ch = 256usize.min(self.rt.info.max_wg).min(n_sel.next_power_of_two().max(32));
                let nsplit = n_sel.div_ceil(ch).max(1);
                let part = self.scratch("attn_part", n_tok * n_q * nsplit * (head_dim + 2) * 4)?;
                self.launch("ops", "qsa_attn_split",
                    &cat(&[&m(0), &m(1), &m(2), &m(3), &[Arg::Mem(part), Arg::U64(0), Arg::U32(n_q as u32), Arg::U32(n_kv as u32), Arg::U32(head_dim as u32),
                        Arg::U32(n_sel as u32), Arg::U32(nsplit as u32), Arg::U32(0)]]),
                    &[ch * nsplit, n_q, n_tok], Some(&[ch, 1, 1]))?;
                self.launch("ops", "qsa_attn_combine",
                    &cat(&[&[Arg::Mem(part), Arg::U64(0)], &m(4), &[Arg::U32(n_q as u32), Arg::U32(head_dim as u32), Arg::U32(nsplit as u32)]]),
                    &[head_dim, n_q, n_tok], None)
            }
            Op::HcMix { n_tok, streams, hidden } => self.launch("ops", "hc_mix",
                &cat(&[&m(0), &m(1), &m(2), &[Arg::U32(streams as u32), Arg::U32(hidden as u32)]]), &[hidden.div_ceil(64) * 64, n_tok], Some(&[64, 1])),
            Op::HcInject { n_tok, streams, hidden } => self.launch("ops", "hc_inject",
                &cat(&[&m(0), &m(1), &m(2), &[Arg::U32(streams as u32), Arg::U32(hidden as u32)]]), &[(streams * hidden).div_ceil(64) * 64, n_tok], Some(&[64, 1])),
            Op::Custom(ref s) => unsup(format!("opencl custom op {s}")),
        }
    }
    fn op_res(&self, op: &ResOp, args: &[&Buf]) -> Result<()> {
        let a: Vec<(cl_mem, u64)> = args.iter().map(|b| self.bm(b)).collect::<Result<_>>()?;
        let m = |i: usize| [Arg::Mem(a[i].0), Arg::U64(a[i].1)];
        let lws = self.rt.opts.lws;
        let cat = |parts: &[&[Arg]]| -> Vec<Arg> { parts.iter().flat_map(|p| p.iter().copied()).collect() };
        let g1 = |n: usize| [n.div_ceil(64).max(1) * 64];
        match *op {
            ResOp::CopyRows { rows, n, src_stride, dst_stride } => {
                if rows == 0 || n == 0 {
                    return Ok(());
                }
                self.launch("ops", "res_copy_rows", &cat(&[&m(0), &m(1), &[Arg::U32(n as u32), Arg::U32(src_stride as u32), Arg::U32(dst_stride as u32)]]),
                    &[n.div_ceil(64) * 64, rows], Some(&[64, 1]))
            }
            ResOp::Scale { n, alpha } => self.launch("ops", "res_scale", &cat(&[&m(0), &[Arg::U32(n as u32), Arg::F32(alpha)]]), &g1(n), Some(&[64])),
            ResOp::Fill { n, value } => self.launch("ops", "res_fill", &cat(&[&m(0), &[Arg::U32(n as u32), Arg::F32(value)]]), &g1(n), Some(&[64])),
            ResOp::GateMul { n } => self.launch("ops", "res_gate_mul", &cat(&[&m(0), &m(1), &[Arg::U32(n as u32)]]), &g1(n), Some(&[64])),
            ResOp::HcPreAct { n_tok, dr, rank, streams, inject } => {
                if n_tok == 0 {
                    return Ok(());
                }
                self.launch("ops", "res_hc_preact",
                    &cat(&[&m(0), &m(1), &m(2), &[Arg::U32(dr as u32), Arg::U32(rank as u32), Arg::U32(streams as u32), Arg::U32(inject as u32)]]),
                    &[(rank + streams).div_ceil(64) * 64, n_tok], Some(&[64, 1]))
            }
            ResOp::DeltaNetGates { n_tok, n_v_heads } => {
                if n_tok == 0 {
                    return Ok(());
                }
                self.launch("ops", "res_dn_gates", &cat(&[&m(0), &m(1), &m(2), &m(3), &m(4), &[Arg::U32(n_v_heads as u32)]]),
                    &[n_v_heads.div_ceil(64) * 64, n_tok], Some(&[64, 1]))
            }
            ResOp::PleGate { n_tok, streams, hidden } => {
                if n_tok == 0 || streams == 0 {
                    return Ok(());
                }
                self.launch("ops", "res_ple_gate", &cat(&[&m(0), &m(1), &m(2), &m(3), &[Arg::U32(streams as u32), Arg::U32(hidden as u32)]]),
                    &[streams * lws, n_tok], Some(&[lws, 1]))
            }
        }
    }
    fn sync(&self) -> Result<()> {
        self.rt.finish().map_err(e2m)
    }
    /// Weights served from a backend-owned copy (SOA / Bi repacks, discrete-GPU copies). Zero-copy wraps of the
    /// mmap (F32/F16/BF16 and AOS on unified memory) are NOT listed: their pages are what the GPU reads.
    fn owned_weights(&self) -> Vec<u64> {
        if std::env::var("MOB_CL_OWNED").as_deref() == Ok("0") {
            return Vec::new(); // A/B: keep the mmap pages (RSS comparison)
        }
        self.weights.lock().unwrap().iter().filter(|(_, e)| e.acct.0 == 0).map(|(k, _)| *k).collect()
    }
}

/// `Backend` over a shared `ClBackend` (lets the hetero scheduler keep a typed handle for fused kernels).
pub struct ClShared(pub Arc<ClBackend>);
impl Backend for ClShared {
    fn name(&self) -> &str { self.0.name() }
    fn caps(&self) -> BackendCaps { self.0.caps() }
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf> { self.0.alloc(bytes, kind) }
    fn upload(&self, dst: &Buf, off: usize, src: &[u8]) -> Result<()> { self.0.upload(dst, off, src) }
    fn download(&self, src: &Buf, off: usize, dst: &mut [u8]) -> Result<()> { self.0.download(src, off, dst) }
    fn matvec(&self, w: &WeightRef, x: &Buf, y: &Buf, n_tok: usize) -> Result<()> { self.0.matvec(w, x, y, n_tok) }
    fn moe_experts(&self, jobs: &[ExpertJob], x: &Buf, y: &Buf) -> Result<()> { self.0.moe_experts(jobs, x, y) }
    fn op(&self, op: &Op, args: &[&Buf]) -> Result<()> { self.0.op(op, args) }
    fn op_res(&self, op: &ResOp, args: &[&Buf]) -> Result<()> { self.0.op_res(op, args) }
    fn sync(&self) -> Result<()> { self.0.sync() }
    fn owned_weights(&self) -> Vec<u64> { self.0.owned_weights() }
}
