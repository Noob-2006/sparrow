//! Routed experts on the GPU: `CudaExpertKernels` (GpuExpertKernels) and the upload-on-demand
//! `NaiveMoeLayer` (MoeLayer) correctness baseline.
use crate::ffi::{self, EXP_MAXTOK, ExpTask};
use crate::gpu;
use anyhow::{Result, bail};
use moe_api::cuda::{DevPtr, DeviceBuffer, Event, PinnedBuffer, Stream, last_error, memcpy_h2d};
use moe_api::{ExpertDev, ExpertId, ExpertSlotLayout, ExpertStore, ExpertWork, GpuExpertKernels, Hidden, MoeLayer, Routing};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

struct RingSlot {
    pinned: PinnedBuffer,
    tasks: DeviceBuffer,
    hbuf: DeviceBuffer,
    done: Event,
    used: bool,
}

struct KInner {
    slots: Vec<RingSlot>,
    next: usize,
}

/// FP8 expert GEMV kernels over experts already resident in VRAM.
/// Items are grouped per expert into tasks of up to 8 tokens (one weight read serves all tokens of a task).
pub struct CudaExpertKernels {
    inner: Mutex<KInner>,
    hidden: usize,
    inter: usize,
}

const RING: usize = 4;

impl CudaExpertKernels {
    pub fn new(hidden: usize, inter: usize) -> Result<Self> {
        let ts = unsafe { ffi::moe_core_expert_task_size() } as usize;
        if ts != std::mem::size_of::<ExpTask>() {
            bail!("ExpTask layout mismatch: C {} vs Rust {}", ts, std::mem::size_of::<ExpTask>());
        }
        if hidden % 128 != 0 || inter % 128 != 0 {
            bail!("expert dims must be multiples of 128 (hidden {hidden}, inter {inter})");
        }
        let mut slots = Vec::new();
        for _ in 0..RING {
            slots.push(RingSlot {
                pinned: PinnedBuffer::new(256 * std::mem::size_of::<ExpTask>())?,
                tasks: DeviceBuffer::new(256 * std::mem::size_of::<ExpTask>())?,
                hbuf: DeviceBuffer::new(256 * EXP_MAXTOK * inter * 2)?,
                done: Event::new()?,
                used: false,
            });
        }
        Ok(Self { inner: Mutex::new(KInner { slots, next: 0 }), hidden, inter })
    }

    /// Group (token, expert) items into tasks.
    pub fn build_tasks(items: &[(ExpertWork, ExpertDev)]) -> (Vec<ExpTask>, usize) {
        let mut order: Vec<usize> = (0..items.len()).collect();
        order.sort_by_key(|&i| (items[i].1.gate.data.0, items[i].0.token));
        let mut tasks: Vec<ExpTask> = Vec::new();
        let mut max_tok = 0;
        let mut cur: Option<u64> = None;
        for i in order {
            let (w, d) = &items[i];
            let need_new = match (cur, tasks.last()) {
                (Some(g), Some(t)) => g != d.gate.data.0 || t.ntok as usize == EXP_MAXTOK,
                _ => true,
            };
            if need_new {
                tasks.push(ExpTask {
                    gate: d.gate.data.0,
                    gate_s: d.gate.scale_inv.0,
                    up: d.up.data.0,
                    up_s: d.up.scale_inv.0,
                    down: d.down.data.0,
                    down_s: d.down.scale_inv.0,
                    ntok: 0,
                    tok: [0; EXP_MAXTOK],
                    wt: [0.0; EXP_MAXTOK],
                });
                cur = Some(d.gate.data.0);
            }
            let t = tasks.last_mut().unwrap();
            t.tok[t.ntok as usize] = w.token as i32;
            t.wt[t.ntok as usize] = w.weight;
            t.ntok += 1;
            max_tok = max_tok.max(t.ntok as usize);
        }
        (tasks, max_tok)
    }
}

impl GpuExpertKernels for CudaExpertKernels {
    fn run(&self, x: &Hidden, out_f32: DevPtr, items: &[(ExpertWork, ExpertDev)], stream: &Stream) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if x.dim != self.hidden {
            bail!("expert input dim {} != hidden {}", x.dim, self.hidden);
        }
        let (tasks, max_tok) = Self::build_tasks(items);
        let mut g = self.inner.lock();
        let idx = g.next;
        g.next = (g.next + 1) % RING;
        let slot = &mut g.slots[idx];
        if slot.used {
            slot.done.synchronize()?; // previous user of this ring slot finished (pinned + device buffers reusable)
        }
        let tb = tasks.len() * std::mem::size_of::<ExpTask>();
        if slot.pinned.len() < tb {
            slot.pinned = PinnedBuffer::new(tb * 2)?;
            slot.tasks = DeviceBuffer::new(tb * 2)?;
        }
        let hb = tasks.len() * EXP_MAXTOK * self.inter * 2;
        if slot.hbuf.len() < hb {
            slot.hbuf = DeviceBuffer::new(hb * 2)?;
        }
        slot.pinned.as_mut_slice()[..tb].copy_from_slice(bytemuck::cast_slice(unsafe {
            std::slice::from_raw_parts(tasks.as_ptr() as *const u8, tb)
        }));
        // small task lists (decode) are read by the kernels straight from pinned memory (UVA zero-copy):
        // on WDDM a memcpy between kernels costs ~20 us of stream bubble
        let zero_copy = tasks.len() <= 64;
        if !zero_copy {
            memcpy_h2d(slot.tasks.ptr(), slot.pinned.as_ptr(), tb, stream)?;
        }
        let tptr = if zero_copy { slot.pinned.as_ptr() as *const ExpTask } else { slot.tasks.ptr().as_ptr() };
        unsafe {
            ffi::moe_core_experts(
                tptr as _,
                tasks.len() as i32,
                max_tok as i32,
                x.ptr.as_ptr(),
                x.dim as i32,
                self.hidden as i32,
                self.inter as i32,
                slot.hbuf.ptr().as_mut_ptr(),
                out_f32.as_mut_ptr(),
                self.hidden as i32,
                stream.raw(),
            )
        };
        last_error("moe_core_experts")?;
        slot.done.record(stream)?;
        slot.used = true;
        Ok(())
    }
}

/// Upload-on-demand MoE layer: experts are packed from the `ExpertStore` into a small VRAM slot pool
/// (LRU over `slots` entries) and computed with `GpuExpertKernels`. Correctness baseline (PCIe bound).
pub struct NaiveMoeLayer {
    store: Arc<dyn ExpertStore>,
    kernels: Arc<dyn GpuExpertKernels>,
    layout: ExpertSlotLayout,
    pool: DeviceBuffer,
    staging: PinnedBuffer,
    nslots: usize,
    /// slot -> (expert, last use tick)
    slot_owner: Vec<Option<(ExpertId, u64)>>,
    map: HashMap<ExpertId, usize>,
    tick: u64,
    pub uploads: u64,
    pub hits: u64,
}

impl NaiveMoeLayer {
    pub fn new(store: Arc<dyn ExpertStore>, kernels: Arc<dyn GpuExpertKernels>, nslots: usize) -> Result<Self> {
        let layout = store.layout();
        let nslots = nslots.max(1);
        Ok(Self {
            pool: DeviceBuffer::new(layout.total * nslots)?,
            staging: PinnedBuffer::new(layout.total * nslots)?,
            store,
            kernels,
            layout,
            nslots,
            slot_owner: vec![None; nslots],
            map: HashMap::new(),
            tick: 0,
            uploads: 0,
            hits: 0,
        })
    }

    fn lru_victim(&self, protect: &[usize]) -> usize {
        let mut best = None;
        for (i, o) in self.slot_owner.iter().enumerate() {
            if protect.contains(&i) {
                continue;
            }
            match o {
                None => return i,
                Some((_, t)) => {
                    if best.map(|(_, bt)| *t < bt).unwrap_or(true) {
                        best = Some((i, *t));
                    }
                }
            }
        }
        best.unwrap().0
    }
}

impl MoeLayer for NaiveMoeLayer {
    fn forward(&mut self, layer: usize, x: &Hidden, routing: &Routing, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        gpu::fill_f32(out_f32, 0.0, x.n_tokens * x.dim, stream)?;
        // distinct experts in first-use order
        let mut order: Vec<u16> = Vec::new();
        let mut per: HashMap<u16, Vec<ExpertWork>> = HashMap::new();
        for t in 0..routing.n_tokens {
            let (ids, ws) = routing.token(t);
            for (&e, &w) in ids.iter().zip(ws) {
                let v = per.entry(e).or_insert_with(|| {
                    order.push(e);
                    Vec::new()
                });
                v.push(ExpertWork { token: t as u32, expert: e, weight: w });
            }
        }
        for batch in order.chunks(self.nslots) {
            let mut protect = Vec::new();
            let mut items = Vec::new();
            let mut uploaded = false;
            for &e in batch {
                let id = ExpertId::new(layer, e as usize);
                self.tick += 1;
                let slot = if let Some(&s) = self.map.get(&id) {
                    self.hits += 1;
                    s
                } else {
                    let s = self.lru_victim(&protect);
                    if let Some((old, _)) = self.slot_owner[s] {
                        self.map.remove(&old);
                    }
                    let off = s * self.layout.total;
                    let dst = &mut self.staging.as_mut_slice()[off..off + self.layout.total];
                    self.store.pack_expert(id, dst);
                    memcpy_h2d(self.pool.ptr().offset(off), unsafe { self.staging.as_ptr().add(off) }, self.layout.total, stream)?;
                    self.map.insert(id, s);
                    self.uploads += 1;
                    uploaded = true;
                    s
                };
                self.slot_owner[slot] = Some((id, self.tick));
                protect.push(slot);
                let dev = self.layout.dev_view(self.pool.ptr().offset(slot * self.layout.total));
                for w in &per[&e] {
                    items.push((*w, dev));
                }
            }
            self.kernels.run(x, out_f32, &items, stream)?;
            if uploaded || order.len() > self.nslots {
                // staging slots / pool slots are reused by the next batch or layer
                stream.synchronize()?;
            }
        }
        Ok(())
    }
}

/// Device-side expert dispatch (round 2e): see `cuda/moe.cu` (`dd_build_kernel`, `dd_wait_add_kernel`).
pub mod dd {
    use crate::ffi::{self, DdArgs, DdMail, ExpTask};
    use anyhow::{Result, bail};
    use moe_api::cuda::{Stream, last_error};

    /// Check that the Rust mirrors of `DdArgs` / `DdMail` / `ExpTask` match the CUDA structs.
    pub fn check_layout() -> Result<()> {
        let (mut m, mut a) = (0i32, 0i32);
        let t = unsafe { ffi::moe_core_dd_sizes(&mut m, &mut a) } as usize;
        if m as usize != std::mem::size_of::<DdMail>() || a as usize != std::mem::size_of::<DdArgs>() || t != std::mem::size_of::<ExpTask>() {
            bail!("device-dispatch struct layout mismatch: C mail {m} args {a} task {t}, Rust {} {} {}", std::mem::size_of::<DdMail>(), std::mem::size_of::<DdArgs>(), std::mem::size_of::<ExpTask>());
        }
        Ok(())
    }

    /// Enqueue build + expert kernels (`part & 1`) and / or the CPU-result wait + add (`part & 2`) of one layer.
    /// # Safety
    /// All pointers in `a` and `hbuf` (device bf16 [T*K*8, inter]), `done` / `err` (pinned u32), `res`
    /// (pinned f32 [T, H]) must stay valid until the work has executed.
    pub unsafe fn dispatch(a: &DdArgs, inter: usize, hbuf: *mut u8, done: *const u32, res: *const f32, err: *mut u32, part: i32, s: &Stream) -> Result<()> {
        let rc = unsafe { ffi::moe_core_dd_dispatch(a, inter as i32, hbuf as _, done, res, err, part, s.raw()) };
        if rc != 0 {
            bail!("device dispatch: unsupported shape (T {} K {} H {})", a.t, a.k, a.h);
        }
        last_error("moe_core_dd_dispatch")?;
        Ok(())
    }
}
