//! Metal dispatcher (macOS, objc2-metal). Only type-checked on this Windows machine (`cargo check --target
//! aarch64-apple-darwin`): it has never run. See NOTES.md "needs the user".
//!
//! Memory model (unified memory, "SSD is home"):
//! * activations / KV / state / expert arena: `newBufferWithLength:options:` with StorageModeShared; the CPU writes
//!   through `contents()` (pread of experts lands directly in the arena slot), the GPU reads the same pages;
//! * weights from the mmap'd GGUF: `newBufferWithBytesNoCopy:length:options:deallocator:` over the 16 KiB page range
//!   enclosing exactly that tensor (page cache page == GPU page, no copy). Per tensor, not per big window: binding a
//!   buffer makes all of it resident, and a window over interleaved expert tensors would page in and wire experts;
//! * residency: one MTLResidencySet attached to the queue holds the dense weights, lm_head and the arena
//!   (`make_resident`), so their pages stay wired across command buffers; experts outside the arena never are.
use crate::dispatch::{Arg, Dispatcher, Launch};
use mob_core::backend::{BufStorage, WeightData};
use mob_core::{Buf, MemKind, MobError, Result, WeightRef};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::any::Any;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

pub const PAGE: usize = crate::arena::PAGE;

pub struct MetalStorage {
    pub buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub len: usize,
    ptr: *mut u8,
    /// keeps an mmap / Vec alive under a no-copy buffer
    _owner: Option<Arc<dyn Any + Send + Sync>>,
}
unsafe impl Send for MetalStorage {}
unsafe impl Sync for MetalStorage {}
impl BufStorage for MetalStorage {
    fn len(&self) -> usize {
        self.len
    }
    fn kind(&self) -> MemKind {
        MemKind::Unified
    }
    fn host_ptr(&self) -> Option<*mut u8> {
        Some(self.ptr)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct Open {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    n: usize,
}

pub struct MetalDispatcher {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pub has_mpp: bool,
    pipelines: Mutex<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    open: Mutex<Option<Open>>,
    last: Mutex<Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>>,
    nocopy: Mutex<HashMap<u64, Arc<MetalStorage>>>,
    residency: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    /// Commit policy. Default `usize::MAX`: `sync()` is the only commit point, so everything between two syncs
    /// (a whole resident layer: ~40 syncs per token) is ONE command buffer with ONE compute encoder.
    /// `MOB_METAL_LAUNCHES_PER_CB=N` adds non-blocking intermediate commits every N launches, letting the GPU start
    /// while the CPU is still encoding (an A/B knob for the Mac; waits still happen only in `sync()`).
    pub launches_per_cb: usize,
    /// bytes copied because a no-copy wrap was impossible (should stay 0)
    pub copied_bytes: std::sync::atomic::AtomicU64,
    /// weight ids behind those copies (reported through `Backend::owned_weights`)
    copied_ids: Mutex<std::collections::HashSet<u64>>,
}
unsafe impl Send for MetalDispatcher {}
unsafe impl Sync for MetalDispatcher {}

fn err(e: impl std::fmt::Display) -> MobError {
    MobError::Other(format!("metal: {e}"))
}

impl MetalDispatcher {
    /// `metallib`: optional precompiled library (scripts/build_macos.sh); otherwise the MSL is compiled at runtime.
    pub fn new(metallib: Option<&std::path::Path>) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| err("no Metal device"))?;
        let queue = device.newCommandQueue().ok_or_else(|| err("newCommandQueue"))?;
        let m5 = device.supportsFamily(MTLGPUFamily::Metal4) && device.supportsFamily(MTLGPUFamily::Apple10);
        let compile = |mpp: bool| -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
            let opts = MTLCompileOptions::new();
            // numerics parity with the CPU reference: no fast-math reassociation (kernels are bandwidth bound anyway)
            opts.setMathMode(MTLMathMode::Safe);
            if mpp {
                opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
            }
            let src = NSString::from_str(&crate::kernels::msl_source(mpp));
            device.newLibraryWithSource_options_error(&src, Some(&opts)).map_err(|e| err(e.localizedDescription()))
        };
        let (library, has_mpp) = if let Some(p) = metallib {
            let url = objc2_foundation::NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()));
            let lib = device.newLibraryWithURL_error(&url).map_err(|e| err(e.localizedDescription()))?;
            let has = lib.newFunctionWithName(&NSString::from_str(crate::kernels::MPP_KERNELS[0])).is_some();
            (lib, has)
        } else if m5 && std::env::var_os("MOB_METAL_NO_MPP").is_none() {
            match compile(true) {
                Ok(l) => (l, true),
                Err(e) => {
                    eprintln!("mob-apple: Metal 4 tensor-op library failed ({e}); using simdgroup kernels");
                    (compile(false)?, false)
                }
            }
        } else {
            (compile(false)?, false)
        };
        let residency = {
            let d = MTLResidencySetDescriptor::new();
            d.setLabel(Some(&NSString::from_str("mob-apple wired working set")));
            unsafe { d.setInitialCapacity(4096) };
            device.newResidencySetWithDescriptor_error(&d).ok()
        };
        if let Some(rs) = &residency {
            queue.addResidencySet(rs);
        }
        Ok(MetalDispatcher {
            device,
            queue,
            library,
            has_mpp,
            pipelines: Mutex::new(HashMap::new()),
            open: Mutex::new(None),
            last: Mutex::new(None),
            nocopy: Mutex::new(HashMap::new()),
            residency,
            launches_per_cb: std::env::var("MOB_METAL_LAUNCHES_PER_CB").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0).unwrap_or(usize::MAX),
            copied_bytes: Default::default(),
            copied_ids: Default::default(),
        })
    }

    pub fn describe(&self) -> String {
        format!(
            "Metal device {} | unified {} | recommendedMaxWorkingSetSize {:.2} GB | maxBufferLength {:.2} GB | Metal4+Apple10 (M5 tensor ops) {} | residency set {}",
            self.device.name(),
            self.device.hasUnifiedMemory(),
            self.device.recommendedMaxWorkingSetSize() as f64 / 1e9,
            self.device.maxBufferLength() as f64 / 1e9,
            self.has_mpp,
            self.residency.is_some()
        )
    }

    /// GPU wired limit as Metal reports it (= iogpu.wired_limit_mb if raised, else the macOS default).
    pub fn wired_limit(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    fn pipeline(&self, name: &str) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let mut g = self.pipelines.lock().unwrap();
        if let Some(p) = g.get(name) {
            return Ok(p.clone());
        }
        let f = self.library.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| MobError::Unsupported(format!("metal: no kernel {name}")))?;
        let p = self.device.newComputePipelineStateWithFunction_error(&f).map_err(|e| err(e.localizedDescription()))?;
        g.insert(name.to_string(), p.clone());
        Ok(p)
    }

    fn storage<'a>(b: &'a Buf) -> Result<&'a MetalStorage> {
        b.downcast::<MetalStorage>().ok_or_else(|| MobError::Unsupported("metal: buffer not allocated by the Metal backend".into()))
    }

    /// Wire a buffer (dense weights, lm_head, the expert arena) through the queue's residency set.
    pub fn make_resident(&self, b: &Buf) -> Result<()> {
        let rs = match &self.residency {
            Some(r) => r,
            None => return Ok(()), // pre-macOS-15: Metal makes buffers resident per command buffer
        };
        let st = Self::storage(b)?;
        let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*st.buf);
        rs.addAllocation(alloc);
        rs.commit();
        rs.requestResidency();
        Ok(())
    }

    fn flush_locked(&self, open: &mut Option<Open>) {
        if let Some(o) = open.take() {
            o.enc.endEncoding();
            o.cb.commit();
            *self.last.lock().unwrap() = Some(o.cb);
        }
    }

    /// No-copy MTLBuffer over the page range enclosing [ptr, ptr+len); returns (storage, offset of ptr inside it).
    fn nocopy(&self, key: u64, ptr: *const u8, len: usize, owner: Arc<dyn Any + Send + Sync>) -> Result<(Arc<MetalStorage>, usize)> {
        let a0 = (ptr as usize) & !(PAGE - 1);
        let off = ptr as usize - a0;
        let span = crate::arena::round_up(off + len, PAGE);
        if let Some(s) = self.nocopy.lock().unwrap().get(&key) {
            return Ok((s.clone(), off));
        }
        let opts = MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        let b = unsafe { self.device.newBufferWithBytesNoCopy_length_options_deallocator(NonNull::new(a0 as *mut _).unwrap(), span, opts, None) };
        let st = match b {
            Some(buf) => Arc::new(MetalStorage { buf, len: span, ptr: a0 as *mut u8, _owner: Some(owner) }),
            None => {
                // not a single VM region (e.g. a small heap Vec): fall back to one copy and account for it
                let buf = self.device.newBufferWithLength_options(span, MTLResourceOptions::StorageModeShared).ok_or_else(|| err("newBufferWithLength"))?;
                let p = buf.contents().as_ptr() as *mut u8;
                unsafe { std::ptr::copy_nonoverlapping(a0 as *const u8, p, span) };
                self.copied_bytes.fetch_add(span as u64, std::sync::atomic::Ordering::Relaxed);
                self.copied_ids.lock().unwrap().insert(key);
                Arc::new(MetalStorage { buf, len: span, ptr: p, _owner: None })
            }
        };
        let mut g = self.nocopy.lock().unwrap();
        if g.len() > 8192 {
            g.clear(); // expert weights wrapped in mmap mode: bounded cache of wrappers
        }
        g.insert(key, st.clone());
        Ok((st, off))
    }
}

impl Dispatcher for MetalDispatcher {
    fn name(&self) -> &str {
        "metal"
    }
    fn launch(&self, l: &Launch) -> Result<()> {
        let pso = self.pipeline(&l.kernel)?;
        let mut g = self.open.lock().unwrap();
        if g.is_none() {
            let cb = self.queue.commandBuffer().ok_or_else(|| err("commandBuffer"))?;
            let enc = cb.computeCommandEncoder().ok_or_else(|| err("computeCommandEncoder"))?;
            *g = Some(Open { cb, enc, n: 0 });
        }
        let o = g.as_mut().unwrap();
        o.enc.setComputePipelineState(&pso);
        for (i, a) in l.args.iter().enumerate() {
            match a {
                Arg::Buf(b) => {
                    let st = Self::storage(b)?;
                    unsafe { o.enc.setBuffer_offset_atIndex(Some(&st.buf), b.off, i) };
                }
                Arg::Bytes(v) => unsafe {
                    o.enc.setBytes_length_atIndex(NonNull::new(v.as_ptr() as *mut _).unwrap(), v.len(), i);
                },
            }
        }
        for u in &l.uses {
            let st = Self::storage(u)?;
            let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*st.buf);
            o.enc.useResource_usage(r, MTLResourceUsage::Read);
        }
        if l.shmem > 0 {
            unsafe { o.enc.setThreadgroupMemoryLength_atIndex(crate::arena::round_up(l.shmem as usize, 16), 0) };
        }
        let grid = MTLSize { width: l.grid[0] as usize, height: l.grid[1] as usize, depth: l.grid[2] as usize };
        let tg = MTLSize { width: l.tg[0] as usize, height: l.tg[1] as usize, depth: l.tg[2] as usize };
        o.enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
        o.n += 1;
        if o.n >= self.launches_per_cb {
            self.flush_locked(&mut g);
        }
        Ok(())
    }
    fn alloc(&self, bytes: usize, _kind: MemKind) -> Result<Buf> {
        // Apple silicon: every kind is unified, StorageModeShared (page-aligned, CPU-visible, zero-copy for the GPU)
        let buf = self
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or(MobError::OutOfMemory { requested: bytes, budget: self.device.recommendedMaxWorkingSetSize() as usize })?;
        let ptr = buf.contents().as_ptr() as *mut u8;
        Ok(Buf::new(Arc::new(MetalStorage { buf, len: bytes, ptr, _owner: None })))
    }
    fn wrap_weight(&self, w: &WeightRef) -> Result<Buf> {
        match &w.data {
            WeightData::Device(b) => {
                Self::storage(b)?;
                Ok(b.clone())
            }
            WeightData::Host(h) => {
                let bytes = h.bytes();
                let (st, off) = self.nocopy(w.id, bytes.as_ptr(), bytes.len(), h.owner().clone())?;
                let st: Arc<dyn BufStorage> = st;
                Ok(Buf::new(st).slice(off, bytes.len()))
            }
        }
    }
    fn sync(&self) -> Result<()> {
        {
            let mut g = self.open.lock().unwrap();
            self.flush_locked(&mut g);
        }
        if let Some(cb) = self.last.lock().unwrap().take() {
            cb.waitUntilCompleted();
            if let Some(e) = cb.error() {
                return Err(err(e.localizedDescription()));
            }
        }
        Ok(())
    }
    fn owned_weights(&self) -> Vec<u64> {
        self.copied_ids.lock().unwrap().iter().copied().collect()
    }
    fn device_addr(&self, b: &Buf) -> Result<u64> {
        Ok(Self::storage(b)?.buf.gpuAddress() + b.off as u64)
    }
    fn has_kernel(&self, name: &str) -> bool {
        self.library.newFunctionWithName(&NSString::from_str(name)).is_some()
    }
    fn max_buffer(&self) -> usize {
        self.device.maxBufferLength()
    }
}

pub type MetalBackend = crate::backend::MslBackend<MetalDispatcher>;
/// Uses the metallib named by `MOB_METALLIB` (scripts/build_macos.sh) if set, else compiles the MSL at runtime.
pub fn metal_backend() -> Result<MetalBackend> {
    let lib = std::env::var_os("MOB_METALLIB").map(std::path::PathBuf::from);
    Ok(crate::backend::MslBackend::new(MetalDispatcher::new(lib.as_deref())?))
}
