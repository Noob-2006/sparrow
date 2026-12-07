//! CPU execution of the MSL kernels (compiled as host C++ through `shim/msl_shim.hpp`, see build.rs).
//! Same binding model as Metal: argument n is `[[buffer(n)]]`, threadgroup memory is `[[threadgroup(0)]]`.
use crate::dispatch::{Arg, Dispatcher, Launch};
use mob_core::backend::{BufStorage, HostStorage, WeightData};
use mob_core::{Buf, MemKind, MobError, Result, WeightRef};
use std::any::Any;
use std::ffi::{c_char, c_void, CString};
use std::sync::Arc;

unsafe extern "C" {
    fn mob_apple_host_launch(name: *const c_char, bufs: *mut *mut c_void, grid: *const u32, tg: *const u32, shmem: u32) -> i32;
    fn mob_apple_host_kernel_count() -> i32;
    fn mob_apple_host_kernel_name(i: i32) -> *const c_char;
    fn mob_apple_host_workers() -> i32;
}

/// Borrowed weight bytes (mmap / Vec) viewed as a read-only "device" buffer. Zero-copy.
struct BorrowedStorage {
    ptr: *mut u8,
    len: usize,
    _owner: Arc<dyn Any + Send + Sync>,
}
unsafe impl Send for BorrowedStorage {}
unsafe impl Sync for BorrowedStorage {}
impl BufStorage for BorrowedStorage {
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

#[derive(Default)]
pub struct HostDispatcher {
    _p: (),
}

impl HostDispatcher {
    pub fn new() -> Self {
        HostDispatcher { _p: () }
    }
    pub fn kernel_names() -> Vec<String> {
        let n = unsafe { mob_apple_host_kernel_count() };
        (0..n).map(|i| unsafe { std::ffi::CStr::from_ptr(mob_apple_host_kernel_name(i)) }.to_string_lossy().into_owned()).collect()
    }
    pub fn workers() -> usize {
        unsafe { mob_apple_host_workers() as usize }
    }
}

impl Dispatcher for HostDispatcher {
    fn name(&self) -> &str {
        "metal-msl-on-cpu"
    }
    fn launch(&self, l: &Launch) -> Result<()> {
        // setBytes payloads are copied into 16-byte aligned storage (the kernels read structs with ulong fields)
        let mut bytes_store: Vec<Vec<u128>> = Vec::new();
        let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(l.args.len());
        for a in &l.args {
            match a {
                Arg::Buf(b) => ptrs.push(b.host_ptr().ok_or_else(|| MobError::Unsupported("host dispatcher: non-host buffer".into()))? as *mut c_void),
                Arg::Bytes(v) => {
                    let mut st = vec![0u128; v.len().div_ceil(16).max(1)];
                    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), st.as_mut_ptr() as *mut u8, v.len()) };
                    ptrs.push(st.as_mut_ptr() as *mut c_void);
                    bytes_store.push(st);
                }
            }
        }
        let name = CString::new(l.kernel.as_str()).unwrap();
        let rc = unsafe { mob_apple_host_launch(name.as_ptr(), ptrs.as_mut_ptr(), l.grid.as_ptr(), l.tg.as_ptr(), l.shmem) };
        drop(bytes_store);
        if rc != 0 {
            return Err(MobError::Unsupported(format!("host shim has no kernel {}", l.kernel)));
        }
        Ok(())
    }
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf> {
        Ok(Buf::new(Arc::new(HostStorage::new(bytes, kind))))
    }
    fn wrap_weight(&self, w: &WeightRef) -> Result<Buf> {
        match &w.data {
            WeightData::Device(b) => Ok(b.clone()),
            WeightData::Host(h) => {
                let bytes = h.bytes();
                Ok(Buf::new(Arc::new(BorrowedStorage { ptr: bytes.as_ptr() as *mut u8, len: bytes.len(), _owner: h.owner().clone() })))
            }
        }
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
    fn device_addr(&self, b: &Buf) -> Result<u64> {
        b.host_ptr().map(|p| p as u64).ok_or_else(|| mob_core::MobError::Unsupported("host: buffer without host pointer".into()))
    }
    fn has_kernel(&self, name: &str) -> bool {
        Self::kernel_names().iter().any(|k| k == name)
    }
    fn max_buffer(&self) -> usize {
        usize::MAX
    }
}

pub type HostMslBackend = crate::backend::MslBackend<HostDispatcher>;
pub fn host_backend() -> HostMslBackend {
    crate::backend::MslBackend::new(HostDispatcher::new())
}
