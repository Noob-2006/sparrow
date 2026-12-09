//! Thin CUDA runtime FFI shared by every crate (one static cudart per binary).
//! Kernels from any crate are `extern "C"` launchers taking raw device pointers
//! (`DevPtr`) plus a `cudaStream_t` (`Stream::raw()`), so they all interoperate.
#![allow(non_camel_case_types)]
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

pub type cudaStream_t = *mut c_void;
pub type cudaEvent_t = *mut c_void;

pub const MEMCPY_H2D: c_int = 1;
pub const MEMCPY_D2H: c_int = 2;
pub const MEMCPY_D2D: c_int = 3;
pub const HOST_ALLOC_PORTABLE: c_uint = 1;
pub const HOST_ALLOC_MAPPED: c_uint = 2;
pub const HOST_ALLOC_WRITECOMBINED: c_uint = 4;
pub const HOST_REGISTER_PORTABLE: c_uint = 1;
pub const STREAM_NON_BLOCKING: c_uint = 1;
pub const EVENT_DISABLE_TIMING: c_uint = 2;

unsafe extern "C" {
    fn cudaSetDevice(dev: c_int) -> c_int;
    fn cudaDeviceSynchronize() -> c_int;
    fn cudaMalloc(p: *mut *mut c_void, n: usize) -> c_int;
    fn cudaFree(p: *mut c_void) -> c_int;
    fn cudaHostAlloc(p: *mut *mut c_void, n: usize, flags: c_uint) -> c_int;
    fn cudaFreeHost(p: *mut c_void) -> c_int;
    fn cudaHostRegister(p: *mut c_void, n: usize, flags: c_uint) -> c_int;
    fn cudaHostUnregister(p: *mut c_void) -> c_int;
    fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int, s: cudaStream_t) -> c_int;
    fn cudaMemsetAsync(dst: *mut c_void, v: c_int, n: usize, s: cudaStream_t) -> c_int;
    fn cudaStreamCreateWithFlags(s: *mut cudaStream_t, flags: c_uint) -> c_int;
    fn cudaStreamDestroy(s: cudaStream_t) -> c_int;
    fn cudaStreamSynchronize(s: cudaStream_t) -> c_int;
    fn cudaStreamQuery(s: cudaStream_t) -> c_int;
    fn cudaStreamWaitEvent(s: cudaStream_t, e: cudaEvent_t, flags: c_uint) -> c_int;
    fn cudaEventCreateWithFlags(e: *mut cudaEvent_t, flags: c_uint) -> c_int;
    fn cudaEventRecord(e: cudaEvent_t, s: cudaStream_t) -> c_int;
    fn cudaEventSynchronize(e: cudaEvent_t) -> c_int;
    fn cudaEventQuery(e: cudaEvent_t) -> c_int;
    fn cudaEventDestroy(e: cudaEvent_t) -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn cudaGetErrorString(e: c_int) -> *const c_char;
    fn cudaGetLastError() -> c_int;
}

#[derive(Debug, thiserror::Error)]
#[error("CUDA error {code} in {op}: {msg}")]
pub struct CudaError {
    pub code: i32,
    pub op: &'static str,
    pub msg: String,
}

#[inline]
pub fn check(code: c_int, op: &'static str) -> Result<(), CudaError> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr(cudaGetErrorString(code)) }.to_string_lossy().into_owned();
    Err(CudaError { code, op, msg })
}

/// Call after launching a kernel through FFI.
pub fn last_error(op: &'static str) -> Result<(), CudaError> {
    check(unsafe { cudaGetLastError() }, op)
}
pub fn set_device(dev: i32) -> Result<(), CudaError> {
    check(unsafe { cudaSetDevice(dev) }, "cudaSetDevice")
}
pub fn device_synchronize() -> Result<(), CudaError> {
    check(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")
}
/// (free, total) bytes of VRAM.
pub fn mem_info() -> Result<(usize, usize), CudaError> {
    let (mut f, mut t) = (0usize, 0usize);
    check(unsafe { cudaMemGetInfo(&mut f, &mut t) }, "cudaMemGetInfo")?;
    Ok((f, t))
}

/// Raw device address. Plain data; ownership lives in `DeviceBuffer` (or a pool).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DevPtr(pub u64);
impl DevPtr {
    pub const NULL: DevPtr = DevPtr(0);
    pub fn offset(self, bytes: usize) -> DevPtr {
        DevPtr(self.0 + bytes as u64)
    }
    pub fn as_mut_ptr<T>(self) -> *mut T {
        self.0 as *mut T
    }
    pub fn as_ptr<T>(self) -> *const T {
        self.0 as *const T
    }
}

pub struct DeviceBuffer {
    ptr: DevPtr,
    len: usize,
}
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}
impl DeviceBuffer {
    pub fn new(len: usize) -> Result<Self, CudaError> {
        let mut p = std::ptr::null_mut();
        check(unsafe { cudaMalloc(&mut p, len.max(1)) }, "cudaMalloc")?;
        Ok(Self { ptr: DevPtr(p as u64), len })
    }
    pub fn ptr(&self) -> DevPtr {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn upload(&self, src: &[u8], s: &Stream) -> Result<(), CudaError> {
        assert!(src.len() <= self.len);
        memcpy_h2d(self.ptr, src.as_ptr(), src.len(), s)
    }
    pub fn download(&self, dst: &mut [u8], s: &Stream) -> Result<(), CudaError> {
        assert!(dst.len() <= self.len);
        memcpy_d2h(dst.as_mut_ptr(), self.ptr, dst.len(), s)
    }
    pub fn zero(&self, s: &Stream) -> Result<(), CudaError> {
        check(unsafe { cudaMemsetAsync(self.ptr.as_mut_ptr(), 0, self.len, s.raw()) }, "cudaMemsetAsync")
    }
}
impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe { cudaFree(self.ptr.as_mut_ptr()) };
    }
}

/// Page-locked host memory (DMA-able). NOTE: Windows/WDDM may cap total pinned
/// memory; allocate big pools once and sub-allocate, and report failures clearly.
pub struct PinnedBuffer {
    ptr: *mut u8,
    len: usize,
    registered: bool,
}
unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}
impl PinnedBuffer {
    pub fn new(len: usize) -> Result<Self, CudaError> {
        let mut p = std::ptr::null_mut();
        check(unsafe { cudaHostAlloc(&mut p, len.max(1), HOST_ALLOC_PORTABLE) }, "cudaHostAlloc")?;
        Ok(Self { ptr: p as *mut u8, len, registered: false })
    }
    /// Pin existing memory (e.g. an aligned Vec or VirtualAlloc region). Caller keeps it alive.
    /// # Safety
    /// `ptr..ptr+len` must stay valid and unmoved until this value is dropped.
    pub unsafe fn register(ptr: *mut u8, len: usize) -> Result<Self, CudaError> {
        check(unsafe { cudaHostRegister(ptr as *mut c_void, len, HOST_REGISTER_PORTABLE) }, "cudaHostRegister")?;
        Ok(Self { ptr, len, registered: true })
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
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        unsafe {
            if self.registered {
                cudaHostUnregister(self.ptr as *mut c_void);
            } else {
                cudaFreeHost(self.ptr as *mut c_void);
            }
        }
    }
}

pub struct Stream(cudaStream_t);
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}
impl Stream {
    pub fn new() -> Result<Self, CudaError> {
        let mut s = std::ptr::null_mut();
        check(unsafe { cudaStreamCreateWithFlags(&mut s, STREAM_NON_BLOCKING) }, "cudaStreamCreate")?;
        Ok(Self(s))
    }
    pub fn raw(&self) -> cudaStream_t {
        self.0
    }
    pub fn synchronize(&self) -> Result<(), CudaError> {
        api_trace("stream_sync");
        check(unsafe { cudaStreamSynchronize(self.0) }, "cudaStreamSynchronize")
    }
    /// Non-blocking query; on Windows (WDDM) it also submits the driver's pending command batch to the GPU, so
    /// queued launches start as soon as the GPU is free instead of at the next flush. Result ignored.
    pub fn flush(&self) {
        unsafe { cudaStreamQuery(self.0) };
    }
    pub fn wait(&self, e: &Event) -> Result<(), CudaError> {
        check(unsafe { cudaStreamWaitEvent(self.0, e.0, 0) }, "cudaStreamWaitEvent")
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { cudaStreamDestroy(self.0) };
    }
}

pub struct Event(cudaEvent_t);
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
impl Event {
    pub fn new() -> Result<Self, CudaError> {
        let mut e = std::ptr::null_mut();
        check(unsafe { cudaEventCreateWithFlags(&mut e, EVENT_DISABLE_TIMING) }, "cudaEventCreate")?;
        Ok(Self(e))
    }
    pub fn raw(&self) -> cudaEvent_t {
        self.0
    }
    pub fn record(&self, s: &Stream) -> Result<(), CudaError> {
        check(unsafe { cudaEventRecord(self.0, s.raw()) }, "cudaEventRecord")
    }
    pub fn synchronize(&self) -> Result<(), CudaError> {
        check(unsafe { cudaEventSynchronize(self.0) }, "cudaEventSynchronize")
    }
    /// true if all work before the record has completed.
    pub fn is_done(&self) -> bool {
        unsafe { cudaEventQuery(self.0) == 0 }
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cudaEventDestroy(self.0) };
    }
}

pub fn memcpy_h2d(dst: DevPtr, src: *const u8, n: usize, s: &Stream) -> Result<(), CudaError> {
    api_trace("h2d");
    check(unsafe { cudaMemcpyAsync(dst.as_mut_ptr(), src as *const c_void, n, MEMCPY_H2D, s.raw()) }, "memcpy_h2d")
}
pub fn memcpy_d2h(dst: *mut u8, src: DevPtr, n: usize, s: &Stream) -> Result<(), CudaError> {
    api_trace("d2h");
    check(unsafe { cudaMemcpyAsync(dst as *mut c_void, src.as_ptr(), n, MEMCPY_D2H, s.raw()) }, "memcpy_d2h")
}
pub fn memcpy_d2d(dst: DevPtr, src: DevPtr, n: usize, s: &Stream) -> Result<(), CudaError> {
    api_trace("d2d");
    check(unsafe { cudaMemcpyAsync(dst.as_mut_ptr(), src.as_ptr(), n, MEMCPY_D2D, s.raw()) }, "memcpy_d2d")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        set_device(0).unwrap();
        let s = Stream::new().unwrap();
        let d = DeviceBuffer::new(1024).unwrap();
        let mut h = PinnedBuffer::new(1024).unwrap();
        for (i, b) in h.as_mut_slice().iter_mut().enumerate() {
            *b = i as u8;
        }
        d.upload(h.as_slice(), &s).unwrap();
        let mut out = vec![0u8; 1024];
        d.download(&mut out, &s).unwrap();
        s.synchronize().unwrap();
        assert_eq!(out, h.as_slice());
    }
}

// Diagnostics (env MOE_API_TRACE=1): count host syncs / memcpys by calling site (first frame outside moe_api).
static API_TRACE: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> = std::sync::Mutex::new(None);
fn api_trace(kind: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("MOE_API_TRACE").is_some()) {
        return;
    }
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let mut site = Vec::new();
    for l in bt.lines() {
        let l = l.trim();
        if let Some(i) = l.find(": ") {
            let name = &l[i + 2..];
            if name.contains("moe_") && !name.contains("moe_api::cuda") && !name.contains("api_trace") {
                site.push(name.split("::h").next().unwrap_or(name).to_string());
                if site.len() == 3 {
                    break;
                }
            }
        }
    }
    let key = format!("{kind} <- {}", site.join(" <- "));
    *API_TRACE.lock().unwrap().get_or_insert_with(Default::default).entry(key).or_insert(0) += 1;
}
pub fn api_trace_report() -> Vec<(String, u64)> {
    let g = API_TRACE.lock().unwrap();
    let mut v: Vec<(String, u64)> = g.as_ref().map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect()).unwrap_or_default();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    v
}
