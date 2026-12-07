//! Minimal OpenCL 1.2/2.0/3.0 C API, loaded at runtime (no link-time dependency).
//!
//! Android: there is no libOpenCL.so in the NDK; the vendor driver lives in `/vendor/lib64/libOpenCL.so`
//! (Adreno). Apps must declare it in the manifest (`<uses-native-library android:name="libOpenCL.so"/>`),
//! adb-shell executables can dlopen it directly. Windows: `OpenCL.dll` (ICD loader shipped with GPU drivers).
//! Linux: `libOpenCL.so.1` (ocl-icd / Khronos ICD loader).
#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_void, CString};

pub type cl_int = i32;
pub type cl_uint = u32;
pub type cl_ulong = u64;
pub type cl_bitfield = u64;
pub type cl_platform_id = *mut c_void;
pub type cl_device_id = *mut c_void;
pub type cl_context = *mut c_void;
pub type cl_command_queue = *mut c_void;
pub type cl_mem = *mut c_void;
pub type cl_program = *mut c_void;
pub type cl_kernel = *mut c_void;
pub type cl_event = *mut c_void;

pub const CL_SUCCESS: cl_int = 0;
pub const CL_DEVICE_TYPE_GPU: cl_bitfield = 1 << 2;
pub const CL_DEVICE_TYPE_ALL: cl_bitfield = 0xFFFF_FFFF;
pub const CL_PLATFORM_NAME: cl_uint = 0x0902;
pub const CL_PLATFORM_VERSION: cl_uint = 0x0901;
pub const CL_DEVICE_NAME: cl_uint = 0x102B;
pub const CL_DEVICE_VENDOR: cl_uint = 0x102C;
pub const CL_DEVICE_VERSION: cl_uint = 0x102F;
pub const CL_DRIVER_VERSION: cl_uint = 0x102D;
pub const CL_DEVICE_EXTENSIONS: cl_uint = 0x1030;
pub const CL_DEVICE_MAX_COMPUTE_UNITS: cl_uint = 0x1002;
pub const CL_DEVICE_MAX_WORK_GROUP_SIZE: cl_uint = 0x1004;
pub const CL_DEVICE_MAX_CLOCK_FREQUENCY: cl_uint = 0x100C;
pub const CL_DEVICE_GLOBAL_MEM_SIZE: cl_uint = 0x101F;
pub const CL_DEVICE_MAX_MEM_ALLOC_SIZE: cl_uint = 0x1010;
pub const CL_DEVICE_LOCAL_MEM_SIZE: cl_uint = 0x1023;
pub const CL_DEVICE_HOST_UNIFIED_MEMORY: cl_uint = 0x1035;
pub const CL_DEVICE_IMAGE_MAX_BUFFER_SIZE: cl_uint = 0x1040;
pub const CL_DEVICE_OPENCL_C_VERSION: cl_uint = 0x103D;

pub const CL_MEM_READ_WRITE: cl_bitfield = 1 << 0;
pub const CL_MEM_WRITE_ONLY: cl_bitfield = 1 << 1;
pub const CL_MEM_READ_ONLY: cl_bitfield = 1 << 2;
pub const CL_MEM_USE_HOST_PTR: cl_bitfield = 1 << 3;
pub const CL_MEM_ALLOC_HOST_PTR: cl_bitfield = 1 << 4;
pub const CL_MEM_COPY_HOST_PTR: cl_bitfield = 1 << 5;
pub const CL_MAP_READ: cl_bitfield = 1 << 0;
pub const CL_MAP_WRITE: cl_bitfield = 1 << 1;
pub const CL_MAP_WRITE_INVALIDATE_REGION: cl_bitfield = 1 << 2;

pub const CL_QUEUE_PROFILING_ENABLE: cl_bitfield = 1 << 1;
pub const CL_PROGRAM_BUILD_LOG: cl_uint = 0x1183;
pub const CL_PROFILING_COMMAND_START: cl_uint = 0x1282;
pub const CL_PROFILING_COMMAND_END: cl_uint = 0x1283;
pub const CL_KERNEL_WORK_GROUP_SIZE: cl_uint = 0x11B0;

pub const CL_MEM_OBJECT_IMAGE1D_BUFFER: cl_uint = 0x10F6;
pub const CL_R: cl_uint = 0x10B0;
pub const CL_RGBA: cl_uint = 0x10B5;
pub const CL_UNSIGNED_INT32: cl_uint = 0x10DC;
pub const CL_FLOAT: cl_uint = 0x10DE;
pub const CL_HALF_FLOAT: cl_uint = 0x10DD;

#[repr(C)]
pub struct cl_image_format {
    pub image_channel_order: cl_uint,
    pub image_channel_data_type: cl_uint,
}
#[repr(C)]
pub struct cl_image_desc {
    pub image_type: cl_uint,
    pub image_width: usize,
    pub image_height: usize,
    pub image_depth: usize,
    pub image_array_size: usize,
    pub image_row_pitch: usize,
    pub image_slice_pitch: usize,
    pub num_mip_levels: cl_uint,
    pub num_samples: cl_uint,
    pub buffer: cl_mem,
}

macro_rules! cl_api {
    ($( fn $name:ident ( $($arg:ident : $ty:ty),* ) -> $ret:ty ; )*) => {
        /// Function table resolved from the OpenCL ICD loader / vendor library.
        pub struct Api { _lib: Lib, $( pub $name: unsafe extern "system" fn($($ty),*) -> $ret, )* }
        impl Api {
            pub fn load() -> Result<Api, String> {
                let lib = Lib::open_first(&candidates())?;
                unsafe {
                    Ok(Api { $( $name: std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($ty),*) -> $ret>(
                        lib.sym(stringify!($name)).ok_or_else(|| format!("missing symbol {}", stringify!($name)))?), )*
                        _lib: lib })
                }
            }
        }
    };
}

cl_api! {
    fn clGetPlatformIDs(n: cl_uint, p: *mut cl_platform_id, np: *mut cl_uint) -> cl_int;
    fn clGetPlatformInfo(p: cl_platform_id, name: cl_uint, sz: usize, v: *mut c_void, ret: *mut usize) -> cl_int;
    fn clGetDeviceIDs(p: cl_platform_id, t: cl_bitfield, n: cl_uint, d: *mut cl_device_id, nd: *mut cl_uint) -> cl_int;
    fn clGetDeviceInfo(d: cl_device_id, name: cl_uint, sz: usize, v: *mut c_void, ret: *mut usize) -> cl_int;
    fn clCreateContext(props: *const isize, n: cl_uint, d: *const cl_device_id, cb: *const c_void, ud: *mut c_void, err: *mut cl_int) -> cl_context;
    fn clCreateCommandQueue(c: cl_context, d: cl_device_id, props: cl_bitfield, err: *mut cl_int) -> cl_command_queue;
    fn clCreateProgramWithSource(c: cl_context, n: cl_uint, s: *const *const c_char, l: *const usize, err: *mut cl_int) -> cl_program;
    fn clBuildProgram(p: cl_program, n: cl_uint, d: *const cl_device_id, opts: *const c_char, cb: *const c_void, ud: *mut c_void) -> cl_int;
    fn clGetProgramBuildInfo(p: cl_program, d: cl_device_id, name: cl_uint, sz: usize, v: *mut c_void, ret: *mut usize) -> cl_int;
    fn clCreateKernel(p: cl_program, name: *const c_char, err: *mut cl_int) -> cl_kernel;
    fn clSetKernelArg(k: cl_kernel, i: cl_uint, sz: usize, v: *const c_void) -> cl_int;
    fn clGetKernelWorkGroupInfo(k: cl_kernel, d: cl_device_id, name: cl_uint, sz: usize, v: *mut c_void, ret: *mut usize) -> cl_int;
    fn clEnqueueNDRangeKernel(q: cl_command_queue, k: cl_kernel, dim: cl_uint, off: *const usize, g: *const usize, l: *const usize, nw: cl_uint, wl: *const cl_event, ev: *mut cl_event) -> cl_int;
    fn clCreateBuffer(c: cl_context, flags: cl_bitfield, sz: usize, host: *mut c_void, err: *mut cl_int) -> cl_mem;
    fn clCreateImage(c: cl_context, flags: cl_bitfield, fmt: *const cl_image_format, desc: *const cl_image_desc, host: *mut c_void, err: *mut cl_int) -> cl_mem;
    fn clEnqueueWriteBuffer(q: cl_command_queue, m: cl_mem, block: cl_uint, off: usize, sz: usize, p: *const c_void, nw: cl_uint, wl: *const cl_event, ev: *mut cl_event) -> cl_int;
    fn clEnqueueReadBuffer(q: cl_command_queue, m: cl_mem, block: cl_uint, off: usize, sz: usize, p: *mut c_void, nw: cl_uint, wl: *const cl_event, ev: *mut cl_event) -> cl_int;
    fn clEnqueueCopyBuffer(q: cl_command_queue, s: cl_mem, d: cl_mem, so: usize, dof: usize, sz: usize, nw: cl_uint, wl: *const cl_event, ev: *mut cl_event) -> cl_int;
    fn clEnqueueMapBuffer(q: cl_command_queue, m: cl_mem, block: cl_uint, flags: cl_bitfield, off: usize, sz: usize, nw: cl_uint, wl: *const cl_event, ev: *mut cl_event, err: *mut cl_int) -> *mut c_void;
    fn clEnqueueUnmapMemObject(q: cl_command_queue, m: cl_mem, p: *mut c_void, nw: cl_uint, wl: *const cl_event, ev: *mut cl_event) -> cl_int;
    fn clFinish(q: cl_command_queue) -> cl_int;
    fn clFlush(q: cl_command_queue) -> cl_int;
    fn clWaitForEvents(n: cl_uint, e: *const cl_event) -> cl_int;
    fn clGetEventProfilingInfo(e: cl_event, name: cl_uint, sz: usize, v: *mut c_void, ret: *mut usize) -> cl_int;
    fn clReleaseEvent(e: cl_event) -> cl_int;
    fn clReleaseMemObject(m: cl_mem) -> cl_int;
    fn clReleaseKernel(k: cl_kernel) -> cl_int;
    fn clReleaseProgram(p: cl_program) -> cl_int;
    fn clReleaseCommandQueue(q: cl_command_queue) -> cl_int;
    fn clReleaseContext(c: cl_context) -> cl_int;
}

fn candidates() -> Vec<String> {
    if let Ok(p) = std::env::var("MOB_OPENCL_LIB") {
        return vec![p];
    }
    if cfg!(windows) {
        vec!["OpenCL.dll".into()]
    } else if cfg!(target_os = "android") {
        vec![
            "libOpenCL.so".into(),
            "/vendor/lib64/libOpenCL.so".into(),
            "/system/vendor/lib64/libOpenCL.so".into(),
            "/vendor/lib64/libOpenCL_adreno.so".into(),
        ]
    } else {
        vec!["libOpenCL.so.1".into(), "libOpenCL.so".into()]
    }
}

/// Tiny cross-platform dynamic library wrapper (dlopen / LoadLibrary).
pub struct Lib(*mut c_void);
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h: *mut c_void, name: *const c_char) -> *mut c_void;
}
#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(h: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

impl Lib {
    pub fn open(name: &str) -> Option<Lib> {
        let c = CString::new(name).ok()?;
        #[cfg(windows)]
        let h = unsafe { LoadLibraryA(c.as_ptr()) };
        #[cfg(unix)]
        let h = unsafe { dlopen(c.as_ptr(), 2 /* RTLD_NOW */) };
        if h.is_null() { None } else { Some(Lib(h)) }
    }
    pub fn open_first(names: &[String]) -> Result<Lib, String> {
        for n in names {
            if let Some(l) = Lib::open(n) {
                return Ok(l);
            }
        }
        #[cfg(unix)]
        let why = unsafe {
            let e = dlerror();
            if e.is_null() { String::new() } else { std::ffi::CStr::from_ptr(e).to_string_lossy().into_owned() }
        };
        #[cfg(windows)]
        let why = String::new();
        Err(format!("could not load any of {names:?} {why}"))
    }
    pub fn sym(&self, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        #[cfg(windows)]
        let p = unsafe { GetProcAddress(self.0, c.as_ptr()) };
        #[cfg(unix)]
        let p = unsafe { dlsym(self.0, c.as_ptr()) };
        if p.is_null() { None } else { Some(p) }
    }
}
