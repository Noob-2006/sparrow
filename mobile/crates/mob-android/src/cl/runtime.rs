//! OpenCL runtime: device selection, program cache, kernel launches, buffers.
use super::ffi::*;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

pub type ClResult<T> = Result<T, String>;

fn chk(e: cl_int, what: &str) -> ClResult<()> {
    if e == CL_SUCCESS { Ok(()) } else { Err(format!("{what}: OpenCL error {e}")) }
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub platform: String,
    pub name: String,
    pub vendor: String,
    pub version: String,
    pub driver: String,
    pub c_version: String,
    pub extensions: String,
    pub compute_units: u32,
    pub clock_mhz: u32,
    pub global_mem: u64,
    pub max_alloc: u64,
    pub local_mem: u64,
    pub max_wg: usize,
    pub unified_memory: bool,
    pub image_max_buffer: usize,
}

impl DeviceInfo {
    pub fn has_ext(&self, e: &str) -> bool {
        self.extensions.split_whitespace().any(|x| x == e)
    }
    pub fn is_adreno(&self) -> bool {
        self.name.contains("Adreno") || self.vendor.contains("QUALCOMM") || self.vendor.contains("Qualcomm")
    }
}

/// Kernel-source feature switches (become -D macros).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BuildOpts {
    pub grid_mode: u32,
    pub subgroups: bool,
    pub lws: usize,
    pub maxt: usize,
    pub split: usize,
    pub rpg: usize,
    /// mv_soa: lanes per row, rows per lane, row sets per work-group, max tokens per launch
    pub sl: usize,
    pub srl: usize,
    pub srw: usize,
    pub smaxt: usize,
    /// AOS kernels: lanes per row, rows per work-group
    pub al: usize,
    pub arw: usize,
}

pub struct Runtime {
    pub api: Api,
    pub device: cl_device_id,
    pub ctx: cl_context,
    pub queue: cl_command_queue,
    pub info: DeviceInfo,
    pub opts: BuildOpts,
    programs: Mutex<HashMap<String, (cl_program, HashMap<String, cl_kernel>)>>,
}
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

pub const SRC_TABLES: &str = include_str!("kernels/tables.cl");
pub const SRC_COMMON: &str = include_str!("kernels/common.cl");
pub const SRC_QUANT: &str = include_str!("kernels/quant.cl");
pub const SRC_SOA: &str = include_str!("kernels/soa.cl");
pub const SRC_OPS: &str = include_str!("kernels/ops.cl");

fn str_info(api: &Api, f: impl Fn(usize, *mut c_void, *mut usize) -> cl_int) -> String {
    let _ = api;
    let mut n = 0usize;
    if f(0, null_mut(), &mut n) != CL_SUCCESS || n == 0 {
        return String::new();
    }
    let mut v = vec![0u8; n];
    f(n, v.as_mut_ptr() as *mut c_void, null_mut());
    while v.last() == Some(&0) {
        v.pop();
    }
    String::from_utf8_lossy(&v).into_owned()
}

impl Runtime {
    /// Pick a GPU device. `MOB_CL_DEVICE` = substring of the device name to prefer.
    pub fn new() -> ClResult<Arc<Runtime>> {
        let api = Api::load()?;
        unsafe {
            let mut np = 0u32;
            chk((api.clGetPlatformIDs)(0, null_mut(), &mut np), "clGetPlatformIDs")?;
            let mut plats = vec![null_mut(); np as usize];
            chk((api.clGetPlatformIDs)(np, plats.as_mut_ptr(), null_mut()), "clGetPlatformIDs")?;
            let want = std::env::var("MOB_CL_DEVICE").unwrap_or_default();
            let mut best: Option<(cl_platform_id, cl_device_id, DeviceInfo)> = None;
            for &p in &plats {
                let mut nd = 0u32;
                if (api.clGetDeviceIDs)(p, CL_DEVICE_TYPE_ALL, 0, null_mut(), &mut nd) != CL_SUCCESS || nd == 0 {
                    continue;
                }
                let mut devs = vec![null_mut(); nd as usize];
                (api.clGetDeviceIDs)(p, CL_DEVICE_TYPE_ALL, nd, devs.as_mut_ptr(), null_mut());
                for d in devs {
                    let info = Self::query(&api, p, d);
                    let score = if !want.is_empty() && info.name.contains(&want) { 2 } else { 0 }
                        + if info.compute_units > 0 { 1 } else { 0 };
                    let better = match &best {
                        None => true,
                        Some((_, _, b)) => {
                            let bs = if !want.is_empty() && b.name.contains(&want) { 2 } else { 0 } + 1;
                            score > bs
                        }
                    };
                    if better {
                        best = Some((p, d, info));
                    }
                }
            }
            let (_p, device, info) = best.ok_or("no OpenCL device")?;
            let mut err = 0;
            let ctx = (api.clCreateContext)(std::ptr::null(), 1, &device, std::ptr::null(), null_mut(), &mut err);
            chk(err, "clCreateContext")?;
            let queue = (api.clCreateCommandQueue)(ctx, device, CL_QUEUE_PROFILING_ENABLE, &mut err);
            chk(err, "clCreateCommandQueue")?;
            let env_u = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u32>().ok());
            let sub_ok = info.has_ext("cl_khr_subgroups");
            let grid_mode = env_u("MOB_CL_GRID").unwrap_or(3); // 3 = local-memory tables (PC: 2.4x over constant/image)
            let opts = BuildOpts {
                grid_mode,
                subgroups: env_u("MOB_CL_SUBGROUPS").map(|v| v != 0).unwrap_or(sub_ok) && sub_ok,
                lws: env_u("MOB_CL_LWS").unwrap_or(64) as usize,
                maxt: 4,
                split: env_u("MOB_CL_SPLIT").unwrap_or(16) as usize,
                rpg: env_u("MOB_CL_RPG").unwrap_or(4) as usize,
                sl: env_u("MOB_CL_SL").unwrap_or(32) as usize,
                srl: env_u("MOB_CL_SRL").unwrap_or(2) as usize,
                srw: env_u("MOB_CL_SRW").unwrap_or(2) as usize,
                smaxt: env_u("MOB_CL_SMAXT").unwrap_or(8) as usize,
                al: env_u("MOB_CL_AL").unwrap_or(4) as usize,
                arw: env_u("MOB_CL_ARW").unwrap_or(16) as usize,
            };
            Ok(Arc::new(Runtime { api, device, ctx, queue, info, opts, programs: Mutex::new(HashMap::new()) }))
        }
    }

    unsafe fn query(api: &Api, p: cl_platform_id, d: cl_device_id) -> DeviceInfo {
        let ds = |name| str_info(api, |n, v, r| unsafe { (api.clGetDeviceInfo)(d, name, n, v, r) });
        let du32 = |name| {
            let mut v = 0u32;
            unsafe { (api.clGetDeviceInfo)(d, name, 4, &mut v as *mut u32 as *mut c_void, null_mut()) };
            v
        };
        let du64 = |name| {
            let mut v = 0u64;
            unsafe { (api.clGetDeviceInfo)(d, name, 8, &mut v as *mut u64 as *mut c_void, null_mut()) };
            v
        };
        let dsz = |name| {
            let mut v = 0usize;
            unsafe { (api.clGetDeviceInfo)(d, name, std::mem::size_of::<usize>(), &mut v as *mut usize as *mut c_void, null_mut()) };
            v
        };
        DeviceInfo {
            platform: str_info(api, |n, v, r| unsafe { (api.clGetPlatformInfo)(p, CL_PLATFORM_NAME, n, v, r) }),
            name: ds(CL_DEVICE_NAME),
            vendor: ds(CL_DEVICE_VENDOR),
            version: ds(CL_DEVICE_VERSION),
            driver: ds(CL_DRIVER_VERSION),
            c_version: ds(CL_DEVICE_OPENCL_C_VERSION),
            extensions: ds(CL_DEVICE_EXTENSIONS),
            compute_units: du32(CL_DEVICE_MAX_COMPUTE_UNITS),
            clock_mhz: du32(CL_DEVICE_MAX_CLOCK_FREQUENCY),
            global_mem: du64(CL_DEVICE_GLOBAL_MEM_SIZE),
            max_alloc: du64(CL_DEVICE_MAX_MEM_ALLOC_SIZE),
            local_mem: du64(CL_DEVICE_LOCAL_MEM_SIZE),
            max_wg: dsz(CL_DEVICE_MAX_WORK_GROUP_SIZE),
            unified_memory: du32(CL_DEVICE_HOST_UNIFIED_MEMORY) != 0,
            image_max_buffer: dsz(CL_DEVICE_IMAGE_MAX_BUFFER_SIZE),
        }
    }

    fn defines(&self, wq: Option<u32>) -> String {
        let o = &self.opts;
        let mut s = format!(
            "-DLWS={} -DMAXT={} -DGRID_MODE={} -DSPLIT={} -DRPG={} -DSOA_L={} -DSOA_RL={} -DSOA_RW={} -DSOA_MAXT={} -DAL={} -DARW={} -cl-mad-enable",
            o.lws, o.maxt, o.grid_mode, o.split, o.rpg, o.sl, o.srl, o.srw, o.smaxt, o.al, o.arw
        );
        if o.subgroups {
            s += " -DUSE_SUBGROUPS -cl-std=CL2.0";
        }
        if let Some(q) = wq {
            s += &format!(" -DWQ={q}");
        }
        s
    }

    /// Get (building on first use) kernel `name` of program `prog` ("ops" or "q<ggml id>").
    pub fn kernel(&self, prog: &str, name: &str) -> ClResult<cl_kernel> {
        let mut progs = self.programs.lock().unwrap();
        if !progs.contains_key(prog) {
            let (src, wq): (String, Option<u32>) = if prog == "ops" {
                (format!("{SRC_COMMON}\n{SRC_OPS}"), None)
            } else {
                let q: u32 = prog[1..].parse().map_err(|_| format!("bad program {prog}"))?;
                (format!("{SRC_TABLES}\n{SRC_COMMON}\n{SRC_QUANT}\n{SRC_SOA}"), Some(q))
            };
            let p = self.build(&src, &self.defines(wq))?;
            progs.insert(prog.to_string(), (p, HashMap::new()));
        }
        let (p, ks) = progs.get_mut(prog).unwrap();
        if let Some(k) = ks.get(name) {
            return Ok(*k);
        }
        let cn = CString::new(name).unwrap();
        let mut err = 0;
        let k = unsafe { (self.api.clCreateKernel)(*p, cn.as_ptr(), &mut err) };
        chk(err, &format!("clCreateKernel {prog}/{name}"))?;
        ks.insert(name.to_string(), k);
        Ok(k)
    }

    pub fn build(&self, src: &str, opts: &str) -> ClResult<cl_program> {
        unsafe {
            let cs = CString::new(src).unwrap();
            let ptr = cs.as_ptr();
            let mut err = 0;
            let p = (self.api.clCreateProgramWithSource)(self.ctx, 1, &ptr, std::ptr::null(), &mut err);
            chk(err, "clCreateProgramWithSource")?;
            let co = CString::new(opts).unwrap();
            let e = (self.api.clBuildProgram)(p, 1, &self.device, co.as_ptr(), std::ptr::null(), null_mut());
            let log = str_info(&self.api, |n, v, r| {
                (self.api.clGetProgramBuildInfo)(p, self.device, CL_PROGRAM_BUILD_LOG, n, v, r)
            });
            if e != CL_SUCCESS {
                return Err(format!("clBuildProgram failed ({e}) opts [{opts}]:\n{log}"));
            }
            if std::env::var("MOB_CL_VERBOSE").is_ok() && !log.trim().is_empty() {
                eprintln!("[cl] build log [{opts}]:\n{log}");
            }
            Ok(p)
        }
    }

    pub fn create_buffer(&self, flags: cl_bitfield, bytes: usize, host: *mut c_void) -> ClResult<cl_mem> {
        let mut err = 0;
        let m = unsafe { (self.api.clCreateBuffer)(self.ctx, flags, bytes.max(4), host, &mut err) };
        chk(err, &format!("clCreateBuffer({bytes} B, flags {flags:#x})"))?;
        Ok(m)
    }

    /// image1d_buffer view of a uint32 buffer (lookup tables on the texture path).
    pub fn image_u32(&self, buf: cl_mem, n: usize) -> ClResult<cl_mem> {
        let fmt = cl_image_format { image_channel_order: CL_R, image_channel_data_type: CL_UNSIGNED_INT32 };
        let desc = cl_image_desc {
            image_type: CL_MEM_OBJECT_IMAGE1D_BUFFER,
            image_width: n,
            image_height: 0,
            image_depth: 0,
            image_array_size: 0,
            image_row_pitch: 0,
            image_slice_pitch: 0,
            num_mip_levels: 0,
            num_samples: 0,
            buffer: buf,
        };
        let mut err = 0;
        let m = unsafe { (self.api.clCreateImage)(self.ctx, CL_MEM_READ_ONLY, &fmt, &desc, null_mut(), &mut err) };
        chk(err, "clCreateImage(image1d_buffer)")?;
        Ok(m)
    }

    pub fn write(&self, m: cl_mem, off: usize, src: &[u8]) -> ClResult<()> {
        if src.is_empty() {
            return Ok(());
        }
        chk(
            unsafe {
                (self.api.clEnqueueWriteBuffer)(self.queue, m, 1, off, src.len(), src.as_ptr() as *const c_void, 0, std::ptr::null(), null_mut())
            },
            "clEnqueueWriteBuffer",
        )
    }
    pub fn read(&self, m: cl_mem, off: usize, dst: &mut [u8]) -> ClResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        chk(
            unsafe {
                (self.api.clEnqueueReadBuffer)(self.queue, m, 1, off, dst.len(), dst.as_mut_ptr() as *mut c_void, 0, std::ptr::null(), null_mut())
            },
            "clEnqueueReadBuffer",
        )
    }
    pub fn finish(&self) -> ClResult<()> {
        chk(unsafe { (self.api.clFinish)(self.queue) }, "clFinish")
    }
    /// Submit queued commands to the device without waiting.
    pub fn flush(&self) -> ClResult<()> {
        chk(unsafe { (self.api.clFlush)(self.queue) }, "clFlush")
    }
    pub fn release(&self, m: cl_mem) {
        if !m.is_null() {
            unsafe { (self.api.clReleaseMemObject)(m) };
        }
    }

    /// Launch with `args`; returns device time in ns when `timed`.
    pub fn launch(&self, k: cl_kernel, args: &[Arg], global: &[usize], local: Option<&[usize]>, timed: bool) -> ClResult<Option<u64>> {
        unsafe {
            for (i, a) in args.iter().enumerate() {
                let e = match a {
                    Arg::Mem(m) => (self.api.clSetKernelArg)(k, i as u32, std::mem::size_of::<cl_mem>(), m as *const cl_mem as *const c_void),
                    Arg::U32(v) => (self.api.clSetKernelArg)(k, i as u32, 4, v as *const u32 as *const c_void),
                    Arg::I32(v) => (self.api.clSetKernelArg)(k, i as u32, 4, v as *const i32 as *const c_void),
                    Arg::F32(v) => (self.api.clSetKernelArg)(k, i as u32, 4, v as *const f32 as *const c_void),
                    Arg::U64(v) => (self.api.clSetKernelArg)(k, i as u32, 8, v as *const u64 as *const c_void),
                };
                chk(e, &format!("clSetKernelArg {i}"))?;
            }
            let mut ev: cl_event = null_mut();
            let e = (self.api.clEnqueueNDRangeKernel)(
                self.queue,
                k,
                global.len() as u32,
                std::ptr::null(),
                global.as_ptr(),
                local.map(|l| l.as_ptr()).unwrap_or(std::ptr::null()),
                0,
                std::ptr::null(),
                if timed { &mut ev } else { null_mut() },
            );
            chk(e, "clEnqueueNDRangeKernel")?;
            if !timed {
                return Ok(None);
            }
            chk((self.api.clWaitForEvents)(1, &ev), "clWaitForEvents")?;
            let (mut t0, mut t1) = (0u64, 0u64);
            (self.api.clGetEventProfilingInfo)(ev, CL_PROFILING_COMMAND_START, 8, &mut t0 as *mut u64 as *mut c_void, null_mut());
            (self.api.clGetEventProfilingInfo)(ev, CL_PROFILING_COMMAND_END, 8, &mut t1 as *mut u64 as *mut c_void, null_mut());
            (self.api.clReleaseEvent)(ev);
            Ok(Some(t1.saturating_sub(t0)))
        }
    }

    pub fn map(&self, m: cl_mem, bytes: usize) -> ClResult<*mut u8> {
        let mut err = 0;
        let p = unsafe {
            (self.api.clEnqueueMapBuffer)(self.queue, m, 1, CL_MAP_READ | CL_MAP_WRITE, 0, bytes, 0, std::ptr::null(), null_mut(), &mut err)
        };
        chk(err, "clEnqueueMapBuffer")?;
        Ok(p as *mut u8)
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe {
            for (_, (p, ks)) in self.programs.lock().unwrap().drain() {
                for (_, k) in ks {
                    (self.api.clReleaseKernel)(k);
                }
                (self.api.clReleaseProgram)(p);
            }
            (self.api.clReleaseCommandQueue)(self.queue);
            (self.api.clReleaseContext)(self.ctx);
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Arg {
    Mem(cl_mem),
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
}
