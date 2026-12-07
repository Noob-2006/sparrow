//! Hexagon HTP backend through QNN (runtime-loaded). Scope: **dense projections in prefill** (n_tok >= 32),
//! the place where the NPU's matrix engine (HMX) beats the GPU; everything else returns `Unsupported` and the
//! scheduler falls back to GPU/CPU.
//!
//! Per weight and token bucket (32/64/128/256/512) one static graph `FullyConnected(x[T,K], W[N,K]) -> y[T,N]`
//! is built and cached. Weight modes (`MOB_QNN_WEIGHTS`):
//! * `f16`  (default): GGUF dequant -> fp16 static weight; fp16 activations. Near-exact, 2 B/weight.
//! * `w8`   : per-output-channel symmetric int8 (SFIXED_POINT_8, axis 0) + fp16 activations ("w8a16").
//! Quality cost of each mode vs the GGUF weights: see `qnn::repack::measure` / `mb-qnntest repack`, COSTS.md.
//!
//! Zero-copy on device (TODO on hardware): allocate x/y with rpcmem (libcdsprpc.so, ION/dmabuf) and register them
//! with `memRegister` so graphExecute reads the same pages; here the client buffers are copied by QNN.
use super::ffi::*;
use super::repack;
use crate::cl::ffi::Lib;
use half::f16;
use mob_core::backend::{Backend, BackendCaps, Buf, ExpertJob, HostStorage, MemKind, Op, WeightRef};
use mob_core::error::{MobError, Result};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

fn unsup<T>(s: impl Into<String>) -> Result<T> {
    Err(MobError::Unsupported(s.into()))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WeightMode {
    F16,
    W8,
}

struct Graph {
    handle: Handle,
    input: Qnn_Tensor_t,
    output: Qnn_Tensor_t,
    t: usize,
    rows: usize,
    cols: usize,
    _keep: Vec<Box<dyn std::any::Any>>,
}
unsafe impl Send for Graph {}

pub struct QnnBackend {
    _lib: Lib,
    iface: *const QnnInterface_t,
    log: Handle,
    backend: Handle,
    device: Handle,
    context: Handle,
    graphs: Mutex<HashMap<(u64, usize), Graph>>,
    next_id: Mutex<u32>,
    pub mode: WeightMode,
    pub min_tok: usize,
    pub lib_path: String,
    pub finalize_ms: Mutex<f64>,
}
unsafe impl Send for QnnBackend {}
unsafe impl Sync for QnnBackend {}

unsafe extern "C" fn log_cb(fmt: *const c_char, level: u32, _ts: u64, _args: *mut c_void) {
    if std::env::var("MOB_QNN_LOG").is_ok() && !fmt.is_null() {
        // va_list formatting is not portable from Rust; print the format string (enough to see what failed)
        eprintln!("[qnn L{level}] {}", unsafe { CStr::from_ptr(fmt) }.to_string_lossy().trim_end());
    }
}

pub fn default_lib_candidates() -> Vec<String> {
    if let Ok(p) = std::env::var("QNN_BACKEND_LIB") {
        return vec![p];
    }
    let name = if cfg!(windows) { "QnnHtp.dll" } else { "libQnnHtp.so" };
    let mut v = vec![name.to_string()];
    if let Ok(root) = std::env::var("QNN_SDK_ROOT") {
        let arch = if cfg!(target_os = "android") {
            "aarch64-android"
        } else if cfg!(windows) {
            "x86_64-windows-msvc"
        } else {
            "x86_64-linux-clang"
        };
        v.insert(0, format!("{root}/lib/{arch}/{name}"));
    }
    v
}

impl QnnBackend {
    pub fn new() -> Result<QnnBackend> {
        let cands = default_lib_candidates();
        let lib = Lib::open_first(&cands).map_err(|e| MobError::Unsupported(format!("QNN backend lib: {e}")))?;
        let lib_path = cands.iter().find(|c| Lib::open(c).is_some()).cloned().unwrap_or_default();
        unsafe {
            let gp: FnGetProviders = std::mem::transmute(lib.sym("QnnInterface_getProviders").ok_or("QnnInterface_getProviders missing")?);
            let mut list: *const *const QnnInterface_t = std::ptr::null();
            let mut n = 0u32;
            let e = gp(&mut list, &mut n);
            if e != QNN_SUCCESS || n == 0 {
                return Err(format!("QnnInterface_getProviders failed: {e}").into());
            }
            // pick a provider with core API major 2
            let mut iface = *list;
            for i in 0..n as usize {
                let p = *list.add(i);
                if (*p).api_version.core[0] == 2 {
                    iface = p;
                    break;
                }
            }
            let f = |i: usize| (*iface).fns[i];
            let mut log: Handle = null_mut();
            let log_create: FnLogCreate = std::mem::transmute(f(F_LOG_CREATE));
            let lvl = if std::env::var("MOB_QNN_LOG").is_ok() { QNN_LOG_LEVEL_INFO } else { QNN_LOG_LEVEL_ERROR };
            log_create(Some(log_cb), lvl, &mut log);
            let mut backend: Handle = null_mut();
            let bc: FnBackendCreate = std::mem::transmute(f(F_BACKEND_CREATE));
            let e = bc(log, std::ptr::null(), &mut backend);
            if e != QNN_SUCCESS {
                return Err(format!("backendCreate failed: {e}").into());
            }
            let mut device: Handle = null_mut();
            if !f(F_DEVICE_CREATE).is_null() {
                let dc: FnDeviceCreate = std::mem::transmute(f(F_DEVICE_CREATE));
                if dc(log, std::ptr::null(), &mut device) != QNN_SUCCESS {
                    device = null_mut();
                }
            }
            let mut context: Handle = null_mut();
            let cc: FnContextCreate = std::mem::transmute(f(F_CONTEXT_CREATE));
            let e = cc(backend, device, std::ptr::null(), &mut context);
            if e != QNN_SUCCESS {
                return Err(format!("contextCreate failed: {e}").into());
            }
            let mode = if std::env::var("MOB_QNN_WEIGHTS").as_deref() == Ok("w8") { WeightMode::W8 } else { WeightMode::F16 };
            Ok(QnnBackend {
                _lib: lib,
                iface,
                log,
                backend,
                device,
                context,
                graphs: Mutex::new(HashMap::new()),
                next_id: Mutex::new(1),
                mode,
                min_tok: 1,
                lib_path,
                finalize_ms: Mutex::new(0.0),
            })
        }
    }

    pub fn api_version(&self) -> String {
        unsafe {
            let a = &(*self.iface).api_version;
            let name = if (*self.iface).provider_name.is_null() { "?".into() } else { CStr::from_ptr((*self.iface).provider_name).to_string_lossy().into_owned() };
            format!("{name} core {}.{}.{} backend {}.{}.{}", a.core[0], a.core[1], a.core[2], a.backend[0], a.backend[1], a.backend[2])
        }
    }

    fn f(&self, i: usize) -> *const c_void {
        unsafe { (*self.iface).fns[i] }
    }
    fn err(&self, e: Qnn_ErrorHandle_t, what: &str) -> MobError {
        let mut msg: *const c_char = std::ptr::null();
        unsafe {
            let g: FnErrorGetMessage = std::mem::transmute(self.f(F_ERROR_GET_MESSAGE));
            g(e, &mut msg);
        }
        let m = if msg.is_null() { String::new() } else { unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned() };
        MobError::Other(format!("QNN {what}: error {e} {m}"))
    }

    fn new_tensor(&self, name: &CString, type_: u32, dt: u32, dims: &mut [u32], qp: Qnn_QuantizeParams_t, data: Option<&mut [u8]>) -> Qnn_Tensor_t {
        let mut id = self.next_id.lock().unwrap();
        *id += 1;
        let (ptr, sz) = match data {
            Some(d) => (d.as_mut_ptr() as *mut c_void, d.len() as u32),
            None => (null_mut(), 0),
        };
        Qnn_Tensor_t {
            version: QNN_TENSOR_VERSION_1,
            v1: Qnn_TensorV1_t {
                id: *id,
                name: name.as_ptr(),
                type_,
                data_format: QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
                data_type: dt,
                quantize_params: qp,
                rank: dims.len() as u32,
                dimensions: dims.as_mut_ptr(),
                mem_type: QNN_TENSORMEMTYPE_RAW,
                client_buf: Qnn_ClientBuffer_t { data: ptr, data_size: sz },
            },
            _v2_tail: [0; 24],
        }
    }

    /// Build + finalize the FullyConnected graph for weight `w` at `t` tokens.
    fn build(&self, w: &WeightRef, t: usize) -> Result<Graph> {
        let v = w.view().ok_or_else(|| MobError::Unsupported("qnn: weight not host visible".into()))?;
        let [rows, cols] = w.shape;
        let wf = repack::dequant(w.qtype, rows, cols, &v.data[..w.nbytes()]);
        let mut keep: Vec<Box<dyn std::any::Any>> = Vec::new();
        let gname = CString::new(format!("fc_{}_{}", w.id, t)).unwrap();
        let mut g: Handle = null_mut();
        unsafe {
            let gc: FnGraphCreate = std::mem::transmute(self.f(F_GRAPH_CREATE));
            let e = gc(self.context, gname.as_ptr(), std::ptr::null(), &mut g);
            if e != QNN_SUCCESS {
                return Err(self.err(e, "graphCreate"));
            }
        }
        let n_in = CString::new("x").unwrap();
        let n_w = CString::new("w").unwrap();
        let n_out = CString::new("y").unwrap();
        let mut d_in: Box<[u32]> = vec![t as u32, cols as u32].into_boxed_slice();
        let mut d_w: Box<[u32]> = vec![rows as u32, cols as u32].into_boxed_slice();
        let mut d_out: Box<[u32]> = vec![t as u32, rows as u32].into_boxed_slice();
        let mut input = self.new_tensor(&n_in, QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_16, &mut d_in, Qnn_QuantizeParams_t::none(), None);
        let mut output = self.new_tensor(&n_out, QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_16, &mut d_out, Qnn_QuantizeParams_t::none(), None);
        let (mut wbytes, wdt, wqp, so): (Vec<u8>, u32, Qnn_QuantizeParams_t, Box<[Qnn_ScaleOffset_t]>) = match self.mode {
            WeightMode::F16 => (wf.iter().flat_map(|x| f16::from_f32(*x).to_le_bytes()).collect(), QNN_DATATYPE_FLOAT_16, Qnn_QuantizeParams_t::none(), Box::new([])),
            WeightMode::W8 => {
                let q = repack::to_w8(&wf, rows, cols);
                let so: Box<[Qnn_ScaleOffset_t]> = q.scale.iter().map(|s| Qnn_ScaleOffset_t { scale: *s, offset: 0 }).collect();
                let qp = Qnn_QuantizeParams_t::axis(0, &so);
                (q.q.iter().map(|v| *v as u8).collect(), QNN_DATATYPE_SFIXED_POINT_8, qp, so)
            }
        };
        let mut wt = self.new_tensor(&n_w, QNN_TENSOR_TYPE_STATIC, wdt, &mut d_w, wqp, Some(&mut wbytes));
        unsafe {
            let ct: FnTensorCreateGraphTensor = std::mem::transmute(self.f(F_TENSOR_CREATE_GRAPH_TENSOR));
            for (tn, what) in [(&mut input, "input"), (&mut wt, "weight"), (&mut output, "output")] {
                let e = ct(g, tn);
                if e != QNN_SUCCESS {
                    return Err(self.err(e, &format!("tensorCreateGraphTensor({what})")));
                }
            }
            let mut ins = [input, wt];
            let mut outs = [output];
            let op_name = CString::new("fc").unwrap();
            let pkg = CString::new("qti.aisw").unwrap();
            let ty = CString::new("FullyConnected").unwrap();
            let op = Qnn_OpConfig_t {
                version: QNN_OPCONFIG_VERSION_1,
                v1: Qnn_OpConfigV1_t {
                    name: op_name.as_ptr(),
                    package_name: pkg.as_ptr(),
                    type_name: ty.as_ptr(),
                    num_params: 0,
                    params: null_mut(),
                    num_inputs: 2,
                    inputs: ins.as_mut_ptr(),
                    num_outputs: 1,
                    outputs: outs.as_mut_ptr(),
                },
            };
            let an: FnGraphAddNode = std::mem::transmute(self.f(F_GRAPH_ADD_NODE));
            let e = an(g, op);
            if e != QNN_SUCCESS {
                return Err(self.err(e, "graphAddNode(FullyConnected)"));
            }
            let t0 = std::time::Instant::now();
            let fin: FnGraphFinalize = std::mem::transmute(self.f(F_GRAPH_FINALIZE));
            let e = fin(g, null_mut(), null_mut());
            if e != QNN_SUCCESS {
                return Err(self.err(e, "graphFinalize"));
            }
            *self.finalize_ms.lock().unwrap() += t0.elapsed().as_secs_f64() * 1e3;
            keep.push(Box::new(wbytes));
            keep.push(Box::new(so));
            keep.push(Box::new((d_in, d_w, d_out)));
            keep.push(Box::new((n_in, n_w, n_out, gname, op_name, pkg, ty)));
            // the tensor templates for execute (ids registered by createGraphTensor)
            Ok(Graph { handle: g, input: ins[0], output: outs[0], t, rows, cols, _keep: keep })
        }
    }

    fn bucket(n: usize) -> usize {
        [32usize, 64, 128, 256, 512].into_iter().find(|&b| b >= n).unwrap_or(n.next_power_of_two())
    }

    /// y[n_tok, rows] = x[n_tok, cols] . W^T on host slices.
    pub fn matvec_host(&self, w: &WeightRef, x: &[f32], y: &mut [f32], n_tok: usize) -> Result<()> {
        let [rows, cols] = w.shape;
        let mut done = 0;
        while done < n_tok {
            let nt = (n_tok - done).min(512);
            let t = Self::bucket(nt);
            let mut graphs = self.graphs.lock().unwrap();
            if !graphs.contains_key(&(w.id, t)) {
                let g = self.build(w, t)?;
                graphs.insert((w.id, t), g);
            }
            let g = graphs.get_mut(&(w.id, t)).unwrap();
            debug_assert_eq!((g.rows, g.cols, g.t), (rows, cols, t));
            let mut xin = vec![0u8; t * cols * 2];
            for i in 0..nt * cols {
                xin[2 * i..2 * i + 2].copy_from_slice(&f16::from_f32(x[done * cols + i]).to_le_bytes());
            }
            let mut yout = vec![0u8; t * rows * 2];
            let mut inp = g.input;
            inp.v1.client_buf = Qnn_ClientBuffer_t { data: xin.as_mut_ptr() as *mut c_void, data_size: xin.len() as u32 };
            let mut out = g.output;
            out.v1.client_buf = Qnn_ClientBuffer_t { data: yout.as_mut_ptr() as *mut c_void, data_size: yout.len() as u32 };
            unsafe {
                let ex: FnGraphExecute = std::mem::transmute(self.f(F_GRAPH_EXECUTE));
                let e = ex(g.handle, &inp, 1, &mut out, 1, null_mut(), null_mut());
                if e != QNN_SUCCESS {
                    return Err(self.err(e, "graphExecute"));
                }
            }
            for i in 0..nt * rows {
                y[done * rows + i] = f16::from_le_bytes([yout[2 * i], yout[2 * i + 1]]).to_f32();
            }
            done += nt;
        }
        Ok(())
    }
}

impl Drop for QnnBackend {
    fn drop(&mut self) {
        unsafe {
            self.graphs.lock().unwrap().clear();
            let cf: FnContextFree = std::mem::transmute(self.f(F_CONTEXT_FREE));
            cf(self.context, null_mut());
            if !self.device.is_null() {
                let df: FnFree1 = std::mem::transmute(self.f(F_DEVICE_FREE));
                df(self.device);
            }
            let bf: FnFree1 = std::mem::transmute(self.f(F_BACKEND_FREE));
            bf(self.backend);
            let _ = self.log;
        }
    }
}

impl Backend for QnnBackend {
    fn name(&self) -> &str {
        "qnn-htp"
    }
    fn caps(&self) -> BackendCaps {
        use mob_core::quant::QType::*;
        BackendCaps {
            matvec_qtypes: vec![F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS],
            moe_qtypes: vec![],
            ops: vec![],
            max_buffer: usize::MAX,
            unified_memory: false,
            max_batch: 512,
        }
    }
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf> {
        Ok(Buf::new(Arc::new(HostStorage::new(bytes, kind))))
    }
    fn upload(&self, dst: &Buf, off: usize, src: &[u8]) -> Result<()> {
        let p = dst.host_ptr().ok_or_else(|| MobError::Unsupported("qnn: non-host buffer".into()))?;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), p.add(off), src.len()) };
        Ok(())
    }
    fn download(&self, src: &Buf, off: usize, dst: &mut [u8]) -> Result<()> {
        let p = src.host_ptr().ok_or_else(|| MobError::Unsupported("qnn: non-host buffer".into()))?;
        unsafe { std::ptr::copy_nonoverlapping(p.add(off), dst.as_mut_ptr(), dst.len()) };
        Ok(())
    }
    fn matvec(&self, w: &WeightRef, x: &Buf, y: &Buf, n_tok: usize) -> Result<()> {
        if n_tok < self.min_tok {
            return unsup("qnn: decode-size matvec stays on GPU/CPU");
        }
        let (Some(xp), Some(yp)) = (x.host_ptr(), y.host_ptr()) else { return unsup("qnn: buffers not host visible") };
        let [rows, cols] = w.shape;
        let xs = unsafe { std::slice::from_raw_parts(xp as *const f32, n_tok * cols) };
        let ys = unsafe { std::slice::from_raw_parts_mut(yp as *mut f32, n_tok * rows) };
        self.matvec_host(w, xs, ys, n_tok)
    }
    fn moe_experts(&self, _jobs: &[ExpertJob], _x: &Buf, _y: &Buf) -> Result<()> {
        unsup("qnn: routed experts are dynamic; not on HTP")
    }
    fn op(&self, op: &Op, _args: &[&Buf]) -> Result<()> {
        unsup(format!("qnn: op {}", op.name()))
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
}
