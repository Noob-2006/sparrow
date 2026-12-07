//! Minimal hand-written QNN C-API bindings (subset), runtime-loaded from the QAIRT SDK's backend library
//! (`libQnnHtp.so` on Android, `QnnHtp.dll` / `libQnnHtp.so` x86_64 = HTP emulator for offline tests).
//!
//! No Qualcomm header is vendored (the QNN headers are "Confidential and Proprietary"); these are our own
//! declarations of the interop layout. Every size/offset below was checked against QAIRT 2.50.0.260828's
//! headers with clang for aarch64-linux-android and x86_64-windows-msvc (see NOTES.md "QNN layout probe"):
//!   Qnn_Tensor_t 144 B (v1 @8, 112 B), Qnn_QuantizeParams_t 40 B, Qnn_Param_t 160 B, Qnn_OpConfig_t 80 B,
//!   QnnInterface_t 640 B (function table @40), Qnn_ErrorHandle_t = u64, core API 2.39.
#![allow(non_camel_case_types, dead_code)]
use std::ffi::{c_char, c_void};

pub type Qnn_ErrorHandle_t = u64;
pub type Handle = *mut c_void;

pub const QNN_SUCCESS: u64 = 0;

// Qnn_DataType_t
pub const QNN_DATATYPE_INT_32: u32 = 0x0032;
pub const QNN_DATATYPE_UINT_32: u32 = 0x0132;
pub const QNN_DATATYPE_FLOAT_16: u32 = 0x0216;
pub const QNN_DATATYPE_FLOAT_32: u32 = 0x0232;
pub const QNN_DATATYPE_SFIXED_POINT_4: u32 = 0x0304;
pub const QNN_DATATYPE_SFIXED_POINT_8: u32 = 0x0308;
pub const QNN_DATATYPE_SFIXED_POINT_32: u32 = 0x0332;
pub const QNN_DATATYPE_UFIXED_POINT_8: u32 = 0x0408;
pub const QNN_DATATYPE_UFIXED_POINT_16: u32 = 0x0416;
pub const QNN_DATATYPE_BOOL_8: u32 = 0x0508;
// Qnn_TensorType_t
pub const QNN_TENSOR_TYPE_APP_WRITE: u32 = 0;
pub const QNN_TENSOR_TYPE_APP_READ: u32 = 1;
pub const QNN_TENSOR_TYPE_NATIVE: u32 = 3;
pub const QNN_TENSOR_TYPE_STATIC: u32 = 4;
// misc enums
pub const QNN_TENSOR_VERSION_1: u32 = 1;
pub const QNN_OPCONFIG_VERSION_1: u32 = 1;
pub const QNN_TENSORMEMTYPE_RAW: u32 = 0;
pub const QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER: u32 = 0;
pub const QNN_DEFINITION_DEFINED: u32 = 1;
pub const QNN_DEFINITION_UNDEFINED: u32 = 0x7FFF_FFFF;
pub const QNN_QUANTIZATION_ENCODING_SCALE_OFFSET: u32 = 0;
pub const QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET: u32 = 1;
pub const QNN_QUANTIZATION_ENCODING_UNDEFINED: u32 = 0x7FFF_FFFF;
pub const QNN_PARAMTYPE_SCALAR: u32 = 0;
pub const QNN_PARAMTYPE_TENSOR: u32 = 1;
pub const QNN_LOG_LEVEL_ERROR: u32 = 1;
pub const QNN_LOG_LEVEL_WARN: u32 = 2;
pub const QNN_LOG_LEVEL_INFO: u32 = 3;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Qnn_ScaleOffset_t {
    pub scale: f32,
    pub offset: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Qnn_QuantizeParams_t {
    pub encoding_definition: u32,
    pub quantization_encoding: u32,
    /// union (32 B): ScaleOffset {f32,i32} | AxisScaleOffset {i32 axis, u32 num, *ScaleOffset} | ...
    pub u: [u64; 4],
}
impl Qnn_QuantizeParams_t {
    pub fn none() -> Self {
        Qnn_QuantizeParams_t { encoding_definition: QNN_DEFINITION_UNDEFINED, quantization_encoding: QNN_QUANTIZATION_ENCODING_UNDEFINED, u: [0; 4] }
    }
    pub fn axis(axis: i32, so: &[Qnn_ScaleOffset_t]) -> Self {
        let mut u = [0u64; 4];
        u[0] = (axis as u32 as u64) | ((so.len() as u64) << 32);
        u[1] = so.as_ptr() as u64;
        Qnn_QuantizeParams_t { encoding_definition: QNN_DEFINITION_DEFINED, quantization_encoding: QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET, u }
    }
    pub fn scale_offset(scale: f32, offset: i32) -> Self {
        let mut u = [0u64; 4];
        u[0] = (scale.to_bits() as u64) | ((offset as u32 as u64) << 32);
        Qnn_QuantizeParams_t { encoding_definition: QNN_DEFINITION_DEFINED, quantization_encoding: QNN_QUANTIZATION_ENCODING_SCALE_OFFSET, u }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Qnn_ClientBuffer_t {
    pub data: *mut c_void,
    pub data_size: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Qnn_TensorV1_t {
    pub id: u32,
    pub name: *const c_char,
    pub type_: u32,
    pub data_format: u32,
    pub data_type: u32,
    pub quantize_params: Qnn_QuantizeParams_t,
    pub rank: u32,
    pub dimensions: *mut u32,
    pub mem_type: u32,
    pub client_buf: Qnn_ClientBuffer_t,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Qnn_Tensor_t {
    pub version: u32,
    pub v1: Qnn_TensorV1_t,
    pub _v2_tail: [u8; 24],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Qnn_Scalar_t {
    pub data_type: u32,
    pub value: u64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Qnn_Param_t {
    pub param_type: u32,
    pub name: *const c_char,
    /// union: Qnn_Scalar_t (16 B) | Qnn_Tensor_t (144 B)
    pub u: [u64; 18],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Qnn_OpConfigV1_t {
    pub name: *const c_char,
    pub package_name: *const c_char,
    pub type_name: *const c_char,
    pub num_params: u32,
    pub params: *mut Qnn_Param_t,
    pub num_inputs: u32,
    pub inputs: *mut Qnn_Tensor_t,
    pub num_outputs: u32,
    pub outputs: *mut Qnn_Tensor_t,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Qnn_OpConfig_t {
    pub version: u32,
    pub v1: Qnn_OpConfigV1_t,
}

#[repr(C)]
pub struct Qnn_ApiVersion_t {
    pub core: [u32; 3],
    pub backend: [u32; 3],
}

#[repr(C)]
pub struct QnnInterface_t {
    pub backend_id: u32,
    pub provider_name: *const c_char,
    pub api_version: Qnn_ApiVersion_t,
    pub fns: [*const c_void; 75],
}

// function-table indices (QNN_INTERFACE_VER_TYPE order; offsets probed: backendCreate 8, graphExecute 168,
// deviceCreate 320, errorGetMessage 384)
pub const F_BACKEND_CREATE: usize = 1;
pub const F_BACKEND_FREE: usize = 8;
pub const F_CONTEXT_CREATE: usize = 9;
pub const F_CONTEXT_FREE: usize = 14;
pub const F_GRAPH_CREATE: usize = 15;
pub const F_GRAPH_ADD_NODE: usize = 18;
pub const F_GRAPH_FINALIZE: usize = 19;
pub const F_GRAPH_EXECUTE: usize = 21;
pub const F_TENSOR_CREATE_GRAPH_TENSOR: usize = 24;
pub const F_LOG_CREATE: usize = 25;
pub const F_LOG_FREE: usize = 27;
pub const F_DEVICE_CREATE: usize = 40;
pub const F_DEVICE_FREE: usize = 43;
pub const F_ERROR_GET_MESSAGE: usize = 48;

pub type FnGetProviders = unsafe extern "C" fn(*mut *const *const QnnInterface_t, *mut u32) -> Qnn_ErrorHandle_t;
pub type FnBackendCreate = unsafe extern "C" fn(Handle, *const *const c_void, *mut Handle) -> Qnn_ErrorHandle_t;
pub type FnFree1 = unsafe extern "C" fn(Handle) -> Qnn_ErrorHandle_t;
pub type FnContextCreate = unsafe extern "C" fn(Handle, Handle, *const *const c_void, *mut Handle) -> Qnn_ErrorHandle_t;
pub type FnContextFree = unsafe extern "C" fn(Handle, Handle) -> Qnn_ErrorHandle_t;
pub type FnGraphCreate = unsafe extern "C" fn(Handle, *const c_char, *const *const c_void, *mut Handle) -> Qnn_ErrorHandle_t;
pub type FnGraphAddNode = unsafe extern "C" fn(Handle, Qnn_OpConfig_t) -> Qnn_ErrorHandle_t;
pub type FnGraphFinalize = unsafe extern "C" fn(Handle, Handle, Handle) -> Qnn_ErrorHandle_t;
pub type FnGraphExecute = unsafe extern "C" fn(Handle, *const Qnn_Tensor_t, u32, *mut Qnn_Tensor_t, u32, Handle, Handle) -> Qnn_ErrorHandle_t;
pub type FnTensorCreateGraphTensor = unsafe extern "C" fn(Handle, *mut Qnn_Tensor_t) -> Qnn_ErrorHandle_t;
pub type FnLogCallback = unsafe extern "C" fn(*const c_char, u32, u64, *mut c_void);
pub type FnLogCreate = unsafe extern "C" fn(Option<FnLogCallback>, u32, *mut Handle) -> Qnn_ErrorHandle_t;
pub type FnDeviceCreate = unsafe extern "C" fn(Handle, *const *const c_void, *mut Handle) -> Qnn_ErrorHandle_t;
pub type FnErrorGetMessage = unsafe extern "C" fn(Qnn_ErrorHandle_t, *mut *const c_char) -> Qnn_ErrorHandle_t;

const _: () = assert!(std::mem::size_of::<Qnn_Tensor_t>() == 144);
const _: () = assert!(std::mem::size_of::<Qnn_TensorV1_t>() == 112);
const _: () = assert!(std::mem::size_of::<Qnn_QuantizeParams_t>() == 40);
const _: () = assert!(std::mem::size_of::<Qnn_Param_t>() == 160);
const _: () = assert!(std::mem::size_of::<Qnn_OpConfig_t>() == 80);
const _: () = assert!(std::mem::size_of::<QnnInterface_t>() == 640);
const _: () = assert!(std::mem::offset_of!(Qnn_TensorV1_t, quantize_params) == 32);
const _: () = assert!(std::mem::offset_of!(Qnn_TensorV1_t, rank) == 72);
const _: () = assert!(std::mem::offset_of!(Qnn_TensorV1_t, client_buf) == 96);
const _: () = assert!(std::mem::offset_of!(QnnInterface_t, fns) == 40);
