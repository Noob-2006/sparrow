//! Kernel argument structs, mirrored 1:1 from `msl/mob_common.h` (`#[repr(C)]`, same field order / padding),
//! the MSL source bundle for runtime compilation, and launch-geometry constants shared with the kernels.

/// Bytes of a POD argument struct (for `setBytes` / the host shim).
pub fn pod_bytes<T: Copy>(v: &T) -> Vec<u8> {
    let p = v as *const T as *const u8;
    unsafe { std::slice::from_raw_parts(p, std::mem::size_of::<T>()) }.to_vec()
}
pub fn slice_bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let p = v.as_ptr() as *const u8;
    unsafe { std::slice::from_raw_parts(p, std::mem::size_of_val(v)) }.to_vec()
}

pub const QT_F32: u32 = 0;
pub const QT_F16: u32 = 1;
pub const QT_Q8_0: u32 = 8;
pub const QT_Q5_K: u32 = 13;
pub const QT_Q6_K: u32 = 14;
pub const QT_BF16: u32 = 30;

// geometry (must match the #defines in the .metal files)
pub const MV_NSG: u32 = 4;
pub const MV_NR: u32 = 2;
pub const MV_MT: u32 = 8;
pub const MM_R: u32 = 32;
pub const MM_T: u32 = 32;
pub const MM_SHMEM: u32 = 32 * 32 * 2 + 32 * 32 * 4 + 32 * 32 * 4;
pub const MPP_R: u32 = 64;
pub const MPP_T: u32 = 32;
pub const MPP_SHMEM: u32 = 64 * 64 * 2 + 32 * 64 * 2;
pub const TOPK_TG: u32 = 256;
pub const TOPK_CAP: u32 = 2048;
pub const TOPK_SHMEM: u32 = (2 * 2048 + 64) * 4;
pub const DN_DK: usize = 128;
pub const DN_C: usize = 16;
pub const DN_SCAN_SHMEM: u32 = 4 * 128 * 4;
pub const DN_CHUNK_SHMEM: u32 = 7712 * 4;
pub const QSA_NSG: u32 = 4;
pub const QSA_GPS: u32 = 8;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MvArgs {
    pub rows: u32,
    pub cols: u32,
    pub n_tok: u32,
    pub qt: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MoeJobDesc {
    pub gate_off: u64,
    pub up_off: u64,
    pub down_off: u64,
    pub gate_qt: u32,
    pub up_qt: u32,
    pub down_qt: u32,
    pub token: u32,
    pub weight: f32,
    pub pad: u32,
}

/// Batched MoE job (msl/mob_common.h `MoeBJob`): one expert, up to MOE_BT tokens.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MoeBJob {
    /// absolute addresses (`Dispatcher::device_addr`)
    pub gate: u64,
    pub up: u64,
    pub down: u64,
    pub gate_qt: u32,
    pub up_qt: u32,
    pub down_qt: u32,
    pub nt: u32,
    pub tok: [u32; MOE_BT as usize],
    pub w: [f32; MOE_BT as usize],
}
pub const MOE_BT: u32 = 4;
pub const MOE_TMAX: u32 = 8;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MoeArgs {
    pub n_jobs: u32,
    pub hidden: u32,
    pub inter: u32,
    pub pad: u32,
}

/// msl/mob_common.h `ResArgs` (device-resident forward ops)
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ResArgs {
    pub n_tok: u32,
    pub n: u32,
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub flag: u32,
    pub alpha: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NormArgs {
    pub rows: u32,
    pub n: u32,
    pub group: u32,
    pub eps: f32,
    pub act: u32,
    pub pad: [u32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct RopeArgs {
    pub n_tok: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub rot_dims: u32,
    pub theta: f32,
    pub attn_scale: f32,
    pub sec: [u32; 3],
    pub pad: [u32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct EwArgs {
    pub n: u32,
    pub alpha: f32,
    pub rows: u32,
    pub cols: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct TopKArgs {
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub order: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ConvArgs {
    pub n_tok: u32,
    pub channels: u32,
    pub ksize: u32,
    pub dilation: u32,
    pub silu: u32,
    pub pad: [u32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DnArgs {
    pub n_tok: u32,
    pub hv: u32,
    pub dk: u32,
    pub dv: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct QsaArgs {
    pub n_tok: u32,
    pub heads: u32,
    pub d: u32,
    pub n_groups: u32,
    pub n_kv: u32,
    pub n_sel: u32,
    pub kv_len: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct HcArgs {
    pub n_tok: u32,
    pub streams: u32,
    pub hidden: u32,
    pub pad: u32,
}

/// All kernels (host-name list; the same names exist in the Metal library and in the host shim table).
pub const KERNELS: &[&str] = &[
    "mv_q6k", "mv_q5k", "mv_q8_0", "mv_f16", "mv_bf16", "mv_f32", "mm_q6k", "mm_q5k", "mm_q8_0", "mm_f16", "mm_bf16",
    "mm_f32", "moe_gate_up", "moe_down", "moe_gate_up_b", "moe_down_b", "rmsnorm", "rmsnorm_gated", "l2norm", "rope", "silu_mul", "sigmoid_ip", "axpy",
    "softmax_rows", "topk", "copy_rows", "scale_ip", "fill_f32", "gate_mul", "hc_preact", "dn_gates", "ple_gate", "conv1d_causal", "hc_mix", "hc_inject", "deltanet_scan", "deltanet_chunk", "qsa_index_f32",
    "qsa_index_f16", "qsa_attn_f32", "qsa_attn_f16",
];
/// Metal-4 / M5 neural-accelerator kernels (only in a library built with -DMOB_MPP; never in the host shim).
pub const MPP_KERNELS: &[&str] = &["mm_mpp_q6k", "mm_mpp_q5k", "mm_mpp_q8_0"];

pub const MSL_COMMON: &str = include_str!("../msl/mob_common.h");
pub const MSL_FILES: &[(&str, &str)] = &[
    ("linear.metal", include_str!("../msl/linear.metal")),
    ("misc.metal", include_str!("../msl/misc.metal")),
    ("deltanet.metal", include_str!("../msl/deltanet.metal")),
    ("attention.metal", include_str!("../msl/attention.metal")),
];

/// One self-contained MSL translation unit (for `newLibraryWithSource`, which cannot resolve #include "...").
/// `mpp` prepends `#define MOB_MPP 1` (requires MTLLanguageVersion 4.0 and an M5-class GPU).
pub fn msl_source(mpp: bool) -> String {
    let mut s = String::new();
    if mpp {
        s.push_str("#define MOB_MPP 1\n");
    }
    s.push_str(MSL_COMMON);
    for (name, src) in MSL_FILES {
        s.push_str(&format!("\n// ---- {name}\n"));
        for line in src.lines() {
            if line.trim_start().starts_with("#include \"mob_common.h\"") {
                continue;
            }
            s.push_str(line);
            s.push('\n');
        }
    }
    s
}

pub fn qt_id(q: mob_core::QType) -> Option<u32> {
    use mob_core::QType::*;
    Some(match q {
        F32 => QT_F32,
        F16 => QT_F16,
        BF16 => QT_BF16,
        Q8_0 => QT_Q8_0,
        Q5_K => QT_Q5_K,
        Q6_K => QT_Q6_K,
        _ => return None,
    })
}
pub fn qt_suffix(q: u32) -> &'static str {
    match q {
        QT_Q6_K => "q6k",
        QT_Q5_K => "q5k",
        QT_Q8_0 => "q8_0",
        QT_F16 => "f16",
        QT_BF16 => "bf16",
        _ => "f32",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn struct_sizes_match_msl() {
        // sizes as laid out by MSL (and by the shim's C++): see msl/mob_common.h
        assert_eq!(std::mem::size_of::<MvArgs>(), 16);
        assert_eq!(std::mem::size_of::<MoeJobDesc>(), 48);
        assert_eq!(std::mem::size_of::<MoeBJob>(), 72);
        assert_eq!(std::mem::size_of::<NormArgs>(), 32);
        assert_eq!(std::mem::size_of::<RopeArgs>(), 48);
        assert_eq!(std::mem::size_of::<ConvArgs>(), 32);
        assert_eq!(std::mem::size_of::<QsaArgs>(), 32);
        assert!(msl_source(false).contains("kernel void deltanet_chunk"));
        assert!(!msl_source(false).contains("#include \"mob_common.h\""));
    }
}
