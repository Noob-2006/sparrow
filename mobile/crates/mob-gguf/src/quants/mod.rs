//! Quant formats: block structs, scalar reference, SIMD kernels and runtime dispatch.
pub mod blocks;
pub mod scalar;
#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "aarch64")]
pub mod neon;

pub use blocks::*;
pub use scalar::{dequant_block, dequant_row, unpack_superblock, vec_dot_scalar};

use crate::QType;

/// Instruction set selected for kernels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Avx2,
    Neon,
    NeonDotprod,
    NeonI8mm,
}

pub fn best_isa() -> Isa {
    if std::env::var("MOB_ISA").map(|v| v == "scalar").unwrap_or(false) {
        return Isa::Scalar;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Isa::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod") {
            return Isa::NeonI8mm;
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return Isa::NeonDotprod;
        }
        return Isa::Neon;
    }
    #[allow(unreachable_code)]
    Isa::Scalar
}

/// Row dot product: `n` elements of weight row `w` (ggml layout of `qt`) with activations `act`.
pub type DotFn = fn(n: usize, w: &[u8], act: &QAct) -> f32;

/// One weight row against several activation rows: `out[t] = dot(w, acts[t])`. The weight block is decoded
/// once per block for all rows (MTP verify / prefill); bit-identical to calling the [`DotFn`] per row.
pub type DotMultiFn = fn(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]);

fn scalar_fn(qt: QType) -> DotFn {
    macro_rules! s {
        ($t:expr) => {{
            fn f(n: usize, w: &[u8], a: &QAct) -> f32 {
                vec_dot_scalar($t, n, w, a)
            }
            f as DotFn
        }};
    }
    use QType::*;
    match qt {
        F32 => s!(F32), F16 => s!(F16), BF16 => s!(BF16), Q4_0 => s!(Q4_0), Q4_1 => s!(Q4_1), Q5_0 => s!(Q5_0),
        Q5_1 => s!(Q5_1), Q8_0 => s!(Q8_0), Q2_K => s!(Q2_K), Q3_K => s!(Q3_K), Q4_K => s!(Q4_K),
        Q5_K => s!(Q5_K), Q6_K => s!(Q6_K), IQ2_XXS => s!(IQ2_XXS), IQ2_XS => s!(IQ2_XS), IQ2_S => s!(IQ2_S),
        IQ3_XXS => s!(IQ3_XXS), IQ3_S => s!(IQ3_S), IQ1_S => s!(IQ1_S), IQ4_NL => s!(IQ4_NL),
        IQ4_XS => s!(IQ4_XS),
        _ => panic!("no dot for {qt:?}"),
    }
}

/// Best available dot kernel for `qt` on `isa` (falls back to scalar where no SIMD kernel exists).
pub fn dot_fn(qt: QType, isa: Isa) -> DotFn {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => avx2::dot_fn(qt).unwrap_or_else(|| scalar_fn(qt)),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon | Isa::NeonDotprod | Isa::NeonI8mm => neon::dot_fn(qt, isa).unwrap_or_else(|| scalar_fn(qt)),
        _ => scalar_fn(qt),
    }
}

/// Multi-activation kernel for (qt, isa), if there is one (otherwise callers loop the [`DotFn`]).
pub fn dot_multi_fn(qt: QType, isa: Isa) -> Option<DotMultiFn> {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => avx2::dot_multi_fn(qt),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => neon::base::dot_multi_fn(qt),
        #[cfg(target_arch = "aarch64")]
        Isa::NeonDotprod | Isa::NeonI8mm => neon::dp::dot_multi_fn(qt),
        _ => {
            let _ = qt;
            None
        }
    }
}

/// Whether a native SIMD kernel exists for (qt, isa) (vs scalar fallback).
pub fn has_simd(qt: QType, isa: Isa) -> bool {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => avx2::dot_fn(qt).is_some(),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon | Isa::NeonDotprod | Isa::NeonI8mm => neon::dot_fn(qt, isa).is_some(),
        _ => false,
    }
}
