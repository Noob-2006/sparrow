//! Plain shared data types. All layouts here are binding for every crate.
use crate::cuda::DevPtr;

/// FP8 block size of this checkpoint (weight_block_size = [128, 128]).
pub const BLOCK: usize = 128;

pub type SeqId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F8E4M3,
    BF16,
    F16,
    F32,
    I32,
    I64,
    U8,
}
impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F8E4M3 | DType::U8 => 1,
            DType::BF16 | DType::F16 => 2,
            DType::F32 | DType::I32 => 4,
            DType::I64 => 8,
        }
    }
    pub fn from_safetensors(s: &str) -> Option<Self> {
        Some(match s {
            "F8_E4M3" => DType::F8E4M3,
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "F32" => DType::F32,
            "I32" => DType::I32,
            "I64" => DType::I64,
            "U8" => DType::U8,
            _ => return None,
        })
    }
}

/// One routed expert. `layer` 0..40 are decoder layers; layer 40 (= num_hidden_layers) is the MTP block.
/// `expert` is 0..num_experts (256).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertId {
    pub layer: u16,
    pub expert: u16,
}
impl ExpertId {
    pub fn new(layer: usize, expert: usize) -> Self {
        Self { layer: layer as u16, expert: expert as u16 }
    }
}

/// FP8 E4M3 block-scaled matrix W[rows, cols], row-major, used as y = W x.
/// Dequantized value: w[r][c] = fp8_to_f32(data[r*cols + c]) * scale_inv[(r/128) * ceil(cols/128) + c/128].
#[derive(Debug, Clone, Copy)]
pub struct Fp8MatHost {
    pub data: *const u8,
    pub scale_inv: *const f32,
    pub rows: u32,
    pub cols: u32,
}
unsafe impl Send for Fp8MatHost {}
unsafe impl Sync for Fp8MatHost {}

#[derive(Debug, Clone, Copy)]
pub struct Fp8MatDev {
    pub data: DevPtr,
    pub scale_inv: DevPtr,
    pub rows: u32,
    pub cols: u32,
}

/// Round 2e (additive): the shared expert of a MoE layer in the FP8 128x128 block format of the routed experts
/// (`gate`/`up` [inter_sh, hidden], `down` [hidden, inter_sh]) plus its sigmoid gate row `gate_w` [1, hidden]
/// (`gate_w.scale_inv` NULL: the row is BF16).
/// Lets `MoeLayer::device_dispatch` run it as one more task of the routed-expert kernels.
#[derive(Debug, Clone, Copy)]
pub struct SharedExpertDev {
    pub gate: Fp8MatDev,
    pub up: Fp8MatDev,
    pub down: Fp8MatDev,
    pub gate_w: Fp8MatDev,
}

impl Fp8MatHost {
    pub fn data_bytes(&self) -> usize {
        self.rows as usize * self.cols as usize
    }
    pub fn scale_count(&self) -> usize {
        (self.rows as usize).div_ceil(BLOCK) * (self.cols as usize).div_ceil(BLOCK)
    }
}

/// One routed expert: out = down( silu(gate x) * (up x) ).
/// gate, up: [moe_intermediate=512, hidden=2048]; down: [hidden=2048, 512].
#[derive(Debug, Clone, Copy)]
pub struct ExpertHost {
    pub gate: Fp8MatHost,
    pub up: Fp8MatHost,
    pub down: Fp8MatHost,
}

#[derive(Debug, Clone, Copy)]
pub struct ExpertDev {
    pub gate: Fp8MatDev,
    pub up: Fp8MatDev,
    pub down: Fp8MatDev,
}

/// Canonical packed layout of ONE expert in a single contiguous buffer
/// (an expert-cache VRAM slot, a pinned staging slot, or an NVMe file record):
/// [gate data][up data][down data][gate scale_inv][up scale_inv][down scale_inv], padded to 256 B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSlotLayout {
    pub gate_off: usize,
    pub up_off: usize,
    pub down_off: usize,
    pub gate_s_off: usize,
    pub up_s_off: usize,
    pub down_s_off: usize,
    pub total: usize,
    pub hidden: usize,
    pub inter: usize,
}
impl ExpertSlotLayout {
    pub fn new(hidden: usize, inter: usize) -> Self {
        let m = hidden * inter;
        let s = hidden.div_ceil(BLOCK) * inter.div_ceil(BLOCK) * 4;
        let gate_off = 0;
        let up_off = m;
        let down_off = 2 * m;
        let gate_s_off = 3 * m;
        let up_s_off = gate_s_off + s;
        let down_s_off = up_s_off + s;
        let total = (down_s_off + s).div_ceil(256) * 256;
        Self { gate_off, up_off, down_off, gate_s_off, up_s_off, down_s_off, total, hidden, inter }
    }
    /// 3,146,496 bytes for this model (hidden 2048, inter 512).
    pub fn for_model(cfg: &crate::TextConfig) -> Self {
        Self::new(cfg.hidden_size, cfg.moe_intermediate_size)
    }
    pub fn dev_view(&self, base: DevPtr) -> ExpertDev {
        let (h, i) = (self.hidden as u32, self.inter as u32);
        ExpertDev {
            gate: Fp8MatDev { data: base.offset(self.gate_off), scale_inv: base.offset(self.gate_s_off), rows: i, cols: h },
            up: Fp8MatDev { data: base.offset(self.up_off), scale_inv: base.offset(self.up_s_off), rows: i, cols: h },
            down: Fp8MatDev { data: base.offset(self.down_off), scale_inv: base.offset(self.down_s_off), rows: h, cols: i },
        }
    }
    /// # Safety
    /// `base` must point to `total` readable bytes laid out as above.
    pub unsafe fn host_view(&self, base: *const u8) -> ExpertHost {
        let (h, i) = (self.hidden as u32, self.inter as u32);
        unsafe {
            ExpertHost {
                gate: Fp8MatHost { data: base.add(self.gate_off), scale_inv: base.add(self.gate_s_off) as *const f32, rows: i, cols: h },
                up: Fp8MatHost { data: base.add(self.up_off), scale_inv: base.add(self.up_s_off) as *const f32, rows: i, cols: h },
                down: Fp8MatHost { data: base.add(self.down_off), scale_inv: base.add(self.down_s_off) as *const f32, rows: h, cols: i },
            }
        }
    }
}

/// Router result for one MoE layer over a batch of T tokens, copied to host.
/// `weights` are final mixing weights exactly as the model applies them
/// (softmax over all experts -> top-k -> renormalized if the model does so).
#[derive(Debug, Clone, Default)]
pub struct Routing {
    pub n_tokens: usize,
    pub top_k: usize,
    /// [n_tokens * top_k]
    pub ids: Vec<u16>,
    /// [n_tokens * top_k]
    pub weights: Vec<f32>,
}
impl Routing {
    pub fn token(&self, t: usize) -> (&[u16], &[f32]) {
        let r = t * self.top_k..(t + 1) * self.top_k;
        (&self.ids[r.clone()], &self.weights[r])
    }
}

/// Device activations: bf16, row-major [n_tokens, dim].
#[derive(Debug, Clone, Copy)]
pub struct Hidden {
    pub ptr: DevPtr,
    pub n_tokens: usize,
    pub dim: usize,
}

/// A (token, expert, weight) triple of routed work.
#[derive(Debug, Clone, Copy)]
pub struct ExpertWork {
    pub token: u32,
    pub expert: u16,
    pub weight: f32,
}

#[derive(Debug, Clone, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetch_issued: u64,
    pub prefetch_useful: u64,
    pub bytes_h2d: u64,
    pub resident: usize,
    pub capacity: usize,
}
