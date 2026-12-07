//! Shared backend interface (MOBILE_SPEC §3). One implementation per accelerator: cpu (here), opencl/qnn (MB),
//! metal/mlx/coreml (MC). Every accelerator backend is tested op by op against [`crate::cpu::CpuBackend`].
//!
//! Conventions
//! * Activations are row-major f32 `[n_tok, n]` unless an op says otherwise.
//! * Weights are ggml-layout quantized matrices `[rows = out, cols = in]` ([`WeightRef`]).
//! * `y = W · x`: `y[t, r] = Σ_c W[r, c] · x[t, c]`.
//! * Ops never allocate; the caller passes every buffer. Byte offsets inside a [`Buf`] are expressed with
//!   [`Buf::slice`].
//! * A backend returns `MobError::Unsupported` for anything it cannot do; the scheduler falls back to CPU.
use crate::error::{MobError, Result};
use crate::quant::{QTensorView, QType};
use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Where a buffer lives.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MemKind {
    /// Accelerator-private memory (not host addressable).
    DeviceLocal,
    /// Host memory visible to the device (pinned / shared, e.g. CL_MEM_ALLOC_HOST_PTR, rpcmem/ION).
    HostShared,
    /// Unified memory (Apple / Adreno SVM): one pointer valid for CPU and device.
    Unified,
}

/// Backend-specific storage behind a [`Buf`].
pub trait BufStorage: Send + Sync + Any {
    fn len(&self) -> usize;
    fn kind(&self) -> MemKind;
    /// Host pointer for HostShared/Unified storage (None for DeviceLocal).
    fn host_ptr(&self) -> Option<*mut u8>;
    fn as_any(&self) -> &dyn Any;
}

/// Cheaply clonable handle to (a byte range of) backend memory.
#[derive(Clone)]
pub struct Buf {
    pub storage: Arc<dyn BufStorage>,
    pub off: usize,
    pub len: usize,
}

impl Buf {
    pub fn new(storage: Arc<dyn BufStorage>) -> Buf {
        let len = storage.len();
        Buf { storage, off: 0, len }
    }
    pub fn kind(&self) -> MemKind {
        self.storage.kind()
    }
    /// Sub-range view `[off, off+len)` relative to this view.
    pub fn slice(&self, off: usize, len: usize) -> Buf {
        assert!(off + len <= self.len, "Buf::slice out of range");
        Buf { storage: self.storage.clone(), off: self.off + off, len }
    }
    pub fn host_ptr(&self) -> Option<*mut u8> {
        self.storage.host_ptr().map(|p| unsafe { p.add(self.off) })
    }
    pub fn downcast<T: 'static>(&self) -> Option<&T> {
        self.storage.as_any().downcast_ref::<T>()
    }
    /// # Safety
    /// Host-visible buffer; caller guarantees no concurrent writer.
    pub unsafe fn as_f32(&self) -> &[f32] {
        let p = self.host_ptr().expect("Buf not host visible");
        unsafe { std::slice::from_raw_parts(p as *const f32, self.len / 4) }
    }
    /// # Safety
    /// Host-visible buffer; caller guarantees exclusive access for the lifetime of the slice.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_f32_mut(&self) -> &mut [f32] {
        let p = self.host_ptr().expect("Buf not host visible");
        unsafe { std::slice::from_raw_parts_mut(p as *mut f32, self.len / 4) }
    }
    /// # Safety
    /// see [`Self::as_f32`]
    pub unsafe fn as_bytes(&self) -> &[u8] {
        let p = self.host_ptr().expect("Buf not host visible");
        unsafe { std::slice::from_raw_parts(p, self.len) }
    }
    /// # Safety
    /// see [`Self::as_f32_mut`]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_bytes_mut(&self) -> &mut [u8] {
        let p = self.host_ptr().expect("Buf not host visible");
        unsafe { std::slice::from_raw_parts_mut(p, self.len) }
    }
}

/// 64-byte aligned host allocation (the CPU backend's storage; also usable as HostShared staging).
pub struct HostStorage {
    ptr: *mut u8,
    len: usize,
    layout: std::alloc::Layout,
    kind: MemKind,
}
unsafe impl Send for HostStorage {}
unsafe impl Sync for HostStorage {}
impl HostStorage {
    pub fn new(len: usize, kind: MemKind) -> HostStorage {
        let layout = std::alloc::Layout::from_size_align(len.max(64), 64).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "host alloc of {len} bytes failed");
        HostStorage { ptr, len, layout, kind }
    }
}
impl Drop for HostStorage {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}
impl BufStorage for HostStorage {
    fn len(&self) -> usize {
        self.len
    }
    fn kind(&self) -> MemKind {
        self.kind
    }
    fn host_ptr(&self) -> Option<*mut u8> {
        Some(self.ptr)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Host bytes kept alive by an owner (mmap, expert-cache slot, Vec...).
#[derive(Clone)]
pub struct HostBytes {
    owner: Arc<dyn Any + Send + Sync>,
    ptr: *const u8,
    len: usize,
}
unsafe impl Send for HostBytes {}
unsafe impl Sync for HostBytes {}
impl HostBytes {
    /// # Safety
    /// `ptr..ptr+len` must stay valid and immutable while `owner` is alive.
    pub unsafe fn from_raw(owner: Arc<dyn Any + Send + Sync>, ptr: *const u8, len: usize) -> HostBytes {
        HostBytes { owner, ptr, len }
    }
    /// Zero-copy view of a GGUF tensor's bytes inside the mmap; the returned value keeps the `GgufModel`
    /// (and so the mmap) alive. Pointer is page-mapped file memory, suitable for no-copy device buffers
    /// (the tensor start is 32-byte aligned within the file; page alignment is NOT guaranteed — round the
    /// mapping down to a page and use an offset if the API needs it).
    pub fn from_gguf(m: &Arc<mob_gguf::GgufModel>, tensor: &str) -> Option<HostBytes> {
        let t = m.tensor(tensor)?;
        let b = m.tensor_bytes(t);
        let owner: Arc<dyn Any + Send + Sync> = Arc::new(m.clone());
        Some(HostBytes { owner, ptr: b.as_ptr(), len: b.len() })
    }
    /// A sub-range sharing the same owner.
    pub fn slice(&self, off: usize, len: usize) -> HostBytes {
        assert!(off + len <= self.len);
        HostBytes { owner: self.owner.clone(), ptr: unsafe { self.ptr.add(off) }, len }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn from_vec(v: Vec<u8>) -> HostBytes {
        let v = Arc::new(v);
        let (ptr, len) = (v.as_ptr(), v.len());
        HostBytes { owner: v, ptr, len }
    }
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn owner(&self) -> &Arc<dyn Any + Send + Sync> {
        &self.owner
    }
}

#[derive(Clone)]
pub enum WeightData {
    Host(HostBytes),
    Device(Buf),
}

static NEXT_WEIGHT_ID: AtomicU64 = AtomicU64::new(1);
pub fn new_weight_id() -> u64 {
    NEXT_WEIGHT_ID.fetch_add(1, Ordering::Relaxed)
}

/// A quantized weight matrix `[rows=out, cols=in]` in ggml layout, wherever it lives.
/// `id` is stable for the lifetime of the weight so backends can cache uploads/repacks keyed by it.
#[derive(Clone)]
pub struct WeightRef {
    pub id: u64,
    pub name: Arc<str>,
    pub qtype: QType,
    pub shape: [usize; 2],
    pub data: WeightData,
}

impl WeightRef {
    pub fn host(name: &str, qtype: QType, shape: [usize; 2], bytes: HostBytes) -> WeightRef {
        assert_eq!(bytes.len, qtype.row_bytes(shape[1]) * shape[0], "{name}: size mismatch");
        WeightRef { id: new_weight_id(), name: name.into(), qtype, shape, data: WeightData::Host(bytes) }
    }
    /// Zero-copy weight over the GGUF mmap (see [`HostBytes::from_gguf`]).
    pub fn from_gguf(m: &Arc<mob_gguf::GgufModel>, tensor: &str) -> Option<WeightRef> {
        let t = m.tensor(tensor)?;
        Some(WeightRef::host(tensor, t.qtype, t.as_matrix(), HostBytes::from_gguf(m, tensor)?))
    }
    pub fn view(&self) -> Option<QTensorView<'_>> {
        match &self.data {
            WeightData::Host(h) => Some(QTensorView { qtype: self.qtype, shape: self.shape, data: h.bytes() }),
            WeightData::Device(b) => b
                .host_ptr()
                .map(|p| QTensorView { qtype: self.qtype, shape: self.shape, data: unsafe { std::slice::from_raw_parts(p, b.len) } }),
        }
    }
    pub fn nbytes(&self) -> usize {
        self.qtype.row_bytes(self.shape[1]) * self.shape[0]
    }
}

/// One routed (or shared) expert applied to one token:
/// `y[token] += weight · down( silu(gate · x[token]) ⊙ (up · x[token]) )`.
/// gate/up: `[inter, hidden]`, down: `[hidden, inter]`.
#[derive(Clone)]
pub struct ExpertJob {
    pub token: u32,
    pub layer: u16,
    /// expert index; `u16::MAX` = shared expert
    pub expert: u16,
    pub weight: f32,
    pub gate: WeightRef,
    pub up: WeightRef,
    pub down: WeightRef,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GateAct {
    Sigmoid,
    Silu,
}

/// Core non-matmul ops. `args` order is given per variant; outputs are the last args unless "in place".
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// y = x / rms(x over groups of `group`) * w   (w already holds the final multiplier, i.e. GGUF norm weights)
    /// args: [x (rows×n), w (n f32), y]
    RmsNorm { rows: usize, n: usize, group: usize, eps: f32 },
    /// HF RMSNormGated: y = w * x/rms(x) * act(z), per head of `n`.  args: [x, z, w(n), y]
    RmsNormGated { rows: usize, n: usize, eps: f32, act: GateAct },
    /// x = x / sqrt(Σx² + eps) per group of n, in place. args: [x]
    L2Norm { rows: usize, n: usize, eps: f32 },
    /// NeoX rotate-half RoPE on the first `rot_dims` of each head, in place.
    /// args: [x (n_tok × n_heads × head_dim), pos (n_tok i32)]
    Rope { n_tok: usize, n_heads: usize, head_dim: usize, rot_dims: usize, theta: f32 },
    /// y = silu(a) * b elementwise. args: [a, b, y]
    SiluMul { n: usize },
    /// y = sigmoid(x) elementwise, in place. args: [x]
    Sigmoid { n: usize },
    /// y += alpha * x. args: [x, y]
    Axpy { n: usize, alpha: f32 },
    /// row softmax in place. args: [x]
    Softmax { rows: usize, n: usize },
    /// top-k per row. args: [x (rows×n f32), idx (rows×k i32), val (rows×k f32)]
    TopK { rows: usize, n: usize, k: usize },
    /// depthwise causal conv1d over time with rolling state, then optional SiLU.
    /// args: [x (n_tok×ch), w (ch×kernel f32, ggml [kernel, ch] layout), state ((kernel-1)*dilation × ch), y]
    Conv1dCausal { n_tok: usize, channels: usize, kernel: usize, dilation: usize, silu: bool },
    /// Gated DeltaNet recurrence for n_tok tokens (q,k already l2-normed/scaled, g = log decay, beta = sigmoid).
    /// args: [q (T×Hv×dk), k (T×Hv×dk), v (T×Hv×dv), g (T×Hv), beta (T×Hv), state (Hv×dk×dv f32, in/out), out (T×Hv×dv)]
    DeltaNet { n_tok: usize, n_v_heads: usize, dk: usize, dv: usize },
    /// QSA indexer scoring: score[t, g] = Σ_h relu(q[t,h]·kc[g]) / sqrt(d) for compressed groups g < n_groups.
    /// args: [q (T×heads×d), kc (n_groups×d), score (T×n_groups)]
    ///
    /// Exact semantics used by `Model::attention` (reference for every backend; HF modeling_qwen4_moe):
    /// * q: indexer q_proj → per-head RMSNorm (`indexer.q_norm`, 1+w) → NeoX RoPE (first rot dims) at the
    ///   token's position. No per-head weights; heads are summed after ReLU; scale 1/sqrt(d) (d = 128).
    /// * kc[g] (group g = tokens [g·r, g·r+r), r = compress ratio 4): mean of the r raw `indexer.k_proj`
    ///   keys → RMSNorm (`indexer.k_norm`) → RoPE at the group's FIRST position g·r. A group exists only
    ///   once complete (kv_len % r == 0 after appending its last token).
    /// * One selection per query token per layer, shared by all q heads / kv heads.
    /// * Selection for a query at position p (count = p+1 tokens, C = count / r complete groups, budget
    ///   B = indexer.top_k / r = 512 groups):
    ///   - C ≤ B: every complete group (dense, exact attention).
    ///   - else top-B groups by score; ties broken by the LOWER group index; then expanded to tokens
    ///     [g·r, g·r+r) in ascending order.
    ///   - Always appended: the incomplete tail [C·r, count), which contains the current token (and up to
    ///     r-1 preceding ones). There is no other local/sliding window.
    ///   So selected tokens = up to B·r + r − 1 = 2051.
    QsaIndexerScore { n_tok: usize, heads: usize, d: usize, n_groups: usize },
    /// Sparse GQA attention over selected key indices with sigmoid output gate applied by caller.
    /// args: [q (T×nq×hd), k (n_kv_tok×nkv×hd), v (same), idx (T×n_sel i32, -1 = skip), out (T×nq×hd)]
    /// q/k already q_norm/k_norm'ed and RoPE'd; scale 1/sqrt(hd) (= 1/16); q head h uses kv head h / (nq/nkv);
    /// softmax over exactly the selected indices (see `QsaIndexerScore` for how they are chosen); no sink.
    QsaAttention { n_tok: usize, n_q: usize, n_kv: usize, head_dim: usize, n_sel: usize, kv_len: usize },
    /// Hyper-connection pre-mix (GatedResidual without matmuls): given xn (normed streams), m = sigmoid(up-proj),
    /// mixed = mean_s(m_s ⊙ xn_s). args: [xn (T×S×H), m (T×S×H), mixed (T×H)]
    HcMix { n_tok: usize, streams: usize, hidden: usize },
    /// Hyper-connection inject: X[t,s,:] += inj[t,s] * a[t,:]. args: [a (T×H), inj (T×S), X (T×S×H)]
    HcInject { n_tok: usize, streams: usize, hidden: usize },
    /// Escape hatch for backend-specific fused ops.
    Custom(String),
}

#[derive(Clone, Debug, Default)]
pub struct BackendCaps {
    /// weight types supported by `matvec`
    pub matvec_qtypes: Vec<QType>,
    /// weight types supported by `moe_experts`
    pub moe_qtypes: Vec<QType>,
    /// op names (Op variant names, e.g. "RmsNorm") supported by `op`
    pub ops: Vec<&'static str>,
    pub max_buffer: usize,
    pub unified_memory: bool,
    /// max tokens per matvec call that the backend handles efficiently
    pub max_batch: usize,
}

impl Op {
    pub fn name(&self) -> &'static str {
        match self {
            Op::RmsNorm { .. } => "RmsNorm",
            Op::RmsNormGated { .. } => "RmsNormGated",
            Op::L2Norm { .. } => "L2Norm",
            Op::Rope { .. } => "Rope",
            Op::SiluMul { .. } => "SiluMul",
            Op::Sigmoid { .. } => "Sigmoid",
            Op::Axpy { .. } => "Axpy",
            Op::Softmax { .. } => "Softmax",
            Op::TopK { .. } => "TopK",
            Op::Conv1dCausal { .. } => "Conv1dCausal",
            Op::DeltaNet { .. } => "DeltaNet",
            Op::QsaIndexerScore { .. } => "QsaIndexerScore",
            Op::QsaAttention { .. } => "QsaAttention",
            Op::HcMix { .. } => "HcMix",
            Op::HcInject { .. } => "HcInject",
            Op::Custom(_) => "Custom",
        }
    }
}

/// Additional ops of the device-resident forward (`--resident`, `Model::forward_resident`).
/// A separate enum + defaulted [`Backend::op_res`] so existing backends keep compiling (purely additive);
/// a backend opts in by overriding `op_res` and listing the names in `BackendCaps::ops`.
#[derive(Clone, Debug)]
pub enum ResOp {
    /// Strided row copy: dst[r*dst_stride + i] = src[r*src_stride + i] for r < rows, i < n (f32 elements).
    /// Offsets come from the Buf slices. Used for KV append, [q|gate] split, DeltaNet head tiling, state checkpoints.
    /// args: [src, dst]
    CopyRows { rows: usize, n: usize, src_stride: usize, dst_stride: usize },
    /// x *= alpha elementwise, in place. args: [x]
    Scale { n: usize, alpha: f32 },
    /// x = value elementwise. args: [x]
    Fill { n: usize, value: f32 },
    /// x *= sigmoid(gate) elementwise, in place (attention output gate). args: [gate, x]
    GateMul { n: usize },
    /// Hyper-connection pre-activation from the down projection dm (T×dr, dr = rank + streams if inject):
    /// m[t,r] = silu(dm[t,r] / S) for r < rank; inj[t,s] = 2·sigmoid(dm[t,rank+s] / S) if inject.
    /// args: [dm, m (T×rank), inj (T×S; untouched if !inject)]
    HcPreAct { n_tok: usize, dr: usize, rank: usize, streams: usize, inject: bool },
    /// Gated-DeltaNet gates from ba (T×2Hv: b = [0,Hv), alpha = [Hv,2Hv)), a (Hv, = −exp(A_log)), dt_bias (Hv):
    /// beta[t,h] = sigmoid(b[t,h]); g[t,h] = a[h] · softplus(alpha[t,h] + dt_bias[h]),
    /// softplus(x) = x if x > 20 else ln(1 + e^x).  args: [ba, a, dt_bias, g (T×Hv), beta (T×Hv)]
    DeltaNetGates { n_tok: usize, n_v_heads: usize },
    /// PLE gating: for each token t and stream s: dot = Σ_i key[t,s,i]·qn[t,s,i] / sqrt(H);
    /// g = sign(dot)·sqrt(max(|dot|, 1e-6)); gv[t,s,:] = sigmoid(g) · val[t,:].
    /// args: [key (T×S×H), qn (T×S×H), val (T×H), gv (T×S×H)]
    PleGate { n_tok: usize, streams: usize, hidden: usize },
}

impl ResOp {
    pub fn name(&self) -> &'static str {
        match self {
            ResOp::CopyRows { .. } => "CopyRows",
            ResOp::Scale { .. } => "Scale",
            ResOp::Fill { .. } => "Fill",
            ResOp::GateMul { .. } => "GateMul",
            ResOp::HcPreAct { .. } => "HcPreAct",
            ResOp::DeltaNetGates { .. } => "DeltaNetGates",
            ResOp::PleGate { .. } => "PleGate",
        }
    }
}

pub trait Backend: Send {
    fn name(&self) -> &str;
    fn caps(&self) -> BackendCaps;
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf>;
    fn upload(&self, dst: &Buf, off: usize, src: &[u8]) -> Result<()>;
    fn download(&self, src: &Buf, off: usize, dst: &mut [u8]) -> Result<()>;
    /// y (n_tok × rows f32) = x (n_tok × cols f32) · Wᵀ
    fn matvec(&self, w: &WeightRef, x: &Buf, y: &Buf, n_tok: usize) -> Result<()>;
    /// y (n_tok × hidden) += Σ_jobs; x is (n_tok × hidden)
    fn moe_experts(&self, jobs: &[ExpertJob], x: &Buf, y: &Buf) -> Result<()>;
    fn op(&self, op: &Op, args: &[&Buf]) -> Result<()>;
    /// Device-resident forward ops (see [`ResOp`]); default: unsupported (the resident path is then not used).
    fn op_res(&self, op: &ResOp, _args: &[&Buf]) -> Result<()> {
        unsupported(format!("{}: op {}", self.name(), op.name()))
    }
    fn sync(&self) -> Result<()>;
    /// Ids (`WeightRef::id`) of weights this backend has repacked or copied into its own memory and serves
    /// from there. The model then releases their mmap pages and does not count them twice
    /// (`Model::release_backend_copies`; queried after `set_backend` and after every forward). Default: none.
    fn owned_weights(&self) -> Vec<u64> {
        Vec::new()
    }
}

pub fn unsupported<T>(what: impl Into<String>) -> Result<T> {
    Err(MobError::Unsupported(what.into()))
}
