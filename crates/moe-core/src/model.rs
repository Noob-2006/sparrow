//! `Qwen4Model`: the full qwen4_moe text forward pass on the GPU, implementing `CausalLm`.
//!
//! Per decoder layer (HF `Qwen4MoeTextDecoderLayer`), with X = 4 hyper-connection streams (f32 [T, 4, H]):
//!   [PLE layer]  X += PLE(X, token history)
//!   (mix, X0, inj) = GatedResidual_attn(X);  a = Attn/DeltaNet(mix);  X = X0 + a * inj[s]
//!   (mix, X0, inj) = GatedResidual_mlp(X);   m = MoE(mix);            X = X0 + m * inj[s]
//! final: mixed = hyper_connection_mixer(X) (no final norm), logits = lm_head(mixed).
//! There are no input/post-attention RMSNorms: the GatedResidual's hc_norm plays that role.
#![allow(clippy::too_many_arguments)]
use crate::attention::DenseAttentionBaseline;
use crate::experts::CheckpointExpertStore;
use crate::gpu::{self, ConvArgs, DenseFormat, DevLinear, DevVec, NormArgs, ScanArgs, Scratch};
use crate::moe::{CudaExpertKernels, NaiveMoeLayer};
use crate::ngram::MmapNgramStore;
use crate::st::{Prefixes, SafeTensorsDir};
use anyhow::{Context, Result, anyhow, bail};
use moe_api::cuda::{DevPtr, DeviceBuffer, Event, PinnedBuffer, Stream, memcpy_d2d, memcpy_d2h, memcpy_h2d};
use moe_api::{CausalLm, DType, ExpertId, ForwardOut, Fp8MatDev, FullAttention, Hidden, MmInput, MoeLayer, NgramStore, Routing, SeqId, SharedExpertDev, TextConfig, WeightSource};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct ModelOptions {
    /// Dense (non-expert) BF16 linears: keep BF16 or convert to FP8 128x128 blocks at load (SPEC dense_fp8).
    pub dense: DenseFormat,
    /// lm_head format.
    pub lm_head: DenseFormat,
    /// Max tokens per internal forward chunk (workspace size).
    pub chunk: usize,
    /// Linear-attention / conv state snapshots kept per sequence (rollback depth = ring - 1 tokens).
    pub state_ring: usize,
    /// VRAM expert slots of the NaiveMoeLayer.
    pub naive_slots: usize,
    /// Run the MTP layer over every forwarded token so `mtp_draft` has a complete MTP KV cache.
    pub mtp: bool,
    /// Round router logits / weights to bf16 like the bf16 reference.
    pub router_bf16: bool,
    /// n-gram hash seed (config `seed`, default 1234).
    pub seed: u64,
    /// Fused decode kernels for T <= 8 (multi-segment GEMVs, fused hyper-connection / inject+norm / prologues).
    pub fused: bool,
    /// Decode (fused, T <= 8, pos > 0): replay the kernel sequence of each linear-attention layer between two
    /// MoE host round trips (hc / DeltaNet / inject / hc / router / routing D2H / shared expert) as a CUDA graph.
    pub graphs: bool,
    /// Prompts of at least this many tokens use the layer-major prefill path (`prefill.rs`).
    pub prefill_min: usize,
    /// Tokens per prefill pass: the MoE of every layer runs once over this many tokens (expert weights are read /
    /// streamed once per pass); dense work runs in sub-chunks of `chunk`. <= chunk disables the prefill path.
    pub prefill_chunk: usize,
    /// FP8 tensor-core GEMMs with block-quantized activations (W8A8) for prefill linears with FP8 weights.
    pub prefill_fp8: bool,
    /// Chunked (WY / tensor-core style) Gated DeltaNet prefill instead of the sequential scan.
    pub chunked_deltanet: bool,
    /// Round 2e: decode (fused, T <= 8) MoE via `MoeLayer::device_dispatch` when the layer supports it: the
    /// routed experts are dispatched on the device (residency table lookup), no per-layer host round trip.
    pub dev_moe: bool,
    /// multi-sequence steps also run the MTP shadow pass (keeps every sequence ready to draft); false skips it and
    /// the batched sequences stop drafting (MTP state is not caught up later)
    pub batch_mtp: bool,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self { dense: DenseFormat::Fp8, lm_head: DenseFormat::Fp8, chunk: 256, state_ring: 4, naive_slots: 32, mtp: true, router_bf16: true, seed: 1234, fused: true, graphs: true, prefill_min: 64, prefill_chunk: 8192, prefill_fp8: true, chunked_deltanet: true, dev_moe: true, batch_mtp: true }
    }
}

impl ModelOptions {
    /// Reference-exact settings (BF16 dense weights and lm_head).
    pub fn exact() -> Self {
        Self { dense: DenseFormat::Bf16, lm_head: DenseFormat::Bf16, ..Default::default() }
    }
}

// ------------------------------------------------------------------ weights

pub struct HcW {
    pub norm: DevVec,
    pub down: DevLinear,
    pub up: DevLinear,
    pub inject: Option<DevLinear>,
}

pub struct DeltaW {
    pub in_qkv: DevLinear,
    pub in_z: DevLinear,
    pub in_b: DevLinear,
    pub in_a: DevLinear,
    pub conv_w: DevVec,
    pub a_log: DevVec,
    pub dt_bias: DevVec,
    pub norm: DevVec,
    pub out_proj: DevLinear,
}

pub struct MoeW {
    pub router: DevLinear,
    pub sh_gate: DevLinear,
    pub sh_up: DevLinear,
    pub sh_down: DevLinear,
    pub sh_expert_gate: DevLinear,
}

pub struct PleW {
    pub key_proj: DevLinear,
    pub value_proj: DevLinear,
    pub norm_key: DevVec,
    pub norm_query: DevVec,
    pub norm_conv: DevVec,
    pub conv_w: DevVec,
}

pub enum Mixer {
    Linear(DeltaW),
    Full,
}

pub struct LayerW {
    pub mixer: Mixer,
    pub attn_hc: HcW,
    pub mlp_hc: HcW,
    pub moe: MoeW,
    pub ple: Option<PleW>,
}

pub struct MtpW {
    pub fc_e: DevLinear,
    pub fc_h: DevLinear,
    pub norm_e: DevVec,
    pub norm_h: DevVec,
    pub layer: LayerW,
    pub mixer: HcW,
}

pub struct Weights {
    pub layers: Vec<LayerW>,
    pub mixer: HcW,
    pub lm_head: DevLinear,
    pub mtp: Option<MtpW>,
    embed_ptr: *const u8,
    _ws: Arc<dyn WeightSource>,
}
unsafe impl Send for Weights {}

fn load_hc(ws: &dyn WeightSource, p: &str, fmt: DenseFormat, inject: bool, s: &Stream) -> Result<HcW> {
    Ok(HcW {
        norm: DevVec::load_bf16(ws, &format!("{p}hc_norm.weight"), s)?,
        down: DevLinear::load(ws, &format!("{p}input_mix_weight_down.weight"), fmt, s)?,
        up: DevLinear::load(ws, &format!("{p}input_mix_weight_up.weight"), fmt, s)?,
        inject: if inject { Some(DevLinear::load(ws, &format!("{p}block_inject_weight.weight"), DenseFormat::Bf16, s)?) } else { None },
    })
}

fn load_conv_w(ws: &dyn WeightSource, name: &str, s: &Stream) -> Result<DevVec> {
    // [C, 1, K] -> [C, K] contiguous (same bytes)
    DevVec::load_bf16(ws, name, s)
}

fn load_layer(ws: &dyn WeightSource, cfg: &TextConfig, lp: &str, full: bool, has_ple: bool, fmt: DenseFormat, s: &Stream) -> Result<LayerW> {
    let mixer = if full {
        Mixer::Full
    } else {
        let p = format!("{lp}linear_attn.");
        Mixer::Linear(DeltaW {
            in_qkv: DevLinear::load(ws, &format!("{p}in_proj_qkv.weight"), fmt, s)?,
            in_z: DevLinear::load(ws, &format!("{p}in_proj_z.weight"), fmt, s)?,
            in_b: DevLinear::load(ws, &format!("{p}in_proj_b.weight"), DenseFormat::Bf16, s)?,
            in_a: DevLinear::load(ws, &format!("{p}in_proj_a.weight"), DenseFormat::Bf16, s)?,
            conv_w: load_conv_w(ws, &format!("{p}conv1d.weight"), s)?,
            a_log: DevVec::load_f32(ws, &format!("{p}A_log"), s)?,
            dt_bias: DevVec::load_f32(ws, &format!("{p}dt_bias"), s)?,
            norm: DevVec::load_bf16(ws, &format!("{p}norm.weight"), s)?,
            out_proj: DevLinear::load(ws, &format!("{p}out_proj.weight"), fmt, s)?,
        })
    };
    let m = format!("{lp}mlp.");
    let moe = MoeW {
        router: DevLinear::load(ws, &format!("{m}gate.weight"), DenseFormat::Bf16, s)?,
        sh_gate: DevLinear::load(ws, &format!("{m}shared_expert.gate_proj.weight"), fmt, s)?,
        sh_up: DevLinear::load(ws, &format!("{m}shared_expert.up_proj.weight"), fmt, s)?,
        sh_down: DevLinear::load(ws, &format!("{m}shared_expert.down_proj.weight"), fmt, s)?,
        sh_expert_gate: DevLinear::load(ws, &format!("{m}shared_expert_gate.weight"), DenseFormat::Bf16, s)?,
    };
    let ple = if has_ple {
        let p = format!("{lp}ple.");
        Some(PleW {
            key_proj: DevLinear::load(ws, &format!("{p}key_proj.weight"), fmt, s)?,
            value_proj: DevLinear::load(ws, &format!("{p}value_proj.weight"), fmt, s)?,
            norm_key: DevVec::load_bf16(ws, &format!("{p}norm_key.weight"), s)?,
            norm_query: DevVec::load_bf16(ws, &format!("{p}norm_query.weight"), s)?,
            norm_conv: DevVec::load_bf16(ws, &format!("{p}norm_conv.weight"), s)?,
            conv_w: load_conv_w(ws, &format!("{p}conv1d.weight"), s)?,
        })
    } else {
        None
    };
    let _ = cfg;
    Ok(LayerW {
        mixer,
        attn_hc: load_hc(ws, &format!("{lp}attn_hyper_connection."), fmt, true, s)?,
        mlp_hc: load_hc(ws, &format!("{lp}mlp_hyper_connection."), fmt, true, s)?,
        moe,
        ple,
    })
}

impl Weights {
    pub fn load(ws: Arc<dyn WeightSource>, opts: &ModelOptions, s: &Stream) -> Result<Self> {
        let cfg = ws.config().clone();
        let pre = Prefixes::detect(ws.as_ref())?;
        let nl = cfg.num_hidden_layers;
        let mut layers = Vec::new();
        for l in 0..nl {
            let lp = pre.layer(l, nl);
            let has_ple = cfg.ple_layer_ids.contains(&(l + 1));
            layers.push(load_layer(ws.as_ref(), &cfg, &lp, cfg.is_full_attention(l), has_ple, opts.dense, s).with_context(|| format!("layer {l}"))?);
        }
        let mixer = load_hc(ws.as_ref(), &format!("{}hyper_connection_mixer.", pre.text), opts.dense, false, s)?;
        let lm_head = DevLinear::load(ws.as_ref(), &pre.lm_head, opts.lm_head, s)?;
        let mtp = if ws.tensor(&format!("{}fc_embedding.weight", pre.mtp)).is_some() {
            let m = &pre.mtp;
            Some(MtpW {
                fc_e: DevLinear::load(ws.as_ref(), &format!("{m}fc_embedding.weight"), opts.dense, s)?,
                fc_h: DevLinear::load(ws.as_ref(), &format!("{m}fc_hidden.weight"), opts.dense, s)?,
                norm_e: DevVec::load_bf16(ws.as_ref(), &format!("{m}pre_fc_norm_embedding.weight"), s)?,
                norm_h: DevVec::load_bf16(ws.as_ref(), &format!("{m}pre_fc_norm_hidden.weight"), s)?,
                layer: load_layer(ws.as_ref(), &cfg, &pre.layer(nl, nl), true, false, opts.dense, s).context("mtp layer")?,
                mixer: load_hc(ws.as_ref(), &format!("{m}hyper_connection_mixer."), opts.dense, false, s)?,
            })
        } else {
            None
        };
        let et = ws.tensor(&format!("{}embed_tokens.weight", pre.text)).ok_or_else(|| anyhow!("no embed_tokens"))?;
        if !matches!(cfg.output_gate_type.as_deref(), None | Some("sigmoid") | Some("silu")) {
            bail!("unsupported output_gate_type {:?}", cfg.output_gate_type);
        }
        if et.dtype != DType::BF16 || et.shape != vec![cfg.vocab_size, cfg.hidden_size] {
            bail!("embed_tokens: expected BF16 [{}, {}], got {:?} {:?}", cfg.vocab_size, cfg.hidden_size, et.dtype, et.shape);
        }
        let embed_ptr = et.bytes.as_ptr();
        Ok(Self { layers, mixer, lm_head, mtp, embed_ptr, _ws: ws })
    }

    pub fn embed_row(&self, tok: u32, h: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.embed_ptr.add(tok as usize * h * 2), h * 2) }
    }
}

// ------------------------------------------------------------------ per-sequence state

/// Solo-decode graph key part for a sequence: a captured DeltaNet segment bakes in both state rings, so key on
/// both addresses (a freed and re-created sequence can get the same conv ring back but a different state ring).
fn graph_seq_key(st: &SeqState) -> usize {
    st.dn_conv.as_ref().map_or(0, |b| b.ptr().as_ptr::<u8>() as usize)
        ^ st.dn_state.as_ref().map_or(0, |b| b.ptr().as_ptr::<u8>() as usize).rotate_left(29)
}

struct SeqState {
    tokens: Vec<u32>,
    attn_seq: SeqId,
    mtp_seq: Option<SeqId>,
    /// [n_linear][ring][nv*dk*dv] f32
    dn_state: Option<DeviceBuffer>,
    /// [n_linear][ring][(K-1)*conv_dim] f32
    dn_conv: Option<DeviceBuffer>,
    /// [n_ple][ring][(K-1)*dil*HS] f32
    ple_conv: Option<DeviceBuffer>,
    /// smallest length we can roll back to
    valid_min: usize,
    /// hidden (pre-mixer streams, bf16 [HS]) at position len-1, for the MTP shadow pass
    prev_h: DeviceBuffer,
    prev_valid: bool,
    /// hidden rows of the last forward chunk: positions hist_start .. hist_start+hist_n
    hist: DeviceBuffer,
    hist_start: usize,
    hist_n: usize,
    mtp_ok: bool,
    /// number of chained MTP draft steps since the last forward/truncate
    mtp_chain: usize,
    /// MRoPE: rotary position = cache index + rope_delta for tokens without explicit positions (HF `rope_deltas`);
    /// set by the first `forward_mm` (max position + 1 - prompt length), kept by `truncate`
    rope_delta: i64,
    /// rotary (t, h, w) position of the last token (MTP shadow pass at the next forward)
    last_rope: [i64; 3],
    /// round 6: rotary positions of the hist rows (hist_start..; empty: unknown). A rollback into the last chunk
    /// takes the kept last token's position from here (last_rope was the rejected row's position before)
    rope_hist: Vec<[i64; 3]>,
}

// ------------------------------------------------------------------ workspace

struct Ws {
    x: DeviceBuffer,
    xn: DeviceBuffer,
    hcd: DeviceBuffer,
    hca: DeviceBuffer,
    hcu: DeviceBuffer,
    raw: DeviceBuffer,
    mixed: DeviceBuffer,
    blk_b: DeviceBuffer,
    blk_f: DeviceBuffer,
    qkv: DeviceBuffer,
    convo: DeviceBuffer,
    z: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    core: DeviceBuffer,
    normed: DeviceBuffer,
    proj: DeviceBuffer,
    rlogits: DeviceBuffer,
    ids: DeviceBuffer,
    sh_g: DeviceBuffer,
    sh_u: DeviceBuffer,
    sh_h: DeviceBuffer,
    sh_o: DeviceBuffer,
    sg: DeviceBuffer,
    // ple
    pemb: DeviceBuffer,
    pkey: DeviceBuffer,
    pkeyn: DeviceBuffer,
    pval: DeviceBuffer,
    pqn: DeviceBuffer,
    pgated: DeviceBuffer,
    pgvn: DeviceBuffer,
    pconv: DeviceBuffer,
    // mtp
    men: DeviceBuffer,
    mhn: DeviceBuffer,
    mfe: DeviceBuffer,
    mh_in: DeviceBuffer,
    /// MTP multi-stream output (pre-final-mixer, bf16 [HS]) of the last draft step, for chaining
    mtp_hid: DeviceBuffer,
    // embeddings / logits
    emb: DeviceBuffer,
    logits: DeviceBuffer,
    pin_emb: PinnedBuffer,
    /// round 4: the last copy out of each pin_emb half (embed waits for it instead of draining the stream)
    emb_ev: [Event; 2],
    /// the last copy out of pin_dl
    dl_ev: Event,
    pin_ple: PinnedBuffer,
    /// decode-sized PLE rows (<= 8 tokens): copied by a kernel, guarded by ple_ev (no stream sync)
    pin_ple_small: PinnedBuffer,
    ple_ev: Event,
    pin_ids: PinnedBuffer,
    /// host copy of the MoE input (bf16), copied with the routing for CPU-computed experts
    pin_x: PinnedBuffer,
    pin_logits: PinnedBuffer,
    /// decode position for graph replay (device i64 + pinned staging)
    dl: DeviceBuffer,
    pin_dl: PinnedBuffer,
    hid_out: Scratch,
}

const LOGIT_ROWS: usize = 8;

struct Dims {
    h: usize,
    ns: usize,
    hs: usize,
    r: usize,
    nk: usize,
    nv: usize,
    dk: usize,
    dv: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    conv_k: usize,
    e: usize,
    k: usize,
    ish: usize,
    p: usize,
    ple_k: usize,
    ple_dil: usize,
    vocab: usize,
    eps: f32,
    /// DeltaNet RMSNormGated activation = output_gate_type or hidden_act (HF modeling_qwen4_moe.py:494)
    gate_sigmoid: bool,
}

impl Dims {
    fn new(c: &TextConfig) -> Self {
        let (nk, nv, dk, dv) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim);
        Self {
            h: c.hidden_size,
            ns: c.hc_count,
            hs: c.hc_count * c.hidden_size,
            r: c.hc_lowrank,
            nk,
            nv,
            dk,
            dv,
            key_dim: nk * dk,
            value_dim: nv * dv,
            conv_dim: 2 * nk * dk + nv * dv,
            conv_k: c.linear_conv_kernel_dim,
            e: c.num_experts,
            k: c.num_experts_per_tok,
            ish: c.shared_expert_intermediate_size,
            p: c.ple_embed_dim,
            ple_k: c.ple_conv_kernel_size,
            ple_dil: c.ngram_size,
            vocab: c.vocab_size,
            eps: c.rms_norm_eps as f32,
            gate_sigmoid: c.output_gate_type.as_deref() == Some("sigmoid"),
        }
    }
}

impl Ws {
    fn new(d: &Dims, c: usize) -> Result<Self> {
        let f = 4;
        let b = 2;
        let nb = |n: usize| DeviceBuffer::new(n.max(1));
        Ok(Self {
            x: nb(c * d.hs * f)?,
            xn: nb(c * d.hs * b)?,
            hcd: nb(c * d.r * f)?,
            hca: nb(c * d.r * b)?,
            hcu: nb(c * d.hs * f)?,
            raw: nb(c * d.ns * f)?,
            mixed: nb(c * d.h * b)?,
            blk_b: nb(c * d.h * b)?,
            blk_f: nb(c * d.h * f)?,
            qkv: nb(c * d.conv_dim * f)?,
            convo: nb(c * d.conv_dim * f)?,
            z: nb(c * d.value_dim * f)?,
            a: nb(c * d.nv * f)?,
            b: nb(c * d.nv * f)?,
            core: nb(c * d.value_dim * f)?,
            normed: nb(c * d.value_dim * b)?,
            proj: nb(c * d.h * f)?,
            rlogits: nb(c * d.e * f)?,
            ids: nb(2 * c * d.k * 4)?,
            sh_g: nb(c * d.ish * f)?,
            sh_u: nb(c * d.ish * f)?,
            sh_h: nb(c * d.ish * b)?,
            sh_o: nb(c * d.h * f)?,
            sg: nb(c * f)?,
            pemb: nb(c * d.p * b)?,
            pkey: nb(c * d.hs * f)?,
            pkeyn: nb(c * d.hs * b)?,
            pval: nb(c * d.h * f)?,
            pqn: nb(c * d.hs * b)?,
            pgated: nb(c * d.hs * f)?,
            pgvn: nb(c * d.hs * f)?,
            pconv: nb(c * d.hs * f)?,
            men: nb(c * d.h * b)?,
            mhn: nb(c * d.hs * b)?,
            mfe: nb(c * d.h * f)?,
            mh_in: nb(c * d.hs * b)?,
            mtp_hid: nb(d.hs * b)?,
            emb: nb(c * d.h * b)?,
            logits: nb(LOGIT_ROWS * d.vocab * f)?,
            pin_emb: PinnedBuffer::new(2 * c * d.h * b)?,
            emb_ev: [Event::new()?, Event::new()?],
            dl_ev: Event::new()?,
            pin_ple: PinnedBuffer::new(c * d.p * b)?,
            pin_ple_small: PinnedBuffer::new(8 * d.p * b)?,
            ple_ev: Event::new()?,
            pin_ids: PinnedBuffer::new(2 * c * d.k * 4)?,
            pin_x: PinnedBuffer::new(c * d.h * b)?,
            dl: nb(8)?,
            pin_dl: PinnedBuffer::new(8)?,
            pin_logits: PinnedBuffer::new(LOGIT_ROWS * d.vocab * f)?,
            hid_out: Scratch::new(),
        })
    }
}

/// Everything except weights and per-sequence state (so they can be borrowed disjointly).
struct Engine {
    cfg: TextConfig,
    d: Dims,
    opts: ModelOptions,
    stream: Stream,
    ws: Ws,
    attn: Box<dyn FullAttention>,
    moe: Box<dyn MoeLayer>,
    ngram: Option<Arc<dyn NgramStore>>,
    lin_index: Vec<Option<usize>>,
    ple_index: Vec<Option<usize>>,
    n_lin: usize,
    n_ple: usize,
    /// routing of the last forward per MoE layer (debug / tests)
    pub last_routing: Vec<Routing>,
    /// ws.xn already holds the grouped RMSNorm of ws.x for the hyper-connection module about to run
    xn_ready: bool,
    /// recorded after the routing D2H (host waits on it, not on the whole stream)
    route_ev: Event,
    /// this forward reads the DeltaNet position from ws.dl (graph mode)
    dl_on: bool,
    /// the stream is being captured into a graph
    capturing: bool,
    /// (layer, t, keep, conv state address, xn_ready) -> (graph, shared expert already combined-ready flag)
    graphs: HashMap<(usize, usize, usize, usize, bool, bool), (crate::graph::GraphExec, bool)>,
    /// graph capture failed once: stay on plain launches
    graphs_broken: bool,
    /// round 6: the current full-attention layer runs the KV backend's graph path (prepared, finish pending)
    attn_graph: bool,
    /// round 6: GPU tail of the previous layer (CPU-miss wait, shared combine, inject) not enqueued yet; the next
    /// layer puts it at the start of its graph
    tail: Option<Tail>,
    /// this pass dispatches the routed experts on the device (`MoeLayer::device_dispatch`)
    dev_on: bool,
    /// rotary (t, h, w) positions of the rows of the current pass (used when `LayerCtx::rope_off` is set)
    rope: Vec<[i64; 3]>,
    /// prefill buffers (allocated on the first long prompt)
    pf: Option<prefill::PfBufs>,
    /// greedy mode: `logits()` computes the argmax of each row on the device (4 bytes per row to the host,
    /// into `argmax_out`) instead of copying the logits
    argmax_mode: bool,
    argmax_out: Vec<u32>,
    /// round 4: verify argmax read deferred until the MTP shadow pass is enqueued (rows pending in pin_argmax,
    /// complete when argmax_ev is)
    defer_argmax: bool,
    argmax_pending: usize,
    argmax_ev: Event,
    pin_argmax: PinnedBuffer,
    /// MTP drafts in argmax mode score only the first `draft_rows` lm_head rows (0 = full vocabulary)
    draft_rows: usize,
    /// pruned draft head with context tokens (`set_draft_vocab`): token ids scored by greedy drafts
    draft: Option<DraftVocab>,
    /// int4 copy of the FP8 lm_head (q nibbles, fp16 scales) used only by greedy MTP drafts (`set_draft_q4`)
    draft_q4: Option<(DeviceBuffer, DeviceBuffer)>,
    /// top-1 probability of the last int4 draft (when `want_draft_p`)
    want_draft_p: bool,
    last_draft_p: f32,
    /// inside `mtp_draft_argmax`
    drafting: bool,
    /// round 3 multi-sequence decode: sequences of the current batched step (empty = single-sequence pass)
    brows: Vec<BRow>,
    /// device BatchSeq descriptors of the current batched step + pinned staging
    bd: DeviceBuffer,
    pin_bd: PinnedBuffer,
    /// row-layout signature of the batched step (graph key) and whether its layers may be graph-replayed
    bsig: usize,
    bgraph: bool,
    /// n-gram rows of the batched step, one pending fetch per sequence (started before the layer loop)
    ple_pending: Vec<Box<dyn moe_api::Pending<moe_api::NgramRows>>>,
}

/// One sequence of a batched decode step (copied scalars; the layer code cannot borrow the SeqStates).
#[derive(Clone, Copy)]
struct BRow {
    attn_seq: SeqId,
    pos0: usize,
    t: usize,
    row0: usize,
    keep: usize,
    rope_delta: i64,
    ple_conv: DevPtr,
}

/// Maximum sequences (and rows) of one batched decode step (device expert dispatch and the GEMV kernels
/// handle up to 8 rows).
pub const MAX_BATCH_ROWS: usize = 8;

/// One sequence of `Qwen4Model::forward_batch`.
#[derive(Clone, Copy, Debug)]
pub struct BatchItem<'a> {
    pub seq: SeqId,
    pub tokens: &'a [u32],
}

/// What `forward_batch` returns per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchOutMode {
    /// device argmax of every row (4 bytes per row to the host)
    Argmax,
    /// f32 logits of every row
    Logits,
}

/// Result of `Qwen4Model::forward_batch`.
pub struct BatchOut {
    /// (first row, rows) of each item, in item order
    pub rows: Vec<(usize, usize)>,
    /// argmax per row (Argmax mode)
    pub argmax: Vec<u32>,
    /// logits [rows, vocab] (Logits mode)
    pub logits: Vec<f32>,
    /// pre-mixer hidden streams of every row, bf16 [rows, HS] (valid until the next forward)
    pub hidden: Hidden,
}

/// Draft vocabulary of the pruned MTP head: ids [0, base) plus every token id seen in a forward (prompt and
/// generated tokens), up to `cap` ids in total. Drafts read only these lm_head rows (gathered FP8 GEMV).
struct DraftVocab {
    ids: Vec<u32>,
    member: Vec<bool>,
    dev: DeviceBuffer,
    uploaded: usize,
    cap: usize,
}

pub struct Qwen4Model {
    w: Weights,
    e: Engine,
    seqs: HashMap<SeqId, SeqState>,
    next_seq: SeqId,
}

/// Where a decoder layer gets its state from.
/// Round 6: deferred end of a decode layer (see Engine::tail).
#[derive(Clone, Copy)]
struct Tail {
    layer: usize,
    t: usize,
    /// moe_back's result: the shared expert output still has to be combined by the inject
    combine_left: bool,
    /// the shared expert still has to be combined by moe_combine (neither done in the graph nor folded)
    combine_now: bool,
    norm: Option<DevPtr>,
}

impl Tail {
    fn sig(&self) -> usize {
        1 | (self.layer << 1) | ((self.combine_left as usize) << 12) | ((self.combine_now as usize) << 13) | ((self.norm.map_or(0, |p| p.0 as usize) & 0xffff_ffff) << 16)
    }
}

fn split_tail_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("MOE_SPLIT_SUBMIT").is_ok_and(|v| v == "0"))
}

struct LayerCtx {
    layer: usize,
    attn_seq: SeqId,
    pos0: usize,
    t: usize,
    keep: usize,
    /// rows' rotary positions are `Engine::rope[off..off + t]` (None: text positions = cache index)
    rope_off: Option<usize>,
}

#[path = "prefill.rs"]
mod prefill;

/// The shared expert in the routed-expert format (device dispatch folds it into the expert kernels), if its
/// weights are FP8 block (dense_fp8) and the fused decode path is on.
fn shared_dev(w: &MoeW, fused: bool) -> Option<SharedExpertDev> {
    let m = |l: &crate::gpu::DevLinear| l.scale.as_ref().map(|sc| Fp8MatDev { data: l.data.ptr(), scale_inv: sc.ptr(), rows: l.rows as u32, cols: l.cols as u32 });
    if !fused {
        return None;
    }
    // the gate row may be BF16 (scale_inv NULL)
    let g = &w.sh_expert_gate;
    let gate_w = Fp8MatDev { data: g.data.ptr(), scale_inv: g.scale.as_ref().map_or(DevPtr::NULL, |sc| sc.ptr()), rows: g.rows as u32, cols: g.cols as u32 };
    Some(SharedExpertDev { gate: m(&w.sh_gate)?, up: m(&w.sh_up)?, down: m(&w.sh_down)?, gate_w })
}

/// True when rotary positions equal the cache indices pos0.. (plain text).
fn text_positions(rope: &[[i64; 3]], pos0: usize) -> bool {
    rope.iter().enumerate().all(|(i, p)| p.iter().all(|&v| v == (pos0 + i) as i64))
}

impl Engine {
    fn note_draft_tokens(&mut self, toks: &[u32]) {
        if let Some(dv) = &mut self.draft {
            for &t in toks {
                let i = t as usize;
                if i < dv.member.len() && !dv.member[i] && dv.ids.len() < dv.cap {
                    dv.member[i] = true;
                    dv.ids.push(t);
                }
            }
        }
    }

    fn hc_pre(&mut self, hc: &HcW, x: DevPtr, t: usize) -> Result<()> {
        let xn_ready = std::mem::replace(&mut self.xn_ready, false);
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        if self.opts.fused && t <= 8 {
            if !xn_ready {
                gpu::group_norm_f32_to_bf16(x, t, d.ns, d.h, hc.norm.ptr(), d.eps, ws.xn.ptr(), s)?;
            }
            let mut segs = vec![gpu::Seg { w: hc.down.lin(), y: ws.hcd.ptr(), ldy: d.r, bf16_out: false }];
            if let Some(inj) = &hc.inject {
                segs.push(gpu::Seg { w: inj.lin(), y: ws.raw.ptr(), ldy: d.ns, bf16_out: false });
            }
            if gpu::gemv_multi(&segs, Some(ws.xn.ptr()), d.hs, t, gpu::Pro::None, s)?
                && gpu::hc_up_mix(&hc.up.lin(), ws.hcd.ptr(), d.r, d.r, ws.xn.ptr(), d.h, d.ns, t, ws.mixed.ptr(), d.h, s)?
            {
                return Ok(());
            }
            // unsupported shape: recompute everything below (xn is valid)
        } else if xn_ready {
            // xn valid; fall through recomputes it identically
        }
        gpu::group_norm_f32_to_bf16(x, t, d.ns, d.h, hc.norm.ptr(), d.eps, ws.xn.ptr(), s)?;
        gpu::linear(&hc.down.lin(), ws.xn.ptr(), d.hs, ws.hcd.ptr(), d.r, t, false, s)?;
        gpu::hc_act(ws.hcd.ptr(), d.r, d.r, d.ns, t, ws.hca.ptr(), s)?;
        gpu::linear(&hc.up.lin(), ws.hca.ptr(), d.r, ws.hcu.ptr(), d.hs, t, false, s)?;
        gpu::hc_mix(ws.hcu.ptr(), ws.xn.ptr(), d.h, d.ns, t, ws.mixed.ptr(), d.h, s)?;
        if let Some(inj) = &hc.inject {
            gpu::linear(&inj.lin(), ws.xn.ptr(), d.hs, ws.raw.ptr(), d.ns, t, false, s)?;
        }
        Ok(())
    }

    fn deltanet(&mut self, w: &DeltaW, li: usize, st: &SeqState, t: usize, l0: usize, keep: usize) -> Result<()> {
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        let x = ws.mixed.ptr();
        let fused = self.opts.fused
            && t <= 8
            && gpu::gemv_multi(
                &[
                    gpu::Seg { w: w.in_qkv.lin(), y: ws.qkv.ptr(), ldy: d.conv_dim, bf16_out: false },
                    gpu::Seg { w: w.in_z.lin(), y: ws.z.ptr(), ldy: d.value_dim, bf16_out: false },
                    gpu::Seg { w: w.in_b.lin(), y: ws.b.ptr(), ldy: d.nv, bf16_out: false },
                    gpu::Seg { w: w.in_a.lin(), y: ws.a.ptr(), ldy: d.nv, bf16_out: false },
                ],
                Some(x),
                d.h,
                t,
                gpu::Pro::None,
                s,
            )?;
        if !fused {
            gpu::linear(&w.in_qkv.lin(), x, d.h, ws.qkv.ptr(), d.conv_dim, t, false, s)?;
            gpu::linear(&w.in_z.lin(), x, d.h, ws.z.ptr(), d.value_dim, t, false, s)?;
            gpu::linear(&w.in_b.lin(), x, d.h, ws.b.ptr(), d.nv, t, false, s)?;
            gpu::linear(&w.in_a.lin(), x, d.h, ws.a.ptr(), d.nv, t, false, s)?;
        }
        let ring = self.opts.state_ring;
        let sl = (d.conv_k - 1) * d.conv_dim;
        let slot = d.nv * d.dk * d.dv;
        if !self.brows.is_empty() {
            // multi-sequence step: per-sequence rows / positions / state rings from the BatchSeq table
            let nb = self.brows.len();
            gpu::conv1d_batch(ws.qkv.ptr(), d.conv_dim, d.conv_dim, w.conv_w.ptr(), d.conv_k, 1, self.bd.ptr(), nb, li * ring * sl, ring, ws.convo.ptr(), d.conv_dim, true, true, s)?;
            let a = ScanArgs {
                x: ws.convo.ptr(),
                ldx: d.conv_dim,
                key_dim: d.key_dim,
                a: ws.a.ptr(),
                b: ws.b.ptr(),
                ldab: d.nv,
                a_log: w.a_log.ptr(),
                dt_bias: w.dt_bias.ptr(),
                state: DevPtr::NULL,
                ring,
                l: 0,
                keep: 1,
                zero_init: false,
                out: ws.core.ptr(),
                ldo: d.value_dim,
                t,
                nk: d.nk,
                nv: d.nv,
                dk: d.dk,
                dv: d.dv,
                dl: None,
            };
            gpu::deltanet_scan_batch(&a, self.bd.ptr(), nb, li * ring * slot, s)?;
        } else {
        let conv_base = st.dn_conv.as_ref().unwrap().ptr().offset(li * ring * sl * 4);
        gpu::conv1d(
            &ConvArgs {
                x: ws.qkv.ptr(),
                ldx: d.conv_dim,
                t,
                c: d.conv_dim,
                w: w.conv_w.ptr(),
                k: d.conv_k,
                dil: 1,
                state: conv_base,
                ring,
                l: l0,
                keep,
                zero_init: l0 == 0,
                out: ws.convo.ptr(),
                ldo: d.conv_dim,
                silu: true,
                round_in: true,
                dl: if self.dl_on { Some(ws.dl.ptr()) } else { None },
            },
            s,
        )?;
        let st_base = st.dn_state.as_ref().unwrap().ptr().offset(li * ring * slot * 4);
        gpu::deltanet_scan(
            &ScanArgs {
                x: ws.convo.ptr(),
                ldx: d.conv_dim,
                key_dim: d.key_dim,
                a: ws.a.ptr(),
                b: ws.b.ptr(),
                ldab: d.nv,
                a_log: w.a_log.ptr(),
                dt_bias: w.dt_bias.ptr(),
                state: st_base,
                ring,
                l: l0,
                keep,
                zero_init: l0 == 0,
                out: ws.core.ptr(),
                ldo: d.value_dim,
                t,
                nk: d.nk,
                nv: d.nv,
                dk: d.dk,
                dv: d.dv,
                dl: if self.dl_on { Some(ws.dl.ptr()) } else { None },
            },
            s,
        )?;
        }
        if self.opts.fused && t <= 8 {
            // gated norm once (warp per row, same arithmetic as the gemv_multi prologue), then a plain GEMV: the
            // prologue variant recomputed the T x value_dim norm in every one of its 256 blocks
            gpu::gated_norm_warp(ws.core.ptr(), ws.z.ptr(), t * d.nv, d.dv, w.norm.ptr(), d.eps, d.gate_sigmoid, ws.normed.ptr(), s)?;
            if gpu::gemv_multi(
                &[gpu::Seg { w: w.out_proj.lin(), y: ws.blk_b.ptr(), ldy: d.h, bf16_out: true }],
                Some(ws.normed.ptr()),
                d.value_dim,
                t,
                gpu::Pro::None,
                s,
            )? {
                return Ok(());
            }
        }
        gpu::gated_rmsnorm(ws.core.ptr(), ws.z.ptr(), t * d.nv, d.dv, w.norm.ptr(), d.eps, d.gate_sigmoid, ws.normed.ptr(), s)?;
        gpu::linear(&w.out_proj.lin(), ws.normed.ptr(), d.value_dim, ws.proj.ptr(), d.h, t, false, s)?;
        gpu::f32_to_bf16(ws.proj.ptr(), d.h, d.h, t, ws.blk_b.ptr(), d.h, s)?;
        Ok(())
    }

    /// Router + shared expert + routed experts. Returns true when the MoE combine was left to the caller
    /// (fused path: `hc_inject_norm` adds sigmoid(sg) * shared into the routed output).
    /// Router, routing (+ x) D2H, route_ev, shared expert. Only enqueues (graph-capturable).
    fn moe_front(&mut self, w: &MoeW, layer: usize, t: usize) -> Result<bool> {
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        let x = ws.mixed.ptr();
        let fused = self.opts.fused && t <= 8;
        // ids [t*k] i32 then weights [t*k] f32, one D2H
        let kb = t * d.k * 4;
        gpu::linear(&w.router.lin(), x, d.h, ws.rlogits.ptr(), d.e, t, false, s)?;
        gpu::router_topk(ws.rlogits.ptr(), d.e, t, d.e, d.k, true, self.opts.router_bf16, ws.ids.ptr(), ws.ids.ptr().offset(kb), s)?;
        if self.dev_on {
            // device-side dispatch: residency lookup + routed experts (+ the shared expert as one more task)
            let hid = Hidden { ptr: x, n_tokens: t, dim: d.h };
            let sh = shared_dev(w, fused);
            self.moe.device_dispatch(layer, &hid, ws.ids.ptr(), d.k, sh.as_ref(), ws.blk_f.ptr(), s)?;
            if sh.is_some() {
                return Ok(false);
            }
        } else {
            // zero-copy kernel writes into pinned memory (no kernel <-> memcpy switches on the stream)
            gpu::copy_raw(ws.pin_ids.as_ptr(), ws.ids.ptr().as_ptr::<u8>(), 2 * kb, s)?;
            let host_x = t <= 8;
            if host_x {
                gpu::copy_raw(ws.pin_x.as_ptr(), x.as_ptr::<u8>(), t * d.h * 2, s)?;
            }
            crate::graph::record(&self.route_ev, s, self.capturing)?;
        }
        // shared expert while the routing copy is in flight / the host handles the routing
        let mut shared_done = false;
        if fused {
            shared_done = gpu::gemv_multi(
                &[
                    gpu::Seg { w: w.sh_gate.lin(), y: ws.sh_g.ptr(), ldy: d.ish, bf16_out: false },
                    gpu::Seg { w: w.sh_up.lin(), y: ws.sh_u.ptr(), ldy: d.ish, bf16_out: false },
                    gpu::Seg { w: w.sh_expert_gate.lin(), y: ws.sg.ptr(), ldy: 1, bf16_out: false },
                ],
                Some(x),
                d.h,
                t,
                gpu::Pro::None,
                s,
            )? && gpu::gemv_multi(
                &[gpu::Seg { w: w.sh_down.lin(), y: ws.sh_o.ptr(), ldy: d.h, bf16_out: false }],
                None,
                0,
                t,
                gpu::Pro::SiluMul { g: ws.sh_g.ptr(), u: ws.sh_u.ptr(), ld: d.ish },
                s,
            )?;
        }
        if !shared_done {
            gpu::linear(&w.sh_gate.lin(), x, d.h, ws.sh_g.ptr(), d.ish, t, false, s)?;
            gpu::linear(&w.sh_up.lin(), x, d.h, ws.sh_u.ptr(), d.ish, t, false, s)?;
            gpu::silu_mul(ws.sh_g.ptr(), d.ish, ws.sh_u.ptr(), d.ish, d.ish, t, ws.sh_h.ptr(), d.ish, s)?;
            gpu::linear(&w.sh_down.lin(), ws.sh_h.ptr(), d.ish, ws.sh_o.ptr(), d.h, t, false, s)?;
            gpu::linear(&w.sh_expert_gate.lin(), x, d.h, ws.sg.ptr(), 1, t, false, s)?;
        }
        Ok(shared_done)
    }

    /// Host part of the MoE block: wait for the routing, run the routed experts (GPU-resident + CPU misses).
    fn moe_back(&mut self, layer: usize, t: usize, shared_done: bool, shared_folded: bool) -> Result<bool> {
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        let x = ws.mixed.ptr();
        let kb = t * d.k * 4;
        let host_x = t <= 8;
        if self.dev_on {
            let hid = Hidden { ptr: x, n_tokens: t, dim: d.h };
            self.moe.device_submit(layer, &hid, ws.blk_f.ptr(), s)?;
            if !shared_done && !shared_folded {
                gpu::moe_combine(ws.blk_f.ptr(), ws.sh_o.ptr(), d.h, ws.sg.ptr(), 1, d.h, t, s)?;
            }
            return Ok(shared_done);
        }
        self.route_ev.synchronize()?;
        let ids: &[i32] = bytemuck::cast_slice(&ws.pin_ids.as_slice()[..kb]);
        let wts: &[f32] = bytemuck::cast_slice(&ws.pin_ids.as_slice()[kb..2 * kb]);
        let routing = Routing { n_tokens: t, top_k: d.k, ids: ids.iter().map(|&i| i as u16).collect(), weights: wts.to_vec() };
        let hid = Hidden { ptr: x, n_tokens: t, dim: d.h };
        let xh: Option<&[u16]> = if host_x { Some(bytemuck::cast_slice(&ws.pin_x.as_slice()[..t * d.h * 2])) } else { None };
        self.moe.forward_host(layer, &hid, xh, &routing, ws.blk_f.ptr(), s)?;
        if !shared_done {
            gpu::moe_combine(ws.blk_f.ptr(), ws.sh_o.ptr(), d.h, ws.sg.ptr(), 1, d.h, t, s)?;
        }
        if self.last_routing.len() <= layer {
            self.last_routing.resize(layer + 1, Routing::default());
        }
        self.last_routing[layer] = routing;
        Ok(shared_done)
    }

    fn ple(&mut self, w: &PleW, pi: usize, st: &SeqState, x: DevPtr, t: usize, l0: usize, keep: usize) -> Result<()> {
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        let ng = self.ngram.as_ref().ok_or_else(|| anyhow!("model has a PLE layer but no NgramStore"))?;
        if ng.embed_dim() != d.p {
            bail!("NgramStore embed_dim {} != ple_embed_dim {}", ng.embed_dim(), d.p);
        }
        let rows = ng.fetch(&st.tokens, l0, t).wait()?;
        if rows.n_tokens != t || rows.data.len() != t * d.p {
            bail!("NgramStore returned {} rows / {} values for {t} tokens", rows.n_tokens, rows.data.len());
        }
        let bytes: &[u8] = bytemuck::cast_slice(&rows.data);
        if bytes.len() <= ws.pin_ple_small.len() {
            // decode: no stream drain; only the previous small copy must have consumed the pinned rows
            ws.ple_ev.synchronize()?; // never-recorded events complete immediately
            let pin = unsafe { std::slice::from_raw_parts_mut(ws.pin_ple_small.as_ptr(), bytes.len()) };
            pin.copy_from_slice(bytes);
            gpu::copy_raw(ws.pemb.ptr().as_mut_ptr::<u8>(), ws.pin_ple_small.as_ptr(), bytes.len(), s)?;
            ws.ple_ev.record(s)?;
        } else {
            // the pinned buffer may still feed a previous copy
            s.synchronize()?;
            let pin = unsafe { std::slice::from_raw_parts_mut(ws.pin_ple.as_ptr(), bytes.len()) };
            pin.copy_from_slice(bytes);
            memcpy_h2d(ws.pemb.ptr(), ws.pin_ple.as_ptr(), bytes.len(), s)?;
        }
        gpu::linear(&w.key_proj.lin(), ws.pemb.ptr(), d.p, ws.pkey.ptr(), d.hs, t, false, s)?;
        gpu::group_norm_f32_to_bf16(ws.pkey.ptr(), t, d.ns, d.h, w.norm_key.ptr(), d.eps, ws.pkeyn.ptr(), s)?;
        gpu::linear(&w.value_proj.lin(), ws.pemb.ptr(), d.p, ws.pval.ptr(), d.h, t, false, s)?;
        gpu::group_norm_f32_to_bf16(x, t, d.ns, d.h, w.norm_query.ptr(), d.eps, ws.pqn.ptr(), s)?;
        gpu::ple_gate(ws.pkeyn.ptr(), ws.pqn.ptr(), ws.pval.ptr(), d.h, d.h, d.ns, t, ws.pgated.ptr(), s)?;
        gpu::rmsnorm(
            &NormArgs {
                in_f: Some(ws.pgated.ptr()),
                in_b: None,
                in_stride: d.h,
                nrows: t * d.ns,
                d: d.h,
                w: Some(w.norm_conv.ptr()),
                wgroups: d.ns,
                add_one: true,
                eps: d.eps,
                out_f: Some(ws.pgvn.ptr()),
                out_stride_f: d.h,
                out_b: None,
                out_stride_b: 0,
            },
            s,
        )?;
        let ring = self.opts.state_ring;
        let sl = (d.ple_k - 1) * d.ple_dil * d.hs;
        let base = st.ple_conv.as_ref().unwrap().ptr().offset(pi * ring * sl * 4);
        gpu::conv1d(
            &ConvArgs {
                x: ws.pgvn.ptr(),
                ldx: d.hs,
                t,
                c: d.hs,
                w: w.conv_w.ptr(),
                k: d.ple_k,
                dil: d.ple_dil,
                state: base,
                ring,
                l: l0,
                keep,
                zero_init: l0 == 0,
                out: ws.pconv.ptr(),
                ldo: d.hs,
                silu: true,
                round_in: true,
                dl: None,
            },
            s,
        )?;
        gpu::add2(x, ws.pgated.ptr(), Some(ws.pconv.ptr()), t * d.hs, s)?;
        Ok(())
    }

    /// PLE over the rows of a multi-sequence step: n-gram rows per sequence (fetches started before the layer
    /// loop), projections / norms / gate over all rows, the dilated conv per sequence (own state ring).
    fn ple_batch(&mut self, w: &PleW, pi: usize, x: DevPtr, t: usize) -> Result<()> {
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        let pend = std::mem::take(&mut self.ple_pending);
        if pend.len() != self.brows.len() {
            bail!("ple_batch: {} n-gram fetches for {} sequences", pend.len(), self.brows.len());
        }
        let rb = d.p * 2;
        if t * rb > ws.pin_ple_small.len() {
            bail!("ple_batch: {t} rows do not fit the pinned PLE buffer");
        }
        ws.ple_ev.synchronize()?;
        let pin = unsafe { std::slice::from_raw_parts_mut(ws.pin_ple_small.as_ptr(), t * rb) };
        for (p, b) in pend.into_iter().zip(self.brows.iter()) {
            let rows = p.wait()?;
            if rows.n_tokens != b.t || rows.data.len() != b.t * d.p {
                bail!("NgramStore returned {} rows / {} values for {} tokens", rows.n_tokens, rows.data.len(), b.t);
            }
            let bytes: &[u8] = bytemuck::cast_slice(&rows.data);
            pin[b.row0 * rb..(b.row0 + b.t) * rb].copy_from_slice(bytes);
        }
        gpu::copy_raw(ws.pemb.ptr().as_mut_ptr::<u8>(), ws.pin_ple_small.as_ptr(), t * rb, s)?;
        ws.ple_ev.record(s)?;
        gpu::linear(&w.key_proj.lin(), ws.pemb.ptr(), d.p, ws.pkey.ptr(), d.hs, t, false, s)?;
        gpu::group_norm_f32_to_bf16(ws.pkey.ptr(), t, d.ns, d.h, w.norm_key.ptr(), d.eps, ws.pkeyn.ptr(), s)?;
        gpu::linear(&w.value_proj.lin(), ws.pemb.ptr(), d.p, ws.pval.ptr(), d.h, t, false, s)?;
        gpu::group_norm_f32_to_bf16(x, t, d.ns, d.h, w.norm_query.ptr(), d.eps, ws.pqn.ptr(), s)?;
        gpu::ple_gate(ws.pkeyn.ptr(), ws.pqn.ptr(), ws.pval.ptr(), d.h, d.h, d.ns, t, ws.pgated.ptr(), s)?;
        gpu::rmsnorm(
            &NormArgs {
                in_f: Some(ws.pgated.ptr()),
                in_b: None,
                in_stride: d.h,
                nrows: t * d.ns,
                d: d.h,
                w: Some(w.norm_conv.ptr()),
                wgroups: d.ns,
                add_one: true,
                eps: d.eps,
                out_f: Some(ws.pgvn.ptr()),
                out_stride_f: d.h,
                out_b: None,
                out_stride_b: 0,
            },
            s,
        )?;
        let ring = self.opts.state_ring;
        let sl = (d.ple_k - 1) * d.ple_dil * d.hs;
        for b in &self.brows {
            gpu::conv1d(
                &ConvArgs {
                    x: ws.pgvn.ptr().offset(b.row0 * d.hs * 4),
                    ldx: d.hs,
                    t: b.t,
                    c: d.hs,
                    w: w.conv_w.ptr(),
                    k: d.ple_k,
                    dil: d.ple_dil,
                    state: b.ple_conv.offset(pi * ring * sl * 4),
                    ring,
                    l: b.pos0,
                    keep: b.keep,
                    zero_init: b.pos0 == 0,
                    out: ws.pconv.ptr().offset(b.row0 * d.hs * 4),
                    ldo: d.hs,
                    silu: true,
                    round_in: true,
                    dl: None,
                },
                s,
            )?;
        }
        gpu::add2(x, ws.pgated.ptr(), Some(ws.pconv.ptr()), t * d.hs, s)?;
        Ok(())
    }

    /// One decoder layer over X = ws.x ([t, HS] f32). `next_norm`: hc_norm weight of the hyper-connection module
    /// that consumes X next (fused into the final inject; None when something else, e.g. PLE, reads X first).
    fn layer(&mut self, lw: &LayerW, st: &SeqState, c: &LayerCtx, next_norm: Option<DevPtr>) -> Result<()> {
        let r = self.layer_inner(lw, st, c, next_norm);
        if c.t <= 8 && wddm_flush_on() {
            self.stream.flush();
        }
        r
    }

    fn layer_inner(&mut self, lw: &LayerW, st: &SeqState, c: &LayerCtx, next_norm: Option<DevPtr>) -> Result<()> {
        let (t, l0) = (c.t, c.pos0);
        let mut tail = self.tail.take();
        if tail.is_some() && lw.ple.is_some() {
            self.emit_tail(tail.take().unwrap())?;
        }
        if let Some(p) = &lw.ple {
            let pi = self.ple_index[c.layer].ok_or_else(|| anyhow!("ple index"))?;
            let x = self.ws.x.ptr();
            if self.brows.is_empty() {
                self.ple(p, pi, st, x, t, l0, c.keep)?;
            } else {
                self.ple_batch(p, pi, x, t)?;
            }
        }
        let graph_base = self.opts.graphs
            && !self.graphs_broken
            && (if self.brows.is_empty() { self.dl_on } else { self.bgraph })
            && self.opts.fused
            && t <= 8
            && lw.ple.is_none();
        // round 6: full-attention layers of a solo decode step replay a graph too when the KV backend can
        // enqueue the step's kernels without host work (its host part runs here, outside the graph)
        let attn_key = if graph_base && self.brows.is_empty() && c.rope_off.is_none() && matches!(lw.mixer, Mixer::Full) {
            self.attn.graph_prepare(c.attn_seq, c.layer, l0, t, &self.stream)?
        } else {
            None
        };
        let graph_ok = graph_base && (matches!(lw.mixer, Mixer::Linear(_)) || attn_key.is_some());
        if !graph_ok {
            if let Some(tl) = tail.take() {
                self.emit_tail(tl)?;
            }
        } else if let Some(tl) = &tail {
            // the state the graph's own part starts from (the tail's inject decides it)
            self.xn_ready = tl.norm.is_some();
        }
        let tsig = tail.map_or(0, |tl| tl.sig());
        self.attn_graph = attn_key.is_some();
        let shared_done = if graph_ok {
            // batched steps: the per-sequence state pointers / positions live in the BatchSeq table, so the
            // graph depends only on the row layout (bsig); usize::MAX marks the batched variant
            let key = if let Some(ak) = attn_key {
                (c.layer, t, c.keep ^ (tsig << 8), ak as usize, self.xn_ready, self.dev_on)
            } else if self.brows.is_empty() {
                (
                    c.layer,
                    t,
                    c.keep ^ (tsig << 8),
                    // the graph bakes in both state rings of the sequence: key on both addresses (a freed and
                    // re-created sequence can get the same conv ring back but a different DeltaNet state ring)
                    graph_seq_key(st),
                    self.xn_ready,
                    self.dev_on,
                )
            } else {
                (c.layer, t, self.bsig, usize::MAX, self.xn_ready, self.dev_on)
            };
            if let Some((g, sd)) = self.graphs.get(&key) {
                g.launch(&self.stream)?;
                self.xn_ready = false;
                *sd
            } else {
                let xn0 = self.xn_ready;
                crate::graph::begin(&self.stream)?;
                self.capturing = true;
                let r = match tail {
                    Some(tl) => self.emit_tail(tl).and_then(|_| self.layer_front(lw, st, c)),
                    None => self.layer_front(lw, st, c),
                };
                self.capturing = false;
                let ex = crate::graph::end(&self.stream, r.is_ok())?;
                match (ex, r) {
                    (Some(g), Ok(sd)) => {
                        g.launch(&self.stream)?;
                        if attn_key.is_some() {
                            // an older position bucket / buffer set of this layer is not replayed again
                            self.graphs.retain(|k, _| !(k.0 == key.0 && k.1 == key.1 && k.3 != key.3));
                        }
                        self.graphs.insert(key, (g, sd));
                        sd
                    }
                    _ => {
                        self.graphs_broken = true;
                        self.xn_ready = xn0;
                        if let Some(tl) = tail {
                            self.emit_tail(tl)?;
                        }
                        self.layer_front(lw, st, c)?
                    }
                }
            }
        } else {
            self.layer_front(lw, st, c)?
        };
        if self.attn_graph {
            self.attn_graph = false;
            self.attn.graph_finish(c.attn_seq, c.layer, &self.stream)?;
        }
        let folded = self.dev_on && shared_dev(&lw.moe, self.opts.fused && t <= 8).is_some();
        if self.dev_on && self.opts.fused && t <= 8 && self.brows.is_empty() && split_tail_on() && self.opts.graphs && !self.graphs_broken {
            let hid = Hidden { ptr: self.ws.mixed.ptr(), n_tokens: t, dim: self.d.h };
            if self.moe.device_submit_host(c.layer, &hid)? {
                self.tail = Some(Tail { layer: c.layer, t, combine_left: shared_done, combine_now: !shared_done && !folded, norm: next_norm });
                return Ok(());
            }
        }
        let combine_left = self.moe_back(c.layer, t, shared_done, folded)?;
        let d = &self.d;
        let fused = self.opts.fused && t <= 8;
        if fused {
            let a = gpu::InjectArgs {
                x: self.ws.x.ptr(),
                y_f: Some(self.ws.blk_f.ptr()),
                y_b: None,
                ldy: d.h,
                shared: if combine_left { Some((self.ws.sh_o.ptr(), d.h, self.ws.sg.ptr(), 1)) } else { None },
                raw: self.ws.raw.ptr(),
                ldr: d.ns,
                h: d.h,
                ns: d.ns,
                t,
                norm: next_norm.map(|w| (w, d.eps, self.ws.xn.ptr())),
            };
            gpu::hc_inject_norm(&a, &self.stream)?;
            self.xn_ready = next_norm.is_some();
        } else {
            gpu::hc_inject(self.ws.x.ptr(), Some(self.ws.blk_f.ptr()), None, d.h, self.ws.raw.ptr(), d.ns, d.h, d.ns, t, &self.stream)?;
        }
        Ok(())
    }

    /// Round 6: enqueue a deferred layer end (graph-capturable): CPU-miss wait + add, shared combine, inject.
    fn emit_tail(&mut self, tl: Tail) -> Result<()> {
        let d = &self.d;
        let s = &self.stream;
        let hid = Hidden { ptr: self.ws.mixed.ptr(), n_tokens: tl.t, dim: d.h };
        self.moe.device_submit_wait(tl.layer, &hid, self.ws.blk_f.ptr(), s)?;
        if tl.combine_now {
            gpu::moe_combine(self.ws.blk_f.ptr(), self.ws.sh_o.ptr(), d.h, self.ws.sg.ptr(), 1, d.h, tl.t, s)?;
        }
        let a = gpu::InjectArgs {
            x: self.ws.x.ptr(),
            y_f: Some(self.ws.blk_f.ptr()),
            y_b: None,
            ldy: d.h,
            shared: if tl.combine_left { Some((self.ws.sh_o.ptr(), d.h, self.ws.sg.ptr(), 1)) } else { None },
            raw: self.ws.raw.ptr(),
            ldr: d.ns,
            h: d.h,
            ns: d.ns,
            t: tl.t,
            norm: tl.norm.map(|w| (w, d.eps, self.ws.xn.ptr())),
        };
        gpu::hc_inject_norm(&a, s)?;
        self.xn_ready = tl.norm.is_some();
        Ok(())
    }

    /// Enqueue a pending deferred layer end (before anything else reads X / XN).
    fn flush_tail(&mut self) -> Result<()> {
        if let Some(tl) = self.tail.take() {
            self.emit_tail(tl)?;
        }
        Ok(())
    }

    /// Layer part from the attention hyper-connection to the MoE routing D2H + shared expert (enqueue only).
    fn layer_front(&mut self, lw: &LayerW, st: &SeqState, c: &LayerCtx) -> Result<bool> {
        let (t, l0) = (c.t, c.pos0);
        self.hc_pre(&lw.attn_hc, self.ws.x.ptr(), t)?;
        match &lw.mixer {
            Mixer::Linear(dw) => {
                let li = self.lin_index[c.layer].ok_or_else(|| anyhow!("lin index"))?;
                self.deltanet(dw, li, st, t, l0, c.keep)?;
            }
            Mixer::Full if !self.brows.is_empty() => {
                // multi-sequence step: each sequence attends over its own KV (rows row0..row0+t)
                let h = self.d.h;
                let hids: Vec<Hidden> = self.brows.iter().map(|b| Hidden { ptr: self.ws.mixed.ptr().offset(b.row0 * h * 2), n_tokens: b.t, dim: h }).collect();
                let mut multi = Vec::with_capacity(self.brows.len());
                for (i, b) in self.brows.iter().enumerate() {
                    let out = self.ws.blk_b.ptr().offset(b.row0 * h * 2);
                    if b.rope_delta != 0 {
                        let rp: Vec<[i64; 3]> = (0..b.t).map(|j| [(b.pos0 + j) as i64 + b.rope_delta; 3]).collect();
                        self.attn.forward_mrope(b.attn_seq, c.layer, &hids[i], b.pos0, &rp, out, &self.stream)?;
                    } else {
                        multi.push(moe_api::AttnItem { seq: b.attn_seq, x: &hids[i], pos0: b.pos0, out });
                    }
                }
                // all sequences of this layer in one call: the KV backend selects for every sequence first and
                // synchronizes at most once (instead of once per sequence) when blocks must come from NVMe
                if !multi.is_empty() {
                    self.attn.forward_multi(c.layer, &multi, &self.stream)?;
                }
            }
            Mixer::Full if self.attn_graph => {
                let hid = Hidden { ptr: self.ws.mixed.ptr(), n_tokens: t, dim: self.d.h };
                self.attn.graph_enqueue(c.attn_seq, c.layer, &hid, l0, self.ws.blk_b.ptr(), &self.stream)?;
            }
            Mixer::Full => {
                let hid = Hidden { ptr: self.ws.mixed.ptr(), n_tokens: t, dim: self.d.h };
                match c.rope_off {
                    Some(o) => self.attn.forward_mrope(c.attn_seq, c.layer, &hid, l0, &self.rope[o..o + t], self.ws.blk_b.ptr(), &self.stream)?,
                    None => self.attn.forward(c.attn_seq, c.layer, &hid, l0, self.ws.blk_b.ptr(), &self.stream)?,
                }
            }
        }
        let d = &self.d;
        let fused = self.opts.fused && t <= 8;
        if fused {
            let a = gpu::InjectArgs {
                x: self.ws.x.ptr(),
                y_f: None,
                y_b: Some(self.ws.blk_b.ptr()),
                ldy: d.h,
                shared: None,
                raw: self.ws.raw.ptr(),
                ldr: d.ns,
                h: d.h,
                ns: d.ns,
                t,
                norm: Some((lw.mlp_hc.norm.ptr(), d.eps, self.ws.xn.ptr())),
            };
            gpu::hc_inject_norm(&a, &self.stream)?;
            self.xn_ready = true;
        } else {
            gpu::hc_inject(self.ws.x.ptr(), None, Some(self.ws.blk_b.ptr()), d.h, self.ws.raw.ptr(), d.ns, d.h, d.ns, t, &self.stream)?;
        }
        self.hc_pre(&lw.mlp_hc, self.ws.x.ptr(), t)?;
        self.moe_front(&lw.moe, c.layer, t)
    }

    /// Upload embeddings of `toks` into ws.emb (bf16 [t, H]). `region` selects the pinned half.
    fn embed(&mut self, w: &Weights, toks: &[u32], region: usize) -> Result<()> {
        let h = self.d.h;
        let n = toks.len() * h * 2;
        let off = region * (self.ws.pin_emb.len() / 2);
        let s = &self.stream;
        // only the previous copy out of this pinned half must be done (a full stream drain here stalled the GPU
        // mid-step, e.g. before the MTP shadow pass); MOE_EMBED_SYNC=1 restores the drain
        static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FULL.get_or_init(|| std::env::var("MOE_EMBED_SYNC").is_ok_and(|v| v == "1")) {
            s.synchronize()?;
        } else {
            self.ws.emb_ev[region].synchronize()?;
        }
        let pin = unsafe { std::slice::from_raw_parts_mut(self.ws.pin_emb.as_ptr().add(off), n) };
        for (i, &tk) in toks.iter().enumerate() {
            if tk as usize >= self.d.vocab {
                bail!("token id {tk} >= vocab {}", self.d.vocab);
            }
            pin[i * h * 2..(i + 1) * h * 2].copy_from_slice(w.embed_row(tk, h));
        }
        if n <= 64 * 1024 && small_copy_kernel() {
            // decode: a copy kernel reads the pinned rows (an H2D memcpy queues on the copy engine behind the
            // expert cache's prefetch copies)
            gpu::copy_raw(self.ws.emb.ptr().as_mut_ptr::<u8>(), unsafe { self.ws.pin_emb.as_ptr().add(off) }, n, s)?;
        } else {
            memcpy_h2d(self.ws.emb.ptr(), unsafe { self.ws.pin_emb.as_ptr().add(off) }, n, s)?;
        }
        self.ws.emb_ev[region].record(s)?;
        Ok(())
    }

    /// logits for `rows` (row indices into ws.mixed) -> host (argmax mode: the argmax of each row ->
    /// `argmax_out`, logits stay on the device)
    fn logits(&mut self, w: &Weights, rows: std::ops::Range<usize>, out: &mut Vec<f32>) -> Result<()> {
        self.logits_n(w, rows, out, 0)
    }

    /// `logits` over the first `vrows` vocabulary rows only (0 = all; argmax mode only, multiple of 128)
    fn logits_n(&mut self, w: &Weights, rows: std::ops::Range<usize>, out: &mut Vec<f32>, vrows: usize) -> Result<()> {
        let v = self.d.vocab;
        let h = self.d.h;
        let s = &self.stream;
        let mut r = rows.start;
        if self.argmax_mode && self.drafting && self.draft_q4.is_some() {
            // int4 draft head: approximate argmax over the full vocabulary (verification stays exact FP8)
            // (optionally over the pruned draft vocabulary / the first `vrows` rows)
            let (q, sc) = self.draft_q4.as_ref().unwrap();
            if let Some(dv) = self.draft.as_mut()
                && vrows > 0
            {
                if dv.uploaded < dv.ids.len() {
                    let a = dv.uploaded;
                    memcpy_h2d(dv.dev.ptr().offset(a * 4), dv.ids[a..].as_ptr() as *const u8, (dv.ids.len() - a) * 4, s)?;
                    dv.uploaded = dv.ids.len();
                }
                let n = dv.ids.len();
                for rr in rows.clone() {
                    gpu::gemv_q4_rows(q.ptr(), sc.ptr(), dv.dev.ptr(), n, h, self.ws.mixed.ptr().offset(rr * h * 2), self.ws.logits.ptr(), s)?;
                    gpu::argmax_rows(self.ws.logits.ptr(), n, n, 1, self.pin_argmax.as_ptr() as *mut i32, s)?;
                    s.synchronize()?;
                    let i = unsafe { *(self.pin_argmax.as_ptr() as *const i32) } as usize;
                    self.argmax_out.push(dv.ids[i.min(n - 1)]);
                }
                return Ok(());
            }
            let vn = if vrows > 0 && vrows < v { vrows } else { v };
            for rr in rows.clone() {
                gpu::gemv_q4(q.ptr(), sc.ptr(), vn, h, self.ws.mixed.ptr().offset(rr * h * 2), self.ws.logits.ptr(), s)?;
                gpu::argmax_rows(self.ws.logits.ptr(), vn, vn, 1, self.pin_argmax.as_ptr() as *mut i32, s)?;
                if self.want_draft_p {
                    gpu::maxprob(self.ws.logits.ptr(), vn, unsafe { (self.pin_argmax.as_ptr() as *mut f32).add(4) }, s)?;
                }
                s.synchronize()?;
                let i = unsafe { *(self.pin_argmax.as_ptr() as *const i32) } as u32;
                if self.want_draft_p {
                    self.last_draft_p = unsafe { *(self.pin_argmax.as_ptr() as *const f32).add(4) };
                }
                self.argmax_out.push(i);
            }
            return Ok(());
        }
        if self.argmax_mode && vrows > 0 && self.draft.is_some() && w.lm_head.is_fp8() {
            // pruned draft head: gathered rows, argmax over the subset, mapped back to token ids
            let dv = self.draft.as_mut().unwrap();
            if dv.uploaded < dv.ids.len() {
                let a = dv.uploaded;
                memcpy_h2d(dv.dev.ptr().offset(a * 4), dv.ids[a..].as_ptr() as *const u8, (dv.ids.len() - a) * 4, s)?;
                dv.uploaded = dv.ids.len();
            }
            let n = dv.ids.len();
            for rr in rows.clone() {
                gpu::gemv_rows_fp8(&w.lm_head.lin(), dv.dev.ptr(), n, self.ws.mixed.ptr().offset(rr * h * 2), self.ws.logits.ptr(), s)?;
                gpu::argmax_rows(self.ws.logits.ptr(), n, n, 1, self.pin_argmax.as_ptr() as *mut i32, s)?;
                s.synchronize()?;
                let i = unsafe { *(self.pin_argmax.as_ptr() as *const i32) } as usize;
                self.argmax_out.push(dv.ids[i.min(n - 1)]);
            }
            return Ok(());
        }
        if self.argmax_mode {
            let mut lw = w.lm_head.lin();
            if vrows > 0 && vrows < v {
                lw.rows = vrows as i32;
            }
            let vn = lw.rows as usize;
            if self.defer_argmax && rows.len() <= LOGIT_ROWS {
                let n = rows.len();
                gpu::linear(&lw, self.ws.mixed.ptr().offset(r * h * 2), h, self.ws.logits.ptr(), v, n, false, s)?;
                gpu::argmax_rows(self.ws.logits.ptr(), vn, v, n, self.pin_argmax.as_ptr() as *mut i32, s)?;
                self.argmax_ev.record(s)?;
                self.argmax_pending = n;
                return Ok(());
            }
            while r < rows.end {
                let n = (rows.end - r).min(LOGIT_ROWS);
                gpu::linear(&lw, self.ws.mixed.ptr().offset(r * h * 2), h, self.ws.logits.ptr(), v, n, false, s)?;
                gpu::argmax_rows(self.ws.logits.ptr(), vn, v, n, self.pin_argmax.as_ptr() as *mut i32, s)?;
                s.synchronize()?;
                let a = unsafe { std::slice::from_raw_parts(self.pin_argmax.as_ptr() as *const i32, n) };
                self.argmax_out.extend(a.iter().map(|&x| x as u32));
                r += n;
            }
            return Ok(());
        }
        while r < rows.end {
            let n = (rows.end - r).min(LOGIT_ROWS);
            gpu::linear(&w.lm_head.lin(), self.ws.mixed.ptr().offset(r * h * 2), h, self.ws.logits.ptr(), v, n, false, s)?;
            memcpy_d2h(self.ws.pin_logits.as_ptr(), self.ws.logits.ptr(), n * v * 4, s)?;
            s.synchronize()?;
            out.extend_from_slice(bytemuck::cast_slice(&self.ws.pin_logits.as_slice()[..n * v * 4]));
            r += n;
        }
        Ok(())
    }

    /// Final hyper-connection mix of ws.x into ws.mixed.
    fn final_mix(&mut self, hc: &HcW, t: usize) -> Result<()> {
        self.hc_pre(hc, self.ws.x.ptr(), t)
    }

    /// MTP block over `t` rows: hidden rows (bf16 [t, HS] at ws.mh_in), tokens, positions pos0..
    /// Leaves the mixed output in ws.mixed.
    fn mtp_rows(&mut self, w: &Weights, st: &SeqState, toks: &[u32], pos0: usize, rope: Option<Vec<[i64; 3]>>) -> Result<()> {
        let m = w.mtp.as_ref().ok_or_else(|| anyhow!("checkpoint has no MTP weights"))?;
        let t = toks.len();
        self.mtp_input(w, toks)?;
        let ctx = self.mtp_ctx(st, pos0, t, rope);
        self.xn_ready = false;
        self.layer(&m.layer, st, &ctx, Some(m.mixer.norm.ptr()))?;
        self.flush_tail()?;
        self.final_mix(&m.mixer, t)?;
        Ok(())
    }

    fn mtp_ctx(&mut self, st: &SeqState, pos0: usize, t: usize, rope: Option<Vec<[i64; 3]>>) -> LayerCtx {
        let rope_off = match rope {
            Some(r) if !text_positions(&r, pos0) => {
                self.rope = r;
                Some(0)
            }
            _ => None,
        };
        LayerCtx { layer: self.cfg.num_hidden_layers, attn_seq: st.mtp_seq.unwrap(), pos0, t, keep: 1, rope_off }
    }

    /// MTP shadow pass: only the part of the MTP layer that writes the MTP attention KV (pre-fc norms, fc,
    /// attention hyper-connection, attention). The rest (inject, MoE, mixer, lm_head) does not influence anything
    /// that is kept, so it is skipped (exact).
    fn mtp_shadow(&mut self, w: &Weights, st: &SeqState, toks: &[u32], pos0: usize, rope: Option<Vec<[i64; 3]>>) -> Result<()> {
        let m = w.mtp.as_ref().ok_or_else(|| anyhow!("checkpoint has no MTP weights"))?;
        let t = toks.len();
        self.mtp_input(w, toks)?;
        let c = self.mtp_ctx(st, pos0, t, rope);
        self.xn_ready = false;
        self.hc_pre(&m.layer.attn_hc, self.ws.x.ptr(), t)?;
        let hid = Hidden { ptr: self.ws.mixed.ptr(), n_tokens: t, dim: self.d.h };
        let r = match c.rope_off {
            Some(o) => self.attn.forward_mrope(c.attn_seq, c.layer, &hid, pos0, &self.rope[o..o + t], self.ws.blk_b.ptr(), &self.stream),
            None => self.attn.forward(c.attn_seq, c.layer, &hid, pos0, self.ws.blk_b.ptr(), &self.stream),
        };
        if t <= 8 && wddm_flush_on() {
            self.stream.flush();
        }
        r
    }

    /// MTP input streams X = fc_hidden(norm_h(h)) + fc_embedding(norm_e(embed(tok))) into ws.x (h rows in ws.mh_in).
    fn mtp_input(&mut self, w: &Weights, toks: &[u32]) -> Result<()> {
        let m = w.mtp.as_ref().ok_or_else(|| anyhow!("checkpoint has no MTP weights"))?;
        let t = toks.len();
        self.embed(w, toks, 1)?;
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        // e_n = RMSNorm_H(embed); h_n = ONE RMSNorm over the full HS = ns*H multi-stream vector per token
        // (vLLM fused_pre_fc_norms_split: pre_fc_norm_hidden weight [ns*H], single mean over ns*H elements)
        gpu::rmsnorm(
            &NormArgs {
                in_f: None,
                in_b: Some(ws.emb.ptr()),
                in_stride: d.h,
                nrows: t,
                d: d.h,
                w: Some(m.norm_e.ptr()),
                wgroups: 1,
                add_one: true,
                eps: d.eps,
                out_f: None,
                out_stride_f: 0,
                out_b: Some(ws.men.ptr()),
                out_stride_b: d.h,
            },
            s,
        )?;
        gpu::rmsnorm(
            &NormArgs {
                in_f: None,
                in_b: Some(ws.mh_in.ptr()),
                in_stride: d.hs,
                nrows: t,
                d: d.hs,
                w: Some(m.norm_h.ptr()),
                wgroups: 1,
                add_one: true,
                eps: d.eps,
                out_f: None,
                out_stride_f: 0,
                out_b: Some(ws.mhn.ptr()),
                out_stride_b: d.hs,
            },
            s,
        )?;
        // X[t, s] = fc_hidden(h_n[t, s]) + fc_embedding(e_n[t])
        gpu::linear(&m.fc_h.lin(), ws.mhn.ptr(), d.h, ws.x.ptr(), d.h, t * d.ns, false, s)?;
        gpu::linear(&m.fc_e.lin(), ws.men.ptr(), d.h, ws.mfe.ptr(), d.h, t, false, s)?;
        gpu::add_streams(ws.x.ptr(), ws.mfe.ptr(), d.h, d.ns, t, s)?;
        Ok(())
    }
}

impl Qwen4Model {
    /// Load everything from a checkpoint directory with the baseline components
    /// (DenseAttentionBaseline, NaiveMoeLayer over CheckpointExpertStore, MmapNgramStore).
    pub fn load(dir: impl AsRef<Path>, opts: ModelOptions) -> Result<Self> {
        moe_api::cuda::set_device(0)?;
        let st: Arc<SafeTensorsDir> = Arc::new(SafeTensorsDir::open(dir)?);
        let ws: Arc<dyn WeightSource> = st;
        let cfg = ws.config().clone();
        let stream = Stream::new()?;
        let attn = Box::new(DenseAttentionBaseline::new(ws.as_ref(), opts.dense, opts.chunk, &stream)?);
        let store = Arc::new(CheckpointExpertStore::new(ws.clone())?);
        let kern = Arc::new(CudaExpertKernels::new(cfg.hidden_size, cfg.moe_intermediate_size)?);
        let moe = Box::new(NaiveMoeLayer::new(store, kern, opts.naive_slots)?);
        let ngram: Option<Arc<dyn NgramStore>> = match cfg.ple_layer_ids.first() {
            Some(&l1) => Some(Arc::new(MmapNgramStore::new(ws.clone(), l1 - 1, opts.seed)?)),
            None => None,
        };
        Self::new(ws, attn, moe, ngram, opts, stream)
    }

    /// Assemble a model from components (integration point for M2/M4/M5 implementations).
    pub fn new(ws: Arc<dyn WeightSource>, attn: Box<dyn FullAttention>, moe: Box<dyn MoeLayer>, ngram: Option<Arc<dyn NgramStore>>, opts: ModelOptions, stream: Stream) -> Result<Self> {
        let cfg = ws.config().clone();
        let d = Dims::new(&cfg);
        if opts.state_ring < 2 {
            bail!("state_ring must be >= 2");
        }
        let w = Weights::load(ws.clone(), &opts, &stream)?;
        let mut lin_index = vec![None; cfg.num_hidden_layers + 1];
        let mut ple_index = vec![None; cfg.num_hidden_layers + 1];
        let (mut n_lin, mut n_ple) = (0, 0);
        for l in 0..cfg.num_hidden_layers {
            if !cfg.is_full_attention(l) {
                lin_index[l] = Some(n_lin);
                n_lin += 1;
            }
            if cfg.ple_layer_ids.contains(&(l + 1)) {
                ple_index[l] = Some(n_ple);
                n_ple += 1;
            }
        }
        let ws_buf = Ws::new(&d, opts.chunk)?;
        let mut opts = opts;
        if w.mtp.is_none() {
            opts.mtp = false;
        }
        Ok(Self {
            w,
            e: Engine { cfg, d, opts, stream, ws: ws_buf, attn, moe, ngram, lin_index, ple_index, n_lin, n_ple, last_routing: Vec::new(), xn_ready: false, route_ev: Event::new()?, dl_on: false, capturing: false, graphs: HashMap::new(), graphs_broken: false, attn_graph: false, tail: None, dev_on: false, rope: Vec::new(), pf: None, argmax_mode: false, argmax_out: Vec::new(), defer_argmax: false, argmax_pending: 0, argmax_ev: Event::new()?, pin_argmax: PinnedBuffer::new(LOGIT_ROWS * 4)?, draft_rows: 0, draft: None, draft_q4: None, want_draft_p: false, last_draft_p: 0.0, drafting: false, brows: Vec::new(), bd: DeviceBuffer::new(MAX_BATCH_ROWS * std::mem::size_of::<gpu::BatchSeq>())?, pin_bd: PinnedBuffer::new(MAX_BATCH_ROWS * std::mem::size_of::<gpu::BatchSeq>())?, bsig: 0, bgraph: false, ple_pending: Vec::new() },
            seqs: HashMap::new(),
            next_seq: 1,
        })
    }

    /// (captured decode graphs, graph capture disabled after a failure)
    pub fn graph_info(&self) -> (usize, bool) {
        (self.e.graphs.len(), self.e.graphs_broken)
    }
    /// Release the MoE layer's transient VRAM (`MoeLayer::trim`, e.g. the prefill staging pool) before decode.
    pub fn trim_moe(&mut self) -> Result<usize> {
        self.e.moe.trim()
    }

    pub fn options(&self) -> &ModelOptions {
        &self.e.opts
    }
    pub fn stream(&self) -> &Stream {
        &self.e.stream
    }
    pub fn has_mtp(&self) -> bool {
        self.w.mtp.is_some()
    }

    /// Chained MTP draft (vLLM scheme): step 0 takes the main model's pre-mixer hidden streams (as `mtp_draft`);
    /// step k>0 takes the `multi_hidden` returned by step k-1 plus the token drafted by step k-1.
    /// Step k runs at position len-1+k and writes MTP KV there (dropping MTP KV beyond it first), so re-drafting
    /// from any step is idempotent and a later forward/truncate overwrites the draft entries.
    /// Returns (draft logits [vocab], multi_hidden bf16 [1, HS] valid until the next draft/forward).
    pub fn mtp_draft_at(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32, step: usize) -> Result<(Vec<f32>, Hidden)> {
        if self.w.mtp.is_none() || !self.e.opts.mtp {
            bail!("MTP disabled or not in checkpoint");
        }
        let hs = self.e.d.hs;
        if hidden.dim != hs || hidden.n_tokens == 0 {
            bail!("mtp draft expects pre-mixer hidden streams (dim {hs}), got dim {} x {}", hidden.dim, hidden.n_tokens);
        }
        let st = self.seqs.get_mut(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?;
        if !st.mtp_ok {
            bail!("MTP cache of seq {seq} is incomplete (rolled back past the kept hidden states)");
        }
        let pos = st.tokens.len().checked_sub(1).ok_or_else(|| anyhow!("empty sequence"))? + step;
        let mseq = st.mtp_seq.unwrap();
        let e = &mut self.e;
        if e.attn.seq_len(mseq) < pos {
            bail!("MTP draft step {step} needs MTP KV up to position {pos} (have {}): run steps 0..{step} first", e.attn.seq_len(mseq));
        }
        e.attn.truncate(mseq, pos)?;
        let src = hidden.ptr.offset((hidden.n_tokens - 1) * hs * 2);
        if small_copy_kernel() && (src.0 | e.ws.mh_in.ptr().0) & 15 == 0 {
            gpu::copy_raw(e.ws.mh_in.ptr().as_mut_ptr::<u8>(), src.as_ptr::<u8>(), hs * 2, &e.stream)?;
        } else {
            memcpy_d2d(e.ws.mh_in.ptr(), src, hs * 2, &e.stream)?;
        }
        st.mtp_chain = step + 1;
        let st = &self.seqs[&seq];
        let rope = if st.rope_delta != 0 { Some(vec![[pos as i64 + st.rope_delta; 3]]) } else { None };
        e.dev_on = e.opts.dev_moe && e.opts.fused && e.moe.device_capable(1);
        // round 6: the MTP layer (full attention, no DeltaNet) replays a graph like the main decode layers
        e.dl_on = e.opts.graphs && e.opts.fused && !e.graphs_broken && draft_graph_on();
        let r = e.mtp_rows(&self.w, st, &[next_token], pos, rope);
        e.dl_on = false;
        e.dev_on = false;
        if r.is_err() {
            e.tail = None;
        }
        r?;
        // multi_hidden = MTP streams before the final mixer (ws.x, f32) -> bf16
        gpu::f32_to_bf16(e.ws.x.ptr(), hs, hs, 1, e.ws.mtp_hid.ptr(), hs, &e.stream)?;
        let mut out = Vec::new();
        let dr = e.draft_rows;
        e.logits_n(&self.w, 0..1, &mut out, dr)?;
        e.moe.device_flush()?;
        Ok((out, Hidden { ptr: e.ws.mtp_hid.ptr(), n_tokens: 1, dim: hs }))
    }

    /// Greedy forward: like `forward(seq, tokens, true)` but returns the argmax token of every row (computed on
    /// the device) instead of the logits, plus the pre-mixer hidden rows.
    pub fn forward_argmax(&mut self, seq: SeqId, tokens: &[u32]) -> Result<(Vec<u32>, Hidden)> {
        self.e.argmax_mode = true;
        self.e.argmax_out.clear();
        let r = self.forward_impl(seq, tokens, true, None);
        self.e.argmax_mode = false;
        let o = r?;
        Ok((std::mem::take(&mut self.e.argmax_out), o.last_hidden))
    }

    /// Greedy chained MTP draft (`mtp_draft_chain` with a device argmax, optionally over the first
    /// `set_draft_rows` vocabulary rows only): (draft token, multi_hidden for the next step).
    pub fn mtp_draft_argmax(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(u32, Hidden)> {
        self.e.argmax_mode = true;
        self.e.drafting = true;
        self.e.argmax_out.clear();
        self.e.last_draft_p = f32::NAN;
        let r = self.mtp_draft_chain(seq, hidden, next_token);
        self.e.argmax_mode = false;
        self.e.drafting = false;
        let (_, h) = r?;
        let t = self.e.argmax_out.first().copied().ok_or_else(|| anyhow!("no draft argmax"))?;
        Ok((t, h))
    }

    /// Greedy MTP drafts use an int4 copy (64-column groups, fp16 scales, ~0.27 GB VRAM) of the FP8 lm_head:
    /// about half the bytes per draft; drafts may differ slightly (acceptance), verification is unchanged (exact).
    pub fn set_draft_q4(&mut self, on: bool) -> Result<()> {
        if !on {
            self.e.draft_q4 = None;
            return Ok(());
        }
        if self.e.draft_q4.is_some() {
            return Ok(());
        }
        if !self.w.lm_head.is_fp8() || self.e.d.h % 64 != 0 {
            bail!("int4 draft head needs an FP8 lm_head with hidden % 64 == 0");
        }
        let (v, h) = (self.e.d.vocab, self.e.d.h);
        let q = DeviceBuffer::new(v * h / 2)?;
        let sc = DeviceBuffer::new(v * (h / 64) * 2)?;
        gpu::quant_q4_from_fp8(&self.w.lm_head.lin(), q.ptr(), sc.ptr(), &self.e.stream)?;
        self.e.stream.synchronize()?;
        self.e.draft_q4 = Some((q, sc));
        Ok(())
    }

    /// Compute the top-1 probability of each int4 draft (`last_draft_p`; ~one extra pass over the draft logits).
    pub fn set_want_draft_p(&mut self, on: bool) {
        self.e.want_draft_p = on;
    }
    /// Top-1 probability of the last int4 draft (0 unless `set_want_draft_p`).
    pub fn last_draft_p(&self) -> f32 {
        self.e.last_draft_p
    }

    /// Greedy MTP drafts score only the first `rows` lm_head rows (rounded down to 128; 0 = full vocabulary).
    pub fn set_draft_rows(&mut self, rows: usize) {
        self.e.draft_rows = rows / 128 * 128;
        self.e.draft = None;
    }

    /// Pruned draft head with context tokens: greedy MTP drafts score token ids [0, base) plus every id that
    /// appears in a forward (prompt / generated), up to `cap` ids (gathered-row FP8 GEMV; base 0 = off).
    /// Tokens outside the set can never be drafted (lower acceptance); verification is unchanged (exact).
    pub fn set_draft_vocab(&mut self, base: usize, cap: usize) -> Result<()> {
        let v = self.e.d.vocab;
        if base == 0 {
            self.e.draft = None;
            self.e.draft_rows = 0;
            return Ok(());
        }
        let base = base.min(v);
        let cap = cap.max(base).min(v);
        let mut member = vec![false; v];
        let ids: Vec<u32> = (0..base as u32).collect();
        for &i in &ids {
            member[i as usize] = true;
        }
        let dev = DeviceBuffer::new(cap * 4)?;
        self.e.draft = Some(DraftVocab { ids, member, dev, uploaded: 0, cap });
        self.e.draft_rows = base;
        // context tokens already seen
        let toks: Vec<u32> = self.seqs.values().flat_map(|s| s.tokens.iter().copied()).collect();
        self.e.note_draft_tokens(&toks);
        Ok(())
    }

    /// `mtp_draft_at` with the step implied: 0 after a forward/truncate, else one past the last draft step.
    pub fn mtp_draft_chain(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(Vec<f32>, Hidden)> {
        let step = self.seqs.get(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?.mtp_chain;
        self.mtp_draft_at(seq, hidden, next_token, step)
    }
    /// (attention sequence, MTP attention sequence) that `seq` uses in the `FullAttention` implementation.
    pub fn attn_seqs(&self, seq: SeqId) -> Option<(SeqId, Option<SeqId>)> {
        self.seqs.get(&seq).map(|s| (s.attn_seq, s.mtp_seq))
    }

    /// Serialize the model-side state of `seq` (tokens, DeltaNet / conv / PLE-conv state rings, MTP hidden,
    /// rope delta) for an engine-level prefix cache. The full-attention KV is NOT included: persist it with
    /// the attention implementation (sequences from `attn_seqs`). Rollback below the snapshot point is not
    /// possible after `import_seq`.
    pub fn export_seq(&self, seq: SeqId) -> Result<Vec<u8>> {
        let st = self.seqs.get(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?;
        let s = &self.e.stream;
        s.synchronize()?;
        let dl = |b: &Option<DeviceBuffer>| -> Result<Vec<u8>> {
            Ok(match b {
                Some(b) => {
                    let mut v = vec![0u8; b.len()];
                    b.download(&mut v, s)?;
                    v
                }
                None => Vec::new(),
            })
        };
        let dn = dl(&st.dn_state)?;
        let cv = dl(&st.dn_conv)?;
        let pc = dl(&st.ple_conv)?;
        let mut ph = vec![0u8; st.prev_h.len()];
        st.prev_h.download(&mut ph, s)?;
        s.synchronize()?;
        let hdr = serde_json::json!({
            "magic": "MOESEQ1", "tokens": st.tokens.len(), "state_ring": self.e.opts.state_ring,
            "dn": dn.len(), "conv": cv.len(), "ple": pc.len(), "prev_h": ph.len(), "prev_valid": st.prev_valid,
            "mtp_ok": st.mtp_ok, "rope_delta": st.rope_delta, "last_rope": st.last_rope,
        })
        .to_string();
        let mut out = Vec::with_capacity(8 + hdr.len() + st.tokens.len() * 4 + dn.len() + cv.len() + pc.len() + ph.len());
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&st.tokens));
        for v in [&dn, &cv, &pc, &ph] {
            out.extend_from_slice(v);
        }
        Ok(out)
    }

    /// Create a sequence from `export_seq` bytes, on attention sequences that already hold the matching KV
    /// (e.g. loaded from a persisted prefix). Returns the new sequence id.
    pub fn import_seq(&mut self, attn_seq: SeqId, mtp_seq: Option<SeqId>, blob: &[u8]) -> Result<SeqId> {
        let n = u64::from_le_bytes(blob.get(..8).ok_or_else(|| anyhow!("short state"))?.try_into()?) as usize;
        let h: serde_json::Value = serde_json::from_slice(&blob[8..8 + n])?;
        if h["magic"] != "MOESEQ1" {
            bail!("sequence state does not match this model (magic)");
        }
        // a state saved with another state_ring: only the slot of the current length is needed (rollback
        // starts at the imported length), so it is moved to the slot this ring uses for that length
        let file_ring = h["state_ring"].as_u64().unwrap_or(0) as usize;
        let ring = self.e.opts.state_ring;
        if file_ring < 2 {
            bail!("sequence state: bad state_ring {file_ring}");
        }
        let mtp_seq = if self.e.opts.mtp { mtp_seq } else { None };
        let mut st = self.alloc_seq_with(attn_seq, mtp_seq)?;
        let g = |k: &str| h[k].as_u64().unwrap_or(0) as usize;
        let ntok = g("tokens");
        let mut off = 8 + n;
        st.tokens = bytemuck::cast_slice::<u8, u32>(&blob[off..off + ntok * 4]).to_vec();
        off += ntok * 4;
        let s = &self.e.stream;
        for (b, k, units) in [(&st.dn_state, "dn", self.e.n_lin), (&st.dn_conv, "conv", self.e.n_lin), (&st.ple_conv, "ple", self.e.n_ple)] {
            let len = g(k);
            match b {
                Some(b) if file_ring == ring && b.len() == len => b.upload(&blob[off..off + len], s)?,
                Some(b) if units > 0 && len % (units * file_ring) == 0 && b.len() == len / file_ring * ring => {
                    // layout [unit][ring slot][slot bytes]; slot of length p = p % ring
                    let slot = len / (units * file_ring);
                    let src = &blob[off..off + len];
                    let mut v = vec![0u8; b.len()];
                    for u in 0..units {
                        let from = (u * file_ring + ntok % file_ring) * slot;
                        let to = (u * ring + ntok % ring) * slot;
                        v[to..to + slot].copy_from_slice(&src[from..from + slot]);
                    }
                    b.upload(&v, s)?;
                }
                None if len == 0 => {}
                _ => bail!("sequence state: {k} size mismatch (state_ring {file_ring} in the file, {ring} here)"),
            }
            off += len;
        }
        let len = g("prev_h");
        if len != st.prev_h.len() {
            bail!("sequence state: prev_h size mismatch");
        }
        st.prev_h.upload(&blob[off..off + len], s)?;
        s.synchronize()?;
        st.prev_valid = h["prev_valid"].as_bool().unwrap_or(false);
        st.mtp_ok = h["mtp_ok"].as_bool().unwrap_or(false) && mtp_seq.is_some();
        st.rope_delta = h["rope_delta"].as_i64().unwrap_or(0);
        if let Some(a) = h["last_rope"].as_array() {
            for (i, v) in a.iter().take(3).enumerate() {
                st.last_rope[i] = v.as_i64().unwrap_or(0);
            }
        }
        st.valid_min = ntok;
        let id = self.next_seq;
        self.next_seq += 1;
        self.seqs.insert(id, st);
        Ok(id)
    }

    /// Routing chosen by every MoE layer during the last forward chunk.
    pub fn last_routing(&self) -> &[Routing] {
        &self.e.last_routing
    }
    /// VRAM held by dense weights (bytes).
    pub fn dense_weight_bytes(&self) -> usize {
        let hc = |h: &HcW| h.down.bytes() + h.up.bytes() + h.inject.as_ref().map(|x| x.bytes()).unwrap_or(0);
        let mut n = hc(&self.w.mixer) + self.w.lm_head.bytes();
        for l in &self.w.layers {
            n += hc(&l.attn_hc) + hc(&l.mlp_hc);
            n += l.moe.router.bytes() + l.moe.sh_gate.bytes() + l.moe.sh_up.bytes() + l.moe.sh_down.bytes();
            if let Mixer::Linear(d) = &l.mixer {
                n += d.in_qkv.bytes() + d.in_z.bytes() + d.out_proj.bytes() + d.in_a.bytes() + d.in_b.bytes();
            }
            if let Some(p) = &l.ple {
                n += p.key_proj.bytes() + p.value_proj.bytes();
            }
        }
        n
    }

    fn alloc_seq(&mut self) -> Result<SeqState> {
        let attn_seq = self.e.attn.create_seq()?;
        let mtp_seq = if self.e.opts.mtp { Some(self.e.attn.create_seq()?) } else { None };
        self.alloc_seq_with(attn_seq, mtp_seq)
    }

    fn alloc_seq_with(&mut self, attn_seq: SeqId, mtp_seq: Option<SeqId>) -> Result<SeqState> {
        let d = &self.e.d;
        let ring = self.e.opts.state_ring;
        let opt_buf = |n: usize| -> Result<Option<DeviceBuffer>> { if n == 0 { Ok(None) } else { Ok(Some(DeviceBuffer::new(n)?)) } };
        Ok(SeqState {
            tokens: Vec::new(),
            attn_seq,
            mtp_seq,
            dn_state: opt_buf(self.e.n_lin * ring * d.nv * d.dk * d.dv * 4)?,
            dn_conv: opt_buf(self.e.n_lin * ring * (d.conv_k - 1) * d.conv_dim * 4)?,
            ple_conv: opt_buf(self.e.n_ple * ring * (d.ple_k - 1) * d.ple_dil * d.hs * 4)?,
            valid_min: 0,
            prev_h: DeviceBuffer::new(d.hs * 2)?,
            prev_valid: false,
            hist: DeviceBuffer::new(self.e.opts.chunk * d.hs * 2)?,
            hist_start: 0,
            hist_n: 0,
            mtp_ok: true,
            mtp_chain: 0,
            rope_delta: 0,
            last_rope: [0; 3],
            rope_hist: Vec::new(),
        })
    }

    fn forward_impl(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool, mm: Option<&MmInput<'_>>) -> Result<ForwardOut> {
        if tokens.is_empty() {
            bail!("forward with no tokens");
        }
        let st = self.seqs.get_mut(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?;
        let start = st.tokens.len();
        st.tokens.extend_from_slice(tokens);
        self.e.note_draft_tokens(tokens);
        let n = tokens.len();
        let chunk = self.e.opts.chunk;
        let hs = self.e.d.hs;
        let mut logits = Vec::new();
        let n_out = if all_logits { n } else { 1 };
        let hid_out = self.e.ws.hid_out.get(n_out * hs * 2)?;
        let mut done = 0;
        let res: Result<()> = (|| {
            // long prompts: layer-major prefill over big chunks (MoE batched over the whole chunk)
            let pf = !all_logits && n >= self.e.opts.prefill_min && self.e.opts.prefill_chunk > chunk;
            while done < n {
                let t = (n - done).min(if pf { self.e.opts.prefill_chunk } else { chunk });
                let last = done + t == n;
                let rows = if all_logits { Some(0..t) } else if last { Some(t - 1..t) } else { None };
                let rope = mm.and_then(|m| m.rope_pos).map(|r| &r[done..done + t]);
                let splice: Vec<(usize, DevPtr, usize)> = match mm {
                    Some(m) => m
                        .embeds
                        .iter()
                        .filter_map(|(off, e)| {
                            let (a, b) = ((*off).max(done), (off + e.n_tokens).min(done + t));
                            (a < b).then(|| (a - done, e.ptr.offset((a - off) * e.dim * 2), b - a))
                        })
                        .collect(),
                    None => Vec::new(),
                };
                if pf && t >= self.e.opts.prefill_min {
                    self.forward_prefill(seq, start + done, t, last, &mut logits, rope, &splice)?;
                } else {
                    self.forward_chunk(seq, start + done, t, rows, &mut logits, rope, &splice)?;
                }
                let st = &self.seqs[&seq];
                if all_logits {
                    memcpy_d2d(hid_out.offset(done * hs * 2), st.hist.ptr(), t * hs * 2, &self.e.stream)?;
                } else if last {
                    memcpy_d2d(hid_out, st.hist.ptr().offset((st.hist_n - 1) * hs * 2), hs * 2, &self.e.stream)?;
                }
                done += t;
            }
            Ok(())
        })();
        if let Err(e) = res {
            // leave the sequence consistent: drop the tokens that were not fully processed
            let st = self.seqs.get_mut(&seq).unwrap();
            st.tokens.truncate(start + done);
            self.e.attn.truncate(st.attn_seq, start + done).ok();
            return Err(e);
        }
        // greedy decode (argmax mode): everything the host reads is already complete (argmax event); the device
        // dispatch drain below waits for the MoE layers' service jobs, the queued MTP shadow pass keeps running
        if !(self.e.argmax_mode && all_logits && n <= 8 && defer_argmax_on()) {
            self.e.stream.synchronize()?;
        }
        self.e.moe.device_flush()?;
        Ok(ForwardOut { logits, n_out, last_hidden: Hidden { ptr: hid_out, n_tokens: n_out, dim: hs } })
    }

    /// Forward one chunk (t <= chunk) of tokens already appended to st.tokens at [l0, l0+t).
    /// `rope`: rotary positions of the t tokens (None: cache index + the sequence's rope delta);
    /// `splice`: (row in chunk, device bf16 rows, n rows) replacing token embeddings (vision).
    fn forward_chunk(&mut self, id: SeqId, l0: usize, t: usize, logit_rows: Option<std::ops::Range<usize>>, logits: &mut Vec<f32>, rope: Option<&[[i64; 3]]>, splice: &[(usize, DevPtr, usize)]) -> Result<()> {
        let st = self.seqs.get(&id).unwrap();
        let toks: Vec<u32> = st.tokens[l0..l0 + t].to_vec();
        let ring = self.e.opts.state_ring;
        let keep = t.min(ring - 1);
        let e = &mut self.e;
        let w = &self.w;
        e.embed(w, &toks, 0)?;
        for &(r, src, n) in splice {
            memcpy_d2d(e.ws.emb.ptr().offset(r * e.d.h * 2), src, n * e.d.h * 2, &e.stream)?;
        }
        let pos: Vec<[i64; 3]> = match rope {
            Some(r) => r.to_vec(),
            None => (0..t).map(|i| [(l0 + i) as i64 + st.rope_delta; 3]).collect(),
        };
        let rope_off = if text_positions(&pos, l0) { None } else { Some(0) };
        e.rope = pos.clone();
        let d = &e.d;
        gpu::embed_streams(e.ws.emb.ptr(), d.h, d.ns, t, e.ws.x.ptr(), &e.stream)?;
        e.xn_ready = false;
        // graph mode: the DeltaNet position comes from ws.dl (the pinned staging word is free once its previous
        // copy is done)
        e.dl_on = e.opts.graphs && e.opts.fused && t <= 8 && l0 > 0 && !e.graphs_broken;
        if e.dl_on {
            e.ws.dl_ev.synchronize()?;
            unsafe { *(e.ws.pin_dl.as_ptr() as *mut i64) = l0 as i64 };
            if small_copy_kernel() {
                gpu::copy_raw(e.ws.dl.ptr().as_mut_ptr::<u8>(), e.ws.pin_dl.as_ptr(), 8, &e.stream)?;
            } else {
                memcpy_h2d(e.ws.dl.ptr(), e.ws.pin_dl.as_ptr(), 8, &e.stream)?;
            }
            e.ws.dl_ev.record(&e.stream)?;
        }
        e.dev_on = e.opts.dev_moe && e.opts.fused && t <= 8 && e.moe.device_capable(t);
        let nl = e.cfg.num_hidden_layers;
        for l in 0..nl {
            let ctx = LayerCtx { layer: l, attn_seq: st.attn_seq, pos0: l0, t, keep, rope_off };
            let next_norm = if l + 1 < nl {
                if w.layers[l + 1].ple.is_none() { Some(w.layers[l + 1].attn_hc.norm.ptr()) } else { None }
            } else {
                Some(w.mixer.norm.ptr())
            };
            let r = e.layer(&w.layers[l], st, &ctx, next_norm).with_context(|| format!("layer {l}"));
            if r.is_err() {
                e.dl_on = false;
                e.dev_on = false;
            }
            if r.is_err() {
                e.tail = None;
            }
            r?;
        }
        e.flush_tail()?;
        e.dl_on = false;
        e.dev_on = false;
        // hidden streams (bf16) of this chunk -> seq history buffer
        let hs = e.d.hs;
        gpu::f32_to_bf16(e.ws.x.ptr(), hs, hs, t, st.hist.ptr(), hs, &e.stream)?;
        e.final_mix(&w.mixer, t)?;
        // greedy decode: lm_head + argmax are enqueued, the MTP shadow pass is queued behind them, and the host
        // waits only for the argmax (the GPU keeps working on the shadow pass while the host takes the next step)
        e.defer_argmax = e.argmax_mode && !e.drafting && t <= 8 && defer_argmax_on();
        e.argmax_pending = 0;
        if let Some(r) = logit_rows {
            let res = e.logits(w, r, logits);
            e.defer_argmax = false;
            res?;
        }
        // MTP shadow: pairs (h_p, tok_{p+1}) for p in [l0-1, l0+t-2]
        let mut mtp_ok = st.mtp_ok;
        if e.opts.mtp && mtp_ok {
            let mseq = st.mtp_seq.unwrap();
            let start = if l0 == 0 { 0 } else { l0 - 1 };
            let have = e.attn.seq_len(mseq);
            if have < start || (l0 > 0 && !st.prev_valid) {
                mtp_ok = false;
            } else {
                e.attn.truncate(mseq, start)?;
                let s = &e.stream;
                let mut rows = 0;
                if l0 > 0 {
                    memcpy_d2d(e.ws.mh_in.ptr(), st.prev_h.ptr(), hs * 2, s)?;
                    rows = 1;
                }
                let n_cur = t - 1; // rows h_{l0} .. h_{l0+t-2}
                if n_cur > 0 {
                    memcpy_d2d(e.ws.mh_in.ptr().offset(rows * hs * 2), st.hist.ptr(), n_cur * hs * 2, s)?;
                }
                let total = rows + n_cur;
                if total > 0 {
                    let mtoks: Vec<u32> = st.tokens[start + 1..start + 1 + total].to_vec();
                    // pair (h_p, tok_{p+1}) uses the rotary position of token p
                    let mrope: Vec<[i64; 3]> = (start..start + total).map(|p| if p < l0 { st.last_rope } else { pos[p - l0] }).collect();
                    e.mtp_shadow(w, st, &mtoks, start, Some(mrope))?;
                }
                // mtp_rows clobbered ws.mixed; it is not needed any more
            }
        }
        let st = self.seqs.get_mut(&id).unwrap();
        st.mtp_ok = mtp_ok;
        st.mtp_chain = 0;
        st.last_rope = pos[t - 1];
        st.rope_hist.clear();
        st.rope_hist.extend_from_slice(&pos[..t]);
        memcpy_d2d(st.prev_h.ptr(), st.hist.ptr().offset((t - 1) * self.e.d.hs * 2), self.e.d.hs * 2, &self.e.stream)?;
        st.prev_valid = true;
        st.hist_start = l0;
        st.hist_n = t;
        // a forward of t >= ring rows writes the states of lengths l0+t-keep+1 ..= l0+t only (keep = ring-1); the slot of
        // length l0+t-keep holds a stale state (round 4 fix: was l0+t-keep, a 3-row rollback after T=4 used it)
        st.valid_min = if t < ring { st.valid_min.max((l0 + t).saturating_sub(ring - 1)) } else { l0 + t - keep + 1 };
        let e = &mut self.e;
        if e.argmax_pending > 0 {
            e.argmax_ev.synchronize()?;
            let a = unsafe { std::slice::from_raw_parts(e.pin_argmax.as_ptr() as *const i32, e.argmax_pending) };
            e.argmax_out.extend(a.iter().map(|&x| x as u32));
            e.argmax_pending = 0;
        }
        Ok(())
    }
}

/// Round 6 (MOE_ROPE_FIX=0 restores the old behaviour): rollback restores the kept token's rotary position.
fn rope_fix_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("MOE_ROPE_FIX").is_ok_and(|v| v == "0"))
}

/// Round 6 (MOE_DRAFT_GRAPH=0 disables): graph replay of the MTP draft layer.
fn draft_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("MOE_DRAFT_GRAPH").is_ok_and(|v| v == "0"))
}

/// Round 4 (MOE_SMALL_MEMCPY=1 restores memcpys): small decode uploads from pinned memory use a copy kernel.
fn small_copy_kernel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("MOE_SMALL_MEMCPY").is_ok_and(|v| v == "1"))
}

/// Round 4 (MOE_WDDM_FLUSH=0 disables): submit the driver's pending launches after every decode layer (WDDM
/// batches launches until a flush; queued work then sat behind an idle GPU).
fn wddm_flush_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("MOE_WDDM_FLUSH").is_ok_and(|v| v == "0"))
}

/// Round 4 (MOE_DEFER_ARGMAX=0 disables): greedy decode forwards defer the argmax read past the MTP shadow pass
/// and skip the end-of-forward stream drain.
fn defer_argmax_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("MOE_DEFER_ARGMAX").is_ok_and(|v| v == "0"))
}

impl Qwen4Model {
    /// Device bytes held per sequence by the model itself (DeltaNet + conv + PLE-conv state rings, MTP hidden,
    /// hidden history); the attention KV is accounted by the `FullAttention` implementation.
    pub fn seq_state_bytes(&self) -> usize {
        let d = &self.e.d;
        let ring = self.e.opts.state_ring;
        self.e.n_lin * ring * (d.nv * d.dk * d.dv + (d.conv_k - 1) * d.conv_dim) * 4 + self.e.n_ple * ring * (d.ple_k - 1) * d.ple_dil * d.hs * 4 + d.hs * 2 + self.e.opts.chunk * d.hs * 2
    }

    /// Pre-mixer hidden streams (bf16 [1, HS]) at the last position of `seq` (the MTP input for a draft from
    /// the sequence's pending token), valid until the sequence's next forward / truncate. None if not available.
    pub fn seq_hidden(&self, seq: SeqId) -> Option<Hidden> {
        let st = self.seqs.get(&seq)?;
        st.prev_valid.then(|| Hidden { ptr: st.prev_h.ptr(), n_tokens: 1, dim: self.e.d.hs })
    }

    /// Round 3: one decode step over several independent sequences. Item i appends `tokens` (>= 1) to its
    /// sequence; the rows of all items (<= `MAX_BATCH_ROWS` in total, distinct sequences, each already
    /// prefilled) run through every dense GEMV, the router and the device expert dispatch together (each weight
    /// and each distinct expert is read once per step); DeltaNet conv/scan run as one launch over all sequences
    /// with their own state rings; full attention runs per sequence over its own KV; the MTP shadow pass is
    /// batched the same way. Results per row, in item order. Each sequence gets the same math as a
    /// single-sequence `forward` of the same tokens (GEMV rows are independent; expert sums use atomics, so
    /// only the summation order of the routed experts can differ).
    pub fn forward_batch(&mut self, items: &[BatchItem<'_>], mode: BatchOutMode) -> Result<BatchOut> {
        let total: usize = items.iter().map(|i| i.tokens.len()).sum();
        if items.is_empty() || total == 0 {
            bail!("forward_batch with no tokens");
        }
        if total > MAX_BATCH_ROWS || total > self.e.opts.chunk {
            bail!("forward_batch: {total} rows > {MAX_BATCH_ROWS}");
        }
        if !gpu::batch_seq_layout_ok() {
            bail!("BatchSeq layout mismatch between Rust and CUDA");
        }
        for (i, it) in items.iter().enumerate() {
            if it.tokens.is_empty() {
                bail!("forward_batch: item {i} has no tokens");
            }
            if items[..i].iter().any(|o| o.seq == it.seq) {
                bail!("forward_batch: sequence {} appears twice", it.seq);
            }
            let st = self.seqs.get(&it.seq).ok_or_else(|| anyhow!("unknown seq {}", it.seq))?;
            if st.tokens.is_empty() {
                bail!("forward_batch: sequence {} is empty (prefill it with forward first)", it.seq);
            }
        }
        let ring = self.e.opts.state_ring;
        let hs = self.e.d.hs;
        let h = self.e.d.h;
        // per-sequence rows, descriptors, n-gram fetches
        let mut starts = Vec::with_capacity(items.len());
        let mut toks: Vec<u32> = Vec::with_capacity(total);
        let mut brows = Vec::with_capacity(items.len());
        let mut descs = Vec::with_capacity(items.len());
        let mut sig: usize = items.len();
        let mut pend = Vec::new();
        let has_ple = self.e.n_ple > 0;
        for it in items {
            let st = self.seqs.get_mut(&it.seq).unwrap();
            let l0 = st.tokens.len();
            starts.push(l0);
            st.tokens.extend_from_slice(it.tokens);
            let t = it.tokens.len();
            let keep = t.min(ring - 1);
            brows.push(BRow { attn_seq: st.attn_seq, pos0: l0, t, row0: toks.len(), keep, rope_delta: st.rope_delta, ple_conv: st.ple_conv.as_ref().map_or(DevPtr::NULL, |b| b.ptr()) });
            descs.push(gpu::BatchSeq {
                l: l0 as i64,
                dn_state: st.dn_state.as_ref().map_or(0, |b| b.ptr().as_ptr::<u8>() as u64),
                conv_state: st.dn_conv.as_ref().map_or(0, |b| b.ptr().as_ptr::<u8>() as u64),
                row0: toks.len() as i32,
                t: t as i32,
                keep: keep as i32,
                zero: 0,
            });
            sig = sig * 64 + t * 4 + keep;
            toks.extend_from_slice(it.tokens);
            if has_ple && let Some(ng) = &self.e.ngram {
                pend.push(ng.fetch(&st.tokens, l0, t));
            }
        }
        self.e.note_draft_tokens(&toks);
        let t = total;
        let rollback = |m: &mut Self| {
            for (it, &l0) in items.iter().zip(&starts) {
                if let Some(st) = m.seqs.get_mut(&it.seq) {
                    st.tokens.truncate(l0);
                    m.e.attn.truncate(st.attn_seq, l0).ok();
                }
            }
            m.e.brows.clear();
            m.e.ple_pending.clear();
            m.e.dev_on = false;
            m.e.argmax_mode = false;
        };
        let hid_out = match self.e.ws.hid_out.get(t * hs * 2) {
            Ok(p) => p,
            Err(err) => {
                rollback(self);
                return Err(err);
            }
        };
        let res: Result<BatchOut> = (|| {
            let e = &mut self.e;
            let w = &self.w;
            e.embed(w, &toks, 0)?; // synchronizes the stream first: the pinned descriptor staging is free
            let db: &[u8] = bytemuck::cast_slice(&descs);
            unsafe { std::slice::from_raw_parts_mut(e.pin_bd.as_ptr(), db.len()) }.copy_from_slice(db);
            gpu::copy_raw(e.bd.ptr().as_mut_ptr::<u8>(), e.pin_bd.as_ptr(), db.len(), &e.stream)?;
            e.brows = brows;
            e.bsig = sig;
            e.bgraph = true;
            e.ple_pending = pend;
            let d = &e.d;
            gpu::embed_streams(e.ws.emb.ptr(), d.h, d.ns, t, e.ws.x.ptr(), &e.stream)?;
            e.xn_ready = false;
            e.dl_on = false;
            e.dev_on = e.opts.dev_moe && e.opts.fused && e.moe.device_capable(t);
            let nl = e.cfg.num_hidden_layers;
            let sts: Vec<&SeqState> = items.iter().map(|it| &self.seqs[&it.seq]).collect();
            for l in 0..nl {
                let ctx = LayerCtx { layer: l, attn_seq: 0, pos0: 0, t, keep: 1, rope_off: None };
                let next_norm = if l + 1 < nl {
                    if w.layers[l + 1].ple.is_none() { Some(w.layers[l + 1].attn_hc.norm.ptr()) } else { None }
                } else {
                    Some(w.mixer.norm.ptr())
                };
                e.layer(&w.layers[l], sts[0], &ctx, next_norm).with_context(|| format!("layer {l} (batch of {})", items.len()))?;
            }
            e.flush_tail()?;
            e.dev_on = false;
            // hidden streams (bf16) of all rows; per-sequence history copies
            gpu::f32_to_bf16(e.ws.x.ptr(), hs, hs, t, hid_out, hs, &e.stream)?;
            for (b, st) in e.brows.iter().zip(&sts) {
                gpu::copy_raw(st.hist.ptr().as_mut_ptr::<u8>(), hid_out.offset(b.row0 * hs * 2).as_ptr::<u8>(), b.t * hs * 2, &e.stream)?;
            }
            e.final_mix(&w.mixer, t)?;
            let mut logits = Vec::new();
            e.argmax_out.clear();
            e.argmax_mode = mode == BatchOutMode::Argmax;
            let r = e.logits(w, 0..t, &mut logits);
            e.argmax_mode = false;
            r?;
            let argmax = std::mem::take(&mut e.argmax_out);
            // MTP shadow pass, batched: pairs (h_p, tok_{p+1}) for p in [l0-1, l0+t-2] of every sequence
            let mut mtp_ok: Vec<bool> = sts.iter().map(|st| st.mtp_ok && e.opts.batch_mtp).collect();
            if e.opts.mtp {
                let mut rows_in = 0usize;
                let mut mtoks: Vec<u32> = Vec::new();
                let mut segs: Vec<(SeqId, usize, usize, usize, i64)> = Vec::new(); // (mtp seq, start, row0, n, rope delta)
                for (i, (b, st)) in e.brows.iter().zip(&sts).enumerate() {
                    if !mtp_ok[i] {
                        continue;
                    }
                    let mseq = st.mtp_seq.unwrap();
                    let start = b.pos0 - 1;
                    if e.attn.seq_len(mseq) < start || !st.prev_valid {
                        mtp_ok[i] = false;
                        continue;
                    }
                    e.attn.truncate(mseq, start)?;
                    let n = b.t; // prev_h + rows 0..t-1 of this step
                    gpu::copy_raw(e.ws.mh_in.ptr().offset(rows_in * hs * 2).as_mut_ptr::<u8>(), st.prev_h.ptr().as_ptr::<u8>(), hs * 2, &e.stream)?;
                    if n > 1 {
                        gpu::copy_raw(e.ws.mh_in.ptr().offset((rows_in + 1) * hs * 2).as_mut_ptr::<u8>(), hid_out.offset(b.row0 * hs * 2).as_ptr::<u8>(), (n - 1) * hs * 2, &e.stream)?;
                    }
                    mtoks.extend_from_slice(&st.tokens[start + 1..start + 1 + n]);
                    segs.push((mseq, start, rows_in, n, b.rope_delta));
                    rows_in += n;
                }
                if rows_in > 0 {
                    let m = w.mtp.as_ref().ok_or_else(|| anyhow!("checkpoint has no MTP weights"))?;
                    e.mtp_input(w, &mtoks)?;
                    e.xn_ready = false;
                    e.hc_pre(&m.layer.attn_hc, e.ws.x.ptr(), rows_in)?;
                    let layer = e.cfg.num_hidden_layers;
                    let hids: Vec<Hidden> = segs.iter().map(|&(_, _, r0, n, _)| Hidden { ptr: e.ws.mixed.ptr().offset(r0 * h * 2), n_tokens: n, dim: h }).collect();
                    let mut multi = Vec::with_capacity(segs.len());
                    for (i, &(mseq, start, r0, n, delta)) in segs.iter().enumerate() {
                        let out = e.ws.blk_b.ptr().offset(r0 * h * 2);
                        if delta != 0 {
                            let rp: Vec<[i64; 3]> = (0..n).map(|j| [(start + j) as i64 + delta; 3]).collect();
                            e.attn.forward_mrope(mseq, layer, &hids[i], start, &rp, out, &e.stream)?;
                        } else {
                            multi.push(moe_api::AttnItem { seq: mseq, x: &hids[i], pos0: start, out });
                        }
                    }
                    if !multi.is_empty() {
                        e.attn.forward_multi(layer, &multi, &e.stream)?;
                    }
                }
            }
            e.brows.clear();
            // per-sequence bookkeeping (as forward_chunk)
            let rows: Vec<(usize, usize)> = descs.iter().map(|d| (d.row0 as usize, d.t as usize)).collect();
            for (i, it) in items.iter().enumerate() {
                let (r0, n) = rows[i];
                let l0 = starts[i];
                let st = self.seqs.get_mut(&it.seq).unwrap();
                st.mtp_ok = mtp_ok[i];
                st.mtp_chain = 0;
                let lp = (l0 + n - 1) as i64 + st.rope_delta;
                st.last_rope = [lp; 3];
                st.rope_hist.clear();
                st.rope_hist.extend((l0..l0 + n).map(|p| [p as i64 + st.rope_delta; 3]));
                gpu::copy_raw(st.prev_h.ptr().as_mut_ptr::<u8>(), hid_out.offset((r0 + n - 1) * hs * 2).as_ptr::<u8>(), hs * 2, &self.e.stream)?;
                st.prev_valid = true;
                st.hist_start = l0;
                st.hist_n = n;
                let keep = n.min(ring - 1);
                st.valid_min = if n < ring { st.valid_min.max((l0 + n).saturating_sub(ring - 1)) } else { l0 + n - keep + 1 };
            }
            self.e.stream.synchronize()?;
            self.e.moe.device_flush()?;
            Ok(BatchOut { rows, argmax, logits, hidden: Hidden { ptr: hid_out, n_tokens: t, dim: hs } })
        })();
        match res {
            Ok(o) => Ok(o),
            Err(err) => {
                let _ = self.e.stream.synchronize();
                let _ = self.e.moe.device_flush();
                rollback(self);
                Err(err)
            }
        }
    }
}

impl CausalLm for Qwen4Model {
    fn config(&self) -> &TextConfig {
        &self.e.cfg
    }

    fn new_seq(&mut self) -> Result<SeqId> {
        let st = self.alloc_seq()?;
        let id = self.next_seq;
        self.next_seq += 1;
        self.seqs.insert(id, st);
        Ok(id)
    }

    fn free_seq(&mut self, seq: SeqId) {
        if let Some(st) = self.seqs.remove(&seq) {
            // drop the solo-decode graphs that baked in this sequence's state rings
            let k = graph_seq_key(&st);
            if k != 0 {
                self.e.graphs.retain(|key, _| key.3 != k || key.3 == usize::MAX);
            }
            self.e.attn.free_seq(st.attn_seq);
            if let Some(m) = st.mtp_seq {
                self.e.attn.free_seq(m);
            }
        }
    }

    fn forward(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool) -> Result<ForwardOut> {
        self.forward_impl(seq, tokens, all_logits, None)
    }

    fn forward_mm(&mut self, seq: SeqId, input: &MmInput<'_>, all_logits: bool) -> Result<ForwardOut> {
        let n = input.tokens.len();
        let h = self.e.d.h;
        if let Some(r) = input.rope_pos
            && r.len() != n
        {
            bail!("forward_mm: rope_pos has {} entries for {n} tokens", r.len());
        }
        for (off, e) in &input.embeds {
            if e.dim != h || off + e.n_tokens > n {
                bail!("forward_mm: embeds at {off} ({} x {}) do not fit {n} tokens of hidden {h}", e.n_tokens, e.dim);
            }
        }
        let st = self.seqs.get(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?;
        let first = st.tokens.is_empty();
        let out = self.forward_impl(seq, input.tokens, all_logits, Some(input))?;
        if first && let Some(r) = input.rope_pos {
            // HF rope_deltas: max position + 1 - prompt length (later calls with explicit positions keep it)
            let mx = r.iter().flat_map(|p| p.iter().copied()).max().unwrap_or(-1);
            let st = self.seqs.get_mut(&seq).unwrap();
            st.rope_delta = mx + 1 - st.tokens.len() as i64;
        }
        Ok(out)
    }

    fn rope_delta(&self, seq: SeqId) -> i64 {
        self.seqs.get(&seq).map(|s| s.rope_delta).unwrap_or(0)
    }

    fn set_rope_delta(&mut self, seq: SeqId, delta: i64) -> Result<()> {
        self.seqs.get_mut(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?.rope_delta = delta;
        Ok(())
    }

    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        let st = self.seqs.get_mut(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?;
        let cur = st.tokens.len();
        if len > cur {
            bail!("truncate to {len} > current length {cur}");
        }
        if len == cur {
            return Ok(());
        }
        if len < st.valid_min {
            bail!("cannot roll back to {len}: linear-attention snapshots only reach back to {} (state_ring {})", st.valid_min, self.e.opts.state_ring);
        }
        st.tokens.truncate(len);
        st.mtp_chain = 0;
        self.e.attn.truncate(st.attn_seq, len)?;
        if let Some(m) = st.mtp_seq {
            let ml = self.e.attn.seq_len(m).min(len.saturating_sub(1));
            self.e.attn.truncate(m, ml)?;
        }
        // hidden at len-1 for the MTP shadow pass
        if len == 0 {
            st.prev_valid = false;
            st.valid_min = 0;
        } else if len - 1 >= st.hist_start && len - 1 < st.hist_start + st.hist_n {
            let hs = self.e.d.hs;
            memcpy_d2d(st.prev_h.ptr(), st.hist.ptr().offset((len - 1 - st.hist_start) * hs * 2), hs * 2, &self.e.stream)?;
            st.prev_valid = true;
            if st.rope_hist.len() == st.hist_n && rope_fix_on() {
                st.last_rope = st.rope_hist[len - 1 - st.hist_start];
            }
        } else {
            st.prev_valid = false;
        }
        // no host sync: every later use of prev_h is ordered on the same stream
        Ok(())
    }

    fn seq_len(&self, seq: SeqId) -> usize {
        self.seqs.get(&seq).map(|s| s.tokens.len()).unwrap_or(0)
    }

    fn mtp_draft(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<Vec<f32>> {
        Ok(self.mtp_draft_at(seq, hidden, next_token, 0)?.0)
    }

    fn hint_experts(&mut self, _hints: &[(ExpertId, f32)]) {}

    fn forward_argmax(&mut self, seq: SeqId, tokens: &[u32]) -> Result<(Vec<u32>, Hidden)> {
        Qwen4Model::forward_argmax(self, seq, tokens)
    }
}
