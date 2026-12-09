//! Cross-milestone contracts. Owner of each IMPLEMENTATION is noted per trait.
//! Every milestone must also ship a trivial/mock impl of the traits it CONSUMES
//! for its own tests, so all milestones can be built and tested in parallel.
use crate::config::TextConfig;
use crate::cuda::{DevPtr, Event, Stream};
use crate::types::*;
use anyhow::Result;
use std::sync::Arc;

// ───────────────────────────── M1: model core ─────────────────────────────

/// A tensor inside the checkpoint (zero-copy view into an mmap).
pub struct TensorView<'a> {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

/// M1 implements over the safetensors shards. Names exactly as stored in the checkpoint.
pub trait WeightSource: Send + Sync {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>>;
    fn names(&self) -> Vec<String>;
    fn config(&self) -> &TextConfig;
}

/// Where routed-expert weights live on the host. M1 implements a checkpoint-backed
/// FP8 store; others may wrap it (e.g. exclusive tiering). Pointers stay valid for
/// the lifetime of the store.
pub trait ExpertStore: Send + Sync {
    fn expert_host(&self, id: ExpertId) -> ExpertHost;
    /// Copy one expert into `dst` in the canonical `ExpertSlotLayout` (dst.len() >= layout.total).
    fn pack_expert(&self, id: ExpertId, dst: &mut [u8]);
    fn layout(&self) -> ExpertSlotLayout;
    /// Number of MoE layers including MTP (41 for this model).
    fn num_moe_layers(&self) -> usize;
    fn num_experts(&self) -> usize;
    /// Optional (added by the integrator, M3 API request 6): pointer to `id`'s record already packed in the
    /// canonical `ExpertSlotLayout` in page-locked (cudaHostRegister'ed) host memory, valid for the store's
    /// lifetime. Caches may DMA it straight into a VRAM slot instead of `pack_expert` into a staging buffer.
    fn host_contiguous(&self, _id: ExpertId) -> Option<*const u8> {
        None
    }
}

/// M1 implements: routed-expert compute on the GPU for experts already in VRAM.
/// Semantics: out_f32[t] += Σ items(t,e,w): w * Expert_e(x[t])   (out is NOT cleared).
pub trait GpuExpertKernels: Send + Sync {
    fn run(&self, x: &Hidden, out_f32: DevPtr, items: &[(ExpertWork, ExpertDev)], stream: &Stream) -> Result<()>;
}

/// The only entry point the forward pass uses for a MoE layer.
/// M1 ships `NaiveMoeLayer` (upload-on-demand, correctness baseline); M2 ships `HybridMoeLayer`.
pub trait MoeLayer: Send {
    /// x: MoE input (after post-attention norm), bf16 [T, hidden] on device.
    /// routing: host copy of this layer's top-k.
    /// out_f32: device f32 [T, hidden]; OVERWRITTEN with the routed-expert sum (shared expert excluded).
    fn forward(&mut self, layer: usize, x: &Hidden, routing: &Routing, out_f32: DevPtr, stream: &Stream) -> Result<()>;
    /// Same as `forward`, with a host copy of `x` (bf16 bits, [T * hidden]) that the caller already copied
    /// together with the routing (saves the implementation its own D2H + sync for CPU-computed experts).
    /// Additive (integration round 2); the default ignores the host copy.
    fn forward_host(&mut self, layer: usize, x: &Hidden, x_host: Option<&[u16]>, routing: &Routing, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let _ = x_host;
        self.forward(layer, x, routing, out_f32, stream)
    }
    /// Round 2e (additive): can `device_dispatch` handle a call with `n_tokens` rows? Default false.
    fn device_capable(&self, n_tokens: usize) -> bool {
        let _ = n_tokens;
        false
    }
    /// Round 2e (additive): device-side dispatch. Enqueues the routed experts of `layer` without the host
    /// seeing the routing first: `topk` is device memory holding i32 expert ids [T*top_k] followed by f32
    /// weights [T*top_k] (the router output). Expert residency is looked up on the device; misses are handed
    /// to the host asynchronously and their result is added into `out_f32` on the device (the stream waits
    /// for it). Must only enqueue work (graph-capturable, no host state change). `out_f32` is overwritten.
    /// Every executed dispatch must be followed by exactly one `device_submit` for the same layer.
    /// `shared`: when given, the shared expert (weighted by sigmoid(gate_w . x)) is added into `out_f32` too.
    #[allow(clippy::too_many_arguments)]
    fn device_dispatch(&mut self, layer: usize, x: &Hidden, topk: DevPtr, top_k: usize, shared: Option<&SharedExpertDev>, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let _ = (layer, x, topk, top_k, shared, out_f32, stream);
        anyhow::bail!("device_dispatch not supported")
    }
    /// Host side of one executed `device_dispatch` (after it was enqueued / its graph launched): enqueues
    /// the wait for / add of the CPU-computed misses into `out_f32` (so the caller can put independent work,
    /// e.g. the shared expert, between dispatch and submit) and hands the layer to the host worker.
    fn device_submit(&mut self, layer: usize, x: &Hidden, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let _ = (layer, x, out_f32, stream);
        Ok(())
    }
    /// Split form of `device_submit` (ADDED round 6): `device_submit_host` does only the host hand-off and returns
    /// true when supported; the caller then enqueues `device_submit_wait` for that layer later on the same stream
    /// (e.g. at the start of the next captured graph), before any other use of `out_f32`. false: call
    /// `device_submit` instead (default).
    fn device_submit_host(&mut self, layer: usize, x: &Hidden) -> Result<bool> {
        let _ = (layer, x);
        Ok(false)
    }
    /// The wait for / add of the CPU-computed misses of `layer` (graph-capturable). See `device_submit_host`.
    fn device_submit_wait(&mut self, layer: usize, x: &Hidden, out_f32: DevPtr, stream: &Stream) -> Result<()> {
        let _ = (layer, x, out_f32, stream);
        anyhow::bail!("device_submit_wait not supported")
    }
    /// Wait until the host side of every submitted device dispatch is finished (call after the stream
    /// synchronized); reports errors of the asynchronous host work.
    fn device_flush(&mut self) -> Result<()> {
        Ok(())
    }
    /// Release transient VRAM (e.g. a prefill staging pool) before decode (ADDED, round 4). Never called during
    /// stream capture. Returns the bytes freed. Default: nothing to release.
    fn trim(&mut self) -> Result<usize> {
        Ok(0)
    }
}

/// The full-attention (sparse attention + indexer) sub-block of a full-attention layer.
/// M1 ships `DenseAttentionBaseline` (exact only while seq_len <= indexer_budget);
/// M5 ships the tiered sparse implementation with YaRN.
/// One sequence's rows for `FullAttention::forward_multi` (ADDED round 3, multi-sequence decode).
pub struct AttnItem<'a> {
    pub seq: SeqId,
    pub x: &'a Hidden,
    pub pos0: usize,
    pub out: DevPtr,
}

pub trait FullAttention: Send {
    /// x: normalized layer input bf16 [T, hidden]; positions pos0..pos0+T of `seq`.
    /// out: bf16 [T, hidden] = attention output after o_proj (+output gate), before residual / hyper-connection.
    /// Appends this chunk's K/V/indexer keys to the sequence's cache.
    fn forward(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, stream: &Stream) -> Result<()>;
    fn create_seq(&mut self) -> Result<SeqId>;
    fn free_seq(&mut self, seq: SeqId);
    /// Drop cached positions >= len (speculative-decoding rollback).
    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()>;
    fn seq_len(&self, seq: SeqId) -> usize;
    /// Multimodal variant (ADDED for vision): `pos0` is the CACHE index of the first token;
    /// `rope_pos[i]` is the (t, h, w) MRoPE position of token i (text tokens: t == h == w).
    /// Under MRoPE the rotary position differs from the cache index after an image.
    /// Default: only supports text-consistent positions (t==h==w==pos0+i) and forwards to `forward`.
    fn forward_mrope(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, rope_pos: &[[i64; 3]], out: DevPtr, stream: &Stream) -> Result<()> {
        for (i, p) in rope_pos.iter().enumerate() {
            let e = (pos0 + i) as i64;
            if p[0] != e || p[1] != e || p[2] != e {
                anyhow::bail!("this FullAttention implementation does not support MRoPE positions");
            }
        }
        self.forward(seq, layer, x, pos0, out, stream)
    }
    /// Several sequences through one layer on one stream (ADDED round 3). Same results as calling `forward` for
    /// each item in order (the default does exactly that); implementations may batch work across items, e.g.
    /// moe-kv issues all selections first and synchronizes the stream at most once per layer. Items must name
    /// distinct sequences.
    fn forward_multi(&mut self, layer: usize, items: &[AttnItem], stream: &Stream) -> Result<()> {
        for it in items {
            self.forward(it.seq, layer, it.x, it.pos0, it.out, stream)?;
        }
        Ok(())
    }
    /// Graph-replayable decode step (ADDED round 6). `graph_prepare` does the host work of a `forward` of `t`
    /// text tokens at pos0 and returns a key when the step's kernels can be enqueued by `graph_enqueue` with no
    /// host work or sync (so the caller may capture them into a CUDA graph and replay that graph for later steps
    /// with an equal key). After Some, the caller enqueues the kernels (`graph_enqueue`, or a replay of a graph
    /// captured from it under the same key), then calls `graph_finish`. None: use `forward` (default: never).
    fn graph_prepare(&mut self, seq: SeqId, layer: usize, pos0: usize, t: usize, stream: &Stream) -> Result<Option<u64>> {
        let _ = (seq, layer, pos0, t, stream);
        Ok(None)
    }
    fn graph_enqueue(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, stream: &Stream) -> Result<()> {
        let _ = (seq, layer, x, pos0, out, stream);
        anyhow::bail!("graph_enqueue not supported")
    }
    fn graph_finish(&mut self, seq: SeqId, layer: usize, stream: &Stream) -> Result<()> {
        let _ = (seq, layer, stream);
        Ok(())
    }
}

/// Output of one forward call of the whole model.
pub struct ForwardOut {
    /// f32 logits, [n_out, vocab] on host; n_out = 1 unless all_logits was requested.
    pub logits: Vec<f32>,
    pub n_out: usize,
    /// Final hidden state(s) handed to MTP: device bf16 [n_out, hidden] (valid until next forward).
    pub last_hidden: Hidden,
}

/// M1 implements over all the above; M6 drives it.
pub trait CausalLm: Send {
    fn config(&self) -> &TextConfig;
    fn new_seq(&mut self) -> Result<SeqId>;
    fn free_seq(&mut self, seq: SeqId);
    /// Append `tokens` to `seq` and run them. all_logits=true returns logits for every input token
    /// (needed to verify speculative drafts); otherwise only the last.
    fn forward(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool) -> Result<ForwardOut>;
    /// Roll back to `len` tokens (KV, linear-attention/conv states, n-gram history).
    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()>;
    fn seq_len(&self, seq: SeqId) -> usize;
    /// Run the MTP block: given the main model's last hidden state at position p and the
    /// token at p+1, return draft logits for p+2 (f32 [vocab]).
    fn mtp_draft(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<Vec<f32>>;
    /// Optional hook for prefetching: experts a future step will probably need.
    fn hint_experts(&mut self, _hints: &[(ExpertId, f32)]) {}
    /// Multimodal forward (ADDED for vision). Appends `input.tokens` to `seq`; for every entry of
    /// `input.embeds` the rows replace the embeddings of the placeholder tokens starting at that
    /// token offset. `input.rope_pos` gives per-token (t,h,w) MRoPE positions (None = text positions).
    fn forward_mm(&mut self, _seq: SeqId, _input: &MmInput<'_>, _all_logits: bool) -> Result<ForwardOut> {
        anyhow::bail!("multimodal input not supported by this CausalLm")
    }
    /// MRoPE delta of `seq` (HF `rope_deltas`): rotary position = cache index + delta for tokens without explicit
    /// positions (MTP drafts, text after an image). Set by the first `forward_mm` of a sequence. Additive (M1 round 2).
    fn rope_delta(&self, _seq: SeqId) -> i64 {
        0
    }
    /// Override the MRoPE delta (e.g. a restored multimodal prefix). Default: only 0 is supported.
    fn set_rope_delta(&mut self, _seq: SeqId, delta: i64) -> Result<()> {
        if delta != 0 {
            anyhow::bail!("this CausalLm does not support MRoPE deltas");
        }
        Ok(())
    }
    /// Greedy verify helper (ADDED, M1 round 2c): append and run `tokens` like `forward(seq, tokens, true)`,
    /// but return the argmax token of every row (implementations may compute it on the device and skip the
    /// logits copy) and the hidden rows (`ForwardOut::last_hidden`). Default: host argmax over the logits.
    fn forward_argmax(&mut self, seq: SeqId, tokens: &[u32]) -> Result<(Vec<u32>, Hidden)> {
        let o = self.forward(seq, tokens, true)?;
        let v = o.logits.len() / o.n_out.max(1);
        let am = (0..o.n_out)
            .map(|r| {
                let row = &o.logits[r * v..(r + 1) * v];
                let mut b = 0;
                for (i, &x) in row.iter().enumerate() {
                    if x > row[b] {
                        b = i;
                    }
                }
                b as u32
            })
            .collect();
        Ok((am, o.last_hidden))
    }
}

/// One multimodal chunk for `CausalLm::forward_mm`.
pub struct MmInput<'a> {
    pub tokens: &'a [u32],
    /// (token offset within `tokens`, device bf16 [n, hidden] embeddings from the vision encoder).
    pub embeds: Vec<(usize, Hidden)>,
    /// Per-token (t, h, w) rotary positions, len == tokens.len(); None for plain text.
    pub rope_pos: Option<&'a [[i64; 3]]>,
}

// ───────────────────────────── Vision ─────────────────────────────

/// Decoded image (RGB8, row-major) or video (several frames, same size).
pub struct VisualInput {
    pub width: u32,
    pub height: u32,
    /// frames.len() == 1 for an image.
    pub frames: Vec<Vec<u8>>,
}

pub struct VisualEmbeds {
    /// (t, h, w) grid AFTER spatial merge, i.e. the number of LLM tokens = t*h*w.
    pub grid_thw: [u32; 3],
    /// Device bf16 [t*h*w, text hidden (2048)]; owned buffer.
    pub embeds: crate::cuda::DeviceBuffer,
}

/// Vision tower implementer: preprocessing (smart resize, normalize, patchify), ViT, merger.
pub trait VisionEncoder: Send {
    /// Number of LLM placeholder tokens this input will produce (for prompt building).
    fn num_tokens(&self, width: u32, height: u32, frames: usize) -> usize;
    fn encode(&mut self, input: &VisualInput, stream: &Stream) -> Result<VisualEmbeds>;
}

// ───────────────────────────── M2: CPU experts ─────────────────────────────

pub struct CpuMoeJob {
    pub layer: usize,
    pub n_tokens: usize,
    /// f32 [n_tokens, hidden] MoE input on host.
    pub x: Arc<[f32]>,
    pub work: Vec<ExpertWork>,
}

pub trait Pending<T>: Send {
    fn is_ready(&self) -> bool;
    fn wait(self: Box<Self>) -> Result<T>;
}

/// M2 implements (AVX2 / AVX-VNNI, INT8-repacked experts, thread pool pinned to P-cores).
/// Result: f32 [n_tokens, hidden] = Σ work(t,e,w): w * Expert_e(x[t]).
pub trait CpuExpertBackend: Send + Sync {
    fn submit(&self, job: CpuMoeJob) -> Box<dyn Pending<Vec<f32>>>;
}

// ───────────────────────────── M3: cache + prefetch ─────────────────────────────

pub struct ResidentExpert {
    pub dev: ExpertDev,
    /// If Some, the H2D copy may still be in flight: the compute stream must `wait` on it.
    pub ready: Option<Arc<Event>>,
}

/// M3 implements: VRAM expert cache (slots of ExpertSlotLayout::total bytes).
pub trait ExpertCache: Send {
    /// Resident (or in-flight) expert, else None. Counts hit/miss.
    fn get(&mut self, id: ExpertId) -> Option<ResidentExpert>;
    /// Start async H2D for likely-needed experts (prob in 0..1). Must never block the caller.
    fn prefetch(&mut self, hints: &[(ExpertId, f32)]);
    /// Synchronously make `id` resident (miss path when GPU compute is preferred over CPU).
    fn fetch_now(&mut self, id: ExpertId, stream: &Stream) -> Result<ResidentExpert>;
    /// The given experts are used by work finishing at `done`; do not evict them before it.
    fn mark_in_use(&mut self, ids: &[ExpertId], done: Arc<Event>);
    /// Real routing observed (LFU/LRU statistics, placement learning).
    fn observe(&mut self, layer: usize, routing: &Routing);
    fn stats(&self) -> CacheStats;
}

/// M3 implements: predicts upcoming routing (cross-layer router, MTP-based, history).
pub trait ExpertPredictor: Send {
    /// Called with the MoE input of `layer`; returns hints for layers > layer.
    fn predict(&mut self, layer: usize, x: &Hidden, stream: &Stream) -> Result<Vec<(ExpertId, f32)>>;
}

// ───────────────────────────── M4: n-gram (Engram) tier ─────────────────────────────

/// M4 implements: the 20.5 GB n-gram embedding table on NVMe with a RAM row cache.
/// It owns the model's n-gram hashing (token history -> table rows).
pub trait NgramStore: Send + Sync {
    /// Width (elements) of the per-token output vector, in the order the model's PLE module consumes.
    fn embed_dim(&self) -> usize;
    /// Start fetching the rows for tokens at positions pos0..pos0+new_tokens.len(); `history`
    /// is the full token sequence up to and including those tokens (hashing needs the previous n-1 tokens).
    fn fetch(&self, history: &[u32], pos0: usize, n_new: usize) -> Box<dyn Pending<NgramRows>>;
}

pub struct NgramRows {
    pub n_tokens: usize,
    /// bf16 [n_tokens, embed_dim], dequantized, ready to upload.
    pub data: Vec<half::bf16>,
}

// ───────────────────────────── M6: serving ─────────────────────────────
// M6 consumes CausalLm only; its public API is its own (HTTP server, generate()).
