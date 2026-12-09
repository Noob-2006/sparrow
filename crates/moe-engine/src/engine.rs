//! Assembly of the full engine and the `MoeEngine` wrapper (CausalLm + SpecLm).
use crate::adapters::*;
use crate::store::PinnedExpertStore;
use anyhow::{Context, Result, anyhow, bail};
use moe_api::cuda::Stream;
use moe_api::*;
use moe_cache::{CacheConfig, CombinedPredictor, CrossLayerConfig, CrossLayerPredictor, CrossLayerWeights, DraftTokenPredictor, GpuExpertCache, TemporalPredictor};
use moe_core::{CheckpointExpertStore, CudaExpertKernels, DenseAttentionBaseline, DenseFormat, MmapNgramStore, ModelOptions, NaiveMoeLayer, Qwen4Model, SafeTensorsDir};
use moe_cpu::{CpuBackend, CpuBackendConfig, CpuWeights, HybridConfig, HybridMoeLayer, MissPolicy};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnKind {
    Dense,
    Sparse,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeKind {
    Naive,
    Hybrid,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgramKind {
    Mmap,
    Nvme,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    /// pinned RAM copy loaded from experts_fp8.bin
    Pinned,
    /// zero-copy mmap of the checkpoint shards (M1 store)
    Checkpoint,
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub model_dir: PathBuf,
    pub attn: AttnKind,
    pub moe: MoeKind,
    pub ngram: NgramKind,
    pub store: StoreKind,
    pub mtp: bool,
    pub dense_fp8: bool,
    pub vram_cache_gb: f64,
    /// greedy MTP drafts use an int4 copy of the FP8 lm_head (~0.27 GB VRAM, taken from the expert-cache budget)
    pub draft_q4: bool,
    pub expert_pack: PathBuf,
    pub engram_path: PathBuf,
    pub engram_cache_mb: usize,
    pub naive_slots: usize,
    /// predictors: "none" | "temporal" | "cross" | "all"
    pub predictors: String,
    pub cpu_p_threads: i32,
    pub cpu_e_threads: i32,
    /// round 6: keep the whole process on the performance cores (no E-core use at all; ignored when
    /// cpu_e_threads != 0). The expert pool then leaves 2 P-cores to the host / dispatch threads (the 265K's
    /// P-cores have no SMT: 8 spinning pool threads on 8 P-cores starve the CUDA host thread, ~1.4 tok/s).
    /// `--cpu-p-only on|off`, default off (the pool uses the 8 P-cores either way; off lets the OS put the host
    /// threads anywhere: 256K 72.4 vs 67-70 tok/s with on).
    pub cpu_p_only: bool,
    pub cpu_spin_us: i32,
    /// run CPU expert jobs with <= this many tokens inline on the calling thread (0 = always via M2's dispatcher)
    pub cpu_inline_tokens: usize,
    /// M2 expert deferral (approximation): CPU-miss results of layer L are added after layer L+1's experts
    pub deferral: bool,
    /// lean decode MoE path (`fastmoe`) for MoE calls with <= this many tokens (0 = off; needs no deferral)
    pub fast_moe_tokens: usize,
    /// round 2e: device-side expert dispatch for decode calls (<= fast_moe_tokens, max 8 tokens; needs the
    /// hybrid MoE, no deferral, no cross-layer predictor)
    pub dev_moe: bool,
    /// pin the thread that drives the forward pass to the last P-core (M2's pool then uses the others)
    pub pin_main: bool,
    /// pin CPU expert workers to cores. Default off: a pinned worker whose core is taken by another thread waits
    /// a scheduler quantum (~30 ms stalls every ~10 tokens, -1.3 ms/token); unpinned the OS moves it.
    pub cpu_pin: bool,
    /// hybrid: fetch a missing expert to the GPU if it has >= this many tokens in the call (prefill)
    pub fetch_min_tokens: usize,
    pub max_context: usize,
    /// RAM budget for the KV warm tier (GB); 0 = use `warm_blocks`
    pub kv_ram_gb: f64,
    /// auto-size the KV warm tier (pinned RAM) so that max_context fits without NVMe (when kv_ram_gb = 0)
    pub kv_auto: bool,
    /// warm up the KV tiers (NVMe -> RAM, recent blocks -> VRAM) after every prefill / prefix load
    pub kv_warm: bool,
    /// Round 3b: the server prefills all waiting prompts in one pass (experts streamed once per pass)
    pub prefill_multi: bool,
    /// Round 3b: sequences loaded from one prefix file share its RAM copy (loaded once; later loads borrow it)
    pub prefix_shared: bool,
    /// FP8 indexer keys: None = auto (FP8 beyond 2M context, bf16 below; M5 recommendation). FP8 halves the
    /// indexer scan (M5: 1M decode attention 7.2 ms vs ~13 ms) at ~1% selection difference vs HF.
    pub kv_idx_fp8: Option<bool>,
    /// FP8 indexer-key study on bf16 keys (moe-kv idx_shadow): 0 off, 1 overlap stats, 2 attend over the FP8 selection
    pub kv_idx_shadow: u8,
    /// moe-kv idx_rerank: decode rows scan an FP8 copy of the bf16 indexer keys and rescore the candidates in bf16
    /// (None = auto: on with bf16 keys up to 1M context; the FP8 copy costs +50% indexer-key VRAM)
    pub kv_idx_rerank: Option<bool>,
    /// K/V storage format of the sparse-attention layers (moe-kv round 3: FP8 or TurboQuant / mixed). Every tier
    /// (VRAM, pinned RAM, NVMe, prefix files) stores this format.
    pub kv_format: moe_kv::KvFormat,
    /// indexer keys: 0 = per kv_idx_fp8 (bf16 / FP8), 1 = TurboQuant 4-bit keys (68 B/group), 2 = bf16 keys with a
    /// TurboQuant 4-bit scan copy for rerank / shadow (instead of the FP8 copy)
    pub kv_idx_tq4: u8,
    /// round 8: bf16 indexer keys of decoding sequences in pinned RAM (rerank zero-copy; same selection)
    pub kv_idx_host: bool,
    pub hot_blocks: usize,
    /// round 4: size `hot_blocks` from max_context (the whole KV in VRAM when it fits) instead of `hot_blocks`
    pub hot_auto: bool,
    /// round 4: size the expert cache to fill VRAM up to `vram_target_gb` instead of `vram_cache_gb`
    pub cache_auto: bool,
    /// device-wide VRAM target of the auto sizing (0 = total - 0.88 GB: 16.3 GB on a 17.18 GB card; WDDM starts
    /// paging device memory near the top, 17.1 GB measured at 23 tok/s)
    pub vram_target_gb: f64,
    /// VRAM the model allocates after the expert cache is sized (dense weights, workspaces, graphs, decode
    /// growth); auto cache sizing keeps this much free
    pub vram_rest_gb: f64,
    pub warm_blocks: usize,
    pub chunk: usize,
    pub trace: Option<String>,
    /// copy embed_tokens into RAM at load instead of reading rows from the (USB) checkpoint mmap
    pub embed_in_ram: bool,
    /// GPU cache DMAs straight from the pinned expert records (no staging copy)
    pub direct_dma: bool,
    /// grouped FP8 prefill MoE (`prefillmoe`) for MoE calls with >= this many tokens (0 = off; hybrid + pinned store)
    pub prefill_moe_tokens: usize,
    /// prefill MoE: experts per streamed group and staging slots (experts) for streamed experts
    pub prefill_batch: usize,
    pub prefill_staging: usize,
    /// prefill MoE: cache prefetch hints per layer call for the most-used streamed experts
    pub prefill_warm: usize,
    /// prefill MoE: pre-stage the next layer's predicted experts during the dense part
    pub prefill_prestage: bool,
    /// layer-major prefill pass length (tokens per MoE call); <= chunk disables the prefill path
    pub prefill_chunk: usize,
    /// FP8 tensor-core GEMMs for the dense prefill projections
    pub prefill_fp8: bool,
    /// chunked (WY) Gated DeltaNet for prefill
    pub chunked_dn: bool,
    /// load a static hot set of this many experts per layer... (0 = off)
    pub verbose: bool,
    /// DeltaNet / conv state ring slots per sequence (rollback depth = ring - 1; MTP spec k needs ring >= k + 1).
    /// 2 halves the per-sequence linear-attention VRAM (round 3: many concurrent sequences, spec off).
    pub state_ring: usize,
    /// sequences of max_context the automatic RAM tier is sized for (round 3: concurrent long sequences;
    /// blocks that do not fit spill to NVMe and make decode synchronize on the selection)
    pub kv_seqs: usize,
    /// moe-kv RAM->VRAM promotions per layer step (None = moe-kv default 64; 0 = zero-copy reads only)
    pub kv_promote: Option<usize>,
    /// moe-kv per-sequence hot quota (hot_blocks / live sequences) against promotion thrash with many sequences
    /// (default on: only active while more than one sequence exists; 262K x B=4 fp8 65.6 -> 76.2 tok/s)
    pub kv_promote_quota: bool,
    /// MTP shadow pass in multi-sequence steps (see moe_core::ModelOptions::batch_mtp)
    pub batch_mtp: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            model_dir: std::env::var("MOE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8").into()).into(),
            attn: AttnKind::Sparse,
            moe: MoeKind::Hybrid,
            ngram: NgramKind::Nvme,
            store: StoreKind::Pinned,
            mtp: true,
            dense_fp8: true,
            vram_cache_gb: 9.0,
            draft_q4: true,
            expert_pack: crate::default_expert_pack().into(),
            engram_path: crate::default_engram().into(),
            engram_cache_mb: 1024,
            naive_slots: 512,
            predictors: "temporal".into(),
            cpu_p_threads: -1,
            cpu_e_threads: 0,
            cpu_p_only: false,
            cpu_spin_us: 20000,
            cpu_inline_tokens: 0,
            deferral: false,
            fast_moe_tokens: 8,
            dev_moe: true,
            pin_main: false,
            cpu_pin: false,
            fetch_min_tokens: 12,
            max_context: 1 << 17,
            kv_ram_gb: 0.0,
            kv_auto: true,
            kv_warm: true,
            prefill_multi: true,
            prefix_shared: true,
            kv_idx_fp8: None,
            kv_idx_shadow: 0,
            kv_idx_rerank: None,
            kv_format: moe_kv::KvFormat::Fp8,
            kv_idx_tq4: 0,
            kv_idx_host: false,
            hot_blocks: 6144,
            hot_auto: true,
            cache_auto: true,
            vram_target_gb: 0.0,
            vram_rest_gb: 2.75,
            warm_blocks: 2048,
            chunk: 512,
            trace: None,
            embed_in_ram: true,
            direct_dma: true,
            prefill_moe_tokens: 64,
            prefill_batch: 8,
            prefill_staging: 240,
            prefill_warm: 64,
            prefill_prestage: true,
            prefill_chunk: 8192,
            prefill_fp8: true,
            chunked_dn: true,
            verbose: true,
            state_ring: 5,
            kv_seqs: 1,
            kv_promote: None,
            kv_promote_quota: true,
            batch_mtp: true,
        }
    }
}

impl EngineOptions {
    /// The M1 baseline configuration (dense attention, naive MoE, mmap n-grams, checkpoint store).
    pub fn baseline() -> Self {
        Self { attn: AttnKind::Dense, moe: MoeKind::Naive, ngram: NgramKind::Mmap, store: StoreKind::Checkpoint, predictors: "none".into(), embed_in_ram: false, chunk: 256, ..Default::default() }
    }
}

// ───────────────────────── WeightSource overlay (RAM copies of selected tensors) ─────────────────────────

/// Serves selected tensors (embed_tokens) from owned RAM, everything else from the checkpoint mmap.
pub struct OverlayWs {
    inner: Arc<SafeTensorsDir>,
    owned: HashMap<String, (DType, Vec<usize>, Vec<u8>)>,
}

impl OverlayWs {
    pub fn new(inner: Arc<SafeTensorsDir>, names: &[String]) -> Result<Self> {
        let mut owned = HashMap::new();
        for n in names {
            let t = inner.tensor(n).ok_or_else(|| anyhow!("overlay: no tensor {n}"))?;
            owned.insert(n.clone(), (t.dtype, t.shape.clone(), t.bytes.to_vec()));
        }
        Ok(Self { inner, owned })
    }
    pub fn owned_bytes(&self) -> usize {
        self.owned.values().map(|v| v.2.len()).sum()
    }
}

impl WeightSource for OverlayWs {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        if let Some((d, s, b)) = self.owned.get(name) {
            return Some(TensorView { dtype: *d, shape: s.clone(), bytes: b });
        }
        self.inner.tensor(name)
    }
    fn names(&self) -> Vec<String> {
        self.inner.names()
    }
    fn config(&self) -> &TextConfig {
        self.inner.config()
    }
}

// ───────────────────────── the engine ─────────────────────────

pub struct MoeEngine {
    pub model: Qwen4Model,
    pub opts: EngineOptions,
    pub cache: Option<SharedCache>,
    pub moe_probe: Arc<Mutex<MoeProbe>>,
    pub attn_probe: Arc<Mutex<AttnProbe>>,
    pub step: Arc<Mutex<StepCtx>>,
    pub draft: Option<DraftTokenPredictor>,
    pub engram: Option<Arc<moe_engram::EngramStore>>,
    pub store: Option<Arc<PinnedExpertStore>>,
    /// the attention implementation (also owned by the model through `SharedAttn`)
    pub split: Option<Arc<Mutex<SplitAttention>>>,
    pub load_seconds: f64,
    pub log: Vec<String>,
    /// token history per sequence (for early n-gram row prefetch)
    hist: HashMap<SeqId, Vec<u32>>,
    pinned_thread: Option<std::thread::ThreadId>,
    /// prefix cache (CLI / benchmarks): every `new_seq` loads this persisted prefix; the first `forward` of
    /// such a sequence may pass the whole prompt, and only the tokens after the cached prefix are run
    pub adopt_prefix: Option<PathBuf>,
    /// MOE_SERVE_DEBUG bookkeeping of forward_batch (steps, (snapshot, start, rows))
    dbg_batch: (usize, Option<(crate::report::Snap, std::time::Instant, usize)>),
    adopted: std::collections::HashSet<SeqId>,
    /// round 3: set during multi-sequence decode steps (temporal predictor: rows are independent sequences)
    multi_seq: Arc<std::sync::atomic::AtomicBool>,
}

fn note(log: &mut Vec<String>, verbose: bool, s: String) {
    if verbose {
        let (_, private) = crate::report::process_memory();
        eprintln!("[moe] {s}   [private {:.2} GB]", private as f64 / 1e9);
    }
    log.push(s);
}

impl MoeEngine {
    pub fn load(o: EngineOptions) -> Result<Self> {
        let mut o = o;
        let t0 = Instant::now();
        let mut log = Vec::new();
        let v = o.verbose;
        cuda::set_device(0)?;
        let st = Arc::new(SafeTensorsDir::open(&o.model_dir)?);
        let cfg = st.config().clone();
        let embed_name = st.names().into_iter().find(|n| n.ends_with("embed_tokens.weight") && !n.contains("visual") && !n.starts_with("mtp")).ok_or_else(|| anyhow!("no embed_tokens"))?;
        let ws: Arc<dyn WeightSource> = if o.embed_in_ram {
            let ov = OverlayWs::new(st.clone(), &[embed_name])?;
            note(&mut log, v, format!("embed_tokens copied to RAM ({:.2} GB)", ov.owned_bytes() as f64 / 1e9));
            Arc::new(ov)
        } else {
            st.clone()
        };
        let stream = Stream::new()?;
        let fmt = if o.dense_fp8 { DenseFormat::Fp8 } else { DenseFormat::Bf16 };
        let mopts = ModelOptions { dense: fmt, lm_head: fmt, chunk: o.chunk, naive_slots: o.naive_slots, mtp: o.mtp, prefill_chunk: o.prefill_chunk, prefill_fp8: o.prefill_fp8, chunked_deltanet: o.chunked_dn, dev_moe: o.dev_moe, state_ring: o.state_ring, batch_mtp: o.batch_mtp, ..Default::default() };
        let nl = cfg.num_hidden_layers;

        // ---- attention ----
        let attn_probe = Arc::new(Mutex::new(AttnProbe::default()));
        let split: SplitAttention = match o.attn {
            AttnKind::Dense => {
                let d = DenseAttentionBaseline::new(ws.as_ref(), fmt, o.chunk, &stream)?;
                SplitAttention::new(AttnImpl::Other(Box::new(d)), None, nl, attn_probe.clone())
            }
            AttnKind::Sparse => {
                let layers: Vec<usize> = (0..nl).filter(|&l| cfg.is_full_attention(l)).collect();
                // blocks of one layer at max_context
                let per_layer = o.max_context.div_ceil(moe_kv::tier::BT);
                if o.hot_auto {
                    // the whole KV of one max_context sequence in VRAM (+1/64 and 16 blocks for decode) when it takes
                    // at most 30 % of the VRAM target; sparse selections spread over the whole context, so blocks
                    // left in pinned RAM are read zero-copy over PCIe on every step
                    let nm = layers.len().max(1);
                    let want = per_layer * nm + per_layer * nm / 64 + 16;
                    let (_, total) = moe_api::cuda::mem_info()?;
                    let target = vram_target(&o, total);
                    let cap = (target as f64 * 0.30) as usize / o.kv_format.hot_bytes();
                    o.hot_blocks = if want <= cap { want } else { cap.max(6144) };
                }
                let warm_bytes = o.kv_format.hot_bytes(); // RAM tier block = the hot block of the K/V format
                let warm = if o.kv_ram_gb > 0.0 {
                    ((o.kv_ram_gb * 1e9) as usize / warm_bytes).max(64)
                } else if o.kv_auto {
                    // the whole context in pinned RAM (HOT part only; raw indexer keys go to NVMe), unless
                    // that would leave less than 2.5 GB of physical RAM free once the expert pack is loaded (1M measured: 12.4 GB
                    // still available after decode with a 4 GB reserve, but 16.7K blocks short of the whole context)
                    let nm = layers.len().max(1);
                    let want = per_layer * nm * o.kv_seqs.max(1);
                    let pack = if o.store == StoreKind::Pinned { std::fs::metadata(&o.expert_pack).map(|m| m.len()).unwrap_or(0) } else { 0 };
                    let reserve = pack + ((o.engram_cache_mb as u64) << 20) + (5u64 << 29);
                    let (avail, _) = crate::report::system_memory();
                    // main layers + the MTP layer (one more layer's share)
                    let cap = (avail.saturating_sub(reserve) as usize / warm_bytes) * nm / (nm + 1);
                    if want > cap {
                        note(&mut log, v, format!("KV: RAM tier capped at {cap} blocks ({:.1} GB) of {want} wanted (available RAM): the rest of the context spills to NVMe", (cap * warm_bytes) as f64 / 1e9));
                    }
                    want.min(cap).max(o.warm_blocks)
                } else {
                    o.warm_blocks
                };
                let kv = moe_kv::KvOptions {
                    max_context: o.max_context,
                    dense_fp8: o.dense_fp8,
                    // exact (bf16) indexer keys up to 2M context, FP8 beyond (M5 recommendation)
                    idx_fp8: o.kv_idx_fp8.unwrap_or(o.max_context > (1 << 21)),
                    hot_blocks: o.hot_blocks,
                    warm_blocks: warm,
                    warm_chunk_blocks: warm.clamp(1, 2048),
                    chunk: o.chunk.min(512),
                    idx_shadow: o.kv_idx_shadow,
                    idx_rerank: o.kv_idx_rerank.unwrap_or(o.max_context <= (1 << 20)),
                    kv_format: o.kv_format,
                    idx_tq4: o.kv_idx_tq4 == 1,
                    idx_copy_tq4: o.kv_idx_tq4 == 2,
                    idx_host: o.kv_idx_host,
                    promote_per_step: o.kv_promote.unwrap_or(moe_kv::KvOptions::default().promote_per_step),
                    promote_quota: o.kv_promote_quota,
                    ..Default::default()
                };
                note(&mut log, v, format!("KV: max_context {}, format {}, hot {} blocks, warm {} blocks ({:.1} GB RAM), idx_fp8 {}, idx_rerank {}, idx_tq4 {}, idx_host {}", kv.max_context, kv.kv_format, kv.hot_blocks, kv.warm_blocks, (kv.warm_blocks * warm_bytes) as f64 / 1e9, kv.idx_fp8, kv.idx_rerank && !kv.idx_fp8, o.kv_idx_tq4, kv.idx_host));
                let main = moe_kv::SparseAttention::new(ws.as_ref(), &layers, kv.clone()).context("SparseAttention (main layers)")?;
                let mtp = if o.mtp {
                    // one layer: a tenth of the hot pool, the warm tier sized like one main layer's share
                    let mw = (warm / layers.len().max(1) + 64).max(64);
                    let k2 = moe_kv::KvOptions { hot_blocks: (o.hot_blocks / layers.len().max(1) + 32).max(64), warm_blocks: mw, warm_chunk_blocks: mw.clamp(1, 2048), idx_shadow: 0, ..kv };
                    Some(AttnImpl::Sparse(moe_kv::SparseAttention::new(ws.as_ref(), &[nl], k2).context("SparseAttention (MTP layer)")?))
                } else {
                    None
                };
                SplitAttention::new(AttnImpl::Sparse(main), mtp, nl, attn_probe.clone())
            }
        };
        let split = Arc::new(Mutex::new(split));
        let attn: Box<dyn FullAttention> = Box::new(SharedAttn(split.clone()));

        // ---- expert store ----
        let mut pinned: Option<Arc<PinnedExpertStore>> = None;
        let store: Arc<dyn ExpertStore> = match o.store {
            StoreKind::Pinned => {
                let mut p = PinnedExpertStore::open(&o.expert_pack, true).with_context(|| format!("expert pack {} (build it with moe-pack)", o.expert_pack.display()))?;
                p.direct_dma = o.direct_dma;
                let p = Arc::new(p);
                note(&mut log, v, format!("expert pack {:.2} GB read in {:.1}s ({:.2} GB/s), cudaHostRegister {:.1}s", p.bytes() as f64 / 1e9, p.load_seconds, p.bytes() as f64 / 1e9 / p.load_seconds, p.pin_seconds));
                pinned = Some(p.clone());
                p
            }
            StoreKind::Checkpoint => Arc::new(CheckpointExpertStore::new(st.clone())?),
        };
        let kern = Arc::new(CudaExpertKernels::new(cfg.hidden_size, cfg.moe_intermediate_size)?);

        // ---- MoE ----
        let moe_probe = Arc::new(Mutex::new(MoeProbe::default()));
        let multi_seq = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let step = Arc::new(Mutex::new(StepCtx::default()));
        let mut draft = None;
        let mut cache_h = None;
        let mut fast = None;
        let mut dev_cpu = None;
        let inner = match o.moe {
            MoeKind::Naive => MoeInner::Other(Box::new(NaiveMoeLayer::new(store.clone(), kern.clone(), o.naive_slots)?)),
            MoeKind::Hybrid => {
                let layout = store.layout();
                // the int4 draft head comes out of the cache budget (same VRAM total as without it)
                let q4 = if o.draft_q4 && o.mtp && o.dense_fp8 { cfg.vocab_size * cfg.hidden_size * 17 / 32 } else { 0 };
                let budget = if o.cache_auto {
                    // fill VRAM up to the target: what is in use now (context, KV, other processes) + what the model
                    // allocates later (dense weights, workspaces, the int4 draft head) stays out of the cache
                    let (free, total) = moe_api::cuda::mem_info()?;
                    let used = total - free;
                    let rest = (o.vram_rest_gb * 1e9) as usize + q4;
                    let b = vram_target(&o, total).saturating_sub(used + rest);
                    note(&mut log, v, format!("VRAM auto: target {:.2} GB, in use {:.2} GB, reserved for the model {:.2} GB -> expert cache {:.2} GB", vram_target(&o, total) as f64 / 1e9, used as f64 / 1e9, rest as f64 / 1e9, b as f64 / 1e9));
                    o.vram_cache_gb = b as f64 / (1u64 << 30) as f64;
                    b
                } else {
                    ((o.vram_cache_gb * (1u64 << 30) as f64) as usize).saturating_sub(q4)
                };
                let cc = CacheConfig::from_vram_budget(budget, &layout);
                let slots = cc.capacity_slots;
                let cache = SharedCache::new(GpuExpertCache::new(store.clone(), cc)?);
                note(&mut log, v, format!("GPU expert cache: {slots} slots ({:.2} GB)", (slots * layout.total) as f64 / 1e9));
                if o.cpu_p_only && o.cpu_e_threads == 0 {
                    let n = unsafe { moe_cpu::ffi::moe_cpu_restrict_to_pcores() };
                    if n > 0 {
                        note(&mut log, v, format!("process restricted to the {n} logical processors of the P-cores"));
                    }
                }
                let n_p = crate::report::p_cores().len() as i32;
                let p_only = o.cpu_p_only && o.cpu_e_threads == 0 && n_p > 2;
                let p_threads = if p_only && (o.cpu_p_threads < 0 || o.cpu_p_threads > n_p - 2) {
                    n_p - 2
                } else if o.pin_main && n_p > 1 && (o.cpu_p_threads < 0 || o.cpu_p_threads >= n_p) { n_p - 1 } else { o.cpu_p_threads };
                let cpu = Arc::new(CpuBackend::new(CpuWeights::Fp8(store.clone()), &CpuBackendConfig { p_threads, e_threads: o.cpu_e_threads, spin_us: o.cpu_spin_us, pin: o.cpu_pin, ..Default::default() })?);
                let info = cpu.pool_info();
                note(&mut log, v, format!("CPU backend (FP8-direct): {info:?}"));
                let policy = if o.fetch_min_tokens == 0 { MissPolicy::Cpu } else { MissPolicy::FetchIfTokensAtLeast(o.fetch_min_tokens) };
                if o.fast_moe_tokens > 0 && !o.deferral {
                    fast = Some(crate::fastmoe::FastMoe::new(cache.clone(), kern.clone(), cpu.clone(), cfg.hidden_size, o.fast_moe_tokens)?);
                    dev_cpu = Some(cpu.clone());
                }
                let cpu_be: Arc<dyn CpuExpertBackend> = if o.cpu_inline_tokens > 0 { Arc::new(InlineSmallCpu { inner: cpu, max_inline_tokens: o.cpu_inline_tokens }) } else { cpu };
                let h = HybridMoeLayer::new(Box::new(cache.clone()), kern.clone(), cpu_be, cfg.hidden_size, HybridConfig { policy, deferral: o.deferral })?;
                cache_h = Some(cache);
                MoeInner::Hybrid(h)
            }
        };
        let mut pm = PredictiveMoe::new(inner, cache_h.clone(), step.clone(), moe_probe.clone());
        pm.flush_after = vec![nl - 1, nl];
        pm.fast = fast;
        if let (Some(c), Some(p)) = (&cache_h, &pinned)
            && o.prefill_moe_tokens > 0
            && !o.deferral
        {
            let mut pf = crate::prefillmoe::PrefillMoe::new(c.clone(), p.clone(), o.prefill_moe_tokens, o.prefill_batch, o.prefill_staging)?;
            pf.warm_per_layer = o.prefill_warm;
            pf.prestage = o.prefill_prestage;
            note(&mut log, v, format!("prefill MoE: grouped FP8 GEMM for calls >= {} tokens, staging up to {:.0} MB (sized at first use)", o.prefill_moe_tokens, pf.staging_bytes() as f64 / 1e6));
            pm.prefill = Some(pf);
        }
        if cache_h.is_some() && o.predictors != "none" {
            let mut comb = CombinedPredictor::new(32);
            if o.predictors == "all" || o.predictors == "cross" {
                let w = CrossLayerWeights::from_weight_source(ws.as_ref(), false, &stream)?;
                comb = comb.with(CrossLayerPredictor::new(CrossLayerConfig::from_text_config(&cfg), w)?, 1.0);
            }
            if o.predictors == "all" || o.predictors == "temporal" {
                comb = comb.with(TemporalPredictor::new(nl + 1, 2).with_multi_seq_flag(multi_seq.clone()), 0.5);
            }
            if o.predictors == "all" && o.mtp {
                let d = DraftTokenPredictor::new(nl + 1, 2, 1 << 16);
                comb = comb.with(d.clone(), 0.7);
                draft = Some(d);
            }
            note(&mut log, v, format!("predictors: {} ({} parts)", o.predictors, comb.len()));
            pm.hooks.lock().predictor = Some(Box::new(comb));
        }
        if let Some(t) = &o.trace {
            pm.start_trace(t, &cfg)?;
        }
        if o.dev_moe
            && !o.predictors.contains("all")
            && !o.predictors.contains("cross")
            && let (Some(c), Some(cpu)) = (&cache_h, dev_cpu)
        {
            let d = crate::devmoe::DevMoe::new(c.clone(), pm.hooks.clone(), cpu, nl + 1, cfg.num_experts, cfg.num_experts_per_tok, o.fast_moe_tokens.min(8))?;
            note(&mut log, v, format!("device-side expert dispatch for decode calls <= {} tokens", d.max_t));
            pm.dev = Some(d);
        }

        // ---- n-gram store ----
        let mut engram = None;
        let ngram: Option<Arc<dyn NgramStore>> = match (cfg.ple_layer_ids.first(), o.ngram) {
            (None, _) => None,
            (Some(&l1), NgramKind::Mmap) => Some(Arc::new(MmapNgramStore::new(ws.clone(), l1 - 1, mopts.seed)?)),
            (Some(&l1), NgramKind::Nvme) => {
                let ok = moe_engram::store::read_header(&o.engram_path).map(|h| h.complete == 1).unwrap_or(false);
                if ok {
                    let e = Arc::new(moe_engram::EngramStore::open(moe_engram::EngramStoreConfig { cache_bytes: o.engram_cache_mb << 20, ..moe_engram::EngramStoreConfig::new(&o.engram_path) })?);
                    note(&mut log, v, format!("n-gram table: EngramStore {} (cache {} MB)", o.engram_path.display(), o.engram_cache_mb));
                    engram = Some(e.clone());
                    Some(e)
                } else {
                    note(&mut log, v, format!("n-gram table {} missing/incomplete: falling back to mmap", o.engram_path.display()));
                    Some(Arc::new(MmapNgramStore::new(ws.clone(), l1 - 1, mopts.seed)?))
                }
            }
        };

        let mut model = Qwen4Model::new(ws, attn, Box::new(pm), ngram, mopts, stream)?;
        if o.draft_q4 && o.mtp && o.dense_fp8 {
            model.set_draft_q4(true)?;
            note(&mut log, v, "MTP drafts: int4 lm_head copy (0.27 GB VRAM; verification stays FP8)".to_string());
        }
        let load_seconds = t0.elapsed().as_secs_f64();
        note(&mut log, v, format!("loaded in {load_seconds:.1}s; dense weights {:.2} GB VRAM", model.dense_weight_bytes() as f64 / 1e9));
        Ok(Self { model, opts: o, cache: cache_h, moe_probe, attn_probe, step, draft, engram, store: pinned, split: Some(split), load_seconds, log, hist: HashMap::new(), pinned_thread: None, adopt_prefix: None, adopted: Default::default(), multi_seq, dbg_batch: (0, None) })
    }

    /// Warm up the sequence's KV tiers (sparse attention): NVMe-only blocks into free RAM slots, recent
    /// blocks into free VRAM slots. Returns a summary line (None for dense attention).
    pub fn warm_kv(&mut self, seq: SeqId) -> Result<Option<String>> {
        let (Some(sp), AttnKind::Sparse) = (&self.split, self.opts.attn) else { return Ok(None) };
        let Some((a, b)) = self.model.attn_seqs(seq) else { bail!("unknown seq {seq}") };
        let (r1, r2) = sp.lock().warm_up(a, b, self.model.stream())?;
        let left = sp.lock().cold_blocks(a, b);
        let mut s = format!(
            "KV warm-up {:.2}s: {} blocks NVMe->RAM ({:.2} GB), {} -> VRAM, {} still on NVMe",
            r1.seconds + r2.as_ref().map_or(0.0, |r| r.seconds),
            r1.loaded + r2.as_ref().map_or(0, |r| r.loaded),
            (r1.bytes + r2.as_ref().map_or(0, |r| r.bytes)) as f64 / 1e9,
            r1.promoted + r2.as_ref().map_or(0, |r| r.promoted),
            left
        );
        if left > 0 {
            s.push_str(" (RAM tier too small: decode reads NVMe on the critical path; raise --kv-ram-gb)");
        }
        Ok(Some(s))
    }

    /// Engine prefix cache: persist everything needed to continue `seq` later (model state + main / MTP KV)
    /// to `<base>.state`, `<base>.main.kv`, `<base>.mtp.kv`.
    pub fn persist_prefix(&mut self, seq: SeqId, base: &std::path::Path) -> Result<()> {
        let Some(sp) = &self.split else { bail!("no attention handle") };
        let Some((a, b)) = self.model.attn_seqs(seq) else { bail!("unknown seq {seq}") };
        let st = self.model.export_seq(seq)?;
        std::fs::write(base.with_extension("state"), &st)?;
        sp.lock().persist_pair(a, b, base)?;
        Ok(())
    }

    /// Load a prefix written by `persist_prefix` as a new sequence (KV blocks referenced in place in the
    /// files, then warmed into RAM/VRAM if `kv_warm`). The files must stay until the sequence is freed.
    pub fn load_prefix(&mut self, base: &std::path::Path) -> Result<SeqId> {
        let Some(sp) = self.split.clone() else { bail!("no attention handle") };
        let st = std::fs::read(base.with_extension("state")).with_context(|| format!("{}", base.with_extension("state").display()))?;
        let (a, b) = sp.lock().load_pair(base, self.opts.prefix_shared)?;
        let seq = self.model.import_seq(a, b, &st)?;
        let toks = {
            let n = self.model.seq_len(seq);
            let mut v = Vec::with_capacity(n);
            // token history for the n-gram prefetch: from the state blob (export_seq layout)
            let hl = u64::from_le_bytes(st[..8].try_into()?) as usize;
            v.extend_from_slice(bytemuck::cast_slice::<u8, u32>(&st[8 + hl..8 + hl + n * 4]));
            v
        };
        self.hist.insert(seq, toks);
        if self.opts.kv_warm
            && let Some(s) = self.warm_kv(seq)?
        {
            note(&mut self.log, self.opts.verbose, s);
        }
        Ok(seq)
    }

    /// `forward` / `forward_mm` (the n-gram history gets the token ids, placeholders included, as HF's PLE).
    fn forward_any(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool, mm: Option<&MmInput<'_>>) -> Result<ForwardOut> {
        self.forward_gen(seq, tokens, all_logits, mm, false).map(|r| r.0)
    }

    /// `forward_any`; `greedy`: device argmax of every row (returned), no logits.
    fn forward_gen(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool, mm: Option<&MmInput<'_>>, greedy: bool) -> Result<(ForwardOut, Vec<u32>)> {
        if tokens.len() <= 8 {
            // decode: give the prefill staging pool back (the next prefill re-allocates it)
            let n = self.model.trim_moe()?;
            if n > 0 && self.opts.verbose {
                eprintln!("[engine] released {:.0} MB of prefill staging VRAM for decode", n as f64 / 1e6);
            }
        }
        let mut tokens = tokens;
        if self.adopted.remove(&seq) && mm.is_none() {
            // first forward on a sequence loaded from `adopt_prefix`: skip the cached part of the prompt
            let h = &self.hist[&seq];
            if tokens.len() > h.len() && tokens[..h.len()] == h[..] {
                tokens = &tokens[h.len()..];
            } else {
                bail!("prompt does not extend the cached prefix ({} tokens)", h.len());
            }
        }
        if self.opts.attn == AttnKind::Sparse {
            let len = self.model.seq_len(seq);
            anyhow::ensure!(
                len + tokens.len() <= self.opts.max_context,
                "sequence would exceed --max-context {} ({} cached + {} new tokens)",
                self.opts.max_context,
                len,
                tokens.len()
            );
        }
        if self.opts.pin_main && self.opts.moe == MoeKind::Hybrid && self.pinned_thread != Some(std::thread::current().id()) {
            // the driving thread (CLI main thread, or M6's engine thread) gets the P-core M2's pool left free
            if let Some(&c) = crate::report::p_cores().last() {
                crate::report::pin_current_thread(c);
            }
            self.pinned_thread = Some(std::thread::current().id());
        }
        {
            let mut s = self.step.lock();
            s.tokens.clear();
            s.tokens.extend_from_slice(tokens);
            s.new_step = true;
        }
        // the previous forward's device-dispatch bookkeeping was drained by its device_flush
        self.multi_seq.store(false, std::sync::atomic::Ordering::Relaxed);
        if let Some(h) = self.hist.get_mut(&seq) {
            let pos0 = h.len();
            h.extend_from_slice(tokens);
            // start the NVMe reads of this step's n-gram rows now; PLE (decoder layer 1) waits for them later
            if let Some(e) = &self.engram {
                e.prefetch(h, pos0, tokens.len());
            }
        }
        let mut am = Vec::new();
        // MOE_SERVE_DEBUG=1: engine-side breakdown of every prefill forward (>= 64 tokens)
        static PDBG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let pdbg = *PDBG.get_or_init(|| std::env::var("MOE_SERVE_DEBUG").is_ok_and(|v| v != "0")) && tokens.len() >= 64;
        let snap0 = pdbg.then(|| (crate::report::Snap::take(self), Instant::now(), self.model.seq_len(seq)));
        let r = match mm {
            Some(m) => self.model.forward_mm(seq, m, all_logits),
            None if greedy => self.model.forward_argmax(seq, tokens).map(|(a, h)| {
                am = a;
                ForwardOut { logits: Vec::new(), n_out: tokens.len(), last_hidden: h }
            }),
            None => self.model.forward(seq, tokens, all_logits),
        };
        if r.is_ok() && self.opts.kv_warm && tokens.len() >= 4096 && self.opts.attn == AttnKind::Sparse {
            // long prefill: bring spilled blocks back to RAM and the most recent ones to VRAM before decode
            if let Some(s) = self.warm_kv(seq)? {
                note(&mut self.log, self.opts.verbose, s);
            }
        }
        if let Some((s0, t0, l0)) = snap0 {
            let dt = t0.elapsed().as_secs_f64();
            let s1 = crate::report::Snap::take(self);
            eprintln!("[engine] prefill {} tokens at pos {l0} in {:.3}s | {}", tokens.len(), dt, s1.delta(&s0).summary(dt, tokens.len()));
        }
        if r.is_err() {
            let n = self.model.seq_len(seq);
            if let Some(h) = self.hist.get_mut(&seq) {
                h.truncate(n);
            }
        }
        r.map(|o| (o, am))
    }

    /// Greedy chained MTP draft with a device argmax (see `Qwen4Model::mtp_draft_argmax`).
    pub fn mtp_draft_argmax(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(u32, Hidden)> {
        let (t, h) = self.model.mtp_draft_argmax(seq, hidden, next_token)?;
        if let Some(d) = &self.draft {
            d.set_draft_tokens(&[(t, 0.8)]);
        }
        Ok((t, h))
    }

    /// Round 3: one decode step over several sequences (see `Qwen4Model::forward_batch`): every item appends
    /// its tokens (total rows <= `moe_core::MAX_BATCH_ROWS`); dense weights and the union of the routed experts
    /// are read once for all rows. The n-gram history / prefetch and the predictor step context cover all
    /// sequences.
    pub fn forward_batch(&mut self, items: &[moe_core::BatchItem<'_>], mode: moe_core::BatchOutMode) -> Result<moe_core::BatchOut> {
        for it in items {
            if self.adopted.contains(&it.seq) {
                bail!("forward_batch: sequence {} still has to consume its adopted prefix (use forward first)", it.seq);
            }
            if self.opts.attn == AttnKind::Sparse {
                let len = self.model.seq_len(it.seq);
                anyhow::ensure!(len + it.tokens.len() <= self.opts.max_context, "sequence {} would exceed --max-context {}", it.seq, self.opts.max_context);
            }
        }
        {
            let mut s = self.step.lock();
            s.tokens.clear();
            for it in items {
                s.tokens.extend_from_slice(it.tokens);
            }
            s.new_step = true;
        }
        for it in items {
            if let Some(h) = self.hist.get_mut(&it.seq) {
                let pos0 = h.len();
                h.extend_from_slice(it.tokens);
                if let Some(e) = &self.engram {
                    e.prefetch(h, pos0, it.tokens.len());
                }
            }
        }
        self.multi_seq.store(items.len() > 1, std::sync::atomic::Ordering::Relaxed);
        // MOE_SERVE_DEBUG=1: engine-side summary (cache hits, CPU wait, attention) every 32 batched steps
        static DBG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dbg = *DBG.get_or_init(|| std::env::var("MOE_SERVE_DEBUG").is_ok_and(|v| v != "0"));
        if dbg && self.dbg_batch.0 == 0 {
            self.dbg_batch.1 = Some((crate::report::Snap::take(self), std::time::Instant::now(), 0));
        }
        let r = self.model.forward_batch(items, mode);
        if dbg {
            self.dbg_batch.0 += 1;
            if let Some((_, _, rows)) = self.dbg_batch.1.as_mut() {
                *rows += items.len();
            }
            if self.dbg_batch.0 >= 32 {
                if let Some((s0, t0, rows)) = self.dbg_batch.1.take() {
                    let dt = t0.elapsed().as_secs_f64();
                    let s1 = crate::report::Snap::take(self);
                    eprintln!("[engine] 32 batched steps, {rows} rows in {:.2}s ({:.1} ms/step) | {}", dt, 1e3 * dt / 32.0, s1.delta(&s0).summary(dt, rows));
                }
                self.dbg_batch.0 = 0;
            }
        }
        if r.is_err() {
            for it in items {
                let n = self.model.seq_len(it.seq);
                if let Some(h) = self.hist.get_mut(&it.seq) {
                    h.truncate(n);
                }
            }
        }
        r
    }

    /// Round 3b: prefill several sequences in one pass (see `Qwen4Model::forward_prefill_multi`): the routed
    /// experts of every layer are streamed once for all prompts. Returns the last-row logits per item.
    pub fn forward_prefill_multi(&mut self, items: &[moe_core::BatchItem<'_>]) -> Result<Vec<Vec<f32>>> {
        for it in items {
            if self.adopted.contains(&it.seq) {
                bail!("forward_prefill_multi: sequence {} still has to consume its adopted prefix (use forward first)", it.seq);
            }
            if self.opts.attn == AttnKind::Sparse {
                let len = self.model.seq_len(it.seq);
                anyhow::ensure!(len + it.tokens.len() <= self.opts.max_context, "sequence {} would exceed --max-context {}", it.seq, self.opts.max_context);
            }
        }
        if self.opts.pin_main && self.opts.moe == MoeKind::Hybrid && self.pinned_thread != Some(std::thread::current().id()) {
            if let Some(&c) = crate::report::p_cores().last() {
                crate::report::pin_current_thread(c);
            }
            self.pinned_thread = Some(std::thread::current().id());
        }
        {
            let mut s = self.step.lock();
            s.tokens.clear();
            for it in items {
                s.tokens.extend_from_slice(it.tokens);
            }
            s.new_step = true;
        }
        for it in items {
            if let Some(h) = self.hist.get_mut(&it.seq) {
                let pos0 = h.len();
                h.extend_from_slice(it.tokens);
                if let Some(e) = &self.engram {
                    e.prefetch(h, pos0, it.tokens.len());
                }
            }
        }
        self.multi_seq.store(false, std::sync::atomic::Ordering::Relaxed);
        static PDBG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let pdbg = *PDBG.get_or_init(|| std::env::var("MOE_SERVE_DEBUG").is_ok_and(|v| v != "0"));
        let ntok: usize = items.iter().map(|i| i.tokens.len()).sum();
        let snap0 = pdbg.then(|| (crate::report::Snap::take(self), Instant::now()));
        let r = self.model.forward_prefill_multi(items);
        if let Some((s0, t0)) = snap0 {
            let dt = t0.elapsed().as_secs_f64();
            let s1 = crate::report::Snap::take(self);
            eprintln!("[engine] prefill pass: {} sequences, {ntok} tokens in {:.3}s | {}", items.len(), dt, s1.delta(&s0).summary(dt, ntok));
        }
        if r.is_err() {
            for it in items {
                let n = self.model.seq_len(it.seq);
                if let Some(h) = self.hist.get_mut(&it.seq) {
                    h.truncate(n);
                }
            }
        }
        r
    }

    /// Device bytes the model keeps per sequence (DeltaNet / conv state rings, hidden history).
    pub fn seq_state_bytes(&self) -> usize {
        self.model.seq_state_bytes()
    }

    /// Wait until the cache's background prefetches are done (benchmark hygiene).
    pub fn quiesce(&self) {
        if let Some(c) = &self.cache {
            let _ = c.0.lock().wait_idle(std::time::Duration::from_secs(2));
        }
    }
}

impl CausalLm for MoeEngine {
    fn config(&self) -> &TextConfig {
        self.model.config()
    }
    fn new_seq(&mut self) -> Result<SeqId> {
        if let Some(p) = self.adopt_prefix.clone() {
            let t = Instant::now();
            let s = self.load_prefix(&p)?;
            note(&mut self.log, self.opts.verbose, format!("prefix {} loaded: {} tokens in {:.2}s", p.display(), self.model.seq_len(s), t.elapsed().as_secs_f64()));
            self.adopted.insert(s);
            return Ok(s);
        }
        let s = self.model.new_seq()?;
        self.hist.insert(s, Vec::new());
        Ok(s)
    }
    fn free_seq(&mut self, seq: SeqId) {
        self.adopted.remove(&seq);
        self.hist.remove(&seq);
        self.model.free_seq(seq)
    }
    fn forward(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool) -> Result<ForwardOut> {
        self.forward_any(seq, tokens, all_logits, None)
    }
    fn forward_mm(&mut self, seq: SeqId, input: &MmInput<'_>, all_logits: bool) -> Result<ForwardOut> {
        self.forward_any(seq, input.tokens, all_logits, Some(input))
    }
    fn rope_delta(&self, seq: SeqId) -> i64 {
        self.model.rope_delta(seq)
    }
    fn set_rope_delta(&mut self, seq: SeqId, delta: i64) -> Result<()> {
        self.model.set_rope_delta(seq, delta)
    }
    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        self.model.truncate(seq, len)?;
        if let Some(h) = self.hist.get_mut(&seq) {
            h.truncate(len);
        }
        Ok(())
    }
    fn seq_len(&self, seq: SeqId) -> usize {
        self.model.seq_len(seq)
    }
    fn mtp_draft(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<Vec<f32>> {
        self.model.mtp_draft(seq, hidden, next_token)
    }
    fn hint_experts(&mut self, hints: &[(ExpertId, f32)]) {
        if let Some(c) = &mut self.cache {
            c.prefetch(hints);
        }
    }
    fn forward_argmax(&mut self, seq: SeqId, tokens: &[u32]) -> Result<(Vec<u32>, Hidden)> {
        crate::boost_thread("MOE_HOST_PRIO", 0);
        let (o, am) = self.forward_gen(seq, tokens, true, None, true)?;
        Ok((am, o.last_hidden))
    }
}

impl moe_serve::SpecLm for MoeEngine {
    fn mtp_draft_chain(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(Vec<f32>, Option<Hidden>)> {
        let (logits, h) = self.model.mtp_draft_chain(seq, hidden, next_token)?;
        if let Some(d) = &self.draft {
            let am = argmax(&logits);
            d.set_draft_tokens(&[(am, 0.8)]);
        }
        Ok((logits, Some(h)))
    }
    fn mtp_draft_argmax(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(u32, Option<Hidden>)> {
        let (t, h) = MoeEngine::mtp_draft_argmax(self, seq, hidden, next_token)?;
        Ok((t, Some(h)))
    }
    fn mtp_draft_argmax_p(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(u32, Option<Hidden>, f32)> {
        self.model.set_want_draft_p(true);
        let (t, h) = MoeEngine::mtp_draft_argmax(self, seq, hidden, next_token)?;
        Ok((t, Some(h), self.model.last_draft_p()))
    }
    fn max_batch_rows(&self) -> usize {
        moe_core::MAX_BATCH_ROWS
    }
    fn forward_batch(&mut self, items: &[(SeqId, &[u32])], logits: bool) -> Result<moe_serve::spec::BatchStep> {
        let bi: Vec<moe_core::BatchItem> = items.iter().map(|&(seq, tokens)| moe_core::BatchItem { seq, tokens }).collect();
        let mode = if logits { moe_core::BatchOutMode::Logits } else { moe_core::BatchOutMode::Argmax };
        let o = MoeEngine::forward_batch(self, &bi, mode)?;
        let hidden = items.iter().map(|&(seq, _)| self.model.seq_hidden(seq)).collect();
        Ok(moe_serve::spec::BatchStep { rows: o.rows, logits: o.logits, argmax: o.argmax, hidden })
    }
    fn seq_hidden(&self, seq: SeqId) -> Option<Hidden> {
        self.model.seq_hidden(seq)
    }
    fn max_prefill_rows(&self) -> usize {
        if self.opts.prefill_multi { self.model.max_prefill_rows() } else { 0 }
    }
    fn forward_prefill_multi(&mut self, items: &[(SeqId, &[u32])]) -> Result<Vec<ForwardOut>> {
        let bi: Vec<moe_core::BatchItem> = items.iter().map(|&(seq, tokens)| moe_core::BatchItem { seq, tokens }).collect();
        let logits = MoeEngine::forward_prefill_multi(self, &bi)?;
        items
            .iter()
            .zip(logits)
            .map(|(&(seq, _), l)| {
                let h = self.model.seq_hidden(seq).ok_or_else(|| anyhow::anyhow!("sequence {seq} has no hidden state after prefill"))?;
                Ok(ForwardOut { logits: l, n_out: 1, last_hidden: h })
            })
            .collect()
    }
    fn max_rollback(&self) -> usize {
        // a verify of k+1 rows keeps the states of its last ring-1 lengths: rollback depth <= ring-2
        self.model.options().state_ring.saturating_sub(2)
    }
    fn take_prefix(&mut self, seq: SeqId) -> Option<Vec<u32>> {
        // the caller skips the cached part itself: later forwards are plain continuations
        if self.adopted.remove(&seq) { self.hist.get(&seq).cloned() } else { None }
    }
}

/// Device-wide VRAM target of the auto sizing (bytes).
fn vram_target(o: &EngineOptions, total: usize) -> usize {
    if o.vram_target_gb > 0.0 { (o.vram_target_gb * 1e9) as usize } else { total.saturating_sub(880_000_000) }
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b as u32
}

pub fn parse_kind<T>(s: &str, opts: &[(&str, T)]) -> Result<T>
where
    T: Copy,
{
    for (k, v) in opts {
        if *k == s {
            return Ok(*v);
        }
    }
    bail!("unknown value {s:?} (expected one of {:?})", opts.iter().map(|x| x.0).collect::<Vec<_>>())
}
