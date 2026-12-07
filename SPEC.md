# moe-engine — shared specification (all milestones build against this)

Inference engine for **Qwen/Qwen4-35B-A3B-FP8** on one consumer PC. Rust core, CUDA C++ kernels,
C++ CPU kernels, Python only for reference/verification.

## 1. Target machine (fixed)
| | |
|---|---|
| GPU | RTX 4060 Ti 16 GB, Ada **sm_89** (native FP8 mma), **PCIe 4.0 x8** (~13 GB/s H2D pinned) |
| CPU | Intel Core Ultra 7 265K (8P+12E), **AVX2 + AVX-VNNI, NO AVX-512, NO AMX** |
| RAM | 64 GB DDR5-4800 dual channel (~55-60 GB/s real). Reserve ~12 GB for the OS/user. |
| Disks | `C:` XPG MARS 980 Blade **NVMe** (tier storage goes here: `C:\dev\moe-engine\fast`), `D:` = **USB** SSD (model download only; never a runtime tier) |
| OS | Windows 11, WDDM driver (pinned-memory caps possible, no GPUDirect Storage) |

## 2. Model facts (from config.json — `crates/moe-api/src/config.rs` parses it)
* 40 decoder layers. `layer_types`: 3× `linear_attention` (Gated DeltaNet) then 1× `full_attention`
  (Qwen Sparse Attention with a lightning-style **indexer**: 4 heads × 128 dim, 1 kv head, `indexer_compress_ratio`=4,
  `indexer_budget`=2048 selected tokens). Full-attn layers: 3,7,…,39 (10 layers). Attn: 16 q heads, 2 kv heads,
  head_dim 256, partial rotary 0.25 (64 dims), interleaved MRoPE sections [11,11,10], theta 1e7, sigmoid output gate.
* DeltaNet: 16 qk heads × 128, 32 v heads × 128, conv kernel 4, state fp32 (`mamba_ssm_dtype`).
* **Hyper-connections**: `hc_count`=4 residual streams of 2048, low-rank mixing (`hc_lowrank` 256).
* MoE every layer: 256 experts, top-8, expert inter 512, + 1 shared expert (inter 512). Hidden 2048.
* **Per-layer n-gram embedding (PLE / Engram-like)** in decoder layer index 1 (`ple_layer_ids`=[2] is 1-based): bigram+trigram, 8 heads per n-gram, 10M base vocab,
  `ple_embed_dim` 2048, conv kernel 4. Table ≈ 20.5 B params FP8 ≈ **20.5 GB**.
* MTP: 1 extra full-attention + MoE block (own 256 experts), addressed as **layer 40** everywhere.
* Vocab 248320, embed + lm_head BF16 (untied). Vision tower exists — **out of scope** (text only).
* FP8 E4M3, block scales 128×128 (`weight_scale_inv`), dynamic activation quant.
* Native context 1,048,576; engine target **4M via YaRN factor 4** (apply to attention AND indexer RoPE).

**Ground truth = HF Transformers `qwen4_moe` modeling code** (`.venv\Lib\site-packages\transformers\models\qwen4_moe\`).
If the installed version lacks it, fetch `modeling_qwen4_moe.py` from the transformers GitHub main branch. Read it
before implementing any model math. Tensor names: read the safetensors headers (see `ref/` tools; the download in
`D:\models\Qwen4-35B-A3B-FP8` may still be incomplete — use `huggingface_hub.get_safetensors_metadata` or the shard headers present).

### Checkpoint facts (verified from safetensors headers — full list in `ref/tensors.txt`, `ref/tensors.json`)
* **Only routed experts are FP8** (`…mlp.experts.{E}.{gate,up,down}_proj.weight` F8_E4M3 + `weight_scale_inv` F32
  [4,16]/[16,4]). **Everything else is BF16**: attention, DeltaNet, shared expert, router `mlp.gate` [256,2048],
  `shared_expert_gate` [1,2048], hyper-connection weights, PLE projections, embed, lm_head, MTP dense parts (~3.6 GB + 2 GB).
* **Dense-weight policy**: the engine converts BF16 linear weights to FP8 E4M3 with 128×128 block scales at load time
  (option `dense_fp8=true`, default) to halve VRAM (≈1.8 GB) and per-token bandwidth; `dense_fp8=false` keeps BF16
  (reference-exact). Kernels must support both BF16 and FP8-block weights. lm_head likewise (option).
* Full attention: `q_proj` [8192,2048] (= 16 heads × 256 × {q, gate}), `k_proj`/`v_proj` [512,2048], `o_proj` [2048,4096],
  `q_norm`/`k_norm` [256]; indexer `index_qk_proj` [640,2048] (= 4×128 q + 1×128 k), `q_layernorm`/`k_layernorm` [128].
* DeltaNet: `in_proj_qkv` [8192,2048], `in_proj_z` [4096,2048], `in_proj_a`/`in_proj_b` [32,2048], `A_log`/`dt_bias` [32],
  `conv1d` [8192,1,4], `norm` [128], `out_proj` [2048,4096].
* Hyper-connections: per layer `attn_hyper_connection` and `mlp_hyper_connection` each with `hc_norm` [8192],
  `input_mix_weight_down` [256,8192], `input_mix_weight_up` [8192,256], `block_inject_weight` [4,8192]; plus a final
  `hyper_connection_mixer` (hc_norm, down, up).
* PLE sits in decoder layer **index 1** (`ple_layer_ids=[2]` is 1-based; tensors are `model.language_model.layers.1.ple.*`): `ple_embedding.ngram_embedding.shard_{0..127}.weight` F8_E4M3 **[1,250,028 × 128] each** (128-byte
  rows, one per-tensor scale `ngram_embedding.weight_scale` BF16 [1]), `ngram_heads_offsets` / `ngram_heads_vocab_sizes`
  I64 [16] (2 orders × 8 heads), `layer_multipliers` I64 [3]; `key_proj` [8192,2048], `value_proj` [2048,2048],
  `conv1d` [8192,1,4], `norm_conv`/`norm_key`/`norm_query` [8192]. ⇒ one token = 16 rows × 128 B = 2 KB of table reads.
* MTP (`mtp.*`): `fc_embedding`, `fc_hidden` [2048,2048], `pre_fc_norm_embedding` [2048], `pre_fc_norm_hidden` [8192],
  one full-attention+MoE layer `mtp.layers.0.*`.
* Prefix: `model.language_model.` for the text model; vision tower `model.visual.*` ignored.

### Size budget (FP8)
| part | size | home |
|---|---|---|
| routed experts 41×256 × 3.15 MB | ~32.6 GB | RAM (all), hot ~9 GB copy in VRAM |
| attention + DeltaNet + shared experts + routers + hc + PLE proj (BF16 3.6 GB → FP8 at load) | ~1.8 GB | VRAM |
| embed_tokens (bf16) | 1.0 GB | RAM (gather rows → VRAM) |
| lm_head (bf16 → convert to FP8 block) | 1.0 → 0.5 GB | VRAM |
| n-gram table (128 shards × 1.25M rows × 128 B) | 20.5 GB | NVMe + RAM row cache 1–2 GB |
| KV: 10 layers × 2 heads × 256 × (K+V), FP8 | 10 KB/token (4M → 40 GB) | VRAM hot blocks / RAM warm / NVMe cold |
| indexer keys (FP8) | ~320 B/token (4M → 1.3 GB) | VRAM |
| DeltaNet states 30 layers | ~63 MB/seq | VRAM |

## 3. Performance targets (decode, batch 1)
* Short context, warm cache: **≥ 35 tok/s** without speculation, **≥ 50 tok/s** with MTP. (FP8 3B dense on this GPU ≈ 55–65.)
* 1M context ≥ 30 tok/s; 4M ≥ 25 tok/s. Prefill: persist prefix KV to NVMe so long docs are prefilled once.
* VRAM budget: 2.6 GB weights, ≤ 2.5 GB context, 1 GB workspace, **~9 GB expert cache**. Never exceed 15 GB total.

## 4. Repository layout and ownership (edit ONLY your own crate)
| milestone | crate / dir | owner |
|---|---|---|
| shared contract | `crates/moe-api` (frozen) | integrator (M0) |
| **M0** reference & goldens | `ref/` (Python) | integrator |
| **M1** model core | `crates/moe-core` | agent M1 |
| **M2** CPU experts + hybrid MoE | `crates/moe-cpu` | agent M2 |
| **M3** expert cache + prefetch | `crates/moe-cache` | agent M3 |
| **M4** n-gram NVMe tier | `crates/moe-engram` | agent M4 |
| **M5** KV tiers, sparse attn, YaRN | `crates/moe-kv` | agent M5 |
| **M6** MTP speculation, CUDA graphs, server | `crates/moe-serve` | agent M6 |

Rules:
1. **Do not edit** `crates/moe-api`, `SPEC.md`, the workspace `Cargo.toml`, or another milestone's crate. Need an API
   change? Write it under "API change requests" in your crate's `NOTES.md` and work around it locally.
   You MAY add dependencies to your own crate's Cargo.toml (crates.io is fine; prefer workspace deps).
2. Depend on other milestones **only through `moe-api` traits**. Ship mock implementations of the traits you consume
   inside your crate (`#[cfg(test)]` or a `mock` module) so you can build and test alone.
3. Build: in PowerShell `. C:\dev\moe-engine\env.ps1` first. Use **your own target dir**:
   `$env:CARGO_TARGET_DIR="C:\dev\moe-engine\target\m<N>"` (avoids cargo lock fights). `cargo build -p moe-<x>`.
4. CUDA: put `.cu` files in `crates/<yours>/cuda/`, compile from `build.rs` with the `cc` crate
   (`.cuda(true)`, flags `-arch=sm_89`, `-Xcompiler=/utf-8`, `-O3`, `--use_fast_math` only where accuracy allows),
   expose `extern "C"` launchers taking `DevPtr` raw pointers + `cudaStream_t`. Prefix every exported C symbol with
   your crate name (`moe_kv_…`) to avoid link clashes. The CUDA runtime comes from `moe-api` (static cudart).
   Check `moe_api::cuda::last_error` after launches.
5. C++ CPU code: `crates/<yours>/cpp/`, `cc` crate, MSVC flags `/O2 /arch:AVX2 /std:c++20 /utf-8`.
6. **Shared machine limits while developing in parallel**: per test process ≤ 1.5 GB VRAM and ≤ 4 GB RAM; never load
   the full checkpoint (it may not be downloaded yet). Use the tiny random model from M0 (`ref/tiny_model/`) when it
   exists, or generate your own test vectors with torch from the project venv (`.venv\Scripts\python.exe`).
   Full-model runs happen only in the integration phase.
7. Python: `C:\dev\moe-engine\.venv\Scripts\python.exe` (torch CUDA + transformers). Run with `-I` when reading
   downloaded files.
8. Every crate needs: `cargo test -p moe-<x>` green, a `NOTES.md` (what is done, how to run, measured numbers,
   known gaps, API change requests), and numerical tests against a reference (torch or M0 goldens) with stated tolerances
   (FP8 GEMV vs f32 reference: rel. error ≤ 2e-2; bf16 elementwise ≤ 1e-2).
9. No git commits; the integrator commits.

## 5. Milestone definitions of done
**M0 (integrator)** — `ref/`: tiny random-weight model with the same architecture (scaled dims) saved as safetensors +
FP8 variant; layer-by-layer golden activations (`ref/golden/*.safetensors`) for prompts; scripts to dump real-model
tensor names/shapes; golden generator for the real model (layer-streamed, low RAM).

**M1 core** — safetensors mmap `WeightSource`; checkpoint `ExpertStore`; tokenizer (HF `tokenizers` crate) + chat
template; CUDA kernels: FP8 block GEMV/GEMM (sm_89), RMSNorm, SiLU-mul, router softmax+top-k, Gated DeltaNet
(recurrent decode + chunked prefill), causal conv1d, hyper-connection mixing, PLE module (consumes `NgramStore` rows;
includes a naive mmap-backed `NgramStore`), embedding gather, lm_head; `GpuExpertKernels`; `NaiveMoeLayer`;
`DenseAttentionBaseline` (`FullAttention`, exact ≤ 2048 tokens); MTP block; `CausalLm` impl with truncate/rollback
(DeltaNet+conv state snapshots); CLI `moe-run` (prompt → greedy text). Matches M0 goldens on the tiny model.

**M2 CPU experts + hybrid** — offline repack tool FP8 → INT8 (per-128 block scales, VNNI-friendly layout) into one
file on NVMe; `CpuExpertBackend` (AVX-VNNI `vpdpbusd`, AVX2 fallback; activations quantized per token-row; thread pool
pinned to P-cores, E-cores optional; NUMA-free; bandwidth-bound target ≥ 45 GB/s effective); `HybridMoeLayer: MoeLayer`
that per layer splits work into GPU-resident (via `ExpertCache` + `GpuExpertKernels`) and CPU misses, runs both
concurrently, sums into out_f32; policy knob to fetch_now vs CPU per miss; optional "expert deferral" OFF by default.
Benchmarks: experts/s and GB/s on this CPU.

**M3 cache + prefetch** — `ExpertCache` over a VRAM slot pool (one big cudaMalloc, `ExpertSlotLayout` slots), pinned
staging ring, dedicated copy stream, eviction = LFU with decay + in-use fences, static "hot set" from routing traces;
`ExpertPredictor` impls: (a) cross-layer router (apply layer L+1/L+2 router weights to layer-L MoE input, incl. the
needed norm), (b) MTP draft-token based hints, (c) temporal history; PCIe scheduler prioritising demand over prefetch
(PreScope-style); trace recorder + offline simulator reporting hit-rate / bytes for a given VRAM budget.

**M4 n-gram tier** — exact n-gram hashing from the modeling code; export tool: checkpoint table → NVMe file in a
row-friendly layout (rows aligned so one lookup = one 4 KiB read where possible; dequant scales alongside); Windows
unbuffered overlapped I/O (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` or IoRing), queue depth ≥ 32; RAM row
cache (CLOCK/LRU, 1–2 GB, configurable); `NgramStore` impl with async `fetch`; prefill path (sort + dedupe row ids);
latency/IOPS benchmark on C:.

**M5 KV + sparse attention + YaRN** — `FullAttention` impl: q/k/v/gate projections (FP8), RoPE with partial rotary +
interleaved MRoPE (text positions) + **YaRN** (factor, attention temperature, both attention & indexer), indexer
(score compressed keys, fused top-k = budget 2048, reuse previous step's selection as a warm start), sparse attention
over selected tokens (FP8 KV, bf16 math, fp32 softmax), KV paging in 64-token blocks across VRAM (hot) / pinned RAM
(warm) / NVMe (cold) with async promotion of selected blocks, `truncate`, prefix KV persist/load to NVMe. Tests vs a
torch reference of the same math at short and long (≥ 256K synthetic) lengths; memory accounting proving 4M fits.

**M6 speculation + graphs + server** — MTP speculative decoding over `CausalLm` (draft k=1..3, verify with
all_logits, accept/reject with greedy and sampling-correct rule, `truncate` rollback, feed draft tokens to
`hint_experts`); sampler (temperature, top-p, top-k, repetition penalty); CUDA-graph capture helper for fixed-shape
decode steps; request scheduler; OpenAI-compatible HTTP server (`/v1/chat/completions`, streaming SSE) and CLI chat.
Tested with a mock `CausalLm`.

## 6. Round 2 targets (2026-12-06, user request)
* **Speed parity with an FP8 4B dense model** on this GPU (bandwidth bound ≈ 288 GB/s / ~4 GB per token ⇒ ~55 tok/s practical):
  decode **≥ 55 tok/s with MTP** and **≥ 45 tok/s without**, short context. Current: 36.5–39.9 / 41.5–47.5.
* **Long context with the FP8 model: 1M required, 4M stretch**, fitting this machine (16 GB VRAM incl. ~9 GB expert cache,
  64 GB RAM incl. 33 GB pinned experts, NVMe for cold KV). Decode ≥ 30 tok/s at 1M, ≥ 20 at 4M. Prefill must be
  practical: tensor-core indexer scoring, chunked tensor-core DeltaNet prefill, MoE prefill with expert streaming;
  prefix KV persisted to NVMe so a document is prefilled once. KV/indexer-key compression is allowed (e.g. lower-bit
  cold KV, compressed indexer keys) **with measured accuracy** vs HF on long sequences.
* **Multimodal**: the vision tower (`model.visual.*`, 27 ViT blocks, hidden 1152, patch 16, temporal patch 2, spatial merge 2,
  out 2048) for images and video, MRoPE (t,h,w) positions per HF `get_rope_index`, image/video placeholder tokens replaced
  by vision embeddings, OpenAI-style image input in the server. New additive moe-api items: `FullAttention::forward_mrope`,
  `CausalLm::forward_mm` + `MmInput`, `VisionEncoder`, `VisualInput`, `VisualEmbeds`. Vision weights ≤ ~1 GB VRAM
  (may be loaded on demand). HF parity required (CPU torch, real vision weights).
* Ownership this round: moe-core + moe-engine = M1 agent (speed, prefill, multimodal plumbing); moe-kv = M5 agent
  (KV compression, long context, MRoPE); new crate moe-vision + image support in moe-serve = vision agent.
