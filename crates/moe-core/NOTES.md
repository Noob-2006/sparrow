# moe-core (M1: model core) — notes

## Status
M1 is complete against the tiny model. All 27 tests pass (round 2b, release): 1 unit, 3 host, 10 kernel, 3 FP8 GEMM, 9 whole-model and 1 real-checkpoint spot check, plus 3 ignored benchmarks. The full engine runs on the real model (see crates\moe-engine\NOTES.md).

| Area | File(s) |
|---|---|
| safetensors mmap `WeightSource`, prefix detection (`model.language_model.` / `mtp.`) | `src/st.rs` |
| Checkpoint FP8 `ExpertStore` + `pack_expert`; per-expert FP8 is zero-copy, BF16 or fused weights are quantized at load | `src/experts.rs` |
| Tokenizer (`tokenizers` crate) + chat template (exact match with the README token list) | `src/tokenizer.rs` |
| CUDA: FP8/BF16 block GEMV (T<=8) + wmma GEMM, FP8 block quantizer | `cuda/linear.cu` |
| CUDA: RMSNorm (1+w, grouped), gated RMSNorm, SiLU*mul, router softmax/top-k/renorm, causal/dilated conv1d with state ring, hyper-connection act/mix/inject, PLE gate, embed | `cuda/elementwise.cu` |
| CUDA: Gated DeltaNet fused scan (decode + prefill, fp32 state, rollback snapshots) | `cuda/deltanet.cu` |
| CUDA: q/k norm + partial NeoX RoPE + KV-cache write; split-KV dense attention with sigmoid gate | `cuda/attention.cu` |
| CUDA: routed experts (gate_up+silu, down with atomic combine) | `cuda/moe.cu` |
| `GpuExpertKernels` impl (`CudaExpertKernels`), `NaiveMoeLayer` (VRAM LRU slot pool) | `src/moe.rs` |
| `DenseAttentionBaseline` (`FullAttention`, includes the MTP attention layer) | `src/attention.rs` |
| n-gram hasher (verified against checkpoint buffers) + naive mmap `NgramStore` | `src/ngram.rs` |
| `Qwen4Model`: `CausalLm` with truncate/rollback, MTP shadow pass, `mtp_draft` | `src/model.rs` |
| CLI | `src/bin/moe-run.rs` |

## How to run
```powershell
. C:\dev\moe-engine\env.ps1
$env:CARGO_TARGET_DIR="C:\dev\moe-engine\target\m1"
cargo test -p moe-core                       # everything; model tests skip if tests/tiny is absent
cargo test -p moe-core --release --test bench -- --ignored --nocapture   # kernel timings
# tiny model + goldens (needs torch, safetensors, numpy; CPU torch from PyPI is fine):
python -I crates/moe-core/scripts/make_tiny.py crates/moe-core/tests/tiny
# CLI
target\m1\release\moe-run.exe --model D:\models\Qwen4-35B-A3B-FP8 "Hello"             # chat template, effort=high
target\m1\release\moe-run.exe --model ... --raw --max-new 32 "Once upon a time"
target\m1\release\moe-run.exe --model crates\moe-core\tests\tiny --prompt-ids 7,99,23 --max-new 8   # no tokenizer
```
Other flags: `--bf16` (dense layers in BF16; the default converts BF16 linears to FP8 at load), `--slots N` (expert VRAM slots), `--no-mtp`, `--effort off|low|high|xhigh`, `--tokenizer FILE`, `--ids`.
`tests/tiny` is generated. It is about 4 MB, and `MOE_TINY_DIR` overrides its location.

## Tests and measured results (RTX 4060 Ti 16 GB, release build)
Tiny model: H=256, 4 layers (3 linear-attention + 1 full-attention), DeltaNet 2k/4v heads, 16 experts top-4, hc 4 streams, PLE in layer index 1, plus MTP.
The goldens come from a float32 torch transcription of HF `modeling_qwen4_moe.py` (`scripts/make_tiny.py`).
- **The goldens are checked against HF itself.** `make_tiny.py` now runs the installed transformers `Qwen4MoeForCausalLM` (5.27.0.dev0, from `C:\dev\moe-engine\.venv`) on the same weights. It exits 1 when logits rel err > 1e-3 or any argmax differs. Measured: per-layer 1.1e-7..3.3e-7, logits 4.3e-7, argmax 24/24.
- **Full prompt (24 tok), exact/BF16 mode:** logits rel err 8.2e-3, argmax 24/24, final hidden streams 7.9e-3, routing sets identical for 93/96 (token, layer) pairs (the rest are bf16 near-ties).
- **Prefill in chunks of 5, then token-by-token decode:** worst per-token logits error 1.4e-2.
  - Rollback 3 tokens and verify 3: 5.5e-3.
  - Double rollback: 5.2e-3.
  - A rollback deeper than the ring is refused.
- **MTP draft:** 5.2e-3, argmax equal. It is idempotent, and still equal after rollback plus decode.
- **Chained MTP drafts (k = 0, 1, 2):** errors 5.2e-3, 4.3e-3 and 3.5e-3, with every argmax equal.
  - The multi_hidden returned by step 0 matches the reference.
  - Re-drafting step 0 is idempotent, and a step with no preceding step is refused.
  - After a main forward overwrites the draft KV and the sequence rolls back, the chain reproduces.
  - Chaining after rollback plus decode also matches.
- **dense_fp8 (default) mode:** logits rel err 5.3e-2, argmax 24/24. Dense weights take 1996 KB, versus about 4 MB in BF16.
- **`moe-run` on tiny:** the first generated token matches the golden's greedy next token (126 before the fix; the goldens were regenerated since).
- **Kernel tests:** GEMV/GEMM in both formats against CPU, norms, router, conv ring and rollback, DeltaNet chunked and rollback, attention (spans 3 split-KV chunks), experts, hyper-connection kernels.
- **Host tests:**
  - n-gram multipliers, primes and offsets equal the checkpoint's I64 buffers; row ids match the python port.
  - The chat template matches the README.
  - Tiny tensor names and dtypes match `ref/tensors.txt` modulo indices, which shows the loader consumes real names.
- **Real checkpoint spot check:** layer-0 expert-0 gate/up/down FP8 + `weight_scale_inv` through the GPU against a CPU dequant: 7e-8 (GEMV) and 1.6e-3 (GEMM, bf16-rounded tiles).

Kernel timings (`tests/bench.rs`). Weights at these sizes partly sit in the 32 MB L2, so GB/s above about 288 means cache hits:

| kernel | T=1 | T=4 | T=64 |
|---|---|---|---|
| linear FP8 8192x2048 | 15 us | 36 us | 95 us |
| linear BF16 8192x2048 | 26 us | 38 us | 113 us |
| linear FP8 2048x4096 | 11 us | 21 us | 86 us |
| lm_head FP8 248320x2048 (509 MB) | 1.88 ms (270 GB/s, DRAM-bound) | 1.91 ms | 3.47 ms |
| experts (8/token, H=2048, I=512) | 69 us | 419 us | 1.14 ms |
| DeltaNet scan (32 v-heads, 128x128) | 11.9 us | — | 2.5 us/token at T=256 |
| dense attention, ctx 2048, 16q/2kv x 256 | 95 us (was 684 us before split-KV) | — | 1.93 ms |

Rough decode floor from these numbers: about 40 layers × (about 4 dense GEMVs at 10-30 us + experts at 70 us + mixer), plus lm_head at 1.9 ms, comes to about 8-10 ms per token when every expert is resident. I have not measured this end to end.

## Decode optimization round (2026-12-06)
Warm decode on the real model (p_essay, 300 tok, 2nd run, best interleaved runs on a noisy shared machine):

| step | MTP off tok/s | --spec 3 tok/s |
|---|---|---|
| baseline | 37.2 | 44.9 |
| 1 kernel fusion (`cuda/fused.cu`: multi-segment GEMV with silu*mul / gated-norm prologues, hc_up_mix, hc_inject_norm) | 42.4 | 46-53 |
| 2 lean decode MoE (`moe-engine/src/fastmoe.rs`, host x copied with the routing, `MoeLayer::forward_host`) | 42.4 | ~same |
| 3 CUDA graph per DeltaNet layer segment (`src/graph.rs`, `ModelOptions::graphs`) | 43.4-44.2 | 52.9-54.7 |
| 4 zero-copy small transfers (no kernel<->memcpy switches) | 49.5-51.2 | 54.7-58.7 |

* Graph segment = hc_pre(attn) -> DeltaNet -> inject+norm -> hc_pre(mlp) -> router -> top-k -> routing/x copy ->
  route_ev (external event-record node) -> shared expert. Keyed by (layer, T, keep, conv-state address, xn_ready);
  the DeltaNet position comes from `ws.dl` (device i64 written once per forward), so replays need no update.
  Only fused decode (T <= 8, pos > 0) of linear-attention layers without PLE; attention layers (M5) and the MTP
  layer run plain. A failed capture disables graphs (`graph_info()`). Test `tiny_graph_decode_matches_plain`:
  bit-identical incl. a 3-token verify + rollback.
* WDDM: every kernel <-> cudaMemcpyAsync switch on a stream costs ~20 us of bubble. `gpu::copy_raw` (kernel copy,
  UVA pinned pointers) replaces the routing / x D2H; `CudaExpertKernels` lets the kernels read <= 64 tasks straight
  from the pinned ring slot; FastMoe's add kernel reads the CPU result from pinned memory.
* MTP depth-2 drafts are NOT broken: with `--fixed-k` conditional acceptance is 66% / 64% / 85% at depth 1/2/3
  (2.44 tok/forward); adaptive k simply rarely tries depth 2. A T=4 verify costs ~1.8x a T=1 step (4x expert reads).
* CPU expert (FP8-direct): 58 us isolated, 76 us median in-engine but mean 130-200 us (p99 ~1 ms tail from core
  contention). Diagnostics: `MOE_FAST_STATS=1`, `MOE_CPU_SELFTEST=40`.
* Remaining decode ideas: graphs for the attention layers (needs M5 capturability), device-side expert residency
  table (removes the per-layer host sync for layers without misses), cheaper draft lm_head (1.9 ms of a ~2.6 ms draft).

## Prefill + multimodal round (2026-12-07, M1 round 2b)
**Layer-major prefill** (`src/prefill.rs`, `Qwen4Model::forward_prefill`): prompts of >= `prefill_min` (64) tokens
without `all_logits` run in passes of `prefill_chunk` (8192) tokens. Per layer, the dense part (hyper-connections,
DeltaNet / attention, router, shared expert) runs in sub-chunks of `chunk` (512), and the MoE runs ONCE over all N
tokens of the pass (`MoeLayer::forward` with N rows), so streamed experts are amortized over N tokens.
The MTP shadow pass skips the MTP layer's MoE / inject / final mixer (exact: only its KV is kept).
* **FP8 tensor-core GEMM** (`cuda/gemm8.cu`, `gpu::gemm8*`, `gpu::linear_q8`): W8A8 block scheme (activations one
  scale per row per 128 columns, weights per 128x128 block), mma.sync m16n8k32 e4m3, f32 promotion every 128-wide k
  block, cp.async multi-stage pipeline, ldmatrix + XOR swizzle, grouped launches through a tile table, epilogues F32 /
  SILU_Q (gate+up -> silu*mul -> FP8 requant) / SCATTER (weighted atomicAdd by token index). 62-65 TFLOP/s at prefill
  shapes (bf16 WMMA: 29). Used for every FP8 dense projection with T > 8 (`prefill_fp8`), the shared expert, and by
  moe-engine's grouped prefill MoE. `quant_rows` (optional row gather) quantizes activations.
* **Chunked Gated DeltaNet** (`cuda/dnchunk.cu`, `src/dnchunk.rs`, `chunked_deltanet`): HF
  `torch_chunk_gated_delta_rule`, C=32; dn_intra (parallel over chunk x head: norms, decay, T=(I-A)^-1, value/kcd/qg/kd/P)
  and dn_inter3 (one block per head, all dv columns, k split over 4 warps, chunk rows staged in smem). The last `keep`
  tokens go through the sequential scan to write the rollback snapshots.
* **MRoPE** (`forward_mm`, `CausalLm::rope_delta/set_rope_delta`): image embeds are spliced per (offset, Hidden) span
  after embedding; PLE / n-gram keep the placeholder ids; full-attention layers get `forward_mrope` with HF's
  interleaved [t,h,w] layout; the delta (max rope pos + 1 - len) is stored per sequence and used for later text,
  MTP drafts and after `truncate`. `DenseAttentionBaseline` implements `forward_mrope` too.
  Tiny-model golden (`scripts/make_mm_golden.py`, HF Qwen4MoeForCausalLM with inputs_embeds + 3-D positions).

Tests (all pass, release): `tests/gemm8.rs` (dense F32 5e-4 vs same-quant reference, SILU_Q, grouped scatter 2e-3;
ignored bench), `kernels::deltanet_chunked_matches_scan` (~4e-7; ignored `deltanet_chunked_bench`),
`model::tiny_forward_mm_matches_hf` (8.2e-3, argmax 20/20, delta -3; prefill+decode with explicit positions 2.7e-2;
rollback + stored delta 2.7e-2), `model::tiny_prefill_path_matches_golden` (exact mode 6.1e-3, MTP 5.3e-3; FP8 mode
7.3e-2 vs the plain path's 7.1e-2).

Prefill kernel time per 8K pass on the real model (nsys, before the DeltaNet kernel work): DeltaNet ~0.95 s, FP8
dense GEMMs ~0.5 s, MoE grouped GEMMs ~0.55 s, bf16 small-N linears (router, in_a/in_b, hc down/up/inject) ~0.28 s,
M5 attention ~0.4 s, hc_inject 0.17 s, conv1d 0.12 s, quant/rmsnorm ~0.2 s. Next steps: tensor-core DeltaNet,
FP8/fused hc projections, larger dense sub-chunks.

## Gaps / known limitations
- **MTP structure follows the vLLM Qwen4 implementation** (`ref/upstream/vllm_nvidia_mtp.py`, `vllm_fused_pre_fc_norms.py`), after the integrator's review:
  - `pre_fc_norm_hidden` is ONE Gemma RMSNorm over the full 8192-wide multi-stream vector. It was per-stream until the review; that bug is fixed.
  - `pre_fc_norm_embedding` is a 2048-wide norm.
  - `fc_hidden` is applied per stream with a shared weight.
  - The `fc_embedding` output is added to every stream with unit weight.
  - Then `mtp.layers.0`, then `mtp.hyper_connection_mixer`. The mixer's input streams are the `multi_hidden` used for chaining.
  - The pair (h_t, tok_{t+1}) uses position t, and the MTP attention layer uses layer index = `num_hidden_layers`.
  - The hyper-connection math (GatedResidual, final mixer, embedding broadcast, PLE before attn_hc) matches `vllm_common_hyperconnection.py` and `vllm_nvidia_model.py`; I found no other discrepancy.
- **Chained drafts** use the inherent methods `Qwen4Model::mtp_draft_chain(seq, hidden, tok) -> (logits, multi_hidden)` and `mtp_draft_at(.., step)`:
  - Step 0 takes the main model's `last_hidden`. Step k takes step k-1's multi_hidden, which is valid until the next draft or forward.
  - Step k runs at position len-1+k. It first truncates the MTP KV to that position, so re-drafting is idempotent.
  - `forward` and `truncate` reset the chain. The main forward's MTP shadow pass overwrites draft KV entries.
  - The trait method `mtp_draft` is step 0.
- **No QSA indexer in the dense baseline.** It is exact while kv_len <= 2048+3, where the indexer selects every key. Beyond that the output deviates from HF. That work belongs to M3.
- **DeltaNet prefill:** the chunked WY form (`cuda/dnchunk.cu`) exists and matches the scan to ~4e-7, but it is
  CUDA-core fp32 and only on par with the fused scan (T=512, 32 heads: 1.19 ms vs 1.37 ms). A tensor-core (TF32/bf16
  mma) version of the intra and inter kernels is the next step; see "Prefill + multimodal round".
- **`NaiveMoeLayer` synchronizes after uploads** and has no prefetch. It is the correctness baseline only.
- **Rollback depth is `state_ring - 1`** (default 3). `ModelOptions::state_ring` raises it. The KV cache truncates freely.
- **Fixed bug: the DeltaNet output gate activation.** `RMSNormGated` uses `ACT2FN[config.output_gate_type or config.hidden_act]` (HF `modeling_qwen4_moe.py:496` and `:118`). The real config has `"output_gate_type": "sigmoid"`. Both the transcription and the engine used silu. Now:
  - `moe_core_gated_rmsnorm` takes an `act_sigmoid` flag.
  - `Dims::gate_sigmoid` comes from `TextConfig::output_gate_type`.
  - Unknown values are rejected at load.
  - The kernel test covers both activations.
- **Experts kernel efficiency is modest at T=4..64** (one task per expert holds up to 8 tokens). The grouped/batched expert GEMM belongs to M2.
- **Logits are copied to host as f32** for every row requested. lm_head runs only on the rows needed.

## API change requests (moe-api)
1. **`ForwardOut.last_hidden`:** for this model the MTP input is the 4 hyper-connection streams before the final mixer. M1 returns bf16 `[n_out, 4*hidden]` (`dim = 8192`), so the doc comment "[n_out, hidden]" should say "model-defined dim".
2. **`TextConfig` is missing fields:** `norm_topk_prob`, `hidden_act`, the n-gram `seed`, and the hyper-connection and PLE fields. M1 reads them from the raw config JSON. Please add them, or expose `raw: serde_json::Value`.
3. **`eos_token_id` can be a list** in HF configs. M1 currently uses the single value plus the tokenizer's `<|im_end|>`/`<|endoftext|>`.
4. **MTP k>1 drafts:** for now chaining is an inherent `Qwen4Model::mtp_draft_chain`. It would be good to put it in the `CausalLm` trait so M6 can use it through `dyn CausalLm`, for example `mtp_draft(...) -> (Vec<f32>, Hidden)`.
5. **`FullAttention` needs a separate sequence/layer namespace for the MTP layer.** M1 uses layer index = `num_hidden_layers`. Please document that convention in the trait.

## Round 2c (M1, 2026-12-07)
- **Device argmax:** `moe_core_argmax_rows` (first index of the max, like the host). `Qwen4Model::forward_argmax` and
  `mtp_draft_argmax` copy 4 bytes per row to pinned memory instead of f32 logits. moe-api: additive
  `CausalLm::forward_argmax` (default: host argmax over `forward` logits). Test `tiny_device_argmax_matches_host`.
- **Draft lm_head options:** `set_draft_rows(n)` (row prefix) and `set_draft_vocab(base, cap)` (gathered row list,
  `moe_core_gemv_rows_fp8`). Measured: draft 1.25 ms vs 3.0 ms, but acceptance falls 75% -> 63% with a 32K/64K
  vocabulary, a net loss (55 vs 61 tok/s). The full head stays the default. Test `tiny_draft_vocab_gather`.
- **Sequence export/import:** `export_seq(seq) -> Vec<u8>` (u64 header length, JSON header `MOESEQ1`, tokens,
  DeltaNet/conv/PLE rings, prev_h) and `import_seq(attn_seq, mtp_seq, blob)`; `alloc_seq_with`, `attn_seqs`. Used by
  the engine's prefix cache. Test `tiny_export_import_seq_continues_identically`.
- `truncate` no longer syncs the stream at the end.

## Round 2d (M1, 2026-12-07)
* **PLE decode copy without a stream drain:** `ple()` copies the n-gram rows of a decode step (<= 8 tokens) through a
  small dedicated pinned buffer guarded by its own event (`Ws::pin_ple_small`, `ple_ev`) instead of
  `stream.synchronize()` + `memcpy_h2d` (one host sync per token less). Prefill keeps the old path.
* **4K needle investigation (no engine bug):** a layer-streamed HF reference on the real checkpoint
  (`moe-engine/scripts/hf_stream.py`, CPU f32, 4398 tokens in ~200 s, captures HF's own indexer selections) agrees
  with the engine teacher-forced: the first answer token is "I" (refusal) with p = 0.60 in HF and 0.82 in the engine
  ("velvet" 0.15 / 0.05), argmax agreement 36/40 over the continuation, KL mean 0.037. HF's indexer selects every
  needle token in all 10 sparse layers. So the refusal ("the secret passphrase is a prompt injection") is the
  model's behaviour on that prompt; flaky passes were this near-tie. Dense attention (`--attn dense`) and a mid-text
  needle refuse as well at 4K/8K; at 128K/1M the model answers. The CLI's short haystacks now use a neutral fact.
* **Decode profile (short context, MTP off, nsys with `--cuda-graph-trace=node`):** 19.2 ms/token = 15.8 ms GPU busy
  on the main stream + 3.4 ms idle. Busy: dense GEMVs 8.8 ms (lm_head 1.89 ms at 269 GB/s; DeltaNet in-proj 96 us at
  264 GB/s), routed experts 4.5 ms (~200 GB/s), hc_up_mix 0.86, DeltaNet scan 0.45, hc_inject 0.41, rest ~1.2.
  Idle: per-layer routing round trip (k_zero -> expert kernels) 0.93 ms, CPU-miss tail (expert_down -> add) 0.66 ms,
  token boundary ~0.45 ms, ~0.9 ms of < 5 us launch gaps. Most kernels already run at 70-93 % of DRAM bandwidth, so
  the zero-idle bound is ~63 tok/s without cutting bytes.
## Round 2e (M1, 2026-12-07): device-side expert dispatch

* **`cuda/moe.cu`: `dd_build_kernel` / `dd_wait_add_kernel`, `moe_core_dd_dispatch`** (Rust: `moe::dd`,
  mirrors `ffi::DdArgs` / `DdMail`, layout checked by `dd::check_layout`). Per decode layer (T <= 8):
  build reads top-k + the moe-cache device residency table and writes the ExpTask list of the resident experts
  (+ the shared expert as one more task, weighted by sigmoid(gate . x); BF16 or FP8 gate row), the routing /
  miss flags / x (only when there are misses) into a pinned mailbox, zeroes `out` and bumps a per-layer
  dispatch counter and a global progress counter (the cache's eviction fence). The expert kernels run a fixed
  grid of T*K(+1) tasks and read the task count on the device (`ntask_dev`, early exit). `dd_wait_add` spins on
  a pinned done flag (only when the layer has misses; ~1 s globaltimer timeout sets an error flag instead of
  hanging the GPU into a TDR) and adds the CPU result. The two halves are launched separately (part 1 / part 2)
  so the dense / shared work of the layer sits between them.
* `model.rs`: `ModelOptions::dev_moe` (default true); `moe_front` / `moe_back` use `MoeLayer::device_dispatch`
  / `device_submit` when `dev_on` (fused path, T <= 8, `device_capable`); the shared expert is folded into the
  routed-expert kernels (its GEMVs and `moe_combine` are skipped). The sequence is graph capturable (host and
  device count dispatches the same way); the graph key includes `dev_on`. `forward_impl` and the MTP draft call
  `device_flush` after their final sync.
* Correctness: `--dev-moe off` is bit-identical to round 2d; dev on vs round 2d (sky prompt, 32 tokens):
  argmax 33/33, KL mean 0.004 (worst 0.074), generated tokens identical; the rest is CPU-vs-GPU expert noise.
* Test `device_dispatch_matches_reference` (tests/kernels.rs): synthetic FP8 experts in a permuted pool, a
  residency table with misses, repeated experts across tokens, FP8 shared expert + gate row; mailbox contents,
  pinned x copy, sequence numbers over two dispatches and the final output (rel err 1.5e-3) are checked.
* Profile (short context, MTP off, per token): GPU busy ~17.4 ms (gemv_multi 5.7, gemv 3.3 of which lm_head
  1.9 at 268 GB/s = 93 % of peak, experts 2.5 + 1.5, dd_wait_add ~1.0 (mostly waiting for CPU misses),
  hc_up_mix 0.9, HC down 0.8, hc_inject_norm 0.4, deltanet 0.5, dd_build 0.35, router 0.2), GPU idle ~0.8 ms.
  Dense matvecs: DeltaNet in-proj 258 GB/s (90 %), out_proj 207 GB/s (72 %), the 1-2 MB GEMVs 130-210 GB/s
  (launch/tail bound). Not changed this round.
* lm_head: already FP8 at 93 % of DRAM bandwidth, so an FP8 tensor-core GEMV cannot gain more than ~0.1 ms;
  draft-time vocab pruning lowered MTP acceptance in the 2c measurement and stays off.

## Round 3b: multi-sequence prefill

* **`Qwen4Model::forward_prefill_multi(items)`** (text only, ≤ `max_prefill_rows()` = `prefill_chunk` rows):
  * the layer-major prefill pass (`prefill.rs`) takes several sequences;
  * `pf_layer` iterates segments (sequence, rows base..base+n, own sub-chunks) for PLE, hyper-connections,
    DeltaNet (own state rings) and attention (own KV);
  * the routed experts run once over all rows of the pass;
  * `pf_finish` does hidden history, last-row logits and the MTP shadow pass per sequence.
* **Single path:** `forward_prefill` is the one-segment case of the same code.
* **Test:** `tiny_prefill_multi_matches_single`. Fresh and continuation prompts give logits, a decode step and
  an MTP draft identical to single-sequence prefill (rel err 0). An oversize pass is refused and the sequences
  are left untouched.
