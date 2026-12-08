# moe-kv (M5): tiered KV, Qwen sparse attention + lightning indexer, YaRN

## Status: implemented and tested
`SparseAttention: moe_api::FullAttention`, a single object for all full-attention layers (3,7,…,39, plus 40 = MTP).
- **Weights** come from a `WeightSource`. Names: `model.language_model.layers.{L}.self_attn.*`; layer 40 uses `mtp.layers.0.self_attn.*`.
  q_proj, k_proj, v_proj and `indexer.index_qk_proj` are fused row-wise into one [9856,2048] matrix, so a decode step needs one GEMV. o_proj is separate.
  The checkpoint stores these as BF16; with `dense_fp8=true` (default) they are converted to FP8 128x128 blocks at load. FP8 checkpoint tensors (+`weight_scale_inv`) are used as-is, and `dense_fp8=false` keeps BF16. Both kernel variants are tested.
- **Projection kernels** (`moe_kv_linear`):
  - T ≤ 8: warp-per-row GEMV.
  - T > 8: WMMA bf16 tensor-core GEMM.
  - FP8 values convert exactly to bf16, and the block scale is applied per 128-column k-block to the fp32 accumulator, so dequantisation is exact.
- **Post kernel**, matching HF:
  - q_norm and k_norm are `(1+w)` RMSNorm.
  - Partial rotary covers 64 of 256 dims with `rotate_half`. It uses interleaved MRoPE [11,11,10]; for text all three position components are equal, so the recomposition is the identity (`RopeParams::mrope_component` documents the mapping).
  - cos/sin are computed as HF does: `float32(pos*inv_freq)`, cos/sin, `*attention_scaling`, then cast to bf16. Rotation emulates torch's per-op bf16 rounding.
  - K and V are stored FP8 E4M3 with one fp32 scale per (token, kv head): amax/448.
  - The sigmoid output gate is applied in the attention epilogue.
- **YaRN** follows HF `_compute_yarn_parameters`: beta 32/1, truncate, mscale `0.1 ln s + 1` applied to cos/sin.
  It is enabled automatically when `max_context` exceeds the native 1M (factor = ceil(ctx/1M), so 4 for 4M), or by `yarn_factor`.
  The same tables drive attention q/k, indexer q and compressed indexer k, because HF shares `position_embeddings` between them.
- **Indexer**, exactly as in `Qwen4MoeTextQSAIndexer`:
  - **Compressed keys:** groups of 4 raw keys → fp32 mean → bf16 → k_layernorm → rope at the group-start position. Stored in VRAM, FP8 + per-group scale by default (`idx_fp8`) or bf16.
  - **Scoring:** score = Σ_h relu(q_h·k)/√128.
  - **Selection:** only complete groups are visible (g < (p+1)/4). Top 512 groups (2048 tokens); the incomplete tail group (≤3 tokens, including the query) is always attended outside the budget.
  - **Short rows:** if ≤ 512 groups are visible, all of them are taken (dense).
- **Fused top-k (exact).** Exactness rests on a count check, not on a proven bound: every group scoring ≥ thr is a candidate, so a row with 512 ≤ candidates ≤ CAP (4096) has its exact top-512 among them. Rows outside that window are redone by the fallback.
  - **Prefill, whole chunk at once (`chunk_select`, default on):**
    - All rows of the chunk score the same 2048 sampled groups through the tensor-core kernel (bf16 `mma.m16n8k16`; FP8 and q4 keys convert exactly to bf16, and q values are bf16-exact).
    - A radix select per row turns those scores into a threshold aimed at about 1536 candidates.
    - One mma pass over all keys does the 4-head relu-sum and filters into per-row candidate lists, then one select launch handles every row.
    - Rows that miss the window (`stats.chunk_redo_rows`, 215 of 2.1M rows in the 1M run) go to the sequential path.
  - **Decode and redo rows (sequential):**
    - Threshold = max(warm start, sampled estimate). The warm start is the minimum of the previous step's 512 scores, a proven bound.
    - Rows with ≤ 4096 visible groups take every group.
    - Then a scalar FMA score kernel, the radix select, and the histogram fallback.
  - **Ties** are broken by lowest group index.
  - **Tested:** chunk vs sequential selection are bit-identical on 40K random-input tokens, for both FP8 and q4 keys.
- **Sparse attention:** 512 groups ×4 plus the tail, giving at most 2051 tokens per query. Prefill rows (more than 8 per launch) use the tensor-core kernel `attn_mma_kernel` (`mma_attention`, default on):
  - S^T = K·Q^T with M = 32 tokens and N = the 8 q heads of the kv head; FP8 K converts exactly to bf16.
  - O^T += V^T·P^T, with P·v_scale split into bf16 hi + lo, so accuracy stays fp32-like.
  - Online softmax in fp32.
  - vs the scalar kernel: rel-L2 6e-4, which is bf16 output rounding.
  - **Gather:** K/V are gathered through a per-(seq,layer) device block table whose entries point either to a VRAM slot or to a zero-copy pinned-RAM slot.
  - **Math:** bf16/FP8 inputs, fp32 math, fp32 online softmax. 8 q heads share each kv head's K/V tile.
  - **Parallelism:** split-K for decode (16 splits), one block per (row, kv head) for prefill.
- **KV paging:** 64-token blocks, payload 82,944 B. The VRAM part holds K, V and scales (66,560 B); the raw indexer keys (16 KB) live only in RAM/NVMe and are used to rebuild the compression tail.
  - **VRAM hot pool:** CLOCK replacement. The writable tail block is pinned in VRAM.
  - **Pinned-RAM warm pool:** CLOCK replacement; the kernel reads warm blocks directly (zero-copy).
  - **NVMe cold spill file:** under `cold_dir` (`C:\dev\moe-engine\fast`).
  - **Write-back:** completed blocks go to RAM, spilling to NVMe when RAM is full.
  - **Async promotion:** selected RAM blocks are promoted to VRAM asynchronously on a dedicated copy stream, up to `promote_per_step` blocks per layer step, using the previous step's selection. The table update is applied at the next step after a stream wait.
  - **NVMe-resident blocks:** if a sequence has blocks only on NVMe, the selection is read back (one sync per layer step) and the selected NVMe blocks are loaded with parallel reads.
  - **Large chunks:** if a prefill chunk's union exceeds the pools, it is processed in sub-ranges, with locks and a staging fallback straight into VRAM slots.
  - **Indexer keys** are always in VRAM.
- **`truncate`** (speculative rollback): drops blocks, makes the new tail block writable again in VRAM, and invalidates its stale RAM/NVMe copies. The compression tail is restored from the stored raw indexer keys when it is no longer in the VRAM ring. The warm start is reset.
- **Group-granular prefill staging:** per chunk, only the selected 4-token groups whose block sits in pinned RAM are copied into a VRAM staging area: 4160 B per group, up to 16,384 groups (68 MB). Attention reads them through a per-group pointer table. This replaced whole-block staging and doubled 512K→1M prefill.
- **Promotion:** a block is promoted only if two consecutive steps select it. At most one batch per layer is in flight, so promotion self-throttles to the copy bandwidth.
  - The batch is a single gather-copy kernel on the copy stream, not one memcpy per block (that host cost had been about 0.4 ms per layer step).
  - Finished batches are applied without stalling; until then attention reads the RAM copy.
- **MRoPE (`forward_mrope`):** the cache index (causality, blocks, group visibility) is separate from the rotary (t,h,w) position.
  - The post kernel takes per-token positions; the compress kernel takes each group's first-token position, as HF does with `cos_groups[:, :, 0]`.
  - The sequence keeps a host table of group-start positions, which is persisted with prefixes.
  - Component mapping: frequency i uses H if i%3==1 and i<33, W if i%3==2 and i<30, else T (HF `recomposition_frequencies`, [11,11,10]).
- **Indexer key formats:** bf16 (256 B/group), FP8 + f32 scale (132 B, default), or q4 (`idx_q4`): 64 B of 4-bit codes plus 4 f16 scales (one per 32 dims), 80 B with padding.
- **Prefix persist/load:** `persist_prefix(seq, path)` / `load_prefix(path)`.
  - The file holds a header, then per layer: compressed indexer keys followed by full block payloads.
  - On load, the indexer keys and tail go to VRAM. Complete blocks are referenced **in place in the file** as NVMe blocks and loaded lazily when selected. Load time for 4K tokens × 2 layers is about 10 ms.
- **Memory accounting:** `memory::plan` / `hot_blocks_for_budget`, plus `SparseAttention::memory_report`. The plan is verified byte-exact against the real allocations for weights, hot pool, workspace and RAM pool.

## Verified against the REAL HuggingFace modules (transformers 5.27.0.dev0, torch 2.15 CPU)

`scripts/hf_reference.py` builds HF `Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer` (real dims, random BF16
weights) and runs it through HF's own `DynamicCache`, `create_compression_mask` and `Qwen4MoeTextRotaryEmbedding`.
It runs eager, in bf16 and in f32 (the same bf16-valued weights), covers whole and chunked prefill plus
incremental decode, and captures the indexer's `topk_indices` with a hook.
`tests/hf_parity.rs` (hard-failing; it needs the venv, override with MOE_KV_PYTHON) loads the bundle through the
production `read_layer`. It compares the Rust reference and the CUDA engine against HF:
- Budget 64 (1501+6 tokens, whole and chunked/384) and budget 128 (1203+5, chunk 200): selection vs HF-bf16 is
  identical on every row (only flips are between exactly tied scores). Output rel-L2 (worst row): Rust-ref vs
  HF-bf16 5.3e-3, vs HF-f32 6.6e-3. HF chunked prefill = whole prefill.
- Budget 2048 (4203+5 tokens, chunk 512): Rust-ref selection identical (except exact ties); output vs HF-bf16
  2.2e-3, vs HF-f32 5.6e-3.
  Engine (BF16 dense, BF16 indexer keys): the selection of every row in 2 prefill chunks + decode is identical
  except exact ties. Output vs same-math reference (FP8 K/V) 1.9e-3. The FP8-KV cost is 4.0e-2 vs HF-bf16 and
  4.0e-2 vs HF-f32.
  Exact ties: score = sum_h relu(q.k) is 0 for ~1/16 of random groups. Just after the dense->sparse onset the
  k-th score can be 0; the choice among zero-score groups is then arbitrary (torch.topk order vs lowest index),
  and those rows are excluded from the engine-vs-HF output stat.
- HF f32 (no intermediate bf16 rounding) swaps 0.2-0.5% of the selected groups at the boundary. Every swap is
  within 1e-2 of the row's score scale, and HF-bf16 vs HF-f32 differ by themselves by up to 54% on such rows.
- RoPE/YaRN: inv_freq, attention_scaling and bf16 cos/sin are bit-identical to HF for default rope and for
  `{rope_type: yarn, factor: 4, original_max_position_embeddings: 1048576}`, at positions up to 4,194,303.
  **Discrepancy found and fixed:** `src/rope.rs` computed pos_freqs/inv_freq in f64 then rounded. HF evaluates
  `base ** (arange(0,dim,2).float()/dim)` and `1/pos_freqs` (plus the YaRN blend) in float32, so 15 of 32
  inv_freq entries were 1 ulp off. At ~1M+ positions that gave cos/sin errors up to 0.11 (38/1536 bf16 values
  wrong). Now replicated op-for-op in f32 (32/32 bit-exact).
- `reference::attend_eager_bf16` models HF eager's bf16 logits/probabilities, for the bf16 comparison.

## Round 2: 1M / 4M context (RTX 4060 Ti, release; measured under the big-resource lock unless noted)
`src/bin/kv_harness.rs` is a standalone long-context harness. It runs N full-attention layers on mock weights through the production loader, driven by correlated synthetic hidden states (x ← 0.97x + noise). Options:
- `--ctx 32K,128K,…,1M` with `--chunk` controls the prefill checkpoints.
- `--synth` fills random keys and runs decode only.
- `--idx fp8|q4|bf16`, `--promote N`, `--no-chunk-select`, `--no-mma-attn` switch formats and kernels.
- `--persist F` / `--load F` save and restore a prefix.

The per-process limit of ≤ 4 GB RAM means the curves run 1–2 layers. The 11-layer figure is per-layer × 11; layers are independent in attention-only runs.

### Task 1: prefill (attention only, incl. qkv/o projections; window tok/s per layer)
1 layer; hot 2600 blocks (~173 MB VRAM), warm 15500 blocks (~1.3 GB RAM), rest NVMe; under the lock.

| context | chunk 512: window tok/s | cumulative tok/s | chunk 1024: window tok/s | cumulative tok/s | decode ms/layer (512 run) |
|---|---|---|---|---|---|
| 32K | 136,683 | 136,683 | 147,112 | 147,112 | 0.20 |
| 128K | 112,310 | 117,588 | 120,422 | 126,184 | 0.27 |
| 256K | 68,323 | 86,445 | 76,798 | 95,501 | 0.34 |
| 512K | 20,376 | 32,982 | 15,045 | 25,998 | 0.41 |
| 1M | 9,212 | 14,402 | 8,104 | 12,356 | 0.73 |

- **1M prefill time:** 77 s per layer with chunk 512 (89 s with 1024), so about **14 min for 10+1 layers** (attention only).
- **11 layers:** about 10.2K tok/s at 128K (112K/11) and about 840 tok/s in the 512K–1M window.
- **Chunk select:** only 97 of 1,048,416 chunk rows had to be redone sequentially.
- **Chunk size:** chunk ≤ 2048 is allowed (RING = 4096). 1024 is about 7–10% faster up to 256K but slower past 512K (more groups to stage per chunk), so 512 stays the default.
- **Earlier 2-layer run** (hot 5200, warm 30000, before the final staging fixes): 63–65K tok/s per 2 layers at 128K and 7.6K cumulative to 1M.

Per 512-token chunk and layer at 96–128K, all in VRAM (nsys):

| kernel | before | now |
|---|---|---|
| sparse attention | 4.9 ms (scalar) | 1.52 ms (mma, M = 32) |
| indexer | ~15 ms (64 sequential 8-row tiles, ~13 launches each) | 0.95 ms (sample-mma 0.07 + filter-mma 0.49 + thr 0.05 + select 0.24) |
| projections (WMMA GEMM, ~66% of tensor peak) | 1.03 ms | 1.03 ms |
| launches per chunk-layer | ~800 | ~12 |

The ≥10K tok/s target for 11 layers at ≤128K is met: 112K tok/s per layer, about 10.2K for 11. Throughput falls past 256K because the KV no longer fits in about 2.6K hot blocks per layer, and each chunk must stage its selected groups from RAM over PCIe; the indexer is O(n) per token.

### Task 2: decode (1 token through 1 layer, GPU ms median of 64–100 steps after warm-up, synth random keys + correlated queries)

| context | placement per layer | indexer keys | ms/layer | ×11 layers | note |
|---|---|---|---|---|---|
| 1M | VRAM 2.6K + RAM (all) | FP8 | 0.65 | **7.2 ms** ✓ (≤ 10) | was 1.05–1.34 before batched promotion + reuse rule |
| 1M | same | q4 | 0.63 | 6.9 ms | |
| 1M | same | bf16 | 1.19 (earlier build) | ~13 ms | 2× key bytes in the scan |
| 1M | same, promotion off | FP8 | 0.57 | 6.3 ms | zero-copy only (more PCIe load) |
| 4M | VRAM 2.4K + RAM 19K + NVMe 46.5K blocks (the 18 GB RAM tier share) | FP8 | 7.5 (one noisy run 14.2) | 82 ms ≈ 12 tok/s ✗ | 92 NVMe block loads/step, synchronous |
| 4M | VRAM 2.4K + RAM 41.7K + NVMe 21.5K | FP8 | 3.8 | 41 ms ≈ 24 tok/s | 42 NVMe loads/step |

Changes made for decode:
- **Sampled threshold:** it removed the full-rescore fallback on uncorrelated queries (79 µs per layer step).
- **Non-blocking, reuse-gated promotion:** a block needs two consecutive selections to qualify.
- **Batched promotion copy kernel:** one launch per batch instead of one memcpy per block.
- **Vectorised key loads.**

At 4M the remaining cost is NVMe block loads: 83 KB per load, one host sync per layer step. The next steps:
- Group-granular NVMe reads (4 KB per group instead of 83 KB per block).
- Prefetch from the previous step's selection.
- A denser RAM tier (see task 3) to raise the RAM-resident fraction.

### Task 3: KV compression vs the REAL HF module
`hf_parity::kv_compression_accuracy` (8K tokens, budget 2048, 34 sparse rows; the Rust reference emulates each format exactly):

| K/V storage | B/token/layer | output rel-L2 vs HF-bf16, worst / mean |
|---|---|---|
| bf16 K/V (= HF; "BF16-KV mode") | 2048 | 5.4e-3 / 5.0e-3 |
| **FP8 K/V, scale per token-head (engine)** | 1040 | 3.6e-2 / 3.3e-2 |
| FP8 K + 4-bit V (g32, f16 scales) | 808 | 9.4e-2 / 8.7e-2 |
| 4-bit K + 4-bit V (g32) | 576 | 1.3e-1 / 1.2e-1 |

| indexer keys | B/group | groups equal to HF-bf16, mean / worst row | output rel-L2, worst / mean |
|---|---|---|---|
| bf16 | 256 | 100% / 100% | 3.6e-2 / 3.3e-2 |
| **FP8 + f32 scale (engine default)** | 132 | 98.9% / 98.2% | 1.8e-1 / 1.3e-1 |
| q4 (implemented: `idx_q4`) | 80 (72 + pad) | 95.7% / 93.6% | 3.2e-1 / 2.5e-1 |

Random weights make attention very peaked, so swapping about 1% of the groups moves single rows a lot. Selection overlap is the more model-independent metric.

**Recommendations:**
- **Indexer keys:** use **bf16 indexer keys up to ~2M context** (0.74 GB of VRAM for 11 layers at 1M). They are exact with respect to HF, while FP8 keys cost about 1% of the selection. Use FP8 at 4M, where bf16 keys alone would need 2.95 GB of VRAM. q4 only if VRAM forces it.
- **4-bit V in the cold tier:** costs 2.6× the FP8 error and is not implemented as a tier. It is listed for 4M NVMe only.
- **BF16-KV mode for exactness:** costs 2× the K/V bytes and is not implemented. A BF16 block layout would need its own post, attention and staging kernels.
- **Engine q4:** its selection equals the q4 reference exactly (`short_vs_reference_idx_q4`).

**Memory, 11 layers** (budget: VRAM context ≤ 2.5 GB; RAM tier ≈ 63.3 − 33 pinned experts − 12 OS ≈ 18 GB; NVMe the rest):

| format | 1M total | 1M placement | 4M total | 4M placement |
|---|---|---|---|---|
| FP8 K/V + raw idx keys in block (current) | 14.9 GB | VRAM 1.8 + RAM 13.1, NVMe 0 ✓ | 59.8 GB | VRAM ~1.0 + RAM 18 + NVMe 41 |
| FP8 K/V, raw keys NVMe-only | 12.0 GB | fits in RAM | 48.0 GB | RAM 18 + NVMe 29 |
| FP8 K + 4-bit V (RAM/NVMe tier) | 9.3 GB | fits in RAM | 37.3 GB | RAM 18 + NVMe 18 |
| 4-bit K/V | 6.6 GB | fits in RAM | 26.6 GB | RAM 18 + NVMe 8 |
| BF16 K/V | 26.6 GB | does not fit RAM | 106 GB | — |
| indexer keys (VRAM): bf16 / FP8 / q4 | 0.74 / 0.38 / 0.23 GB | | 2.95 / 1.52 / 0.92 GB | bf16 exceeds the budget |

At 4M with FP8 keys, VRAM holds 1.52 GB of indexer keys plus 0.25 GB of workspace (main + MTP) and about 0.7 GB of hot blocks (`memory::hot_blocks_for_budget`).

### Task 4: MRoPE
`forward_mrope` is implemented as described under Status. `hf_parity_mrope_with_engine` feeds HF rotary + attention 3-D `position_ids` for a text / image(18×25) / text / image(31×14) / text layout, with positions from HF's own `get_vision_position_ids`; 3365 of 4208 tokens have rotary position ≠ cache index. Results:
- **Rust reference vs HF-bf16:** selection identical except exact ties; output 2.5e-3.
- **Engine, every row of 2 prefill chunks plus decode:** selection identical except exact ties. Output 2.5e-3 against the same-math reference and 3.9e-2 against HF, the same FP8-KV cost as text.
- **Text consistency:** a text-only prefix gives bit-identical output through `forward` and `forward_mrope`.
- **Persist/load/truncate:** `tiers::mrope_prefix_persist_load` shows a persisted multimodal prefix decodes bit-identically, and truncate inside the image then re-run is bit-identical.

## Integration: what M1 must call (moe-engine; moe-kv does not edit it)
1. **Construction** (engine.rs, `AttnKind::Sparse`), recommended `KvOptions`:
   - `max_context`, `cold_dir`.
   - `hot_blocks`: from `moe_kv::memory::hot_blocks_for_budget(layers, n_seqs, &opts, vram_context_budget)`.
   - `warm_blocks` = RAM budget / 82,944 B (18 GB ≈ 217K blocks for the main instance).
   - `idx_fp8: false` for max_context ≤ 2M (exact selection), `true` for 4M. `idx_q4: true` only if VRAM forces it.
   - `chunk`: 512. 1024 is slightly faster up to 256K but slower past 512K (see the task 1 table), and costs about 2× workspace.
   - `chunk_select`, `mma_attention` and `stage_blocks: 1024` are on by default.
   - The MTP instance shares nothing; give it about 1/10 of the pools, as today.
2. **Text:** `FullAttention::forward(seq, layer, x, pos0, out, stream)` (unchanged).
3. **Multimodal:** once a sequence contains any image or video token, call `forward_mrope(seq, layer, x, pos0, rope_pos, out, stream)` for **every** later chunk, text included.
   - `pos0` is the cache index; `rope_pos[i] = [t, h, w]` from HF `get_rope_index`, so text after an image continues at max+1, not at the cache index.
   - Calling `forward` on such a sequence means rotary position = cache index.
   - Use the same positions for the MTP layer.
   - **`SplitAttention` (adapters.rs) must override `forward_mrope`** and dispatch to the inner `AttnImpl::Sparse` and to the MTP instance. Today the trait default bails on non-text positions.
4. **Prefix KV:** `SparseAttention::persist_prefix(seq, &path)` and `SparseAttention::load_prefix(&path) -> SeqId` are inherent methods.
   - Call them on the main **and** the MTP instance, with separate files, next to the engine's own linear-attention and conv states.
   - The file holds a JSON header, then per layer the indexer keys and full blocks, then the MRoPE group positions.
   - A loaded prefix references its blocks **in place** in the file (NVMe tier, loaded lazily), so keep the file until the sequence is freed.
   - The file must match `layers`, `idx_fp8`/`idx_q4` and the block layout, otherwise loading errors out.
   - To branch a cached prefix: load, then `truncate`, which is valid.
5. **Streams:** use one compute stream per sequence for all `forward*` calls. `truncate`, `free_seq`, `persist_prefix` and `load_prefix` synchronise internally.
6. **Telemetry:** `stats` (KvStats: promotions, NVMe loads, `chunk_redo_rows`), `memory_report()` and `tier_counts(seq, layer)`.

## Fixed: intermittent `tiers` failure in release (integrator report)

Symptom: `tier_results_identical` "C RAM/NVMe: decode step 0 differs" in ~1/3 of release runs, only when the
test binary runs its tests in parallel threads. Root cause: the fallback top-k's global histogram
(`Ws::ghist`, cudaMalloc'd, never initialised) is accumulated with atomics and only cleared *after* use by
`idx_fb_pick_kernel`, so the first fallback of an engine summed onto whatever bytes the allocator returned.
Fresh memory is usually zero; memory recycled from buffers freed by other engines / threads is not -> a bogus
bin was picked, the row fell through to the ordered tie pass with v=0, and the lowest-index positive groups were
selected. Case C is the first decode after `truncate` (warm start reset -> first fallback). Tiering was not
involved (all copies verified consistent).
Fix: `idx_thresh_kernel` clears each row's histogram on every select call (plus zero at allocation).
Also fixed while auditing: (1) write-back epochs - a sync point mid-forward marked later write-backs of the same
forward as complete, so an eviction could spill a pinned slot to NVMe before its D2H landed; each write-back
now gets a fresh ticket; (2) the one-time `cudaFuncSetAttribute` init is now thread-safe.
Guards: `fallback_select_independent_of_allocator_state` poisons the allocator before building an engine (fails
6/6 runs with the clear disabled); `verify_copies` checks hot/warm/cold copies and the device table agree at
every phase of the tier test. Result: tiers binary 22/22 release runs green, full release suite green.

## How to run
```
. C:\dev\moe-engine\env.ps1; $env:CARGO_TARGET_DIR="C:\dev\moe-engine\target\m5"
cargo test -p moe-kv --release                                          # 28 tests (~1.5 min; hf_parity needs the venv)
cargo test -p moe-kv --release --test hf_parity kv_compression -- --ignored --nocapture   # task-3 accuracy study
cargo run -p moe-kv --release --bin kv_harness -- --help                 # long-context harness (take the big lock)
cargo test -p moe-kv --release --test long  -- --ignored --nocapture    # 256K tokens, tiered (~4 min)
cargo test -p moe-kv --release --test bench -- --ignored --nocapture    # decode latency 8K/128K/1M
```
Tests use ≤ ~0.5 GB VRAM. The 1M bench pins 1.36 GB of RAM. Every test deletes its files under `fast\`.

## Reference and tolerances
`src/reference.rs` is an independent CPU reference of the HF math: bf16 activations with torch op rounding, f64 accumulation. It was written against `refsrc/modeling_qwen4_moe.py`, `masking_utils.py`, `cache_utils.py` and `modeling_rope_utils.py`, fetched from transformers main.
- **"same math":** the reference applies the engine's FP8 K/V (and FP8 indexer-key) storage quantisation. Tolerance: rel L2 ≤ 1e-2.
- **"hf-bf16":** the reference uses HF's bf16 KV cache. This measures the cost of FP8 KV storage. Tolerance: ≤ 6e-2.
- **torch:** the project venv had no torch/transformers during M5 (only pip was installed), so the reference is Rust rather than torch. See Gaps.

## Measured in round 1 (RTX 4060 Ti, release; superseded where Round 2 above has newer numbers)
**Accuracy (tests/attention.rs, 2300-token prefill + 6 decode steps, random weights):**

| quantity | result |
|---|---|
| Dense rows vs same-math reference | rel L2 3e-7 … 1.9e-3 |
| Dense rows vs hf-bf16 | 2.6e-2 … 3.8e-2 (= FP8 E4M3 K/V quantisation; row 0 is pure V quantisation) |
| Sparse rows, selection vs same-math reference | **identical** (overlap 1.0000) for bf16 and FP8 indexer keys and with YaRN ×4 |
| Sparse rows, output vs same-math reference | 7e-4 … 1.7e-3 |
| FP8 vs bf16 compressed keys | 1–4 of 512 boundary groups differ (overlap 0.992–0.998) |
| Linear kernels (FP8 block and BF16, T = 1…130) | rel L2 1.6e-3 (bf16 output rounding) |

**256K synthetic, 1 layer (tests/long.rs):**
- **Setup:** 4096 blocks; hot 1024, RAM 1536, about 1600 on NVMe.
- **Prefill:** 218 s, i.e. 1.2K tok/s. This is the O(n²) indexer prefill with random queries, so the warm start mostly falls back.
- **Decode:**
  - Correctness: selection overlap 1.0000, gap 0; output vs same-math reference 8e-4 … 1.3e-3.
  - Speed: 17–19 ms wall per step, with random queries and NVMe loads on the path.
- **NVMe-only re-decode** after `demote_all`: bit-identical.

**Tiering (tests/tiers.rs):**
- Prefill and decode outputs are **bit-identical** for all-VRAM, mixed, RAM-zero-copy and NVMe-only placements.
- `truncate` (to 3001 / 2944 / 4998) gives bit-identical results to a fresh prefill.
- A loaded prefix gives bit-identical results to the original sequence.

**Decode latency per layer** (one full-attention layer incl. projections, 1 token; GPU time median after 32 warm-up steps; synthetic KV via `synth_fill`):

| context | placement | queries | ms/layer | promoted/step | NVMe loads/step |
|---|---|---|---|---|---|
| 8K | RAM→VRAM | correlated | 0.166 | 0 | 0 |
| 8K | RAM→VRAM | random | 0.167 | 0 | 0 |
| 128K | VRAM 1024 + RAM | correlated | 0.48–0.59 | 1.5–2.5 MB (24–39 blk) | 0 |
| 128K | VRAM 1024 + RAM | random | 0.93–0.95 | 4.0 MB (63 blk, = cap) | 0 |
| 1M | VRAM 4096 + RAM (all 16K blocks) | correlated | **1.32** | 4.0 MB | 0 |
| 1M | VRAM 4096 + RAM (all 16K blocks) | random | 3.00 | 4.0 MB | 0 |
| 1M | VRAM 4096 + RAM 8192 + NVMe 8192 | correlated | 3.0–4.1 | 3.1–4.0 MB | 29–46 |
| 1M | VRAM 4096 + RAM 8192 + NVMe 8192 | random | 6.4–7.7 | 4.0 MB | 124–185 |

"correlated" means x drifts slowly (x ← 0.97x + noise), like consecutive tokens; "random" means independent inputs (worst case: the warm start never helps and every selected block is new).
At 1M with RAM-resident KV, 10 layers ≈ 13 ms per token for attention. NVMe reads on the critical path cost several ms per layer.

**4M memory plan** (tests/yarn_memory.rs, 11 layers including MTP, FP8 indexer keys, chunk 512):

| item | size |
|---|---|
| VRAM indexer keys | 1452 MB |
| VRAM tables + rings | 8 MB |
| VRAM workspace | 58 MB |
| VRAM hot pool (16,410 blocks; per-step working set ≤ 5632) | 1042 MB |
| **VRAM context total** | **2560 MiB = 2.5 GiB ✓** |
| Attention weights (FP8) | 300 MB |
| RAM warm tier | configurable (12 GiB in the test) |
| NVMe | 44.7 GB (KV payload total 57 GB at 4M ×11 layers) |

With bf16 indexer keys, the 4M configuration would need 2.81 GiB before any hot blocks, which is why FP8 indexer keys are the default.
At 1M, everything fits in RAM (14.3 GB), and the VRAM context is 0.92 GB with 8192 hot blocks.

## Known gaps / next steps
- **4M decode** is about 12 tok/s with the 18 GB RAM tier: synchronous 83 KB NVMe block loads. Next steps:
  - Group-granular NVMe reads.
  - Prefetch from the previous selection; MTP or the next layer could hint it.
  - Drop the raw indexer keys from the RAM tier, keeping them on NVMe only (20% denser).
  - An FP8-K + 4-bit-V NVMe tier, promoted to FP8 in RAM/VRAM.
- **Long-context prefill is PCIe-bound** once the KV exceeds the hot pool. Each chunk stages its selected groups from RAM (≤ 16K groups per chunk-layer; any overflow is read zero-copy).
  - Larger chunks do not help: chunk 1024 is 12% slower in the 512K–1M window.
  - A layer-major prefill order (all chunks of one layer, then the next layer) would let the KV stay hot, but needs engine support.
- **FP8 indexer keys:** about 1% selection difference vs HF. Use bf16 keys at ≤ 2M (recommendation above).
- **BF16-KV mode:** not implemented (needs a 2× block layout). It is measured as the exact reference: 5e-3 vs HF.
- **Host sync for NVMe:** one per layer step while a sequence has NVMe-only blocks.
- **Stream assumption:** all `forward*` calls for a sequence use the same compute stream.
- **Selection order:** the fp32 softmax uses ascending token order. HF eager casts probabilities to bf16; the engine keeps fp32 (hi+lo split in the mma kernel).

## API change requests
1. ~~3-D positions for MRoPE~~: done with `forward_mrope` (in moe-api). `SplitAttention` still has to forward it (M1).
2. Optional trait methods for prefix caching (`persist_prefix`/`load_prefix`). Today they are inherent on `SparseAttention`, which is reachable through `AttnImpl::Sparse`.
3. Pass `KvOptions` (idx key format, chunk, pools) through the engine config.
4. Optional: `fn hint_positions(seq, layer, next_selection)` for cross-layer or MTP-driven KV prefetch, which is the biggest 4M lever.

## Round 2c changes (M1, 2026-12-07; moe-kv edited by M1 this round)
- **Raw indexer keys leave the warm/cold tiers.** `WARM_BYTES = HOT_BYTES` (66,560): the warm RAM pool and the NVMe spill
  records hold only the hot payload. The raw keys (RAW_BYTES 16,384 per block) are staged in a pinned ring
  (`raw_stage`, 1024 slots) at write-back and flushed to a separate raw file (`ColdStore::write_raw/free_raw`, files
  `kv_raw_<pid>_<n>.bin`). `read_payload` reassembles HOT + raw (stage, raw file, or synthesized zeros). This cuts the
  warm tier per block by 20%, so the 1M KV fits in RAM at the same budget. `KvMemory` gains `nvme_raw`.
- **`SparseAttention::warm_up(seq, hot_recent, stream) -> WarmUpReport`**: after a long prefill or a prefix load,
  moves NVMe-only complete blocks into free warm slots (sorted constant-stride span reads, ≤192 records, 8 threads),
  then promotes the last `hot_recent` complete blocks per layer into free hot slots (`moe_kv_copy_blocks`). With no
  NVMe-only blocks left, decode has no per-layer selection read-back or NVMe load. `cold_blocks(seq)` reports what
  is still NVMe-only. 128K: load + warm-up 0.84 s for 22,077 blocks.
- **Truncate fast path** (MTP rollback): when every dropped block is incomplete, VRAM-only, unpromoted and has no raw
  copy, truncate is host bookkeeping only (no stream work, no sync). The indexer warm start is invalidated with a
  flag; the next `forward_chunk` launches `moe_kv_sref_reset`.
- **`moe_kv_sel_save`** replaces 4 epilogue memcpys with one kernel (WDDM kernel↔copy switches cost ~20 µs each).
- **Block-table uploads** go through a pinned ring (`TAB_RING` = 128K u64) and `moe_kv_copy_u64`; events guard ring
  reuse. Ranges larger than a quarter of the ring use the old pageable memcpy.
- `persist_prefix` writes in batches of 64 blocks; `load_prefix` records the raw-key location inside the prefix file.
- Tests: `tiers.rs` case E (demote to NVMe, `warm_up`, decode bit-identical) and a `warm_up` after `load_prefix`.

## Round 2d (M1, 2026-12-07): FP8 indexer-key shadow measurement
* `KvOptions::idx_shadow` (default 0; engine `kv_idx_shadow`, CLI `--kv-idx-shadow N`). With bf16 indexer keys, each
  sparse decode row also converts the keys to an FP8 shadow copy (`moe_kv_idx16_to_fp8`, bit-identical to the FP8
  compress path, converted lazily per group), runs `moe_kv_select` on it with its own warm start and records the
  overlap of the two selections (rows with > 512 visible groups; `KvStats::shadow_rows/overlap_sum/overlap_min`).
  Mode 2 attends over the FP8 selection instead (so `--force` + `moe compare` measures the output effect of FP8 keys
  alone, on the same bf16 prefix). Main layers only; the MTP layer keeps mode 0. Costs ~1.5 ms/token while on.
* **Measured** (README needle haystack, greedy 64 tokens from the saved prefixes, MTP off; 10 sparse layers):

| context | selection overlap mean / min | A vs FP8-selection (mode 2): argmax, KL mean / worst | noise floor (A vs A forced) |
|---|---|---|---|
| 128K | 0.973 / 0.949 | 57/65, 0.053 / 0.565 nats, same tokens for 16/64 | 64/65, KL 0.0022 |
| 1M | 0.963 / 0.924 | 55/65, 0.086 / 1.25 nats, same tokens for 13/64 | 65/65, KL 0 |

  Needle found in all runs. **Recommendation: keep `auto` (FP8 only beyond 2M); FP8 keys at 1M stay opt-in
  (`--kv-idx-fp8 on`)** as a speed mode: they cost a 3-8% different selection and a per-token output shift of
  ~0.09 nats (40x the run-to-run noise, more than FP8-vs-BF16 dense weights at 0.047) for ~+10-15% decode speed at
  1M. A cheap way to get both: FP8 scan for ~1.25x the budget, then re-score those candidates with the bf16 keys (not
  done; needs the bf16 keys kept next to the FP8 ones).
## Round 2e (M1, 2026-12-07): FP8 scan + bf16 rerank, sparse table updates

* **`KvOptions::idx_rerank`** (moe-engine: auto = on with bf16 keys up to 1M context; `--kv-idx-rerank
  auto|on|off`). Decode rows (T <= 8) run the threshold + scan over an FP8 copy of the bf16 indexer keys
  (`ensure_fp8_copy`, shared with idx_shadow; incremental `moe_kv_idx16_to_fp8`), then `idx_rescore_kernel`
  replaces the ~1.5K candidate scores by exact bf16 scores before the exact top-512 (`moe_kv_select` fp8 = 3;
  the fallback path scores in bf16). Cost: the FP8 copy (+50 % indexer-key VRAM).
  Measured at 1M (bf16 prefix, MTP off, 2nd repeat): 48.7 tok/s vs 46.0 without; selection overlap vs pure bf16
  (`--kv-idx-shadow 1`, which now compares against bf16 when rerank is on): mean 1.0000, min 0.9922 over 970
  rows (plain FP8 keys: 0.963 / 0.924). Needle found. Test `short_vs_reference_idx_rerank`.
* **Sparse table updates:** at 1M a dense dirty range of ~16K table entries per layer wrapped the 128K-entry
  staging ring every token and forced host syncs (7 ms/token of host time). `flush_tables` now uploads
  (index, value) pairs (`moe_kv_scatter_u64`) when every push was kept and the distinct entries are fewer than
  half the range.
* Diagnostics: `sync_at` / `sync_stats_report()` count host syncs by (original) source line;
  `MOE_KV_SYNC_STATS=1` makes the moe CLI print them.

## Round 3: TurboQuant KV (agent Q, 2026-12-07)

### What and why
* **Research summary.** I looked at TurboQuant / PolarQuant and the community ports:
  * TurboQuant+ (llama.cpp) and the AMD/vLLM 4-bit paths all drop the QJL residual ("QJL hurts, PolarQuant works").
  * K is more sensitive than V.
  * A random rotation makes every coordinate approximately N(0, |x|²/D), so one scalar Lloyd-Max codebook plus one norm per vector is near-optimal.
* **Offline study on real K/V.** Script: `scratchpad tq_study.py`. Data: FP8 blocks of the 128K prefix, layers 0/4/9, both kv heads.

  | format | per-vector rel-L2 |
  |---|---|
  | FP8 | 0.026 |
  | naive int4 g32 | 0.10–0.11 |
  | tq4 | 0.0965 (Lloyd-Max bound 0.0975) |
  | tq4 without rotation, V | 0.147 |
  | tq5 | 0.050 |
  | tq3 | 0.187 |

  * Rotation is essential.
  * Gain choice for peaked attention, K-only output error: proj gain (`<y,ŷ>=|y|²`) 0.047, least-squares 0.053, raw norm 0.087.
  * QJL: tq3 K + 1-bit QJL residual gives 0.147, worse than tq4 at 0.047, so **no QJL** (it adds variance to every logit, and softmax magnifies that).
* **Format** (`src/tq.rs`, `cuda/kv.cu` "TurboQuant" section). Per 256-dim head vector:
  * Rotation: sign flips (hash-seeded, `SALT_KV`) followed by an unnormalised Walsh-Hadamard transform inside a warp (8 values per lane: in-thread stages, then xor-shuffles).
  * Codes: the nearest centroid of a bf16-exact N(0,1) Lloyd-Max codebook (3/4/5 bit).
  * Scale: one f32 gain G = (|y|²/<y,c>)/√D, stored in the old FP8 scale slot.
  * Rotated-domain attention:
    * The query is rotated once in the post kernel (bf16).
    * The tile loaders turn codes into bf16 centroids in shared memory, which is exact. The per-token gain multiplies the logit (K) and P (V), exactly like the FP8 scale.
    * The V accumulator is un-rotated once per head in the epilogue.
  * There is no un-rotation of K anywhere.
  * The encoder is bit-identical between CUDA and `tq::encode` (same op order, `_rn` ops), so tests compare codes and gains bit-exactly.
* **Formats** (`KvOptions::kv_format`, CLI `--kv-dtype`). Block = 64 tokens × 2 kv heads; the RAM tier and NVMe store the same hot block.

  | name | K/V bits | B/token/layer | hot block B | vs FP8 |
  |---|---|---|---|---|
  | fp8 (default) | 8/8 | 1040 | 66,560 | 1.00 |
  | k8v4 | 8/4 | 784 | 50,176 | 0.75 |
  | k8v3 | 8/3 | 720 | 46,080 | 0.69 |
  | k5v4 | 5/4 | 592 | 37,888 | 0.57 |
  | tq4 | 4/4 | 528 | 33,792 | 0.51 |
  | k4v3 | 4/3 | 464 | 29,696 | 0.45 |
  | tq3 | 3/3 | 400 | 25,600 | 0.38 |

  * Raw indexer keys (RAW_BYTES) are unchanged: they live in prefix/NVMe files only.
  * Prefix files record `kv_format` and `idx_tq4`. Loading with another format is rejected with a message.
* **Indexer keys:** `KvOptions::idx_tq4` (CLI `--kv-idx-tq4 on`).
  * Each compressed 128-dim key is stored rotated as 4-bit codes plus an f32 gain: 68 B/group, vs 132 for FP8 and 256 for bf16.
  * The query is rotated in the post kernel (bf16-rounded, so the tensor-core chunk scan and the scalar scan see the same values; chunk select is bit-identical to sequential).
  * `idx_copy_tq4` (`--kv-idx-tq4 scan`) uses a tq4 scan copy instead of the FP8 copy for `idx_rerank` / `idx_shadow`. The selector format code is 5 = tq4 scan + bf16 rerank. `moe_kv_idx16_to_tq4` is bit-identical to the compress path.

### Quality
**HF parity at 8K.** `hf_parity kv_compression_accuracy` (ignored test). Real HF module code with random weights; 34 rows; HF's own selection; output rel-L2 vs HF-bf16, worst / mean. The Rust reference emulates each format exactly as the engine stores it. The engine equals that reference to 2–4e-3 (tests below).

| K/V | B/token/layer | worst / mean |
|---|---|---|
| bf16 (HF) | 2048 | 5.4e-3 / 5.0e-3 |
| fp8 | 1040 | 3.55e-2 / 3.32e-2 |
| k8v4 | 784 | 9.41e-2 / 8.73e-2 |
| k8v3 | 720 | 1.74e-1 / 1.64e-1 |
| k5v4 | 592 | 1.03e-1 / 9.49e-2 |
| tq4 | 528 | 1.30e-1 / 1.20e-1 |
| k4v3 | 464 | 1.98e-1 / 1.84e-1 |
| tq3 | 400 | 2.59e-1 / 2.34e-1 |
| (old study) int4 g32 K+V | 576 | 1.32e-1 / 1.24e-1 |

| indexer keys | B/group | selection = HF (mean / worst row) |
|---|---|---|
| bf16 | 256 | 100% / 100% |
| FP8 | 132 | 98.9% / 98.2% |
| q4 g32 | 84 | 95.7% / 93.6% |
| tq4 | 68 | 95.8% / 93.6% |

* **The target "4-bit ≤ FP8's 3.3e-2" is not met, and cannot be met** by any 4-bit-per-coordinate scheme on this metric. With Gaussian random weights, the output error tracks the per-vector V error. The rate-distortion floor at 4 bits is 2^-4 = 0.0625 rel-L2, and Lloyd-Max sits at 0.0975. FP8 (E4M3, effectively 3 mantissa bits plus a per-element exponent) is ~0.026.
* With random weights, tq4 is not better than int4 g32. The rotation pays off on real K/V with outlier channels; on real FP8 K/V the per-vector errors were 0.0965 vs 0.10–0.11.

**Real model, `moe compare`.** Baseline = FP8-KV engine. 32 teacher-forced tokens + prefill row; MTP off; KL in nats. "Noise" is FP8 vs FP8 (a second run, forced), which gives the run-to-run floor from GPU atomics order.

| prompt | noise: argmax, KL mean / worst | tq4 | k8v4 | k5v4 | tq3 | tq4 + tq4 idx | fp8 + tq4 idx |
|---|---|---|---|---|---|---|---|
| sky (27 tok) | 32/33, 0.0039 / 0.037 | 32/33, 0.0033 / 0.028 | 33/33, 0.0048 / 0.052 | 32/33, 0.0036 / 0.035 | 32/33, 0.0036 / 0.039 | 32/33, 0.0055 / 0.044 | 32/33, 0.0037 / 0.027 |
| fib (39 tok) | 33/33, 0.0006 / 0.014 | 33/33, 0.0021 / 0.026 | 33/33, 0.0024 / 0.024 | 32/33, 0.0044 / 0.050 | 33/33, 0.0102 / 0.112 | 32/33, 0.0030 / 0.026 | 33/33, 0.0006 / 0.014 |
| needle 8K | 33/33, 0.0014 / 0.012 | 33/33, 0.0093 / 0.102 | 33/33, 0.0073 / 0.071 | 33/33, 0.0102 / 0.099 | 32/33, 0.0196 / 0.229 | 33/33, 0.0037 / 0.019 | 33/33, 0.0051 / 0.058 |
| needle 32K | 33/33, 0.0018 / 0.018 | 32/33, 0.0071 / 0.052 | 31/33, 0.0119 / 0.107 | 32/33, 0.0125 / 0.110 | 32/33, 0.0159 / 0.136 | 31/33, 0.0192 / 0.311 | 32/33, 0.0198 / 0.173 |

* Short prompts (< 2K tokens, dense attention over all tokens): every format is at the noise floor.
* At 8K–32K:
  * tq4 costs 0.007–0.009 nats/token mean KL vs FP8, about 4–5x the run-to-run floor and below the cost of FP8 indexer keys (0.05–0.09, Round 2d).
  * k8v4 and k5v4 are not measurably better than tq4.
  * tq3 is ~2x tq4.
* The tq4 indexer keys at 32K (0.019 / 0.31) cost about as much as the whole KV change. They are a selection change, like FP8 keys.
* For context: FP8 vs BF16 dense weights in the M1 table is 0.047 nats.

### Memory
`yarn_memory kv_format_memory_table` prints these. 11 layers (10 main + MTP), one sequence.

| format | full-context K/V, 128K / 1M / 4M | 6144+614-block hot pool | tokens/layer in a 400 MB hot pool |
|---|---|---|---|
| fp8 | 1.50 / 12.0 / 48.0 GB | 429 MB | 36.7K |
| k8v4 | 1.13 / 9.04 / 36.2 GB | 323 MB (−106) | 48.6K |
| k5v4 | 0.85 / 6.83 / 27.3 GB | 244 MB (−185) | 64.4K |
| tq4 | 0.76 / 6.09 / 24.4 GB | 218 MB (−211) | 72.2K |
| tq3 | 0.58 / 4.61 / 18.5 GB | 165 MB (−264) | 95.3K |

* The full context K/V sits in the pinned RAM tier (or NVMe), so **RAM per token halves with tq4**:
  * 1M fits in 6.1 GB instead of 12 GB, which leaves ~6 GB of the 64 GB box free.
  * 4M needs 24.4 GB instead of 48 GB, so most of it is RAM-resident instead of NVMe.
* **Indexer keys** are the biggest VRAM item at long context:

  | context | bf16 + FP8 rerank copy (default) | tq4 indexer keys |
  |---|---|---|
  | 1M | 1067 MB | 187 MB |
  | 4M | 1452 MB (FP8 keys) | 748 MB |

* **VRAM freed**, one sequence, default hot pool (6144 main + 614 MTP blocks):
  * tq4 KV frees **211 MB**.
  * tq4 KV + tq4 indexer keys frees 211 + 880 = **1.09 GB at 1M** and 211 + 110 = 0.32 GB at 128K.
* Expert cache trade: `memory::hot_blocks_for_budget(11, 1, &opts, budget)` divides by `kv_format.hot_bytes()`. The same 2.5 GiB context budget buys:

  | context | fp8 | tq4 | tq4 + tq4 indexer keys |
  |---|---|---|---|
  | 128K | 36,264 hot blocks | 72,423 | 75,837 |
  | 1M | 21,394 | 43,133 | 70,440 |

  Equivalently, keep the hot-block count and give the freed bytes to the expert cache (`vram_cache_gb`): ~0.2 GB with tq4 KV alone, ~1.1 GB at 1M with tq4 indexer keys too.

### Multi-sequence decode (lead's 262K-concurrency requirement)
* **`FullAttention::forward_multi(layer, &[AttnItem{seq, x, pos0, out}], stream)`.** This is a new moe-api default method that loops over `forward`.
* **`SparseAttention` override** (`forward_multi_impl`):
  1. It runs every item's projections and selection first. Each item has its own q/gate/sel buffers (`MultiSlot`, swapped into `ws`, no copies).
  2. It then syncs the stream **at most once per layer**, reading back the selections of the items whose (seq, layer) has NVMe-only blocks.
  3. It then runs cold loads, attention and o_proj per item.
* `forward_chunk` is split into `chunk_pre` and `chunk_post` without behaviour change.
* Items with T > 8, MRoPE state or duplicate sequences take the per-item path.
* `chunk_post` re-checks `n_cold`, so a block pushed to NVMe by another item's write-back is still loaded. That costs one extra read-back.
* Test `tiers forward_multi_matches_forward[_tq4]`: 3 sequences, T = 1/3/1, tiny pools with NVMe spills. Outputs are bit-identical to per-item `forward`, and decode `sync_selects` drops from 15 to 8.
* **The remaining sync condition is "some (seq, layer) has NVMe-only blocks".** There is no exact way to skip it: the indexer may pick any visible group, and the count of cold blocks in a selection can only be read after the select. The robust fix is sizing: a warm tier that holds all B sequences means no cold blocks and no syncs.
* **Per sequence at 262K** (11 layers, full capacity). VRAM is indexer keys + tables/ring/selection; the hot pool is shared. RAM is the whole K/V in the warm tier.

  | config | VRAM/seq | RAM/seq |
  |---|---|---|
  | fp8 KV, bf16 idx + FP8 rerank copy (default ≤1M) | 278 MB | 3.00 GB |
  | fp8 KV, bf16 idx, no rerank | 187 MB | 3.00 GB |
  | fp8 KV, FP8 idx | 102 MB | 3.00 GB |
  | fp8 KV, bf16 idx + tq4 rerank copy | 234 MB | 3.00 GB |
  | tq4 KV, bf16 idx + FP8 rerank copy | 278 MB | 1.52 GB |
  | tq4 KV, tq4 idx | 58 MB | 1.52 GB |

  With ~12 GB of free RAM that is ~4 sequences at 262K with fp8 and ~7–8 with tq4.

### Real model: needle, quality at 262K, speed
Single sequence; prefixes made natively in each format (`fast\q3_p128k_*`, `q3_p262k_*`, `q3_p1m_tq4`); `--ignore-eos` 64-token decode from a loaded prefix; two repeats per row ("a / b"). Same binary and same session.

**Needle.** FOUND in every run:
* 4K, 128K, 262K and 1M (fp8 and tq4).
* tq4 + tq4 indexer keys at 128K and 262K.
* moe compare 8K/32K baselines.

**moe compare at 262K** (vs the fp8 prefix + fp8 engine, 32 forced tokens):

| | argmax | rel-L2 mean / worst | KL mean / worst |
|---|---|---|---|
| fp8 noise | 33/33 | 0.062 / 0.189 | 0.0012 / 0.013 |
| tq4 | 31/33 | 0.119 / 0.292 | 0.0108 / 0.075 |
| tq4 + tq4 idx | 31/33 | 0.126 / 0.328 | 0.0129 / 0.100 |

**moe compare at 1M** (vs fp8, 32 forced tokens):
* fp8 noise: 31/33, KL 0.0041 / 0.045.
* tq4: 31/33, KL 0.0144 / 0.063.

**Indexer selection overlap vs bf16 keys** (`--kv-idx-shadow 1`, 650 sparse decode rows, mean / min):

| scan keys | 128K | 1M |
|---|---|---|
| FP8 keys | 0.973 / 0.951 | 0.964 / 0.936 |
| **tq4 keys** | **0.907 / 0.822** | **0.878 / 0.775** |
| tq4 scan + bf16 rerank (`--kv-idx-tq4 scan`) | 1.0000 / 0.998 | 0.998 / 0.912 |

At 1M, decode with the tq4 rerank copy runs at 35.0 tok/s (MTP off), the same as with the FP8 copy.

* Pure tq4 indexer keys select clearly differently from bf16. The selection is less faithful than with FP8 keys, but the end-to-end effect (KL above) is small, because the swapped groups have near-tie scores.
* tq4 scan + bf16 rerank keeps the exact selection at 64 + 4 B/group extra instead of 132 for the FP8 copy.

**Decode tok/s** (MTP off / `--spec 3`):

| context | fp8 | tq4 | tq4 + tq4 idx |
|---|---|---|---|
| 4K (`--long 4000`) | 43.6, 44.2 / 62.2, 61.9 | 38.5, 45.0 / 60.3, 58.3 | |
| 128K | 37.0, 37.7 / 42.7, 40.3 | 37.0, 37.0 / 45.3, 43.5 | 38.4, 36.7 / 47.5, 41.6 |
| 262K | 35.5, 37.4 / 42.5, 41.9 | 36.8, 36.3 / 44.5, 42.2 | 36.6, 36.6 / 42.6, 42.3 |
| 1M (bf16 idx + FP8 rerank) | 35.1, 34.7 / 40.1, 33.4* | 34.1, 34.5 / 41.7, 43.9 | |

* Single-sequence decode speed is unchanged within noise. One-sequence decode is MoE-bound, and the sparse-attention kernels read 2x fewer bytes but were not the bottleneck.
* The spec-3 spread comes from varying acceptance (70–77%).
* \* That run's MTP controller fell to k=1 at 50% acceptance; this is MTP variance, not KV.
* Prefill:

  | context | fp8 | tq4 |
  |---|---|---|
  | 128K | 1964 tok/s | 1897 tok/s (the encoder runs in the post kernel) |
  | 262K | 1763 tok/s | 1797 tok/s |
  | **1M** | **943 tok/s (18.3 min)** | **1228 tok/s (14.1 min)**: long-context prefill is staging/PCIe-bound and tq4 halves the bytes |
* 1M prefix load + warm-up: 3.5–3.9 s with fp8 (14.75 GB of RAM tier) vs 1.7–2.1 s with tq4 (8.92 GB).

* Prefix load + warm-up at 262K: 0.77 s with fp8 (3.72 GB) vs 0.40 s with tq4 (2.25 GB). Process private RAM is 1.7 GB lower, and device VRAM ~0.2 GB lower.
* The speed win of tq4 is capacity: 2x the tokens per GB of RAM/VRAM, which means more sequences per box (262K: ~7–8 vs ~4) and more of a long context in the hot pool / RAM instead of NVMe.

### Recommendation
* **Keep FP8 as the default.** The 4-bit target "≤ FP8 rel-L2" is not met, and no 4-bit scheme can meet it (see above).
* **`--kv-dtype tq4` is the capacity mode.** It costs ~0.007–0.011 nats/token mean KL vs FP8 at 8K–262K (5–9x the run-to-run floor; for scale, FP8 vs bf16 dense weights is 0.047). It halves KV RAM/VRAM, finds the needle at every length tested, and keeps single-sequence decode speed. It is the right choice for multi-sequence 262K serving and for 1M–4M contexts that otherwise spill to NVMe.
* **Indexer keys:** `--kv-idx-tq4 on` saves the most VRAM (1M: 880 MB), at a measurable selection change (0.91 overlap). `--kv-idx-tq4 scan` (bf16 keys + tq4 rerank copy) is exact and saves 64 B/group vs the FP8 copy.
* **tq3 is not recommended.** Its KL is ~2x tq4 and some argmax flips happen early.
* **k8v4 / k5v4** were not measurably better than tq4 on the real model, so tq4 is the better trade.

### Tests added
* `kernels tq_encode_bit_exact`: CUDA encoder vs `tq::encode`, codes + gains bit-exact (dim 256 × 3/4/5 bits, dim 128 × 4 bits, including zero and constant vectors).
* `attention`:
  * `short_vs_reference_{tq4,tq3,k8v4,k5v4,k8v3,k4v3_idx_fp8}`: engine vs the format-emulating reference, same-math 2–4e-3. hf-bf16 bounds are 0.2 for 4-bit formats and 0.35 for 3-bit formats.
  * `short_vs_reference_idx_tq4[_kv_tq4]`: selection overlap 1.0 vs the same-key reference.
  * `chunk_select_matches_sequential_tq4`: bit-identical, 0 differences.
  * `mma_attention_matches_scalar_{tq4,k5v4,k8v3}`: rel-L2 ~7e-4.
* `tiers`:
  * `*_tq4/_k5v4/_k4v3/_k8v4/_tq3`: bit-identical across VRAM/RAM/NVMe, truncate, prefix persist/load and MRoPE persist.
  * `forward_multi_matches_forward[_tq4]`: also covers `promote_quota`.
* `yarn_memory`:
  * `memory_accounting_matches_allocation_formats`: plan == allocation for every format × indexer option.
  * `kv_format_memory_table`.
* `hf_parity kv_compression_accuracy` (ignored): extended with all formats and tq4 indexer keys.

### Not done / limits
* **No FP8 → tq prefix converter.** Prefixes are regenerated natively: 1M takes ~23 min of prefill.
* **`promote_quota` is untested on the real model.** It is a measured-by-C knob.
* **`forward_multi` still syncs once per layer** while any batched (seq, layer) has NVMe-only blocks. Size the warm tier for all sequences to avoid it.
* **The KV formats are not wired into the dense (non-sparse) path.** `DenseAttentionBaseline` is FP8/bf16 only.
* **No per-layer mixed formats.** The literature suggests keeping boundary layers at higher precision; this was not tried.

## Round 3b: shared prefix in RAM

* **`SparseAttention::load_prefix_shared(path)`:** the first call loads the prefix file into a hidden template
  sequence and warms all its complete blocks into RAM, pinned (`BlockMeta::pin`: never a warm victim). Each call
  returns a sequence whose complete prefix blocks borrow those slots (`BlockMeta::borrowed`). There is no NVMe
  read and no RAM copy per sequence. The incomplete last block and the indexer keys stay per sequence.
* **Release paths:** `drop_block_copies` and the spill-to-cold path drop only the borrow, never the slot.
  Truncating into the prefix makes the new tail block writable in VRAM and drops its borrow first.
* **Template lifetime:** the template lives as long as the `SparseAttention`. Its cost is one sequence's
  device indexer buffers plus one hot block per layer.
* **Tests:** `prefix_shared` and `prefix_shared_tq4`. Borrowers decode bit-identically to the source sequence,
  also after freeing a borrower, warm/hot pressure from another sequence, and truncation into the prefix.
* **Real model, 262K prefix:** the second and later loads take 0.20 s instead of 0.85 s.
