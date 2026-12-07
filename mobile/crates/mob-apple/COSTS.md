# mob-apple cost model for the M5 simulator (agent MC -> agent MD)

Target: MacBook Air M5, 16 GB, 512 GB. The base config has an **8-core GPU**; 10 cores is an upgrade.
Model: Qwen4-35B-A3B UD-Q6_K, 256K context.

Every number carries one of these tags:
- **[hdr]** — exact, from the GGUF header.
- **[meas]** — measured on this PC.
- **[src]** — published; source listed at the end.
- **[est]** — estimate; the reasoning is given.

Nothing here is measured on a Mac. Section 7 lists what to calibrate first.

## 1. Hardware constants

| Quantity | Value | Tag |
|---|---|---|
| Unified memory bandwidth (peak) | 153 GB/s | [src] Apple M5 PR / Air specs |
| Effective bandwidth, decode matvec (Q8_0/Q4_0 GGUF) | 80-86 % of peak = 122-132 GB/s | [src] llama.cpp #4167 M5 rows: 7B Q8_0 tg 18.4 t/s x 7.16 GB = 132 GB/s; Q4_0 31.9 x 3.83 GB = 122 GB/s |
| Effective bandwidth to use for Q6_K/Q5_K matvec | 0.80 x 153 = 122 GB/s | [est] K-quant decode costs more ALU than Q8_0; our mv kernel follows llama.cpp's 2-rows-per-simdgroup layout |
| GPU FP16 / FP32 (10-core) | 8.3-10.3 / 4.2-5.1 TFLOPS | [src] cpu-monkey, flopper |
| GPU, 8-core Air | x0.8 of the 10-core numbers | [est] linear in cores |
| GPU Neural Accelerators (matmul2d / MPP) | about 1.5 TFLOPS FP16 per core, so about 12 for 8 cores | [est] Apple does not publish it; inferred from pp512 gains |
| Effective prefill GEMM, measured proxy | 7B Q4_0 pp512 723 t/s gives 2 x 7e9 x 723 = 10.1 TFLOPS effective (10-core, tensor API) | [src] llama.cpp #4167 + PR #16634 |
| Same, without tensor API (M4-class simdgroup GEMM) | about 3.1 TFLOPS effective (M4 pp512 221 t/s) | [src] #4167 |
| ANE | 16 cores; about 19 TFLOPS FP16 measured on M4 (38 "TOPS" marketing); M5 ANE assumed the same | [src] maderix (M4), [est] M5 |
| ANE effective for 1x1-conv matmul, prefill 64-token chunk | 30-50 % of peak, so about 6-9 TFLOPS | [est] ANEMLL / Apple "neural-engine-transformers" |
| SSD sequential read, Air M5 1 TB | 7.0 GB/s | [src] MacRumors review data |
| SSD, Air M5 512 GB | 5-7 GB/s; sim uses **5.0 GB/s** | [est] NAND count unconfirmed; only 256 GB models were single-NAND historically |
| SSD random 2.5 MB reads (one expert), QD 8-16 | about 80 % of sequential, so **4.0 GB/s**, latency about 0.6 ms each at QD1 | [est] no published random numbers; 2.5 MB is large enough to be near-sequential |
| GPU wired limit, 16 GB (recommendedMaxWorkingSetSize) | 12,124 MiB = 12.71 GB by default; other reports say about 10.7 GB | [src] llama.cpp #15396 / MLX docs |
| Command-buffer commit + wait | 30-60 us | [est] typical Metal round trip |
| Dispatch inside one encoder | 1.5-3 us each | [est] |

## 2. Per-token bytes (decode, one token, no MTP) — `mob_apple::mem_plan::bytes_per_token`

| Stream | 4K ctx | 256K ctx | Tag |
|---|---|---|---|
| Dense weights incl. lm_head (attn 316 MB, DeltaNet 1078 MB, HC 366 MB, router F32 84 MB, shared 134 MB, PLE 42 MB, lm_head Q8_0 540 MB) | 2560 MB | 2560 MB | [hdr] |
| Routed experts: 8 per layer x 40 layers (Q5_K gate/up in L0-15 at 2.30 MB/expert; Q6_K in L16-39 at 2.58 MB/expert) | 790 MB | 790 MB | [hdr] |
| QSA selected KV: min(ctx, 2048) x 10 layers x 1024 elements x 2 B (f16) | 8.4 MB | 41.9 MB | [hdr] |
| Indexer keys: ctx/4 groups x 128 x 2 B x 10 layers | 2.6 MB | 167.8 MB | [hdr] |
| DeltaNet state f32, read + write: 30 x 32 x 128 x 128 x 4 x 2 | 125.8 MB | 125.8 MB | [hdr] |
| Engram rows (SSD, CPU) | 2 KB | 2 KB | [hdr] |
| **Total from RAM at 100 % expert-cache hits** | **3.49 GB** | **3.69 GB** | |
| Bandwidth ceiling at 122 GB/s | **35.0 tok/s** | **33.1 tok/s** | [est] |

## 3. Per-kernel costs (Metal backend, `msl/*.metal`)

Time for each kernel is max(bytes / BW_eff, flops / FLOPS_eff), plus dispatch overhead.

| Kernel | Bytes | FLOPs | BW_eff / FLOPS_eff | Notes |
|---|---|---|---|---|
| `mv_q6k`, `mv_q5k` (GEMV, n_tok < 9) | rows x cols x 6.5625/8 (Q6_K) or 5.5/8 (Q5_K) | 2 x rows x cols x n_tok | 0.80 x BW | Weights are read once for all n_tok ≤ 8, so MTP verification of 2 tokens costs about the same bytes |
| `mv_q8_0` | rows x cols x 8.5/8 | same | 0.85 x BW | |
| `mv_f32` (router), `mv_bf16` (indexer) | 4 or 2 B per weight | same | 0.85 x BW | |
| `mm_*` (simdgroup 32x32 GEMM, prefill) | weights once per 32-token tile column | 2 x M x N x K | about 3 TFLOPS (8-core x 0.8: **2.5**) | Fallback on M1-M4 and when the MPP library fails |
| `mm_mpp_*` (Metal 4 matmul2d) | same | same | **8 TFLOPS** (8-core) | [est] from pp512 723 t/s x 0.8 |
| `moe_gate_up` + `moe_down` | sum of the jobs' expert bytes | 6 x hidden x inter per job | 0.75 x BW | One dispatch per storage group; job table set with setBytes |
| `deltanet_scan` (decode) | state r+w 4 MB per layer + q/k/v | about 4 x 32 x 128 x 128 | 0.7 x BW | 30 layers |
| `deltanet_chunk` (prefill, C=16) | state r+w per chunk, not per token | about 2 x C x dk x dv x heads x 3 per chunk | 1.5 TFLOPS FP32 | Scalar FP32, no tensor ops |
| `qsa_index_f16` | (ctx/4) x 128 x 2 B per layer | 2 x 4 x 128 x ctx/4 | 0.7 x BW | Becomes the biggest attention cost at 256K (168 MB/token) |
| `topk` (k=2048 over ctx/4 groups) | 4 B x ctx/4 | 32 radix passes | about 40 us at 64K groups | [est] |
| `qsa_attn_f16` | 2048 x 1024 x 2 B per layer | 4 x 16 x 256 x 2048 | 0.6 x BW | |
| rmsnorm, rope, silu_mul, hc_mix/inject, conv1d | under 1 MB each | negligible | dispatch-bound | About 18 dispatches per layer |
| **Dispatch overhead per token** | 41 layers x about 18 dispatches x 2 us + 1-2 commits | | | **about 1.6 ms/token** [est]; can be cut with indirect command buffers |

## 4. Decode budget at 256K: where 60-80 tok/s stands

1. **RAM only, 100 % hits, no MTP:** 3.69 GB per token, so 33 tok/s. Adding dispatch overhead gives about 31 tok/s.
2. **Expert misses from SSD.**
   - Misses cost 320 x (1 - h) x 2.47 MB per token at 4.0 GB/s. They overlap with GPU work only if prefetched.
   - The resident arena holds 14 % of experts (f16 KV) or 25 % (fp8 KV) at 256K, and 36 % at 4K. See section 5.

   | Hit rate h | Miss bytes per token | SSD time per token |
   |---|---|---|
   | 0.80 | 158 MB | 40 ms |
   | 0.90 | 79 MB | 20 ms |
   | 0.95 | 40 MB | 10 ms |
   | 0.98 | 16 MB | 4 ms |

   - **SSD misses dominate unless the hit rate is at least 0.97** (or next-layer prediction hides them).
3. **MTP (blk.40, Q8_0 experts at 3.34 MB each, dense 60 MB).**
   - Verifying 1 draft reads the dense weights once, plus the union of experts for 2 tokens (about 1.6-1.8x), plus the MTP layer.
   - That is about 2.56 + 1.35 + 0.09 + 0.33 (KV/idx/state) = **4.33 GB per step**. At 1 + a tokens per step, with acceptance a = 0.7, that is about **48 tok/s** at 100 % hits.
4. **Levers to reach 60-80 tok/s**, each worth modelling in the simulator:
   - (a) The dense weights here are Q8_0. Q6_K dense saves about 0.55 GB/token.
   - (b) lm_head is 540 MB/token. Q6_K saves 0.13 GB; a vocab-pruned or two-stage lm_head saves more.
   - (c) fp8 KV and fp8 indexer keys halve the 0.21 GB at 256K.
   - (d) A bf16 DeltaNet state halves 0.126 GB. This is a numerics risk and needs MA's check.
   - (e) MTP with 2-3 drafts.
   - With a+b+c and 2-draft MTP: dense 1.88 GB, plus a 3-token expert union of about 2.2 x 0.79 = 1.74 GB, plus MTP 0.1 GB, plus KV/state 0.23 GB, gives about 3.95 GB/step. At 31 steps/s x 2.19 tok/step (a = 0.7), that is about **68 tok/s** at 100 % hits, or **about 55 tok/s at h = 0.97** with prefetch.
   - **So the 60-80 tok/s target is only reachable at the low end, with every lever above combined.** I see no other route.
5. **The ANE does not add bandwidth**: it shares the same 153 GB/s. For decode, ANE dispatch latency (about 0.1-0.2 ms per prediction, x 40 layers) makes it a net loss. The ANE helps only in prefill, by freeing GPU ALUs.

## 5. Resident memory per category (Colibri rule: SSD holds everything, RAM holds only the working set)

Output of `mob-apple plan <ctx> <kv>`, default wired limit 12,124 MiB [meas]:

| Category | 4K f16 | 32K f16 | 128K f16 | 256K f16 | 256K fp8 | Placement |
|---|---|---|---|---|---|---|
| Dense weights | 2.020 GB | 2.020 | 2.020 | 2.020 | 2.020 | mmap plus per-tensor no-copy MTLBuffer (16 KiB page window), in the residency set |
| lm_head Q8_0 | 0.540 | 0.540 | 0.540 | 0.540 | 0.540 | Same |
| KV hot tier (11 attention layers incl. MTP) | 0.092 | 0.738 | 2.953 | 5.906 | 2.999 | Shared MTLBuffer |
| Indexer keys f16 | 0.003 | 0.023 | 0.092 | 0.185 | 0.185 | Shared MTLBuffer |
| DeltaNet + conv state | 0.066 | 0.066 | 0.066 | 0.066 | 0.066 | Shared MTLBuffer |
| Scratch, activations, command buffers | 0.101 | 0.101 | 0.101 | 0.101 | 0.101 | Shared MTLBuffer |
| MTP dense | 0.060 | 0.060 | 0.060 | 0.060 | 0.060 | No-copy |
| **Expert cache arena** | **9.831** | 9.165 | 6.880 | **3.835** | 6.742 | One shared MTLBuffer of 2.65 MB slots, filled by F_NOCACHE pread |
| Arena slots (share of 10,240 experts) | 3704 (36 %) | 3453 (34 %) | 2592 (25 %) | 1445 (14 %) | 2540 (25 %) | |
| Engram row cache / tokenizer (CPU, not wired) | 0.134 / 0.067 | | | | | |

Not resident:
- token_embd (417 MB, row-gathered from SSD).
- All 25.3 GB of main experts beyond the arena.
- The 0.86 GB of MTP experts beyond their cache share.
- The 20.5 GB Engram table.

No duplicate copies anywhere: the no-copy buffers alias the mmap pages, and experts exist only in the arena or on the SSD.

At 256K with f16 KV, the KV takes 5.9 GB, leaving the arena 14 %. That argues for **fp8 KV plus a cold-KV tier on SSD**. QSA reads only 2048 selected tokens per layer, but cold reads cost about 4 MB per layer-token, which is too much for random SSD at 60 tok/s. So cold KV is viable only for groups the indexer rarely selects. This needs the simulator's measured selection locality.

## 6. Prefill cost (256K-token prompt)

- **Compute.** About 2 x 3.0e9 active FLOPs per token, plus attention.
  - With MPP at 8 TFLOPS, about 1300 tok/s compute-bound.
  - With simdgroup GEMM at 2.5 TFLOPS, about 420 tok/s.
- **Expert streaming dominates.**
  - A chunk of N tokens touches nearly every expert per layer once N ≥ 512.
  - So each chunk reads up to 25.3 GB from SSD, about 5 s at 5 GB/s.
  - Chunk 2048 gives about **400 tok/s**; chunk 8192 gives about 1300 tok/s, but needs scratch beyond the 16 GB budget.
  - Sim: prefill_rate = min(compute, chunk / (25.3 GB / SSD_BW)).
- **ANE option.** Dense DeltaNet projections (`coreml/qwen4_dn_proj_L*_s64.mlpackage`) run on the ANE in parallel with GPU expert GEMMs.
  - Dense projections are about 1/3 of prefill FLOPs.
  - At ANE about 6 TFLOPS effective, they finish within the GPU expert time: worth up to about 1.3x on compute-bound prefill, and nothing when SSD-bound.

## 7. Quantization accuracy (measured here, `mlx/quant_compare.py`, real weights)

| Format | bpw | rel RMSE vs FP8/BF16 source | Tag |
|---|---|---|---|
| Real unsloth UD-Q6_K expert (imatrix) | 6.5625 | 0.032 | [meas] |
| Real unsloth Q5_K expert (L0-15 gate/up) | 5.5 | 0.046 | [meas] |
| ggml reference Q6_K (no imatrix), FP8 expert | 6.5625 | 0.0177 | [meas] |
| MLX affine 6-bit g32 / g64 | 8.0 / 7.0 | 0.0201 / 0.0227 | [meas] |
| MLX affine 5-bit g32 | 7.0 | 0.0404 | [meas] |
| MLX affine 8-bit g64 | 9.0 | 0.0056 | [meas] |
| Core ML 6-bit LUT (k-means, per 16 output channels), BF16 dense | 6.03-6.07 | 0.030-0.033 | [meas] `coreml/build_ane.py` |
| ggml Q6_K on the same BF16 dense | 6.5625 | 0.0205 | [meas] |

The real UD-Q6_K expert error (0.032) is higher than ref-Q6_K on FP8-dequantized weights (0.0177). Unsloth quantized from the BF16 master, not from the FP8 checkpoint, so this error is partly FP8's own error relative to BF16. It is not a Q6_K defect.

## 9. Round 2: measured on the real UD-Q6_K GGUF (dispatch-plan accounting), then estimates

### 9a. Measured here [meas]

All numbers come from `mob-mac --backend msl-host` on the real GGUF. The run uses the exact Metal dispatch plan, with the kernels executing on the CPU shim. Byte and launch counts come from `MOB_APPLE_STATS=1`; they are what the Metal kernels would read and encode, not timings.

Prompt: 22 tokens. Then 16 greedy tokens. `--exact-acts --ram-budget 6`.

**Correctness.** `msl-host` vs `cpu --exact-acts`:

| Run | Path | Logits rel err (median / max) | Top-1 |
|---|---|---|---|
| 8 tokens, teacher-forced | GEMV | 4.8e-6 / 8.0e-6 | 8/8 |
| 24 tokens, teacher-forced | GEMM, half W tile | 2.7e-4 / 3.9e-4 | 24/24 |

- Greedy generation is identical to `cpu` for plain decode and for MTP k = 1, 2, 3 (same 16 ids).

**Bytes and launches per generated token, decode phase only.** Prefill is measured separately (`-n 1`) and subtracted.

| Mode | MTP acceptance | Dense + head weight bytes | MoE weight bytes (expert-batched) | MoE bytes with per-token kernels | Total GB/token | Syncs/token | Launches/token |
|---|---|---|---|---|---|---|---|
| no MTP | - | 2.42 | 0.87 | 0.87 | **3.29** | about 470 | about 480 |
| MTP k=1 | d1 77.8 %, 1.67 tok/verify | 1.79 | 0.84 | 1.11 | **2.63 (-20 %)** | 276 | 323 |
| MTP k=2 | d2 cond 16.7 % | 1.89 | 0.95 | 1.46 | 2.84 | - | - |
| MTP k=3 | d3 0 % | 2.19 | 1.11 | 1.94 | 3.31 | - | - |

- **Expert-batched MoE kernels** read each expert once per verify call. Against per-(token, expert) kernels they cut MoE bytes by 24 % (k=1), 35 % (k=2) and 43 % (k=3) on this text. The shared expert alone saves 0.134 GB per extra verify token.
- **Dense weights are already read once** for T ≤ 8: the GEMV handles 8 tokens per weight pass. MTP k=1 therefore moves dense+head from 2.42 to 1.79 GB per generated token.
- **Deeper drafts cost more than they return on this prompt.** Each draft step runs the full 0.54 GB lm_head plus the MTP layer. With d2 acceptance at 17 %, k ≥ 2 loses. Combine k ≥ 2 with `--draft-vocab` (MA's pruned draft head).
- **Prefill** of 22 tokens: 2.58 GB dense, plus 20.3 GB MoE (per-token kernels at T > 8), 16,272 launches, 472 syncs. The per-token prefill MoE path is the next kernel to batch: an expert-grouped GEMM.

### 9b. Estimates for the M5 [est] (not measured; Mac calibration pending)

**Sync overhead is the newly found bottleneck.**
- mob-core's Model runs norms, routing, DeltaNet and attention on the CPU, and downloads after every matvec / MoE call. That costs about 470 syncs per forward (276 per token with MTP k=1).
- At 30-60 us per Metal commit + wait, that is **8-17 ms per token (k=1)** before any bandwidth. That alone caps decode at about 60-120 tok/s, and it adds to the bandwidth time instead of overlapping with it.

| Lever | Bytes/token | Time/token on M5 at 122 GB/s + sync | tok/s |
|---|---|---|---|
| Today's plan, no MTP | 3.29 GB | 27.0 ms + 470 x 45 us = 48 ms | about 21 |
| MTP k=1 + batched MoE (implemented) | 2.63 GB | 21.6 ms + 276 x 45 us = 34 ms | about 29 |
| + one command buffer per token: Model keeps activations on the device, about 2 syncs per forward (needs MA, see NOTES) | 2.63 GB | 21.6 ms + about 1.5 ms dispatch | **about 43** |
| + bindless MoE: 2 launches per layer instead of 2 per expert (implemented, launch count only) | same | about -0.6 ms | about 44 |
| + Q6_K dense, Q6_K lm_head (re-quant: -0.6 GB per forward, so -0.44 GB per token at 1.67 tok/verify) | about 2.2 GB | 18.0 ms + 1.5 ms | **about 51** |
| + draft-vocab head, MTP k=2 at 40 % conditional d2 acceptance (about 2.0 tok/verify) | about 1.95 GB | 16.0 ms + 1.5 ms | **about 57** |

- **So reaching the low end of the 60-80 tok/s target takes every lever, and the biggest one (a device-resident forward with one command buffer per token) is a mob-core change.**
- All rows assume 100 % expert-cache hits.
- A 3 % miss rate adds about 0.11 x 320 x 2.47 MB / 4 GB/s per token. Cache misses, the SSD rate and the sync cost are the three numbers to calibrate on a Mac first.

### 9c. Memory plan, 256K context, FP8 KV, MTP on (`mob-apple plan 262144 fp8`, real tensor sizes from both GGUF shards)

| Part | RAM (GB) | Where it lives |
|---|---|---|
| Dense weights (attention 0.316, DeltaNet 1.078, hyper-connections 0.366, router 0.084, shared expert 0.134, PLE 0.042) | 2.020 | mmap + per-tensor no-copy MTLBuffer, residency set |
| lm_head (Q8_0) | 0.540 | Same |
| KV cache, 11 attention layers, FP8 | 2.999 | Shared MTLBuffer |
| Indexer keys (f16) | 0.185 | Shared MTLBuffer |
| DeltaNet + conv state (f32) | 0.066 | Shared MTLBuffer |
| Activations / scratch / command buffers | 0.101 | Shared MTLBuffer |
| MTP dense (blk.40) | 0.060 | No-copy |
| MTP expert cache (64 x Q8_0 experts) | 0.217 | Shared MTLBuffer, F_NOCACHE pread |
| **Routed-expert cache** (2458 slots, 24 % of 10,240 experts) | **6.524** | One shared MTLBuffer, F_NOCACHE pread |
| **Total GPU-wired** | **12.711** | = macOS default wired limit (12,124 MiB) |
| Engram row cache + tokenizer (CPU heap) | 0.201 | Not wired |
| macOS + apps (reserve) | about 3.1 | |

What stays on the SSD (never copied into RAM except the cached part):

| Part | On SSD (GB) | Cached in RAM (GB) |
|---|---|---|
| Main routed experts | 25.283 | 6.069 |
| MTP experts | 0.856 | 0.214 |
| Engram table | 21.760 | 0.134 |
| token_embd (one row per token) | 0.417 | 0 |

- With `MOB_WIRED_LIMIT_MB=10240` (more headroom for macOS), the expert cache shrinks by about 2.0 GB, to about 16 % of experts.

### 9d. Round 3: device-resident forward (MA's `--resident`, with my 7 ResOp kernels) [meas] + updated estimates [est]

**Measured** with `mob-mac --backend msl-host --resident --exact-acts`, the real Q6_K GGUF, and the same prompt and settings as 9a.

**Correctness** vs `cpu --exact-acts`:

| Run | Logits rel err (median / max) | Top-1 |
|---|---|---|
| 8 tokens, teacher-forced | 5.2e-5 / 8.2e-5 | 8/8 |
| 24 tokens, teacher-forced | 2.8e-4 / 3.9e-4 | 24/24 |

- 16-token greedy output is identical to `cpu`, both plain and with MTP k=1.
- The 8-token error is about 10x the host path's 4.8e-6. It is still f32-level: all norms, DeltaNet, QSA and HC now run in the MSL kernels too, with different summation orders.

**Per generated token, decode phase** (prefill subtracted):

| Mode | GB/token | Syncs/token | Launches/token | Staged uploads/token |
|---|---|---|---|---|
| resident, no MTP | 3.13 | **38.4** (was about 470) | about 1410 | about 10 |
| resident, MTP k=1 | **2.54** | **31** (was 276) | about 960 | about 6 |

- **Syncs:** the backend's own count agrees with Model's: 41 per forward, one per layer for host routing plus the logits.
- **Launches went up** (about 480 to about 1410 per forward) because every small op is now a kernel: per-head copies, scales, the gates. Inside one command buffer they cost only encoding time, not round trips.
- **Prefill at T ≤ 8** now takes the expert-batched MoE path: 8-token prefill MoE reads 3.80 GB instead of 7.39 GB.

**Estimated M5 time per token** at 122 GB/s, 45 us per sync and 2 us per launch inside a command buffer, all at 100 % expert-cache hits:

| Configuration | Bytes | Sync + launch overhead | ms/token | tok/s |
|---|---|---|---|---|
| resident, no MTP | 3.13 GB = 25.7 ms | 1.7 + 2.8 ms | 30.2 | about 33 |
| resident + MTP k=1 + batched MoE (**implemented, measured counts**) | 2.54 GB = 20.8 ms | 1.4 + 1.9 ms | 24.1 | **about 41** |
| + fuse small resident ops (per-head copy/scale/gate chains into the neighbouring kernels, about -60 % launches) | same | 1.4 + 0.8 ms | 23.0 | about 43 |
| + Q6_K dense and lm_head (-0.36 GB/token at 1.67 tok/verify) | 2.18 GB = 17.9 ms | 2.2 ms | 20.1 | about 50 |
| + draft-vocab head, MTP k=2 (about 2.0 tok/verify) | about 1.95 GB = 16.0 ms | 2.2 ms | 18.2 | **about 55** |
| + device-side top-k routing (routing syncs 41 to about 2; `topk` kernel exists, needs MA) | same | 0.1 + 0.8 ms | 16.9 | about 59 |

- **Bottom line: about 41 tok/s with what is implemented now; reaching 60 needs a re-quantized file plus deeper MTP drafts plus GPU routing.**
- Sync cost now matters much less (about 6 % of the token time). Bandwidth dominates again.
- Expert-cache misses still come on top: 3 % misses is about 2.4 ms/token at 4 GB/s.

## 8. Calibrate first on a real Mac

1. `mob-apple ssd <gguf> 2520 {1,8,16}`: the 512 GB SSD random-read rate (largest uncertainty).
2. GEMV bandwidth for `mv_q6k` (2048x12288 and 512x2048) vs the 0.80 assumption.
3. Wired limit: `sysctl iogpu.wired_limit_mb` and `recommendedMaxWorkingSetSize` (`mob-apple info`).
4. Dispatch and sync overhead: about 480 launches and 470 syncs per forward measured in the plan (section 9a); time one commit + waitUntilCompleted.
5. MPP matmul2d TFLOPS on the 8-core part.
6. ANE latency of the two .mlpackages (Xcode Core ML performance report).

## Sources

- Apple M5 press release, 2025-10: https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/ — Air specs: https://www.apple.com/macbook-air/specs/
- MacBook Air M5 SSD numbers: https://www.macrumors.com/2026/03/10/macbook-neo-slower-ssd-speeds/ — NAND history: https://www.macrumors.com/2023/06/13/15-inch-macbook-air-single-256gb-chip/
- llama.cpp Apple silicon benchmarks: https://github.com/ggml-org/llama.cpp/discussions/4167 — M5 tensor API: https://github.com/ggml-org/llama.cpp/pull/16634 — wired limit: https://github.com/ggml-org/llama.cpp/discussions/15396
- Apple MLX on M5: https://machinelearning.apple.com/research/exploring-llms-mlx-m5 — MLX wired limit: https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html
- GPU FLOPS: https://www.cpu-monkey.com/en/igpu-apple_m5_10_core, https://flopper.io/gpu/apple-m5/spec-sheet
- ANE: https://maderix.substack.com/p/inside-the-m4-apple-neural-engine-615, https://machinelearning.apple.com/research/neural-engine-transformers, https://github.com/Anemll/Anemll
- fcntl constants (F_RDADVISE 44, F_RDAHEAD 45, F_NOCACHE 48): https://raw.githubusercontent.com/apple-oss-distributions/xnu/main/bsd/sys/fcntl.h
