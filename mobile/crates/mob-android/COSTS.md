# mob-android cost model (agent MB): measured PC numbers plus sourced Adreno/Hexagon estimates

This file feeds MD's simulator. Every number is labelled with where it comes from:
- **[M]** measured on this PC.
- **[S]** taken from a cited source.
- **[E]** an estimate derived from M and S, with the derivation shown.

Target: Galaxy S26 Ultra (Snapdragon 8 Elite Gen 5 / SM8850), Qwen4-35B-A3B UD-IQ3_S, 128K context.

## 1. Device facts (sourced)

| Item | Value | Source |
|---|---|---|
| CPU | 2x Oryon gen 3 at 4.61 GHz + 6x at 3.63 GHz. No little cores. | [S1], [S2] |
| RAM | 12 GB (16 GB on the 1 TB model), LPDDR5X at 10.7 Gbps. | [S3] |
| DRAM peak bandwidth | 64-bit bus x 10.667 GT/s = **85.3 GB/s**. 91mobiles lists 84.8 GB/s. | [S2], [S4] |
| GPU | Adreno 840: 3 slices, 1536 ALUs, ~1.2 GHz, **3.7 TFLOPS FP32 / 7.4 TFLOPS FP16**. Third-party figures; Qualcomm does not publish them. 18 MB on-chip memory (HPM / "Tile Memory Heap"). OpenCL 3.0 FP. | [S4], [S5], [S1] |
| NPU | Hexagon: 12 scalar + 8 vector + 1 tensor ("accelerator") units. 37% faster than 8 Elite. Adds INT2 and FP8. TOPS are not published; press quotes "up to ~100 TOPS". QAIRT ships HTP **v81** libraries for it. | [S1], [S6], [S7] |
| Storage | **UFS 4.0** on all S26 variants (Samsung-confirmed). Sequential read up to ~4.2 GB/s. | [S8] |

## 2. Bytes per decoded token (from the GGUF tensor table) [M]

Decode reads these weight bytes for every token. Sizes come from the tensor classes in the UD-IQ3_S header, aggregated by `C:\dev\tools\mobile\mb\scripts\gguf_hdr.py`. The same numbers are encoded in `sched::layer_bytes` and checked by the unit test `per_token_bytes_match_tensor_table`.

| Part | Per layer | Count | Per token |
|---|---|---|---|
| Common to every layer: shared expert Q6_K 2.58 MB, router F32 2.10 MB, hc_*_up Q6_K 3.44 MB, hc_*_down_inject Q8_0 4.53 MB | 12.66 MB | 40 | 506 MB |
| DeltaNet layer: attn_qkv_gate Q5_K 17.30 MB, ssm_out Q5_K 5.77 MB, beta_alpha, conv | 23.34 MB | 30 | 700 MB |
| Attention layer: attn_q Q6_K 13.76 MB, attn_output 6.88 MB, k/v 1.72 MB, indexer BF16 2.62 MB | 24.98 MB | 10 | 250 MB |
| Output head Q6_K 417.2 MB + output_hc 4.5 MB | | 1 | 422 MB |
| **Dense total** | | | **~1.88 GB** |
| Routed experts: 8 x 1.52 MB (gate+up+down, averaged over the IQ3_S/IQ3_XXS/IQ4_XS/Q4_K mix) | 12.2 MB | 40 | **~487 MB** |
| **Total** | | | **~2.37 GB/token** |

Not counted above:
- The Engram/PLE row reads: 128-wide rows, a few KB per token.
- The MTP layer blk.40, ~71 MB per draft step.
- KV reads: QSA reads only 2048 selected positions x 2 KV heads x 256 x (K+V) in f16, about 4.2 MB per attention layer. That is 42 MB per token and is independent of context length, plus indexer keys over the compressed groups.

**Consequence [E]:** plain decode at 40 tok/s needs 2.37 GB x 40 = **95 GB/s**, which is above the 85.3 GB/s DRAM peak. 40 tok/s is reachable only if all of the following hold:
1. MTP speculation, which reuses the 1.88 GB dense read across accepted tokens.
2. Expert reuse inside a speculative batch.
3. A low expert miss rate.

Example: MTP with 1 draft and 70% acceptance gives 1.7 tokens per step. A step reads about 1.88 + 0.9 x 2 x 0.487 = 2.76 GB. At 55 GB/s achieved, that is 20 steps/s, about **34 tok/s**, before flash misses.

The output head alone is 18% of the per-token bytes.

## 3. OpenCL kernel efficiency on the PC GPU [M] (round 2, 2026-12-07)

Setup:
- Device: RTX 4060 Ti, NVIDIA OpenCL 3.0 ICD (no `cl_khr_subgroups`: local-memory tree reductions).
- Roofline: `bw_read` streaming kernel, **266.9 GB/s**.
- Command: `mb-cltest bench`, run under the big.lock with the GPU otherwise idle.
- **L2-proof:** each shape rotates over enough distinct weight copies (at least 128 MB) that the 32 MB L2 cannot serve repeats. The round-1 numbers did not do this, which flattered tensors under 32 MB.
- Layouts:
  - **SOA** (new default for dense F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K): split-plane repack, same bytes as the GGUF tensor. Each lane decodes 8 weights from one aligned u32 nibble load, a small high-bit load and a broadcast scale. Kernel: `mv_soa`, 32 lanes x 2 rows per lane x 2 row sets. Columns are split when a matrix of 1 MB or more has too few rows.
  - **AOS**: GGUF order, read in place. Used for the IQ expert types, Engram and anything SOA cannot express. Kernel rewritten in round 2:
    - work-groups of 4 lanes x 16 rows instead of one 64-lane work-group per row;
    - vectorised u16/u32/uint4 quant loads and float4 activation loads;
    - IQ lookup tables copied into local memory once per work-group (`GRID_MODE 3`).
  - **Bi**: block-interleaved, from round 1. It is now obsolete.

### Dense decode matvec, weight GB/s (% of 267 GB/s)

The Before column is the round-1 best: AOS at T=1, or Bi where that was faster.

| Tensor | MB | Before | SOA T=1 | SOA T=2 | SOA T=4 | SOA T=8 |
|---|---|---|---|---|---|---|
| attn_qkv_gate Q5_K 12288x2048 | 17.30 | 83 (31%) | **164 (61%)** | 155 (58%) | 139 (52%) | 108 (40%) |
| attn_q Q6_K 8192x2048 | 13.76 | 98 (37%) | **193 (72%)** | 189 (71%) | 166 (62%) | 127 (47%) |
| ssm_out Q5_K 2048x4096 | 5.77 | 76 (28%) | **145 (54%)** | 140 (52%) | 123 (46%) | 93 (35%) |
| attn_output Q6_K 2048x4096 | 6.88 | 90 (34%) | **147 (55%)** | 140 (52%) | 122 (46%) | 91 (34%) |
| output head Q6_K 248320x2048 | 417.18 | 107 (40%) | **258 (97%)** | 245 (92%) | 212 (79%) | 159 (59%) |
| hc_down_inject Q8_0 264x8192 | 2.30 | 84 (31%) | 84 (32%) | 80 (30%) | 79 (30%) | 66 (25%) |
| router F32 256x2048 | 2.10 | 18 (7%)\* | 82 (31%) | 85 (32%) | 84 (32%) | 75 (28%) |
| indexer BF16 640x2048 | 2.62 | 84 (32%) | 94 (35%) | 97 (36%) | 93 (35%) | 80 (30%) |
| hc_up Q6_K 8192x256 | 1.72 | 70 (26%) | 52 (20%) | 52 (19%) | 50 (19%) | 47 (17%) |
| shexp gate / down Q6_K 512x2048 / 2048x512 | 0.86 | 59 (22%) | 55 (21%) | 54 (20%) | 48 (18%) | 39-44 |

\* Measured L2-proof before the column split was added.

- **Large tensors now run at 54-97% of DRAM bandwidth** (round 1: 28-40%).
- **Tensors of about 2 MB or less run at a fixed ~15-33 us per launch**, which caps them at 20-35%. That cost is launch and latency, not bytes: about 12 such matrices per layer.
  - The fix is fewer launches: fused kernels (the shared-expert gate/up is now one launch, `mv_soa_gu`) or command recording (`cl_qcom_recordable_queues` on Adreno).
  - For hc_up 8192x256, the new AOS kernel is faster (103 GB/s vs 52 for SOA, because 256 columns leave SOA lanes idle). Choosing the layout per shape is a follow-up.

### MTP verify (T tokens per weight read)

One launch serves T <= 8 tokens (`SOA_MAXT`), so each weight byte is read once per verify. The per-launch time grows with T:

| T | Time vs T=1 |
|---|---|
| 2 | +1-6% |
| 4 | +15-25% |
| 8 | +50-65% |

**Dense bytes per accepted token therefore fall by about T / (1 + growth)**, for example 3.3x at T=4. The extra time is ALU (T dot products per decoded weight).

### Expert / IQ kernels (GGUF order, decode, weight GB/s)

| Kernel | Round 1 AOS | Round 2 AOS | Change |
|---|---|---|---|
| expert gate IQ3_S 512x2048 x64 | 30 (11%) | **177 (66%)** | 5.9x |
| expert gate IQ3_XXS | 27 (10%) | **156 (58%)** | 5.8x |
| expert gate IQ4_XS | 36 (14%) | **206 (77%)** | 5.7x |
| expert gate Q4_K | 38 (14%) | **200 (75%)** | 5.3x |
| expert down IQ3_S 2048x512 x64 | 25 (9%) | **178 (67%)** | 7.1x |
| Engram IQ4_NL 128-wide rows | 21 (8%) | **131 (49%)** | 6.2x |

- MoE layer step (8 routed IQ3_S/IQ4_XS from the arena plus the shared Q6_K, 14.25 MB): **186 us = 77 GB/s** (round 1: 309 us).
  - moe_gate_up takes 57 us and moe_down 36 us.
  - Wall time including the routing-table upload is 605 us.
- In this run the decode op timings were rmsnorm 18 us, deltanet 30 us, qsa_attn_split 299 us, qsa_indexer_score 411 us at 32K context. These kernels did not change in round 2, and round 1 measured roughly half of these times. Treat them as noisy.

## 4. Adreno 840 per-op estimates for the simulator [E] (updated)

The PC efficiencies above are the best available proxy. On Adreno the DRAM ceiling is 85.3 GB/s (sustained ~60-63 GB/s, matching MD's 63 GB/s), about 4x below the PC's 267 GB/s. ALU throughput is about 6x below. The question is whether the decode kernels stay bandwidth-bound on Adreno.

The SOA K-quant decode costs about 10 ALU ops per weight byte. At 63 GB/s that is ~0.6 TOPS of the 3.7 TFLOPS fp32, so the kernels should stay bandwidth-bound on Adreno.

| Op class | Use in the simulator | Basis |
|---|---|---|
| Dense SOA matvec >= 4 MB (qkv_gate, attn_q/o, ssm_out, output head) | **85% of achieved DRAM BW (~54 GB/s at 63 GB/s)** | PC 54-97%. Large tensors approach the roofline, and Adreno has a lower BW-to-ALU ratio. |
| Dense matvec <= 2.5 MB (hc_*, shexp, router, indexer, k/v) | **max(bytes / 54 GB/s, 20 us)** per launch | PC fixed cost 15-33 us per launch. Adreno launch overhead is ~10-20 us. |
| MTP verify, T tokens | time(T) = time(1) x {1.1, 1.4, 2.0} for T = {2, 4, 8} | PC SOA gives {1.05, 1.25, 1.6}. Adreno has less ALU per byte, so a larger factor is assumed. |
| IQ3_S/IQ3_XXS/IQ4_XS/Q4_K experts on the GPU (arena hits) | **60-70% of achieved BW** | PC 58-77% with local-memory tables. |
| Shared expert (fused gate/up + down) | 3 launches per layer | `mv_soa_gu` + `mv_soa` + Axpy. |
| Prefill GEMM | unchanged: 1.5-2.5 TFLOPS effective | |
| Elementwise / norm / rope | 8-15 us per launch | |

**Per token on the S26U (planning numbers):**
- Dense + head bytes: 1.88 GB / 54 GB/s = **35 ms**.
- Small-launch floor: about 8 launches per layer x 40 layers x 20 us = **6 ms**.
- Total: **about 41 ms per decode step** for the GPU part.
- With MTP k=2: 2.35-2.47 tokens per verify measured on the real model (section 4b), and the T=3 verify costs about 1.2x. That gives about 49 ms per 2.4 tokens, **roughly 48 tok/s from dense bytes alone**. Routed-expert misses and CPU work come on top.

## 4b. Real model through the engine (mob-a, PC) [M]

UD-IQ3_S GGUF, `--ram-budget 6` (3.4 GB expert cache), prompt "The capital of France is", 16 new tokens, run under the big.lock. Reference is the `--exact-acts` CPU path (f32 activations x dequantised weights, f64 accumulation).

| Backend | Generated ids | Top-1 vs CPU | Logits rel err (mean / max) | Decode tok/s |
|---|---|---|---|---|
| cpu (exact) | reference | | | 3.21 |
| opencl (exact) | identical | 16/16 | 1.79e-5 / 3.31e-5 | 1.86 |
| hetero (exact) | identical | 16/16 | 1.79e-5 / 2.90e-5 | **4.54** |

Also checked: `--mtp-k 2` on opencl gives identical ids (verify batches of T=3 go through `mv_soa`).

Realistic mode (quantised activations on the CPU), chat prompt, 48 tokens. All runs produced identical ids.

| Run | Decode tok/s | Notes |
|---|---|---|
| cpu | 8.94 | 20 threads, AVX2 |
| hetero | 6.73 | GPU 72% of weight bytes, CPU 28% (routed experts). matvec 1.89 s, MoE 2.77 s, of which CPU experts 2.42 s overlapped with the GPU shared expert and GPU wait 0.12 s. |
| opencl | 1.67 | Routed experts staged over PCIe every call |
| cpu --mtp-k 2 | 6.88 | 2.35 tokens per verify forward |
| hetero --mtp-k 2 | 5.03 | 2.47 tokens per verify forward |

Why the PC numbers say little about phone tok/s:
- MA's `Model::mm` does upload x, matvec, sync and download for every matrix. That is about **90 us of PCIe round trip per call** on the PC: 20736 calls in 1.89 s, most of it latency rather than kernel time.
- On the discrete PC GPU, expert bytes and activations cross PCIe. On Adreno, buffers are shared and the round trip is a map/unmap. This is a measurement artefact of the PC.
- What does carry over: the kernels match the CPU reference on the real model, the MTP verify batch reads each weight once, and the CPU expert work overlaps with the queued GPU work (GPU wait after the CPU part is 4% of MoE time).
- Further overlap (CPU expert misses of layer L with GPU dense work of layer L+1) needs an asynchronous `Model` loop. That is MA's code; the scheduler already enqueues GPU work without blocking.

### Round 3: device-resident forward (`--resident`) and backend-owned weights [M]

Same file, prompt and `--ram-budget 6`, 16 new tokens, under the big.lock. The resident path keeps activations in backend Bufs. The 7 `ResOp`s run as OpenCL kernels (`res_*` in ops.cl). The host reads back only the router and the logits.

| Run | Ids vs CPU | Logits rel err vs host CPU (mean / max) | Syncs per token | Decode tok/s |
|---|---|---|---|---|
| cpu, exact | reference | | | 3.24 |
| opencl, exact, host path | identical | 1.79e-5 / 3.31e-5 | 363 | 1.89 |
| opencl, exact, resident | identical | 3.41e-2 / 2.56e-1 (*) | **41** | 2.07 |
| hetero, exact, host path | identical | 1.79e-5 / 2.90e-5 | 363 | 4.51 |
| hetero, exact, resident | identical | 3.41e-2 / 2.56e-1 (*) | **41** | 4.99 |
| opencl, realistic, host / resident | identical | | 363 / 41 | 1.88 / 2.03 |
| hetero, realistic, host / resident | identical | | 363 / 41 | 9.62 / **12.19** (+27%) |

(*) The resident error is not caused by the GPU kernels:
- `--backend cputrait --resident` (mob-core's `CpuBackend::op_res` reference through the trait) gives the same 3.406e-2 against the host path.
- opencl resident against that CPU-resident reference is 1.3e-6 mean, 2.4e-6 max.
- Per row against the host path: rows 0–11 are at most 1.1e-4; rows 12–15 jump to 0.08–0.26. The deviation starts around position 17, which looks like a block or window boundary in mob-core's resident forward. This is for MA.

Notes:
- Hetero resident time split: matvec 1.38 s and MoE 0.82 s. Of the MoE time, CPU expert misses take 0.61 s, overlapped with the GPU shared expert; the GPU wait after them is 0.06 s.
- New x ordering in `moe_inner`: the host copy of x is taken *before* the GPU expert work is queued (the read waits only for the kernels that produced x). Then the GPU hits and shared expert are queued, the queue is flushed, and the CPU computes the misses while the GPU runs.
- opencl alone stays slow on the PC because routed experts from the host cache are staged over PCIe on every call. That cost does not exist on unified memory.

**`--exact-acts` and the GPU (checked over 80 tokens, against `mob-a --backend cpu --exact-acts`, same binary).**
- The OpenCL kernels always use f32 activations × dequantised weights with f32 accumulation. They never quantize activations, so `MOB_EXACT_ACTS` has no effect on them; in hetero, the CPU part (`CpuBackend::new`) honours it.
- opencl host path with `--exact-acts`: 2.02e-5 mean / 4.46e-5 max, top-1 80/80, identical ids. Without the flag the result is bit-identical. For contrast, cpu without the flag diverges (38/80, ids differ).
- The resident path (cputrait and opencl alike) gives 1.0e-1 mean against the host path, top-1 73/80, and the ids diverge at token 74. Per row: ≤1.1e-4 up to row 11, then 1e-2..2.6e-1, and 0.6–1.7 after the divergence.
- So an error of the order of 7e-2 / KL 1.7e-3 is the resident-path signature, not activation quantization.

Backend-owned weights (`Backend::owned_weights`):
- mob-a prints 1.73 GB (opencl resident) and 1.83–1.92 GB (hetero; this also includes the shared-expert copies).
- Process RSS for opencl resident: **3561 MB with release, 5287 MB with `MOB_CL_OWNED=0` (pages kept), so release saves 1.73 GB**.

## 5. Hexagon HTP v81 estimates and repack quality

### Placement (decision)
- HTP takes **prefill FullyConnected only** (n_tok ≥ 32, `HeteroBackend::npu_min_tok`), layer by layer.
- Decode (n_tok = 1) stays on the GPU or CPU:
  - HTP decode is weight-bandwidth-bound like everything else. It reads the same DRAM.
  - It would need the weights in an HTP format (2.4x or more the GGUF bytes for f16).
  - The graph-execute overhead (~100s of us per FastRPC call) is too large for 41 x several small matvecs per token.

### Throughput [E/S]
- Vendor "~100 TOPS" INT8 [S6] (unconfirmed by Qualcomm's own page [S1]).
- The FP16 HMX path is about 1/2 to 1/4 of INT8 on earlier generations, so **12–25 TFLOPS effective f16** is assumed for large FullyConnected layers (T ≥ 128).
- At 6 GFLOP/token (3B active x 2), that is a compute ceiling of about 2000–4000 tok/s. Prefill is therefore bounded by weight streaming:
  - Each 512-token chunk reads the f16 dense weights of a layer once: about 90 MB per layer, ~3.7 GB per chunk, ~60 ms at 60 GB/s.
  - The routed experts for 512 tokens touch most of the 256 experts per layer, so near-full expert reads apply.
- **Planning number: 500–1000 tok/s prefill on the HTP for the dense projections.** The MoE part is better kept on the GPU/CPU, because HTP requant of the IQ3 experts at f16 is 4.7x the bytes.

### Emulator measurement [M]
- QnnHtp x86_64, QAIRT 2.50.0.260828, API core 2.39 / backend 5.50.
- Graph finalize: about 110 ms total for 10 small graphs; real layers take about 300 ms each.
- **On-device you must cache context binaries:** finalize once, store the binary next to the GGUF on flash, and load it per layer.

### Repack quality on real tensors [M]
Command: `mb-qnntest repack`. Values are the relative RMS error added on top of the GGUF quantisation. "y" is the output error for random x.

| Tensor (qtype) | f16 y | w8 per-channel y | w4 block y | GGUF / f16 / w8 / w4 MB |
|---|---|---|---|---|
| attn_q (Q6_K) | 2.1e-4 | 1.50e-2 | 1.18e-1 | 6.88 / 16.78 / 8.40 / 4.34 |
| attn_qkv_gate (Q5_K, 4096 rows) | 2.0e-4 | 1.77e-2 | 1.29e-1 | 5.77 / 16.78 / 8.40 / 4.34 |
| ssm_out (Q5_K) | 2.0e-4 | 2.01e-2 | 1.12e-1 | 5.77 / 16.78 / 8.40 / 4.33 |
| ffn_gate_shexp (Q6_K) | 2.0e-4 | **2.52e-2** | 1.34e-1 | 0.86 / 2.10 / 1.05 / 0.54 |
| ffn_down_shexp (Q6_K) | 2.0e-4 | 1.13e-2 | 1.20e-1 | 0.86 / 2.10 / 1.06 / 0.55 |
| hc_attn_down_inject (Q8_0) | 2.0e-4 | 1.63e-2 | 1.09e-1 | 2.26 / 4.26 / 2.13 / 1.10 |
| indexer.q_proj (BF16) | 9e-9 | 1.68e-2 | 1.42e-1 | 2.10 / 2.10 / 1.05 / 0.54 |
| ffn_gate_inp router (F32) | 1e-8 | 2.36e-2 | 1.16e-1 | 2.10 / 1.05 / 0.53 / 0.27 |
| hc_attn_up (Q6_K) | 1.9e-4 | 1.10e-2 | 1.27e-1 | 0.86 / 2.10 / 1.06 / 0.56 |
| expert gate/up (IQ3_XXS) | 2.0e-4 | 1.00e-2 | 1.15e-1 | 3.21 / 16.78 / 8.40 / 4.34 |
| expert down (IQ3_S) | 2.0e-4 | 7.99e-3 | 1.22e-1 | 0.90 / 4.19 / 2.11 / 1.10 |
| expert gate (IQ4_XS) | 2.2e-4 | 9.39e-3 | 9.45e-2 | 4.46 / 16.78 / 8.40 / 4.34 |
| expert down (Q4_K) | 2.2e-4 | 8.05e-3 | 1.02e-1 | 1.18 / 4.19 / 2.11 / 1.10 |
| expert gate (IQ3_S) | 2.0e-4 | 1.02e-2 | 1.36e-1 | 3.60 / 16.78 / 8.40 / 4.34 |

Quality conclusions:
- **f16 (w16a16) is the default HTP format.** It adds no measurable loss (2e-4, i.e. fp16 rounding), but costs 2.4–4.7x the GGUF bytes. It is used only for streaming layer-major prefill, never resident.
- **w8a16 per-channel** (`MOB_QNN_WEIGHTS=w8`) adds **0.8–2.5% output error**. The worst cases are the router (2.4%) and the shared-expert gate (2.5%), where Q5_K/Q6_K sub-block scales collapse into one per-row scale.
  - It halves the f16 bytes.
  - It is acceptable for prefill of dense projections only if MD's quality check tolerates it.
  - **Never use it for the router**, because it would flip top-8 expert choices.
  - The HTP itself reproduces the CPU w8 reference to 5e-4 (emulator test).
- **w4 block (LPBQ-style) is unusable as a second quantisation:** it adds 10–14% error.

## 6. Flash IO [M] and UFS estimate [E]

Command: `mb-iotest`. The test file is a 33 GB file on the PC NVMe, with random 1.35 MB "expert" reads, 8 in flight. The disk was shared with other agents at the time, so treat these as lower bounds.

| Mode | Threads | Chunk | GB/s | ms/expert |
|---|---|---|---|---|
| direct (FILE_FLAG_NO_BUFFERING) | 1 | 4 MB | 0.13 | |
| direct | 4 | 256 KB | 0.58 | |
| direct | 8 | 256 KB | 1.29 | |
| direct | 8 | 512 KB | **1.86** | 5.65 |
| direct | 16 | 256 KB | 1.28 | |
| buffered | 8 | 256 KB | 1.02 | |

The direct, aligned-superset read matched the buffered read on 20 random unaligned experts.

UFS 4.0 on S26U [E]:
- **2.5–3.5 GB/s** for 8–16 outstanding reads of about 1.5 MB, at 0.4–0.6 ms per expert. This is 60–80% of the ~4.2 GB/s sequential spec [S8]; UFS 4.0 has a 32-deep command queue.
- Per-token miss cost = miss_rate x 487 MB / 3 GB/s. A 10% miss rate costs 16 ms per token, so **the flash miss rate is the dominant term for 40 tok/s**: about 2.5% misses fits a 25 ms budget.
- O_DIRECT bypasses the page cache, so RAM holds only the bounded expert cache, per the Colibri rule.

## 7. Resident memory per backend

Both OpenCL figures below are [M], as reported by `ClMemStats`.

| Backend | Resident memory |
|---|---|
| OpenCL, unified memory (Adreno) | Weights wrap the mmap span (`CL_MEM_USE_HOST_PTR`, page-aligned), so there is **0 extra**. The expert cache arena is one `CL_MEM_ALLOC_HOST_PTR` buffer shared with the CPU (one copy; the IO pool reads straight into it). Scratch is 0.3–5 MB. The Bi repack is an anonymous copy the same size as the GGUF bytes of the dense weights (~1.88 GB). Use it only if on-device measurement shows a speed gain, and `madvise(DONTNEED)` the mmap range afterwards so it replaces the page cache instead of duplicating it. |
| OpenCL, discrete (PC test) | The bench shows device 157.6 MB, host_shared 14.2 MB, test scratch 0.3 MB. |
| QNN HTP | The graph holds its own copy of each static weight in HTP format (f16 = 2.4x GGUF). Design: at most one or two layers resident, about 90–180 MB, loaded per layer from cached context binaries on flash. The rpcmem/`memRegister` zero-copy input/output path is **not yet implemented**; today inputs and outputs are copied. |
| CPU fallback | mmap pages only, managed by the kernel and MA's expert store. |


**Round 2 change: the SOA layout (default) is an owned copy of the dense quantised weights.** It has the same byte count as the GGUF tensors: 1.81 GB measured on the real model by `ClMemStats.weight_copies`. F32/F16/BF16 still wrap the mmap with zero copy on unified memory. On the phone this obeys the Colibri rule only if the mmap pages of those tensors are released after the backend has taken its copy, otherwise the dense set is resident twice. Two ways to meet the rule:
- (a) MA's model calls `madvise(MADV_DONTNEED)` / `posix_fadvise(DONTNEED)` on the dense tensor ranges after `set_backend`. This needs a small hook in mob-core.
- (b) `MOB_CL_LAYOUT=aos`: zero copy, at the AOS speed (PC: attn_q 55%, output head 65%, qkv_gate 30% of DRAM BW, versus 72% / 97% / 61% for SOA).

**Round 3: resolved via (a).**
- `ClBackend::owned_weights()` returns the ids of every cached weight that is an owned copy: SOA/Bi repacks, plus AOS copies on a discrete GPU. Zero-copy wraps of the mmap are not listed.
- `HeteroBackend` returns the union of the GPU and NPU lists. QNN returns none: its f16 graphs are prefill-only extra copies, so the GPU or CPU still needs a dense copy.
- The model releases those mmap pages. Measured on the real model: RSS drops by 1.73 GB, so the dense set is resident once (section 4b, round 3).

## Sources
- [S1] Qualcomm, Snapdragon 8 Elite Gen 5 product page — https://www.qualcomm.com/products/mobile/snapdragon/smartphones/snapdragon-8-series-mobile-platforms/snapdragon-8-elite-gen-5
- [S2] 91mobiles, Snapdragon 8 Elite Gen 5 specs — https://www.91mobiles.com/processor/qualcomm-snapdragon-8-elite-gen-5-pdp
- [S3] SamMobile, S26 storage/RAM — https://www.sammobile.com/news/what-ufs-version-galaxy-s26-storage/
- [S4] HMC-tech, Adreno 840 specs — https://hmc-tech.com/gpus/qualcomm-adreno-840-vs-qualcomm-adreno-530 ; cpu-monkey — https://www.cpu-monkey.com/en/igpu-qualcomm_adreno_840
- [S5] Android Authority, 8 Elite Gen 5 overview (Adreno 840, 18 MB HPM) — https://www.androidauthority.com/p-3618967/
- [S6] Beebom launch coverage (NPU "up to 100 TOPS") — https://gadgets.beebom.com/news/qualcomm-snapdragon-8-elite-gen-5-announced ; Counterpoint — https://counterpointresearch.com/de/insights/qualcomm-snapdragon-8-elite-gen-5-redefines-mobile-performance-and-ai-efficiency
- [S7] H. Wang (Qualcomm), "llama.cpp OpenCL backend", IWOCL 2026 — https://www.iwocl.org/wp-content/uploads/IWOCL-2026-Wang-Llamacpp.pdf
- [S8] SamMobile (UFS 4.0 confirmed) as [S3]; UFS 4.x sequential figures — https://us.smartprix.com/bytes/ufs-5-0-vs-ufs-4-1-4-0-the-biggest-smartphone-storage-upgrade-explained/
