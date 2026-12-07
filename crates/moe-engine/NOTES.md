# moe-engine: integration of M1–M6 on the real Qwen4-35B-A3B-FP8

Status (round 2b, 2026-12-07): prefill 2.1-2.3K tok/s at 8-32K, decode 49 tok/s (MTP off) / 59-62 (spec 3), image input works; see "Prefill + multimodal round". Older status: the full engine runs end to end on the real checkpoint. CLI, OpenAI server, correctness comparison and
performance measurements are done. Warm decode at short context is **36–38 tok/s without MTP** and
**44–50 tok/s with MTP** (targets: 35 and 50). Prefill is 440–640 tok/s at 2K–32K tokens.

## Architecture of the assembly
```
MoeEngine (CausalLm + moe_serve::SpecLm)          src/engine.rs
 ├─ hist per seq → EngramStore::prefetch at forward start (NVMe reads overlap embedding + layer 0)
 ├─ Qwen4Model (M1)  ── WeightSource = OverlayWs(SafeTensorsDir on D:, embed_tokens copied to RAM)
 │   ├─ FullAttention = SplitAttention                                  src/adapters.rs
 │   │     ├─ main: M5 SparseAttention(layers 3,7..39)  (FP8 KV, VRAM hot / pinned warm / NVMe cold)
 │   │     └─ mtp : M5 SparseAttention(layer 40)       (own instance, see "M1/M5 sequence conflict")
 │   ├─ MoeLayer = PredictiveMoe                                         src/adapters.rs
 │   │     ├─ RoutingObserver.observe / begin_step → M3 CombinedPredictor (temporal [+cross-layer][+MTP-draft])
 │   │     ├─ predict(layer, MoE input) → cache.prefetch(hints)
 │   │     ├─ TraceRecorder (optional --trace)
 │   │     └─ M2 HybridMoeLayer
 │   │           ├─ ExpertCache = SharedCache(Arc<Mutex<M3 GpuExpertCache>>), 9 GiB = 3071 slots
 │   │           ├─ GpuExpertKernels = M1 CudaExpertKernels
 │   │           ├─ CpuExpertBackend = M2 CpuBackend, FP8-direct on the pinned records, 8 P-cores
 │   │           └─ MissPolicy::FetchIfTokensAtLeast(12) (decode: misses on CPU; prefill: big experts over PCIe)
 │   └─ NgramStore = M4 EngramStore(fast\ngram.engram, 1 GiB row cache); falls back to M1 mmap if the
 │         header's `complete` flag is not set
 └─ PinnedExpertStore (one FP8 copy of all 41x256 experts)               src/store.rs
       fast\experts_fp8.bin (33.03 GB, canonical ExpertSlotLayout records) → unbuffered 8-thread read into a
       VirtualAlloc region (≈3 s, 10–11 GB/s) → cudaHostRegister (0.1 s). Implements the new
       `ExpertStore::host_contiguous`, so the M3 cache DMAs records straight into VRAM slots (no staging copy).
```
Every part can be switched on or off: `--attn dense|sparse --moe naive|hybrid --ngram mmap|nvme --store pinned|checkpoint
--mtp on|off --vram-cache-gb N --predictors none|temporal|cross|all`. `--baseline` is the M1 configuration (dense
attention, NaiveMoeLayer, mmap n-grams, checkpoint store, chunk 256).

## How to run
```powershell
. C:\dev\moe-engine\env.ps1; $env:CARGO_TARGET_DIR="C:\dev\moe-engine\target\int"
cargo build --release -p moe-engine
# one-time: pack experts from the checkpoint (D: USB, 0.35 GB/s → 95 s) and verify 64 random experts byte-exact
target\int\release\moe-pack.exe --verify 64
# prompt -> streamed text (greedy). Default = full engine, MTP layer loaded
target\int\release\moe.exe --effort off --max-new 256 "用一句話介紹台北。"
target\int\release\moe.exe --mtp off ...              # no MTP layer (fastest plain decode)
target\int\release\moe.exe --spec 3 ...               # MTP speculative decoding (M6 Generation, adaptive k<=3)
target\int\release\moe.exe --bench-prefill 2048,32768 # prefill + 16 decode steps at that context
target\int\release\moe.exe --baseline ...             # M1 baseline configuration
target\int\release\moe.exe --trace fast\trace.bin ... # record routing; then:
target\int\release\moe-cache-sim.exe --trace fast\trace.bin --budgets 7,9,11 --miss both
# correctness: dump logits, teacher-force a second config on the first one's tokens, compare
moe.exe --baseline --mtp off --max-new 32 --prompt-file p.txt --dump base
moe.exe --mtp off --max-new 32 --prompt-file p.txt --force base.json --dump eng
moe.exe compare base eng
# OpenAI server (M6) on the full engine
target\int\release\moe.exe serve [engine flags] -- --port 8000 [moe-serve flags]
# tests: pack/load round trip (synthetic); real-checkpoint GPU vs CPU vs f64 expert check (ignored by default)
cargo test -p moe-engine --release ; cargo test -p moe-engine --release --test real_experts -- --ignored --nocapture
```
Other flags: `--cpu-threads P[,E] --cpu-spin-us N --cpu-inline-tokens N --fetch-min-tokens N --chunk N --max-context N
--hot-blocks N --warm-blocks N --engram-cache-mb N --no-direct-dma --defer --pin-main --embed-mmap --bf16 --slots N
--fixed-k --spec-cost D,V --repeat N --ids --prompt-ids --prompt-file`. Non-ASCII prompts on the command line break
nsys; use `--prompt-file` (UTF-8) for profiling.

## Results (RTX 4060 Ti 16 GB, Core Ultra 7 265K, 64 GB; machine shared with other agents, ±5–10 %)
Decode numbers are steady-state "warm": the second run in the same process (`--repeat 2`), 256–512 generated tokens.

| metric | M1 baseline | full engine |
|---|---|---|
| load time | 3.6 s | 15 s (3 s expert pack, 1 GB embed copy, FP8 dense convert, M5, M3 pool, M4) |
| prefill, short (29–62 tok) | 2.9 tok/s | 92–230 tok/s (first prompt cold: ~100) |
| prefill 2K | – | 593 tok/s (chunk 512, fetch ≥12 tok to GPU; chunk 256/fetch 6: 443) |
| prefill 32K | – | 643 tok/s (51 s), M5 sparse attention |
| decode short ctx, MTP layer off | 4.9 tok/s | **37.8 tok/s** (512 tok essay; 36.9 on a code prompt; 1000 tok: 38.2) |
| decode short ctx, MTP spec (adaptive k) | – | **44–50 tok/s** (2.1–2.5 tok/forward, acceptance 51–67 %) |
| decode MTP k=1 | – | 47–49 tok/s (1.7 tok/forward, acceptance 67–74 %) |
| decode at ctx 2K / 8K / 32K (MTP off) | – | 37.2 / 36.8 / 37.3 tok/s |
| cache hit rate (decode, warm) | – | 91–93 % (85–87 % on short runs; 75–84 % in MTP verify steps) |
| CPU-miss share (experts) | – | 7–9 % (13–16 % short runs) |
| PCIe H2D (decode) | – | 0.8–1.8 GB/s (22–50 MB/token, mostly temporal prefetch fills) |
| PCIe H2D (prefill) | – | 6–7.7 GB/s demand fetches |
| VRAM | 2.06 GB dense + 512 slots | 14.1–14.3 GB device-wide (≈13.4 GB this process: 9.66 GB cache, 2.06 GB dense, ~0.5 GB KV hot pool, M5/M1 workspace) |
| RAM | – | working set 40.3 GB (33.03 GB pinned experts, 1 GB embed, 1 GB n-gram cache, mmap'd dense pages); system RAM available 11.4–12 GB |

RAM note: "private bytes" is 49 GB because WDDM charges `cudaMalloc` (the 9.66 GB slot pool) to the process
commit. It is not physical RAM. The working set is 40.3 GB.

### Real routing trace + simulator (fast\trace_silkroad.bin, 1000 decode tokens, warm-up 200)
`moe-cache-sim --pcie 12.5 --dense-ms 19.5 --expert-us 13.5 --cpu-gbps 52` (dense-ms = measured non-MoE time per token):

| budget | lfu/cpu hit | temporal/cpu hit | router90/cpu hit | lfu/gpu-fetch tok/s | cpu-miss tok/s |
|---|---|---|---|---|---|
| 7 GB | 90.4 % | 90.5 % | 92.1 % | 32.0 | 42.2 |
| 9 GB | 94.5 % | 94.5 % | 96.4 % | 35.8 | 42.7 |
| 11 GB | 96.7 % | 96.7 % | 98.8 % | 38.3 | 42.9 |

Real routing is far more skewed than M3's synthetic traces (94 % vs 65 % at 9 GB). The engine measured 91–93 %,
consistent with the simulator. The all-resident bound is 41.8 tok/s: **the limit is the non-MoE part of the step,
not experts or PCIe.** Measured: 10.5 GB cache → 90 % hit (vs 86 %) but the same tok/s.

### Where decode time goes (nsys, MTP off, ~27 ms/token)
* GPU kernel busy ≈ 15.6 ms/token:
  * M1 GEMVs ≈ 9.9 ms, about 600 launches/token. They are mostly DRAM-bound, at 70–75 % of 288 GB/s. lm_head alone is 1.9 ms.
  * Resident-expert kernels ≈ 3.9 ms.
  * DeltaNet/norms/etc. ≈ 1.8 ms.
* Host side: ≈ 790 `cudaLaunchKernel`/token at about 7 µs each, plus 41 router syncs/token (`MoeLayer` needs host routing). After each sync the GPU idles until the host has handled the routing and the CPU misses, then re-launched the next layer.
* Experiments that did **not** help, all reverted or left off by default:
  * WDDM flush (`cudaStreamQuery`) after launch groups.
  * Pinning the driving thread to a free P-core.
  * Running small CPU jobs inline (no dispatcher hop): worse.
  * E-cores in the CPU pool: worse.
  * A larger cache.
  * Expert deferral: removes the CPU wait (3.4 → 0.7 ms) but gives the **same** tok/s and badly hurts accuracy (KL 0.56).
  * So the per-token pipeline in M1's forward (launch count + per-layer host round trip) is the bottleneck.
* Remedies (M1 work, not done here):
  * Fuse the GEMVs that share an input (shared gate+up, in_qkv+in_z+in_a+in_b, hc down+inject): about −150 launches per token.
  * Fused hc_pre/inject kernels.
  * Device-side resident-expert lookup, so only misses need the host and CUDA graphs can cover the layer.
  * A cheaper MTP draft head (top-k lm_head on device; each draft currently reads the 0.5 GB lm_head and copies 1 MB of logits).

### Correctness on the real model (teacher-forced 32-token continuations; `moe compare`)
* **Method:** the baseline (M1 configuration) generates greedily and dumps f32 logits. Other configurations are fed the *same* tokens (`--force`), and their logits are compared row by row: prefill row plus 32 decode rows.

| comparison (prompt "why is the sky blue") | argmax agree | rel L2 mean / worst | KL mean / worst (nats) |
|---|---|---|---|
| baseline vs baseline (repeat, deterministic) | 33/33 | 0 | 0 |
| baseline vs baseline (other run; GPU atomics order) | 33/33 | 0.030 / 0.098 | 0.0007 / 0.006 |
| hybrid with every expert fetched to GPU vs baseline | 33/33 | 0.006 / 0.068 | 0.0006 / 0.011 |
| n-gram from NVMe (EngramStore) vs mmap | identical to noise floor (0.030, same as baseline repeat) | | |
| hybrid (CPU misses) vs baseline | 32/33 | 0.101 / 0.276 | 0.025 / 0.43 |
| sparse attention (M5, FP8 KV) vs baseline | 32/33 | 0.116 / 0.256 | 0.038 / 0.36 |
| **full engine vs baseline** | 31/33 | 0.100 / 0.181 | 0.037 / 0.47 |
| *context*: M1 baseline FP8-dense vs M1 BF16-dense (reference-exact weights) | 31/33 | 0.123 / 0.234 | 0.047 / 0.74 |
| full engine vs BF16-dense baseline | 31/33 | 0.118 / 0.213 | 0.053 / 0.41 |

* **All four prompts** (zh Taipei, sky, Python fib, arithmetic):
  * argmax agreement: 28/32, 31/33, 33/33, 33/33.
  * max |Δlogit|: 2.8–3.8.
* **Why the CPU path diverges:** the CPU expert path is *more* precise than the GPU kernel. `tests/real_experts.rs` on real experts (layers 0, 5, 20, 39, MTP 40):
  * CPU FP8-direct vs an f64 reference: 1.5e-7.
  * M1 GPU kernel vs the reference: 3.2–4.7e-3 (bf16 activations and h).

  The model amplifies these per-expert differences, mostly through routing near-ties. The resulting divergence is smaller than the deviation the SPEC's FP8-dense policy already causes against BF16 weights (KL 0.047).
* **Sparse attention:** the difference is M5's FP8 KV storage, which M5 measured at 2.6–3.8e-2 per layer vs a bf16 KV.
* **Greedy MTP spec vs plain greedy:**
  * arithmetic prompt: identical (45 tokens).
  * "sky" prompt: identical for 15 tokens, then a near-tie flip.

  The verify forward (T = k+1) uses different kernel and CPU/GPU splits than T = 1 decoding.
* **Run-to-run reproducibility:** outputs are not bit-reproducible across runs with different cache states, because whether an expert runs on the CPU or the GPU changes its rounding.
* **HF reference:** skipped. HF bf16 needs about 70 GB of CPU RAM, more than the 64 GB machine has, and there was no time for a layer-streamed reference. M1's tiny-model goldens are HF-checked; M1's BF16-dense mode is the closest available real-model reference (table above).

## Prefill + multimodal round (M1 round 2b, 2026-12-07)
**Prefill path.** `forward` with >= 64 new tokens (no `all_logits`) uses M1's layer-major prefill: passes of
`--prefill-chunk` (8192) tokens, dense work in 512-token sub-chunks, the MoE once per layer over the whole pass.
The MoE call goes to `src/prefillmoe.rs` (`PrefillMoe`, used by `PredictiveMoe` for calls >= `--prefill-moe` tokens):
* tokens grouped per expert, M1 FP8 tensor-core grouped GEMMs (gate/up + SiLU + FP8 requant, then down with a
  weighted scatter-add); activations W8A8 (per row x 128 columns);
* cache-resident experts are used in place; the rest come from the pinned expert pack over PCIe on a copy stream:
  **pre-staged** (right after layer L, layer L+1's predicted non-resident experts - its routing counts from the
  previous pass - are copied into a staging pool, overlapping L+1's dense part) or **on demand** (ring of 2 x 8 slots,
  computed per group as it lands);
* the staging pool is sized at the first call: min(`--prefill-staging` (160) experts, free VRAM - 768 MB) = 503 MB;
* staged experts do not enter the cache; the 64 most used per layer call are given to it as prefetch hints
  (`--prefill-warm`), so the decode hot set refills;
* not combined with `--defer` (then the old HybridMoeLayer path runs).
Flags: `--prefill-moe N` (0 = off), `--prefill-chunk N` (<= `--chunk` disables the layer-major path),
`--prefill-fp8 on|off` (dense FP8 GEMMs), `--chunked-dn on|off`, `--prefill-prestage on|off`, `--prefill-batch`,
`--prefill-staging`, `--prefill-warm`. Old (pre-round) path: `--prefill-moe 0 --prefill-chunk 512 --prefill-fp8 off --chunked-dn off`.

**Prefill results** (`moe --mtp off --bench-prefill 2048,8192,32768`, fresh process, cold cache at the 2K prompt; 2
interleaved rounds new/old, best of 2; round 2 was disturbed by other agents' GPU load):

| prompt | old path (pre-round) | new | speed-up |
|---|---|---|---|
| 2K (first prompt, cold cache) | 599 tok/s | 670 tok/s | 1.1x |
| 2K (warm, later in the process) | - | 919-1065 tok/s | |
| 8K | 661 tok/s | 2152 tok/s | 3.3x |
| 32K | 720 tok/s | 2328 tok/s | 3.2x |
| 1902-tok real prompt (`moe compare` runs) | 370 / 531 | 618 / 616 | |

A/B of pre-staging (same build): 8K 1622 -> 1911 tok/s, warm 2K 919 -> 1065.
Where the time goes (8K pass ~3.8 s): PCIe (~24 GB of expert records per pass at ~6-7 GB/s effective; ~190 of
256 experts per layer are not resident) and ~3 s of GPU kernels (see crates\moe-core\NOTES.md). The 4K tok/s target is
not reached; next steps: tensor-core DeltaNet, FP8 hc projections, bigger passes (16-32K tokens amortize PCIe 2-4x,
needs ~64 KB VRAM per token of pass buffers), CPU experts for low-count experts at 2K.

**Accuracy** (`moe compare`, 1902-token prompt, 32 teacher-forced tokens, reference = old path):
new default: argmax 33/33, KL mean 0.0086 / worst 0.064 nats, free generation identical 32/32;
`--prefill-fp8 off`: argmax 31/33, KL 0.025 / 0.39 (free generation diverges at a near-tie first token);
old path vs itself: exact (deterministic).

**Decode** (same build, `--effort off --max-new 256 --repeat 2`, second run, 2 interleaved rounds, best):
MTP off 49.2 tok/s (45.2 first run), `--spec 3` 62.0 tok/s (1.73 tok/forward; round 2: 59.1). Baseline before this
round: ~50 / 55-59. The spec gain comes from the MTP shadow pass no longer running the MTP layer's MoE.
Decode right after a cold prefill (16 steps in `--bench-prefill`) is lower with the new path (2K: 34 vs 46 tok/s;
32K: 44 vs 43) because the old path pulled experts into the cache during prefill; it recovers within a few dozen
tokens as the cache refills (warm hints + temporal prefetch).

**Multimodal.** `MoeEngine::forward_mm` -> `Qwen4Model::forward_mm` (splice + MRoPE, see moe-core NOTES), hist kept
for the n-gram prefetch, `rope_delta` / `set_rope_delta` forwarded; `SplitAttention::forward_mrope` dispatches to the
main or MTP instance. CLI: `moe --image PATH [--image PATH2] "prompt"` (moe-vision encoder, chat template with
visual parts, encoder unloaded after use; works with `--spec 3` through `Generation::start_mm`).
End-to-end test on the real model (448x448 image: green bar, red circle, blue square): 232 prompt tokens,
rope_delta -182, vision encode 1.31 s; the model described the green bar at the top, the red circle on the left and
the blue square correctly.

**M5 integration (round 2):** `SplitAttention` overrides `forward_mrope` (both instances);
`SplitAttention::persist_prefix(seq, base)` / `load_prefix(base)` write/load `<base>.main.kv` + `<base>.mtp.kv`
(KV only: the engine's DeltaNet / conv states are not persisted yet, so an engine-level prefix cache is still
missing). KvOptions: M5 defaults (chunk 512, chunk_select, mma_attention), `idx_fp8` only above 2M context.
`--max-context` accepts `1M`/`256K`; `--kv-ram-gb G` sizes the warm tier (blocks = G / 82,944 B). The engine now
rejects a forward that would exceed `--max-context` with a clear error (before: M5's bail surfaced as "layer 3").

**1M context on the real model** (`moe --mtp off --max-context 1M --kv-ram-gb 6 --bench-prefill 1048000`, 1 run,
under the big lock): prefill 1,048,000 tokens in 1356 s = **773 tok/s** (attention 0.98 ms/token = ~1030 s of it;
MoE 572K pre-staged / 379K resident / 65K on-demand experts, 2.06 TB H2D); KV 6 GB RAM warm tier + NVMe spill;
VRAM 16.15 / 17.18 GB device-wide after. **Decode at 1M: 17.96 tok/s** (16 steps right after prefill:
attention 30.0 ms/token, MoE 10.9 ms/token with 87.5 % hits). The ~90 tok/s at 1M headline is far away: attention
at 1M in the engine is 4x M5's isolated 7.2 ms (cold tiers right after prefill and NVMe reads are on the path),
and the non-attention step is ~20 ms. Long prefill is attention-bound; M5's suggestion (layer-at-a-time attention
over all chunks) would need passes far larger than 8K tokens.

## Bugs and issues found / changes outside this crate
1. **moe-api (additive):** `ExpertStore::host_contiguous(&self, id) -> Option<*const u8>` with a default `None` (M3 API request 6).
2. **moe-cache (minimal, 2 places in `src/cache.rs`):**
   * Where: `issue_demand` and `prefetch_worker`.
   * What: if the store returns `host_contiguous`, the record is DMA'd straight into the slot, skipping the pack memcpy into staging and the staging wait.
   * Effect: no behaviour change for stores without it. Saves 6 MB of CPU memory traffic per expert, and `get()` no longer blocks on a slot in `Loading` for the 0.3 ms pack. Tests still pass.
3. **M1/M5 sequence-namespace conflict (fixed by an adapter, no edit):**
   * M1 runs the MTP attention layer as layer 40 in a separate sequence.
   * M5's `SparseAttention` holds all registered layers in every sequence: `seq_len` is the min over layers, and `truncate` bails if any layer is shorter.
   * With one instance, the MTP sequence would report length 0 and fail to truncate.
   * Fix: `SplitAttention` routes layer 40 to a second `SparseAttention` instance, and skips no-op truncates (M5 calls `device_synchronize` even then).
4. **M2 `CpuBackendConfig::spin_us` default (1 ms) is too short for decode:**
   * With a 90 % hit rate, CPU jobs arrive every 1–3 ms, so workers fall asleep, and each miss then costs about 1.8 ms instead of about 60 µs. Decode was 11 tok/s instead of 28.
   * Fix: the engine uses 20 ms (`--cpu-spin-us`).
5. **M3 cross-layer predictor:**
   * It costs about 0.3 ms per layer (12 ms/token) in the decode loop, because of its own D2H plus host sync.
   * With temporal it gives +3 points hit rate but −40 % tok/s, so the default is `temporal` only (`--predictors all|cross` to enable).
   * Without any predictor the cache never fills during decode (CPU policy), giving 9 % hits and 26 tok/s. The temporal predictor works as the background-fill mechanism.
6. **M1 `moe-run`'s streaming print stops at the first incomplete UTF-8 character** (`starts_with` on a string ending in U+FFFD). Fixed in `moe` (trim U+FFFD); `moe-run` was not edited.
7. An experimental M1 change (WDDM flush) was tried and **reverted**. `crates/moe-core` is unchanged.

## Remaining gaps
* Decode round (M1 agent, 2026-12-06): `src/fastmoe.rs` = lean decode MoE path used by `PredictiveMoe::forward_host`
  for T <= `--fast-moe N` (default 8; 0 = off; off with `--defer`): one cache lock for observe/get, GPU experts
  queued first, CPU misses inline on the calling thread (`CpuBackend::run_into`), result added zero-copy from pinned
  memory, pooled fence events. Large calls still use M2's HybridMoeLayer. With M1's CUDA graphs and zero-copy
  transfers decode is ~50 tok/s (MTP off) / 55-59 (spec 3); see crates\moe-core\NOTES.md. Test
  `tests/cpu_small_jobs.rs` (ignored) measures small CPU jobs. moe-api: additive `MoeLayer::forward_host`.

* **Decode bottleneck:** M1's per-token host pipeline (see the remedies above). MTP throughput is 44–50 tok/s, at the 50 target only with good acceptance. The adaptive-k cost model uses measured costs in the CLI (`--spec-cost 0.11,0.15`); `moe serve` still uses M6's defaults (0.08/0.03), because `setup::Args` has no field for them.
* **MTP shadow pass:** with `--mtp on`, every main forward also runs the MTP layer's attention (no longer its MoE). Plain (non-spec) decode should still use `--mtp off`.
* **Draft-token predictor:** wired (`--predictors all` + MTP: `set_draft_tokens` from each draft's argmax) but not tuned. The 4-stream (hyper-connection) predictor input is not exposed by M1, so the cross-layer predictor runs in router-only mode on the MoE input.
* **CUDA graphs** (M6 helper) are not applied: M1 has no fixed-shape decode entry point.
* **Prefill** is 2.1-2.3K tok/s at 8-32K (see the round 2b section); engine-level prefix caching (KV via `SplitAttention::persist_prefix` + DeltaNet/conv states) is not wired.
* **No layer-streamed HF golden on the real model** (RAM).
* **RAM headroom** is about 11.4–12 GB available with everything loaded (target about 12 GB). Use `--engram-cache-mb 512` / `--warm-blocks` to trade more.

## Round 2c (M1, 2026-12-07): long-context decode, prefix cache, fast greedy MTP
* **KV tiers sized and warmed.** `EngineOptions::kv_auto` (default on) sizes the pinned RAM warm tier to hold
  `max_context` for all main layers (HOT payload only; raw indexer keys live in a separate NVMe file, see moe-kv
  NOTES), capped by available RAM minus (expert pack + engram cache + 2.5 GB). The MTP layer gets `warm/layers + 64`.
  `kv_warm` (default on) runs `SplitAttention::warm_up` after every forward of ≥ 4096 tokens and after a prefix load:
  NVMe-only blocks -> free RAM slots, recent blocks -> VRAM. Logged as `KV warm-up ...: N still on NVMe`.
  With 4 GB reserve the 1M run was 16.7K blocks short (attn 12.8 ms/token, 24 tok/s); with 2.5 GB everything fits
  (0 on NVMe, 10.9 GB main + 1.1 GB MTP pinned, 6–8 GB RAM still available during decode).
* **`--kv-idx-fp8 auto|on|off`** (`EngineOptions::kv_idx_fp8`): FP8 indexer keys below 2M (M5: halves the scan).
  Prefix files record the format; loading with the other format is rejected.
* **Engine prefix cache:** `MoeEngine::persist_prefix(seq, base)` writes `<base>.state` (`Qwen4Model::export_seq`),
  `<base>.main.kv`, `<base>.mtp.kv`; `load_prefix(base)`; setting `MoeEngine::adopt_prefix` makes the next
  `new_seq` start from the file and `forward` skip the cached prompt part. CLI `--save-prefix BASE` /
  `--load-prefix BASE`. 1M: persist 17 s (15.8 GB), load + warm-up ~8 s (vs 23 min prefill).
* **`src/spec.rs` `GreedySpec`:** greedy MTP on device argmax (`mtp_draft_argmax`, `forward_argmax`; 4 bytes per row
  to the host), rollback via the KV truncate fast path, adaptive k from measured EMA draft/verify times per T and
  conditional acceptance EMAs (re-explores every 32 steps). Default for `--spec K` at temperature 0
  (`--spec-impl m6` selects M6's `Generation`). Short context: 66.6 tok/s vs 58.9 (M6 path) vs 50.3 MTP off.
* **Prefill expert-cache observe** touches each distinct expert once per call (was +1 per token), so a long prefill no
  longer pins prefill-only experts in the decayed LFU (128K decode right after prefill had 38% hit before).
* **CLI test helpers:** `--long N` (README filler with the needle `velvet-otter-4721` at `--needle-depth F`, prints
  FOUND / NOT found), `--ignore-eos`, `--draft-rows N`, `--draft-vocab BASE,CAP` (pruned draft head: a net loss).
* **1M decode breakdown (MTP off, 26.7 ms/token):** ~20 ms is the short-context cost (MoE incl. CPU misses ~5–8 ms,
  dense/DeltaNet layers, lm_head, launch/sync overhead); ~6.7 ms is the 10 sparse-attention layers' indexer scan
  over 1M bf16 keys. The host-side `attn` figure (1.7 ms) only counts enqueue/sync time.
* **Measured (2026-12-07, best of 2 runs, from a loaded prefix):** 4K 45.7 / 60.9 tok/s (MTP off / spec 3), 128K
  44.8 / 52.0, 1M bf16 indexer keys 37.4 / 42.9, 1M `--kv-idx-fp8 on` 43.1 / 45.8 (prefill 994 vs 755 tok/s).
  Needle found at 128K and 1M in every run (both key formats). FP8 keys stay opt-in below 2M (M5: ~1% selection
  difference vs HF); they are the better 1M setting for speed. A bf16 1M prefix is kept at fast\m1_p1m.* (15.8 GB;
  delete when not needed; load with `--max-context 1M --long 1040000 --load-prefix C:\dev\moe-engine\fast\m1_p1m`).
* **Why not 90 tok/s at 1M:** MTP off costs ~23 ms/token at 1M with FP8 keys (~20 ms short-context floor + ~3 ms
  indexer). The floor is MoE (~4–8 ms incl. CPU-miss waits at 86–94% GPU-cache hit), dense + DeltaNet layers and
  per-token launch/sync overhead. MTP gives only 1.07–1.15× at 1M: acceptance on this text is 50–55% (vs 70% on
  prose) and a verify of T = 3 costs ~1.2–1.5× a plain step (distinct-expert bandwidth), so the controller mostly
  picks k = 2.

## Round 2d (M1, 2026-12-07): 4K needle, decode floor, FP8 indexer keys
* **4K needle = model behaviour, not an engine bug** (details in moe-core NOTES): HF layer-streamed reference
  (`scripts/hf_stream.py`; compare with `scripts/cmp_logits.py`) refuses too (p("I") 0.60 vs engine 0.82, KL mean
  0.037 over 40 teacher-forced rows, HF selects all needle tokens). With one README repeat, depth 0.5 put the
  "secret passphrase" note at the start of the user turn; the model calls it a prompt injection at 4K/8K wherever it
  sits (also with dense attention). `--long` with < 4 README repeats now inserts a neutral fact ("internal release
  codename") at the paragraph break nearest the depth; >= 4 repeats keep the old layout (saved prefixes depend on it).
  4K: FOUND 6/6 (MTP off and on), 8K FOUND.
* **CPU expert workers unpinned by default** (`EngineOptions::cpu_pin`, `--cpu-pin on|off`, default off). nsys showed
  25-37 ms stalls inside CPU-miss jobs every ~7-15 tokens: a pinned worker whose P-core is taken by another thread
  (the machine runs remote-desktop capture etc.) waits a scheduler quantum, and the pool's barriers wait for it.
  Unpinned: 0 jobs > 2 ms (pinned: ~28 per 300 tokens, ~1.3 ms/token), single-miss mean 176 -> 89 us.
* **Plain greedy decode uses the device argmax** (`forward_argmax`, 4 bytes instead of the 1 MB logits row) unless
  `--dump`; streamed printing decodes only the new tokens (`stream_print`; it re-decoded the whole output each step).
* `FastMoe` stats (`MOE_FAST_STATS=1`) report CPU jobs > 2 ms. nsys helpers: `scripts/nsys_gaps.py --marker
  embed_streams --last N` (per-token window); profile with `--cuda-graph-trace=node` or graph kernels are invisible.
* **Measured (best of interleaved runs under the big lock; short = essay prompt, 300 tokens, `--repeat 2`; 128K / 1M =
  needle haystack from saved prefixes, 256 tokens, `--repeat 2`; 1M uses bf16 indexer keys):**

| tok/s (MTP off / spec 3) | 2c reported | 2d before (pinned, same session) | 2d after |
|---|---|---|---|
| short | 50.3 / 66.6 | 50.5 / 58.9 | **56.1 / 65.3** |
| 128K | 44.8 / 52.0 | 46.5 / 53.9 | **51.2 / 64.4** |
| 1M bf16 keys | 37.4 / 42.9 | 40.3 / 43.6 | **43.9 / 46.5** |

  MTP numbers swing ±15 % run to run (the adaptive k controller sometimes settles on k = 0 or 1 at long context). 1M
  with FP8 keys was not re-measured (needs a 17-min prefill or an FP8 prefix); 2c: 43.1 / 45.8.
* **Short-context breakdown after (nsys, MTP off, 19.2 ms/token under the profiler):** GPU busy 15.8 ms (dense GEMV
  8.8 incl. lm_head 1.9; routed experts 4.5; hyper-connection kernels 1.3; DeltaNet 0.55; rest ~0.7); idle 3.4 ms
  (routing round trip 0.93, CPU-miss tail 0.66, token boundary 0.45, launch gaps ~1.3).
* **FP8 indexer keys at 1M:** overlap 0.963 (min 0.924), KL 0.086 vs bf16 selection; keep opt-in (moe-kv NOTES).
* **Not done / next:** 90 tok/s at 1M is not reachable on this path: the GPU work alone is ~15.8 ms/token short
  context (~63 tok/s at zero idle) plus ~1-3 ms of indexer/attention at 1M, and MTP gives ~1.05-1.2x at long
  context (verify T = 2 costs 1.1-1.45x a plain step, draft 2.7-4.4 ms incl. the 0.5 GB lm_head). A strict
  "verify only while the drafts' experts are resident" cut (MA `--mtp-resident`) would fire on nearly every step
  (MA measured 255/256; P(all 8 experts resident in all 40 layers) ~ 0). Device-side residency lookup to remove the
  per-layer round trip (~0.9 ms) needs a fenced slot table in moe-cache (not M1's crate).
## Round 2e (M1, 2026-12-07): device-side expert dispatch, FP8-scan + bf16 rerank

* **`devmoe.rs` (new): `DevMoe`**, used by `PredictiveMoe` for decode / verify / MTP calls of <= 8 tokens
  (`EngineOptions::dev_moe`, default on, `--dev-moe on|off`; not with the `all` / `cross` predictors). Per
  layer the GPU looks up residency in the moe-cache device table, runs the resident (+ shared) experts, and posts
  the misses to a pinned mailbox. A **compute thread** (`moe-dev-dispatch`) runs the misses on the CPU and
  publishes the result plus a done flag; `dd_wait_add` adds it. A separate **bookkeeping thread**
  (`moe-dev-book`) does trace, predictor observe/predict → prefetch, cache lookup stats and observe, in order.
  `drain()` (called by `device_flush` and before any host-path MoE call) waits for both threads.
* **Bug found and fixed (128K spec 3, intermittent):** with one service thread, a 3 s block inside
  `cache.prefetch` (the inner cache lock, most likely held across a CUDA call that waits for the GPU while the
  GPU spins on the next layer's wait kernel) made the GPU wait kernel time out. This failed the run with "GPU
  timed out waiting for a CPU expert result". After splitting compute and bookkeeping: 0 failures in 5 runs and
  no stall over 50 ms. `MOE_DEV_DEBUG=1` prints slow service phases.
* moe-kv `idx_rerank` is wired (`kv_idx_rerank: Option<bool>`, auto = on up to 1M; `--kv-idx-rerank`).
* Report: "device dispatch: N layer calls, X % with CPU misses; service ms/token: poll, cpu, bookkeeping".
  Cosmetic gap: in dev mode the "(… of items)" share prints 100 %, because GPU items are not counted.
* **Measured (interleaved old = round 2d binary / new, under the big lock, 2 rounds x `--repeat 2`, best of 4;
  short = essay, 300 tokens; 128K / 1M = needle prefixes, 256 tokens), tok/s MTP off / `--spec 3`:**

| context | round 2d binary (same session) | round 2e | 2d NOTES figure |
|---|---|---|---|
| short | 51.2 / 64.4 | **58.6 / 72.1** | 56.1 / 65.3 |
| 128K | 50.6 / 58.0 | **53.4 / 61.0** | 51.2 / 64.4 |
| 1M (bf16 keys) | 43.9 / 54.0 | **48.6 / 56.6** | 43.9 / 46.5 |

  Needle found in all 32 long runs; 4K needle found. MTP numbers swing ±10 % (adaptive k).
* Still far from 90 tok/s at 1M. GPU-busy time is ~17.4 ms/token at short context (≈57 tok/s without MTP),
  plus ~2-3 ms of indexer/attention at 1M. Not done this round: HC kernel fusion, expert gate_up+down merge,
  batched expert reads across verify tokens, a draft that reuses the target's routing, CUDA graphs over the
  attention layers.

## Round 3 (C, 2026-12-07): concurrency — multi-sequence decode, continuous batching, 262K × B

**Design.**
* **moe-core:** `Qwen4Model::forward_batch(items, Argmax|Logits)` runs one step for up to `MAX_BATCH_ROWS` = 8
  rows across several sequences. Each item is (seq, t ≥ 1 tokens), so mixed rows are allowed.
  * Over all rows at once: the dense GEMVs, the device-side MoE dispatch (union of experts, each read once), the
    final mix and lm_head.
  * New kernels `conv1d_batch` / `deltanet_scan_batch` read each sequence's state ring, row range and position
    from a device `BatchSeq` table. The table is written once per step, so the per-layer CUDA graphs replay for
    any set of sequences with the same row layout (graph key = row signature).
  * Full attention: one `FullAttention::forward_multi` call per layer for all sequences. moe-kv (Q) selects for
    every sequence first, then synchronizes at most once per layer, and only when NVMe-only blocks are selected.
  * The MTP shadow pass is batched too (`--batch-mtp off` skips it; measured no gain).
  * Per-sequence rollback on error.
* **moe-engine:**
  * `MoeEngine::forward_batch`. The temporal predictor observes the union of all rows' experts when B > 1.
  * New flags:
    * `--state-ring N`: 2 halves the linear-attention VRAM per sequence; spec k ≤ ring − 1 is enforced.
    * `--kv-seqs N`: size the automatic KV RAM tier for N sequences.
    * `--kv-promote N` / `--kv-promote-quota on|off`: the quota is moe-kv's per-sequence hot-pool share,
      default on. It only acts with more than one sequence.
  * `import_seq` now accepts a state saved with another state_ring, so prefixes saved with ring 4 load with ring
    2 (test `tiny_import_seq_other_state_ring`).
  * `moe --concurrency 1,2,4,8 [--bench-ctx N] [--load-prefix BASE] [--batch-check]` prints per-sequence and
    aggregate tok/s, TTFT, the memory plan and moe-kv per-step counters.
* **moe-serve:** continuous batching.
  * Requests join and leave between steps.
  * One prefill chunk per loop iteration: `--prefill-chunk`, whole prompt when nothing is decoding.
  * Batched decode in groups of `--max-batch`.
  * Cancellation, stop, max_tokens and the 503 queue limit still work. The queue limit counts waiting requests.
  * MTP speculation only while ≤ `--spec-max-active` (1) requests decode; otherwise batched plain steps. Batched
    spec measured only about +15% at B=2.
  * `SpecLm::max_rollback` caps k.
  * `MOE_SERVE_DEBUG=1` prints the time split of the loop.

**Speed** (aggregate tok/s, per-sequence in brackets; RTX 4060 Ti 16 GB, shared machine ±10–15 %; MTP off in the
batch, greedy):

| context per sequence | B=1 | B=2 | B=4 | B=8 |
|---|---|---|---|---|
| short (40 tok), FP8 KV | 54.9–57.5 | 71.5 (35.7) | 78.9–109.5 | 96.5–117.4 (12–14.7) |
| short, MTP layer on (shadow pass batched) | 54.3 | – | – | 113.9 (14.2) |
| 32K, FP8 KV, ring 4, no quota (old) | 48.1 | 74.7 (37.3) | 64.8 (16.2) | 43.3 (5.4) |
| **262,400**, FP8 KV, bf16 idx keys, ring 2, quota | 45.8 | 68.2 (34.1) | **86.3 (21.6)** | RAM-bound |
| **262,400**, TQ4 KV + TQ4 idx keys, hot 12288, ring 2, quota | 44.3 | 70.2 (35.1) | 91.4 (22.9) | **117.8 (14.7)** |

* **262K setup:**
  * Q's saved prefix (261,257 tokens, `fast\q3_p262k_{fp8,tq4i}`) is loaded once per sequence.
  * Each sequence then prefills its own 1,143-token suffix (rotated README filler + question), giving
    262,400 tokens per sequence.
  * The warm tier holds all sequences: `--kv-seqs 4` = 12.5 GB FP8, `--kv-seqs 8` = 12.7 GB TQ4. 0 sync
    selects and 0 NVMe loads per step.
  * TQ4 quality at 262K is Q's measurement: needle found; KL vs FP8 0.011–0.013 against a noise floor of 0.0012.
* **What fixed long-context B ≥ 4** (261K, 48 steps):
  * Spill to NVMe made every attention call synchronize: the 32K row above, with a 288K warm tier for 8 × 32K.
    Fix: size the warm tier, plus `forward_multi`.
  * Hot-pool promotion thrash: 4,400 promotions per step at 32K B=8.
    * FP8 B=4: default 65.6, zero-copy only (`--kv-promote 0`) 71.2, quota **76.2**.
    * TQ4 B=8: default 85.4, quota **104.5**.
  * The quota is now the default.
* **B=1 regression vs round 2e** (essay prompt, 300 tokens, best of 2 × `--repeat 2`):
  * Plain 57.0 vs 58.6 (−2.7 %, within noise).
  * `--spec 3` 68.1 vs 72.1 (−5.5 %, inside the ±10 % MTP swing). Not interleaved with the 2e binary.
  * The solo path is unchanged, apart from the graph key now including the state-ring address.

**Memory per sequence and max B** (after load about 3.0 GB VRAM is free with the 9.66 GB expert cache; about
15 GB RAM is usable for the KV tier):

| per sequence at 262K | VRAM | RAM (warm tier) | max B |
|---|---|---|---|
| FP8 KV, bf16 idx + FP8 rerank copy, ring 4 (defaults) | 0.27 + 0.01 + 0.25 = 0.53 GB | 2.73 GB (3.0 with MTP layer) | 4–5 (RAM) |
| FP8 KV, ring 2 (as measured) | 0.14 + 0.01 + 0.25 = 0.40 GB | 2.73 GB | 4–5 (RAM; measured 4) |
| TQ4 KV + TQ4 idx, ring 2 (as measured) | 0.14 + 0.01 + 0.045 = 0.20 GB | 1.39 GB | 8 (engine cap; VRAM ~13, RAM ~10) |

* The VRAM hot pool is shared: 6144 × 66,560 B FP8, or 12288 × 33,792 B TQ4, both about 0.41 GB.
* At B=8 × 262K TQ4 the device sat at 15.9 of 17.2 GB.
* The bench prints this plan, counting the already-allocated KV tier as room.

**Correctness (real model, short prompts, 32 steps).** The noise floor is solo vs solo of the same sequence
(CPU/GPU expert placement and atomics order differ between runs).

| | B=2 | B=4 | B=8 |
|---|---|---|---|
| noise floor solo vs solo: argmax / KL mean | 30/32 / 0.047 | 29/32 / 0.026 | 30/32 / 0.062 |
| teacher-forced batched vs solo: argmax / KL mean (worst) | 63/64 / 0.035 (1.20) | 121/128 = 94.5 % / 0.035 (1.02) | 241/256 = 94.1 % / 0.036 (1.30) |

* Batched agreement is within the solo-vs-solo noise. The ≥ 99 % gate is not met, because the solo path itself
  only reaches 91–94 % against itself.
* The tiny model is bit-identical: batched logits equal solo, with graphs on and off, mixed t and rollback.
* **Bug found and fixed:** solo decode graphs were keyed on the conv-ring address only. A re-created sequence
  could get the same conv ring with a different DeltaNet ring, so a stale graph caused CUDA error 700 when solo
  decoding followed a batch. The key now covers both rings, and `free_seq` evicts that sequence's graphs.

**Server on the real model** (`moe serve -- --max-batch 8`):
* 8 staggered streaming requests (0.3 s apart, 128 tokens) plus 1 cancelled after 8 chunks:
  * 7 completed, 1 cancelled (`requests_cancelled_total` 1).
  * TTFT mean 0.92 s, max 1.11 s under load (solo 0.22 s).
  * 48 tokens/s aggregate.
* Burst of 12 with `--max-batch 4 --max-queue 2`: 9 × 503, 3 completed.

**Server at 262K × 8** (`moe serve --long-concurrency --adopt-prefix fast\q3_p262k_tq4i -- --max-batch 8`):
* **Server changes:**
  * `moe serve` now sizes the KV RAM tier for `--max-batch` sequences of `--max-context` (`--kv-seqs` overrides).
  * `--long-concurrency` sets TQ4 KV + TQ4 indexer keys, state ring 2 (spec k ≤ 1 via
    `SpecLm::max_rollback`), 12288 hot blocks, max_context ≥ 300K and the promotion quota.
  * `--adopt-prefix BASE` starts every request from a saved prefix. Requests are `/v1/completions` with token
    ids extending the prefix; admission skips the cached part via `SpecLm::take_prefix`.
* **Test:** 8 streaming requests 1 s apart, each 262,360 tokens (261,217-token prefix + a distinct 1,143-token
  suffix), 128 tokens each. All 8 completed.
* **Decode:** with all 8 decoding, the engine step takes **73–76 ms at 8 rows = 105–110 tok/s aggregate**, the
  same as the CLI bench (67.9 ms / 117.8 tok/s).
* **TTFT under load:**
  * 2.7 s for the first request, then about +3.4 s per queued request. Mean 20.5 s, max 33 s for the 8th.
  * Suffix prefills are serialized. Each 512-token chunk at 262K costs about 1.1–1.6 s, mostly expert streaming
    of the grouped-GEMM prefill path, and decoding stalls during it.
  * `--prefill-chunk 2048` did not help in a noisy rerun.
* **Earlier server gap explained:** the 48 vs 114 tok/s server gap (125–135 ms forward_batch) was other agents'
  CPU load, not the server path. The engine-side `MOE_SERVE_DEBUG` summary shows the server step matching the
  bench (83–87 ms at 7 rows, hit rate 62 %) on a quiet machine. With about 20 rustc processes of a concurrent
  cargo build running, the same step took 120–190 ms. Decode is bound by CPU expert misses, so it is very
  sensitive to CPU contention.

**Gaps / honest misses.**
* **TTFT under concurrent long-context load is poor** (seconds per queued request), because each prefill chunk
  streams experts. Not fixed this round; options are prefill-path expert reuse across chunks and requests, or
  prefilling suffixes of several requests in one chunk.
* `--state-ring 2` (`--long-concurrency`) limits speculation to k = 1.
* `n` > 1 is not implemented. There is no batched speculative decoding.
* **MoE is the bound at B ≥ 4:** CPU expert misses, with the hit rate at 64–74 % at B=8. PCIe sits idle.
* The 262K runs share one prefix across sequences (only the last 1,143 tokens differ). Selections overlap more
  than for independent documents.
