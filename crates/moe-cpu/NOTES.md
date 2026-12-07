# moe-cpu (M2): CPU experts + hybrid MoE

## Status: done
| item | where | state |
|---|---|---|
| Offline repack FP8 -> INT8 (per row x 128-col block f32 scales, VNNI 8-row tile layout), one file | `src/repack.rs`, bin `moe-repack` | done, tested |
| Checkpoint safetensors `ExpertStore` for the tool (real tensor names incl. `mtp.layers.0` -> layer 40) | `src/checkpoint.rs` | done, tested on a synthetic safetensors file. **Not run on the real checkpoint yet** (still downloading) |
| `CpuExpertBackend` (`CpuBackend`): C++ AVX-VNNI `_mm256_dpbusd_avx_epi32` + AVX2 `maddubs` fallback picked at runtime by CPUID(7,1).EAX[4]; per-token-row dynamic activation quantization (per 128 block); FP8-direct path | `cpp/moe_cpu.cpp`, `src/backend.rs` | done, tested |
| Persistent thread pool, P/E detection via `GetLogicalProcessorInformationEx` EfficiencyClass, pinned with `SetThreadGroupAffinity`, EcoQoS disabled, spin-then-`WaitOnAddress` | `cpp/moe_cpu.cpp` | done |
| `HybridMoeLayer: MoeLayer` (cache lookup, GPU resident / CPU misses at the same time, policy knob, `mark_in_use`, `observe`, deferral OFF by default) + CUDA add/zero kernels | `src/hybrid.rs`, `cuda/moe_cpu_kernels.cu` | done, tested on the GPU |
| Mocks: `SyntheticExpertStore`, `MockExpertCache` (LRU with in-use fences), `MockGpuExpertKernels` (my reference CUDA kernel), f32 reference | `src/mock.rs` | done |
| Benchmarks | bin `moe-cpu-bench` | done, numbers below |

## How to run
```powershell
. C:\dev\moe-engine\env.ps1; $env:CARGO_TARGET_DIR="C:\dev\moe-engine\target\m2"
cargo test -p moe-cpu                                     # 15 tests (needs the GPU for the 4 hybrid tests)
cargo run -p moe-cpu --release --bin moe-cpu-bench        # [--quick] [--experts 256] [--iters 300] [--no-gpu]
cargo run -p moe-cpu --release --bin moe-repack -- --checkpoint D:\models\Qwen4-35B-A3B-FP8 --verify
#   default output: $MOE_FAST_DIR\experts_int8.bin (C:\dev\moe-engine\fast). Or --synthetic L,E,H,I for tests.
```
Integration (M0):
```rust
let w = Arc::new(moe_cpu::Int8Experts::open(r"C:\dev\moe-engine\fast\experts_int8.bin", /*mmap*/ false)?); // false = read into RAM (34.0 GB)
let cpu = Arc::new(moe_cpu::CpuBackend::new(CpuWeights::Int8(w), &CpuBackendConfig::default())?);
let moe = HybridMoeLayer::new(Box::new(m3_cache), m1_gpu_kernels, cpu, 2048, HybridConfig::default())?;
```
If `mmap=true`, call `prefault()` once. Otherwise the first touch of each page is a page fault.

## Design
* **INT8 record** (one per expert, 3,244,032 B = 1.031x FP8): for each matrix, row-group chunks of 8 rows. Each
  128-col block is a 1024 B tile with byte `k4*32 + r*4 + j` = `q[r][k4*4+j] + 128` (u8), followed by 8 f32 scales.
  gate/up chunks are interleaved (gate rg, up rg, ...), then down. One 32 B load gives 4 consecutive k for 8 rows.
  `vpdpbusd(acc, w_u8, broadcast(x_s8[k..k+4]))` adds into 8 row lanes with no horizontal reductions. The +128
  offset is removed with `-128*Σx_q` per activation block, so there is no per-weight-row overhead.
  The AVX2 fallback XORs back to s8 and uses the `abs/sign + maddubs + madd` trick, which cannot saturate.
* **Activations**: per token row and per 128 block, absmax/127 dynamic int8. Optional **two-level residual**
  quantization (`a ≈ q1*s1 + q2*s2`, about 15-bit) for x (`x_residual`) and for h=silu(g)*u (`h_residual`). Both are
  on by default. They cost nothing measurable in decode (DRAM-bound) and double only the integer dot work.
* **Job phases** (one pool dispatch, 3 spinning barriers): quantize x and zero out -> gate/up over
  (expert, row-group) units with dynamic chunked scheduling -> quantize h -> down over output row-groups.
  Each down unit owns 8 output columns of every token across all experts, so it needs no atomics and no
  reduction buffer. Up to 4 activation rows share each weight tile load (batching).
* **FP8-direct**: E4M3 -> f16 bits `sign<<8 | (b&0x7F)<<7` (exact, scale x256 folded into the block scale),
  then `vcvtph2ps` and FMA. This replaces a gather LUT: it is exact and faster.
* **Hybrid forward** order: zero out -> `observe` -> `get` every routed expert -> D2H x (pinned) -> launch GPU
  kernels for the resident experts and `mark_in_use(event)` **before any `fetch_now`** (otherwise a fetch could evict
  an expert of this layer before its kernel ran; the first version had this bug, a test caught it) -> submit the
  CPU job -> per-expert `fetch_now` + launch + fence for experts the policy chose to fetch (a failed fetch falls
  back to the CPU) -> wait CPU -> H2D the result (pinned) -> `moe_cpu_cuda_add_f32` into out_f32.
  Policies: `Cpu` (default), `FetchNow`, `FetchIfTokensAtLeast(n)` (prefill), `Custom(FnMut(ExpertId, n_tokens) -> bool)`.
  Deferral (`HybridConfig::deferral`, off by default) adds layer L's CPU result into layer L+1's output. This is an
  approximation; call `flush_deferred` after the last layer.

## Accuracy (tests, f32/f64 reference over FP8-dequantized weights, tolerance 2e-2)
| path | rel. error |
|---|---|
| repack INT8 vs FP8 dequant (weights only) | 0.0066 rel. Frobenius, max abs err 0.0039 x row-block amax |
| CPU INT8 VNNI, default (x+h residual), T=1/7/13 | 0.0123 / 0.0116 / 0.0118 |
| CPU INT8 AVX2 fallback (bit-identical math) | same |
| breakdown T=6: no residual / h only / x only / x+h | 0.0195 / 0.0149 / 0.0176 / 0.0121 |
| CPU FP8-direct | < 1e-6 |
| hybrid (Cpu policy, mixed GPU/CPU) | 0.008 - 0.010 |
| hybrid all-CPU / all-GPU (fetch_now) / threshold policy | 0.0119 / 3e-7 / 0.0048 |
| mock reference GPU kernel | 2.7e-7 |

The INT8 floor (about 1.2%) comes from the weight repack compounding over gate, up and down. That is smaller than
the FP8-vs-BF16 error of the checkpoint itself. Synthetic weights are Gaussian per block. Re-check on real weights
once the checkpoint exists, because real h is heavier-tailed (the residual options are there for that reason).

## Benchmarks (this PC, real dims 2048/512, 256 synthetic experts = 830 MB INT8, random experts per step so every step streams from DRAM)
Measured 2026-12-06 while other agents were building and testing on the machine (15-30% background CPU),
so expect ±10% noise. GB/s = streamed weight bytes / wall time (INT8 3.24 MB/expert, FP8 3.15 MB/expert).
Roofline: plain multi-thread read of the same buffer = 63-68 GB/s.

| config | 1 tok x 8 experts median (p10/p90) | experts/s | GB/s | 128 misses/token as 16 x 8 jobs | GB/s | one 1x128 job |
|---|---|---|---|---|---|---|
| **INT8 VNNI P8 (default)** | **0.40 ms** (0.38/0.46) | **19.8k** | **64** | **6.6 ms** | **63** | 6.5 ms (64 GB/s) |
| INT8 VNNI P8+E10 | 0.37 ms (0.34/0.51) | 21.9k | 71 | 6.4 ms (one run 15.6 ms: jitter) | 65 | 8.0 ms |
| INT8 VNNI, h-res only, P8 | 0.41 ms | 19.6k | 64 | 6.3 ms | 66 | 6.5 ms |
| INT8 VNNI no residual P8 | 0.39 ms | 20.3k | 66 | 6.6 ms | 63 | 6.9 ms |
| INT8 AVX2 fallback P8 | 0.41 ms | 19.8k | 64 | 6.5 ms | 64 | 7.0 ms |
| FP8-direct P8 | 0.44 ms | 18.3k | 58 | 7.0 ms | 58 | 7.4 ms |
| FP8-direct P8+E10 | 0.37 ms (p90 1.4) | 21.4k | 67 | 6.1 ms | 66 | 7.5 ms |
| INT8 VNNI P1 / P2 / P4 / P6 | 1.12 / 0.76 / 0.49 / 0.41 ms | | 23 / 34 / 53 / 63 | | | |
| INT8 VNNI E10 only | 0.45 ms | 17.8k | 58 | 7.8 ms | 54 | |
| INT8 VNNI P8 unpinned | 0.38 ms | 20.9k | 68 | 6.2 ms | 67 | |

* Pool round trip (wake + 3 barriers, spinning workers): **1.6 µs**. `CpuExpertBackend::submit` + `wait` (dispatcher
  thread hop) on 1x8: 0.40 ms, the same as a direct call.
* Batches (INT8 VNNI h-res, P8; same work repeated, so small sets partly hit L3): T=4: 1.3 ms; T=16: 5.4 ms;
  T=64 (224 experts): 12.4 ms = 5.2k tok/s; T=256: 19 ms = 13.5k tok/s (P8+E10: 15.8 ms = 16.2k tok/s).
* HybridMoeLayer 1 tok x 8, all misses on the CPU: 0.47 ms end to end (CPU-only 0.40 ms, so D2H + convert + H2D + add
  is about 60 µs). 4 resident + 4 CPU: 2.1 ms vs 3.9 ms for 8 on the mock GPU kernel. The CPU half fully overlaps
  the GPU half. The mock GPU kernel is a naive reference (about 0.5 ms/expert), not a performance number.

**Conclusions**: the 45 GB/s target is met with 8 P-cores alone (about 64 GB/s, near the DRAM read roofline). DRAM
is saturated, so E-cores do not raise decode throughput, and they add tail jitter when the machine is busy:
**default = P-cores only** (`e_threads: 0`). VNNI vs AVX2 does not matter at batch 1 (both are memory-bound). It
matters only for compute-heavy batches. INT8 beats FP8-direct by about 10% at P8. Each miss costs about 50 µs
(3.24 MB at 64 GB/s), so 128 misses/token is about 6.5 ms/token of CPU time.

## Known gaps / notes
* The repack tool has not been run on the real checkpoint (not downloaded). Expected: 10,496 experts -> 34.05 GB
  file, about 1.3 GB/s repack compute, bounded by the D: USB read speed.
* No large pages (`MEM_LARGE_PAGES` needs SeLockMemoryPrivilege). Not needed at 64 GB/s.
* CPU jobs on one `CpuBackend` are serialized. Within a job, work is split across all threads.
* E-core mode (`e_threads: -1`) uses all E-cores but 2. Pinning every core with spinning above-normal-priority
  workers starved the unpinned submitting thread: the first measurement was 12 ms/job.
* `MockGpuExpertKernels` stream-orders a pageable descriptor upload per call. It is fine for tests, not for speed.
* Hidden/inter must be multiples of 128 (true for this model). A 128-row block of FP8 scales is assumed (checkpoint fact).

## API change requests
1. `ExpertCache`: add `pin(&mut self, ids: &[ExpertId])` / or let `get`/`fetch_now` take an implicit fence until
   the next `mark_in_use`. Today a `fetch_now` can evict an expert returned by an earlier `get` in the same layer.
   I work around this by launching and fencing resident experts before any fetch, and fencing each fetched expert
   immediately. That costs one GPU launch per fetched expert.
2. (nice to have) `CpuMoeJob.x` as bf16 (`Arc<[half::bf16]>`): the hybrid layer converts bf16 to f32 on the host,
   only to re-quantize to int8 in the backend.
3. (nice to have) `GpuExpertKernels::run` could accept a per-call scratch / workspace pointer so implementations
   need no internal mutable state.

## Round 2e (M1, 2026-12-07)

* No code changes. The "async CPU-miss submit path" of round 2e lives in moe-engine (`devmoe.rs`): the GPU
  writes routing + miss flags + x into a pinned mailbox, a compute thread runs the misses through
  `CpuBackend::run_into` and publishes the result + a done flag, and a device kernel adds it at the end of the
  layer. True overlap of a layer's CPU misses with the *next* layer would be deferral (inexact: the next layer
  would read a residual without those experts), so the GPU still waits per layer (typically 0.1-0.4 ms).
