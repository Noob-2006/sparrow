# mob-apple: Metal / MLX / Core ML backend for MacBook Air M5 (agent MC)

## Layout

| Path | What |
|---|---|
| `msl/*.metal`, `msl/mob_common.h` | All GPU kernels; the same source builds for Metal and, through the shim, as host C++ |
| `shim/` | MSL-as-C++ shim: fibers per GPU thread, barriers, simd lane exchange, simdgroup_matrix emulation |
| `src/backend.rs` | `MslBackend<D>`: implements `mob_core::Backend`, with all dispatch planning (GEMV/GEMM choice, MoE grouping, DeltaNet chunk+scan split) |
| `src/metal.rs` | macOS only (objc2-metal). Device, pipelines, no-copy buffers, residency set |
| `src/host.rs` | Same backend over the shim (Windows/Linux, tests) |
| `src/arena.rs` | Expert cache arena (one shared buffer, 16 KiB-aligned slots) |
| `src/io.rs` | SSD reader: F_NOCACHE, F_RDAHEAD=0, F_RDADVISE, pread batches, random-read bench |
| `src/mem_plan.rs` | Wired-memory plan per category; per-token bytes |
| `src/bin/mob_mac.rs` | `mob-mac`: the mob-core `mob` CLI (`mob_core::cli::run`) with `--backend metal` (macOS), `msl-host` (CPU shim), `mlx` / `coreml` (report Unsupported with a pointer to the Python paths), plus `cpu` / `cpu-trait` |
| `src/bin/mob_apple.rs` | Tool CLI: `info`, `plan [ctx] [f16/fp8/int4]`, `msl [--mpp]`, `ssd <file> [KiB] [threads]` |
| `mlx/qwen4_mlx.py` | Full decode step in MLX vs a float64 NumPy reference |
| `mlx/quant_compare.py` | GGUF Q6_K/Q5_K vs MLX affine on real weights |
| `coreml/build_ane.py` | ANE .mlpackage builder and structural validator |
| `scripts/build_macos.sh` | Mac build: metallib (Metal 3.2, and Metal 4 + MPP), cargo, dist layout |
| `COSTS.md` | Cost model for the simulator (agent MD) |

## Build and test on Windows (done here)

```
. C:\dev\moe-engine\env.ps1
$env:CARGO_TARGET_DIR='C:\dev\moe-engine\mobile\target\mc'
cargo test --release -p mob-apple                                         # 3 unit + 9 kernel tests (shim vs MA's CPU reference / exact f64)
cargo check -p mob-apple --target aarch64-apple-darwin --all-targets      # type-checks the Metal path
```

- WSL (gcc + ucontext fibers): `bash /mnt/c/dev/tools/mobile/mc/scripts/wsl_test.sh`. It uses a user-space rustup in `~/mc` and copies the workspace.
- `cargo build --target aarch64-apple-darwin` stops at link ("linker `cc` not found"): **it needs the Apple SDK**.
- Shim threads: `MOB_SHIM_THREADS=N`. Disable the shim build: `MOB_APPLE_NO_HOST_KERNELS=1`.

### Shim rules for writing kernels

These keep the MSL compilable as C++:
- Pass threadgroup memory only as a `TGMEM(n)` argument.
- Take builtins through `MOB_BUILTINS`.
- Do not use a field or variable named `kernel`, `device`, `constant`, `thread` or `threadgroup` (they are macros).
- Use finite sentinels (-1e30 / -FLT_MAX) instead of INFINITY. Metal compiles with MathMode Safe.
- Shared memory starts NaN-filled in the shim, so a read before write shows up as NaN.

## Test outputs (Windows MSVC; WSL gcc gives the same results)

| Test | Result |
|---|---|
| `matvec_all_qtypes_gemv_and_gemm` (Q6_K, Q5_K, Q8_0, F16, BF16, F32) | GEMV rel err vs exact f64 about 1.2e-7. GEMM (W tile in half) about 2e-4. MA's CPU ref (Q8_K activations) vs exact about 4e-3 |
| `moe_experts_arena_and_mmap` | 2.4e-7 vs exact (CPU ref 1.3e-2). Arena slots and mmap weights in one call |
| `deltanet_scan_and_chunk` | Scan and chunk (C=16) vs CPU ≤ 3.2e-7, incl. chunk/scan tail split |
| `norms_and_elementwise` | rmsnorm, gated, l2norm ≤ 3.5e-7 |
| `rope_and_mrope` | Bit-exact |
| `topk_router_and_qsa_selection` | Exact incl. ties and all-zero rows (k up to 2048) |
| `qsa_indexer_and_attention` | Indexer 1.8e-7, attention 4.6e-7, f16 KV 1.9e-4 |
| `conv1d_state_continuity` | 0 |
| `moe_batched_verify_paths` | Expert-batched (bindless) MoE kernels for T = 1..8 (an expert used by 6 tokens splits into 4 + 2 token jobs) and the per-token kernels for T = 12, both ≤ 2.5e-7 vs exact |
| `deadlock_free_and_kernel_table_complete` | 41 kernels; every Op and ResOp mapped |
| `real_weights` (needs `MOB_GGUF=<shard 1>`) | Real UD-Q6_K tensors through `WeightRef::from_gguf` (zero-copy over the mmap): Q8_0 / F32 / BF16 GEMV at T = 1, 3, 8 is 1.2e-7 to 1.8e-7 vs exact; GEMM at T = 12 is about 2e-4. Real MoE (L0 Q5_K/Q6_K, L20 Q6_K, 2 tokens sharing an expert): 2.4e-7 on both paths |

MLX decode step (`mlx/qwen4_mlx.py`, MLX 0.32.5 CUDA in WSL), MLX vs float64 NumPy on the same dequantized 6-bit weights. The REAL config uses real per-layer dims, with E=16 and V=16384 so the f64 reference fits in RAM.

| Config | Worst logits rel err | Argmax agreement | Expert-set agreement |
|---|---|---|---|
| tiny, 8 layers, 12 steps | 5.6e-7 | 12/12 | 96/96 |
| REAL, 4 layers, 12 steps | 2.8e-7 | 12/12 | 48/48 |
| CPU device, 6 steps | 1.2e-6 | 6/6 | 48/48 |

- The step covers HC pre-mix and inject, DeltaNet (conv, gated delta rule, gated norm), QSA (indexer compression, top-k groups plus tail, gated GQA), the router, `mx.gather_qmm` routed experts, the shared expert and lm_head.
- QSA selection semantics in this script are simplified. Exact semantics belong to MA/moe-core; the Metal kernels take the selected index list and do not depend on them.
- Timing on CUDA is Python-dispatch and JIT dominated and not meaningful.

MLX CUDA in WSL needs CUDA headers. They come from PyPI `nvidia-cuda-runtime-cu12` and `nvidia-cuda-cccl-cu12` in `~/mc/venv`, symlinked into `~/mc/cuda_home/include`. Run with `CUDA_HOME=~/mc/cuda_home`.

## End-to-end on the real GGUF (round 2)

```
MOB_APPLE_STATS=1 mob-mac -m models/UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf --backend msl-host --exact-acts --ram-budget 6 --score ids.txt --dump-logits l.f32
```

- `msl-host` vs `cpu --exact-acts`:

| Run | Path | Logits rel err (median / max) | Top-1 |
|---|---|---|---|
| 8 tokens, teacher-forced | GEMV | 4.8e-6 / 8.0e-6 | 8/8 |
| 24 tokens, teacher-forced | GEMM, half W tile | 2.7e-4 / 3.9e-4 | 24/24 |

- Greedy output (16 tokens) is identical to `cpu` for plain decode and MTP k = 1, 2, 3.
- RSS about 5.5 GB, so the big lock was not needed.
- The first two `cpu` reference runs, made before a rebuild, disagreed with every later run (rel about 8e-2). Every rerun since is bit-identical to the others. Most likely mob-core was being edited concurrently and the binary picked up a stale build. Worth a look from MA if it recurs.
- Logits/ids files: `C:/dev/tools/mobile/mc/e2e/`.
- `MOB_APPLE_STATS=1` prints the dispatch-plan accounting on exit: launches, syncs, weight bytes (GEMV counted once per 8 tokens), and MoE bytes batched vs per-token. Results are in COSTS.md section 9.

### Device-resident forward (round 3)

- `Backend::op_res` implements all 7 ResOps as MSL kernels: `copy_rows`, `scale_ip`, `fill_f32`, `gate_mul`, `hc_preact`, `dn_gates`, `ple_gate`. They are listed in `caps().ops`, so `--resident` turns on.
- Test `resident_ops_vs_cpu`: all 7 against `CpuBackend::op_res` on Buf slices with a 48-byte offset (both softplus branches covered). CopyRows / Scale / Fill / GateMul / HcPreAct are bit-identical; DeltaNetGates max abs 4.5e-8, PleGate 1.2e-7.
- End to end, `mob-mac --backend msl-host --resident --exact-acts` on the real Q6_K vs `cpu --exact-acts`:
  - 8 tokens: rel err 5.2e-5 median / 8.2e-5 max, top-1 8/8.
  - 24 tokens: 2.8e-4 / 3.9e-4, top-1 24/24.
  - 16-token greedy output identical, plain and MTP k=1.
  - 41 syncs per forward (38.4 per generated token plain, 31 with MTP k=1).
  - Byte and launch counts: COSTS.md section 9d.
- **Metal commit policy:** `sync()` is the only commit point. Everything between two syncs is one command buffer with one compute encoder (`MOB_METAL_LAUNCHES_PER_CB=N` adds optional non-blocking intermediate commits for overlap tests).
- **Uploads while launches are queued** go through a staging buffer plus a queued `copy_rows`, so queue order equals program order without a host wait. Without this, deferred commits would race: the resident forward reuses its one-element RoPE position buffer `at_pg` for several groups in one batch. The test suite exercises this path through the shim; it is counted as `staged-uploads` in `MOB_APPLE_STATS`.
- **`owned_weights()`:** no-copy MTLBuffers alias the mmap pages, so normally it returns nothing. If a no-copy wrap ever fails and falls back to a copy, that weight id is reported so Model can release its mmap pages. On the real run: 0.00 GB backend-owned.

### Batched MTP-verify kernels

- `moe_gate_up_b` / `moe_down_b`: one job = one expert with up to 4 tokens. A call covers up to 8 tokens; experts used by more tokens split into more jobs. Used whenever n_tok ≤ 8; prefill uses the per-token kernels.
- The kernels are **bindless**: the job table holds absolute weight addresses (`MTLBuffer.gpuAddress + off` on Metal, declared through `useResource:usage:`; the host pointer in the shim). So the routed and shared experts of a layer go out as one gate_up + one down dispatch, wherever each expert lives (arena or mmap no-copy buffers).
- Dense matvec already reads each weight once for T ≤ 8 (8-token GEMV).
- Measured MoE byte saving over per-token kernels on real routing: 24 % (k=1), 35 % (k=2), 43 % (k=3).
- `MslBackend::moe_batched = false` switches back for A/B tests.

## DeltaNet head layout (from MA)

The unsloth GGUF stores DeltaNet v-heads in llama.cpp's tiled order, so v-head j uses k-head `j % 16` (GGUF j = r*16 + k corresponds to HF head 2k + r).
- The Metal `deltanet_*` kernels take q and k already expanded to Hv heads by the caller (`Op::DeltaNet`), so they are unaffected.
- `mlx/qwen4_mlx.py` expands by tiling (`% nk`), matching the GGUF order.

## MLX findings

- `mx.load` reads GGUF natively only for Q4_0/Q4_1/Q8_0. Q6_K/Q5_K tensors are cast to f16 (about 70 GB for this model), so **MLX cannot use the UD-Q6_K file as-is**.
- Accuracy on real weights (COSTS.md section 7): ggml Q6_K at 6.56 bpw (rel RMSE 0.0177) beats MLX 6-bit g32 at 8 bpw (0.0201) and g64 at 7 bpw (0.0227).
- MLX options:
  - (1) Requantize from the BF16/FP8 checkpoint to MLX 6-bit g64. That is a different, larger file (+7 %) with lower accuracy; label it as a variant.
  - (2) Run our Q6_K MSL inside MLX with `mx.fast.metal_kernel`, keeping the GGUF bytes.
- Recommendation: keep the native Metal backend as primary; MLX is a reference and fallback.

## Core ML / ANE

Output of `coreml/build_ane.py`, real layer-20 BF16 weights, 6-bit k-means LUT, per 16 channels, macOS15 target. Output goes to `C:\dev\tools\mobile\mc\coreml\`.

| Package | Ops | Weights | Notes |
|---|---|---|---|
| `qwen4_shared_expert_L20_s1.mlpackage` | conv x4, silu, mul, sigmoid; 3 `constexpr_lut_to_dense` | 2.39 MB, 6.07 bpw | LUT rel RMSE 0.030-0.032. The shared gate [1,2048] stays fp16 |
| `qwen4_dn_proj_L20_s64.mlpackage` | (1,C,1,64) inputs; in_proj_qkv 2048→8192, in_proj_z 2048→4096, out_proj 4096→2048 | 25.3 MB, 6.03 bpw | LUT rel RMSE 0.030-0.033 |

- Checked on Linux:
  - The MIL program builds and LUT compression works.
  - The .mlpackage saves and its spec reloads.
  - I/O names, shapes and dtypes, the op inventory, the blob size, and the LUT reconstruction error vs BF16 (from the stored indices and LUT).
- **Not checkable without a Mac**:
  - That predictions run and match numerically.
  - That the ops are actually placed on the ANE rather than falling back to CPU/GPU (Xcode performance report / `MLComputePlan`).
  - Latency.
  - Whether EnumeratedShapes for prefill chunks compile to the ANE.
  - ANE/GPU concurrency and its effect on shared bandwidth.
- Design conclusion:
  - The ANE is not used for decode: it shares the 153 GB/s, and has about 0.1-0.2 ms latency per prediction across 40 layers.
  - It is a prefill helper for dense projections only.
  - 6-bit LUT is less accurate than Q6_K (0.031 vs 0.0205). An 8-bit LUT is the safer choice if the ANE path is enabled.

## macOS deploy (on the Mac)

1. Install Xcode 26 or the Command Line Tools, plus the Metal toolchain component. The user accepts Apple's license.
2. `crates/mob-apple/scripts/build_macos.sh`. This produces `mobile/dist/mob-apple/{bin,lib,msl}`:
   - `lib/mob_kernels.metallib`: Metal 3.2.
   - `lib/mob_kernels_mpp.metallib`: Metal 4 + MPP matmul2d, for the M5 Neural Accelerators.
3. `MOB_METALLIB=dist/mob-apple/lib/mob_kernels_mpp.metallib dist/mob-apple/bin/mob-apple info`. To run the model: `mob-mac -m <Q6_K-00001-of-00002.gguf> --backend metal --profile mba -p "..."`. Without `MOB_METALLIB`, the MSL compiles at runtime; MPP is tried on Metal4+Apple10 and falls back to the baseline if it fails.
4. Wired limit:
   - The default is about 12,124 MiB on 16 GB. Check with `sysctl iogpu.wired_limit_mb` (0 = default) and with `mob-apple info` (recommendedMaxWorkingSetSize).
   - The plan uses the default. To leave more for macOS, pass `MOB_WIRED_LIMIT_MB=10240 mob-apple plan ...`.
   - Raising it (`sudo sysctl iogpu.wired_limit_mb=13312`) is optional, done by the user, and resets on reboot.
5. Calibrate: `mob-apple ssd <gguf> 2520 8`, then compare with COSTS.md section 8.
6. Optional on the Mac: `MOB_APPLE_HOST_KERNELS=1 cargo test --release -p mob-apple` (CPU shim; ucontext is deprecated on macOS but works).

Weights are mmap'd:
- Dense tensors become per-tensor `newBufferWithBytesNoCopy` over the enclosing 16 KiB pages. There are no copies; `MetalDispatcher::copied_bytes()` counts any fallback.
- Experts are read with F_NOCACHE pread into arena slots, so they are not double-cached in the unified buffer cache.

## Compile- or structure-checked only

- `src/metal.rs`: the whole Metal host path, residency set, no-copy buffers, pipeline creation. It passes `cargo check` for aarch64-apple-darwin and was never run.
- The MSL as Metal: it is verified as C++ through the shim, but has not been compiled by `xcrun metal`. Metal-specific details such as address-space qualifiers and simdgroup_matrix layout can still hold surprises.
- The resident path on Metal (one command buffer per sync, staged uploads): logic verified through the shim, Metal-side never run.
- Bindless MoE on Metal: `gpuAddress` in the job table plus `useResource`. Type-checked; needs Metal 3 (Apple7+). The shim proves the job logic, not the Metal pointer semantics.
- `mm_mpp_*` (Metal 4 MPP): written against the documented API, not compiled. The runtime falls back if the compile fails.
- `io.rs` macOS fcntl paths (F_NOCACHE/F_RDAHEAD/F_RDADVISE): type-checked only.
- `scripts/build_macos.sh`: never run.
- Core ML packages: structure only (see above).
- `mob-apple ssd` on this PC measured 0.17-0.24 GB/s for random 840 KiB reads. The Windows path has no F_NOCACHE equivalent and the disk may have been in use by other agents, so these numbers are not representative.

## Needs the user

1. **A Mac** (M5 Air) to run anything Metal, MLX-Metal or Core ML, and to calibrate COSTS.md.
2. **The Apple SDK / Xcode** to link the aarch64-apple-darwin binary and run `xcrun metal`. This needs license acceptance by the user.
3. **Metal Developer Tools for Windows**: the download requires an Apple ID login (302 to idmsa.apple.com), so it was not fetched. The CPU shim replaces it for testing.
4. Optionally `sudo sysctl iogpu.wired_limit_mb=...` on the Mac.

## Requests to MA (mob-core)

- (Done by MA in round 3: device-resident forward, 41 syncs per forward.) Next: device-side routing. The MSL `topk` kernel exists (exact ties, k ≤ 2048), so router softmax + top-k + renorm on the device would remove the per-layer sync, leaving about 2 per forward.
- Earlier request, now done: **a device-resident forward.** Today `Model` downloads after every matvec / MoE call. That is about 470 syncs per forward (276 per token with MTP k=1), which at an estimated 30-60 us each on Metal is 8-17 ms per token, more than half the decode budget.
  - Option A: run norms, rope, DeltaNet, QSA, HC and router through `Backend::op` on device buffers, and sync only for the router top-k result (or do top-k on the device: the `topk` kernel exists) and the final logits.
  - Option B, minimal: an API to enqueue several matvecs on the same input (q/k/v, gate/up, HC down) before one sync.
- `--draft-vocab` for MTP k ≥ 2: each draft step costs a full 0.54 GB lm_head, so deeper drafts lose at the measured d2 acceptance (17 %).

- Provide a `HostBytes` over the GGUF mmap whose owner keeps the mmap alive. `MetalDispatcher::wrap_weight` turns it into a no-copy MTLBuffer.
- The CPU reference's Q8_K activation quantization contributes about 4e-3 rel error. Use exact-f64 comparisons, or loosen tolerances, when checking GPU backends against it.
- Exact QSA selection semantics (current token always included? tail definition?) as doc comments on `Op::QsaIndexerScore` / `Op::QsaAttention`.
