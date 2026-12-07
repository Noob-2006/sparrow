# moe-engine mobile — shared spec (round M-1)

The user's goal: port **our own Rust engine** (not a llama.cpp fork) to two devices. Each device uses all of its vendor's tools and accelerators. Everything is first simulated on this Windows PC, which is the only hardware we have: no phone, no Mac.

| | Galaxy S26 Ultra (Snapdragon 8 Elite Gen 5) | MacBook Air M5 16 GB |
|---|---|---|
| Weights | `unsloth/Qwen4-35B-A3B-GGUF` **UD-IQ3_S** (the fuller IQ3; there is no IQ3_M) | **UD-Q6_K** |
| GGUF part 1 (main model) | 18.29 GB | 29.19 GB |
| GGUF part 2 (Engram table) | 11.52 GB, IQ4_NL | 21.76 GB, Q8_0 |
| Extras | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB), `mmproj-F16.gguf` (0.9 GB) | same |
| Context | **128K** | **256K** |
| Speed target (simulated) | **40 tok/s** decode | **60–80 tok/s** decode |
| Accelerators | Oryon CPU (NEON/i8mm/SME if present), Adreno GPU (OpenCL), Hexagon NPU (QNN/QAIRT HTP, HVX/HMX) | M5 CPU (NEON/AMX-SME), GPU (Metal, incl. the M5 "Neural Accelerators" tensor ops), ANE (Core ML), MLX |

- **Model files:** they live in `C:\dev\moe-engine\mobile\models\` (download in progress, lead-owned).
- **Reference checkpoint:** the FP8/BF16 checkpoint is at `D:\models\Qwen4-35B-A3B-FP8`.
- **Model architecture:** read `C:\dev\moe-engine\SPEC.md` §2 and the "Checkpoint facts" section, which list the verified facts. The working CUDA implementation in `crates/moe-core` is the algorithmic reference: it is HF-verified for DeltaNet, QSA, hyper-connections, MoE, PLE/Engram and MTP.

**The user decided:**
- Keep the specified quants even if the speed targets are missed, and report the real numbers and the gap honestly. Do not silently downgrade a quant. An *additional* variant is allowed only if it is clearly labelled as additional.
- Work in parallel with the PC engine's goal of 90 tok/s at 1M context, which agents M1 and M5 are pursuing in `crates/`.

## 0. Core design rule (user-confirmed, Colibri-style)
**Flash/SSD is the home of everything: all weights, the Engram table and cold KV. RAM holds only what is needed right now:** the dense weights every token touches, a bounded expert cache filled on demand and by router/MTP prefetch, the Engram row cache, the hot KV window and runtime buffers. Nothing is preloaded wholesale. Every build reports peak RSS and the resident breakdown per category against the device budget.

## 1. Physics first (everyone must respect this)
- **Neither model fits in RAM.**
  - S26U has 12 GB (16 GB on some SKUs), and Android gives one app maybe 6–9 GB.
  - MBA has 16 GB, and macOS lets the GPU wire about 75% of it.
  - So the experts stream from flash (UFS 4.x / Apple SSD), with a RAM expert cache, router/MTP-driven prefetch, and the Engram table on flash. This is the same design as the PC engine, one tier down.
- **The decode ceiling is set by bytes moved per token.** For each device, compute and report:
  - bytes of active dense weights + routed experts per token;
  - cache hit rate × RAM bandwidth;
  - miss rate × flash bandwidth (random reads of ~1–3 MB);
  - Engram reads;
  - KV reads at the target context;
  - MTP acceptance.
- **Any number reported as "simulated tok/s" must come from the simulator described in §4, calibrated against published real-device measurements, never from wishful math.**
- **Allowed speed levers:**
  - MTP speculative decoding;
  - expert-cache policy and prefetch;
  - an expert-miss policy, which is ON only if measured.
    - Example: substitute the cached expert with the next-best router score, or drop a low-weight miss and renormalize. Report the quality cost (KL / top-1 agreement vs exact) next to the speed.
    - Always also report the exact (no-substitution) number.
  - KV compression: FP8/INT8/INT4 KV, sparse QSA budget, offloading cold KV to flash;
  - NPU/GPU/CPU split.

## 2. Layout and ownership
Mobile code lives in a **separate cargo workspace**, `C:\dev\moe-engine\mobile\`. It must not break `cargo check` of the PC workspace.

```
mobile/
  Cargo.toml          workspace (members = ["crates/*"]); lead creates it, agents may add their crate
  MOBILE_SPEC.md      this file (lead-owned)
  models/             GGUF files (lead)
  crates/
    mob-core/         MA: portable engine (types, Backend trait, model graph, expert store, KV, MTP, CLI)
    mob-gguf/         MA: GGUF reader + quant formats + CPU kernels (scalar, AVX2, NEON)
    mob-android/      MB: Android build, Adreno OpenCL backend, Hexagon/QNN backend, app/CLI packaging
    mob-apple/        MC: macOS build, Metal backend, MLX path, Core ML/ANE path, app/CLI packaging
    mob-sim/          MD: device profiles, performance simulator, constrained emulation harness, final report
  tools/              per-agent tool installs go to C:\dev\tools\mobile\<agent>\ (not here)
  DEVICES.md          MD: device facts with sources
  REPORT.md           MD + lead: final results
```

**Rules:**
- **Ownership:** edit only your own crate(s) and files. To change another agent's crate, send a request to the lead.
- **Python:**
  - Never run pip in `C:\dev\moe-engine\.venv`.
  - If you need Python packages (coremltools, gguf, mlx...), create your **own** venv, `C:\dev\tools\mobile\<agent>\venv`, or a venv inside WSL.
- **No git commits.**
- **Licenses and logins:**
  - Never accept a license, EULA or terms on the user's behalf. That means no `yes | sdkmanager --licenses`, no click-through, and no account creation or login.
  - Only download tools that are available as direct downloads without a login or click-through: GitHub releases, PyPI, crates.io, apt in WSL, and public direct URLs.
  - If something you need is gated, write it in your report under "needs the user" and continue with the best open alternative.
- **Big-resource lock:**
  - Before running anything that uses more than 8 GB RAM, more than 4 GB VRAM, or sustained full-GPU load, take the advisory lock.
  - To take it: create `C:\dev\moe-engine\.locks\big.lock` exclusively, containing your agent name and a timestamp. Delete it when done.
  - If it exists and is younger than 90 min, wait and retry. The PC agents M1 and M5 benchmark the real model, which uses about 40 GB RAM.
  - Keep any single run under 60 min.
- **Build target dirs:** `C:\dev\moe-engine\mobile\target\<agent>`, i.e. one CARGO_TARGET_DIR per agent.
- **Environment:**
  - `C:\dev\moe-engine\env.ps1` gives MSVC, CUDA, cargo and cmake.
  - WSL `Ubuntu-26.04` exists and has the RTX 4060 Ti (CUDA works in WSL). It has no qemu yet, so install it with apt if you need it. `sudo` may need a password: if it does, use user-space alternatives and report.

## 3. Shared interface (MA publishes it in mob-core first; others code against it)
MA must land these in `mob-core` **within its first working hour** and then message the lead. Before that, other agents work on their kernels and tools and adapt afterwards.

```rust
// mob-core::quant
pub enum QType { F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, /* ...whatever the two GGUFs contain */ }
pub struct QTensorView<'a> { pub qtype: QType, pub shape: [usize; 2] /* rows=out, cols=in */, pub data: &'a [u8] }

// mob-core::backend — one implementation per accelerator (cpu, opencl, qnn, metal, mlx, coreml)
pub trait Backend: Send {
    fn name(&self) -> &str;
    fn caps(&self) -> BackendCaps;                       // supported qtypes per op, max buffer, unified memory?
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf>;   // device-local / host-shared / unified
    fn upload(&self, dst: &Buf, off: usize, src: &[u8]) -> Result<()>;
    fn download(&self, src: &Buf, off: usize, dst: &mut [u8]) -> Result<()>;
    // core ops the engine needs; a backend may return Unsupported and the scheduler falls back
    fn matvec(&self, w: &WeightRef, x: &Buf, y: &Buf, n_tok: usize) -> Result<()>;     // quantized weight × activations
    fn moe_experts(&self, jobs: &[ExpertJob], x: &Buf, y: &Buf) -> Result<()>;          // gate/up/silu*mul/down, weighted accumulate
    fn op(&self, op: &Op, args: &[&Buf]) -> Result<()>;   // rmsnorm, rope/mrope, deltanet step/chunk, qsa indexer/attn, hc mix, softmax, topk...
    fn sync(&self) -> Result<()>;
}
// mob-core::store — flash-backed expert store with a RAM byte budget, LFU+decay cache, async prefetch queue,
// fed by router logits + MTP draft routing; same policy family as crates/moe-cache.
// mob-core::kv — QSA KV with configurable dtype (f16/fp8/int8/int4) and tiers RAM→flash; DeltaNet state is constant size.
// mob-core::profile — DeviceProfile { name, ram_budget, flash_read_gbps, flash_iops_lat_us, mem_bw_gbps, cpu/gpu/npu throughput per qtype... }
```

The CPU backend in `mob-core`/`mob-gguf` is the **reference**. Every accelerator backend is tested op by op against it, and the CPU engine is tested against `llama.cpp` (it is binary-only at `C:\dev\tools\llama.cpp-b13030`; use `llama-cli`/`llama-perplexity`/the logits dump) and/or the HF FP8 reference.

## 4. "Simulation on this PC" — what counts
1. **Functional correctness**
   - **CPU engine:** runs the real IQ3_S and Q6_K GGUFs on x86 (AVX2) and produces the same tokens and logits as llama.cpp, within quant tolerance.
   - **NEON kernels:** built for `aarch64-unknown-linux-gnu` and run under qemu-user in WSL against the scalar reference. Use the Android NDK target for the Android binary itself.
   - **OpenCL (Adreno) kernels:** run on the PC's OpenCL (NVIDIA OpenCL, or PoCL CPU), with Adreno-only extensions behind fallbacks.
   - **QNN/HTP:** use the x86_64 HTP emulation libraries if QAIRT is freely downloadable. Otherwise the code is compile-checked only, and this is reported.
   - **Metal:**
     - Write the MSL kernels so they also compile as host C++ through a small shim of address-space macros and a per-thread loop. That executes the same kernel source on the CPU for correctness.
     - MLX paths run in WSL with the MLX CUDA or CPU backend.
     - Core ML: models are produced with coremltools, structure-validated, and given numerical checks where coremltools allows it on Linux.
2. **Performance simulation (MD owns it)**
   - **Trace-driven simulator** with these inputs:
     - real routing traces (record them with the CPU engine or the PC engine on real prompts at depth);
     - MTP acceptance traces;
     - Engram access traces;
     - device profiles from DEVICES.md (with sources);
     - per-op cost models.
   - **Simulator outputs:** decode and prefill tok/s and time breakdown, cache hit rate, flash traffic, memory peak, thermal-sustained versus burst.
   - **Calibration:** the simulator must reproduce **published real measurements** on the same or adjacent devices (e.g. llama.cpp/MLX numbers for dense and MoE models on 8 Elite / 8 Elite Gen 5 and M4/M5) within a stated error. Report the calibration table.
   - **Constrained emulation:** run the real CPU engine on this PC with:
     - the RAM budget of the device;
     - expert reads from NVMe throttled to the device's flash bandwidth and latency;
     - the thread count matched.
     
     This validates the cache and prefetch logic, and the hit rate the simulator assumes.
3. **Final numbers** go into `mobile/REPORT.md`, one table per device:
   - simulated tok/s at short context and at the target context (128K / 256K): exact, and with each optional lever;
   - prefill;
   - memory;
   - versus target.

## 5. Agents
- **MA — core** (mob-core, mob-gguf): GGUF reader, all quant kernels (scalar, AVX2, NEON), the Qwen4 graph on the CPU backend, flash expert store and prefetch, KV compression, MTP, CLI `mob`. Parity with llama.cpp.
- **MB — Android** (mob-android): toolchains, Adreno OpenCL backend, Hexagon (QNN HTP / HVX) backend, NDK build of `mob` for arm64-v8a, a minimal Android app/CLI package, UFS-oriented IO (O_DIRECT / io_uring if allowed), big.LITTLE thread pinning.
- **MC — Apple** (mob-apple): Metal backend (incl. M5 tensor ops if documented), MLX path, Core ML/ANE path for dense/attention parts, macOS build files (`cargo check --target aarch64-apple-darwin` at least), a SwiftPM or Xcode-less CLI package, unified-memory zero-copy design, F_NOCACHE / F_RDADVISE IO.
- **MD — simulator** (mob-sim, DEVICES.md, REPORT.md): device research with sources, simulator, calibration, constrained-emulation harness, final report.

**Definition of done:**
- Every agent's tests pass, with outputs quoted in its report.
- Everything not verified is listed explicitly.
- The NOTES.md in each crate says how to build, run and test it.
