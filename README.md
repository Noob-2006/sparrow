# sparrow

From-scratch inference engine for **Qwen4-35B-A3B** (MoE, 256 experts, top-8):

- **PC engine** (`crates/`): Rust + CUDA + C++. FP8 GEMM, CUDA graphs, experts split across GPU and CPU, MTP speculative decoding, tiered KV up to 1M+ context, vision input.
- **Mobile ports** (`mobile/`): Colibri-style. Weights stay on flash; RAM holds only the working set.
  - Galaxy S26 Ultra (UD-IQ3_S): Adreno OpenCL, QNN HTP.
  - MacBook Air M5 (UD-Q6_K): Metal, Core ML.
  - Results: see [mobile/REPORT.md](mobile/REPORT.md).

## Setup (Windows, PC engine)

1. Install Rust, VS 2022 Build Tools (C++), and CUDA 13.5.
2. Get the checkpoint `Qwen/Qwen4-35B-A3B-FP8`. Put it in `models/Qwen4-35B-A3B-FP8`, or point `MOE_MODEL_DIR` at it.
3. If your paths differ from the defaults, copy `env.local.example.ps1` to `env.local.ps1` and edit it. It is git-ignored.
4. Load the build environment in PowerShell, then build:

```powershell
. .\env.ps1
cargo build --release -p moe-engine
```

Defaults are relative to the repo: `models/`, `fast/` (NVMe tier) and `.venv/` (Python, used only for reference checks).

## Mobile

The mobile engine is a separate workspace:

```powershell
cd mobile
cargo build --release -p mob-core
```

GGUF files go in `mobile/models/`. For Android, set `ANDROID_NDK_ROOT` and `QNN_SDK_ROOT`, then run `mobile/crates/mob-android/scripts/build-android.sh`. Neither SDK is bundled: read their licenses yourself.
