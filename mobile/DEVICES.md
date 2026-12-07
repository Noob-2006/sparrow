# DEVICES.md: device facts for the mobile simulator (owner: MD)

Every number below has a source URL and a confidence level:
- **H**: official spec, or a direct measurement article.
- **M**: reputable review, benchmark thread or paper.
- **L**: forum post, rumour, or a value I derived.

Derived values are marked "derived" and show the arithmetic. The IDs (S1, A3, …) are what `crates/mob-sim/data/devices.json` cites.

**How the sources were collected (2026-12-06/07):**
- Research was done through web search and fetch tools. Some pages (MacRumors forums, some Notebookcheck pages, GSMArena) returned 403 or 402, so a few values come from search snippets. Those are marked as snippets.
- Exact digits were read from fetched page summaries, so spot-check anything that carries weight.

---

## 0. Model facts (from the GGUF headers, not from the web)

Parsed by `crates/mob-sim/tools/gguf_layout.py` and `layout_summary.py`. The outputs are `crates/mob-sim/data/layout_UD-Q6_K.json` and `layout_UD-IQ3_S.json`.

**Header sources:**
- **Q6_K:** the lead's partial download in `models/.cache/huggingface/download/UD-Q6_K/*.incomplete`. The header is complete; I checked the data offsets against the ggml block table.
- **IQ3_S:** `models/headers/Qwen4-35B-A3B-UD-IQ3_S-0000{1,2}-of-00002.gguf.head`, the first 32 MB of each part.

| | UD-IQ3_S (S26U) | UD-Q6_K (MBA) |
|---|---|---|
| Part-1 file size (HF tree) | 18,288,935,008 B | 29,186,981,984 B |
| Routed experts (40 layers × 256) | 15.52 GB. gate/up are IQ3_XXS/IQ4_XS, down is IQ3_S/Q4_K (mixed per layer) | 25.28 GB. gate/up are Q5_K, down is Q6_K (mixed per layer) |
| Bytes per expert (gate+up+down) | 1.25–1.70 MB | 2.30–2.58 MB |
| Routed experts read per token (8 × 40) | 0.485 GB | 0.790 GB |
| Non-expert layer weights read per token | 1.501 GB (attn_qkv_gate/ssm_out Q5_K, attention Q6_K, hc Q8_0, routers F32 2 MB/layer, PLE proj BF16) | 2.016 GB (mostly Q8_0) |
| lm_head (+ output_hc) | 0.421 GB (Q6_K) | 0.545 GB (Q8_0) |
| **Dense read per token** | **1.92 GB** | **2.56 GB** |
| token_embd (row gather, 1 row per token) | 0.35 GB, 1408 B per row | 0.42 GB, 1680 B per row |
| MTP layer (blk.40): dense / per expert | 33.8 MB / 1.77 MB | 59.5 MB / 3.34 MB (Q8_0) |
| Engram table (`per_layer_token_embd` [128 × 160,003,584], part 2) | IQ4_NL, 72 B per row, 11.52 GB | Q8_0, 136 B per row, 21.76 GB |
| Engram rows per token | 16 (2 orders × 8 heads) | 16 |

**Architecture, from the GGUF KV header (`qwen4exp.*`):**
- 41 blocks (40 + MTP). Hidden size 2048.
- **QSA layers 3, 7, …, 39:** 2 kv heads × 256, so 1024 KV elements per token per layer, about 10 KB per token at fp8 across 10 layers. Indexer keys are 128-dim, compress ratio 4, top_k 2048.
- **DeltaNet state:** 30 × 32 × 128 × 128 × fp32 = 62.9 MB, plus conv 2.9 MB. It is read and written every forward pass.

**MTP acceptance**, measured by MD with the PC engine (`target\m1\release\moe.exe`, greedy, FP8 PC model; confidence: medium, since these are the PC weights, not the GGUF quant).
- Adaptive spec (`--spec 3`, 4 prompts × 2000 tokens, `crates/mob-sim/data/traces/*.spec3.log`): depth-1 acceptance 0.698 (essay), 0.870 (code), 0.604 (zh), 0.950 (math), pooled 3402/4434 = 0.767. The adaptive policy rarely drafted deeper (depth-2 sample 34/86 = 0.40), so this run cannot measure deep acceptance.
- Fixed k=3 (`--spec 3 --fixed-k`, 4 prompts × 600 tokens, `*.fixedk3.log`), accepted/attempted per depth:

  | prompt | depth 1 | depth 2 | depth 3 | tokens/forward |
  |---|---|---|---|---|
  | essay | 160/206 | 123/206 | 109/206 | 2.88 |
  | code | 190/252 | 108/252 | 49/251 | 2.37 |
  | zh | 164/248 | 103/248 | 84/247 | 2.41 |
  | math | 197/242 | 119/241 | 41/241 | 2.47 |

  Pooled conditional acceptance: depth 1 711/948 = **0.75**; depth 2 453/711 = **0.64**; depth 3 283/453 = **0.62**. About 2.5 tokens per verify pass at k=3.
- The simulator default is `[0.75, 0.64, 0.62]` (fixed-k). It replaces the earlier `[0.767, 0.40, 0.35]`, which came from the adaptive run's small depth-2 sample.

---

## Galaxy S26 Ultra (Snapdragon 8 Elite Gen 5 for Galaxy)

### S1. RAM per SKU
- **SKUs:** 12 GB/256 GB, 12 GB/512 GB, 16 GB/1 TB (US).
  - https://www.notebookcheck.net/Blocks-prying-eyes-Samsung-Galaxy-S26-Ultra-review.1278349.0.html — H
  - UL lists 12288 / 16384 MB: https://benchmarks.ul.com/hardware/phone/Samsung+Galaxy+S26+Ultra+review — H
- **12 GB/1 TB SKU in some regions:** https://m.gsmarena.com/samsung_galaxy_s26_ultra-14320.php — L (search snippet; the page was paywalled)
- **RAM type:** LPDDR5X 10.7 Gbps (Micron): https://www.gsmarena.com/the_galaxy_s26_ultras_ram_is_out_and_it_disappoints-news-68969.php — L (leak). The SoC supports LPDDR5X at 5300 MHz (≈10.6 Gbps), up to 24 GB: https://heise.de/-10668204 — H

### S2. Usable app memory (Android lmkd reality)
- **Memory available to a model process, measured under Termux on stock Android** (BigMoMo Table 1, https://arxiv.org/html/2609.14643) — H:
  - 16 GB OnePlus 15 (8 Elite Gen 5): **11.52 GB**
  - 12 GB OnePlus Ace 5: **6.00 GB**
  - 24 GB OnePlus 13: 18.23 GB
- **PowerInfer-2's "max memory an app can occupy"** (with mlock, root): 16 GB phone 11 GB, 24 GB phone 19 GB. https://arxiv.org/html/2406.06282v3 — H
- **Clean file-backed mmap pages are reclaimable.** lmkd kills are driven by pressure (PSI), not by a fixed cap. A working set larger than RAM thrashes instead of being killed. https://dev.to/cfournel/running-an-llm-on-an-android-phone-memory-is-the-whole-problem-15go — M
- **gpt-oss-20b (about 12 GB) failed or crashed on 16 GB phones** (OnePlus 12, Z Fold7): https://www.techno-edge.net/article/2025/08/27/4554.html — M
- **No explicit Samsung lmkd threshold was found.**
- **Simulator values** (derived, L; One UI is assumed about 0.5 GB heavier than OxygenOS):
  - 12 GB SKU: `ram_usable_gb = 6.0`. Swept from 3 to 13 GB.
  - 16 GB SKU: `ram_usable_gb = 11.0`.

### S3. Memory bandwidth
- **Theoretical:** 4 × 16-bit LPDDR5X-10667, so **84.8 GB/s**. https://www.notebookcheck.net/Qualcomm-Snapdragon-8-elite-gen-5-for-galaxy-processor-benchmarks-and-specs.1271123.0.html — M (the same page also lists "LPDDR5x 4800", which conflicts)
- **"Up to 78 GB/s":** BigMoMo, https://arxiv.org/html/2609.14643 — M
- **Measured STREAM-style bandwidth for 8 Elite Gen 5:** not found.
- **8 Gen 3 proxy:** 68 GB/s theoretical, 61.9 GB/s achievable. One unit alone reaches 40–45 GB/s (GPU 43.3); GPU + NPU together reach 59.5 GB/s. HeteroLLM, https://arxiv.org/html/2501.14794v2 — H
- **Decode-implied bandwidth** (derived, L): Genie Llama-3.1-8B w4a16 at 13.0 tok/s × about 4.3–4.6 GB/token gives **56–60 GB/s**.
- **Simulator values** (calibrated: C8, C9, C10 in REPORT.md):
  - NPU `bw_eff` 0.74 → 62.7 GB/s.
  - CPU 0.54 → 45.8 GB/s.
  - GPU (OpenCL) 0.55. This is an assumption; no Adreno llama.cpp data was found.

### S4. Hexagon NPU memory paths (8 Gen 3 proxy)
- **T-MAN, OnePlus 12** (https://arxiv.org/html/2511.11248) — H:
  - DMA DDR → VTCM: 59 GB/s.
  - l2fetch: 26–32 GB/s.
  - HVX vector loads: 5–20 GB/s.
- **VTCM:** 8 MiB (v79/v81). https://arxiv.org/html/2609.06551v1 — H

### S5. Flash (UFS)
- **UFS 4.0 on every S26U SKU**, including 1 TB; Samsung denied UFS 4.1 reports. https://www.sammobile.com/news/what-ufs-version-galaxy-s26-storage/ — H
- **AndroBench, S26U 256 GB** (Notebookcheck review above) — H:
  - Sequential read **3626 MB/s**.
  - Random 4 KB read **513 MB/s** (about 125 K IOPS; queue depth not stated).
  - Sequential write 1659 MB/s.
- **S25 Ultra, PCMark Storage 2.0:** sequential read 2834 MB/s; random read **60 MB/s**, about QD1 4 KB, about 68 µs per read. https://benchmarks.ul.com/hardware/phone/Samsung+Galaxy+S25+Ultra+review — H
- **UFS 4.0 by block size, OnePlus 12** (PowerInfer-2) — H:
  - Random **512 KB: about 3.5 GB/s**.
  - Sequential at 512 KB or more: about 4 GB/s.
  - 4 KB random: about 1 GB/s within a 128 MB range.
  - Single command queue; multi-core submission costs up to 40%.
- **Queue depth 2 reaches 95% of peak grouped-read bandwidth** (OnePlus 15, UFS 4.1, EStream): https://arxiv.org/html/2609.06551v1 — H
- **Random 1–4 MB reads:** not measured anywhere. Derived (L): about 3.4–3.6 GB/s, near the interface ceiling.
- **Simulator values:**
  - `peak 3.6 GB/s`.
  - `op_overhead 6.85 µs`, fitted so that 4 KB at depth gives 0.51 GB/s and 512 KB gives 3.45 GB/s. The unit test `flash_overhead_matches_measured_ufs_points` checks both.
  - `qd1_lat 68 µs`.

### S6. CPU
- **Cores:** 2 × Oryon Gen 3 Prime at 4.74 GHz + 6 × Performance at 3.62 GHz. https://benchmarks.ul.com/hardware/phone/Samsung+Galaxy+S26+Ultra+review — H
- **Caches:** 12 MB L2 per cluster + 8 MB SLC. heise / Notebookcheck — M
- **ISA:**
  - Armv9 with SVE and **SME (not SME2)**: https://heise.de/-10668204 — M/H. TechInsights calls it "Oryon with SME1": https://www.techinsights.com/ko/node/61041 — M
  - Qualcomm Matrix Extension (QMX, "SME-compatible", INT8/BF16) is used through KleidiAI in llama.cpp. https://www.qualcomm.com/developer/blog/2026/04/llama-models-acceleration-on-cpu-qmx — H
  - i8mm / dotprod: not explicitly confirmed (L, very likely present).
- **QMX vs NEON** (same blog, no absolute numbers) — H:
  - Q8, 1 thread: TTFT 2.9×, decode 1.5×.
  - Q8, 4 threads: decode 1.05×.
  - That means decode with several threads is bandwidth-bound.
- **Measured CPU GEMV GB/s:** not found. The 8 Elite proxy Llama-2-7B Q4_0 at 12.8 tok/s × 3.49 GB gives about 45 GB/s (derived, C10).

### S7. GPU / NPU throughput
- **Adreno 840:** 3 slices, 1536 ALUs, about 3.7–4.0 TFLOPS FP32, clocked at 1.3 GHz in the S26U.
  - https://www.cpu-monkey.com/en/igpu-qualcomm_adreno_840 — L/M
  - Clock from the Notebookcheck review — M
  - 18 MB on-chip HPM: https://www.ithome.com/0/885/681.htm — M
- **Hexagon (v81):**
  - Qualcomm states no TOPS figure (https://www.hackster.io/news/qualcomm-says-it-will-bring-ai-everywhere-with-its-latest-snapdragon-chips-9386201e7060 — H). "37% faster than 8 Elite" (heise — H, vendor claim).
  - Third-party figures of 80–100 TOPS — L.
  - Precisions: INT2 to FP16.
  - 8 Gen 3 proxy: 34 TOPS INT8, about 10 TFLOPS FP16 achieved (HeteroLLM — H).
- **Simulator value:** NPU prefill `tflops_eff` 6.0, calibrated on EStream (P4, P5).

### S8. Real LLM benchmarks (8 Elite Gen 5 / 8 Elite)

| # | Model (dense/MoE), quant | Device / backend | Context | Prefill tok/s | Decode tok/s | Source | Conf. |
|---|---|---|---|---|---|---|---|
| 1 | Llama-3.1-8B dense, w4a16 | 8 Elite Gen 5, Genie NPU | 4K | – | **13.04** (8 Elite: 13.05) | https://huggingface.co/qualcomm/Llama-v3.1-8B-Instruct | H (vendor) |
| 2 | Llama-3.2-3B dense, w4a16 | 8 Elite Gen 5, Genie | 4K | – | **28.2** (8 Elite 26.5) | https://huggingface.co/qualcomm/Llama-v3.2-3B-Instruct | H (vendor) |
| 3 | Qwen3-4B dense, w4a16 / llama.cpp q4_0 | 8 Elite Gen 5 | 4K / 512 | – | 28.6 (Genie) / 21–22.5 (llama.cpp, 512 ctx) | https://huggingface.co/qualcomm/Qwen3-4B | H (vendor) |
| 4 | Qwen3-8B dense, w4a16 | 8 Elite Gen 5, GenieX-QAIRT | 4K | – | 16.1 | https://huggingface.co/qualcomm/Qwen3-8B | M (snippet) |
| 5 | Gemma-4-E2B, LiteRT-LM | **S26 Ultra** GPU / CPU | – | 3808 / 557 | 52 / 47 | https://developers.google.com/edge/litert-lm/models/gemma-4 | H |
| 6 | Gemma-4-E4B, LiteRT-LM | **S26 Ultra** GPU / CPU | – | 1293 / 195 | 22 / 18 | same | H |
| 7 | Llama-2-7B dense, pure Q4_0 | OnePlus 13 (8 Elite), llama.cpp CPU 6 threads | short | – | **12.8** | https://huggingface.co/imi2/llama-2-7b-chat-pure-Q4_0-gguf | M |
| 8 | **Qwen3-30B-A3B MoE, Q4_0, experts streamed from UFS** (17.2 GB vs 11.52 GB available) | OnePlus 15 (8 Elite Gen 5), llama.cpp + Hexagon | short | – | BigMoMo 304 ms TPOT (3.3 tok/s); SD-OnDemand 980 ms (1.0) | https://arxiv.org/html/2609.14643 | H |
| 9 | **Qwen3-30B-A3B MoE, Q4_0, prefill with streamed experts** | OnePlus 15, Hexagon v81 (EStream) | 1K / 4K | **212 / 599** (TTFT 4.84 / 6.84 s, 1.5–1.9 GiB peak) | – | https://arxiv.org/html/2609.06551v1 | H |
| 10 | Mixtral-8×7B MoE (25.4 GB), streamed | OnePlus 15, EStream | 1K–4K | 144–302 | – | same | H |
| 11 | gpt-oss-20b MoE (12.2 GB) | ROG Phone 9 Pro (8 Elite, 24 GB), Ollama CPU | short | – | 2–3 | https://www.androidauthority.com/i-installed-gpt-oss-on-my-phone-3584439/ | M |
| 12 | Qwen3.6-35B-A3B MoE (21 GB), expert streaming | "12 GB Android phone" (SoC not stated) | – | – | 5–6 | https://github.com/Helldez/BigMoeOnEdge | L |
| 13 | TurboSparse-Mixtral-47B, 50–75% FFN on flash | OnePlus 12 (8 Gen 3), PowerInfer-2 | – | – | 11.68 (19 GB available) / 2.13 (7 GB) | https://arxiv.org/html/2406.06282v3 | H |
| 14 | Gemma-4-E2B INT4 | S25 Ultra (8 Elite) NPU / GPU / CPU | – | – | 42–45 / 25 / 4–6 | https://dev.to/jdshah/what-i-learned-benchmarking-the-same-llm-on-my-phones-npu-gpu-and-cpu-4c80 | M |

**Not found:**
- llama.cpp OpenCL (Adreno 840) pp/tg tables.
- MLC, MNN, ExecuTorch or PowerServe numbers for 8 Elite Gen 5.

### S9. Thermal: sustained vs burst
- **3DMark stress stability, S26U** (Notebookcheck) — H:
  - Wild Life 51.4%.
  - WL Extreme 54%.
  - Solar Bay 54.2%.
  - Steel Nomad Light 57.5%.
- **Other S26U stress figures:**
  - UL: Steel Nomad Light 67% — H.
  - HotHardware: Wild Life 69% — M (snippet).
- **8 Elite, 15-minute LLM stress** (https://arxiv.org/html/2606.27906) — H:
  - The CPU path reached 82 °C and throttled; latency rose 1.3–2.1×.
  - The NPU path stabilised at 66 °C.
- **Simulator value:** `sustained_factor 0.80` for NPU decode (derived, L).
  - Decode is DRAM-bound, so it loses less than GPU stress tests.
  - The NPU runs cooler.
  - The CPU path would be about 0.6.
  - `sustained_flash_factor 0.90` is an assumption: UFS throttling was not measured.

---

## MacBook Air M5, 16 GB

### A1. Memory bandwidth
- **Theoretical:** LPDDR5X-9600 on a 128-bit bus, **153.6 GB/s**. Apple states 153 GB/s, 28% above M4's 120 GB/s.
  - https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/ — H
  - https://machinelearning.apple.com/research/exploring-llms-mlx-m5 — H
  - https://en.wikipedia.org/wiki/Apple_M5 — M
- **Measured CPU STREAM:** M5 Air 142 GB/s (93%); M4 Air 113 GB/s. https://www.mindstudio.ai/blog/m5-macbook-air-local-ai-performance — L/M
- **Decode-implied GPU bandwidth** (derived, L): llama.cpp LLaMA-7B on M5 gives 122 GB/s with Q4_0 and 132 GB/s with Q8_0, that is **80–86% of peak**.
- **Simulator value:** GPU `bw_eff 0.80`, calibrated on C1; C2 and C3 are checks.

### A2. GPU wired limit (macOS)
- **mlx-lm on a 16 GB M4 mini reports "max recommended size" 10922 MB**, exactly 2/3 of 16384 MiB. https://github.com/ml-explore/mlx-lm/issues/644 — M
- **The default is 66–75% depending on RAM.** 75% applies to larger Macs. https://github.com/ml-explore/mlx-lm/issues/883 — M
- **`iogpu.wired_limit_mb`:**
  - 0 means the system default. Raising it needs `sudo sysctl`.
  - MLX refuses a wired limit above the system limit: https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html — H
  - Guides suggest about 11264 MB on 16 GB machines: https://llmconfigurator.com/en/guides/troubleshooting/increase-metal-vram-limit-apple-silicon — L
- **Simulator values:**
  - `ram_usable_gb 10.7` (default).
  - A lever row "12.5 GB raised via sysctl", which needs the user's sudo.
  - A sweep from 8 to 14 GB.

### A3. SSD (MBA M5)
- **No 256 GB M5 Air SKU exists;** the line starts at 512 GB.
- **512 GB (AP0512Z, PCIe 4.0), Blackmagic:** read **6473 MB/s**, write 6559. https://www.notebookcheck.net/Insane-performance-and-efficiency-without-fans-Apple-MacBook-Air-13-M5-Entry-Review.1242707.0.html — H
- **1 TB (AP1024Z), AmorphousDiskMark** (https://sixcolors.com/post/2026/03/m5-macbook-air-review-not-just-more-of-the-same-the-same-but-more/) — M/H:
  - SEQ1M Q8 7123 MB/s read; SEQ1M Q1 6913.
  - RND4K Q64 **1205 MB/s (about 294 K IOPS)**.
  - RND4K Q1 **75.2 MB/s (about 55 µs per read)**.
- **1 TB 15-inch, Blackmagic:** 6728–6783 MB/s. https://www.tomsguide.com/computing/macbooks/macbook-air-m5-review — M
- **2 TB:** not found.
- **1–4 MB random reads:** not measured anywhere. Derived (L): 5–7 GB/s at QD ≥ 4.
- **M4 Air, for calibration:**
  - 512 GB: SEQ1M Q8 3498 MB/s.
  - 256 GB: Blackmagic 2833 MB/s.
  - Same Six Colors and Notebookcheck pages.
- **Simulator values** (512 GB base):
  - `peak 6.5 GB/s`.
  - `op_overhead 2.77 µs`, fitted to 294 K IOPS at 4 KB.
  - `qd1_lat 55 µs`.

### A4. CPU
- **Cores:** 4 P + 6 E, or 3 + 6 in the binned SKU. P-cores reach 4.6 GHz.
  - Wikipedia, Six Colors — H/M
  - Notebookcheck — H/M
- **Power:** about 24 W PL2, about 9 W sustained.
- **ISA:** ARMv9.2-A with **SME2**.
  - QEMU/Linaro HVF patches: "M4/M5 Macs support SME2". https://patchew.org/QEMU/20260227-sme2-hvf-v5-0-1c60a92910c8@linaro.org — M
  - SME2p1: L.
  - i8mm / bf16: assumed from M4 (L).
- **M4 SME measured:** 1947 GFLOPS FP32 on one P-core FMOPA; above 2.3 TFLOPS achievable per P-cluster (the unit is shared per cluster). https://arxiv.org/pdf/2409.18779 — H
- **M5 SME TFLOPS:** not found.
- **CPU GEMV:** bandwidth-bound, at most about 140 GB/s (derived from STREAM, L).

### A5. GPU / Neural Accelerators / ANE
- **GPU:** 10 cores (8 on the base Air), each with a Neural Accelerator. Apple claims more than 4× M4's peak GPU AI compute (Apple newsroom — H, claim).
- **FP32:** about 4.1–4.2 TFLOPS, derived from 10 × 128 lanes × 2 × 1.6 GHz (L). https://flopper.io/gpu/apple-m5 — L
- **Neural Accelerator matmul measured on A19** (5 cores): FP16 7.5 TFLOPS, INT8 13.5 TOPS. That projects to about 15–17 TFLOPS FP16 on a 10-core M5 (derived, L). https://tzakharko.github.io/apple-neural-accelerators-benchmark — M
- **ANE:** 16 cores, 42 TOPS (Wikipedia — L/M; Apple gives no figure).
- **MLX prefill (TTFT) speedup vs M4:** 3.3–4.1×. Decode speedup: 1.19–1.27×, which matches the bandwidth ratio. Apple MLX blog — H
- **Simulator value:** GPU prefill `tflops_eff 9.7`, calibrated on P1 (llama.cpp pp512).

### A6. Real LLM benchmarks (M5 / M4 / adjacent)

| # | Model (dense/MoE), quant | Chip / RAM / framework | Context | Prefill tok/s | Decode tok/s | Source | Conf. |
|---|---|---|---|---|---|---|---|
| 1 | LLaMA-7B dense Q4_0 / Q8_0 | **M5** 10-core GPU, llama.cpp Metal | pp512 / tg128 | 722.8 / 715.4 | **31.88 / 18.42** | https://github.com/ggml-org/llama.cpp/discussions/4167 | M/H |
| 2 | LLaMA-7B dense Q4_0 / Q8_0 / F16 | M4 10-core GPU, llama.cpp | pp512 / tg128 | 221.3 / 223.6 / 230.2 | 24.11 / 13.54 / 7.43 | same | M/H |
| 3 | LLaMA-7B Q4_0 | M5 Pro / M5 Max / M4 Pro / M4 Max | pp512 / tg128 | 1620 / 3220 / 440 / 886 | 66.3 / 119.9 / 50.7 / 83.1 | same | M |
| 4 | **Qwen3-30B-A3B MoE**, MLX 4-bit | **M5** 10-core GPU, 32 GB, oMLX | 1k / 4k / 8k / 16k / 32k / 64k | 864 / 993 / 878 / 640 / 398 / 222 | **52.6 / 43.8 / 36.6 / 26.3 / 16.7 / 10.0** | https://omlx.ai/benchmarks/s0ddk75e | M |
| 5 | **gpt-oss-20b MoE**, MXFP4 | M5, 24 GB, oMLX | 1k / 4k / 8k | 895 / 1142 / 1139 | 42.3 / 39.1 / 35.0 (11.7 GB peak) | https://omlx.ai/benchmarks/yh7y7cmj | M |
| 6 | gpt-oss-20b MoE, 8-bit | M4, 32 GB, oMLX | 1k / 4k | 277 / 309 | 23.5 / 22.4 | https://omlx.ai/benchmarks/dfpevyi1 | M |
| 7 | Qwen3-1.7B … Qwen3-30B-A3B, gpt-oss-20b (6 models, dense and MoE) | MBP M5 24 GB vs M4, mlx-lm | 4096 prompt | 3.3–4.1× vs M4 | 1.19–1.27× vs M4 | https://machinelearning.apple.com/research/exploring-llms-mlx-m5 | H |
| 8 | Qwen3-Coder-30B-A3B MoE | M4 Pro 48 GB, oMLX | 1k | 750 | 72.6 | https://omlx.ai/benchmarks/z19zgz3h | M/L |
| 9 | Qwen3.5-35B-A3B MoE | M4 Max 128 GB: Ollama / llama.cpp / mlx-lm | – | – | 48 / 72 / 131.8 | https://levelup.gitconnected.com/ollama-mlx-nearly-doubles-llm-speed-on-your-mac-58-to-112-tok-s-and-your-old-models-get-none-of-fd1a9ec531fb | L/M |
| 10 | **Qwen3.6-35B-A3B MoE 4-bit, experts streamed from SSD** | **M5 MacBook Air 16 GB**, MLX + pread | – | TTFT 2.3 s | **15.0** (11.8 with other apps open) | https://discuss.huggingface.co/t/running-qwen3-6-35b-a3b-on-a-8-16-gb-mac-at-15-token-s/182775 | L/M |
| 11 | Qwen3.5-35B-A3B 4-bit, K=6, streamed (flash-moe fork) | M4 mini 16 GB | – | TTFT 2.5 s | 11.5 | https://github.com/tayoun/flash-moe | L/M |
| 12 | Qwen3.5-35B-A3B UD-IQ3_XXS (13 GB) | M4 mini 16 GB, llama.cpp mmap, CPU | – | – | 17.3 | https://modelfit.io/blog/run-35b-llm-mac-mini-m4-16gb-mmap/ | L |
| 13 | **Qwen3-30B-A3B Q6_K, on-demand expert paging** with N slots per layer | M3 Pro 36 GB: vanilla / 64 / 32 / 16 / 8 slots | – | – | 38.1 / 27.5 / 22.1 / 15.7 / 12; M1 Pro 16 GB: 13 | https://github.com/ggml-org/llama.cpp/discussions/23324 | M/L |
| 14 | Qwen3.5-397B-A17B 4-bit / 2-bit, flash-moe | M3 Max 48 GB | – | – | 4.36 / 5.74 | https://lilting.ch/en/articles/flash-moe-qwen35-397b-metal-inference | M/L |
| 15 | "LLM in a flash": models up to 2× DRAM | M1 Max | – | – | 4–5× (CPU) and 20–25× (GPU) over naive loading | https://arxiv.org/abs/2312.11514 | H |

### A7. Thermal: sustained vs burst (fanless)
- **M5 Air 13 CPU:** Cinebench 2024 multi-core falls 957 → 820 after 30 minutes (−14%). Power falls from 24–26 W to 8–9 W. Notebookcheck — H
- **M5 Air GPU:**
  - Steel Nomad Light: about −18% sustained (Notebookcheck — H).
  - Wild Life Extreme stress: 47 vs 58 fps, about 81% stability (https://www.macwelt.de/article/3081566/test-macbook-air-15-zoll.html — M).
- **MBP 14 M5 is more than 40% faster in Cyberpunk** because the Air throttles. https://www.notebookcheck.net/Apple-MacBook-Air-13-M5-gasps-for-air-as-MacBook-Pro-14-M5-shows-40-higher-gaming-performance-in-Cyberpunk-2077.1264788.0.html — M
- **Repeated image generation on the M5 Air was about 40% slower by run 5.** https://macfan.book.mynavi.jp/article/95172/ — M
- **LLM-specific throttle claims on the Air** (craftrigs, solidaitech): their numbers exceed the bandwidth roofline, so I treat them as unreliable (L).
- **Simulator values:**
  - `sustained_factor 0.88` (derived, L). Decode is bandwidth-bound, so the loss should be modest, between the −14% CPU and −19% GPU stress results.
  - `sustained_flash_factor 0.95` is an assumption.

---

## Calibration-only device profiles (`data/devices.json`)

| Profile | Basis | Assumptions |
|---|---|---|
| `m4_10gpu` | 120 GB/s (A1) | — |
| `m3pro_18gpu` | 150 GB/s | SSD about 5 GB/s (L, assumption) |
| `m1pro_16` | 200 GB/s | SSD about 5 GB/s (L); M1-generation `bw_eff` 0.65 (L) |
| `m4mini_16` | 120 GB/s | SSD about 2.9 GB/s (L, from the M4 Air 256 GB) |
| `oneplus15` | 8 Elite Gen 5, 11.52 GB available (S2), UFS 4.1 | 3.8 GB/s (L) |
| `oneplus13_8elite` | 84.8 GB/s, 18.23 GB available (S2) | — |
