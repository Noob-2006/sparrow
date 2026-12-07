# moe-vision: Qwen4-35B-A3B vision tower, preprocessing, MRoPE layout

## Status

| piece | state | how it's checked |
|---|---|---|
| decode (PNG/JPEG/GIF/WebP/BMP, EXIF orientation, alpha over white) | done | `visual_part_formats` (moe-serve) |
| HF preprocessing (smart_resize, torch uint8 antialiased bicubic, normalize, patchify, video temporal pad) | done, **bit-exact** | `hf_preprocess`: 34 smart_resize sizes, 7 images/videos, max abs diff of pixel_values = 0 |
| GPU ViT: patch embed, bilinear pos-embed interpolation, 27 blocks (2-D rotary, block-diagonal flash attention via cu_seqlens), merger -> 2048 | done, BF16 | `hf_vit`: rel err vs HF f32 on CPU, real weights: 8.4e-3 / 8.0e-3 / 8.8e-3 (limit 1e-2) |
| `VisionEncoder` impl (`QwenVisionEncoder`), lazy load, `unload`, `keep_loaded=false` | done | `hf_vit` |
| `get_rope_index`, placeholder expansion, video timestamps | done, **exact** | `hf_rope` (4 mixed sequences), moe-serve `layout_matches_hf_processor` |
| server: image/video content parts -> forward_mm | done (in moe-serve) | moe-serve `tests/vision_mm.rs` (5 tests) |
| FP8 tower | not done | BF16 weights are 893 MB (under the ~1 GB budget); see Gaps |

Weights: 893.1 MB of `model.visual.*` BF16 in one GPU buffer, read from the mmapped shards in ~0.45 s.
Accuracy: our BF16 tower is closer to HF f32 (8.4e-3) than HF's own BF16 run is (1.9e-2 to 2.4e-2),
because the residual stream, LayerNorm statistics, softmax and GEMM accumulation stay in f32.

## How to run

```powershell
. C:\dev\moe-engine\env.ps1
$env:CARGO_TARGET_DIR = "C:\dev\moe-engine\target\vis"
cargo test -p moe-vision --release -- --nocapture       # parity tests (hf_vit needs the GPU + checkpoint)
cargo test -p moe-serve -- --nocapture                  # incl. tests/vision_mm.rs
cargo run -p moe-vision --release --bin moe-vision-bench -- --repeat 7 --cases 448,1024,video16,video16x720p
```

Checkpoint: `MOE_MODEL_DIR`, default `D:\models\Qwen4-35B-A3B-FP8`. The parity tests fail (they don't skip) when it is missing.

Regenerating the HF fixtures in `tests/data/` (the venv has no PIL or torchvision; `scripts/hfshim` provides small
stand-ins so the real HF processor code can be imported. Nothing is installed with pip):

```powershell
$env:PYTHONPATH = "C:\dev\moe-engine\crates\moe-vision\scripts\hfshim"
C:\dev\moe-engine\.venv\Scripts\python.exe -I crates\moe-vision\scripts\hf_reference.py all D:\models\Qwen4-35B-A3B-FP8
```
(`-I` ignores PYTHONPATH, so the script adds the shim dir itself. `pre` = preprocessing,
`vit` = vision tower on CPU f32 + bf16, `rope` = processor + `get_rope_index`.)

### Test output (2026-12-06)

```
hf_preprocess  img_up: resized exact, 280 patches, max |pv - hf| = 0e0
               img_down/img_exact/img_wide/img_tall/vid5: resized exact, fingerprint ok
               vid3: resized exact, 48 patches, max |pv - hf| = 0e0
               smart_resize: 34 sizes match HF
hf_rope        text_only 24 tok delta 0 | one_image 100 tok delta -60 | mixed 653 tok delta -481 |
               video_first 1108 tok delta -1022: positions identical to HF
hf_vit         weights: 893.1 MB on GPU, load 0.44 s
               img grid [1,14,20] -> 70 tokens | embed 9.98e-4 | out vs HF f32 8.397e-3 | HF bf16 vs f32 1.906e-2
               vid grid [2,8,10] -> 40 tokens  | embed 8.03e-4 | out vs HF f32 7.951e-3 | HF bf16 vs f32 2.409e-2
               encode(VisualInput video) vs HF f32: 7.951e-3
               encode(VisualInput image 600x500, 304 tokens) vs HF f32: 8.796e-3
moe-serve vision_mm
               layout_matches_hf_processor: text_only/one_image/mixed/video_first ids + positions identical to HF
               server_image_video_e2e: prompt 193 tokens (image 72, video 2x4), delta -67, spec on and off
               real_encoder_e2e: 76 rows (image + 2-frame video) through HTTP identical to direct encode
```

## Benchmarks (RTX 4060 Ti 16 GB, release, repeat 7, min / median)

| input | resized | patches | LLM tokens | preprocess ms | encode ms | workspace MB |
|---|---|---|---|---|---|---|
| image 448x448 | 448x448 | 784 | 196 | 0.9 / 1.0 | 34.9 / 35.0 | 40 |
| image 1024x1024 | 1024x1024 | 4096 | 1024 | 5.5 / 5.6 | 224.1 / 224.6 | 159 |
| 16 frames 448x448 | 448x448 | 6272 | 1568 | 8.4 / 8.7 | 245.3 / 246.9 | 249 |
| 16 frames 1280x720 | 1280x704 | 28160 | 7040 | 39.3 / 41.7 | 1422.7 / 1428.4 | 1095 |

"encode" = f32->bf16 conversion + upload + all kernels + sync (`encode_preprocessed`). VRAM: weights 893 MB
plus the workspace above (kept and grown on demand; `VisionTower::trim()` frees it); the process used
1.15 GB for the three standard cases, CUDA context included. Earlier runs while other agents used the GPU
were 15 to 30% slower (448: 43 ms, 1024: 247 to 292 ms, video16: 317 ms).
nsys, 1024x1024: GEMMs 56% (~27 TFLOPS, WMMA bf16), attention 37% (fp16 mma.sync flash attention,
~25 TFLOPS), rope 4.6%, LayerNorm 2.2%.

## Design

* `preprocess.rs`: Rust port of torch's `_upsample_bicubic2d_aa` uint8 path (Pillow-SIMD integer algorithm:
  separable horizontal then vertical, int16 weights with dynamic precision, clamping in between). The float
  path differs from it by up to 7 levels, so it had to be ported exactly. Normalize is `(v - 127.5) / 127.5` in f32,
  the same as HF's fused rescale+normalize. smart_resize uses Python banker's rounding.
* `gpu.rs` + `cuda/vision.cu`: one weight buffer, a workspace that grows on demand, f32 residual stream.
  GEMM: WMMA bf16 128x128x32, 3-stage cp.async, fused epilogues (bias, GELU tanh/erf, f32 out, residual add).
  The qkv GEMM writes f32, the rope kernel applies 2-D rotary and stores fp16 q/k/v. Attention: fp16 mma.sync
  m16n8k16 flash attention (head dim 72 padded to 80), with one tile list per frame group (block-diagonal,
  equivalent to cu_seqlens). Merger: LN, then [n/4, 4608], fc1 + exact GELU, fc2, output bf16 [n/4, 2048].
* `rope.rs`: `get_rope_index`, `expand_pads` (= `Qwen4VLProcessor._expand_pad_ids`), `video_replacement`
  (timestamp text `<{t:.1f} seconds>` formatted like CPython), `text_positions`.

## Integration for M1 (`CausalLm::forward_mm`)

What the server sends (moe-serve `engine.rs::run_job`, `spec.rs::Generation::start_mm`):

1. **Prefill**: `forward_mm(seq, &MmInput { tokens, embeds, rope_pos: Some(pos) }, false)` on a new seq, where
   * `tokens` = the full expanded prompt. Each image is `<|vision_start|>` followed by N x `<|image_pad|>`
     (248056) and `<|vision_end|>`. Each video, per frame pair, is `<t seconds>` + `<|vision_start|>` +
     pads (248057) + `<|vision_end|>`. These are exactly the input_ids HF feeds the model.
   * `embeds` = `Vec<(offset, Hidden)>`: **one entry per contiguous placeholder run**, so a video gives one
     entry per frame pair. `Hidden` = device bf16 `[n_tokens, 2048]` (dim = `hidden_size`). Replace rows
     `offset..offset+n_tokens` of the token-embedding output with it, which is what HF's
     `inputs_embeds.masked_scatter` does. The buffers belong to the vision encoder's stream, which is
     **synchronized before** the call, and they stay valid until `forward_mm` returns.
   * `rope_pos[i] = [t, h, w]` per token (`get_rope_index`). For full-attention layers use
     `FullAttention::forward_mrope(seq, layer, x, pos0 = cache index, rope_pos, ...)`. The cos/sin come
     from those three position streams, interleaved as in HF
     `Qwen4MoeTextRotaryEmbedding.recomposition_frequencies`. With `mrope_section` [11, 11, 10] and
     `mrope_interleaved`, rotary frequency index i (32 frequencies: `partial_rotary_factor` 0.25 of head_dim 256 = 64 rotary dims)
     uses h when i % 3 == 1 and i < 33, w when i % 3 == 2 and i < 30, and t otherwise. The table is then
     duplicated, `cat(f, f)`. Text tokens have t == h == w, so text-only behaviour is unchanged.
     Linear-attention layers ignore positions.
   * PLE / n-gram (engram) inputs: use `tokens` as they are, placeholder ids included. HF does the same
     (its `input_ids` contain the pads). Only the embedding rows are replaced.
2. **Decode / speculative verify** after a multimodal prefill: `forward_mm(seq, &MmInput { tokens, embeds: vec![],
   rope_pos: Some(p) }, all_logits)` with `p[j] = [c + j + delta; 3]`, `c` = cache index (= `seq_len` before
   the call), `delta = max(rope_pos) + 1 - prompt_len` (negative after images). It needs to be correct on
   every path that `forward` supports (graphs, n-gram prefetch, truncate/rollback). The server never calls
   plain `forward` on a seq whose delta != 0.
3. **MTP** (`mtp_draft` / `mtp_draft_chain`) cannot be given positions through the frozen API. M1 has to
   **store the delta per seq** in `forward_mm`: delta = max over `rope_pos` of the prompt call + 1 - seq_len
   after it. Later calls with explicit positions do not change it. Use rotary position
   `cache_index + delta` for the MTP block's attention, as HF's cached `rope_deltas` do. `truncate` keeps
   the delta; `free_seq` drops it.
4. `MoeEngine` (moe-engine/src/engine.rs) must forward `forward_mm` to `Qwen4Model` and keep its `hist`
   (n-gram history) up to date with `input.tokens`, as `forward` does. `PlainLm` in moe-serve already forwards it.
5. Context limit: the expanded prompt length (image 448x448 = 196 tokens, 1024x1024 = 1024) counts against
   `max_position_embeddings`, as text does.

## Gaps

* FP8 vision tower not implemented (BF16 is 893 MB). FP8 GEMMs would save ~0.45 GB but would cost accuracy
  that I have not measured.
* JPEG decoding uses the `image` crate (zune-jpeg). PIL/libjpeg-turbo IDCT can differ by ±1 level on some
  pixels. Preprocessing is exact given the same RGB. PNG/BMP/lossless WebP are exact.
* Alpha compositing over white matches PIL `convert("RGB")` for the usual cases only. Palette + tRNS and
  16-bit images go through the `image` crate's conversion.
* No http(s) image URLs (no network client), and no encoded video files (mp4 etc.). Videos are lists of
  frames sampled by the client. 1-frame videos are rejected (send an image).
* Workspace grows linearly with the patch count (1.1 GB for 16 frames of 720p). It could be capped by
  encoding frame groups in chunks, since attention is block-diagonal per frame group.
* GEMM is WMMA at ~27 TFLOPS. An ldmatrix/mma.sync rewrite would gain maybe 1.3x. Host f32->bf16
  conversion is 4.8 ms at 1024x1024.
* Encoding runs on the engine thread, so it blocks the queue while it runs (it is serialized with the LLM
  anyway, on one GPU).
