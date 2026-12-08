# moe-serve (M6): MTP speculation, sampler, CUDA graphs, scheduler, server

## Status
Everything below compiles and has tests. `cargo test -p moe-serve` passes 35 tests (15 unit + 20 integration, 5 of them for images/video).

| item | file | state |
|---|---|---|
| Sampler: temperature, top-k, top-p, min-p, repetition / presence / frequency penalties, seedable xoshiro256** RNG, `generation_config.json` defaults | `src/sampler.rs` | done |
| Speculative-sampling verify rule (accept min(1,p/q), else resample from norm(max(0,p-q))) | `sampler::verify_draft` | done, Monte-Carlo test |
| MTP speculative decoding over `CausalLm`: k=1..3 chained drafts, verify with `forward(all_logits=true)`, greedy and rejection-sampling rule, `truncate` rollback, adaptive k, draft hints to `hint_experts` | `src/spec.rs` | done |
| CUDA-graph helper (own FFI to cudaStreamBeginCapture / EndCapture / GraphInstantiate / GraphLaunch / GraphExecUpdate), per-shape cache `DecodeGraphs` | `src/graph.rs`, `cuda/moe_serve_kernels.cu` | done, GPU test |
| Qwen4 chat template, ported from `encoding_qwen4.py` (segment IR with `allow_special`, tools, tool calls, reasoning effort, preserve_thinking, tool-result reordering) | `src/chat_template.rs` | done, matches Python on 16 fixture cases |
| Tokenizer: HF `tokenizers` codec (full + data instance so control strings in user data are never control tokens), byte codec for mocks, streaming UTF-8-safe detokenizer | `src/tokenizer.rs` | done (real tokenizer.json not downloaded yet, test skips) |
| Output: reasoning/content split at `</think>`, `<tool_call>` parsing, stop strings with hold-back | `src/output.rs` | done |
| Scheduler: one engine thread owns the model, FIFO queue (batch 1), queue limit -> 503, cancellation (explicit, or client disconnect), max tokens, stop strings, stop token ids, per-request speculation switch | `src/engine.rs` | done |
| OpenAI server (axum): `GET /v1/models`, `POST /v1/chat/completions` (JSON + SSE, `stream_options.include_usage`, tools), `POST /v1/completions` (JSON + SSE, echo), `GET /metrics`, `GET /health` | `src/server.rs` | done |
| Metrics: tokens/s (decode, overall + last request), acceptance rate (overall, per depth, last), TTFT (avg, last), prefill/decode seconds, queue depth, request counters | `src/metrics.rs` | done |
| CLI chat `moe-chat`, server `moe-serve` | `src/bin/` | done (mock mode; real model is wired by the integrator, see below) |
| Mock `CausalLm` (hash "language" or byte-level toy chat language; MTP draft exact with controllable probability; stale-hidden detection; cost model) | `src/mock.rs` | done |

## How to run
```powershell
. C:\dev\moe-engine\env.ps1
$env:CARGO_TARGET_DIR="C:\dev\moe-engine\target\m6"
cargo test -p moe-serve -- --nocapture          # prints the numbers below
cargo run -p moe-serve --bin moe-chat -- --mock                    # interactive (/reset /stats /quit)
cargo run -p moe-serve --bin moe-chat -- --mock --prompt "hi" --no-spec
cargo run -p moe-serve --bin moe-serve -- --mock --port 8000       # OpenAI server on the toy model
curl -N http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" `
  -d '{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}'
curl http://127.0.0.1:8000/metrics
```
Options: `--k 1..3`, `--fixed-k`, `--no-spec`, `--draft-quality Q`, `--mock-cost F,T,M` (ms per forward, per token,
per MTP call), `--temperature/--top-p/--top-k/--seed`, `--max-tokens`, `--max-queue`, `--reasoning-effort`,
`--model-dir` (tokenizer + generation_config), `--model-name`.

Request extensions beyond OpenAI: `top_k`, `min_p`, `repetition_penalty`, `stop_token_ids`, `ignore_eos`,
`speculative: bool`, `reasoning_effort`, `chat_template_kwargs {enable_thinking, reasoning_effort, preserve_thinking}`.
Chat responses carry `reasoning_content` and a `moe_stats` object (ttft, decode tok/s, acceptance, forwards).

Regenerate the template fixture (runs the reference encoder, pure Python, no tokenizer needed):
`.venv\Scripts\python.exe -I crates\moe-serve\scripts\gen_template_fixtures.py D:\models\Qwen4-35B-A3B-FP8\encoding_qwen4.py`

### Integration (M0)
```rust
impl moe_serve::SpecLm for M1Model {}            // or override mtp_draft_chain (see API requests)
let args = moe_serve::setup::parse_args(std::env::args().skip(1))?;   // --model-dir ...
moe_serve::setup::serve_blocking(&args, Some(Box::new(model)))?;      // or setup::build(...) for the CLI
```
`setup::build` loads `tokenizer.json` (or `tokenizer-compat/tokenizer.json`) and `generation_config.json`
(eos ids [248046, 248044], temperature 1.0, top_k 20, top_p 0.95) from `--model-dir`.

## Images and video (vision agent)
Files: `src/vision.rs` (content parts -> frames -> expanded prompt), `chat_template::encode_with_visuals`,
`engine.rs` (`VisionSetup`, `EngineHandle::start_with_vision`, `mm_embed_spans`, encode + `forward_mm` prefill),
`spec.rs` (`Generation::start_mm`, `rope_delta`; `PlainLm` forwards `forward_mm`), `setup.rs` (`default_vision`,
`build_with_vision`, `--no-vision`, `--vision-unload`), `tokenizer.rs` (`ByteCodec::with_vision` for mocks),
`tests/vision_mm.rs`. Dependency `moe-vision` (host-only); feature `vision-gpu` (default) adds the GPU tower.

Request format (`/v1/chat/completions`, inside `content` arrays):
```json
{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}      // or a local path / file://
{"type": "image", "image": "C:\pics\a.jpg"}
{"type": "video", "video": ["data:image/jpeg;base64,...", "..."], "fps": 2.0}   // frames, same size, >= 2
{"type": "video_url", "video_url": {"frames": ["...", "..."], "fps": 2.0}}
```
`fps` = the rate at which the client sampled the frames (default 2.0). It sets the `<t seconds>` timestamps.
http(s) URLs and encoded video files are rejected with 400, and so is any visual when the engine has no encoder.

Flow: the template emits `<|vision_start|><|image_pad|><|vision_end|>` per part. `vision::prompt_from_parts`
(on a tokio blocking thread) decodes the frames, expands the pads like `Qwen4VLProcessor` and computes
`get_rope_index`. The engine thread runs `VisionEncoder::encode` per visual (stream synchronized) and calls
`forward_mm` with one embedding span per placeholder run plus `rope_pos`. Every later decode/verify forward
goes through `forward_mm` with `rope_pos = cache index + delta`. Full contract for M1:
`crates/moe-vision/NOTES.md`, section "Integration for M1".
`setup::build(args, Some(model))` creates the moe-vision encoder automatically when `--model-dir` has a
`vision_config` (weights load on the first image, ~0.45 s, 0.9 GB VRAM; `--vision-unload` frees them after each request).

Tests (`tests/vision_mm.rs`, 5): layout vs HF processor + `get_rope_index` with the real tokenizer (4 cases,
exact), HTTP e2e with a mock encoder + recording `CausalLm` (exact tokens/positions/embedding placement,
spec on/off), 400 without an encoder, part formats, and the real GPU encoder behind the server (rows identical to
a direct encode). `cargo test -p moe-serve` now runs 35 tests.

## Measured (mock)
* Greedy equivalence: 180 configurations (draft quality 0..1, k 1..3, fixed/adaptive, chain / no chain / reuse-hidden,
  with and without penalties), 120 tokens each: output identical to non-speculative decoding.
* Sampling correctness: exact joint distribution of the first 4-5 tokens enumerated from the mock, 40k seeded runs each:

  | config | outcomes | TV plain | TV spec | expected TV (noise) | acceptance |
  |---|---|---|---|---|---|
  | V=4, T=1, k=3 fixed | 256 | 0.0186 | 0.0177 | 0.0180 | 0.61 |
  | V=5, T=0.8, top-k 4, top-p 0.9, presence 0.5, rep 1.2, adaptive k | 54 | 0.0109 | 0.0081 | 0.0097 | 0.45 |
  | V=3, T=1.2, min-p 0.05, no chain + reuse hidden | 119 | 0.0181 | 0.0169 | 0.0177 | 0.59 |
* Rejection rule alone (p, q fixed, 400k samples): output matches p within 0.004, acceptance 0.450 vs analytic 0.45.
* Speed on the mock cost model (forward 6 ms + 0.15 ms/token, MTP 0.5 ms; draft quality 0.8, greedy, 150 tokens):
  no-spec 162 tok/s; k=1 267 (1.83 tok/forward); k=3 fixed 369 (3.0); adaptive 370 (3.0, acc 0.70);
  adaptive at draft quality 0.3: 188 tok/s (picks k=1). Adaptive k picks k=3 at quality 0.95 and k=1 at 0.05.
* `moe-chat --mock` (default cost 20 ms/forward, 0.5 ms/token, 1.5 ms/MTP, T=0.7): 106 tok/s with MTP (acc 63%) vs
  48.7 tok/s without; TTFT 57 ms for a ~60-token prompt.
* CUDA graph helper (RTX 4060 Ti): 64 tiny kernels per step: eager 420 us/step, graph replay 127 us/step.
  Exec-update path tested (same topology -> in-place update; changed topology -> re-instantiate).
* Server: cancellation on client disconnect stops generation within one step (7 tokens, 32 ms after disconnect);
  4 concurrent requests are queued and all complete; queue limit returns 503.

## Design notes
* Spec step: pending token t, hidden h at position n-1. Draft d1 = MTP(h, t), d_i = MTP(h_{i-1}, d_{i-1});
  verify `forward([t, d1..dk], all_logits)`; target and draft distributions both come from
  `Sampler::distribution` with the history extended by preceding drafts (penalties stay exact); truncate to
  n+1+accepted; next hidden = verify row `accepted` (pointer offset `row*dim*2`, bf16).
* `max_k` is capped by the remaining token budget and context so we never draft past max_tokens.
* Adaptive k: per-depth conditional acceptance EMA (alpha=0.1), choose k maximising
  E[tokens]/(1 + k*(draft_cost + verify_token_cost)) with draft_cost=0.08, verify_token_cost=0.03 (tunable in
  `SpecConfig`; set from real measurements at integration).
* Graph capture uses thread-local capture mode so other threads may use CUDA concurrently. Captured work must use
  fixed device buffers; per-step inputs are written into them before `DecodeGraphs::run(key)`; shapes (n_tokens
  = 1 for decode, k+1 for verify) are separate keys.
* Penalty semantics follow vLLM: repetition penalty over prompt+output tokens, presence/frequency over output only.
* Tokenizer data segments: a second `tokenizers::Tokenizer` with `added_tokens` emptied, so `<think>` in user text
  encodes as ` <`,`think`,`>` exactly like the Qwen4 tokenizer (README example), not as a control token.
* `serde_json` is used with `preserve_order` (tool schemas must be dumped in their given key order like Python's
  `json.dumps`); this feature unifies into the workspace build (harmless: Map becomes insertion-ordered).

## Gaps / not done
* Not run against the real model (M1 not integrated; full checkpoint off-limits during parallel dev).
* Real `tokenizer.json` not downloaded yet: `tests/real_tokenizer.rs` checks the README token ids and currently
  skips. Run it once `tokenizer-compat/tokenizer.json` (or `tokenizer.json`) exists.
* CUDA graphs are a helper only: the forward pass belongs to M1 and the frozen `CausalLm` has no hook to enqueue a
  fixed-shape step, so graphs are not yet applied to real decode steps (see API request 3).
* `hint_experts` gets hints only from a pluggable `DraftHinter` (e.g. `TokenExpertTable` from routing traces); M6
  cannot see routing through the frozen API (API request 2).
* Continuous batching since round 3 (see below); `n` must be 1; no logprobs; tool-call arguments are streamed as one delta
  per completed call (not incrementally).
* Tool argument typing follows the Python parser (JSON if parseable, else string), not schema-driven.

## API change requests
1. **`mtp_draft` should also return the MTP block's output hidden state** (e.g.
   `fn mtp_draft(&mut self, seq, hidden, next_token) -> Result<(Vec<f32>, Hidden)>`), valid until the next
   `forward`/`mtp_draft`. Chained drafting (k>1) needs it as the "previous hidden" of the next MTP step. Workaround:
   `moe_serve::SpecLm::mtp_draft_chain` (default: no hidden -> drafts stop at depth 1, or re-use the main hidden
   if `reuse_hidden_for_chain`). Please also state that `truncate` rolls back the MTP block's own KV cache and that
   chained `mtp_draft` calls append speculative MTP-KV entries that the next `truncate`/`forward` discards.
2. **`fn hint_draft_tokens(&mut self, seq, drafts: &[(u32, f32)])`** on `CausalLm` (default no-op), so M1/M3 can turn
   draft tokens into expert prefetch (they own embeddings/routers). Today M6 calls `hint_experts` with whatever a
   pluggable `DraftHinter` produces.
3. **Graph-friendly decode entry**: e.g. `fn decode_graph_step(&mut self, seq, n_tokens) -> Option<...>` or a
   `CausalLm` flag + `forward_into(&mut self, seq, tokens, out: &mut ForwardOut)` that uses persistent device
   buffers for fixed n_tokens (1 and k+1), so M6 (or M1) can capture it once with `moe_serve::graph::DecodeGraphs`.
4. Optional: `ForwardOut` with device logits (or a top-k/argmax on device) to avoid copying 2×248320 floats per
   verified token to the host; the sampler only needs the top-k/top-p candidate set.

## Round 3 (C): continuous batching
* Engine loop (`engine.rs`). Each iteration:
  1. Intake; block only when idle.
  2. Drop cancelled waiting jobs.
  3. Admit up to `--max-batch` (default 8).
  4. Run one prefill chunk: the whole prompt when nothing is decoding, otherwise `--prefill-chunk` tokens
     (default 512).
  5. Run one decode step for every decoding request:
     * one `SpecLm::forward_batch` over all of them, with the device argmax when every request is greedy without
       penalties, otherwise logits rows;
     * or per-request (speculative) steps while ≤ `--spec-max-active` (default 1) requests decode.
  6. Finish requests (stop, max_tokens, cancel, error).
* Multimodal prompts are prefilled whole at admission.
* `queue_depth` counts waiting requests and `--max-queue` applies to them (503).
* `SpecLm` additions, all with defaults:
  * `max_batch_rows`;
  * `forward_batch`, whose default loops over `forward`;
  * `seq_hidden`;
  * `max_rollback`, which caps the speculative k (the engine returns state_ring − 1).
* `Generation` additions: `from_prefilled`, `pending`, `apply_batch_row`, `invalidate_hidden`.
* **Tests (mock):** `continuous_batching_concurrent_requests` covers 6 staggered requests plus a cancelled
  stream: outputs equal solo and batched time is under 0.6 × solo. `queue_full_with_batching` checks 503 with
  batching on.
* **Real model** (moe-engine NOTES, round 3):
  * 8 concurrent streams completed or cancelled correctly; TTFT under load 0.92 s mean.
  * Short-context aggregate looked like 48 tok/s, but that came from other processes' CPU load. On a quiet
    machine the server step matches the CLI bench (`MOE_SERVE_DEBUG=1` prints both loop and engine summaries).
* **262K × 8:** `moe serve --long-concurrency --adopt-prefix BASE -- --max-batch 8`.
  * Decode: 105–110 tok/s aggregate with all 8 decoding.
  * TTFT: grows by about 3.4 s per queued long request, because suffix prefills are serialized.
* `SpecLm::take_prefix` (default None) lets admission skip an engine-side cached prefix when the token prompt
  extends it.

## Round 3b: batched prefill (TTFT under load)

* **Problem:** with staggered long requests, each new request was prefilled alone and admission loaded its
  prefix alone. Measured per 262K request (1,143-token suffix): prefix load 0.85 s, prefill 1.95 s (attention
  0.7 s; the rest is streaming ~19 GB of experts over PCIe). Every prefill streams nearly the same experts.
* **Scheduler:** when at least 2 prompts are waiting and the model reports `SpecLm::max_prefill_rows() > 0`, one
  `forward_prefill_multi` pass takes a chunk of every waiting prompt (whole remaining prompt when nothing
  decodes, else ≤ `--prefill-chunk`; total ≤ `max_prefill_rows`). Unfinished prompts go back to the front in
  order. One waiting prompt keeps the old single-prompt path.
* **`SpecLm` additions (defaults keep old behaviour):** `max_prefill_rows` (0 = off) and `forward_prefill_multi`
  (per item: `ForwardOut` of its last row; `last_hidden` is a per-sequence buffer).
* **Engine flags:** `--prefill-multi on|off` and `--prefix-shared on|off` (both default on).
* **Measured** (8 × 262,360-token requests, 1 s apart, tq4, `--long-concurrency --max-batch 8 --prefill-chunk 2048`):

  | | TTFT mean | TTFT max | wall | admit/request |
  |---|---|---|---|---|
  | round 3 | 11.2 s | 16.1 s | 32.9 s | 0.85 s |
  | + batched prefill | 8.9 s | 13.3 s | 34.7 s | 0.88 s |
  | + shared prefix | **4.4 s** | **5.9 s** | 22.2 s | 0.20 s |

  A 5-prompt pass took 4.5 s instead of 5 × 1.95 s. Steady 8-stream decode is unchanged (~78 ms/step).
* **Mock test:** `batched_prefill_of_waiting_prompts` (same outputs as one-at-a-time prefill, also with a
  small pass budget).
* **Still open:** attention is ~0.7 s per 1,143-token suffix at 262K and is not shared between prompts, so
  a pass grows with the number of prompts. Decoding requests pause for the whole pass.
