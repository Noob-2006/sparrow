# moe-cache (M3): expert cache + PCIe prefetch + predictors + traces/simulator

## What is implemented

| item | where |
|---|---|
| `GpuExpertCache: ExpertCache`: one `cudaMalloc` slot pool (`capacity_slots × ExpertSlotLayout::total`), capacity from a VRAM budget (`CacheConfig::from_vram_budget`) or a slot count (tests use 4–96 slots) | `src/cache.rs` |
| PCIe scheduler: a background thread with a pinned staging ring (default 4 × 3 MB) and its own non-blocking copy stream; one async H2D per expert, one `Event` per slot fill; bounded prefetch queue (default 256, drops the lowest priority hint); priority = prob × 0.7^(layer distance − 1); **stale hints are dropped** once the (token, layer) clock has passed their target layer | `src/cache.rs` (`prefetch_worker`) |
| Demand path `fetch_now`: runs on the caller thread with its own pinned staging buffers (2) and its own copy stream. While a demand is pending the scheduler issues **no** new prefetches, so a demand waits for at most the one prefetch already being packed (PreScope-style pre-emption). Returns `ready = Some(event)` and also makes the given stream wait on it | `src/cache.rs` |
| Eviction: decayed LFU (per-token decay, default 0.995, stored in a scaled domain so a victim scan is one f64 compare per slot). Slots are skipped if pinned, if position-protected (used in the current layer, or prefetched for a target layer not reached yet), if their H2D is still in flight, or if any `mark_in_use` fence is pending. Prefetches must pass **admission** (victim score < LFU score + prob × `prefetch_weight`) | `src/policy.rs`, `src/cache.rs` |
| Static pinned hot set: `GpuExpertCache::load_hot_set(ids)` (keeps ≥ 1/8 of slots dynamic); `trace::hot_set_from_trace(trace, warm_steps, n)` | `src/cache.rs`, `src/trace.rs` |
| Stats: API `CacheStats` plus `ExtStats` (demand fetches, evictions, stale/full/admission drops, fence waits, protection overrides, demand issue time, pinned, queued) | `src/cache.rs` |
| (a) `CrossLayerPredictor`: GPU kernels apply target layer L+d's own **`mlp_hyper_connection`** (grouped RMSNorm × (1+w), silu(down/hc), sigmoid(up), stream mean) and its **`mlp.gate`** router + softmax to layer L's state; top-k based hint values; top-k precision per distance is measured online and used as the confidence | `src/cross_layer.rs`, `cuda/moe_cache_kernels.cu` |
| (b) `DraftTokenPredictor` (MTP hints): clonable handle; M6 calls `set_draft_tokens(&[(token, p)])` and/or `push_hints`; hints come from a token → per-layer-experts table learned from observed routing (`begin_step(tokens)` + `observe`), with an online-calibrated reuse rate. `hints_for_next_step(n)` gives all-layer hints right after the MTP draft | `src/predictor.rs` |
| (c) `TemporalPredictor`: the previous token's experts for the next `lookahead` layers (wrapping into the next step), value = measured per-layer reuse rate | `src/predictor.rs` |
| `CombinedPredictor`: weighted noisy-OR merge (`1 − Π(1 − wᵢvᵢ)`), capped at `max_hints` | `src/predictor.rs` |
| Routing trace binary format + `TraceRecorder` / `Trace::load` / `save`; synthetic generator (per-layer Zipf popularity, temporal reuse, token affinity, popularity drift) | `src/trace.rs` |
| Offline simulator: uses the **same policy code** as the GPU cache, plus a PCIe link model (a demand pre-empts the queue but not the chunk in flight) and a GPU/CPU time model. Two miss policies: GPU fetch (blocking) or CPU compute (M2 hybrid; misses are queued as background fills) | `src/sim.rs`, `src/bin/sim.rs` |
| Mock `SyntheticExpertStore` (deterministic contents held in RAM in the canonical layout, optional pack delay) | `src/mock.rs` |

### Model math used by the predictor (from HF `modeling_qwen4_moe.py`, GitHub main)
* No separate post-attention RMSNorm exists. A layer's MoE input is `mixed_input` from
  `Qwen4MoeTextGatedResidual` (`mlp_hyper_connection`) applied to the 4-stream state `H` [T, 8192]:
  `hn = RMSNorm_g(H, group 2048, eps 1e-6) * (1 + hc_norm.w)`, `a = silu(down(hn)/4)`, `g = sigmoid(up(a))`,
  `x = mean_s(g_s * hn_s)`.
* Router `Qwen4MoeTextTopKRouter`: `softmax(x @ gate.Wᵀ)` in fp32, top-8. `norm_topk_prob` is unset in config.json, so the class default `True` applies (renormalised).
* Weight names: `model.language_model.layers.{L}.mlp.gate.weight` [256, 2048] and
  `…mlp_hyper_connection.{hc_norm, input_mix_weight_down, input_mix_weight_up}.weight`, all BF16
  (MTP: `mtp.layers.0.…`; the MTP block is not cross-layer predicted because its input is different).
* Cross-layer approximation: `H_{L+d} ≈ H_L` (the residual streams change slowly). With `hc_max_distance = 1`
  (the default), target L+1 runs the full hyper-connection path and L+2 reuses that estimate with only its own router.

## How to run
```powershell
. C:\dev\moe-engine\env.ps1
$env:CARGO_TARGET_DIR="C:\dev\moe-engine\target\m3"
cargo test -p moe-cache                                  # 9 unit + 5 GPU cache + 3 GPU predictor tests
cargo run --release -p moe-cache --bin moe-cache-bench   # H2D / cache pipeline / predictor timings
cargo run --release -p moe-cache --bin moe-cache-bench -- --kernels
cargo run --release -p moe-cache --bin moe-cache-sim -- [--trace FILE] [--budgets 3,6,9,12] [--policies all] [--miss gpu|cpu|both]
#   synthetic knobs: --tokens --zipf --temporal --affinity --drift-every --drift-frac --seed --save-trace FILE
#   model knobs: --pcie 13 --dense-ms 9.2 --expert-us 12.6 --cpu-gbps 45 --decay 0.995 --warmup N
```
Each test process uses < 100 MB of VRAM (the real-layout test uses 16 slots = 50 MB) and < 300 MB of RAM. The bench uses < 1 GB of VRAM and about 1 GB of RAM.

## Measured on this machine (RTX 4060 Ti, PCIe 4.0 x8, release build)
```
H2D pinned   3 MB chunks, 1 stream :  12.64 GB/s (400 x 3146496 B)
H2D pinned   3 MB chunks, 2 streams:  12.64 GB/s
H2D pinned  50 MB chunks, 1 stream :  12.74 GB/s
H2D pageable 3 MB chunks, 1 stream :   9.61 GB/s
H2D pinned 3 MB single copy latency: median 268 us, p90 274 us
cache prefetch pipeline (pack RAM->pinned + H2D), staging ring 2:  12.18 GB/s, 258 us/expert
cache prefetch pipeline (pack RAM->pinned + H2D), staging ring 4:  12.43 GB/s, 253 us/expert
cache prefetch pipeline (pack RAM->pinned + H2D), staging ring 8:  12.44 GB/s, 253 us/expert
demand fetch_now -> resident latency: median 416 us, p90 440 us      (pack 3 MB + H2D, serial)
demand fetch_now pipelined (90 experts):  12.32 GB/s, 255 us/expert
gemv down 256x8192: 8.9 us | up 8192x256: 7.8 us | router 256x2048: 6.2 us | hc_norm 6.4 us | softmax 5.2 us  (L2-warm)
cross-layer predict, 2 targets, hyper-state input, full hc path both:  99-110 us/call incl. D2H + host sync
cross-layer predict, 2 targets, hyper-state input, hc_max_distance 1:  75 us/call
cross-layer predict, 2 targets, MoE-input (2048) input:               53-60 us/call
cross-layer predict, T=16, hc_max_distance 1 (prefill tail):        214 us/call (330 with full hc path)
demand behind 40 queued prefetches (4 ms/pack mock): 4.7 ms, 0-1 prefetches issued meanwhile
```
=> Use **12.5 GB/s ≈ 252 µs per expert** as the PCIe number; that is about 4 experts per ms. The staging ring (pack from RAM) keeps up with the link.

## Simulator results (synthetic traces; no real traces exist yet)
Defaults: 3000 decode tokens, 41 layers × 256 experts, top-8, Zipf 0.9, temporal reuse 0.3, token affinity 0.15, popularity drift of 10% every 500 tokens. The first 600 tokens are excluded as warm-up. Model: dense 9.2 ms/token, 12.6 µs per GPU expert (all-resident bound 75 tok/s), PCIe 13 GB/s, CPU 45 GB/s plus 30 µs per layer.
`router70/90` = cross-layer predictor stand-in with 70/90 % per-expert accuracy (oracle + noise). `all3` = temporal + router80 + mtp70.
```
budget slots policy   miss  hit%  PCIe MB/t  pf prec  tok/s
  3G   1023  lfu      gpu   41.0   608.7      -        16.6
  3G   1023  lfu      cpu   41.6    38.1      0.39     42.0
  6G   2047  lfu      gpu   54.8   467.0      -        20.3
  6G   2047  router90 gpu   64.9   483.7      0.86     23.2
  6G   2047  router90 cpu   59.7    81.7      0.64     50.7
  9G   3071  lfu      gpu   64.5   366.9      -        24.1
  9G   3071  lfu+hot  gpu   63.3   378.7      -        23.5   (static pin of 50% hurts under drift)
  9G   3071  temporal gpu   66.6   419.5      0.30     24.6
  9G   3071  router70 gpu   71.7   419.8      0.59     26.5
  9G   3071  router90 gpu   74.8   389.7      0.82     28.4
  9G   3071  router90 cpu   71.1   113.3      0.63     57.9
  9G   3071  all3     gpu   73.7   431.4      0.60     27.1
  9G   3071  all3     cpu   70.7   136.7      0.50     57.6
 12G   4095  router90 gpu   82.3   316.1      0.79     34.2
 12G   4095  router90 cpu   79.9   133.5      0.62     64.0
Skewed trace (Zipf 1.2, temporal 0.4), 9G: lfu gpu 73.5% / 29.1 tok/s; router90 gpu 82.2% / 34.7; router90 cpu 78.9% / 63.5
LFU decay sweep (9G, lfu, gpu): 0.98 -> 65.9%, 0.995 -> 64.5%, 0.999 -> 62.8%, 1.0 (plain LFU) -> 61.1%
```
What this shows:
* At about 12.5 GB/s, PCIe moves about 4 experts per ms, while a token uses 328 experts. On synthetic data, a fetch-every-miss GPU policy cannot reach 35 tok/s with a 9 GB cache, even with a 90%-accurate predictor (28 tok/s). The **CPU-miss (M2 hybrid) policy is necessary**: it reaches about 55–58 tok/s in the model. Prefetch then adds about 3 hit-rate points, and its bytes are mostly background fills.
* Prefetch helps most in GPU-fetch mode (+10 hit-rate points at 9 GB with router90). Its value is capped by the PCIe time available per layer (about 0.33 ms, so about 1.3 experts).
* Decayed LFU beats plain LFU. A large static pinned hot set slightly hurts once popularity drifts, so keep the hot set small (or zero) and let LFU work.
* These numbers come from synthetic statistics. **Re-run with real traces** (`TraceRecorder` from the integrated engine) before tuning.

## Integration guide (M0 / M1 / M2 / M6)
* Build: `let cache = GpuExpertCache::new(store, CacheConfig::from_vram_budget(9 << 30, &layout))?`.
* Per step: `predictor.begin_step(tokens)`. Then for each MoE layer L:
  1. After the router: `cache.observe(L, &routing)` and `predictor.observe(L, &routing)` (this drives the (token, layer) clock, LFU, stale-drop and calibration). **`observe` must be called every layer**, or position protection never expires (a fallback, counted in `protection_overrides`, still lets demand fetches proceed).
  2. `let hints = predictor.predict(L, &state, stream)?; cache.prefetch(&hints);`. Pass `state` = the hyper-connection input of layer L's `mlp_hyper_connection` (bf16 [T, 8192]) for the exact model path, or the MoE input (bf16 [T, 2048]) for the cheaper router-only mode.
  3. M2: `get` → hit (wait on `ready` if `Some`) / miss → CPU or `fetch_now`. After enqueueing the expert kernels, record an event and call `cache.mark_in_use(&ids, event)`.
* M6: keep a clone of the `DraftTokenPredictor` that is inside the `CombinedPredictor`, call `set_draft_tokens` after each MTP draft, and optionally `cache.prefetch(&draft.hints_for_next_step(2))`.
* Record traces with `TraceRecorder::create(path, header)`: `begin_step(tokens)` once per forward, then `record(L, &routing)`. Replay them with `moe-cache-sim --trace path`.
* Suggested predictor: `CombinedPredictor::new(32).with(cross_layer, 1.0).with(temporal, 0.5).with(draft.clone(), 0.7)`.

## Known gaps
* Only synthetic data has been used. There are no real routing traces or real router weights yet (the checkpoint was not loaded, per the rules). `CrossLayerWeights::from_weight_source` is written against the verified tensor names but untested on the real checkpoint.
* Predictor cost: the hyper-connection path reads about 9.4 MB of BF16 weights per target layer (`hc_max_distance = 1` → about 10.4 MB per layer, about 1.7 ms per token of DRAM traffic at decode). The router-only mode reads 2 MB per layer. `predict` launches 6–12 small kernels and does one D2H plus a host sync (about 53–110 µs). Fusing the kernels or adding a launch/collect split (see API requests) would hide the sync. Kernels support BF16 weights only, so if M1 converts routers / hyper-connection weights to FP8 (`dense_fp8`), the predictor needs its own BF16 copies (`from_weight_source` uploads them: 375 MB with hyper-connection weights, 40 MB router-only).
* `get` on an expert whose prefetch is being packed (< 0.3 ms) blocks until its copy is issued, then returns it as in flight.
* A single scheduler thread packs serially. It measured 12.4 GB/s from RAM, but a real `ExpertStore` backed by a non-resident mmap will page-fault and be much slower. The store's memory should be RAM-resident (ideally `cudaHostRegister`ed, which would also allow a zero-staging direct DMA path; not implemented).
* The simulator's time model is coarse: one link, no PCIe contention with KV/n-gram traffic, CPU at a fixed GB/s, and decode only (T = 1). Prefill traces work (the union of experts per layer), but the timing assumes per-token scaling.
* **Build gotcha found here (affects every crate with CUDA):** the `cc` crate passes `nvcc -G` (device debug, optimisation off) whenever cargo debuginfo is on. That is the dev profile, and also `profile.release` because of `debug = 1`. With `-G` my GEMV ran 100× slower (4 GB/s instead of 470 GB/s). Fix: `.debug(false)` on the `cc::Build` (done in this crate's `build.rs`). Other crates (`moe-cpu`, `moe-serve`) currently have this problem.

## API change requests
1. **`ExpertPredictor` needs feedback**: add `fn observe(&mut self, layer: usize, routing: &Routing)` and `fn begin_step(&mut self, tokens: &[u32])` (implemented locally as the `RoutingObserver` extension trait). Without them, temporal history, token affinity and confidence calibration cannot learn.
2. **Predictor input**: document that `predict(layer, x, …)` may receive the 4-stream hyper-connection state (`Hidden.dim == hc_count*hidden`) in addition to the MoE input (dim = hidden). M1 should pass the `hyper_input` of layer L's `mlp_hyper_connection`. Also consider a split `launch(layer, x, stream)` / `collect() -> Vec<hints>` so that the predictor's D2H shares the routing sync instead of adding one per layer.
3. **`CausalLm::hint_draft_tokens(&[(u32, f32)])`** (or pass token ids through `hint_experts`): draft-token hints need token ids, not expert ids.
4. **`CacheStats`**: add `evictions`, `prefetch_dropped`, `fence_waits` (available now through `GpuExpertCache::ext_stats`).
5. **`ExpertCache`**: add `contains(id) -> bool` (a lookup that does not touch hit/miss stats, for M2's policy decisions) and `load_hot_set(&[ExpertId])` to the trait.
6. **`ExpertStore`**: optional `fn host_contiguous(&self, id) -> Option<*const u8>` returning a pointer to an already-packed, pinned record, so the cache can DMA directly without the staging memcpy.
7. M1: keep BF16 routers (and optionally the `mlp_hyper_connection` weights) available as device pointers, so `CrossLayerWeights::from_device` can share them instead of uploading copies.

## Round 2e (M1, 2026-12-07): device residency table + eviction fence

* **`GpuExpertCache::enable_device_table()`** returns a host-mapped pinned `i32 [layers * experts]` table
  (slot index or -1) that GPU kernels read directly (moe-engine `devmoe.rs`: the residency lookup of each
  decode layer runs on the device, no host round trip). Completed fills are published lazily (`publish_ready`,
  called from `observe` and the worker loop) once their copy event is done.
* **Eviction fence:** an evicted expert's entry is cleared first; the slot then *drains* until either the GPU
  progress counter (`device_progress_ptr()`: a pinned word every device dispatch writes; need = value at
  eviction + 2, one dispatching stream assumed) passes it, or an epoch completes (`epoch_handle().record(s)`
  after enqueueing dispatches, or `mark_idle()` after a stream sync). Drained slots go to `dfree` with the
  victim's LFU key; a prefetch may take one only if it passes admission against that key (otherwise drained
  free slots bypassed admission and prefetch volume doubled).
* Worker: on `Alloc::Draining` it drains up to 4 victims ahead, requeues the job and polls (200 us); a demand
  `fetch_now` that hits Draining records an epoch on the caller's stream and waits for it.
* **Fix found by the new test:** a prefetch whose only admissible victims were already draining was *rejected*
  (the evictions were wasted and the cache lost residents). It now waits for the drain when a draining slot's
  key would pass admission (`alloc_slot2`).
* `add_lookup_stats(layer, hit_ids, misses)`: device dispatch reports hits / misses / prefetch usefulness
  (it never calls `get`).
* Test `device_table_tracks_residency_and_fences_reuse` (tests/gpu_cache.rs): published entries always name the
  slot holding that expert's bytes, no slot is published twice, drained slots are not refilled while the progress
  counter is frozen, and prefetches land once it advances; demand path with evictions keeps the invariant.
* Known gap: the fence assumes one dispatching stream (true for decode); a second stream must `record` epochs.
