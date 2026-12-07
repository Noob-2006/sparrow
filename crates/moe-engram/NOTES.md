# moe-engram (M4): PLE n-gram table on NVMe

Status: done and tested. Hashing is bit-exact against the reference. Export, the unbuffered IOCP engine, the CLOCK row cache and the `NgramStore` impl all work, and the benchmarks were run on C:. No CUDA in this crate, so the `cc` `.debug(false)` note does not apply here.

## Ground truth (verified)
Sources: `refsrc/modeling_qwen4_moe.py` (transformers main: `Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`). Also `refsrc/finegrained_fp8.py` (`FP8Embedding`), and `refsrc/conversion_mapping.py` + `core_model_loading.py` (how the parts are concatenated). Checkpoint facts come from the shard headers.

* **Real tensor names use `layers.1`, not `layers.2`.** For example `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`. The reason: `ple_layer_ids=[2]` is 1-based (`ple_layer_index = ple_layer_ids.index(layer_idx+1)`), so the PLE module lives in decoder layer index 1. SPEC/coordinator text that says "layers.2" is wrong about the name. The exporter finds the tensors by suffix, so it does not depend on the layer index.
* Each part is F8_E4M3 `[1,250,028, 128]`. 128 parts give 160,003,584 rows, which is the padded vocab: `ceil(160,003,086/512)*512`.
* `ngram_embedding.weight_scale`: BF16 `[1]` = `0x3BA8` = **0.005126953125**. This is a per-tensor multiplier (no block `scale_inv`). transformers' `FP8Embedding.forward` computes `rows.to(scale.dtype) * scale`.
* The parts are concatenated along dim 0 in numeric shard order (`dot_natural_key` sorts `shard_2` before `shard_11`). Global row = `k*1250028 + r`.
* The I64 buffers live in model-00033, which is not downloaded yet. I fetched only their bytes with HTTP Range requests:
  * `layer_multipliers = [23703573157769, 20109073645365, 8052911324071]`
  * `ngram_heads_vocab_sizes = 16 primes 10000019..10000339`
  * `ngram_heads_offsets = [0, 10000019, …, 150002747]`
  * These equal the values derived from the formulas with `seed=1234` (the config default; config.json has no `seed`) and `ple_layer_index=0`. `engram-export` cross-checks them again whenever that shard is present.

### Hashing (implemented in `src/hash.rs`)
For position p (batch 1):
* Shifted tokens: `s_k(p) = h[p-k]` if `p-k >= 0` and there is no EOS (248044) in `h[p-k ..= p-1]`; otherwise EOS. This matches `_shift_right_ignore_eos` and the eos-filled initial context.
* For order n = 2, 3 and head j < 8, with g = (n-2)*8 + j:
  * `mixed_n = XOR_{k<n} s_k*m_k` (int64, wrapping)
  * `row[g] = rem_euclid(mixed_n, size[g]) + offset[g]`
* **Output order:** token-major `[n_tokens, 16*128 = 2048]`. Heads 0–7 are the bigram heads and 8–15 the trigram heads, each a 128-element row (`ngram_embedding(ids).flatten(-2)`). The cached decode path (`previous_context` = the last 2 ids) gives identical ids; the golden checks this.

## Files
* `src/hash.rs`: hashing, prime/multiplier derivation, `NgramHashParams::{qwen4_35b, from_text_config}`.
* `src/format.rs`: the table file format. `src/export.rs` + `src/bin/engram_export.rs`: the exporter. `src/safetensors.rs`: header reader.
* `src/io.rs`: unbuffered overlapped reads + IOCP. Has a batch `run` (used by the bench) and event-loop primitives (`submit_one` / `wait_events` / `Poster`).
* `src/cache.rs`: sharded CLOCK row cache. `src/store.rs`: `EngramStore: NgramStore`. `src/mock.rs`: `MemNgramStore`, an in-RAM oracle/mock. `src/synth.rs`: synthetic checkpoints.
* `refsrc/ngram_ref.py`: the Python reference. It copies the HF helper functions verbatim plus a line-by-line transcription of `forward`, including the cached chunked path. If torch is installed it also runs the original torch code and cross-checks. Torch was not installed during this work, so the golden says `torch_checked: false`; see Gaps.
* `testdata/hash_golden.json`: 60 sequences (lengths 1–200, EOS rates 0/5/30%, edge tokens), 26k row ids.

## File layout and why
`[4 KiB header][FP8 rows, row r at 4096 + r*128]`, with the file padded to a 4 KiB multiple.
* The header holds magic/version, row geometry, n_rows / n_rows_stored (so partial exports work), the scale, part geometry, a `complete` flag written last, and all hash params (multipliers, head sizes/offsets, eos).
* A 128 B row at a 128-aligned offset never crosses a 512 B sector or a 4 KiB page, so **one lookup = one aligned read**.
* **The FP8 rows are kept, not pre-applied bf16.** The scale is per-tensor (one f32 in the header), so FP8 costs no extra bytes per row. A bf16 file would be 41 GB instead of 20.5 GB with the same 1 read per row. The RAM cache also holds 2x as many rows.
* Dequantization uses a 256-entry `fp8 -> bf16(fp8*scale)` LUT. It is exact: f32 product, RNE to bf16, which matches torch's bf16 multiply because the scale is bf16-exact.
* Neighbouring rows are unrelated hash buckets, so the cache stores individual rows. Reads that share an aligned unit after sort+dedupe are coalesced.

## How to run
```powershell
. C:\dev\moe-engine\env.ps1; $env:CARGO_TARGET_DIR="C:\dev\moe-engine\target\m4"
cargo test -p moe-engram --release          # (debug also green)
# export (full table needs all 128 parts = shards 1..11 of 33; streams, 16 MiB buffer; refuses D: as output)
target\m4\release\engram-export.exe --model-dir D:\models\Qwen4-35B-A3B-FP8 --out C:\dev\moe-engine\fast\ngram.engram [--max-parts N]
target\m4\release\engram-bench.exe iops  C:\dev\moe-engine\fast\ngram.engram --sizes 512,4096 --qds 1,32 --threads 1,4 --poll
target\m4\release\engram-bench.exe fetch C:\dev\moe-engine\fast\ngram.engram --cache-mb 1024 --tokens 3000 --prefill 4096 [--io-threads 8]
# regenerate the golden: .venv\Scripts\python.exe -I refsrc\ngram_ref.py testdata\hash_golden.json 60
```
Integration (M1 PLE):
```rust
let store = EngramStore::open(EngramStoreConfig::new(path))?;
```
* Call `store.fetch(&history, pos0, n)` as early as possible: right after the token is known, before embedding and layer 0.
* `.wait()` it when PLE needs it (decoder layer 1).
* Optional: `prefetch_candidates(history, &top_k_or_drafts)` and `prefetch(history_with_drafts, pos, n)` for MTP drafts.

## Tests (all green, release and debug)
* `hash_matches_python_reference`: 26,384 row ids bit-exact, whole sequence and in the same prefill/decode chunking. `checkpoint_constants`, `from_text_config_equals_hardcoded` (also checks the real config.json).
* `roundtrip_4k_reads_tiny_cache` / `roundtrip_512b_reads_big_table_mem_mock_agrees`:
  * Setup: a synthetic checkpoint (real names, dtypes and scale; 16K and 1.6M rows), exported, then `fetch`ed.
  * Coverage: prefills up to 535 tokens and 20 concurrent decode fetches.
  * Result: output equals an independent oracle exactly (bit-level E4M3 decode * scale -> bf16, tolerance 0). This held with a 512-row cache (constant eviction), split jobs, 512 B and 4 KiB reads, and 2–3 I/O threads.
* `cache_hits_dedupe_and_prefetch`:
  * dedupe: unique misses ≤ 96 for 6,400 requested rows;
  * a repeat fetch is 100% hits with zero reads;
  * after `prefetch_candidates`, the chosen token causes no I/O.
* `partial_table` (strict error / wrap mode), `incomplete_file_rejected`, plus unit tests for CLOCK (hot rows survive a scan, capacity bounded), FP8 decode and header round-trip.
* Real data: exported 48 real parts (7.68 GB) from D: and verified 5,000 random rows byte-exact against the shards. The file was deleted afterwards.

## Measured (C: XPG MARS 980 Blade; 512 B logical / 4 KiB physical sector; shared machine)
Random reads, unbuffered, over a 7.68 GB file of real table data, `--poll`:

| read | QD/thr | thr | IOPS | MB/s | avg us | p50 | p99 | >500us |
|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 1 | 24,285 | 12 | 41 | 40 | 54 | 0.01% |
| 4096 | 1 | 1 | 20,002 | 82 | 50 | 41 | 127 | 0.7% |
| 512 | 32 | 1 | 234,425 | 120 | 98 | 90 | 233 | 0.3% |
| 4096 | 32 | 1 | 224,045 | 918 | 100 | 91 | 255 | 0.25% |
| 512 | 32 | 4 | 610k–711k | 312–364 | 125–142 | 122–128 | 215–343 | 0.4% |
| 4096 | 32 | 4 | 713k–721k | 2,921–2,955 | 123 | 121 | 205–222 | 0.2% |
| 512 | 32 | 8 | 1,152,480 | 590 | 154 | 150 | 281 | |

* One thread is CPU-bound at about 230–260k IOPS; the drive tops out at about 1.1M IOPS.
* 512 B reads give the same IOPS as 4 KiB with 8x less bus/DRAM traffic, so the default is `read_size=512`.
* Polling the completion port (`poll`) cuts QD1 p99 from 190–1000 us to about 50 us.

Store (`fetch`; 1 GiB cache, 512 B reads, QD32 x 4 threads, poll; random tokens, which is the worst case at about a 0% hit rate):

| | |
|---|---|
| hashing | 36 ns/token (16 rows) |
| `fetch()` call cost (hash+probe+post) | ~4 us |
| decode cold (16 rows) | p50 110–135 us, p90 0.2–1 ms (bimodal, see below), avg 180–440 us |
| decode cold, wait after 100 / 200 / 500 us of overlapped compute | exposed wait avg 13 / 1.4 / 1.8 us (good runs), p99 77 / 5 / 2 us |
| decode warm (all 16 rows cached) | 5.7 us avg, p99 7 us |
| prefill 4096 tok cold, 4 threads | 525–620k rows/s (33–39k tok/s); 512-token chunks 570–675k rows/s |
| prefill 16384 tok cold, 8 threads | 0.86–1.08M rows/s (54–68k tok/s) |

RAM: the 1 GiB cache holds 8.4M rows, plus about 12 B/row of index. Per-process RSS in the benchmarks stayed under 1.3 GB.

### Latency anomaly (documented, not fully solved)
* **What happens:** about 0.2–4% of individual reads complete at about 1.0 ms instead of 40–90 us. The fraction varies from run to run and phase to phase, and is worst around QD4. With 16 reads per token, roughly 3–10% of cold decode tokens see about 1 ms.
* **What I ruled out:**
  * It is not the timer resolution: forcing 0.5 ms with NtSetTimerResolution still gives a 1.00 ms tail.
  * It is not CPU load in the test process.
  * It also appears in the raw IOCP bench, so it is below this crate (StorNVMe/firmware or OS power management).
* **Related finding:** when the thread that *issued* the reads spins in pure user mode with no syscalls, completions arrive only at about the 1 ms boundary. A cheap syscall in the loop (SwitchToThread) fixes that. This is why the store issues reads from its own I/O threads, which sit in GetQueuedCompletionStatusEx, and never from the compute thread.
* **Mitigations:**
  * (a) Start the fetch as early as possible. 100–200 us of overlap hides the normal case.
  * (b) Rely on the row cache: real text is Zipfian, so hit rates should be far above the random-token worst case.
  * (c) Possible future option: hedged reads against a second copy of the table (41 GB on NVMe) after about 200 us.

## Design notes
* **Prefill:**
  * misses are sorted and deduped, rows sharing a read unit are coalesced, and jobs over `split_threshold` reads are split across all I/O threads;
  * each job's rows land in a disjoint-write buffer, and the last completion dequantizes and delivers;
  * demand reads are always issued before queued prefetch reads, and a queued read is skipped if its rows have arrived in the cache meanwhile.
* **Decode:** 16 reads are posted to one I/O thread (QD16). `wait()` spins for up to 3 ms before blocking.
* **Prefetch:** n-gram ids depend only on tokens (the Engram idea), so the only lookahead is the next token:
  * `prefetch_candidates` warms the rows for sampler top-k or MTP drafts;
  * `fetch` should be issued the moment a token is sampled.
* **Cache:** CLOCK over a fixed slot arena per shard (64 shards, one `parking_lot::Mutex` each). New rows enter with refbit 0, so a one-pass prefill scan does not flush hot rows. Budget is configurable; the default is 1 GiB.
* **Windows only:** `store` and the IOCP engine are `cfg(windows)`. `hash`/`export`/`cache` are portable.

## Gaps
* The full 20.5 GB export has not been run. It needs shards 1–11 on D: (only 1–9 were present) and a test-file budget above 8 GB. The tool is ready; the partial 48-part export was verified.
* The torch cross-check in `ngram_ref.py` was not executed because the venv had no torch. The Python reference is a transcription, and its constants are proven equal to the checkpoint's buffers. Once torch is installed, re-run `ngram_ref.py` and it asserts torch == list implementation automatically.
* Hit rate on real text was not measured; it needs the tokenizer and a corpus. Worth measuring at integration with `StoreStats`.
* Windows IoRing was not used. IOCP already reaches the drive's limit (1.15M IOPS with 8 threads).
* There is no in-flight dedupe between an outstanding prefetch read and a new demand read for the same row. The demand path re-checks the cache only when its read is issued.

## API change requests
None are blocking. Nice-to-have:
1. `NgramStore::prefetch(&self, history: &[u32], candidates: &[u32])` with a default no-op, so `CausalLm`/M6 can pass sampler top-k or MTP drafts through the trait. Today it is the inherent method `EngramStore::prefetch_candidates`.
2. The SPEC text says the PLE is "layer 2", but tensor names are `layers.1.ple.*` because `ple_layer_ids` is 1-based. Please clarify this in SPEC §2 for M1.
