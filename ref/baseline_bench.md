# llama.cpp b13030 baselines (RTX 4060 Ti, Q8_0, flash-attn, all layers on GPU) — Sun Dec  6 23:12:41     2026

## gemma-4-E2B-it-Q8_0.gguf
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| gemma4 E2B Q8_0                |   4.61 GiB |     4.65 B | CUDA       |  99 |   1 |           pp512 |   16539.90 ± 4555.44 |
| gemma4 E2B Q8_0                |   4.61 GiB |     4.65 B | CUDA       |  99 |   1 |          pp2048 |    24207.91 ± 222.23 |
| gemma4 E2B Q8_0                |   4.61 GiB |     4.65 B | CUDA       |  99 |   1 |           tg128 |         90.63 ± 0.51 |

build: a0292428f (13030)

## Ministral-3-3B-Instruct-2512-Q8_0.gguf
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| mistral3 3B Q8_0               |   3.39 GiB |     3.43 B | CUDA       |  99 |   1 |           pp512 |      8468.61 ± 36.98 |
| mistral3 3B Q8_0               |   3.39 GiB |     3.43 B | CUDA       |  99 |   1 |          pp2048 |      8051.95 ± 74.87 |
| mistral3 3B Q8_0               |   3.39 GiB |     3.43 B | CUDA       |  99 |   1 |           tg128 |         66.38 ± 2.01 |

build: a0292428f (13030)

## long context decode (depth 32K)
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| gemma4 E2B Q8_0                |   4.61 GiB |     4.65 B | CUDA       |  99 |   1 |   tg64 @ d32768 |         71.52 ± 3.05 |

build: a0292428f (13030)
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| mistral3 3B Q8_0               |   3.39 GiB |     3.43 B | CUDA       |  99 |   1 |   tg64 @ d32768 |          6.59 ± 1.24 |

build: a0292428f (13030)
