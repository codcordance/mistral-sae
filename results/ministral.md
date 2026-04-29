# Ministral Coverage Results (RTX 4070)

Model: `mistralai/Ministral-3-3B-Base-2512` (`bfloat16`, CUDA).

## Measurement scope

- Causal/sliced parity rows are single-step inference comparisons on the same prebuilt batch; no backward/optimizer.
- Compile-method and seq/batch benches are averaged over `warmup` + `iters`.
- In those LM benches, per-iteration latency includes batch generation/tokenization path used by the harness (`generate_batch`) plus model forward.
- Throughput is token activations per second from measured latency.
- Peak memory is incremental peak VRAM during each isolated case (includes model load/runtime allocations for that case).

## Causal parity

`seq_len=2048, batch_size=4, max_new_tokens=1`

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| default (baseline) | 35786.309 | 7.704 | - |
| only lm | 26600.857 | 6.858 | 0.000000e+00 |

## Sliced parity

`seq_len=2048, batch_size=4, max_layer=20`

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| default (baseline) | 36194.066 | 7.704 | - |
| only lm | 29850.951 | 6.858 | 0.000000e+00 |
| sliced lm | 2466.811 | 5.461 | 0.000000e+00 |

## Compile-method benchmark

`seq_len=2048, batch_size=4, max_layer=20, iters=30, warmup=3`

| context | attn | compile variant | fullgraph | latency (ms) | peak memory (GB) | status |
|---|---|---|---:|---:|---:|---|
| no_grad | sdpa | none | False | 2058.175 | 11.175 | ok |
| no_grad | sdpa | inductor_default | False | 840.858 | 6.175 | ok |
| no_grad | sdpa | inductor_default | True | 840.314 | 6.175 | ok |
| no_grad | sdpa | inductor_reduce_overhead | False | 840.202 | 6.175 | ok |
| no_grad | sdpa | inductor_reduce_overhead | True | 840.152 | 6.175 | ok |
| no_grad | sdpa | inductor_max_autotune | False | 841.043 | 6.175 | ok |
| no_grad | sdpa | inductor_max_autotune | True | 840.577 | 6.175 | ok |
| no_grad | sdpa | inductor_max_autotune_cudagraphs | False | 840.347 | 6.175 | ok |
| no_grad | sdpa | inductor_max_autotune_cudagraphs | True | 840.137 | 6.175 | ok |
| no_grad | flash_attention_2 | none | False | 823.944 | 6.125 | ok |
| no_grad | flash_attention_2 | inductor_default | False | 701.497 | 6.260 | ok |
| no_grad | flash_attention_2 | inductor_reduce_overhead | False | 700.806 | 6.159 | ok |
| no_grad | flash_attention_2 | inductor_max_autotune | False | 700.103 | 6.260 | ok |
| no_grad | flash_attention_2 | inductor_max_autotune_cudagraphs | False | 700.821 | 6.159 | ok |
| inference_mode | sdpa | none | False | 2114.894 | 11.175 | ok |
| inference_mode | sdpa | inductor_default | False | 906.637 | 6.175 | ok |
| inference_mode | sdpa | inductor_default | True | 910.144 | 6.175 | ok |
| inference_mode | sdpa | inductor_reduce_overhead | False | 886.334 | 6.175 | ok |
| inference_mode | sdpa | inductor_reduce_overhead | True | 855.270 | 6.175 | ok |
| inference_mode | sdpa | inductor_max_autotune | False | 845.365 | 6.175 | ok |
| inference_mode | sdpa | inductor_max_autotune | True | 841.772 | 6.175 | ok |
| inference_mode | sdpa | inductor_max_autotune_cudagraphs | False | 840.912 | 6.175 | ok |
| inference_mode | sdpa | inductor_max_autotune_cudagraphs | True | 840.110 | 6.175 | ok |
| inference_mode | flash_attention_2 | none | False | 824.276 | 6.125 | ok |
| inference_mode | flash_attention_2 | inductor_default | False | 701.583 | 6.260 | ok |
| inference_mode | flash_attention_2 | inductor_reduce_overhead | False | 701.418 | 6.159 | ok |
| inference_mode | flash_attention_2 | inductor_max_autotune | False | 701.517 | 6.260 | ok |
| inference_mode | flash_attention_2 | inductor_max_autotune_cudagraphs | False | 701.325 | 6.159 | ok |

## Sequence/batch benchmark

`context=inference_mode, attn=flash_attention_2, compile=inductor_max_autotune, fullgraph=False`

| seq len | batch size | latency (ms) | throughput (act/s) | peak memory (GB) | status |
|---:|---:|---:|---:|---:|---|
| 2048 | 4 | 700.829 | 11689.007 | 6.260 | ok |
| 2048 | 2 | 357.392 | 11460.791 | 5.865 | ok |
| 2048 | 1 | 181.288 | 11296.942 | 6.038 | ok |
| 1024 | 4 | 345.199 | 11865.616 | 5.865 | ok |
| 1024 | 2 | 173.438 | 11808.234 | 5.684 | ok |
| 1024 | 1 | 90.100 | 11365.209 | 5.754 | ok |
| 512 | 4 | 170.899 | 11983.657 | 5.684 | ok |
| 512 | 2 | 86.856 | 11789.591 | 5.596 | ok |
| 512 | 1 | 47.861 | 10697.731 | 5.620 | ok |
| 256 | 4 | 86.240 | 11873.903 | 5.596 | ok |
| 256 | 2 | 45.185 | 11331.158 | 5.554 | ok |
| 256 | 1 | 27.789 | 9212.267 | 5.549 | ok |

---

# Ministral Coverage Results (RTX PRO 6000 Blackwell)

Model: `mistralai/Mistral-Small-3.2-24B-Instruct-2506` and `mistralai/Ministral-3-3B-Base-2512` (`bfloat16`, CUDA).

## Causal parity

`seq_len=256, batch_size=16, max_new_tokens=1` (Mistral-Small-3.2-24B)

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| default (baseline) | 1169.650 | 48.029 | - |
| only lm | 1156.173 | 47.145 | 0.000000e+00 |

## Sliced parity

`seq_len=256, batch_size=16, max_layer=30` (Mistral-Small-3.2-24B)

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| default (baseline) | 1014.473 | 48.029 | - |
| only lm | 1014.353 | 47.145 | 0.000000e+00 |
| sliced lm | 851.433 | 34.688 | 0.000000e+00 |

## Compile-method benchmark

`seq_len=256, batch_size=16, max_layer=30, iters=30, warmup=3` (Mistral-Small-3.2-24B)

| context | attn | compile variant | fullgraph | latency (ms) | peak memory (GB) | status |
|---|---|---|---:|---:|---:|---|
| inference_mode | sdpa | none | False | 421.991 | 35.669 | ok |
| inference_mode | sdpa | inductor_default | False | 401.143 | 35.583 | ok |
| inference_mode | sdpa | inductor_default | True | 401.999 | 35.583 | ok |
| inference_mode | sdpa | inductor_reduce_overhead | False | 401.393 | 35.583 | ok |
| inference_mode | sdpa | inductor_reduce_overhead | True | 403.221 | 35.583 | ok |
| inference_mode | sdpa | inductor_max_autotune | False | 404.467 | 35.583 | ok |
| inference_mode | sdpa | inductor_max_autotune | True | 405.040 | 35.583 | ok |
| inference_mode | sdpa | inductor_max_autotune_cudagraphs | False | 405.830 | 35.583 | ok |
| inference_mode | sdpa | inductor_max_autotune_cudagraphs | True | 406.737 | 35.583 | ok |
| inference_mode | flash_attention_2 | none | False | 429.724 | 35.669 | ok |
| inference_mode | flash_attention_2 | inductor_default | False | 400.822 | 35.619 | ok |
| inference_mode | flash_attention_2 | inductor_reduce_overhead | False | 402.841 | 35.527 | ok |
| inference_mode | flash_attention_2 | inductor_max_autotune | False | 404.239 | 35.619 | ok |
| inference_mode | flash_attention_2 | inductor_max_autotune_cudagraphs | False | 399.632 | 35.703 | ok |
| inference_mode | sdpa | none | False | 425.237 | 35.669 | ok |
| inference_mode | sdpa | inductor_default | False | 403.530 | 35.583 | ok |
| inference_mode | sdpa | inductor_default | True | 402.856 | 35.583 | ok |
| inference_mode | sdpa | inductor_reduce_overhead | False | 402.727 | 35.583 | ok |
| inference_mode | sdpa | inductor_reduce_overhead | True | 402.092 | 35.583 | ok |
| inference_mode | sdpa | inductor_max_autotune | False | 404.679 | 35.583 | ok |
| inference_mode | sdpa | inductor_max_autotune | True | 406.130 | 35.583 | ok |
| inference_mode | sdpa | inductor_max_autotune_cudagraphs | False | 405.216 | 35.583 | ok |
| inference_mode | sdpa | inductor_max_autotune_cudagraphs | True | 404.369 | 35.583 | ok |
| inference_mode | flash_attention_2 | none | False | 423.639 | 35.669 | ok |
| inference_mode | flash_attention_2 | inductor_default | False | 400.251 | 35.611 | ok |
| inference_mode | flash_attention_2 | inductor_reduce_overhead | False | 401.565 | 35.527 | ok |
| inference_mode | flash_attention_2 | inductor_max_autotune | False | 407.074 | 35.619 | ok |
| inference_mode | flash_attention_2 | inductor_max_autotune_cudagraphs | False | 406.189 | 35.527 | ok |

*(Note: the log shows duplicate blocks for `sdpa` and `flash_attention_2`, presumably from multiple iterations or test variants)*

## Sequence/batch benchmark

`context=inference_mode, attn=flash_attention_2, compile=inductor_max_autotune, fullgraph=False` (Ministral-3-3B-Base-2512, max_layer=20)

| seq len | batch size | latency (ms) | throughput (act/s) | peak memory (GB) | status |
|---:|---:|---:|---:|---:|---|
| 2048 | 4 | 128.591 | 63705.903 | 6.259 | ok |
| 2048 | 2 | 68.273 | 59994.701 | 5.957 | ok |
| 2048 | 1 | 38.174 | 53649.260 | 6.013 | ok |
| 1024 | 4 | 65.969 | 62089.869 | 5.957 | ok |
| 1024 | 2 | 36.060 | 56794.431 | 5.780 | ok |
| 1024 | 1 | 22.112 | 46309.359 | 5.741 | ok |
| 512 | 4 | 35.325 | 57975.781 | 5.780 | ok |
| 512 | 2 | 19.256 | 53178.964 | 5.692 | ok |
| 512 | 1 | 15.273 | 33522.720 | 5.700 | ok |
| 256 | 4 | 19.447 | 52656.490 | 5.692 | ok |
| 256 | 2 | 11.916 | 42967.258 | 5.647 | ok |
| 256 | 1 | 14.426 | 17745.469 | 5.682 | ok |
