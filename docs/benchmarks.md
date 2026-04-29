# Benchmarks

## Table of Contents
- [Introduction](#introduction)
- [How to Run](#how-to-run)
- [Precision Policy (Parity vs Bench)](#precision-policy-parity-vs-bench)
- [NVIDIA GeForce RTX 4070 (test configuration)](#nvidia-geforce-rtx-4070-test-configuration)
  - [LLM: causal/sliced](#llm-causalsliced)
  - [LLM: compile methods](#llm-compile-methods)
  - [LLM: seq/batch](#llm-seqbatch)
  - [Encoders](#encoders)
  - [Decoders](#decoders)
  - [SAE](#sae)
- [NVIDIA RTX PRO 6000 Blackwell (real conditions)](#nvidia-rtx-pro-6000-blackwell-real-conditions)
  - [LLM: causal/sliced (RTX PRO 6000)](#llm-causalsliced-rtx-pro-6000)
  - [LLM: compile methods (RTX PRO 6000)](#llm-compile-methods-rtx-pro-6000)
  - [LLM: seq/batch (RTX PRO 6000)](#llm-seqbatch-rtx-pro-6000)
  - [Encoders (RTX PRO 6000)](#encoders-rtx-pro-6000)
  - [Decoders (RTX PRO 6000)](#decoders-rtx-pro-6000)
  - [SAE (RTX PRO 6000)](#sae-rtx-pro-6000)

## Introduction
This document tracks tests and benchmarks results for inference and sparse kernels. Thoose compares 
implementation/kernels variants (`torch`, `bag`, `gather`, `scatter`, `sliced lm`, ...), validate numerical parity
between them ("parity tests") and measure their latency, throughput, and/or peak memory. Each test and scenario run in
a dedicated subprocess to ensure strict isolation.

## How to Run

The easiest way to run the tests and benchmarks is to use the cli:

```bash
mistralsae test
```
A lot of differents settings for the tests and benchmark can be set in the config (refer to 
[Coverage Workloads](config.md#coverage-workloads)). Some settings override those values, for instance the model used
for the tests is `mistralai/Ministral-3-3B-Base-2512` instead of the main model. If you want to run the tests in "real 
conditions", you can disable this by setting `force_config` to true or by running the command with `--force-config` 
option:

```bash
mistralsae test --force-config
```

Please note that the full test and benchmark suite can take more than an hour to run. 

## Precision Policy (Parity vs Bench)
### Parity tests
Parity tests are designed to verify numerical equivalence across implementations, so they are run in **FP32**.
In coverage configuration terms, this means `parity_dtype = float32`, `parity_master_weights_dtype = float32`, and
`parity_forward_autocast_enabled = false`. Generally speaking, the latency on those tests should not be taken into
account, as their goal is only to measure the error against baseline.

### Performance benchmarks
Performance benchmarks are aimed at representative GPU runtime behavior, so they use mixed precision with
BF16 inputs, compute/accumulation and FP32 master weights, gradients and optimizer states. In coverage configuration,
this corresponds to `bench_dtype = bfloat16`, `bench_master_weights_dtype = float32`, 
`bench_forward_autocast_enabled = true`, and `bench_forward_autocast_dtype = bfloat16`.

---

## NVIDIA GeForce RTX 4070 (test configuration)
### LLM: causal/sliced
Configuration: `model_id = mistralai/Ministral-3-3B-Base-2512`, `dtype = bfloat16`, `device = cuda`.
`causal_test` uses `seq_len = 2048`, `batch_size = 4`, `max_new_tokens = 1`. `sliced_test` uses
`seq_len = 2048`, `batch_size = 4`, `max_layer = 20`.

#### Causal model
| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|----------------|-------------:|-----------------:|----------------------:|
| default        |    39411.930 |            7.704 |                     - |
| only lm        |    31288.385 |            6.858 |                   0.0 |

#### Sliced model
| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|----------------|-------------:|-----------------:|----------------------:|
| default        |    43407.355 |            7.704 |                     - |
| only lm        |    37047.023 |            6.858 |                   0.0 |
| sliced lm      |     3093.794 |            5.461 |                   0.0 |

Note: High latency is due to the use of shared memory (> 12 GB VRAM capacity of the GPU), idk why (yet).
Refer to the benchmark results on the bigger GPU for a more precise measurement of speed improvement.

### LLM: compile methods
Configuration: `model_id = mistralai/Ministral-3-3B-Base-2512`, `dtype = bfloat16`, `device = cuda`,
`seq_len = 2048`, `batch_size = 4`, `max_layer = 20`, with
`contexts = (no_grad, inference_mode)`, `attn_implementations = (sdpa, flash_attention_2)`,
and `compile_variants = (none, inductor_default, inductor_reduce_overhead, inductor_max_autotune, inductor_max_autotune_cudagraphs)`.
For SDPA, both `fullgraph = False/True` are tested; for `flash_attention_2`, only `fullgraph = False`.

#### Key points
- baseline `sdpa + none`: ~`2180 ms`
- compiled SDPA: ~`856-866 ms` (~2.5x speedup)
- `flash_attention_2 + none`: ~`839 ms`
- best observed regime: `flash_attention_2 + compile` ~`712-714 ms`

#### Full table
| context        | attn              | variant                          | fullgraph | latency (ms) | peak memory (GB) |
|----------------|-------------------|----------------------------------|-----------|-------------:|-----------------:|
| no_grad        | sdpa              | none                             | False     |     2180.058 |           11.175 |
| no_grad        | sdpa              | inductor_default                 | False     |      857.261 |            6.175 |
| no_grad        | sdpa              | inductor_default                 | True      |      856.926 |            6.175 |
| no_grad        | sdpa              | inductor_reduce_overhead         | False     |      856.414 |            6.175 |
| no_grad        | sdpa              | inductor_reduce_overhead         | True      |      866.229 |            6.175 |
| no_grad        | sdpa              | inductor_max_autotune            | False     |      857.290 |            6.175 |
| no_grad        | sdpa              | inductor_max_autotune            | True      |      857.166 |            6.175 |
| no_grad        | sdpa              | inductor_max_autotune_cudagraphs | False     |      856.304 |            6.175 |
| no_grad        | sdpa              | inductor_max_autotune_cudagraphs | True      |      856.931 |            6.175 |
| no_grad        | flash_attention_2 | none                             | False     |      839.355 |            6.125 |
| no_grad        | flash_attention_2 | inductor_default                 | False     |      713.830 |            6.260 |
| no_grad        | flash_attention_2 | inductor_reduce_overhead         | False     |      713.194 |            6.159 |
| no_grad        | flash_attention_2 | inductor_max_autotune            | False     |      713.076 |            6.260 |
| no_grad        | flash_attention_2 | inductor_max_autotune_cudagraphs | False     |      712.718 |            6.159 |
| inference_mode | sdpa              | none                             | False     |     2178.610 |           11.175 |
| inference_mode | sdpa              | inductor_default                 | False     |      857.361 |            6.175 |
| inference_mode | sdpa              | inductor_default                 | True      |      857.164 |            6.175 |
| inference_mode | sdpa              | inductor_reduce_overhead         | False     |      856.041 |            6.175 |
| inference_mode | sdpa              | inductor_reduce_overhead         | True      |      856.285 |            6.175 |
| inference_mode | sdpa              | inductor_max_autotune            | False     |      856.919 |            6.175 |
| inference_mode | sdpa              | inductor_max_autotune            | True      |      857.078 |            6.175 |
| inference_mode | sdpa              | inductor_max_autotune_cudagraphs | False     |      856.084 |            6.175 |
| inference_mode | sdpa              | inductor_max_autotune_cudagraphs | True      |      856.541 |            6.175 |
| inference_mode | flash_attention_2 | none                             | False     |      839.595 |            6.125 |
| inference_mode | flash_attention_2 | inductor_default                 | False     |      714.053 |            6.260 |
| inference_mode | flash_attention_2 | inductor_reduce_overhead         | False     |      713.498 |            6.159 |
| inference_mode | flash_attention_2 | inductor_max_autotune            | False     |      713.609 |            6.260 |
| inference_mode | flash_attention_2 | inductor_max_autotune_cudagraphs | False     |      713.657 |            6.159 |

### LLM: seq/batch
Configuration: `model_id = mistralai/Ministral-3-3B-Base-2512`, `dtype = bfloat16`, `device = cuda`,
`max_layer = 20`, `seq_lens = (2048, 1024, 512, 256)`, `batch_sizes = (4, 2, 1)`,
`context_mode = inference_mode`, `attn_implementation = flash_attention_2`,
`compile_variant = inductor_max_autotune`, `fullgraph = False`.

| seq len | batch | latency (ms) | throughput (act/s) | peak memory (GB) |
|--------:|------:|-------------:|-------------------:|-----------------:|
|    2048 |     4 |      713.285 |          11484.890 |            6.260 |
|    2048 |     2 |      363.847 |          11257.484 |            5.865 |
|    2048 |     1 |      186.448 |          10984.284 |            6.038 |
|    1024 |     4 |      351.299 |          11659.593 |            5.865 |
|    1024 |     2 |      176.877 |          11578.659 |            5.684 |
|    1024 |     1 |       91.960 |          11135.303 |            5.754 |
|     512 |     4 |      174.026 |          11768.345 |            5.684 |
|     512 |     2 |       88.339 |          11591.755 |            5.596 |
|     512 |     1 |       49.338 |          10377.336 |            5.620 |
|     256 |     4 |       87.876 |          11652.752 |            5.596 |
|     256 |     2 |       46.329 |          11051.330 |            5.554 |
|     256 |     1 |       29.870 |           8570.596 |            5.549 |

### Encoders
Configuration: parity tests use FP32 with `d_in = 64`, `d_out = 512`, `batch_size = 64`, `seed = 42`
(`k = 16` for TopK parity). Benchmarks use BF16 with `d_in = 1024`, `d_out = 65536`,
`batch_size = 4096`, `iters = 1000`, `warmup = 10` (`k = 64` for TopK bench).

#### Parity (FP32)
- Dynamic gather vs torch: max error `4.656613e-10`
- TopK gather/scatter vs torch: errors `0.0`

#### Bench (mixed BF16)
| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) |
|----------------|-------------:|-------------------:|-----------------:|
| dynamic gather |       28.011 |         146226.126 |            1.772 |
| dynamic torch  |       38.353 |         106798.231 |            1.781 |

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) |
|----------------|-------------:|-------------------:|-----------------:|
| topk gather    |       29.130 |         140609.668 |            1.511 |
| topk scatter   |       34.856 |         117513.248 |            1.511 |
| topk torch     |       39.260 |         104331.124 |            1.641 |

### Decoders
Configuration: parity tests use FP32 with `d_in = 128`, `d_out = 512`, `batch_size = 128`,
`points_per_sample = 32`, `seed = 42`. Benchmarks use BF16 with
`d_in = 65536`, `d_out = 1024`, `batch_size = 4096`, `points_per_sample = 64`, `iters = 100`, `warmup = 10`.

#### Parity (FP32)
- Dynamic parity: max errors around `1e-7`
- TopK parity: max errors around `1e-7`

#### Bench (mixed BF16)
| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) |
|----------------|-------------:|-------------------:|-----------------:|
| decoder/torch  |       69.813 |          58671.285 |            2.850 |
| decoder/bag    |       46.396 |          88282.523 |            1.624 |
| decoder/gather |       38.280 |         107000.833 |            1.633 |

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) |
|----------------|-------------:|-------------------:|-----------------:|
| decoder/torch  |       72.327 |          56631.467 |            2.848 |
| decoder/bag    |       48.587 |          84301.848 |            1.622 |
| decoder/gather |       38.450 |         106526.579 |            1.631 |

### SAE
Configuration: parity tests use FP32 with `d_in = 64`, `d_hidden = 512`, `batch_size = 64`, `seed = 42`
(`k = 16` for TopK parity). Benchmarks use BF16 with `d_in = 1024`, `d_hidden = 65536`,
`batch_size = 4096`, `iters = 100`, `warmup = 10` (`k = 64` for TopK bench).
SAE compile bench uses `encoder_type = dynamic`, `encoder_implementation = gather`,
`decoder_implementation = gather`, `d_in = 1024`, `d_hidden = 65536`, `k = 64`,
`batch_size = 4096`, `iters = 100`, `warmup = 10`.

#### Parity (FP32)
- Dynamic parity: recon/grad max errors in `1e-8` to `1e-7` range
- TopK parity: recon/grad max errors in `1e-7` range

#### SAE bench (mixed BF16)
| implementation        | latency (ms) | throughput (tok/s) | peak memory (GB) |
|-----------------------|-------------:|-------------------:|-----------------:|
| dynamic/torch-torch   |      108.267 |          37832.378 |            5.678 |
| dynamic/torch-bag     |       66.469 |          61623.020 |            2.725 |
| dynamic/torch-gather  |       66.041 |          62021.907 |            3.668 |
| dynamic/gather-torch  |       99.725 |          41072.745 |            5.678 |
| dynamic/gather-bag    |       57.128 |          71698.852 |            2.717 |
| dynamic/gather-gather |       53.700 |          76275.009 |            3.659 |

| implementation      | latency (ms) | throughput (tok/s) | peak memory (GB) |
|---------------------|-------------:|-------------------:|-----------------:|
| topk/torch-torch    |      112.182 |          36512.102 |            5.676 |
| topk/torch-bag      |       68.259 |          60007.036 |            2.723 |
| topk/torch-gather   |       65.966 |          62092.459 |            3.135 |
| topk/gather-torch   |       98.415 |          41619.779 |            5.676 |
| topk/gather-bag     |       58.883 |          69562.223 |            2.715 |
| topk/gather-gather  |       56.219 |          72858.293 |            3.127 |
| topk/scatter-torch  |      105.212 |          38931.032 |            5.676 |
| topk/scatter-bag    |       64.383 |          63619.497 |            2.715 |
| topk/scatter-gather |       59.331 |          69036.138 |            3.127 |

#### SAE compile bench (mixed BF16)
| compile variant                  | latency (ms) | throughput (tok/s) | peak memory (GB) |
|----------------------------------|-------------:|-------------------:|-----------------:|
| none                             |       52.819 |          77547.638 |            3.659 |
| inductor_default                 |       44.920 |          91184.486 |            2.738 |
| inductor_reduce_overhead         |       48.994 |          83602.034 |            2.720 |
| inductor_max_autotune            |       44.922 |          91179.560 |            2.738 |
| inductor_max_autotune_cudagraphs |       48.981 |          83624.386 |            2.720 |

---

## NVIDIA RTX PRO 6000 Blackwell (real conditions)
These results were captured with `mistralsae test` in real conditions (`force_config = false`).
Only integration workloads are reported below.

### LLM: causal/sliced (RTX PRO 6000)
Configuration: `model_id = mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `dtype = bfloat16`, `device = cuda`.
`causal_test` uses `seq_len = 256`, `batch_size = 16`, `max_new_tokens = 3`. `sliced_test` uses
`seq_len = 256`, `batch_size = 16`, `max_layer = 30`.

#### Causal model
| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|----------------|-------------:|-----------------:|----------------------:|
| default        |     1266.367 |           48.029 |                     - |
| only lm        |     1227.090 |           47.145 |                   0.0 |

#### Sliced model
| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|----------------|-------------:|-----------------:|----------------------:|
| default        |     1047.641 |           48.029 |                     - |
| only lm        |     1042.040 |           47.145 |                   0.0 |
| sliced lm      |      834.711 |           34.688 |                   0.0 |

### LLM: compile methods (RTX PRO 6000)
Configuration: `model_id = mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `dtype = bfloat16`, `device = cuda`,
`seq_len = 256`, `batch_size = 16`, `max_layer = 30`, `iters = 30`, `warmup = 3`.

| context        | attn              | variant                          | fullgraph | latency (ms) | peak memory (GB) |
|----------------|-------------------|----------------------------------|-----------|-------------:|-----------------:|
| no_grad        | sdpa              | none                             | False     |      560.140 |           35.669 |
| no_grad        | sdpa              | inductor_default                 | False     |      557.593 |           35.583 |
| no_grad        | sdpa              | inductor_default                 | True      |      561.871 |           35.583 |
| no_grad        | sdpa              | inductor_reduce_overhead         | False     |      564.837 |           35.583 |
| no_grad        | sdpa              | inductor_reduce_overhead         | True      |      565.963 |           35.583 |
| no_grad        | sdpa              | inductor_max_autotune            | False     |      567.787 |           35.667 |
| no_grad        | sdpa              | inductor_max_autotune            | True      |      567.919 |           35.667 |
| no_grad        | sdpa              | inductor_max_autotune_cudagraphs | False     |      566.170 |           35.583 |
| no_grad        | sdpa              | inductor_max_autotune_cudagraphs | True      |      567.727 |           35.583 |
| no_grad        | flash_attention_2 | none                             | False     |      588.693 |           35.669 |
| no_grad        | flash_attention_2 | inductor_default                 | False     |      564.489 |           35.611 |
| no_grad        | flash_attention_2 | inductor_reduce_overhead         | False     |      561.044 |           35.527 |
| no_grad        | flash_attention_2 | inductor_max_autotune            | False     |      561.554 |           35.703 |
| no_grad        | flash_attention_2 | inductor_max_autotune_cudagraphs | False     |      561.478 |           35.527 |
| inference_mode | sdpa              | none                             | False     |      587.905 |           35.669 |
| inference_mode | sdpa              | inductor_default                 | False     |      567.317 |           35.583 |
| inference_mode | sdpa              | inductor_default                 | True      |      569.846 |           35.583 |
| inference_mode | sdpa              | inductor_reduce_overhead         | False     |      561.360 |           35.583 |
| inference_mode | sdpa              | inductor_reduce_overhead         | True      |      567.900 |           35.583 |
| inference_mode | sdpa              | inductor_max_autotune            | False     |      568.737 |           35.667 |
| inference_mode | sdpa              | inductor_max_autotune            | True      |      569.433 |           35.667 |
| inference_mode | sdpa              | inductor_max_autotune_cudagraphs | False     |      563.996 |           35.583 |
| inference_mode | sdpa              | inductor_max_autotune_cudagraphs | True      |      567.051 |           35.583 |
| inference_mode | flash_attention_2 | none                             | False     |      588.531 |           35.669 |
| inference_mode | flash_attention_2 | inductor_default                 | False     |      555.516 |           35.611 |
| inference_mode | flash_attention_2 | inductor_reduce_overhead         | False     |      561.846 |           35.527 |
| inference_mode | flash_attention_2 | inductor_max_autotune            | False     |      561.762 |           35.703 |
| inference_mode | flash_attention_2 | inductor_max_autotune_cudagraphs | False     |      556.024 |           35.527 |

### LLM: seq/batch (RTX PRO 6000)
Configuration: `model_id = mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `dtype = bfloat16`, `device = cuda`,
`max_layer = 30`, `seq_lens = (4096, 2048, 1024, 512, 256)`, `batch_sizes = (32, 16, 8, 4, 2, 1)`,
`context_mode = inference_mode`, `attn_implementation = flash_attention_2`,
`compile_variant = inductor_max_autotune`, `fullgraph = False`, `iters = 30`, `warmup = 3`.

| seq len | batch | latency (ms) | throughput (act/s) | peak memory (GB) |
|--------:|------:|-------------:|-------------------:|-----------------:|
|    4096 |    32 |     7431.354 |          17637.702 |           63.978 |
|    4096 |    16 |     9011.626 |           7272.384 |           48.120 |
|    4096 |     8 |     4543.918 |           7211.398 |           41.476 |
|    4096 |     4 |     2328.368 |           7036.687 |           38.153 |
|    4096 |     2 |     1193.593 |           6863.314 |           36.576 |
|    4096 |     1 |      578.340 |           7082.340 |           36.259 |
|    2048 |    32 |     8928.986 |           7339.691 |           48.119 |
|    2048 |    16 |     4507.234 |           7270.090 |           41.475 |
|    2048 |     8 |     2320.657 |           7060.071 |           38.153 |
|    2048 |     4 |     1172.590 |           6986.246 |           36.576 |
|    2048 |     2 |      566.069 |           7235.870 |           35.703 |
|    2048 |     1 |      289.696 |           7069.484 |           35.562 |
|    1024 |    32 |     4512.791 |           7261.138 |           41.475 |
|    1024 |    16 |     2282.218 |           7178.982 |           38.153 |
|    1024 |     8 |     1166.373 |           7023.482 |           36.575 |
|    1024 |     4 |      561.108 |           7299.847 |           35.703 |
|    1024 |     2 |      286.803 |           7140.780 |           35.338 |
|    1024 |     1 |      148.721 |           6885.355 |           35.288 |
|     512 |    32 |     2312.738 |           7084.243 |           38.153 |
|     512 |    16 |     1147.318 |           7140.133 |           36.575 |
|     512 |     8 |      558.299 |           7336.571 |           35.703 |
|     512 |     4 |      284.909 |           7188.265 |           35.338 |
|     512 |     2 |      147.149 |           6958.922 |           35.084 |
|     512 |     1 |       80.382 |           6369.547 |           35.227 |
|     256 |    32 |     1137.175 |           7203.817 |           36.575 |
|     256 |    16 |      557.845 |           7342.545 |           35.703 |
|     256 |     8 |      285.849 |           7164.622 |           35.338 |
|     256 |     4 |      147.752 |           6930.549 |           35.084 |
|     256 |     2 |       79.167 |           6467.300 |           34.957 |
|     256 |     1 |       46.383 |           5519.287 |           34.892 |

### Encoders (RTX PRO 6000)
Parity runs used FP32 (`d_in = 64`, `d_out = 512`, `batch_size = 64`, `k = 16` for TopK).
Bench runs used BF16 (`d_in = 5120`, `d_out = 286720`, `batch_size = 4096`, `k = 64`, `iters = 30`, `warmup = 3`).

#### Parity (FP32)
| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|----------------|-------------:|-----------------:|----------------------:|
| torch          |      265.988 |            0.019 |                     - |
| dynamic gather |    42154.555 |            0.279 |                   0.0 |

Dynamic gradient parity: `max_abs_diff(weight)=4.656613e-10`, `max_abs_diff(bias)=4.656613e-10`.

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|----------------|-------------:|-----------------:|----------------------:|
| torch          |      199.512 |            0.018 |                     - |
| topk gather    |    41285.035 |            0.278 |                   0.0 |
| topk scatter   |     9638.345 |            0.278 |                   0.0 |

#### Bench (mixed BF16)
| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) |
|----------------|-------------:|-------------------:|-----------------:|
| dynamic gather |      135.783 |          30165.725 |           29.422 |
| dynamic torch  |      173.874 |          23557.323 |           29.430 |

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) |
|----------------|-------------:|-------------------:|-----------------:|
| topk gather    |      140.213 |          29212.673 |           29.420 |
| topk scatter   |      149.574 |          27384.485 |           29.420 |
| topk torch     |      177.688 |          23051.605 |           29.429 |

### Decoders (RTX PRO 6000)
Parity runs used FP32 (`d_in = 128`, `d_out = 512`, `batch_size = 128`, `points_per_sample = 32`).
Bench runs used BF16 (`d_in = 286720`, `d_out = 5120`, `batch_size = 4096`, `points_per_sample = 64`,
`iters = 30`, `warmup = 3`).

#### Parity (FP32)
| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|----------------|-------------:|-----------------:|----------------------:|
| decoder/torch  |      236.305 |            0.019 |                     - |
| decoder/bag    |      188.759 |            0.002 |          1.490116e-07 |
| decoder/gather |    39271.254 |            0.270 |          1.490116e-07 |

Dynamic decoder parity:
`max_abs_diff(recon)=1.490116e-07`, `max_abs_diff(weight_grad)=1.490116e-07`,
`max_abs_diff(bias_grad)=1.164153e-10`, `max_abs_diff(sparsity_term)=1.907349e-06`.

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|----------------|-------------:|-----------------:|----------------------:|
| decoder/torch  |      238.378 |            0.019 |                     - |
| decoder/bag    |      169.308 |            0.002 |          1.490116e-07 |
| decoder/gather |    39017.035 |            0.270 |          1.341105e-07 |

Default decoder parity:
`max_abs_diff(recon)=1.490116e-07`, `max_abs_diff(weight_grad)=1.788139e-07`,
`max_abs_diff(bias_grad)=1.164153e-10`, `max_abs_diff(sparsity_term)=1.907349e-06`.

#### Bench (mixed BF16)
| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|----------------|-------------:|-------------------:|-----------------:|----------:|
| decoder/torch  |      224.409 |          18252.383 |           37.649 |  0.707838 |
| decoder/bag    |      146.017 |          28051.489 |           35.282 |  0.707838 |
| decoder/gather |      118.628 |          34528.241 |           35.326 |  0.707845 |

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|----------------|-------------:|-------------------:|-----------------:|----------:|
| decoder/torch  |      226.125 |          18113.904 |           37.646 |  0.707838 |
| decoder/bag    |      145.865 |          28080.793 |           35.279 |  0.707838 |
| decoder/gather |      118.334 |          34613.744 |           35.323 |  0.707845 |

### SAE (RTX PRO 6000)
SAE parity runs used FP32 (`d_in = 64`, `d_hidden = 512`, `batch_size = 64`, `k = 16`).
SAE benches used BF16 (`d_in = 5120`, `d_hidden = 286720`, `batch_size = 4096`, `k = 64`,
`iters = 30`, `warmup = 3`).
SAE compile bench used `encoder_type = dynamic`, `encoder_implementation = gather`,
`decoder_implementation = gather`, `d_in = 5120`, `d_hidden = 286720`, `k = 64`,
`batch_size = 4096`, `iters = 30`, `warmup = 3`.

#### Parity (FP32)
| implementation        | latency (ms) | peak memory (GB) | abs error vs baseline |
|-----------------------|-------------:|-----------------:|----------------------:|
| dynamic/torch-torch   |      304.464 |            0.019 |                     - |
| dynamic/torch-bag     |      326.233 |            0.019 |          2.980232e-08 |
| dynamic/torch-gather  |    39175.723 |            0.279 |          2.980232e-08 |
| dynamic/gather-torch  |    19605.367 |            0.287 |                   0.0 |
| dynamic/gather-bag    |    19709.846 |            0.279 |          2.980232e-08 |
| dynamic/gather-gather |    38864.867 |            0.279 |          2.980232e-08 |

Dynamic SAE parity:
`max_abs_diff(recon)=2.980232e-08`, `max_abs_diff(grad_encoder_weight)=5.587935e-09`,
`max_abs_diff(grad_decoder_weight)=2.328306e-10`.

| implementation      | latency (ms) | peak memory (GB) | abs error vs baseline |
|---------------------|-------------:|-----------------:|----------------------:|
| topk/torch-torch    |      305.757 |            0.019 |                     - |
| topk/torch-bag      |      311.251 |            0.019 |          2.384186e-07 |
| topk/torch-gather   |    38871.516 |            0.279 |          2.384186e-07 |
| topk/gather-torch   |    19659.078 |            0.287 |                   0.0 |
| topk/gather-bag     |    19709.869 |            0.279 |          2.384186e-07 |
| topk/gather-gather  |    38799.145 |            0.279 |          2.384186e-07 |
| topk/scatter-torch  |     6526.737 |            0.287 |                   0.0 |
| topk/scatter-bag    |     6615.505 |            0.279 |          2.384186e-07 |
| topk/scatter-gather |    44760.352 |            0.279 |          2.384186e-07 |

TopK SAE parity:
`max_abs_diff(recon)=2.384186e-07`, `max_abs_diff(grad_encoder_weight)=2.384186e-07`,
`max_abs_diff(grad_decoder_weight)=1.788139e-07`.

#### SAE bench (mixed BF16)
| implementation        | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|-----------------------|-------------:|-------------------:|-----------------:|----------:|
| dynamic/torch-torch   |      453.560 |           9030.780 |           61.181 | 17.296101 |
| dynamic/torch-bag     |      312.534 |          13105.769 |           58.834 | 17.296097 |
| dynamic/torch-gather  |      303.334 |          13503.276 |           58.833 | 17.296200 |
| dynamic/gather-torch  |      424.010 |           9660.139 |           61.181 | 17.296436 |
| dynamic/gather-bag    |      279.851 |          14636.365 |           58.825 | 17.296436 |
| dynamic/gather-gather |      264.749 |          15471.282 |           58.824 | 17.296520 |

| implementation      | latency (ms) | throughput (tok/s) | peak memory (GB) |   last loss |
|---------------------|-------------:|-------------------:|-----------------:|------------:|
| topk/torch-torch    |      459.571 |           8912.663 |           61.179 | 4933.902832 |
| topk/torch-bag      |      318.546 |          12858.406 |           58.831 | 4933.902832 |
| topk/torch-gather   |      304.958 |          13431.377 |           58.831 | 4933.898438 |
| topk/gather-torch   |      421.807 |           9710.608 |           61.179 | 4933.904785 |
| topk/gather-bag     |      284.723 |          14385.918 |           58.822 | 4933.903809 |
| topk/gather-gather  |      263.765 |          15528.994 |           58.822 | 4933.908203 |
| topk/scatter-torch  |      434.974 |           9416.654 |           61.179 | 4933.902832 |
| topk/scatter-bag    |      292.632 |          13997.087 |           58.822 | 4933.902832 |
| topk/scatter-gather |      274.371 |          14928.718 |           58.822 | 4933.898438 |

#### SAE compile bench (mixed BF16)
| compile variant                  | latency (ms) | throughput (tok/s) | peak memory (GB) |
|----------------------------------|-------------:|-------------------:|-----------------:|
| none                             |      263.093 |          15568.666 |           58.824 |
| inductor_default                 |      232.314 |          17631.275 |           58.824 |
| inductor_reduce_overhead         |      234.746 |          17448.618 |           58.815 |
| inductor_max_autotune            |      232.447 |          17621.253 |           58.824 |
| inductor_max_autotune_cudagraphs |      234.406 |          17473.991 |           58.815 |
