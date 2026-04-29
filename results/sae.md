# SAE Coverage Results (RTX 4070)

Run source: integration coverage logs, March 2026.

## Measurement scope

- SAE parity timings are one seeded step: `encoder+decoder forward -> loss -> backward`, without `optimizer.step()`.
- SAE bench timings are averaged over `warmup` + `iters` with CUDA events.
- In SAE bench, each iteration generates a new random dense batch and runs full train step: `zero_grad -> forward (AMP) -> backward -> AdamW step`.
- SAE compile bench uses the same per-iteration step as SAE bench; only `torch.compile` variant changes.
- Compile setup is done before timing; runtime graph specialization that happens on first execution is mostly absorbed by warmup.
- Throughput is computed from batch size and measured step latency.
- Peak memory is incremental peak VRAM during the isolated case (includes model/runtime allocations for that case).

## SAE parity (FP32)

### Dynamic variants

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| dynamic/torch-torch (baseline) | 185.506 | 0.019 | - |
| dynamic/torch-bag | 197.093 | 0.019 | 2.980232e-08 |
| dynamic/torch-gather | 424.954 | 0.019 | 2.980232e-08 |
| dynamic/gather-torch | 19707.768 | 0.287 | 0.000000e+00 |
| dynamic/gather-bag | 19741.336 | 0.279 | 2.980232e-08 |
| dynamic/gather-gather | 338.741 | 0.010 | 2.980232e-08 |

Parity summary: `max_abs_diff(recon)=2.980232e-08`, `max_abs_diff(grad_encoder_weight)=3.725290e-09`, `max_abs_diff(grad_decoder_weight)=2.328306e-10`.

### TopK variants

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| topk/torch-torch (baseline) | 167.082 | 0.019 | - |
| topk/torch-bag | 181.186 | 0.019 | 2.384186e-07 |
| topk/torch-gather | 355.219 | 0.019 | 2.384186e-07 |
| topk/gather-torch | 19706.289 | 0.287 | 0.000000e+00 |
| topk/gather-bag | 19742.277 | 0.279 | 2.384186e-07 |
| topk/gather-gather | 352.074 | 0.011 | 2.384186e-07 |
| topk/scatter-torch | 6373.711 | 0.287 | 0.000000e+00 |
| topk/scatter-bag | 6364.891 | 0.279 | 2.384186e-07 |
| topk/scatter-gather | 355.443 | 0.011 | 2.384186e-07 |

Parity summary: `max_abs_diff(recon)=2.384186e-07`, `max_abs_diff(grad_encoder_weight)=2.384186e-07`, `max_abs_diff(grad_decoder_weight)=2.384186e-07`.

## SAE bench (AMP BF16)

### Dynamic (`d_in=1024, d_hidden=65536, k=64, batch=4096, iters=100, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| dynamic/torch-torch | 117.251 | 34933.730 | 5.678 | 8.130948 |
| dynamic/torch-bag | 71.827 | 57025.768 | 2.725 | 8.130951 |
| dynamic/torch-gather | 69.165 | 59220.499 | 3.668 | 8.130814 |
| dynamic/gather-torch | 105.711 | 38747.216 | 5.678 | 8.130958 |
| dynamic/gather-bag | 60.398 | 67817.124 | 2.717 | 8.130958 |
| dynamic/gather-gather | 59.398 | 68958.230 | 3.659 | 8.130936 |

### TopK (`d_in=1024, d_hidden=65536, k=64, batch=4096, iters=100, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| topk/torch-torch | 117.414 | 34885.025 | 5.676 | 2859.391602 |
| topk/torch-bag | 71.311 | 57438.728 | 2.723 | 2859.392090 |
| topk/torch-gather | 67.514 | 60668.456 | 3.135 | 2859.380615 |
| topk/gather-torch | 104.200 | 39308.911 | 5.676 | 2859.375732 |
| topk/gather-bag | 65.195 | 62826.678 | 2.715 | 2859.376465 |
| topk/gather-gather | 57.164 | 71653.832 | 3.127 | 2859.372070 |
| topk/scatter-torch | 109.572 | 37381.712 | 5.676 | 2859.393555 |
| topk/scatter-bag | 66.763 | 61351.358 | 2.715 | 2859.393555 |
| topk/scatter-gather | 62.735 | 65290.396 | 3.127 | 2859.374023 |

## SAE compile bench (AMP BF16)

Configuration: `encoder_type=dynamic`, `encoder_implementation=gather`, `decoder_implementation=gather`, `d_in=1024`, `d_hidden=65536`, `k=64`, `batch=4096`, `iters=100`, `warmup=10`.

| compile variant | latency (ms) | throughput (tok/s) | peak memory (GB) | status |
|---|---:|---:|---:|---|
| none | 59.058 | 69355.545 | 3.659 | ok |
| inductor_default | 49.618 | 82550.122 | 2.738 | ok |
| inductor_reduce_overhead | 55.792 | 73415.046 | 2.720 | ok |
| inductor_max_autotune | 49.680 | 82447.171 | 2.738 | ok |
| inductor_max_autotune_cudagraphs | 53.415 | 76681.865 | 2.720 | ok |

---

# SAE Coverage Results (RTX PRO 6000 Blackwell)

Run source: integration coverage logs, Nvidia RTX PRO 6000 Blackwell Server Edition.

## SAE parity (FP32)

### Dynamic variants

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| dynamic/torch-torch (baseline) | 495.564 | 0.019 | - |
| dynamic/torch-bag | 533.178 | 0.019 | 1.490116e-08 |
| dynamic/torch-gather | 1087.400 | 0.019 | 1.490116e-08 |
| dynamic/gather-torch | 20657.920 | 0.287 | 0.000000e+00 |
| dynamic/gather-bag | 20690.344 | 0.279 | 1.490116e-08 |
| dynamic/gather-gather | 976.927 | 0.010 | 1.490116e-08 |

Parity summary: `max_abs_diff(recon)=1.490116e-08`, `max_abs_diff(grad_encoder_weight)=5.587935e-09`, `max_abs_diff(grad_decoder_weight)=2.328306e-10`.

### TopK variants

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| topk/torch-torch (baseline) | 490.556 | 0.019 | - |
| topk/torch-bag | 509.238 | 0.019 | 2.384186e-07 |
| topk/torch-gather | 1013.503 | 0.019 | 2.384186e-07 |
| topk/gather-torch | 20738.908 | 0.287 | 0.000000e+00 |
| topk/gather-bag | 20749.279 | 0.279 | 2.384186e-07 |
| topk/gather-gather | 1000.547 | 0.011 | 2.384186e-07 |
| topk/scatter-torch | 7111.599 | 0.287 | 0.000000e+00 |
| topk/scatter-bag | 7113.383 | 0.279 | 2.384186e-07 |
| topk/scatter-gather | 1005.357 | 0.011 | 2.384186e-07 |

Parity summary: `max_abs_diff(recon)=2.384186e-07`, `max_abs_diff(grad_encoder_weight)=3.576279e-07`, `max_abs_diff(grad_decoder_weight)=1.788139e-07`.

## SAE bench (AMP BF16)

### Dynamic (`d_in=1024, d_hidden=65536, k=64, batch=4096, iters=100, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| dynamic/torch-torch | 26.715 | 153322.356 | 5.678 | 7.859114 |
| dynamic/torch-bag | 18.062 | 226770.572 | 2.758 | 7.859105 |
| dynamic/torch-gather | 16.961 | 241489.810 | 3.663 | 7.859184 |
| dynamic/gather-torch | 24.751 | 165485.759 | 5.678 | 7.859116 |
| dynamic/gather-bag | 16.207 | 252731.718 | 2.717 | 7.859119 |
| dynamic/gather-gather | 15.118 | 270935.781 | 3.655 | 7.859061 |

### TopK (`d_in=1024, d_hidden=65536, k=64, batch=4096, iters=100, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| topk/torch-torch | 26.903 | 152251.795 | 5.676 | 2853.808594 |
| topk/torch-bag | 18.313 | 223666.138 | 2.756 | 2853.808594 |
| topk/torch-gather | 17.031 | 240500.341 | 3.135 | 2853.818848 |
| topk/gather-torch | 25.205 | 162510.619 | 5.676 | 2853.812256 |
| topk/gather-bag | 16.619 | 246464.108 | 2.715 | 2853.812744 |
| topk/gather-gather | 15.331 | 267171.712 | 3.127 | 2853.829102 |
| topk/scatter-torch | 25.854 | 158429.374 | 5.676 | 2853.805420 |
| topk/scatter-bag | 17.284 | 236988.018 | 2.715 | 2853.804932 |
| topk/scatter-gather | 15.999 | 256023.420 | 3.127 | 2853.811768 |

## SAE compile bench (AMP BF16)

Configuration: `encoder_type=dynamic`, `encoder_implementation=gather`, `decoder_implementation=gather`, `d_in=256`, `d_hidden=4096`, `k=64`, `batch=256`, `iters=10`, `warmup=2`.

| compile variant | latency (ms) | throughput (tok/s) | peak memory (GB) | status |
|---|---:|---:|---:|---|
| none | 2.574 | 99454.494 | 0.294 | ok |
| inductor_default | 2.832 | 90394.258 | 0.296 | ok |
| inductor_reduce_overhead | 11.675 | 21926.693 | 0.287 | ok |
| inductor_max_autotune | 3.004 | 85228.877 | 0.287 | ok |
| inductor_max_autotune_cudagraphs | 11.026 | 23216.872 | 0.287 | ok |
