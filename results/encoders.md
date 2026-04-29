# Encoder Coverage Results (RTX 4070)

Run source: integration coverage logs, March 2026.

## Measurement scope

- Parity timings are one seeded step: forward + loss + backward, without `optimizer.step()`.
- Bench timings are averaged over `warmup` + `iters` with CUDA events.
- In encoder bench, each iteration generates a new random dense batch (`torch.randn`) and runs full train step: `zero_grad -> forward (AMP) -> backward -> AdamW step`.
- Throughput is computed from batch size and measured step latency.
- Peak memory is incremental peak VRAM during the isolated case (includes model/runtime allocations for that case).

## Encoder parity (FP32)

### Dynamic

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| torch (baseline) | 402.444 | 0.019 | - |
| dynamic gather | 23458.615 | 0.279 | 0.000000e+00 |

Gradient parity: `max_abs_diff(weight)=4.656613e-10`, `max_abs_diff(bias)=3.492460e-10`.

### TopK

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| torch (baseline) | 119.284 | 0.018 | - |
| topk gather | 20552.789 | 0.278 | 0.000000e+00 |
| topk scatter | 6877.485 | 0.278 | 0.000000e+00 |

## Encoder bench (AMP BF16)

### Dynamic (`d_in=1024, d_out=65536, batch=4096, iters=1000, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| dynamic gather | 27.498 | 148954.531 | 1.787 | 0.013154 |
| dynamic torch | 37.553 | 109072.205 | 1.796 | 0.013139 |

Kernel tuning (winner): `[tSpMM_gather_kernel] BLOCK_TOKENS=8, BLOCK_D=256, num_warps=1, num_stages=4`.

### TopK (`d_in=1024, d_out=65536, k=64, batch=4096, iters=1000, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| topk gather | 28.395 | 144253.279 | 1.511 | 0.947290 |
| topk scatter | 33.997 | 120479.599 | 1.511 | 0.947291 |
| topk torch | 38.347 | 106813.701 | 1.641 | 0.947288 |

Kernel tuning:
- `[tSpMM_gather_kernel] BLOCK_TOKENS=8, BLOCK_D=512, num_warps=1, num_stages=3`
- `[tSpMM_scatter_kernel] BLOCK_D=64, num_warps=8, num_stages=4`

---

# Encoder Coverage Results (RTX PRO 6000 Blackwell)

Run source: integration coverage logs, Nvidia RTX PRO 6000 Blackwell Server Edition.

## Encoder parity (FP32)

### Dynamic

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| torch (baseline) | 386.935 | 0.019 | - |
| dynamic gather | 20359.117 | 0.279 | 0.000000e+00 |

Gradient parity: `max_abs_diff(weight)=4.656613e-10`, `max_abs_diff(bias)=4.656613e-10`.

### TopK

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| torch (baseline) | 317.086 | 0.018 | - |
| topk gather | 20552.400 | 0.278 | 0.000000e+00 |
| topk scatter | 6902.245 | 0.278 | 0.000000e+00 |

## Encoder bench (AMP BF16)

### Dynamic (`d_in=1024, d_out=65536, batch=4096, iters=1000, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| dynamic gather | 7.493 | 546628.680 | 1.768 | 0.017330 |
| dynamic torch | 9.074 | 451422.243 | 1.777 | 0.017332 |

Kernel tuning (winner): `[tSpMM_gather_kernel] BLOCK_TOKENS: 16, BLOCK_D: 512, num_warps: 1, num_ctas: 1, num_stages: 3`.

### TopK (`d_in=1024, d_out=65536, k=64, batch=4096, iters=1000, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| topk gather | 8.019 | 510773.881 | 1.511 | 0.949256 |
| topk scatter | 8.450 | 484724.485 | 1.511 | 0.949251 |
| topk torch | 9.490 | 431616.310 | 1.674 | 0.949254 |

Kernel tuning:
- `[tSpMM_gather_kernel] BLOCK_TOKENS: 8, BLOCK_D: 512, num_warps: 1, num_ctas: 1, num_stages: 3`
- `[tSpMM_scatter_kernel] BLOCK_D: 128, num_warps: 8, num_ctas: 1, num_stages: 3`
