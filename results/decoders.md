# Decoder Coverage Results (RTX 4070)

Run source: integration coverage logs, March 2026.

## Measurement scope

- Parity timings are one seeded step: forward + loss + backward, without `optimizer.step()`.
- Bench timings are averaged over `warmup` + `iters` with CUDA events.
- In decoder bench, each iteration generates a new sparse batch (`_random_topk_batch`, plus COO conversion for dynamic mode) and runs full train step: `zero_grad -> forward (AMP) -> backward -> AdamW step`.
- Throughput is computed from batch size and measured step latency.
- Peak memory is incremental peak VRAM during the isolated case (includes model/runtime allocations for that case).

## Decoder parity (FP32)

### Static sparse (`dynamic=False`)

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| decoder/torch (baseline) | 133.222 | 0.019 | - |
| decoder/bag | 111.291 | 0.002 | 1.788139e-07 |
| decoder/gather | 429.262 | 0.002 | 1.192093e-07 |

Summary: `max_abs_diff(recon)=1.788139e-07`, `max_abs_diff(weight_grad)=2.086163e-07`, `max_abs_diff(bias_grad)=1.164153e-10`, `max_abs_diff(sparsity_term)=3.814697e-06`.

### Dynamic sparse (`dynamic=True`)

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| decoder/torch (baseline) | 114.780 | 0.019 | - |
| decoder/bag | 121.460 | 0.002 | 1.788139e-07 |
| decoder/gather | 312.293 | 0.002 | 1.192093e-07 |

Summary: `max_abs_diff(recon)=1.788139e-07`, `max_abs_diff(weight_grad)=2.086163e-07`, `max_abs_diff(bias_grad)=1.164153e-10`, `max_abs_diff(sparsity_term)=3.814697e-06`.

## Decoder bench (AMP BF16)

### Static sparse (`d_in=65536, d_out=1024, points=64, batch=4096, iters=100, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| decoder/torch | 67.092 | 61050.127 | 2.848 | 0.025901 |
| decoder/bag | 44.710 | 91612.875 | 1.622 | 0.025901 |
| decoder/gather | 36.356 | 112663.013 | 1.631 | 0.025902 |

Kernel tuning:
- `[SpMM_gather_norm_kernel] BLOCK_LATENTS=8, BLOCK_D=128, num_warps=1, num_stages=6`
- `[tSpMM_gather_kernel] BLOCK_TOKENS=8, BLOCK_D=512, num_warps=1, num_stages=6`

### Dynamic sparse (`d_in=65536, d_out=1024, points=64, batch=4096, iters=100, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| decoder/torch | 67.077 | 61063.722 | 2.850 | 0.025901 |
| decoder/bag | 44.806 | 91416.964 | 1.624 | 0.025901 |
| decoder/gather | 36.655 | 111745.018 | 1.633 | 0.025903 |

Kernel tuning:
- `[SpMM_gather_norm_kernel] BLOCK_LATENTS=8, BLOCK_D=128, num_warps=1, num_stages=6`
- `[tSpMM_gather_kernel] BLOCK_TOKENS=8, BLOCK_D=512, num_warps=2, num_stages=5`

---

# Decoder Coverage Results (RTX PRO 6000 Blackwell)

Run source: integration coverage logs, Nvidia RTX PRO 6000 Blackwell Server Edition.

## Decoder parity (FP32)

### Static sparse (`dynamic=False`)

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| decoder/torch (baseline) | 372.130 | 0.019 | - |
| decoder/bag | 249.883 | 0.002 | 1.490116e-07 |
| decoder/gather | 797.389 | 0.002 | 1.192093e-07 |

Summary: `max_abs_diff(recon)=1.490116e-07`, `max_abs_diff(weight_grad)=1.788139e-07`, `max_abs_diff(bias_grad)=1.164153e-10`, `max_abs_diff(sparsity_term)=1.907349e-06`.

### Dynamic sparse (`dynamic=True`)

| implementation | latency (ms) | peak memory (GB) | abs error vs baseline |
|---|---:|---:|---:|
| decoder/torch (baseline) | 348.986 | 0.019 | - |
| decoder/bag | 291.727 | 0.002 | 1.490116e-07 |
| decoder/gather | 773.357 | 0.002 | 1.192093e-07 |

Summary: `max_abs_diff(recon)=1.490116e-07`, `max_abs_diff(weight_grad)=1.788139e-07`, `max_abs_diff(bias_grad)=1.164153e-10`, `max_abs_diff(sparsity_term)=1.907349e-06`.

## Decoder bench (AMP BF16)

### Static sparse (`d_in=65536, d_out=1024, points=64, batch=4096, iters=100, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| decoder/torch | 23.892 | 171436.565 | 2.882 | 0.025845 |
| decoder/bag | 19.359 | 211581.187 | 1.622 | 0.025845 |
| decoder/gather | 17.252 | 237418.110 | 1.631 | 0.025846 |

Kernel tuning:
- `[SpMM_gather_norm_kernel] BLOCK_LATENTS: 16, BLOCK_D: 128, num_warps: 1, num_ctas: 1, num_stages: 3`
- `[tSpMM_gather_kernel] BLOCK_TOKENS: 16, BLOCK_D: 512, num_warps: 1, num_ctas: 1, num_stages: 4`

### Dynamic sparse (`d_in=65536, d_out=1024, points=64, batch=4096, iters=100, warmup=10`)

| implementation | latency (ms) | throughput (tok/s) | peak memory (GB) | last loss |
|---|---:|---:|---:|---:|
| decoder/torch | 24.201 | 169247.046 | 2.884 | 0.025845 |
| decoder/bag | 19.596 | 209021.106 | 1.624 | 0.025845 |
| decoder/gather | 17.247 | 237492.249 | 1.633 | 0.025847 |

Kernel tuning:
- `[SpMM_gather_norm_kernel] BLOCK_LATENTS: 16, BLOCK_D: 128, num_warps: 1, num_ctas: 1, num_stages: 6`
- `[tSpMM_gather_kernel] BLOCK_TOKENS: 16, BLOCK_D: 512, num_warps: 1, num_ctas: 1, num_stages: 6`
