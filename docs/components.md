# Components

## Table of Contents
- [LLM](#llm)
- [Kernels](#kernels)
- [Encoders](#encoders)
- [Decoders](#decoders)
- [Metrics](#metrics)

## LLM

The `MistralModelForSAE` wrapper have three implementations:
- `DefaultMistralModel`: full HF multimodal class (`Mistral3ForConditionalGeneration`), no compile.
- `CausalMistralModel`: text-only causal LM (`Mistral3ForCausalLM`), no compile.
- `SlicedMistralModel`: text-only sliced backbone (`SlicedMistral3ForCausalLM`) truncated at `max_layer`.

This wrapper handles tokenizer and model loading, precision, device, attention backend (`sdpa` or `flash_attention_2`) 
and context mode (`no_grad` / `inference_mode`), selection, optional `torch.compile` variants and batch activation 
inference.

#### Slicing
`SlicedMistral3ForCausalLM` and `Mistral3ForCausalLM` classes are variants of the `Mistral3ForConditionalGeneration`
built in transformers library (see `modeling_lm_mistral3`). Both prevents the loading of multimodal weights (in the 
vision tower or multimodal projector). 

`SlicedMistral3ForCausalLM` also prevents the loading of all the transformer 
layers after the one used to get the activations, remove the lm head and final norm so the module can directly be used 
for activation inference. One consequence is that it can be compiled. In practice, this significantly reduces latency 
and VRAM versus full causal LM inference since only activations are needed to train the SAE.


### Tokenization and ActivationDataset

`MistralBatchTokenizer` provides two batching modes:
- `tokenize_batch_free`: pads each batch to that batch max length (left padding).
- `tokenize_batch_strict`: enforces exactly `CONFIG.llm.seq_token_len` for every sequence (left padding for short 
sequences, truncation for long ones). This is useful for compilation purposes, since it prevents dynamic shapes.

When LLM compile is enabled (`CONFIG.compilation.llm_compile_variant != "none"`), the code always uses strict 
tokenization so input tensor shapes stay constant across iterations. This avoids compile cache misses and recompilation 
churn. After forward, padding tokens are removed.

Then, the `ActivationDataset` accumulates activation rows in a buffer, shuffles them, and emits fixed-size SAE batches. It also
applies a global scaling factor `alpha` computed once on the first buffer as `sqrt(d / mean(||x||^2))`, where `d` is
the embedding dimension. This normalization rescales activations so their average squared norm is aligned with the
model width, which stabilizes training and keeps batch statistics consistent across dataset mixes.

## Kernels
Triton kernels are used for sparse matrix operations in encoder/decoder custom autograd.

### Kernel families
| Kernel                      | Main use                                            | Shape pattern                               |
|-----------------------------|-----------------------------------------------------|---------------------------------------------|
| `tSpMM_gather`              | TopK encoder backward (`grad_weight`)               | sparse `(B,K)` x dense `(B,D)` -> `(H,D)`   |
| `dynamic_tSpMM_gather`      | Dynamic encoder backward (`grad_weight`)            | sparse COO `(N)` x dense `(B,D)` -> `(H,D)` |
| `tSpMM_scatter`             | TopK encoder backward alternative                   | same target as gather with atomic scatter   |
| `SpMM_norm_gather`          | Decoder forward + sparsity term (TopK path)         | sparse `(B,K)` with decoder rows            |
| `dynamic_SpMM_norm_gather`  | Decoder forward + sparsity term (dynamic COO path)  | sparse COO `(N)` with decoder rows          |

### Gather vs scatter
- Gather kernels sort/group sparse indices and then reduce contiguous chunks.
- Scatter kernel uses atomic adds directly into output rows.
- Dynamic encoder path currently supports gather only.

### Autotune behavior
Autotuning is controlled by `[kernels].autotune_enabled`:
- `true`: explore candidate Triton configs (block sizes / warps / stages).
- `false`: use explicit static values from config (`gather_*`, `scatter_*`, `gather_norm_*`).

## Encoders
Encoders transform token activations `x` into sparse latent activations `z`.

### Dynamic encoder
`DynamicSparseEncoder`:
- computes `z = xW^T + b`
- keeps only strictly positive activations (`ReLU` support)
- outputs sparse COO-like triplets: `(idxB, idxH, act)`

`TorchDynamicSparseEncoder` is the dense torch reference implementation used for parity/bench comparisons.

### TopK encoder
`TopKSparseEncoder`:
- computes `z = xW^T + b`
- selects top-k per sample along latent axis
- optional ReLU on selected values (`topk_apply_relu`)
- ~~optional auxiliary branch (`topk_aux`, currently next-ranked values)~~ (currently not correctly implemented)

Output is structured as `(idx_BK, act_BK)` ~~(plus optional aux tensors)~~.

`TorchTopKSparseEncoder` is the dense torch reference implementation.

### Implementations
| Encoder type | Implementations               |
|--------------|-------------------------------|
| `dynamic`    | `torch`, `gather`             |
| `topk`       | `torch`, `gather`, `scatter`  |

Notes:
- `dynamic + scatter` is explicitly rejected in SAE construction.
- Backward pass for sparse implementations delegates weight-gradient computation to Triton kernels.

## Decoders
Decoders reconstruct dense activations from sparse encoder outputs and compute the sparsity penalty term.

### Implementations
| Decoder          | Core method                       | Notes                                                  |
|------------------|-----------------------------------|--------------------------------------------------------|
| `TorchDecoder`   | Dense `Linear(z_dense)`           | Simple baseline/reference.                             |
| `BagDecoder`     | `embedding_bag` accumulation      | Efficient sparse accumulation in torch ops.            |
| `SparseDecoder`  | Custom autograd + Triton kernels  | Uses `SpMM_norm_gather` / `dynamic_SpMM_norm_gather`.  |

### Input paths
- TopK path: sparse input represented as `(idx_BK, act_BK)`.
- Dynamic path: sparse input represented as COO triplets `(idxB, idxH, act)`.

Both sparse decoder paths return:
- `recon`: reconstructed dense activation
- `sparsity_term`: batch-mean weighted activity term used in SAE loss

## Metrics
Training metrics are produced in `SAETrainer._train_step` and logged to console/W&B based on `log_every` and `more_metrics_every`.

### Logging cadence
- `log_every`: base logging period.
- `more_metrics_every`:
  - `0` disables heavy metrics computation/logging (see *)
  - if `> 0`, must be a multiple of `log_every`.

### Metric list
| Metric                         | Description                                              | Computed/Logged                                                       |
|--------------------------------|----------------------------------------------------------|-----------------------------------------------------------------------|
| `step`                         | Optimization step index                                  | computed every step, logged every `log_every` step                    |
| `tokens_seen`                  | Cumulative token count processed by SAE                  | every step / `log_every`                                              |
| `loss`                         | Total SAE loss (`recon_mse + lambda * sparsity_term`)    | every step / `log_every`                                              |
| `recon_mse`                    | Reconstruction term (sum over features, mean over batch) | every step / `log_every`                                              |
| `sparsity_term`                | Decoder sparsity penalty term                            | every step / `log_every`                                              |
| `lambda`                       | Current sparsity coefficient (with schedule)             | every step / `log_every`                                              |
| `lr`                           | Current learning rate (with schedule)                    | every step / `log_every`                                              |
| `grad_norm`                    | Gradient norm after clipping stage                       | every step / `log_every`                                              |
| `latent_activity_mean`         | Mean of latent activity EMA                              | every step / `log_every`                                              |
| `num_dead_latents`             | Dead-latent count from EMA threshold                     | every step / `log_every` when `dead_latent_resampling_enabled = true` |
| `num_dead_resampled`           | Count of resampled dead latents this step                | every step / `log_every`                                              |
| `l1_mean`                      | Mean L1 activity density proxy                           | computed and logged every `log_every` step                            |
| `nnz/mean`                     | Mean non-zero activations per token                      | `log_every`                                                           |
| `nnz/median`                   | Median non-zero activations per token                    | `log_every`                                                           |
| `nnz/p90`                      | P90 non-zero activations per token                       | `log_every`                                                           |
| `nnz/p99`                      | P99 non-zero activations per token                       | `log_every`                                                           |
| `latent_freq/mean`*            | Mean latent firing frequency across batch                | computed and logged every `more_metrics_every` step                   |
| `latent_freq/p50`*             | Median latent firing frequency                           | `more_metrics_every`                                                  |
| `latent_freq/p90`*             | P90 latent firing frequency                              | `more_metrics_every`                                                  |
| `latent_freq/p99`*             | P99 latent firing frequency                              | `more_metrics_every`                                                  |
| `latent_freq/max`*             | Max latent firing frequency                              | `more_metrics_every`                                                  |
| `latent_freq/pct_0p1_to_1`*    | % latents firing in (0.1%, 1%) range                     | `more_metrics_every`                                                  |
| `latent_freq/pct_1_to_10`*     | % latents firing in (1%, 10%) range                      | `more_metrics_every`                                                  |
| `latent_freq/pct_gt_10`*       | % latents firing above 10%                               | `more_metrics_every`                                                  |
| `active_amp/mean`*             | Mean amplitude on active positions                       | `more_metrics_every`                                                  |
| `active_amp/std`*              | Std amplitude on active positions                        | `more_metrics_every`                                                  |
| `active_amp/p99`*              | P99 amplitude on active positions                        | `more_metrics_every`                                                  |
| `residual/norm`*               | Norm of reconstruction residual                          | `more_metrics_every`                                                  |
| `residual/corr_x`*             | Correlation between input and residual                   | `more_metrics_every`                                                  |
| `residual/explained_variance`* | `1 - var(residual)/var(input)`                           | `more_metrics_every`                                                  |
