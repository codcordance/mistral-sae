"""
@author Concordance / Remy SIAHAAN

NB: while torch documentation seems to recommend the @triton_op decorator, compilation often fails when using it.
They are thus commented, and everything seems to work fine that way.
"""

import itertools

import torch

from mistral_sae.common import TritonNotAvailableError
from mistral_sae.config import CONFIG

# from torch._library import triton_op

try:
    import triton
    import triton.language as tl
except Exception as e:
    raise TritonNotAvailableError from e


def dynamic_SpMM_norm_gather(
        idxB_N: torch.Tensor,
        idxH_N: torch.Tensor,
        val_N: torch.Tensor,
        weight_HD: torch.Tensor,
        norm_H: torch.Tensor,
        B: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
    _, D = weight_HD.shape

    # TODO already contiguous ?
    weight_HD = weight_HD.contiguous()
    norm_H = norm_H.contiguous()

    # already sorted
    sorted_idx = idxB_N
    sorted_val = val_N
    sorted_h = idxH_N.to(torch.int32)

    boundaries = torch.arange(B + 1, device=sorted_idx.device)
    batch_offsets = torch.searchsorted(sorted_idx, boundaries)

    out_BD = torch.zeros((B, D), device=weight_HD.device, dtype=weight_HD.dtype)
    sparsity_B = torch.zeros((B,), device=weight_HD.device, dtype=norm_H.dtype)

    grid = lambda META: (B, triton.cdiv(D, META["BLOCK_D"]))
    SpMM_gather_norm_kernel[grid](
            sorted_h,
            sorted_val,
            batch_offsets,
            weight_HD,
            norm_H,
            out_BD,
            sparsity_B,
            stride_weight_H=weight_HD.stride(0),
            stride_out_B=out_BD.stride(0),
            D=D,
            )

    return out_BD, sparsity_B


# @triton_op("mistral_sae::SpMM_norm_gather", mutates_args={})
def SpMM_norm_gather(
        idx_BK: torch.Tensor,
        val_BK: torch.Tensor,
        weight_HD: torch.Tensor,
        norm_H: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
    B, K = idx_BK.shape
    _, D = weight_HD.shape

    weight_HD = weight_HD.contiguous()
    norm_H = norm_H.contiguous()

    flat_h = idx_BK.view(-1).to(torch.int32)
    flat_val = val_BK.view(-1)
    batch_offsets = torch.arange(0, (B + 1) * K, K, device=idx_BK.device)

    out_BD = torch.zeros((B, D), device=weight_HD.device, dtype=weight_HD.dtype)
    sparsity_B = torch.zeros((B,), device=weight_HD.device, dtype=norm_H.dtype)

    grid = lambda META: (B, triton.cdiv(D, META["BLOCK_D"]))
    SpMM_gather_norm_kernel[grid](
            flat_h,
            flat_val,
            batch_offsets,
            weight_HD,
            norm_H,
            out_BD,
            sparsity_B,
            stride_weight_H=weight_HD.stride(0),
            stride_out_B=out_BD.stride(0),
            D=D,
            )

    return out_BD, sparsity_B


def build_gather_norm_autotune_configs():
    if not CONFIG.kernels.autotune_enabled:
        return [
            triton.Config(
                    {
                        'BLOCK_LATENTS': CONFIG.kernels.gather_norm_block_latents,
                        'BLOCK_D'      : CONFIG.kernels.gather_norm_block_d
                        },
                    num_warps=CONFIG.kernels.gather_norm_num_warps,
                    num_stages=CONFIG.kernels.gather_norm_num_stages,
                    )
            ]

    configs = []

    block_latents_options = [8, 16, 32, 64]
    block_d_options = [128, 256, 512]
    warps_options = [1, 2, 4, 8]
    stages_options = [3, 4, 5, 6]

    for bt, bd, warps, stages in itertools.product(
            block_latents_options, block_d_options, warps_options, stages_options
            ):
        if (bt * bd * stages) > (128 * 256 * 3):
            continue

        configs.append(
                triton.Config({'BLOCK_LATENTS': bt, 'BLOCK_D': bd}, num_warps=warps, num_stages=stages)
                )

    return configs


@triton.autotune(configs=build_gather_norm_autotune_configs(), key=['D'],
                 restore_value=["out_BD_ptr", "sparsity_B_ptr"])
@triton.jit
def SpMM_gather_norm_kernel(
        sorted_h_ptr,
        sorted_val_ptr,
        batch_offsets_ptr,
        weight_HD_ptr,
        norm_H_ptr,
        out_BD_ptr,
        sparsity_B_ptr,
        stride_weight_H,
        stride_out_B,
        D: tl.constexpr,
        BLOCK_LATENTS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ):
    """
    out[b, d] = sum_(i: b_i = b) (val_i * weight[h_i, d])
    sparsity[b] = sum_(i: b_i = b) (val_i * norm[h_i])

    Sparse is sorted by b, so all values val_i such that b_i = b are
    between batch_offsets[h] and batch_offsets[h+1]. Those correspond
    to different latents (h axis).

    Each program <<<b,d>>> computes and writes:
    - out[b, d:d+BLOCK_D] = sum_(i: b_i = b) (val_i * weight[h_i, d+BLOCK_D])
    summing BLOCK_LATENTS values at a time.

    - sparsity[b] = sum_(i: b_i = b) (val_i * norm[h_i]) if d == 0
    """
    b = tl.program_id(0)
    d = tl.program_id(1)

    d_offsets = d * BLOCK_D + tl.arange(0, BLOCK_D)
    s_offsets = tl.arange(0, 1)
    mask_d = d_offsets < D
    mask_first_d = d == 0

    start_idx = tl.load(batch_offsets_ptr + b)
    end_idx = tl.load(batch_offsets_ptr + b + 1)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_s = tl.zeros((1,), dtype=tl.float32)

    for i in range(start_idx, end_idx, BLOCK_LATENTS):
        latent_offsets = i + tl.arange(0, BLOCK_LATENTS)
        mask_latents = latent_offsets < end_idx

        h_indices = tl.load(sorted_h_ptr + latent_offsets, mask=mask_latents, other=0)
        v_values = tl.load(sorted_val_ptr + latent_offsets, mask=mask_latents, other=0.0)

        mask_2d = mask_latents[:, None] & mask_d[None, :]
        weight_ptrs = weight_HD_ptr + h_indices[:, None] * stride_weight_H + d_offsets[None, :]

        weight_chunk = tl.load(weight_ptrs, mask=mask_2d, other=0.0)
        weighted_chunk = weight_chunk * v_values[:, None]
        acc += tl.sum(weighted_chunk, axis=0)

        norm_values = tl.load(norm_H_ptr + h_indices, mask=(mask_latents & mask_first_d), other=0.0)
        acc_s += tl.sum(norm_values * v_values, axis=0)

    out_ptrs = out_BD_ptr + b * stride_out_B + d_offsets
    tl.store(out_ptrs, acc.to(out_BD_ptr.dtype.element_ty), mask=mask_d)
    sparsity_ptrs = sparsity_B_ptr + b + s_offsets
    tl.store(sparsity_ptrs, acc_s.to(sparsity_B_ptr.dtype.element_ty), mask=(mask_first_d & (s_offsets == 0)))


# @triton_op("mistral_sae::dynamic_tSpMM_gather", mutates_args={})
def dynamic_tSpMM_gather(
        idxB_N: torch.Tensor,
        idxH_N: torch.Tensor,
        val_N: torch.Tensor,
        x_BD: torch.Tensor,
        H: int,
        ) -> torch.Tensor:
    B, D = x_BD.shape

    # sort the latents so we can group the indices by latent
    sorted_idx, perm = torch.sort(idxH_N)
    sorted_val = val_N[perm]
    sorted_b = idxB_N[perm]

    # pointers
    boundaries = torch.arange(H + 1, device=sorted_idx.device)
    latent_offsets = torch.searchsorted(sorted_idx, boundaries)  # searchsorted in O(log n)

    out_HD = torch.zeros((H, D), device=x_BD.device, dtype=x_BD.dtype)

    # latent on grid axis 0, D on axis 1
    grid = lambda META: (H, triton.cdiv(D, META["BLOCK_D"]))
    tSpMM_gather_kernel[grid](
            sorted_b,
            sorted_val,
            latent_offsets,
            x_BD,
            out_HD,
            stride_x_B=x_BD.stride(0),
            stride_out_H=out_HD.stride(0),
            D=D,
            )

    return out_HD


# @triton_op("mistral_sae::tSpMM_gather", mutates_args={})
def tSpMM_gather(
        idx_BK: torch.Tensor,
        val_BK: torch.Tensor,
        x_BD: torch.Tensor,
        H: int,
        ) -> torch.Tensor:
    B, K = idx_BK.shape
    D = x_BD.shape[1]

    # flatten then sort the latents so we can group the indices by latent
    sorted_idx, perm = torch.sort(idx_BK.view(-1))
    sorted_val = val_BK.view(-1)[perm]

    # find the original row index of the dense matrix since the offset is b * K + k
    sorted_b = (perm // K).to(torch.int32)

    boundaries = torch.arange(H + 1, device=sorted_idx.device)
    latent_offsets = torch.searchsorted(sorted_idx, boundaries)  # searchsorted in O(log n)

    out_HD = torch.zeros((H, D), device=x_BD.device, dtype=x_BD.dtype)

    # latent on grid axis 0, D on axis 1
    grid = lambda META: (H, triton.cdiv(D, META["BLOCK_D"]))
    tSpMM_gather_kernel[grid](
            sorted_b,
            sorted_val,
            latent_offsets,
            x_BD,
            out_HD,
            stride_x_B=x_BD.stride(0),
            stride_out_H=out_HD.stride(0),
            D=D,
            )

    return out_HD


def build_gather_autotune_configs():
    if not CONFIG.kernels.autotune_enabled:
        return [
            triton.Config(
                    {
                        'BLOCK_TOKENS': CONFIG.kernels.gather_block_tokens,
                        'BLOCK_D'     : CONFIG.kernels.gather_block_d
                        },
                    num_warps=CONFIG.kernels.gather_num_warps,
                    num_stages=CONFIG.kernels.gather_num_stages,
                    )
            ]

    configs = []

    block_tokens_options = [8, 16, 32, 64]
    block_d_options = [128, 256, 512]
    warps_options = [1, 2, 4, 8]
    stages_options = [3, 4, 5, 6]

    for bt, bd, warps, stages in itertools.product(
            block_tokens_options, block_d_options, warps_options, stages_options
            ):
        if (bt * bd * stages) > (128 * 256 * 3):
            continue

        configs.append(
                triton.Config({'BLOCK_TOKENS': bt, 'BLOCK_D': bd}, num_warps=warps, num_stages=stages)
                )

    return configs


@triton.autotune(configs=build_gather_autotune_configs(), key=['D'], restore_value=["out_HD_ptr"])
@triton.jit
def tSpMM_gather_kernel(
        sorted_b_ptr,
        sorted_val_ptr,
        latent_offsets_ptr,
        x_BD_ptr,
        out_HD_ptr,
        stride_x_B,
        stride_out_H,
        D: tl.constexpr,
        BLOCK_TOKENS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ):
    """
    out[h, d] = sum_(i: h_i = h) (val_i * x[b_i, d])

    Sparse is sorted by h, so all values val_i such that h_i = h are
    between latent_offsets[h] and latent_offsets[h+1]. Those correspond
    to different tokens (b axis).

    Each program <<<h,d>>> computes and writes:
    out[h, d:d+BLOCK_D] = sum_(i: h_i = h) (val_i * dense[b_i, d+BLOCK_D])
    summing BLOCK_TOKENS values at a time.
    """
    h = tl.program_id(0)
    d = tl.program_id(1)

    d_offsets = d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = d_offsets < D

    start_idx = tl.load(latent_offsets_ptr + h)
    end_idx = tl.load(latent_offsets_ptr + h + 1)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # loop on each token "assigned" to this latent, by BLOCK_TOKENS
    for i in range(start_idx, end_idx, BLOCK_TOKENS):
        token_offsets = i + tl.arange(0, BLOCK_TOKENS)
        mask_tokens = token_offsets < end_idx

        b_indices = tl.load(sorted_b_ptr + token_offsets, mask=mask_tokens, other=0)
        v_values = tl.load(sorted_val_ptr + token_offsets, mask=mask_tokens, other=0.0)

        mask_2d = mask_tokens[:, None] & mask_d[None, :]
        dense_ptrs = x_BD_ptr + b_indices[:, None] * stride_x_B + d_offsets[None, :]

        dense_chunk = tl.load(dense_ptrs, mask=mask_2d, other=0.0)
        weighted_chunk = dense_chunk * v_values[:, None]
        acc += tl.sum(weighted_chunk, axis=0)

    out_ptrs = out_HD_ptr + h * stride_out_H + d_offsets
    tl.store(out_ptrs, acc.to(out_HD_ptr.dtype.element_ty), mask=mask_d)


# @triton_op("mistral_sae::tSpMM_scatter", mutates_args={})
def tSpMM_scatter(
        idx_BK: torch.Tensor,
        val_BK: torch.Tensor,
        x_BD: torch.Tensor,
        H: int,
        ) -> torch.Tensor:
    B, K = idx_BK.shape
    D = x_BD.shape[1]
    BLOCK_K = triton.next_power_of_2(K)

    output = torch.zeros((H, D), device=x_BD.device, dtype=torch.float32)

    grid = lambda META: (B, triton.cdiv(D, META["BLOCK_D"]))
    tSpMM_scatter_kernel[grid](
            idx_BK,
            val_BK,
            x_BD,
            output,
            stride_idx_B=idx_BK.stride(0),
            stride_val_B=val_BK.stride(0),
            stride_x_B=x_BD.stride(0),
            stride_out_H=output.stride(0),
            K=K,
            D=D,
            BLOCK_K=BLOCK_K
            )

    return output.to(x_BD.dtype)


def build_scatter_autotune_configs():
    if not CONFIG.kernels.autotune_enabled:
        return [
            triton.Config(
                    {'BLOCK_D': CONFIG.kernels.scatter_block_d},
                    num_warps=CONFIG.kernels.scatter_num_warps,
                    num_stages=CONFIG.kernels.scatter_num_stages,
                    )
            ]

    configs = []
    block_d_options = [32, 64, 128, 256, 512]
    warps_options = [1, 2, 4, 8]
    stages_options = [3, 4, 5, 6]

    for bd, warps, stages in itertools.product(
            block_d_options, warps_options, stages_options
            ):
        if bd * stages > 1024:
            continue

        configs.append(
                triton.Config(
                        {'BLOCK_D': bd},
                        num_warps=warps,
                        num_stages=stages
                        )
                )
    return configs


@triton.autotune(configs=build_scatter_autotune_configs(), key=['D'], restore_value=["out_HD_ptr"])
@triton.jit
def tSpMM_scatter_kernel(
        idx_ptr,
        val_ptr,
        x_BD_ptr,
        out_HD_ptr,
        stride_idx_B,
        stride_val_B,
        stride_x_B,
        stride_out_H,
        K: tl.constexpr,
        D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ):
    b = tl.program_id(0)
    d = tl.program_id(1)

    k_offsets = tl.arange(0, BLOCK_K)
    d_offsets = d * BLOCK_D + tl.arange(0, BLOCK_D)

    mask_k = k_offsets < K
    mask_d = d_offsets < D

    dense_ptrs = x_BD_ptr + b * stride_x_B + d_offsets
    dense_row = tl.load(dense_ptrs, mask=mask_d, other=0.0)

    idx_ptrs = idx_ptr + b * stride_idx_B + k_offsets
    val_ptrs = val_ptr + b * stride_val_B + k_offsets
    h_indices = tl.load(idx_ptrs, mask=mask_k, other=0).to(tl.int32)
    v_values = tl.load(val_ptrs, mask=mask_k, other=0.0).to(tl.float32)

    result = v_values[:, None] * dense_row[None, :]

    out_ptrs = out_HD_ptr + h_indices[:, None] * stride_out_H + d_offsets[None, :]
    mask_2d = mask_k[:, None] & mask_d[None, :]
    tl.atomic_add(out_ptrs, result, mask=mask_2d)
