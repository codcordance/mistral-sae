"""
@author Concordance / Rémy SIAHAAN
"""
import torch
from typing_extensions import override


class SparseDecoderAutograd(torch.autograd.Function):
    @override
    @staticmethod
    def forward(
            ctx,
            idx_BK: torch.Tensor,
            act_BK: torch.Tensor,
            weight_HD: torch.Tensor,
            bias_D: torch.Tensor | None,
            norm_H: torch.Tensor,
            ):
        idx_BK = idx_BK.contiguous()
        act_BK = act_BK.contiguous()
        norm_H = norm_H.contiguous()

        from mistral_sae.kernels import SpMM_norm_gather
        y_BD, sparsity_B = SpMM_norm_gather(
                idx_BK,
                act_BK,
                weight_HD,
                norm_H,
                )

        if bias_D is not None:
            y_BD = y_BD + bias_D
        sparsity_term = sparsity_B.mean()

        ctx.save_for_backward(idx_BK, act_BK, weight_HD, norm_H)
        ctx.has_bias = bias_D is not None
        ctx.batch_size = idx_BK.shape[0]

        return y_BD, sparsity_term

    # noinspection PyMethodOverriding
    @override
    @staticmethod
    def backward(
            ctx,
            grad_y_BD,
            grad_sparsity_term,
            ):
        if (
                (grad_y_BD is None and grad_sparsity_term is None)
                or not (ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3])
        ):
            return None, None, None, None, None

        idx_BK: torch.Tensor = ctx.saved_tensors[0]
        act_BK: torch.Tensor = ctx.saved_tensors[1]
        weight_HD: torch.Tensor = ctx.saved_tensors[2]
        norm_H: torch.Tensor = ctx.saved_tensors[3]
        B = ctx.batch_size
        H, _ = weight_HD.shape

        grad_act_BK = None
        grad_weight_HD = None
        grad_bias_D = None
        act_sum_H = None

        if grad_y_BD is not None:
            grad_y_BD = grad_y_BD.contiguous()

        if grad_sparsity_term is not None:
            act_sum_H = torch.zeros((H,), device=act_BK.device, dtype=weight_HD.dtype)
            act_sum_H.scatter_add_(0, idx_BK.view(-1), act_BK.view(-1).to(weight_HD.dtype))

        if ctx.needs_input_grad[2]:
            if grad_y_BD is not None:
                from mistral_sae.kernels import tSpMM_gather
                grad_weight_HD = tSpMM_gather(
                        idx_BK,
                        act_BK,
                        grad_y_BD,
                        H,
                        )
            else:
                grad_weight_HD = torch.zeros_like(weight_HD)

            if grad_sparsity_term is not None:
                safe_norm_H = torch.where(norm_H > 0, norm_H, torch.ones_like(norm_H))
                coeff_H = (act_sum_H / safe_norm_H) * (grad_sparsity_term / B)
                coeff_H = torch.where(norm_H > 0, coeff_H, torch.zeros_like(coeff_H))
                grad_weight_HD = grad_weight_HD + coeff_H.unsqueeze(1) * weight_HD

        if ctx.needs_input_grad[1]:
            grad_act_BK = torch.zeros_like(act_BK)
            if grad_y_BD is not None:
                grad_act_BK = (grad_y_BD[:, None, :] * weight_HD[idx_BK]).sum(dim=2)
            if grad_sparsity_term is not None:
                grad_act_BK = grad_act_BK + (grad_sparsity_term / B) * norm_H[idx_BK]

        if ctx.has_bias and ctx.needs_input_grad[3]:
            if grad_y_BD is not None:
                grad_bias_D = grad_y_BD.sum(dim=0)

        return None, grad_act_BK, grad_weight_HD, grad_bias_D, None


class DynamicSparseDecoderAutograd(torch.autograd.Function):
    @override
    @staticmethod
    def forward(
            ctx,
            idxB_N: torch.Tensor,
            idxH_N: torch.Tensor,
            act_N: torch.Tensor,
            weight_HD: torch.Tensor,
            bias_D: torch.Tensor,
            norm_H: torch.Tensor,
            B: int,
            ):

        idxB_N = idxB_N.contiguous()
        idxH_N = idxH_N.contiguous()
        act_N = act_N.contiguous()
        norm_H = norm_H.contiguous()

        from mistral_sae.kernels import dynamic_SpMM_norm_gather
        y_BD, sparsity_B = dynamic_SpMM_norm_gather(
                idxB_N,
                idxH_N,
                act_N,
                weight_HD,
                norm_H,
                B,
                )

        if bias_D is not None:
            y_BD = y_BD + bias_D
        sparsity_term = sparsity_B.mean()

        ctx.save_for_backward(idxB_N, idxH_N, act_N, weight_HD, norm_H)
        ctx.has_bias = bias_D is not None
        ctx.batch_size = B

        return y_BD, sparsity_term

    # noinspection PyMethodOverriding
    @override
    @staticmethod
    def backward(
            ctx,
            grad_y_BD,
            grad_sparsity_term,
            ):
        if (
                (grad_y_BD is None and grad_sparsity_term is None)
                or not (ctx.needs_input_grad[2] or ctx.needs_input_grad[3] or ctx.needs_input_grad[4])
        ):
            return None, None, None, None, None, None, None

        idxB_N: torch.Tensor = ctx.saved_tensors[0]
        idxH_N: torch.Tensor = ctx.saved_tensors[1]
        act_N: torch.Tensor = ctx.saved_tensors[2]
        weight_HD: torch.Tensor = ctx.saved_tensors[3]
        norm_H: torch.Tensor = ctx.saved_tensors[4]
        B = ctx.batch_size
        H, D = weight_HD.shape

        grad_act_N = None
        grad_weight_HD = None
        grad_bias_D = None
        act_sum_H = None

        if grad_y_BD is not None:
            grad_y_BD = grad_y_BD.contiguous()

        if grad_sparsity_term is not None:
            act_sum_H = torch.zeros((H,), device=act_N.device, dtype=weight_HD.dtype)
            act_sum_H.scatter_add_(0, idxH_N, act_N)

        if ctx.needs_input_grad[3]:
            if grad_y_BD is not None:
                from mistral_sae.kernels import dynamic_tSpMM_gather
                grad_weight_HD = dynamic_tSpMM_gather(
                        idxB_N,
                        idxH_N,
                        act_N,
                        grad_y_BD,
                        H,
                        )
            else:
                grad_weight_HD = torch.zeros_like(weight_HD)

            if grad_sparsity_term is not None:
                safe_norm_H = torch.where(norm_H > 0, norm_H, torch.ones_like(norm_H))
                coeff_H = (act_sum_H / safe_norm_H) * (grad_sparsity_term / B)
                coeff_H = torch.where(norm_H > 0, coeff_H, torch.zeros_like(coeff_H))
                grad_weight_HD = grad_weight_HD + coeff_H.unsqueeze(1) * weight_HD

        if ctx.needs_input_grad[2]:
            grad_act_N = torch.zeros_like(act_N)
            if grad_y_BD is not None:
                grad_act_N = (grad_y_BD[idxB_N] * weight_HD[idxH_N]).sum(dim=1)
            if grad_sparsity_term is not None:
                grad_act_N = grad_act_N + (grad_sparsity_term / B) * norm_H[idxH_N]

        if ctx.has_bias and ctx.needs_input_grad[4]:
            if grad_y_BD is not None:
                grad_bias_D = grad_y_BD.sum(dim=0)

        return None, None, grad_act_N, grad_weight_HD, grad_bias_D, None, None
