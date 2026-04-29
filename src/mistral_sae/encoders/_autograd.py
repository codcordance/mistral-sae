"""
@author Concordance / Rémy SIAHAAN
"""
import torch
import torch.nn.functional as F
from typing_extensions import override

from mistral_sae.common import KernelError, SupportedEncoderKernel


class DynamicSparseEncoderAutograd(torch.autograd.Function):
    @override
    @staticmethod
    def forward(
            ctx,
            x_BD: torch.Tensor,
            weight_HD: torch.Tensor,
            bias_H: torch.Tensor,
            kernel: SupportedEncoderKernel,
            ):
        z_BH = F.linear(x_BD, weight_HD, bias_H)

        relu_idxB_N, relu_idxH_N = torch.where(z_BH > 0)
        relu_act_N = z_BH[relu_idxB_N, relu_idxH_N]

        # optional for the dynamic kernel
        relu_idxB_N = relu_idxB_N.contiguous()
        relu_idxH_N = relu_idxH_N.contiguous()
        relu_act_N = relu_act_N.contiguous()

        ctx.save_for_backward(x_BD, weight_HD, relu_idxB_N, relu_idxH_N, relu_act_N)
        ctx.has_bias = bias_H is not None
        ctx.kernel = kernel
        ctx.forward_autocast_enabled = torch.is_autocast_enabled()

        return relu_idxB_N, relu_idxH_N, relu_act_N

    # noinspection PyMethodOverriding
    @override
    @staticmethod
    def backward(
            ctx,
            grad_relu_idxB_N,
            grad_relu_idxH_N,
            grad_relu_act_N,
            ):
        if (
                grad_relu_act_N is None
                or not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        ):
            return None, None, None, None
        """
        Details:
            - grad_z_BH = grad_act_BH * d[z_BH]/d[act_BH]
            - act_BH = ReLU(z_BH)
            - dReLU(x)/dx = 1 if x > 0, 0 otherwise
            thus:
            grad_z_BH = grad_act_BH if z_BH > 0, 0 otherwise

            then:
            grad_x_BD = grad_z_BH @ weight_HD
            grad_weight_HD = grad_z_BH.t() @ x_BD
            grad_bias_H = grad_z_BH.t() @ (1..1)_H = grad_z_BH.sum(dim=0)
        """

        del grad_relu_idxB_N

        x_BD: torch.Tensor = ctx.saved_tensors[0]
        weight_HD: torch.Tensor = ctx.saved_tensors[1]
        relu_idxB_N: torch.Tensor = ctx.saved_tensors[2]
        relu_idxH_N: torch.Tensor = ctx.saved_tensors[3]
        relu_act_N: torch.Tensor = ctx.saved_tensors[4]

        grad_relu_act_N = grad_relu_act_N.contiguous()

        grad_x_BD = None
        grad_weight_HD = None
        grad_bias_H = None

        B, H = x_BD.shape[0], weight_HD.shape[0]

        kernel: SupportedEncoderKernel = ctx.kernel

        if kernel == "gather":
            from mistral_sae.kernels import dynamic_tSpMM_gather
            launcher = dynamic_tSpMM_gather
        elif kernel == "scatter":
            raise KernelError(kernel, "Scatter kernel not implemented for DynamicSparseEncoder.")
        else:
            raise KernelError(kernel)

        if ctx.needs_input_grad[1]:  # need gradient for weight
            grad_weight_HD = launcher(
                    relu_idxB_N,
                    relu_idxH_N,
                    grad_relu_act_N,
                    x_BD.contiguous(),  # make contiguous along D
                    H,
                    )

        if ctx.needs_input_grad[0]:  # need gradient for x -> could be optimized.
            grad_z_BH = torch.zeros((B, H), device=x_BD.device, dtype=relu_act_N.dtype)
            grad_z_BH.index_put_((relu_idxB_N, relu_idxH_N), grad_relu_act_N, accumulate=True)
            weight_for_grad_x = weight_HD
            if ctx.forward_autocast_enabled and grad_z_BH.dtype != weight_HD.dtype:
                weight_for_grad_x = weight_HD.to(grad_z_BH.dtype)
            grad_x_BD = grad_z_BH @ weight_for_grad_x

            if ctx.has_bias and ctx.needs_input_grad[2]:  # also need gradient for bias
                grad_bias_H = grad_z_BH.sum(dim=0)

        elif ctx.has_bias and ctx.needs_input_grad[2]:  # don't need gradient for x and need gradient for bias
            grad_bias_H = grad_relu_act_N.new_zeros((H,))
            grad_bias_H.scatter_add_(0, relu_idxH_N, grad_relu_act_N)

        return grad_x_BD, grad_weight_HD, grad_bias_H, None


class TopKSparseEncoderAutograd(torch.autograd.Function):
    @override
    @staticmethod
    def forward(
            ctx,
            x_BD: torch.Tensor,
            weight_HD: torch.Tensor,
            bias_H: torch.Tensor,
            k: int,
            sorted_topk: bool,
            apply_relu: bool,
            kernel: SupportedEncoderKernel,
            ):
        z_BH = F.linear(x_BD, weight_HD, bias_H)

        topk = torch.topk(z_BH, k=k, dim=-1, largest=True, sorted=sorted_topk)
        topk_idx_BK = topk.indices
        topk_z_BK = topk.values

        topk_act_BK = F.relu(topk_z_BK) if apply_relu else topk_z_BK

        topk_idx_BK = topk_idx_BK.contiguous()
        topk_act_BK = topk_act_BK.contiguous()
        topk_z_BK = topk_z_BK.contiguous()

        ctx.save_for_backward(x_BD, weight_HD, topk_idx_BK, topk_z_BK)
        ctx.has_bias = bias_H is not None
        ctx.apply_relu = apply_relu
        ctx.kernel = kernel
        ctx.forward_autocast_enabled = torch.is_autocast_enabled()

        return topk_idx_BK, topk_act_BK

    # noinspection PyMethodOverriding
    @override
    @staticmethod
    def backward(
            ctx,
            grad_topk_idx_BK,
            grad_topk_act_BK,
            ):
        if (
                grad_topk_act_BK is None
                or not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        ):
            return None, None, None, None, None, None, None
        """
        Details:
            - grad_topk_z_BK = grad_topk_act_BK * d[topk_z_BK]/d[topk_act_BK]
            - topk_act_BK = ReLU(topk_z_BK)
            - dReLU(x)/dx = 1 if x > 0, 0 otherwise
            thus:
            grad_topk_z_BK = grad_topk_act_BK if topk_z_BK > 0, 0 otherwise

            let's consider the indices as constant during backprop*, thus:
            grad_z_BH = grad_topk_z_BK

            then:
            grad_x_BD = grad_z_BH @ weight_HD
            grad_weight_HD = grad_z_BH.t() @ x_BD
            grad_bias_H = grad_z_BH.t() @ (1..1)_H = grad_z_BH.sum(dim=0)


            * This is exact almost everywhere: whenever the K-th and (K+1)-th largest pre-activations are separated by 
              a strict margin, the TopK set (and its ordering, if sorted=True) is locally constant, so TopK reduces to
              a fixed gather and the true Jacobian is exactly a scatter back to the selected positions. The only points
              where this fails are tie / swap boundaries (e.g. z_a = z_b, or z_(K)=z_(K+1)), where TopK is not
              differentiable; these boundaries form a set of Lebesgue measure zero.

              Also, PyTorch autograd only supports gradients for floating / complex tensors, so there is no meaningful
              gradient path through the indices themselves (see https://docs.pytorch.org/docs/stable/autograd.html)
              This also means this implementation gives the exact same result as the dense one, which I confirmed
              empirically.
        """

        del grad_topk_idx_BK

        x_BD: torch.Tensor = ctx.saved_tensors[0]
        weight_HD: torch.Tensor = ctx.saved_tensors[1]
        topk_idx_BK: torch.Tensor = ctx.saved_tensors[2]
        topk_z_BK: torch.Tensor = ctx.saved_tensors[3]

        grad_topk_z_BK = grad_topk_act_BK.contiguous()
        if ctx.apply_relu:
            grad_topk_z_BK = torch.where(
                    topk_z_BK > 0,
                    grad_topk_z_BK,
                    torch.zeros((), dtype=grad_topk_z_BK.dtype, device=grad_topk_z_BK.device),
                    )

        grad_x_BD = None
        grad_weight_HD = None
        grad_bias_H = None

        B, H = x_BD.shape[0], weight_HD.shape[0]

        kernel: SupportedEncoderKernel = ctx.kernel

        if kernel == "gather":
            from mistral_sae.kernels import tSpMM_gather
            launcher = tSpMM_gather
        elif kernel == "scatter":
            from mistral_sae.kernels import tSpMM_scatter
            launcher = tSpMM_scatter
        else:
            raise KernelError(kernel)

        if ctx.needs_input_grad[1]:  # need gradient for weight
            grad_weight_HD = launcher(
                    topk_idx_BK,
                    grad_topk_z_BK,
                    x_BD.contiguous(),  # make contiguous along D
                    H,
                    )

        if ctx.needs_input_grad[0]:  # need gradient for x
            grad_z_BH = torch.zeros((B, H), device=x_BD.device, dtype=topk_z_BK.dtype)
            grad_z_BH.scatter_add_(1, topk_idx_BK, grad_topk_z_BK)
            weight_for_grad_x = weight_HD
            if ctx.forward_autocast_enabled and grad_z_BH.dtype != weight_HD.dtype:
                weight_for_grad_x = weight_HD.to(grad_z_BH.dtype)
            grad_x_BD = grad_z_BH @ weight_for_grad_x

            if ctx.has_bias and ctx.needs_input_grad[2]:  # also need gradient for bias
                grad_bias_H = grad_z_BH.sum(dim=0)

        elif ctx.has_bias and ctx.needs_input_grad[2]:  # don't need gradient for x and need gradient for bias
            grad_bias_H = grad_topk_z_BK.new_zeros((H,))
            grad_bias_H.scatter_add_(0, topk_idx_BK.flatten(), grad_topk_z_BK.flatten())

        return grad_x_BD, grad_weight_HD, grad_bias_H, None, None, None, None
