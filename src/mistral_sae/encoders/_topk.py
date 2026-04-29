"""
@author Concordance / Rémy SIAHAAN
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from typing_extensions import Optional

from mistral_sae.common import COORepr, Device, SupportedEncoderKernel
from ._autograd import TopKSparseEncoderAutograd
from ._common import BaseEncoderModule, SparseEncoderOutput


@dataclass(frozen=True)
class TopKEncoderOutput(SparseEncoderOutput):
    idx_BK: torch.Tensor
    act_BK: torch.Tensor
    aux_idx: Optional[torch.Tensor] = None
    aux_act: Optional[torch.Tensor] = None

    def to_coo(self) -> COORepr:
        # B, K = self.idx_BK.shape
        # idxB = torch.arange(B * K, device=self.idx_BK.device) // K
        # idxH = self.idx_BK.flatten()
        # act = self.act_BK.flatten()
        # res = COORepr(idxB, idxH, act)
        # return res

        if not hasattr(self, '_cached_coo'):
            B, K = self.idx_BK.shape
            idxB = torch.arange(B * K, device=self.idx_BK.device) // K
            idxH = self.idx_BK.flatten()
            act = self.act_BK.flatten()
            res = COORepr(idxB, idxH, act)
            object.__setattr__(self, '_cached_coo', res)
            return res

        return getattr(self, '_cached_coo')

    def to_dense(self) -> torch.Tensor:
        # B, _ = self.idx_BK.shape
        # res = torch.zeros((B, self.dimension), dtype=self.act_BK.dtype, device=self.act_BK.device)
        # res.scatter_(dim=1, index=self.idx_BK, src=self.act_BK)
        # return res

        if not hasattr(self, '_cached_dense'):
            B, _ = self.idx_BK.shape
            res = torch.zeros((B, self.dimension), dtype=self.act_BK.dtype, device=self.act_BK.device)
            res.scatter_(dim=1, index=self.idx_BK, src=self.act_BK)
            object.__setattr__(self, '_cached_dense', res)
            return res

        return getattr(self, '_cached_dense')


class TopKSparseEncoder(BaseEncoderModule):
    r"""Apply an affine projection and keep the top-k activations per sample.

    The module computes :math:`z = xA^T + b`, selects top-k values along the
    feature dimension, and optionally applies ReLU on selected values.

    Args:
        in_features: size of each input sample
        out_features: size of each output sample
        k: number of top-k values to keep
        bias: If set to ``False``, the layer will not learn an additive bias.
            Default: ``True``
        aux_k: number of auxiliary top-k values kept after the primary ``k``.
            Default: ``0``
        apply_relu: If set to ``True``, applies ReLU activation to selected values.
            Default: ``True``
        kernel: Triton kernel to use for the backward. Supports "gather" and "scatter".
            Default: ``gather``

    Shape:
        - Input: :math:`(B, D)` where
          :math:`D = \text{in\_features}`.
        - Output: :class:`TopKEncoderOutput` with:
          - ``idx``: :math:`(B, K)` where :math:`K = k`.
          - ``act``: :math:`(B, K)` selected activation values.
          - ``aux_idx``: :math:`(B, K_\text{aux})` if ``aux_k > 0``, else ``None``.
          - ``aux_act``: :math:`(B, K_\text{aux})` if ``aux_k > 0``, else ``None``.

    Attributes:
        weight: the learnable weights of the module of shape
            :math:`(\text{out\_features}, \text{in\_features})`. The values are
            initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`, where
            :math:`k = \frac{1}{\text{in\_features}}`
        bias:   the learnable bias of the module of shape :math:`(\text{out\_features})`.
                If :attr:`bias` is ``True``, the values are initialized from
                :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})` where
                :math:`k = \frac{1}{\text{in\_features}}`

    Examples::
        >>> m = TopKSparseEncoder(20, 30, 3)
        >>> input = torch.randn(128, 20)
        >>> output = m(input)
        >>> print(output.idx_BK.shape, output.act_BK.shape)
        torch.Size([128, 3]) torch.Size([128, 3])
    """
    in_features: int
    out_features: int
    k: int
    aux_k: int
    apply_relu: bool
    kernel: SupportedEncoderKernel

    weight: torch.nn.Parameter

    def __init__(
            self,
            in_features: int,
            out_features: int,
            k: int,
            bias: bool = True,
            aux_k: int = 0,
            apply_relu: bool = True,
            kernel: SupportedEncoderKernel = "gather",
            device: Device = None,
            dtype=None,
            ) -> None:
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        if aux_k < 0:
            raise ValueError(f"aux_k must be >= 0, got {aux_k}")
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(in_features=in_features, out_features=out_features)
        self.k = k
        self.aux_k = aux_k
        self.apply_relu = apply_relu
        self.kernel = kernel

        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        Resets parameters based on their initialization used in ``__init__``.
        """
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / fan_in ** 0.5 if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    # TODO implement real aux topK (on dead latents). Currently it's on the k_aux next.
    def forward(self, x_BD: torch.Tensor) -> TopKEncoderOutput:
        k_total = self.k + self.aux_k

        topk_total_idx, topk_total_act = TopKSparseEncoderAutograd.apply(
                x_BD,
                self.weight,
                self.bias,
                k_total,
                self.aux_k > 0,  # sort only if aux
                self.apply_relu,
                self.kernel
                )

        if self.aux_k == 0:
            return TopKEncoderOutput(
                    batch_size=x_BD.shape[0],
                    dimension=self.out_features,
                    idx_BK=topk_total_idx,
                    act_BK=topk_total_act
                    )

        topk_idx = topk_total_idx[:, :self.k]
        topk_act = topk_total_idx[:, :self.k]
        aux_topk_idx = topk_total_idx[:, self.k:]
        aux_topk_act = topk_total_idx[:, self.k:]

        return TopKEncoderOutput(
                batch_size=x_BD.shape[0],
                dimension=self.out_features,
                idx_BK=topk_idx,
                act_BK=topk_act,
                aux_idx=aux_topk_idx,
                aux_act=aux_topk_act,
                )

    def extra_repr(self) -> str:
        """
        Return the extra representation of the module.
        """
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"k={self.k}, "
                f"bias={self.bias is not None}, "
                f"aux_k={self.aux_k}, "
                f"apply_relu={self.apply_relu}, "
                f"kernel={self.kernel}"
                )


class TorchTopKSparseEncoder(BaseEncoderModule):
    """
    Torch equivalent implementation of TopKSparseEncoder, mainly used for benchmarking.
    """
    in_features: int
    out_features: int
    k: int
    aux_k: int
    apply_relu: bool

    linear: nn.Linear

    def __init__(
            self,
            in_features: int,
            out_features: int,
            k: int,
            bias: bool = True,
            aux_k: int = 0,
            apply_relu: bool = True,
            device=None,
            dtype: Device = None,
            ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(in_features=in_features, out_features=out_features)
        self.k = k
        self.aux_k = aux_k
        self.apply_relu = apply_relu

        self.linear = nn.Linear(in_features, out_features, bias=bias, **factory_kwargs)

    # TODO implement real aux topK (on dead latents). Currently it's on the k_aux next.
    def forward(self, x_BD: torch.Tensor) -> TopKEncoderOutput:
        k_total = self.k + self.aux_k

        z = self.linear(x_BD)
        topk = torch.topk(z, k_total, dim=-1, largest=True, sorted=self.aux_k > 0)
        topk_total_idx = topk.indices
        topk_total_act = topk.values
        if self.apply_relu:
            topk_total_act = torch.relu(topk_total_act)

        if self.aux_k == 0:
            return TopKEncoderOutput(
                    batch_size=x_BD.shape[0],
                    dimension=self.out_features,
                    idx_BK=topk_total_idx,
                    act_BK=topk_total_act
                    )

        topk_idx = topk_total_idx[:, :self.k]
        topk_act = topk_total_idx[:, :self.k]
        aux_topk_idx = topk_total_idx[:, self.k:]
        aux_topk_act = topk_total_idx[:, self.k:]

        return TopKEncoderOutput(
                batch_size=x_BD.shape[0],
                dimension=self.out_features,
                idx_BK=topk_idx,
                act_BK=topk_act,
                aux_idx=aux_topk_idx,
                aux_act=aux_topk_act,
                )

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"k={self.k}, "
                f"bias={self.bias is not None}, "
                f"aux_k={self.aux_k}, "
                f"apply_relu={self.apply_relu}, "
                )

    @property
    def weight(self):
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias
