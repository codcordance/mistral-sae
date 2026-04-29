"""
@author Concordance / Rémy SIAHAAN
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from typing_extensions import override

from mistral_sae.common import COORepr, Device, SupportedEncoderKernel
from ._autograd import DynamicSparseEncoderAutograd
from ._common import BaseEncoderModule, SparseEncoderOutput


@dataclass(frozen=True)
class DynamicEncoderOutput(SparseEncoderOutput):
    idxB: torch.Tensor
    idxH: torch.Tensor
    act: torch.Tensor

    @override
    def to_coo(self) -> COORepr:
        if not hasattr(self, '_cached_coo'):
            res = COORepr(self.idxB, self.idxH, self.act)
            object.__setattr__(self, '_cached_coo', res)
            return res

        return getattr(self, '_cached_coo')

    @override
    def to_dense(self) -> torch.Tensor:
        if not hasattr(self, '_cached_dense'):
            res = torch.zeros((self.batch_size, self.dimension), dtype=self.act.dtype, device=self.act.device)
            res[self.idxB, self.idxH] = self.act
            object.__setattr__(self, '_cached_dense', res)
            return res

        return getattr(self, '_cached_dense')


class DynamicSparseEncoder(BaseEncoderModule):
    r"""Apply an affine projection and keep only positive activations.

    The module computes :math:`z = xA^T + b`, then returns a sparse view of
    :math:`\max(z, 0)` as coordinate/value triplets.

    Args:
        in_features: size of each input sample
        out_features: size of each output sample
        bias: If set to ``False``, the layer will not learn an additive bias.
            Default: ``True``
        kernel: Triton kernel to use for the backward. Currently only support "gather".
            Default: ``gather``

    Shape:
        - Input: :math:`(B, H)` where
          :math:`H = \text{in\_features}`.
        - Output: :class:`DynamicEncoderOutput` with:
          - ``idxB``: :math:`(N,)` batch indices of positive activations.
          - ``idxH``: :math:`(N,)` feature indices of positive activations.
          - ``act``: :math:`(N,)` activation values at ``(idxB, idxH)``.
          Here :math:`N` is the number of positive activations in the batch and
          varies with the input.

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
        >>> m = DynamicSparseEncoder(20, 30)
        >>> input = torch.randn(128, 20)
        >>> output = m(input)
        >>> print(output.idxB.shape, output.idxH.shape, output.act_BK.shape)
        torch.Size([N]) torch.Size([N]) torch.Size([N])
    """
    in_features: int
    out_features: int
    kernel: SupportedEncoderKernel

    weight: torch.nn.Parameter

    def __init__(
            self,
            in_features: int,
            out_features: int,
            bias: bool = True,
            kernel: SupportedEncoderKernel = "gather",
            device: Device = None,
            dtype=None,
            ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(in_features=in_features, out_features=out_features)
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

    def forward(self, x_BD: torch.Tensor) -> DynamicEncoderOutput:
        relu_idxB_N, relu_idxH_N, relu_act_N = DynamicSparseEncoderAutograd.apply(
                x_BD,
                self.weight,
                self.bias,
                self.kernel,
                )

        return DynamicEncoderOutput(
                batch_size=x_BD.shape[0],
                dimension=self.out_features,
                idxB=relu_idxB_N,
                idxH=relu_idxH_N,
                act=relu_act_N
                )

    def extra_repr(self) -> str:
        """
        Return the extra representation of the module.
        """
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}, "
                f"kernel={self.kernel}"
                )


class TorchDynamicSparseEncoder(BaseEncoderModule):
    """
    Torch equivalent implementation of DynamicSparseEncoder, mainly used for benchmarking.
    """
    in_features: int
    out_features: int

    linear: nn.Linear

    def __init__(
            self,
            in_features: int,
            out_features: int,
            bias: bool = True,
            device: Device = None,
            dtype=None,
            ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(in_features=in_features, out_features=out_features)

        self.linear = nn.Linear(in_features, out_features, bias=bias, **factory_kwargs)

    def forward(self, x_BD: torch.Tensor) -> DynamicEncoderOutput:
        z_BD = self.linear(x_BD)
        relu_idxB_N, relu_idxH_N = torch.where(z_BD > 0)
        relu_act_N = z_BD[relu_idxB_N, relu_idxH_N]

        return DynamicEncoderOutput(
                batch_size=x_BD.shape[0],
                dimension=self.out_features,
                idxB=relu_idxB_N,
                idxH=relu_idxH_N,
                act=relu_act_N
                )

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}"
                )

    @property
    def weight(self):
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias
