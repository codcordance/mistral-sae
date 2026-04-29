"""
@author Concordance / Remy SIAHAAN
"""
import torch
import torch.nn as nn

from mistral_sae.common import Device
from mistral_sae.decoders._autograd import DynamicSparseDecoderAutograd, SparseDecoderAutograd
from mistral_sae.decoders._common import BaseDecoderModule, SparseDecoderOutput
from mistral_sae.encoders import SparseEncoderOutput, TopKEncoderOutput


class SparseDecoder(BaseDecoderModule):
    in_features: int
    out_features: int

    weight: torch.nn.Parameter

    def __init__(
            self,
            in_features: int,
            out_features: int,
            bias: bool = True,
            device: Device = None,
            dtype=None,
            ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(
                in_features=in_features,
                out_features=out_features,
                stores_weight_as_transpose=True,
                )

        self.weight = nn.Parameter(torch.empty((in_features, out_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / fan_in ** 0.5 if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: SparseEncoderOutput) -> SparseDecoderOutput:
        recon_weight = self.weight
        recon_bias = self.bias
        norm_h = torch.linalg.vector_norm(self.weight, dim=1)

        if isinstance(x, TopKEncoderOutput):
            act_bk = x.act_BK
            if torch.is_autocast_enabled() and recon_weight.dtype != act_bk.dtype:
                recon_weight = recon_weight.to(act_bk.dtype)
                if recon_bias is not None:
                    recon_bias = recon_bias.to(act_bk.dtype)
            recon, sparsity_term = SparseDecoderAutograd.apply(
                    x.idx_BK,
                    act_bk,
                    recon_weight,
                    recon_bias,
                    norm_h,
                    )
        else:
            x_coo = x.to_coo()
            idxB, idxH, act = x_coo.idxB, x_coo.idxH, x_coo.act
            if torch.is_autocast_enabled() and recon_weight.dtype != act.dtype:
                recon_weight = recon_weight.to(act.dtype)
                if recon_bias is not None:
                    recon_bias = recon_bias.to(act.dtype)
            recon, sparsity_term = DynamicSparseDecoderAutograd.apply(
                    idxB,
                    idxH,
                    act,
                    recon_weight,
                    recon_bias,
                    norm_h,
                    x.batch_size,
                    )
        return SparseDecoderOutput(recon, sparsity_term)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}"
                )
