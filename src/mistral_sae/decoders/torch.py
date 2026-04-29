"""
@author Concordance / Remy SIAHAAN
"""
import torch
import torch.nn as nn

from mistral_sae.common import Device
from mistral_sae.decoders._common import BaseDecoderModule, SparseDecoderOutput
from mistral_sae.encoders import SparseEncoderOutput, TopKEncoderOutput


class BagDecoder(BaseDecoderModule):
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
        feature_norms = torch.linalg.vector_norm(self.weight, dim=1)
        use_mixed_output = torch.is_autocast_enabled()
        device_type = self.weight.device.type

        if isinstance(x, TopKEncoderOutput):
            act_bk = x.act_BK
            with torch.autocast(device_type=device_type, enabled=False):
                out = self.bias + nn.functional.embedding_bag(
                        x.idx_BK,
                        self.weight,
                        mode="sum",
                        per_sample_weights=act_bk.to(self.weight.dtype),
                        )
                sparsity_per_sample = nn.functional.embedding_bag(
                        x.idx_BK,
                        feature_norms[:, None],
                        mode="sum",
                        per_sample_weights=act_bk.to(feature_norms.dtype),
                        ).squeeze(-1)
            if use_mixed_output:
                out = out.to(act_bk.dtype)
        else:
            x_coo = x.to_coo()
            idxB, idxH, act = x_coo.idxB, x_coo.idxH, x_coo.act
            offsets = torch.cat((idxB.new_zeros(1), idxB.bincount().cumsum(0)))
            with torch.autocast(device_type=device_type, enabled=False):
                out = self.bias + nn.functional.embedding_bag(
                        idxH,
                        self.weight,
                        offsets=offsets,
                        include_last_offset=True,
                        mode="sum",
                        per_sample_weights=act.to(self.weight.dtype),
                        )
                sparsity_per_sample = nn.functional.embedding_bag(
                        idxH,
                        feature_norms[:, None],
                        offsets=offsets,
                        include_last_offset=True,
                        mode="sum",
                        per_sample_weights=act.to(feature_norms.dtype),
                        ).squeeze(-1)
            if use_mixed_output:
                out = out.to(act.dtype)

        sparsity_term = sparsity_per_sample.mean()
        return SparseDecoderOutput(out, sparsity_term)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}, "
                )


class TorchDecoder(BaseDecoderModule):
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
        super().__init__(
                in_features=in_features,
                out_features=out_features,
                stores_weight_as_transpose=False,
                )
        self.linear = nn.Linear(in_features, out_features, bias=bias, **factory_kwargs)

    def forward(self, x: SparseEncoderOutput) -> SparseDecoderOutput:
        act = x.to_dense()
        norms = torch.linalg.vector_norm(self.linear.weight, dim=0)
        sparsity_term = (act * norms[None, :]).sum(dim=1).mean()
        return SparseDecoderOutput(self.linear(act), sparsity_term)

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


class DenseDecoder(TorchDecoder):
    pass
