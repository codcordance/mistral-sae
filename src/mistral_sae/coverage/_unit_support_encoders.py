"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import torch

from mistral_sae.encoders._dynamic import TorchDynamicSparseEncoder
from mistral_sae.encoders._topk import TorchTopKSparseEncoder


class MockDynamicSparseEncoder(TorchDynamicSparseEncoder):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, kernel: str = "gather", **kwargs):
        _ = kernel
        super().__init__(in_features=in_features, out_features=out_features, bias=bias, **kwargs)


class MockTopKSparseEncoder(TorchTopKSparseEncoder):
    def __init__(
            self,
            in_features: int,
            out_features: int,
            k: int,
            bias: bool = True,
            aux_k: int = 0,
            apply_relu: bool = True,
            kernel: str = "gather",
            **kwargs,
            ):
        _ = kernel
        super().__init__(
                in_features=in_features,
                out_features=out_features,
                k=k,
                bias=bias,
                aux_k=aux_k,
                apply_relu=apply_relu,
                **kwargs,
                )


class DummyEncoder(torch.nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones((d_out, d_in), dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.zeros((d_out,), dtype=torch.float32))
