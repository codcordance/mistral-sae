"""
@author Concordance / Rémy SIAHAAN
"""

from dataclasses import dataclass

import torch
import torch.nn as nn


class BaseDecoderModule(nn.Module):
    in_features: int
    out_features: int
    stores_weight_as_transpose: bool

    def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            stores_weight_as_transpose: bool,
            ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.stores_weight_as_transpose = stores_weight_as_transpose


@dataclass(frozen=True)
class SparseDecoderOutput:
    recon: torch.Tensor
    sparsity_term: torch.Tensor
