"""
@author Concordance / Rémy SIAHAAN
"""
import abc
from dataclasses import dataclass

import torch
import torch.nn as nn

from mistral_sae.common import COORepr
from mistral_sae.data import TextDataset


class BaseEncoderModule(nn.Module):
    in_features: int
    out_features: int

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features


@dataclass(frozen=True)
class SparseEncoderOutput(abc.ABC):
    batch_size: int
    dimension: int

    def __new__(cls, *args, **kwargs):
        if cls == TextDataset or cls.__bases__[0] == TextDataset:
            raise TypeError("Cannot instantiate TextDataset directly.")
        return super().__new__(cls)

    @abc.abstractmethod
    def to_coo(self) -> COORepr:
        ...

    @abc.abstractmethod
    def to_dense(self) -> torch.Tensor:
        ...
