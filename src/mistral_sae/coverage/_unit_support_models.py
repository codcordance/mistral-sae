"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from mistral_sae.common import Device


class DummyGenerateModel:
    def __init__(self, generated_tokens: torch.Tensor):
        self._generated_tokens = generated_tokens

    def to(self, device: Device = None):
        return self

    def eval(self):
        return self

    def generate(self, *args, **kwargs):
        return self._generated_tokens


class DummyForwardModel:
    device: Device = "cpu"

    def __init__(self, output=None):
        self._output = output

    def to(self, device: Device = None):
        self.device = device or self.device
        return self

    def eval(self):
        return self

    def __call__(self, *args, **kwargs):
        return self._output


class FakeTokenizer:
    def load(self):
        return None

    def tokenize_batch_free(self, _batch):
        input_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        attention_mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.long)
        return input_ids, attention_mask

    def tokenize_batch_strict(self, _batch):
        return self.tokenize_batch_free(_batch)


class FakeHFModel:
    def __init__(self):
        self._emb = SimpleNamespace(embedding_dim=16)

    def to(self, _device):
        return self

    def eval(self):
        return self

    def get_input_embeddings(self):
        return self._emb

    def __call__(self, *args, **kwargs):
        hidden0 = torch.zeros(2, 2, 16)
        hidden1 = torch.ones(2, 2, 16)
        return SimpleNamespace(hidden_states=[hidden0, hidden1])


class FakeSlicedHFModel:
    def __init__(self):
        self._emb = SimpleNamespace(embedding_dim=16)
        self.last_call_kwargs = None

    def to(self, _device):
        return self

    def eval(self):
        return self

    def get_input_embeddings(self):
        return self._emb

    def __call__(self, *args, **kwargs):
        self.last_call_kwargs = kwargs
        hidden = torch.ones(2, 2, 16)
        return (hidden,)
