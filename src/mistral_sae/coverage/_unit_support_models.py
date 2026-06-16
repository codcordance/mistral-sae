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


class _FakeDecoderLayer(torch.nn.Module):
    """A real nn.Module so forward hooks fire; each layer adds 1.0 to the residual stream."""

    def __init__(self, idx: int, executed: list):
        super().__init__()
        self._idx = idx
        self._executed = executed

    def forward(self, hidden):
        self._executed.append(self._idx)
        # Return a tuple, like HF decoder layers; create a NEW tensor (no in-place) so a captured
        # earlier-layer output is not mutated by later layers.
        return (hidden + 1.0,)


class FakeMiniMaxHFModel(torch.nn.Module):
    """
    Minimal stand-in for an HF causal LM with a `model.layers` decoder stack, used to exercise the
    hooked / early-exiting extraction path without loading a real model.

    Layer i adds 1.0 to a zero residual stream, so the output captured after `sae_layer` layers equals
    `sae_layer`. `executed` records which layers actually ran (to assert early-exit skips upper layers).
    """

    def __init__(self, n_layers: int = 4, d: int = 16):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=n_layers)
        self._d = d
        self.executed: list[int] = []
        self.forward_count = 0
        self._embed = torch.nn.Embedding(32, d)
        inner = torch.nn.Module()
        inner.layers = torch.nn.ModuleList([_FakeDecoderLayer(i, self.executed) for i in range(n_layers)])
        self.model = inner

    def get_input_embeddings(self):
        return self._embed

    def forward(self, input_ids=None, attention_mask=None, **_kwargs):
        self.forward_count += 1
        self.executed.clear()
        b, t = input_ids.shape
        hidden = torch.zeros(b, t, self._d)
        for layer in self.model.layers:
            hidden = layer(hidden)[0]
        return SimpleNamespace(last_hidden_state=hidden)
