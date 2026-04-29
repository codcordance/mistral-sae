"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import torch

from mistral_sae.data import TextDataset


class ConcreteTextDataset(TextDataset):
    def parse_entry(self, entry: dict):
        text = entry["text"]
        return [[{"role": "user", "content": [{"type": "text", "text": text}]}]]


class FakeHFDataset:
    def __init__(self, rows):
        self._rows = rows
        self.shuffle_seeds = []

    def shuffle(self, seed):
        self.shuffle_seeds.append(seed)
        return self

    def __iter__(self):
        return iter(self._rows)


class FakeDataset:
    def __init__(self, prob, load_items, reload_items=None):
        self.prob = prob
        self._load_items = load_items
        self._reload_items = reload_items if reload_items is not None else load_items
        self.load_calls = 0
        self.reload_calls = 0

    def load(self):
        self.load_calls += 1
        return iter(self._load_items)

    def reload(self):
        self.reload_calls += 1
        return iter(self._reload_items)


class FakeTDManager:
    def __init__(self):
        self.load_calls = 0
        self.sample_calls = 0

    def load(self):
        self.load_calls += 1

    def sample_batch(self, batch_size):
        self.sample_calls += 1
        return [f"req-{i}" for i in range(batch_size)]


class FakeActivationModel:
    def __init__(self, embedding_dim=3, acts=None):
        self.embedding_dim = embedding_dim
        self.load_calls = 0
        self._acts = acts if acts is not None else torch.ones(3, embedding_dim)

    def load(self):
        self.load_calls += 1

    def get_layer_activations_from_batch(self, _batch_requests):
        return self._acts
