"""
@author Concordance / Remy SIAHAAN
"""

import unittest

import torch

from mistral_sae.config import configuration, load_toml
from mistral_sae.coverage._unit_support_data import FakeActivationModel, FakeTDManager

load_toml()
from mistral_sae.data import ActivationDataset
from mistral_sae.common import NotLoadedError


class TestActivationDatasetLogic(unittest.TestCase):
    def test_01_load_initializes_dependencies_and_embedding_dim(self):
        td_manager = FakeTDManager()
        model = FakeActivationModel(embedding_dim=7)
        ds = ActivationDataset(td_manager, model)

        ds.load()
        ds.load()

        self.assertTrue(ds.loaded)
        self.assertEqual(td_manager.load_calls, 1)
        self.assertEqual(model.load_calls, 1)
        self.assertEqual(ds.embedding_dim, 7)

    def test_02_iter_raises_if_not_loaded(self):
        td_manager = FakeTDManager()
        model = FakeActivationModel()
        ds = ActivationDataset(td_manager, model)

        with self.assertRaises(NotLoadedError):
            next(iter(ds))

    def test_03_iter_yields_target_batch_and_sets_alpha(self):
        td_manager = FakeTDManager()
        model = FakeActivationModel(embedding_dim=3, acts=torch.ones(3, 3))
        ds = ActivationDataset(td_manager, model)
        ds.load()

        with configuration(llm={"batch_size": 2}, sae={"batch_size": 2}):
            batch = next(iter(ds))

        self.assertEqual(tuple(batch.shape), (2, 3))
        self.assertIsNotNone(ds.alpha)
        self.assertEqual(td_manager.sample_calls, 1)

    def test_04_iter_raises_when_model_acts_not_2d(self):
        td_manager = FakeTDManager()
        model = FakeActivationModel(embedding_dim=3, acts=torch.ones(3))
        ds = ActivationDataset(td_manager, model)
        ds.load()

        with configuration(llm={"batch_size": 1}, sae={"batch_size": 1}):
            with self.assertRaises(ValueError):
                next(iter(ds))


if __name__ == "__main__":
    unittest.main()
