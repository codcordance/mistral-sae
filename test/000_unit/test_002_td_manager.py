"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import load_toml
from mistral_sae.coverage._unit_support_data import FakeDataset

load_toml()
from mistral_sae.data import TextDatasetsManager
from mistral_sae.common import NotLoadedError


class TestTextDatasetsManagerLogic(unittest.TestCase):
    def test_01_load_initializes_iterators_once(self):
        d1 = FakeDataset(prob=0.7, load_items=["a1", "a2"])
        d2 = FakeDataset(prob=0.3, load_items=["b1", "b2"])
        manager = TextDatasetsManager([d1, d2])

        manager.load()
        manager.load()

        self.assertTrue(manager.loaded)
        self.assertEqual(d1.load_calls, 1)
        self.assertEqual(d2.load_calls, 1)
        self.assertEqual(len(manager.iters), 2)

    def test_02_get_counts_respects_probabilities_and_batch_size(self):
        d1 = FakeDataset(prob=0.7, load_items=[])
        d2 = FakeDataset(prob=0.3, load_items=[])
        manager = TextDatasetsManager([d1, d2])

        counts = manager._get_counts(10)

        self.assertEqual(sum(counts), 10)
        self.assertEqual(counts, [7, 3])

    def test_03_sample_batch_raises_if_not_loaded(self):
        d1 = FakeDataset(prob=1.0, load_items=["x"])
        manager = TextDatasetsManager([d1])
        with self.assertRaises(NotLoadedError):
            manager.sample_batch(1)

    def test_04_sample_batch_reloads_exhausted_iterator(self):
        d1 = FakeDataset(prob=1.0, load_items=["first"], reload_items=["reloaded"])
        manager = TextDatasetsManager([d1])
        manager.load()

        batch = manager.sample_batch(2)

        self.assertEqual(len(batch), 2)
        self.assertCountEqual(batch, ["first", "reloaded"])
        self.assertEqual(d1.reload_calls, 1)


if __name__ == "__main__":
    unittest.main()
