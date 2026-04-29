"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

from mistral_sae.config import configuration, load_toml
from mistral_sae.coverage._unit_support_data import ConcreteTextDataset, FakeHFDataset

load_toml()
from mistral_sae.common import NotLoadedError


class TestTextDatasetLogic(unittest.TestCase):
    @patch("mistral_sae.data._text_dataset.load_dataset")
    def test_01_load_sets_state_and_uses_shuffle_seed(self, mock_load_dataset):
        fake_ds = FakeHFDataset([{"text": "a"}])
        mock_load_dataset.return_value = fake_ds
        ds = ConcreteTextDataset(path="dummy/path", split="train", prob=1.0)

        with configuration(textdata={"shuffle_seed": 123}):
            iterator = ds.load()

        self.assertTrue(ds.loaded)
        self.assertIsNotNone(iterator)
        mock_load_dataset.assert_called_once_with("dummy/path", split="train")
        self.assertEqual(fake_ds.shuffle_seeds, [123])

    @patch("mistral_sae.data._text_dataset.load_dataset")
    def test_02_iter_yields_chat_completion_requests(self, mock_load_dataset):
        fake_ds = FakeHFDataset([{"text": "hello"}])
        mock_load_dataset.return_value = fake_ds
        ds = ConcreteTextDataset(path="dummy/path", split="train", prob=1.0)

        with configuration(textdata={"continue_final_message": True}):
            ds.load()
            req = next(iter(ds))

        self.assertEqual(req.messages[0].role, "user")
        self.assertEqual(req.messages[0].content[0].text, "hello")
        self.assertTrue(req.continue_final_message)

    def test_03_reload_raises_if_not_loaded(self):
        ds = ConcreteTextDataset(path="dummy/path", split="train", prob=1.0)
        with self.assertRaises(NotLoadedError):
            ds.reload()


if __name__ == "__main__":
    unittest.main()
