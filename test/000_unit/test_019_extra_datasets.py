"""
@author Concordance / Rémy SIAHAAN

Unit tests for the additional (English) datasets and the config-driven dataset selection.
"""

import unittest

from mistral_sae.config import configuration, load_toml

load_toml()
from mistral_sae.data import DS_FineWeb, DS_UltraChat, build_text_datasets


class TestExtraDatasets(unittest.TestCase):
    def test_01_fineweb_is_streaming_and_chunks_to_user_messages(self):
        with configuration(textdata={"CHUNK_LEN_FINEWEB": 4}):
            ds = DS_FineWeb()
            convs = ds.parse_entry({"text": "abcdefg"})

        self.assertTrue(ds.streaming)
        self.assertEqual(ds.name, "sample-10BT")
        # chunk_text("abcdefg", max_len=4) -> ["abcd", "efg"]
        self.assertEqual(len(convs), 2)
        self.assertEqual(convs[0][0]["role"], "user")
        self.assertEqual(convs[0][0]["content"][0]["text"], "abcd")
        self.assertEqual(convs[1][0]["content"][0]["text"], "efg")

    def test_02_ultrachat_parses_roles_and_skips_empty(self):
        ds = DS_UltraChat()
        entry = {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "yo"},
                {"role": "user", "content": ""},  # empty -> skipped
                ],
            }

        convs = ds.parse_entry(entry)

        self.assertEqual(len(convs), 1)
        conv = convs[0]
        self.assertEqual(len(conv), 3)
        self.assertEqual(conv[0], {"role": "system", "content": "sys"})
        self.assertEqual(conv[1], {"role": "user", "content": [{"type": "text", "text": "hi"}]})
        self.assertEqual(conv[2], {"role": "assistant", "content": [{"type": "text", "text": "yo"}]})


class TestDatasetSelection(unittest.TestCase):
    def test_01_default_config_is_the_french_mix(self):
        datasets = build_text_datasets()
        names = sorted(type(d).__name__ for d in datasets)
        self.assertEqual(names, ["DS_Claire", "DS_PDBooks", "DS_Tulu"])

    def test_02_probabilities_select_the_active_mix(self):
        with configuration(textdata={
            "P_PDBOOKS": 0.0, "P_CLAIRE": 0.0, "P_TULU": 0.0,
            "P_FINEWEB": 0.9, "P_ULTRACHAT": 0.1,
            }):
            datasets = build_text_datasets()
        names = sorted(type(d).__name__ for d in datasets)
        self.assertEqual(names, ["DS_FineWeb", "DS_UltraChat"])

    def test_03_no_dataset_enabled_raises(self):
        with configuration(textdata={
            "P_PDBOOKS": 0.0, "P_CLAIRE": 0.0, "P_TULU": 0.0,
            "P_FINEWEB": 0.0, "P_ULTRACHAT": 0.0,
            }):
            with self.assertRaises(ValueError):
                build_text_datasets()


if __name__ == "__main__":
    unittest.main()
