"""
@author Concordance / Rémy SIAHAAN

Unit tests for the MiniMax / large-model activation-extraction stack:
HFBatchTokenizer, the Mistral tokenizer's request wrapping, the hooked + early-exiting
MiniMaxModelForSAE, and the model-family factory.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mistral_sae.config import configuration, load_toml

load_toml()
from mistral_sae.coverage._unit_support_models import FakeMiniMaxHFModel, FakeTokenizer
from mistral_sae.lm import (
    HFBatchTokenizer,
    MiniMaxModel,
    MiniMaxModelForSAE,
    MistralBatchTokenizer,
    SlicedMistralModel,
    build_model_for_sae,
    )

_HF_TOKENIZER_PATH = "mistral_sae.lm._minimax_model_for_sae.HFBatchTokenizer"
_FROM_PRETRAINED_PATH = "transformers.AutoModelForCausalLM.from_pretrained"


class TestHFBatchTokenizer(unittest.TestCase):
    def test_01_normalize_content_and_conversation(self):
        tok = HFBatchTokenizer()
        self.assertEqual(tok._normalize_content("hello"), "hello")
        self.assertEqual(
                tok._normalize_content([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
                "ab",
                )
        conv = [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "system", "content": "sys"},
            ]
        self.assertEqual(
                tok._normalize_conversation(conv),
                [{"role": "user", "content": "hi"}, {"role": "system", "content": "sys"}],
                )

    def test_02_tokenize_batch_free_left_pads(self):
        tok = HFBatchTokenizer()
        tok.loaded = True
        tok.pad_id = 0
        with patch.object(tok, "_encode", side_effect=[[1, 2, 3], [4, 5]]):
            with configuration(llm={"device": "cpu"}):
                input_ids, attention_mask = tok.tokenize_batch_free([["a"], ["b"]])
        self.assertEqual(input_ids.tolist(), [[1, 2, 3], [0, 4, 5]])
        self.assertEqual(attention_mask.tolist(), [[1, 1, 1], [0, 1, 1]])

    def test_03_tokenize_batch_strict_truncates_and_left_pads(self):
        tok = HFBatchTokenizer()
        tok.loaded = True
        tok.pad_id = 0
        with patch.object(tok, "_encode", side_effect=[[1, 2, 3, 4], [9]]):
            with configuration(llm={"device": "cpu", "seq_token_len": 3}):
                input_ids, attention_mask = tok.tokenize_batch_strict([["a"], ["b"]])
        self.assertEqual(input_ids.tolist(), [[1, 2, 3], [0, 0, 9]])
        self.assertEqual(attention_mask.tolist(), [[1, 1, 1], [0, 0, 1]])


class TestMistralTokenizerWrapping(unittest.TestCase):
    def test_01_encode_builds_request_with_continue_final_message(self):
        # The ChatCompletionRequest wrapping (with continue_final_message) now lives in the tokenizer.
        tok = MistralBatchTokenizer()
        tok.loaded = True
        captured = {}

        class _Inner:
            def encode_chat_completion(self, req):
                captured["req"] = req
                return SimpleNamespace(tokens=[1, 2, 3])

        tok.tokenizer = _Inner()
        conv = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]

        with configuration(textdata={"continue_final_message": True}):
            out = tok._encode(conv)

        self.assertEqual(out, [1, 2, 3])
        self.assertTrue(captured["req"].continue_final_message)
        self.assertEqual(captured["req"].messages[0].content[0].text, "hi")


class TestMiniMaxModelForSAE(unittest.TestCase):
    @patch(_HF_TOKENIZER_PATH, return_value=FakeTokenizer())
    @patch(_FROM_PRETRAINED_PATH)
    def test_01_load_locates_layers_and_registers_hook(self, mock_from_pretrained, _mock_tok):
        mock_from_pretrained.return_value = FakeMiniMaxHFModel(n_layers=4, d=16)

        with configuration(llm={"sae_layer": 2, "device": "cpu", "early_exit": True, "trust_remote_code": True}):
            model = MiniMaxModel(model_id="fake/minimax", device="cpu")
            model.load()

            self.assertTrue(model.loaded)
            self.assertEqual(model.embedding_dim, 16)
            self.assertEqual(len(model._layers), 4)
            self.assertIsNotNone(model._hook_handle)

        called_kwargs = mock_from_pretrained.call_args.kwargs
        self.assertTrue(called_kwargs["trust_remote_code"])
        self.assertNotIn("device_map", called_kwargs)  # device_map is None -> not passed

    @patch(_HF_TOKENIZER_PATH, return_value=FakeTokenizer())
    @patch(_FROM_PRETRAINED_PATH)
    def test_02_early_exit_captures_layer_and_skips_upper_layers(self, mock_from_pretrained, _mock_tok):
        fake = FakeMiniMaxHFModel(n_layers=4, d=16)
        mock_from_pretrained.return_value = fake

        with configuration(llm={"sae_layer": 2, "device": "cpu", "early_exit": True}):
            model = MiniMaxModel(model_id="fake/minimax", device="cpu")
            model.load()
            out = model.get_layer_activations_from_batch([[{"role": "user", "content": "x"}]])

        # FakeTokenizer yields ids [[1,2],[3,4]] with mask [[1,1],[1,0]] -> 3 valid tokens.
        self.assertEqual(tuple(out.shape), (3, 16))
        # Each layer adds 1.0; captured after sae_layer=2 layers -> 2.0 everywhere.
        self.assertTrue(torch.allclose(out, torch.full((3, 16), 2.0)))
        # Early exit: only layers 0 and 1 ran (2 and 3 skipped).
        self.assertEqual(fake.executed, [0, 1])
        self.assertEqual(fake.forward_count, 1)

    @patch(_HF_TOKENIZER_PATH, return_value=FakeTokenizer())
    @patch(_FROM_PRETRAINED_PATH)
    def test_03_full_forward_when_early_exit_disabled(self, mock_from_pretrained, _mock_tok):
        fake = FakeMiniMaxHFModel(n_layers=4, d=16)
        mock_from_pretrained.return_value = fake

        with configuration(llm={"sae_layer": 2, "device": "cpu", "early_exit": False}):
            model = MiniMaxModel(model_id="fake/minimax", device="cpu")
            model.load()
            out = model.get_layer_activations_from_batch([[{"role": "user", "content": "x"}]])

        # Still captured at layer index sae_layer-1=1 (value 2.0), even though the full stack ran.
        self.assertTrue(torch.allclose(out, torch.full((3, 16), 2.0)))
        self.assertEqual(fake.executed, [0, 1, 2, 3])

    @patch(_HF_TOKENIZER_PATH, return_value=FakeTokenizer())
    @patch(_FROM_PRETRAINED_PATH)
    def test_04_device_map_is_forwarded_and_skips_to_device(self, mock_from_pretrained, _mock_tok):
        mock_from_pretrained.return_value = FakeMiniMaxHFModel(n_layers=3, d=16)

        with configuration(llm={"sae_layer": 1, "device": "cpu", "device_map": "auto"}):
            model = MiniMaxModel(model_id="fake/minimax", device="cpu")
            model.load()

        self.assertTrue(model.loaded)
        self.assertEqual(mock_from_pretrained.call_args.kwargs["device_map"], "auto")

    @patch(_HF_TOKENIZER_PATH, return_value=FakeTokenizer())
    @patch(_FROM_PRETRAINED_PATH)
    def test_05_sae_layer_out_of_range_raises(self, mock_from_pretrained, _mock_tok):
        mock_from_pretrained.return_value = FakeMiniMaxHFModel(n_layers=4, d=16)

        with configuration(llm={"sae_layer": 99, "device": "cpu"}):
            model = MiniMaxModel(model_id="fake/minimax", device="cpu")
            with self.assertRaises(ValueError):
                model.load()


class TestModelFactory(unittest.TestCase):
    def test_01_factory_selects_mistral(self):
        with configuration(llm={"model_family": "mistral"}):
            model = build_model_for_sae()
        self.assertIsInstance(model, SlicedMistralModel)

    @patch(_HF_TOKENIZER_PATH, return_value=FakeTokenizer())
    def test_02_factory_selects_minimax(self, _mock_tok):
        with configuration(llm={"model_family": "minimax"}):
            model = build_model_for_sae()
        self.assertIsInstance(model, MiniMaxModelForSAE)

    def test_03_invalid_family_is_rejected_by_config(self):
        # model_family is a Literal, so an invalid value is rejected at config-validation time.
        with self.assertRaises(Exception):
            with configuration(llm={"model_family": "bogus"}):
                build_model_for_sae()


if __name__ == "__main__":
    unittest.main()
