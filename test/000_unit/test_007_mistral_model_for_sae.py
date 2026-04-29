"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

from mistral_sae.config import configuration, load_toml
from mistral_sae.coverage._unit_support_models import FakeHFModel, FakeSlicedHFModel, FakeTokenizer

load_toml()
from mistral_sae.lm import CausalMistralModel, DefaultMistralModel, MistralModel, SlicedMistralModel
from mistral_sae.common import ModelCompileAttentionImplementationError


class TestMistralModelForSAE(unittest.TestCase):
    @patch("mistral_sae.lm._mistral_model_for_sae.MistralBatchTokenizer", return_value=FakeTokenizer())
    @patch("mistral_sae.lm._mistral_models.SlicedMistral3ForCausalLM.from_pretrained")
    def test_01_sliced_load_passes_max_layer_and_attention_impl(
            self,
            mock_from_pretrained,
            _mock_tokenizer_cls,
            ):
        mock_from_pretrained.return_value = FakeHFModel()

        model = SlicedMistralModel(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                device="cpu",
                compile_variant="none",
                attention_implementation="sdpa",
                max_layer=12,
                )
        model.load()

        self.assertTrue(model.loaded)
        mock_from_pretrained.assert_called_once()
        called_kwargs = mock_from_pretrained.call_args.kwargs
        self.assertEqual(called_kwargs["max_layer"], 12)
        self.assertEqual(called_kwargs["attn_implementation"], "sdpa")
        self.assertEqual(called_kwargs["torch_dtype"], model.dtype)

    def test_02_default_and_causal_models_force_compile_off(self):
        default_model = DefaultMistralModel(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                device="cpu",
                compile_variant="inductor_default",
                )
        causal_model = CausalMistralModel(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                device="cpu",
                compile_variant="inductor_default",
                )

        self.assertEqual(default_model.compile_variant, "none")
        self.assertEqual(causal_model.compile_variant, "none")
        self.assertFalse(default_model.compile_enabled)
        self.assertFalse(causal_model.compile_enabled)

    @patch("mistral_sae.lm._mistral_model_for_sae.MistralBatchTokenizer", return_value=FakeTokenizer())
    @patch("mistral_sae.lm._mistral_models.SlicedMistral3ForCausalLM.from_pretrained")
    def test_03_sliced_forward_uses_direct_tensor_path(
            self,
            mock_from_pretrained,
            _mock_tokenizer_cls,
            ):
        fake_model = FakeSlicedHFModel()
        mock_from_pretrained.return_value = fake_model

        model = SlicedMistralModel(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                device="cpu",
                compile_variant="none",
                attention_implementation="sdpa",
                max_layer=12,
                )
        model.load()

        with configuration(llm={"sae_layer": 12}):
            out = model.get_layer_activations_from_batch([object()])

        self.assertEqual(tuple(out.shape), (3, 16))
        self.assertIsNotNone(fake_model.last_call_kwargs)
        self.assertFalse(fake_model.last_call_kwargs["use_cache"])
        self.assertFalse(fake_model.last_call_kwargs["output_hidden_states"])
        self.assertNotIn("return_dict", fake_model.last_call_kwargs)

    def test_04_compile_with_flash_attention_raises_only_with_fullgraph(self):
        model = MistralModel(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                device="cpu",
                compile_variant="inductor_default",
                attention_implementation="flash_attention_2",
                full_graph=True,
                )
        with self.assertRaises(ModelCompileAttentionImplementationError):
            model.load()

        model_ok = MistralModel(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                device="cpu",
                compile_variant="inductor_default",
                attention_implementation="flash_attention_2",
                full_graph=False,
                )
        with patch("mistral_sae.lm._mistral_model_for_sae.MistralBatchTokenizer",
                   return_value=FakeTokenizer()):
            with patch("mistral_sae.lm._mistral_models.Mistral3ForCausalLM.from_pretrained",
                       return_value=FakeHFModel()):
                with patch("mistral_sae.common._compile.torch.compile",
                           side_effect=lambda m, **kwargs: m):
                    with patch("mistral_sae.lm._mistral_model_for_sae.prepare_compile_runtime"):
                        model_ok.load()
        self.assertTrue(model_ok.loaded)

    @patch("mistral_sae.lm._mistral_model_for_sae.logger")
    @patch("mistral_sae.lm._mistral_model_for_sae.MistralBatchTokenizer", return_value=FakeTokenizer())
    @patch("mistral_sae.lm._mistral_models.Mistral3ForCausalLM.from_pretrained")
    @patch("mistral_sae.lm._mistral_model_for_sae.prepare_compile_runtime")
    @patch("mistral_sae.common._compile.torch.compile", side_effect=lambda m, **kwargs: m)
    def test_05_compile_path_and_first_iteration_message(
            self,
            mock_torch_compile,
            mock_prepare_compile_runtime,
            mock_from_pretrained,
            _mock_tokenizer_cls,
            mock_logger,
            ):
        mock_from_pretrained.return_value = FakeHFModel()

        model = MistralModel(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                device="cpu",
                attention_implementation="sdpa",
                compile_variant="inductor_default",
                full_graph=True,
                )
        model.load()
        mock_prepare_compile_runtime.assert_called_once()
        self.assertEqual(mock_torch_compile.call_count, 1)
        self.assertEqual(mock_torch_compile.call_args.kwargs["backend"], "inductor")
        self.assertTrue(mock_torch_compile.call_args.kwargs["fullgraph"])

        with configuration(llm={"sae_layer": 1}):
            out_1 = model.get_layer_activations_from_batch([object()])
            out_2 = model.get_layer_activations_from_batch([object()])
        self.assertEqual(tuple(out_1.shape), (3, 16))
        self.assertEqual(tuple(out_2.shape), (3, 16))
        self.assertEqual(
                sum(1 for c in mock_logger.info.call_args_list if
                    c.args and c.args[0] == "first iteration, compiling..."),
                1,
                )


if __name__ == "__main__":
    unittest.main()
