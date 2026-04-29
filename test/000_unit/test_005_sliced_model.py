"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

import torch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage._scenario_artifacts import save_artifact
from mistral_sae.coverage.test_sliced_model import run_test_sliced_model


class TestSlicedModelUnit(unittest.TestCase):
    @patch("mistral_sae.coverage.test_sliced_model.run_isolated_workload")
    @patch("mistral_sae.coverage.test_sliced_model.generate_lm_batch")
    def test_01_returns_zero_errors_with_matching_hidden_states(self, mock_generate_lm_batch, mock_run_nested):
        hidden = torch.ones(2, 3, 4)
        mock_generate_lm_batch.return_value = (
            torch.ones((4, 2048), dtype=torch.long),
            torch.ones((4, 2048), dtype=torch.long),
            )
        mock_run_nested.side_effect = [
            {"latency_ms": 1.5, "peak_mem_gb": 1.50, "artifact_path": save_artifact(hidden)},
            {"latency_ms": 1.2, "peak_mem_gb": 1.23, "artifact_path": save_artifact(hidden.clone())},
            {"latency_ms": 0.9, "peak_mem_gb": 0.98, "artifact_path": save_artifact(hidden.clone())},
            ]

        result = run_test_sliced_model(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                seq_len=2048,
                batch_size=4,
                max_layer=20,
                dtype="float16",
                device="cpu",
                )

        self.assertIsInstance(result, dict)
        self.assertAlmostEqual(result["absolute_error_causal_vs_base"], 0.0, places=7)
        self.assertAlmostEqual(result["absolute_error_sliced_vs_base"], 0.0, places=7)
        self.assertEqual(result["dtype"], "float16")
        self.assertEqual(mock_run_nested.call_count, 3)


if __name__ == "__main__":
    unittest.main()
