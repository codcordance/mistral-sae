"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

import torch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage._scenario_artifacts import save_artifact
from mistral_sae.coverage.test_causal_model import run_test_causal_model


class TestCausalModelUnit(unittest.TestCase):
    @patch("mistral_sae.coverage.test_causal_model.run_isolated_workload")
    @patch("mistral_sae.coverage.test_causal_model.generate_lm_batch")
    def test_01_returns_zero_error_with_identical_generated_tokens(self, mock_generate_lm_batch, mock_run_nested):
        base = torch.tensor([[10], [12]], dtype=torch.long)
        causal = base.clone()
        mock_generate_lm_batch.return_value = (
            torch.ones((2, 4), dtype=torch.long),
            torch.ones((2, 4), dtype=torch.long),
            )
        mock_run_nested.side_effect = [
            {"latency_ms": 1.5, "peak_mem_gb": 1.50, "artifact_path": save_artifact(base)},
            {"latency_ms": 1.2, "peak_mem_gb": 1.23, "artifact_path": save_artifact(causal)},
            ]

        result = run_test_causal_model(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                seq_len=4,
                batch_size=2,
                max_new_tokens=1,
                dtype="float16",
                device="cpu",
                )

        self.assertIsInstance(result, dict)
        self.assertAlmostEqual(result["absolute_error_causal_vs_base"], 0.0, places=7)
        self.assertEqual(result["dtype"], "float16")
        self.assertEqual(mock_run_nested.call_count, 2)


if __name__ == "__main__":
    unittest.main()
