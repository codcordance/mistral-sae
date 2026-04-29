"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

import torch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage._scenario_artifacts import save_artifact
from mistral_sae.coverage.test_decoders import run_test_decoder, run_test_decoder_dynamic


class TestDecodersUnit(unittest.TestCase):
    def _mock_parity_side_effect(
            self,
            recon: torch.Tensor,
            grad_weight: torch.Tensor,
            grad_bias: torch.Tensor,
            sparsity: torch.Tensor,
            ):
        return [
            {
                "latency_ms"   : 1.0,
                "peak_mem_gb"  : 0.0,
                "artifact_path": save_artifact(
                        {
                            "recon"        : recon,
                            "grad_weight"  : grad_weight,
                            "grad_bias"    : grad_bias,
                            "sparsity_term": sparsity,
                            }
                        ),
                },
            {
                "latency_ms"   : 0.9,
                "peak_mem_gb"  : 0.0,
                "artifact_path": save_artifact(
                        {
                            "recon"        : recon.clone(),
                            "grad_weight"  : grad_weight.clone(),
                            "grad_bias"    : grad_bias.clone(),
                            "sparsity_term": sparsity.clone(),
                            }
                        ),
                },
            {
                "latency_ms"   : 1.1,
                "peak_mem_gb"  : 0.0,
                "artifact_path": save_artifact(
                        {
                            "recon"        : recon.clone(),
                            "grad_weight"  : grad_weight.clone(),
                            "grad_bias"    : grad_bias.clone(),
                            "sparsity_term": sparsity.clone(),
                            }
                        ),
                },
            ]

    @patch("mistral_sae.coverage.test_decoders.run_isolated_workload")
    def test_01_dynamic_decoder_parity_logic_on_cpu(self, mock_run_isolated):
        recon = torch.ones(16, 32)
        grad_weight = torch.ones(32, 64)
        grad_bias = torch.ones(32)
        sparsity = torch.tensor(0.5)

        mock_run_isolated.side_effect = self._mock_parity_side_effect(recon, grad_weight, grad_bias, sparsity)

        result = run_test_decoder_dynamic(
                d_in=64,
                d_out=32,
                batch_size=16,
                points_per_sample=8,
                dtype="float32",
                device="cpu",
                max_abs_gate=1e-3,
                mean_abs_gate=1e-5,
                seed=42,
                )

        self.assertEqual(result["device"], "cpu")
        self.assertTrue(result["dynamic"])
        self.assertTrue(result["recon_allclose"])
        self.assertTrue(result["grad_weight_allclose"])
        self.assertTrue(result["grad_bias_allclose"])
        self.assertTrue(result["sparsity_term_allclose"])
        self.assertTrue(result["allclose"])

    @patch("mistral_sae.coverage.test_decoders.run_isolated_workload")
    def test_02_topk_decoder_parity_logic_on_cpu(self, mock_run_isolated):
        recon = torch.ones(16, 32)
        grad_weight = torch.ones(32, 64)
        grad_bias = torch.ones(32)
        sparsity = torch.tensor(0.5)

        mock_run_isolated.side_effect = self._mock_parity_side_effect(recon, grad_weight, grad_bias, sparsity)

        result = run_test_decoder(
                d_in=64,
                d_out=32,
                batch_size=16,
                points_per_sample=8,
                dtype="float32",
                device="cpu",
                max_abs_gate=1e-3,
                mean_abs_gate=1e-5,
                seed=42,
                )

        self.assertEqual(result["device"], "cpu")
        self.assertFalse(result["dynamic"])
        self.assertTrue(result["recon_allclose"])
        self.assertTrue(result["grad_weight_allclose"])
        self.assertTrue(result["grad_bias_allclose"])
        self.assertTrue(result["sparsity_term_allclose"])
        self.assertTrue(result["allclose"])


if __name__ == "__main__":
    unittest.main()
