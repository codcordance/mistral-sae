"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

import torch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage._scenario_artifacts import save_artifact
from mistral_sae.coverage.test_sae import run_test_sae_dynamic, run_test_sae_topk


class TestSAEUnit(unittest.TestCase):
    @staticmethod
    def _parity_payload() -> dict[str, torch.Tensor]:
        return {
            "encoder_torch"      : torch.ones(8, 64),
            "recon"              : torch.ones(8, 32),
            "sparsity_term"      : torch.tensor(0.5),
            "grad_encoder_weight": torch.ones(64, 32),
            "grad_decoder_weight": torch.ones(64, 32),
            "grad_encoder_bias"  : torch.ones(64),
            "grad_decoder_bias"  : torch.ones(32),
            }

    def _mock_parity_side_effect(self, count: int):
        payload = self._parity_payload()
        side_effect = []
        for idx in range(count):
            side_effect.append(
                    {
                        "latency_ms"   : 1.0 + 0.1 * idx,
                        "peak_mem_gb"  : 0.01 * idx,
                        "artifact_path": save_artifact(
                                {
                                    "encoder_torch"      : payload["encoder_torch"].clone(),
                                    "recon"              : payload["recon"].clone(),
                                    "sparsity_term"      : payload["sparsity_term"].clone(),
                                    "grad_encoder_weight": payload["grad_encoder_weight"].clone(),
                                    "grad_decoder_weight": payload["grad_decoder_weight"].clone(),
                                    "grad_encoder_bias"  : payload["grad_encoder_bias"].clone(),
                                    "grad_decoder_bias"  : payload["grad_decoder_bias"].clone(),
                                    }
                                ),
                        }
                    )
        return side_effect

    @patch("mistral_sae.coverage.test_sae.run_isolated_workload")
    def test_01_dynamic_sae_parity_logic_on_cpu(self, mock_run_isolated):
        mock_run_isolated.side_effect = self._mock_parity_side_effect(count=6)

        result = run_test_sae_dynamic(
                d_in=32,
                d_hidden=64,
                batch_size=8,
                dtype="float32",
                device="cpu",
                max_abs_gate=1e-3,
                mean_abs_gate=1e-5,
                seed=42,
                )

        self.assertEqual(result["encoder_type"], "dynamic")
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["variant_count"], 6)
        self.assertTrue(result["allclose"])
        self.assertEqual(mock_run_isolated.call_count, 6)

    @patch("mistral_sae.coverage.test_sae.run_isolated_workload")
    def test_02_topk_sae_parity_logic_on_cpu(self, mock_run_isolated):
        mock_run_isolated.side_effect = self._mock_parity_side_effect(count=9)

        result = run_test_sae_topk(
                d_in=32,
                d_hidden=64,
                batch_size=8,
                k=8,
                dtype="float32",
                device="cpu",
                max_abs_gate=1e-3,
                mean_abs_gate=1e-5,
                seed=42,
                )

        self.assertEqual(result["encoder_type"], "topk")
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["variant_count"], 9)
        self.assertTrue(result["allclose"])
        self.assertEqual(mock_run_isolated.call_count, 9)


if __name__ == "__main__":
    unittest.main()
