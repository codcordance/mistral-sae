"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

import torch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage._scenario_artifacts import save_artifact
from mistral_sae.coverage.test_encoders import run_test_dynamic_encoder, run_test_topk_encoder


class TestEncodersUnit(unittest.TestCase):
    @patch("mistral_sae.coverage.test_encoders.run_isolated_workload")
    def test_01_dynamic_encoder_logic_on_cpu(self, mock_run_nested):
        torch_output = torch.ones(16, 128)
        grad_weight = torch.ones(128, 32)
        grad_bias = torch.ones(128)
        mock_run_nested.side_effect = [
            {
                "latency_ms"   : 1.0,
                "peak_mem_gb"  : 0.0,
                "artifact_path": save_artifact(
                        {"torch": torch_output, "grad_weight": grad_weight, "grad_bias": grad_bias})},
            {
                "latency_ms"   : 0.8,
                "peak_mem_gb"  : 0.0,
                "artifact_path": save_artifact({
                                                   "torch"      : torch_output.clone(),
                                                   "grad_weight": grad_weight.clone(),
                                                   "grad_bias"  : grad_bias.clone()})},
            ]

        result = run_test_dynamic_encoder(
                d_in=32,
                d_out=128,
                batch_size=16,
                dtype="float32",
                device="cpu",
                max_abs_gate=1e-3,
                mean_abs_gate=1e-5,
                seed=42,
                )

        self.assertEqual(result["device"], "cpu")
        self.assertTrue(result["forward_allclose"])
        self.assertTrue(result["grad_weight_allclose"])
        self.assertTrue(result["grad_bias_allclose"])
        self.assertTrue(result["allclose"])

    @patch("mistral_sae.coverage.test_encoders.run_isolated_workload")
    def test_02_topk_encoder_logic_on_cpu(self, mock_run_nested):
        torch_output = torch.ones(16, 128)
        grad_weight = torch.ones(128, 32)
        grad_bias = torch.ones(128)
        payload = {"torch": torch_output, "grad_weight": grad_weight, "grad_bias": grad_bias}
        mock_run_nested.side_effect = [
            {"latency_ms": 1.0, "peak_mem_gb": 0.0, "artifact_path": save_artifact(payload)},
            {
                "latency_ms"   : 1.1,
                "peak_mem_gb"  : 0.0,
                "artifact_path": save_artifact({
                                                   "torch"      : torch_output.clone(),
                                                   "grad_weight": grad_weight.clone(),
                                                   "grad_bias"  : grad_bias.clone()})},
            {
                "latency_ms"   : 0.8,
                "peak_mem_gb"  : 0.0,
                "artifact_path": save_artifact({
                                                   "torch"      : torch_output.clone(),
                                                   "grad_weight": grad_weight.clone(),
                                                   "grad_bias"  : grad_bias.clone()})},
            ]

        result = run_test_topk_encoder(
                d_in=32,
                d_out=128,
                k=8,
                batch_size=16,
                dtype="float32",
                device="cpu",
                max_abs_gate=1e-3,
                mean_abs_gate=1e-5,
                seed=42,
                )

        self.assertEqual(result["device"], "cpu")
        self.assertTrue(result["forward_allclose_gather_vs_torch"])
        self.assertTrue(result["forward_allclose_scatter_vs_torch"])
        self.assertTrue(result["grad_weight_allclose_gather_vs_torch"])
        self.assertTrue(result["grad_weight_allclose_scatter_vs_torch"])
        self.assertTrue(result["grad_bias_allclose_gather_vs_torch"])
        self.assertTrue(result["grad_bias_allclose_scatter_vs_torch"])
        self.assertTrue(result["allclose"])


if __name__ == "__main__":
    unittest.main()
