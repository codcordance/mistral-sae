"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage import run_isolated_workload, skip_unless_cuda_and_triton


class TestEncodersIntegration(unittest.TestCase):
    def test_01_integration_dynamic_encoder_parity(self):
        skip_unless_cuda_and_triton(self)
        result = run_isolated_workload(
                workload="dynamic_parity",
                kwargs={
                    "d_in"                    : 64,
                    "d_out"                   : 512,
                    "batch_size"              : 64,
                    "dtype"                   : "float32",
                    "device"                  : "cuda",
                    "max_abs_gate"            : 1e-3,
                    "mean_abs_gate"           : 1e-5,
                    "seed"                    : 42,
                    "master_weights_dtype"    : "float32",
                    "forward_autocast_enabled": False,
                    "forward_autocast_dtype"  : "bfloat16",
                    },
                )

        self.assertIsInstance(result, dict)
        self.assertTrue(result["forward_allclose"])
        self.assertTrue(result["grad_weight_allclose"])
        self.assertTrue(result["grad_bias_allclose"])
        self.assertTrue(result["allclose"])

    def test_02_integration_topk_encoder_parity(self):
        skip_unless_cuda_and_triton(self)
        result = run_isolated_workload(
                workload="topk_parity",
                kwargs={
                    "d_in"                    : 64,
                    "d_out"                   : 512,
                    "k"                       : 16,
                    "batch_size"              : 64,
                    "dtype"                   : "float32",
                    "device"                  : "cuda",
                    "max_abs_gate"            : 1e-3,
                    "mean_abs_gate"           : 1e-5,
                    "seed"                    : 42,
                    "master_weights_dtype"    : "float32",
                    "forward_autocast_enabled": False,
                    "forward_autocast_dtype"  : "bfloat16",
                    },
                )

        self.assertIsInstance(result, dict)
        self.assertTrue(result["forward_allclose_gather_vs_torch"])
        self.assertTrue(result["forward_allclose_scatter_vs_torch"])
        self.assertTrue(result["grad_weight_allclose_gather_vs_torch"])
        self.assertTrue(result["grad_weight_allclose_scatter_vs_torch"])
        self.assertTrue(result["grad_bias_allclose_gather_vs_torch"])
        self.assertTrue(result["grad_bias_allclose_scatter_vs_torch"])
        self.assertTrue(result["allclose"])


if __name__ == "__main__":
    unittest.main()
