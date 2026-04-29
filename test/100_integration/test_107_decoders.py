"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage import run_isolated_workload, skip_unless_cuda


class TestDecodersIntegration(unittest.TestCase):
    def test_01_integration_dynamic_decoder_parity(self):
        skip_unless_cuda(self)
        result = run_isolated_workload(
                workload="decoder_parity_dynamic",
                kwargs={
                    "d_in"                    : 128,
                    "d_out"                   : 512,
                    "batch_size"              : 128,
                    "points_per_sample"       : 32,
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
        self.assertTrue(result["dynamic"])
        self.assertTrue(result["recon_allclose"])
        self.assertTrue(result["grad_weight_allclose"])
        self.assertTrue(result["grad_bias_allclose"])
        self.assertTrue(result["sparsity_term_allclose"])
        self.assertTrue(result["allclose"])

    def test_02_integration_topk_decoder_parity(self):
        skip_unless_cuda(self)
        result = run_isolated_workload(
                workload="decoder_parity",
                kwargs={
                    "d_in"                    : 128,
                    "d_out"                   : 512,
                    "batch_size"              : 128,
                    "points_per_sample"       : 32,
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
        self.assertFalse(result["dynamic"])
        self.assertTrue(result["recon_allclose"])
        self.assertTrue(result["grad_weight_allclose"])
        self.assertTrue(result["grad_bias_allclose"])
        self.assertTrue(result["sparsity_term_allclose"])
        self.assertTrue(result["allclose"])


if __name__ == "__main__":
    unittest.main()
