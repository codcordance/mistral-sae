"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage import run_isolated_workload, skip_unless_cuda_and_triton


class TestSAEIntegration(unittest.TestCase):
    def test_01_integration_dynamic_sae_parity(self):
        skip_unless_cuda_and_triton(self)
        result = run_isolated_workload(
                workload="sae_dynamic_parity",
                kwargs={
                    "d_in"                    : 64,
                    "d_hidden"                : 512,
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
        self.assertEqual(result["test"], "sae_dynamic")
        self.assertEqual(result["variant_count"], 6)
        self.assertTrue(result["allclose"])

    def test_02_integration_topk_sae_parity(self):
        skip_unless_cuda_and_triton(self)
        result = run_isolated_workload(
                workload="sae_topk_parity",
                kwargs={
                    "d_in"                    : 64,
                    "d_hidden"                : 512,
                    "batch_size"              : 64,
                    "k"                       : 16,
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
        self.assertEqual(result["test"], "sae_topk")
        self.assertEqual(result["variant_count"], 9)
        self.assertTrue(result["allclose"])


if __name__ == "__main__":
    unittest.main()
