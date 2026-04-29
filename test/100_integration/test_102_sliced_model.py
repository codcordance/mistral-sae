"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage import run_isolated_workload, skip_unless_cuda


class TestSlicedModelIntegration(unittest.TestCase):
    def test_01_integration_sliced_model(self):
        skip_unless_cuda(self)
        result = run_isolated_workload(
                workload="sliced_test",
                kwargs={
                    "model_id"  : "mistralai/Ministral-3-3B-Base-2512",
                    "seq_len"   : 2048,
                    "batch_size": 4,
                    "max_layer" : 20,
                    "dtype"     : "bfloat16",
                    "device"    : "cuda",
                    },
                )

        self.assertIsInstance(result, dict)
        self.assertIn("absolute_error_causal_vs_base", result)
        self.assertIn("absolute_error_sliced_vs_base", result)
        self.assertEqual(result["dtype"], "bfloat16")
        self.assertEqual(result["absolute_error_causal_vs_base"], 0.0)
        self.assertEqual(result["absolute_error_sliced_vs_base"], 0.0)


if __name__ == "__main__":
    unittest.main()
