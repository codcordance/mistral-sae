"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import CONFIG, load_toml

load_toml()

from mistral_sae.coverage import coverage_force_config_enabled, run_isolated_workload, skip_unless_cuda


class TestGenSpeedSeqBatchIntegration(unittest.TestCase):
    def test_01_integration_seq_batch_bench(self):
        skip_unless_cuda(self)
        result = run_isolated_workload(
                workload="seq_batch_bench",
                kwargs={
                    "model_id"   : "mistralai/Ministral-3-3B-Base-2512",
                    "seq_lens"   : (2048, 1024, 512, 256),
                    "batch_sizes": (4, 2, 1),
                    "max_layer"  : 20,
                    "dtype"      : "bfloat16",
                    "device"     : "cuda",
                    },
                )

        self.assertIsInstance(result, dict)
        if coverage_force_config_enabled():
            expected_total_runs = len(CONFIG.coverage.llm_seq_lens) * len(CONFIG.coverage.llm_batch_sizes)
        else:
            expected_total_runs = 12
        self.assertEqual(result["total_runs"], expected_total_runs)
        self.assertEqual(result["ok_runs"] + result["error_runs"], result["total_runs"])
        self.assertEqual(result["dtype"], "bfloat16")
        self.assertIn("best_tokens_activations_per_s", result)
        self.assertIn("results", result)
        self.assertEqual(len(result["results"]), expected_total_runs)


if __name__ == "__main__":
    unittest.main()
