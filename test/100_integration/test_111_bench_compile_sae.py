"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import CONFIG, load_toml

load_toml()

from mistral_sae.coverage import coverage_force_config_enabled, run_isolated_workload, skip_unless_cuda


class TestBenchCompileSAEIntegration(unittest.TestCase):
    def test_01_integration_compile_sae_bench(self):
        skip_unless_cuda(self)
        result = run_isolated_workload(
                workload="sae_compile_bench",
                kwargs={
                    "encoder_type"          : "dynamic",
                    "encoder_implementation": "gather",
                    "decoder_implementation": "gather",
                    "d_in"                  : 1024,
                    "d_hidden"              : 65536,
                    "batch_size"            : 4096,
                    "k"                     : 64,
                    "dtype"                 : "bfloat16",
                    "device"                : "cuda",
                    "iters"                 : 100,
                    "warmup"                : 10,
                    },
                )

        self.assertIsInstance(result, dict)
        self.assertEqual(result["bench"], "sae_compile")
        self.assertEqual(result["encoder_type"], "dynamic")
        self.assertEqual(result["encoder_implementation"], "gather")
        self.assertEqual(result["decoder_implementation"], "gather")
        self.assertEqual(result["dtype"], "bfloat16")
        self.assertEqual(result["device"], "cuda")
        expected_total_runs = len(CONFIG.coverage.compile_variants) if coverage_force_config_enabled() else 5
        self.assertEqual(result["total_runs"], expected_total_runs)
        self.assertEqual(result["ok_runs"] + result["error_runs"], result["total_runs"])
        self.assertIn("best_latency_ms", result)
        self.assertIn("results", result)
        self.assertEqual(len(result["results"]), expected_total_runs)


if __name__ == "__main__":
    unittest.main()
