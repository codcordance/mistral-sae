"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import CONFIG, load_toml

load_toml()

from mistral_sae.coverage import coverage_force_config_enabled, run_isolated_workload, skip_unless_cuda


class TestBenchDecodersIntegration(unittest.TestCase):
    @staticmethod
    def _expected_iters(default: int) -> int:
        return CONFIG.coverage.num_iters if coverage_force_config_enabled() else default

    @staticmethod
    def _expected_warmup(default: int) -> int:
        return CONFIG.coverage.num_warmup_iters if coverage_force_config_enabled() else default

    def test_01_integration_dynamic_decoder_bench(self):
        skip_unless_cuda(self)
        result = run_isolated_workload(
                workload="decoder_bench_dynamic",
                kwargs={
                    "d_in"             : 65536,
                    "d_out"            : 1024,
                    "batch_size"       : 4096,
                    "points_per_sample": 64,
                    "dtype"            : "bfloat16",
                    "device"           : "cuda",
                    "iters"            : 100,
                    "warmup"           : 10,
                    },
                )

        self.assertIsInstance(result, dict)
        self.assertEqual(result["bench"], "decoder_dynamic")
        self.assertEqual(result["dtype"], "bfloat16")
        self.assertEqual(result["device"], "cuda")
        self.assertEqual(result["iters"], self._expected_iters(100))
        self.assertEqual(result["warmup"], self._expected_warmup(10))
        self.assertEqual(len(result["results"]), 3)
        self.assertIn("best_latency_ms", result)
        self.assertIn("best_throughput_examples_per_s", result)

    def test_02_integration_topk_decoder_bench(self):
        skip_unless_cuda(self)
        result = run_isolated_workload(
                workload="decoder_bench",
                kwargs={
                    "d_in"             : 65536,
                    "d_out"            : 1024,
                    "batch_size"       : 4096,
                    "points_per_sample": 64,
                    "dtype"            : "bfloat16",
                    "device"           : "cuda",
                    "iters"            : 100,
                    "warmup"           : 10,
                    },
                )

        self.assertIsInstance(result, dict)
        self.assertEqual(result["bench"], "decoder")
        self.assertEqual(result["dtype"], "bfloat16")
        self.assertEqual(result["device"], "cuda")
        self.assertEqual(result["iters"], self._expected_iters(100))
        self.assertEqual(result["warmup"], self._expected_warmup(10))
        self.assertEqual(len(result["results"]), 3)
        self.assertIn("best_latency_ms", result)
        self.assertIn("best_throughput_examples_per_s", result)


if __name__ == "__main__":
    unittest.main()
