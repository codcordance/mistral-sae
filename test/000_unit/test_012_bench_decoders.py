"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage.bench_decoders import run_bench_decoder, run_bench_decoder_dynamic


class TestBenchDecodersUnit(unittest.TestCase):
    def _mock_bench_side_effect(self):
        return [
            {
                "name"                     : "decoder/torch",
                "avg_step_latency_ms"      : 2.0,
                "throughput_examples_per_s": 2000.0,
                "peak_mem_gb"              : 1.0,
                "last_loss"                : 3.0,
                "kernel_info"              : None,
                },
            {
                "name"                     : "decoder/bag",
                "avg_step_latency_ms"      : 2.2,
                "throughput_examples_per_s": 1818.1818,
                "peak_mem_gb"              : 1.1,
                "last_loss"                : 3.1,
                "kernel_info"              : None,
                },
            {
                "name"                     : "decoder/gather",
                "avg_step_latency_ms"      : 2.4,
                "throughput_examples_per_s": 1666.6667,
                "peak_mem_gb"              : 1.2,
                "last_loss"                : 3.2,
                "kernel_info"              : None,
                },
            ]

    @patch("mistral_sae.coverage.bench_decoders.run_isolated_workload")
    def test_01_dynamic_decoder_bench_shapes_and_summary(self, mock_run_isolated):
        mock_run_isolated.side_effect = self._mock_bench_side_effect()

        result = run_bench_decoder_dynamic(
                d_in=8,
                d_out=16,
                batch_size=4,
                points_per_sample=2,
                dtype="float32",
                device="cpu",
                iters=2,
                warmup=1,
                lr=5e-5,
                seed=42,
                )

        self.assertEqual(result["bench"], "decoder_dynamic")
        self.assertEqual(result["iters"], 2)
        self.assertEqual(result["warmup"], 1)
        self.assertEqual(len(result["results"]), 3)
        self.assertEqual(mock_run_isolated.call_count, 3)
        self.assertAlmostEqual(result["best_latency_ms"], 2.0, places=7)
        self.assertAlmostEqual(result["best_throughput_examples_per_s"], 2000.0, places=7)

    @patch("mistral_sae.coverage.bench_decoders.run_isolated_workload")
    def test_02_topk_decoder_bench_shapes_and_summary(self, mock_run_isolated):
        mock_run_isolated.side_effect = self._mock_bench_side_effect()

        result = run_bench_decoder(
                d_in=8,
                d_out=16,
                batch_size=4,
                points_per_sample=2,
                dtype="float32",
                device="cpu",
                iters=2,
                warmup=1,
                lr=5e-5,
                seed=42,
                )

        self.assertEqual(result["bench"], "decoder")
        self.assertEqual(result["iters"], 2)
        self.assertEqual(result["warmup"], 1)
        self.assertEqual(len(result["results"]), 3)
        self.assertEqual(mock_run_isolated.call_count, 3)
        self.assertAlmostEqual(result["best_latency_ms"], 2.0, places=7)
        self.assertAlmostEqual(result["best_throughput_examples_per_s"], 2000.0, places=7)


if __name__ == "__main__":
    unittest.main()
