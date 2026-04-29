"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage.bench_encoders import run_bench_dynamic_encoder, run_bench_topk_encoder


class TestBenchEncodersUnit(unittest.TestCase):
    @patch("mistral_sae.coverage.bench_encoders.run_isolated_workload")
    def test_01_dynamic_encoder_bench_shapes_and_summary(self, mock_run_nested):
        mock_run_nested.side_effect = [
            {
                "name"                     : "dynamic_gather",
                "avg_step_latency_ms"      : 2.0,
                "throughput_examples_per_s": 2000.0,
                "peak_mem_gb"              : 1.0,
                "last_loss"                : 3.0,
                "kernel_info"              : "cfg"},
            {
                "name"                     : "dynamic_torch",
                "avg_step_latency_ms"      : 3.0,
                "throughput_examples_per_s": 1333.333,
                "peak_mem_gb"              : 1.1,
                "last_loss"                : 3.1,
                "kernel_info"              : None},
            ]

        result = run_bench_dynamic_encoder(d_in=8, d_out=16, batch_size=4, dtype="float32", device="cpu", iters=2,
                                           warmup=1)

        self.assertEqual(result["bench"], "dynamic")
        self.assertEqual(result["iters"], 2)
        self.assertEqual(result["warmup"], 1)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(mock_run_nested.call_count, 2)
        self.assertAlmostEqual(result["best_latency_ms"], 2.0, places=7)
        self.assertAlmostEqual(result["best_throughput_examples_per_s"], 2000.0, places=7)
        self.assertAlmostEqual(result["weight_l1_diff_dynamic_vs_torch"], 0.0, places=7)
        self.assertAlmostEqual(result["bias_l1_diff_dynamic_vs_torch"], 0.0, places=7)

    @patch("mistral_sae.coverage.bench_encoders.run_isolated_workload")
    def test_02_topk_encoder_bench_shapes_and_summary(self, mock_run_nested):
        mock_run_nested.side_effect = [
            {
                "name"                     : "topk_gather",
                "avg_step_latency_ms"      : 2.5,
                "throughput_examples_per_s": 1600.0,
                "peak_mem_gb"              : 1.2,
                "last_loss"                : 2.0,
                "kernel_info"              : "cfg_g"},
            {
                "name"                     : "topk_scatter",
                "avg_step_latency_ms"      : 2.8,
                "throughput_examples_per_s": 1428.571,
                "peak_mem_gb"              : 1.3,
                "last_loss"                : 2.1,
                "kernel_info"              : "cfg_s"},
            {
                "name"                     : "topk_torch",
                "avg_step_latency_ms"      : 3.2,
                "throughput_examples_per_s": 1250.0,
                "peak_mem_gb"              : 1.1,
                "last_loss"                : 1.9,
                "kernel_info"              : None},
            ]

        result = run_bench_topk_encoder(d_in=8, d_out=16, k=4, batch_size=4, dtype="float32", device="cpu", iters=2,
                                        warmup=1)

        self.assertEqual(result["bench"], "topk")
        self.assertEqual(result["k"], 4)
        self.assertEqual(result["iters"], 2)
        self.assertEqual(result["warmup"], 1)
        self.assertEqual(len(result["results"]), 3)
        self.assertEqual(mock_run_nested.call_count, 3)
        self.assertAlmostEqual(result["best_latency_ms"], 2.5, places=7)
        self.assertAlmostEqual(result["best_throughput_examples_per_s"], 1600.0, places=7)
        self.assertAlmostEqual(result["weight_l1_diff_gather_vs_torch"], 0.0, places=7)
        self.assertAlmostEqual(result["weight_l1_diff_scatter_vs_torch"], 0.0, places=7)
        self.assertAlmostEqual(result["bias_l1_diff_gather_vs_torch"], 0.0, places=7)
        self.assertAlmostEqual(result["bias_l1_diff_scatter_vs_torch"], 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
