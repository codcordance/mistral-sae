"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage.bench_sae import run_bench_sae_dynamic, run_bench_sae_topk


class TestBenchSAEUnit(unittest.TestCase):
    @staticmethod
    def _mock_rows(encoder_type: str) -> list[dict[str, float | str | None]]:
        encoder_impls = ["torch", "gather"] if encoder_type == "dynamic" else ["torch", "gather", "scatter"]
        rows: list[dict[str, float | str | None]] = []
        idx = 0
        for encoder_implementation in encoder_impls:
            for decoder_implementation in ("torch", "bag", "gather"):
                rows.append(
                        {
                            "name"                     : f"sae_{encoder_type}_{encoder_implementation}_"
                                                         f"{decoder_implementation}",
                            "avg_step_latency_ms"      : 2.0 + 0.1 * idx,
                            "throughput_examples_per_s": 2000.0 - 50.0 * idx,
                            "peak_mem_gb"              : 1.0 + 0.05 * idx,
                            "last_loss"                : 1.0 + 0.01 * idx,
                            "kernel_info"              : None,
                            }
                        )
                idx += 1
        return rows

    @patch("mistral_sae.coverage.bench_sae.run_isolated_workload")
    def test_01_dynamic_sae_bench_shapes_and_summary(self, mock_run_isolated):
        mock_run_isolated.side_effect = self._mock_rows("dynamic")

        result = run_bench_sae_dynamic(
                d_in=32,
                d_hidden=64,
                batch_size=8,
                dtype="float32",
                device="cpu",
                iters=2,
                warmup=1,
                lr=5e-5,
                seed=42,
                )

        self.assertEqual(result["bench"], "sae_dynamic")
        self.assertEqual(result["encoder_type"], "dynamic")
        self.assertEqual(result["iters"], 2)
        self.assertEqual(result["warmup"], 1)
        self.assertEqual(result["variant_count"], 6)
        self.assertEqual(len(result["results"]), 6)
        self.assertEqual(mock_run_isolated.call_count, 6)
        self.assertIn("best_latency_ms", result)
        self.assertIn("best_throughput_examples_per_s", result)

    @patch("mistral_sae.coverage.bench_sae.run_isolated_workload")
    def test_02_topk_sae_bench_shapes_and_summary(self, mock_run_isolated):
        mock_run_isolated.side_effect = self._mock_rows("topk")

        result = run_bench_sae_topk(
                d_in=32,
                d_hidden=64,
                batch_size=8,
                k=8,
                dtype="float32",
                device="cpu",
                iters=2,
                warmup=1,
                lr=5e-5,
                seed=42,
                )

        self.assertEqual(result["bench"], "sae_topk")
        self.assertEqual(result["encoder_type"], "topk")
        self.assertEqual(result["k"], 8)
        self.assertEqual(result["iters"], 2)
        self.assertEqual(result["warmup"], 1)
        self.assertEqual(result["variant_count"], 9)
        self.assertEqual(len(result["results"]), 9)
        self.assertEqual(mock_run_isolated.call_count, 9)
        self.assertIn("best_latency_ms", result)
        self.assertIn("best_throughput_examples_per_s", result)


if __name__ == "__main__":
    unittest.main()
