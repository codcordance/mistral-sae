"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

from mistral_sae.config import CONFIG, load_toml

load_toml()

from mistral_sae.coverage.bench_compile_sae import run_bench_compile_sae


class TestBenchCompileSAEUnit(unittest.TestCase):
    @patch("mistral_sae.coverage.bench_compile_sae.run_isolated_workload")
    def test_01_runs_expected_compile_matrix_and_call_counts(self, mock_run_isolated):
        mock_run_isolated.side_effect = [
            {
                "compile_variant"          : "none",
                "latency_ms"               : 12.34,
                "throughput_examples_per_s": 100.0,
                "peak_mem_gb"              : 0.5,
                "status"                   : "ok",
                "error"                    : None,
                }
            for _ in range(5)
            ]

        result = run_bench_compile_sae(
                d_in=64,
                d_hidden=256,
                batch_size=32,
                k=16,
                dtype="float32",
                device="cpu",
                iters=2,
                warmup=1,
                lr=5e-5,
                seed=42,
                )

        self.assertIsInstance(result, dict)
        self.assertEqual(result["bench"], "sae_compile")
        self.assertEqual(result["encoder_type"], CONFIG.sae.encoder_type)
        self.assertEqual(result["encoder_implementation"], CONFIG.sae.encoder_implementation)
        self.assertEqual(result["decoder_implementation"], CONFIG.sae.decoder_implementation)
        self.assertEqual(result["total_runs"], 5)
        self.assertEqual(result["ok_runs"], 5)
        self.assertEqual(result["error_runs"], 0)
        self.assertEqual(len(result["results"]), 5)
        self.assertEqual(mock_run_isolated.call_count, 5)
        self.assertEqual(result["best_latency_ms"], 12.34)
        self.assertEqual(result["dtype"], "float32")


if __name__ == "__main__":
    unittest.main()
