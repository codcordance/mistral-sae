"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage.bench_compile_methods import run_bench_compile_methods


class TestBenchCompileMethodsUnit(unittest.TestCase):
    @patch("mistral_sae.coverage.bench_compile_methods.run_isolated_workload")
    def test_01_runs_expected_compile_matrix_and_call_counts(self, mock_run_nested):
        mock_run_nested.side_effect = [
            {
                "context"                 : "no_grad",
                "attn_implementation"     : "sdpa",
                "compile_variant"         : "none",
                "fullgraph"               : False,
                "seq_len"                 : 64,
                "batch_size"              : 2,
                "latency_ms"              : 12.34,
                "tokens_activations_per_s": 100.0,
                "peak_mem_gb"             : 0.0,
                "status"                  : "ok",
                "error"                   : None,
                }
            for _ in range(28)
            ]

        result = run_bench_compile_methods(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                seq_len=64,
                batch_size=2,
                max_layer=20,
                dtype="float16",
                device="cpu",
                iters=2,
                warmup=1,
                )

        self.assertIsInstance(result, dict)
        self.assertEqual(result["total_runs"], 28)
        self.assertEqual(result["ok_runs"], 28)
        self.assertEqual(result["error_runs"], 0)
        self.assertEqual(len(result["results"]), 28)
        self.assertEqual(mock_run_nested.call_count, 28)
        self.assertEqual(result["best_latency_ms"], 12.34)
        self.assertEqual(result["dtype"], "float16")


if __name__ == "__main__":
    unittest.main()
