"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage.bench_seq_batch import run_bench_seq_batch


class TestBenchSeqBatchUnit(unittest.TestCase):
    @patch("mistral_sae.coverage.bench_seq_batch.run_isolated_workload")
    def test_01_custom_seq_batch_grid_throughput(self, mock_run_nested):
        rows = [
            {
                "seq_len"                 : 64,
                "batch_size"              : 2,
                "latency_ms"              : 10.0,
                "tokens_activations_per_s": 12800.0,
                "peak_mem_gb"             : 0.0,
                "status"                  : "ok",
                "error"                   : None},
            {
                "seq_len"                 : 64,
                "batch_size"              : 4,
                "latency_ms"              : 10.0,
                "tokens_activations_per_s": 25600.0,
                "peak_mem_gb"             : 0.0,
                "status"                  : "ok",
                "error"                   : None},
            {
                "seq_len"                 : 128,
                "batch_size"              : 2,
                "latency_ms"              : 10.0,
                "tokens_activations_per_s": 25600.0,
                "peak_mem_gb"             : 0.0,
                "status"                  : "ok",
                "error"                   : None},
            {
                "seq_len"                 : 128,
                "batch_size"              : 4,
                "latency_ms"              : 10.0,
                "tokens_activations_per_s": 51200.0,
                "peak_mem_gb"             : 0.0,
                "status"                  : "ok",
                "error"                   : None},
            ]
        mock_run_nested.side_effect = rows

        result = run_bench_seq_batch(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                seq_lens=(64, 128),
                batch_sizes=(2, 4),
                max_layer=20,
                dtype="float16",
                device="cpu",
                iters=2,
                warmup=1,
                context_mode="inference_mode",
                attention_implementation="sdpa",
                compile_variant="inductor_default",
                fullgraph=False,
                )

        self.assertEqual(result["total_runs"], 4)
        self.assertEqual(result["ok_runs"], 4)
        self.assertEqual(mock_run_nested.call_count, 4)
        observed = {(row["seq_len"], row["batch_size"]): row["tokens_activations_per_s"] for row in result["results"]}
        self.assertAlmostEqual(observed[(64, 2)], 12800.0, places=6)
        self.assertAlmostEqual(observed[(64, 4)], 25600.0, places=6)
        self.assertAlmostEqual(observed[(128, 2)], 25600.0, places=6)
        self.assertAlmostEqual(observed[(128, 4)], 51200.0, places=6)
        self.assertAlmostEqual(result["best_tokens_activations_per_s"], 51200.0, places=6)

    @patch("mistral_sae.coverage.bench_seq_batch.run_isolated_workload")
    def test_02_default_seq_batch_grid_cardinality(self, mock_run_nested):
        mock_run_nested.side_effect = [
            {
                "seq_len"                 : 1,
                "batch_size"              : 1,
                "latency_ms"              : 10.0,
                "tokens_activations_per_s": 1.0,
                "peak_mem_gb"             : 0.0,
                "status"                  : "ok",
                "error"                   : None}
            for _ in range(30)
            ]

        result = run_bench_seq_batch(
                model_id="mistralai/Ministral-3-3B-Base-2512",
                max_layer=20,
                dtype="float16",
                device="cpu",
                iters=2,
                warmup=1,
                context_mode="inference_mode",
                attention_implementation="sdpa",
                compile_variant="inductor_default",
                fullgraph=False,
                )

        self.assertEqual(result["total_runs"], 30)
        self.assertEqual(result["ok_runs"], 30)
        self.assertEqual(mock_run_nested.call_count, 30)


if __name__ == "__main__":
    unittest.main()
