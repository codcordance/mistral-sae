"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.common import is_unsupported_attention_fullgraph_combo, iter_compile_specs
from mistral_sae.config import CONFIG
from mistral_sae.coverage import coverage_force_config_enabled, run_isolated_workload, skip_unless_cuda


class TestGenSpeedCompileIntegration(unittest.TestCase):
    def test_01_integration_compile_bench(self):
        skip_unless_cuda(self)
        result = run_isolated_workload(
                workload="compile_bench",
                kwargs={
                    "model_id"  : "mistralai/Ministral-3-3B-Base-2512",
                    "seq_len"   : 2048,
                    "batch_size": 4,
                    "max_layer" : 20,
                    "dtype"     : "bfloat16",
                    "device"    : "cuda",
                    },
                )

        if coverage_force_config_enabled():
            contexts = tuple(CONFIG.coverage.compile_contexts)
            attn_implementations = tuple(CONFIG.coverage.compile_attn_implementations)
            compile_variants = tuple(CONFIG.coverage.compile_variants)
            fullgraph_values = tuple(CONFIG.coverage.compile_fullgraph_values)
        else:
            contexts = ("no_grad", "inference_mode")
            attn_implementations = ("sdpa", "flash_attention_2")
            compile_variants = (
                "none",
                "inductor_default",
                "inductor_reduce_overhead",
                "inductor_max_autotune",
                "inductor_max_autotune_cudagraphs",
                )
            fullgraph_values = (False, True)

        expected_total_runs = 0
        for _context in contexts:
            for attn_implementation in attn_implementations:
                for compile_spec in iter_compile_specs(compile_variants, fullgraph_values):
                    fullgraph = bool(compile_spec.fullgraph) if compile_spec.fullgraph is not None else False
                    if is_unsupported_attention_fullgraph_combo(attn_implementation, fullgraph):
                        continue
                    expected_total_runs += 1

        self.assertIsInstance(result, dict)
        self.assertEqual(result["total_runs"], expected_total_runs)
        self.assertEqual(result["ok_runs"] + result["error_runs"], result["total_runs"])
        self.assertEqual(result["dtype"], "bfloat16")
        self.assertIn("best_latency_ms", result)
        self.assertIn("results", result)
        self.assertEqual(len(result["results"]), expected_total_runs)


if __name__ == "__main__":
    unittest.main()
