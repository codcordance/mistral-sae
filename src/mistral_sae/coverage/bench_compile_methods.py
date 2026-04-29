"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from mistral_sae.common import (Device, SupportedAttentionImplementation, SupportedCompileVariant, SupportedContextMode,
                                is_unsupported_attention_fullgraph_combo, iter_compile_specs)
from mistral_sae.config import CONFIG
from mistral_sae.coverage._common import log_table, log_workload_start
from mistral_sae.coverage._integration_harness import run_isolated_workload


def run_bench_compile_methods(
        model_id: str | None = None,
        seq_len: int | None = None,
        batch_size: int | None = None,
        max_layer: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        mimic_padding: bool = False,
        pad_prob: float = 0.5,
        pad_len: int | None = None,
        contexts: tuple[SupportedContextMode, ...] | None = None,
        attn_implementations: tuple[SupportedAttentionImplementation, ...] | None = None,
        compile_variants: tuple[SupportedCompileVariant, ...] | None = None,
        fullgraph_values: tuple[bool, ...] | None = None,
        ) -> dict:
    contexts = contexts or tuple(CONFIG.coverage.compile_contexts)
    attn_implementations = attn_implementations or tuple(CONFIG.coverage.compile_attn_implementations)
    compile_variants = compile_variants or tuple(CONFIG.coverage.compile_variants)
    fullgraph_values = fullgraph_values or tuple(CONFIG.coverage.compile_fullgraph_values)
    model_id = model_id or CONFIG.llm.model_id
    seq_len = seq_len if seq_len is not None else CONFIG.llm.seq_token_len
    batch_size = batch_size if batch_size is not None else CONFIG.llm.batch_size
    max_layer = max_layer if max_layer is not None else CONFIG.llm.sae_layer
    dtype_name = dtype or CONFIG.llm.dtype
    resolved_device = device or CONFIG.llm.device
    iters = iters if iters is not None else CONFIG.coverage.num_iters
    warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters

    log_workload_start(
            "Compile bench",
            model_id=model_id,
            dtype=dtype_name,
            seq_len=seq_len,
            batch_size=batch_size,
            max_layer=max_layer,
            device=resolved_device,
            iters=iters,
            warmup=warmup,
            )

    results: list[dict] = []
    for context_mode in contexts:
        for attn_implementation in attn_implementations:
            for compile_spec in iter_compile_specs(compile_variants, fullgraph_values):
                fullgraph = bool(compile_spec.fullgraph) if compile_spec.fullgraph is not None else False
                if is_unsupported_attention_fullgraph_combo(attn_implementation, fullgraph):
                    continue
                row = run_isolated_workload(
                        workload="compile_case",
                        kwargs={
                            "model_id"           : model_id,
                            "seq_len"            : seq_len,
                            "batch_size"         : batch_size,
                            "max_layer"          : max_layer,
                            "dtype"              : dtype_name,
                            "device"             : resolved_device,
                            "iters"              : iters,
                            "warmup"             : warmup,
                            "mimic_padding"      : mimic_padding,
                            "pad_prob"           : pad_prob,
                            "pad_len"            : pad_len,
                            "context_mode"       : context_mode,
                            "attn_implementation": attn_implementation,
                            "compile_variant"    : compile_spec.variant,
                            "fullgraph"          : fullgraph,
                            },
                        stream_child_output=True,
                        )
                results.append(row)

    log_table(
            "Compile-method benchmark table",
            columns=[
                {"key": "context", "label": "context", "width": 14},
                {"key": "attn_implementation", "label": "attn_implementation", "width": 19},
                {"key": "compile_variant", "label": "compile_variant", "width": 32},
                {"key": "fullgraph", "label": "fullgraph", "width": 9},
                {
                    "key"      : "latency_ms",
                    "label"    : "latency (ms)",
                    "width"    : 14,
                    "align"    : ">",
                    "formatter": lambda v: f"{v:.3f}" if v == v else "nan"},
                {
                    "key"      : "peak_mem_gb",
                    "label"    : "peak memory (GB)",
                    "width"    : 16,
                    "align"    : ">",
                    "formatter": lambda v: f"{v:.3f}" if v == v else "nan"},
                {"key": "status", "label": "status", "width": 6},
                ],
            rows=results,
            )

    ok_rows = [row for row in results if row["status"] == "ok"]
    return {
        "model_id"       : model_id,
        "dtype"          : dtype_name,
        "seq_len"        : seq_len,
        "batch_size"     : batch_size,
        "max_layer"      : max_layer,
        "device"         : resolved_device,
        "iters"          : iters,
        "warmup"         : warmup,
        "total_runs"     : len(results),
        "ok_runs"        : len(ok_rows),
        "error_runs"     : len(results) - len(ok_rows),
        "best_latency_ms": min((row["latency_ms"] for row in ok_rows), default=float("nan")),
        "max_peak_mem_gb": max((row["peak_mem_gb"] for row in ok_rows), default=float("nan")),
        "results"        : results,
        }
