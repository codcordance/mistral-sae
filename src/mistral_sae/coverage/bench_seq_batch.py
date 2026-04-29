"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from mistral_sae.common import (Device, SupportedAttentionImplementation, SupportedCompileVariant, SupportedContextMode,
                                is_unsupported_attention_fullgraph_combo)
from mistral_sae.config import CONFIG
from mistral_sae.coverage._common import log_table, log_workload_start
from mistral_sae.coverage._integration_harness import run_isolated_workload


def run_bench_seq_batch(
        model_id: str | None = None,
        seq_lens: tuple[int, ...] | None = None,
        batch_sizes: tuple[int, ...] | None = None,
        max_layer: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        mimic_padding: bool = False,
        pad_prob: float = 0.5,
        pad_len: int | None = None,
        context_mode: SupportedContextMode | None = None,
        attention_implementation: SupportedAttentionImplementation | None = None,
        compile_variant: SupportedCompileVariant | None = None,
        fullgraph: bool | None = None,
        ) -> dict:
    model_id = model_id or CONFIG.llm.model_id
    seq_lens = seq_lens or tuple(CONFIG.coverage.llm_seq_lens)
    batch_sizes = batch_sizes or tuple(CONFIG.coverage.llm_batch_sizes)
    max_layer = max_layer if max_layer is not None else CONFIG.llm.sae_layer
    dtype_name = dtype or CONFIG.llm.dtype
    resolved_device = device or CONFIG.llm.device
    iters = iters if iters is not None else CONFIG.coverage.num_iters
    warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    context_mode = context_mode or CONFIG.llm.context_mode
    attention_implementation = attention_implementation or CONFIG.llm.attention_implementation
    compile_variant = compile_variant or CONFIG.compilation.llm_compile_variant
    fullgraph = CONFIG.compilation.llm_fullgraph if fullgraph is None else fullgraph

    if is_unsupported_attention_fullgraph_combo(attention_implementation, fullgraph):
        raise ValueError("flash_attention_2 is not compatible with fullgraph=True")

    log_workload_start(
            "Seq/batch bench",
            model_id=model_id,
            dtype=dtype_name,
            max_layer=max_layer,
            device=resolved_device,
            context=context_mode,
            attn_implementation=attention_implementation,
            compile_variant=compile_variant,
            fullgraph=fullgraph,
            iters=iters,
            warmup=warmup,
            seq_lens=seq_lens,
            batch_sizes=batch_sizes,
            )

    results: list[dict] = []
    for seq_len in seq_lens:
        for batch_size in batch_sizes:
            row = run_isolated_workload(
                    workload="seq_batch_case",
                    kwargs={
                        "model_id"                : model_id,
                        "seq_len"                 : seq_len,
                        "batch_size"              : batch_size,
                        "max_layer"               : max_layer,
                        "dtype"                   : dtype_name,
                        "device"                  : resolved_device,
                        "iters"                   : iters,
                        "warmup"                  : warmup,
                        "mimic_padding"           : mimic_padding,
                        "pad_prob"                : pad_prob,
                        "pad_len"                 : pad_len,
                        "context_mode"            : context_mode,
                        "attention_implementation": attention_implementation,
                        "compile_variant"         : compile_variant,
                        "fullgraph"               : fullgraph,
                        },
                    stream_child_output=True,
                    )
            results.append(row)

    log_table(
            "Seq/batch benchmark table",
            columns=[
                {"key": "seq_len", "label": "seq len", "width": 8, "align": ">"},
                {"key": "batch_size", "label": "batch size", "width": 10, "align": ">"},
                {
                    "key"      : "latency_ms",
                    "label"    : "latency (ms)",
                    "width"    : 14,
                    "align"    : ">",
                    "formatter": lambda v: f"{v:.3f}" if v == v else "nan"},
                {
                    "key"      : "tokens_activations_per_s",
                    "label"    : "throughput (act/s)",
                    "width"    : 20,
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
        "model_id"                     : model_id,
        "dtype"                        : dtype_name,
        "max_layer"                    : max_layer,
        "device"                       : resolved_device,
        "iters"                        : iters,
        "warmup"                       : warmup,
        "context_mode"                 : context_mode,
        "attention_implementation"     : attention_implementation,
        "compile_variant"              : compile_variant,
        "fullgraph"                    : fullgraph,
        "total_runs"                   : len(results),
        "ok_runs"                      : len(ok_rows),
        "error_runs"                   : len(results) - len(ok_rows),
        "best_tokens_activations_per_s": max((row["tokens_activations_per_s"] for row in ok_rows),
                                             default=float("nan")),
        "max_peak_mem_gb"              : max((row["peak_mem_gb"] for row in ok_rows), default=float("nan")),
        "results"                      : results,
        }
