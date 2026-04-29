"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from mistral_sae.common import (Device, SupportedCompileVariant, SupportedDecoderImpl, SupportedEncoderImpl,
                                SupportedEncoderType)
from mistral_sae.config import CONFIG
from mistral_sae.coverage._common import log_table, log_workload_start
from mistral_sae.coverage._integration_harness import run_isolated_workload


def run_bench_compile_sae(
        *,
        encoder_type: SupportedEncoderType | None = None,
        encoder_implementation: SupportedEncoderImpl | None = None,
        decoder_implementation: SupportedDecoderImpl | None = None,
        d_in: int | None = None,
        d_hidden: int | None = None,
        batch_size: int | None = None,
        k: int | None = None,
        topk_aux: int | None = None,
        topk_apply_relu: bool | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        lr: float | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        compile_variants: tuple[SupportedCompileVariant, ...] | None = None,
        ) -> dict:
    resolved_encoder_type = encoder_type or CONFIG.coverage.sae_compile_encoder_type
    resolved_encoder_implementation = encoder_implementation or CONFIG.coverage.sae_compile_encoder_implementation
    resolved_decoder_implementation = decoder_implementation or CONFIG.coverage.sae_compile_decoder_implementation
    resolved_d_in = d_in if d_in is not None else CONFIG.coverage.sae_compile_d_in
    resolved_d_hidden = d_hidden if d_hidden is not None else CONFIG.coverage.sae_compile_d_hidden
    resolved_batch_size = batch_size if batch_size is not None else CONFIG.coverage.sae_compile_batch_size
    resolved_k = k if k is not None else CONFIG.coverage.sae_compile_k
    resolved_topk_aux = topk_aux if topk_aux is not None else CONFIG.coverage.sae_compile_topk_aux
    resolved_topk_apply_relu = topk_apply_relu if topk_apply_relu is not None else (
        CONFIG.coverage.sae_compile_topk_apply_relu)
    dtype_name = dtype or CONFIG.coverage.bench_dtype
    master_weights_dtype = master_weights_dtype or CONFIG.coverage.bench_master_weights_dtype
    forward_autocast_enabled = (
        CONFIG.coverage.bench_forward_autocast_enabled
        if forward_autocast_enabled is None else forward_autocast_enabled
    )
    forward_autocast_dtype = forward_autocast_dtype or CONFIG.coverage.bench_forward_autocast_dtype
    resolved_device = device or CONFIG.sae.device
    resolved_iters = iters if iters is not None else CONFIG.coverage.num_iters
    resolved_warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    resolved_lr = lr if lr is not None else CONFIG.sae.base_lr
    compile_variants = compile_variants or tuple(CONFIG.coverage.compile_variants)

    log_workload_start(
            "SAE compile bench",
            encoder_type=resolved_encoder_type,
            encoder_implementation=resolved_encoder_implementation,
            decoder_implementation=resolved_decoder_implementation,
            d_in=resolved_d_in,
            d_hidden=resolved_d_hidden,
            batch_size=resolved_batch_size,
            k=resolved_k,
            dtype=dtype_name,
            device=resolved_device,
            iters=resolved_iters,
            warmup=resolved_warmup,
            )

    results: list[dict] = []
    for compile_variant in compile_variants:
        row = run_isolated_workload(
                workload="sae_compile_case",
                kwargs={
                    "encoder_type"            : resolved_encoder_type,
                    "encoder_implementation"  : resolved_encoder_implementation,
                    "decoder_implementation"  : resolved_decoder_implementation,
                    "d_in"                    : resolved_d_in,
                    "d_hidden"                : resolved_d_hidden,
                    "batch_size"              : resolved_batch_size,
                    "k"                       : resolved_k,
                    "topk_aux"                : resolved_topk_aux,
                    "topk_apply_relu"         : resolved_topk_apply_relu,
                    "dtype"                   : dtype_name,
                    "device"                  : resolved_device,
                    "iters"                   : resolved_iters,
                    "warmup"                  : resolved_warmup,
                    "lr"                      : resolved_lr,
                    "seed"                    : seed,
                    "master_weights_dtype"    : master_weights_dtype,
                    "forward_autocast_enabled": forward_autocast_enabled,
                    "forward_autocast_dtype"  : forward_autocast_dtype,
                    "compile_variant"         : compile_variant,
                    },
                stream_child_output=True,
                )
        results.append(row)

    log_table(
            "SAE compile benchmark table",
            columns=[
                {"key": "compile_variant", "label": "compile_variant", "width": 32},
                {
                    "key"      : "latency_ms",
                    "label"    : "latency (ms)",
                    "width"    : 14,
                    "align"    : ">",
                    "formatter": lambda v: f"{v:.3f}" if v == v else "nan"},
                {
                    "key"      : "throughput_examples_per_s",
                    "label"    : "throughput (tok/s)",
                    "width"    : 18,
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
        "bench"                         : "sae_compile",
        "encoder_type"                  : resolved_encoder_type,
        "encoder_implementation"        : resolved_encoder_implementation,
        "decoder_implementation"        : resolved_decoder_implementation,
        "dtype"                         : dtype_name,
        "device"                        : resolved_device,
        "d_in"                          : resolved_d_in,
        "d_hidden"                      : resolved_d_hidden,
        "batch_size"                    : resolved_batch_size,
        "k"                             : resolved_k,
        "iters"                         : resolved_iters,
        "warmup"                        : resolved_warmup,
        "total_runs"                    : len(results),
        "ok_runs"                       : len(ok_rows),
        "error_runs"                    : len(results) - len(ok_rows),
        "best_latency_ms"               : min((row["latency_ms"] for row in ok_rows), default=float("nan")),
        "best_throughput_examples_per_s": max((row["throughput_examples_per_s"] for row in ok_rows),
                                              default=float("nan")),
        "max_peak_mem_gb"               : max((row["peak_mem_gb"] for row in ok_rows), default=float("nan")),
        "results"                       : results,
        }
