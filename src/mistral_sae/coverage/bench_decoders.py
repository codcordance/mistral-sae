"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from typing_extensions import Any

from mistral_sae.common import Device
from mistral_sae.config import CONFIG
from mistral_sae.coverage._common import log_table, log_workload_start
from mistral_sae.coverage._integration_harness import run_isolated_workload


def _decoder_display_impl(implementation: str) -> str:
    return implementation


def _log_bench_table(title: str, rows: list[dict[str, Any]]) -> None:
    log_table(
            f"{title} benchmark table",
            columns=[
                {"key": "implementation", "label": "implementation", "width": 20},
                {
                    "key"      : "avg_step_latency_ms",
                    "label"    : "latency (ms)",
                    "width"    : 14,
                    "align"    : ">",
                    "formatter": lambda v: f"{v:.3f}"},
                {
                    "key"      : "throughput_examples_per_s",
                    "label"    : "throughput (tok/s)",
                    "width"    : 18,
                    "align"    : ">",
                    "formatter": lambda v: f"{v:.3f}"},
                {
                    "key"      : "peak_mem_gb",
                    "label"    : "peak memory (GB)",
                    "width"    : 16,
                    "align"    : ">",
                    "formatter": lambda v: f"{v:.3f}"},
                {
                    "key"      : "last_loss",
                    "label"    : "last loss",
                    "width"    : 14,
                    "align"    : ">",
                    "formatter": lambda v: f"{v:.6f}"},
                ],
            rows=[{**row, "implementation": row["name"].replace("_", " ")} for row in rows],
            )


def _run_bench_decoder_impl(
        *,
        dynamic: bool,
        d_in: int | None = None,
        d_out: int | None = None,
        batch_size: int | None = None,
        points_per_sample: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        lr: float | None = None,
        seed: int | None = None,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        implementations: tuple[str, ...] | list[str] | None = None,
        ) -> dict[str, Any]:
    d_in = d_in if d_in is not None else CONFIG.coverage.decoder_bench_d_in
    d_out = d_out if d_out is not None else CONFIG.coverage.decoder_bench_d_out
    batch_size = batch_size if batch_size is not None else CONFIG.coverage.decoder_bench_batch_size
    points_per_sample = points_per_sample if points_per_sample is not None else (
        CONFIG.coverage.decoder_bench_points_per_sample)
    seed = seed if seed is not None else CONFIG.coverage.parity_seed
    dtype_name = dtype or CONFIG.coverage.bench_dtype
    master_weights_dtype = master_weights_dtype or CONFIG.coverage.bench_master_weights_dtype
    forward_autocast_enabled = (
        CONFIG.coverage.bench_forward_autocast_enabled
        if forward_autocast_enabled is None else forward_autocast_enabled
    )
    forward_autocast_dtype = forward_autocast_dtype or CONFIG.coverage.bench_forward_autocast_dtype
    resolved_device = device or CONFIG.llm.device
    iters = iters if iters is not None else CONFIG.coverage.num_iters
    warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    resolved_lr = lr if lr is not None else CONFIG.sae.base_lr

    log_workload_start(
            "Decoder bench",
            d_in=d_in,
            d_out=d_out,
            batch_size=batch_size,
            points_per_sample=points_per_sample,
            input_dtype=dtype_name,
            device=resolved_device,
            iters=iters,
            warmup=warmup,
            dynamic=dynamic,
            )

    resolved_impls = tuple(implementations) if implementations is not None else ("torch", "bag", "gather")
    allowed_impls = {"torch", "bag", "gather"}
    invalid_impls = [impl for impl in resolved_impls if impl not in allowed_impls]
    if invalid_impls:
        raise ValueError(f"Unsupported decoder implementations: {invalid_impls}")

    rows = []
    for implementation in resolved_impls:
        rows.append(
                run_isolated_workload(
                        workload="decoder_bench_case",
                        kwargs={
                            "implementation"          : implementation,
                            "d_in"                    : d_in,
                            "d_out"                   : d_out,
                            "batch_size"              : batch_size,
                            "points_per_sample"       : points_per_sample,
                            "dtype"                   : dtype_name,
                            "device"                  : resolved_device,
                            "iters"                   : iters,
                            "warmup"                  : warmup,
                            "lr"                      : resolved_lr,
                            "seed"                    : seed,
                            "master_weights_dtype"    : master_weights_dtype,
                            "forward_autocast_enabled": forward_autocast_enabled,
                            "forward_autocast_dtype"  : forward_autocast_dtype,
                            "dynamic"                 : dynamic,
                            },
                        stream_child_output=True,
                        )
                )

    _log_bench_table("Decoder", rows)
    return {
        "bench"                         : "decoder_dynamic" if dynamic else "decoder",
        "dtype"                         : dtype_name,
        "device"                        : resolved_device,
        "d_in"                          : d_in,
        "d_out"                         : d_out,
        "batch_size"                    : batch_size,
        "points_per_sample"             : points_per_sample,
        "iters"                         : iters,
        "warmup"                        : warmup,
        "lr"                            : resolved_lr,
        "dynamic"                       : dynamic,
        "implementations"               : [_decoder_display_impl(implementation) for implementation in resolved_impls],
        "results"                       : rows,
        "best_latency_ms"               : min(row["avg_step_latency_ms"] for row in rows),
        "best_throughput_examples_per_s": max(row["throughput_examples_per_s"] for row in rows),
        }


def run_bench_decoder(**kwargs) -> dict[str, Any]:
    return _run_bench_decoder_impl(dynamic=False, **kwargs)


def run_bench_decoder_dynamic(**kwargs) -> dict[str, Any]:
    return _run_bench_decoder_impl(dynamic=True, **kwargs)
