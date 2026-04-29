"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from typing_extensions import Any

from mistral_sae.common import Device
from mistral_sae.config import CONFIG
from mistral_sae.coverage._common import log_table, log_workload_start
from mistral_sae.coverage._integration_harness import run_isolated_workload


def _log_bench_table(title: str, rows: list[dict[str, Any]]) -> None:
    log_table(
            f"{title} benchmark table",
            columns=[
                {"key": "implementation", "label": "implementation", "width": 24},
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
            rows=[{**row, "implementation": row["name"]} for row in rows],
            )


def _encoder_impls(encoder_type: str) -> tuple[str, ...]:
    if encoder_type == "dynamic":
        return "torch", "gather"
    if encoder_type == "topk":
        return "torch", "gather", "scatter"
    raise ValueError(f"Unsupported SAE encoder_type: {encoder_type}")


def _run_bench_sae_impl(
        *,
        encoder_type: str,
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
        seed: int | None = None,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, Any]:
    canonical_encoder_type = encoder_type
    d_in = d_in if d_in is not None else CONFIG.coverage.sae_bench_d_in
    d_hidden = d_hidden if d_hidden is not None else CONFIG.coverage.sae_bench_d_hidden
    batch_size = batch_size if batch_size is not None else CONFIG.coverage.sae_bench_batch_size
    k = k if k is not None else CONFIG.coverage.sae_bench_k
    topk_aux = topk_aux if topk_aux is not None else CONFIG.coverage.sae_bench_topk_aux
    topk_apply_relu = topk_apply_relu if topk_apply_relu is not None else CONFIG.coverage.sae_bench_topk_apply_relu
    seed = seed if seed is not None else CONFIG.coverage.parity_seed
    dtype_name = dtype or CONFIG.coverage.bench_dtype
    master_weights_dtype = master_weights_dtype or CONFIG.coverage.bench_master_weights_dtype
    forward_autocast_enabled = (
        CONFIG.coverage.bench_forward_autocast_enabled
        if forward_autocast_enabled is None else forward_autocast_enabled
    )
    forward_autocast_dtype = forward_autocast_dtype or CONFIG.coverage.bench_forward_autocast_dtype
    resolved_device = device or CONFIG.llm.device
    resolved_iters = iters if iters is not None else CONFIG.coverage.num_iters
    resolved_warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    resolved_lr = lr if lr is not None else CONFIG.sae.base_lr

    log_workload_start(
            f"SAE bench/{canonical_encoder_type}",
            d_in=d_in,
            d_hidden=d_hidden,
            k=k,
            batch_size=batch_size,
            input_dtype=dtype_name,
            device=resolved_device,
            iters=resolved_iters,
            warmup=resolved_warmup,
            )

    rows: list[dict[str, Any]] = []
    for encoder_implementation in _encoder_impls(canonical_encoder_type):
        for decoder_implementation in ("torch", "bag", "gather"):
            rows.append(
                    run_isolated_workload(
                            workload="sae_bench_case",
                            kwargs={
                                "encoder_type"            : canonical_encoder_type,
                                "encoder_implementation"  : encoder_implementation,
                                "decoder_implementation"  : decoder_implementation,
                                "d_in"                    : d_in,
                                "d_hidden"                : d_hidden,
                                "batch_size"              : batch_size,
                                "k"                       : k,
                                "topk_aux"                : topk_aux,
                                "topk_apply_relu"         : topk_apply_relu,
                                "dtype"                   : dtype_name,
                                "device"                  : resolved_device,
                                "iters"                   : resolved_iters,
                                "warmup"                  : resolved_warmup,
                                "lr"                      : resolved_lr,
                                "seed"                    : seed,
                                "master_weights_dtype"    : master_weights_dtype,
                                "forward_autocast_enabled": forward_autocast_enabled,
                                "forward_autocast_dtype"  : forward_autocast_dtype,
                                },
                            stream_child_output=True,
                            )
                    )

    _log_bench_table(f"SAE {canonical_encoder_type}", rows)
    return {
        "bench"                         : f"sae_{canonical_encoder_type}",
        "encoder_type"                  : canonical_encoder_type,
        "dtype"                         : dtype_name,
        "device"                        : resolved_device,
        "d_in"                          : d_in,
        "d_hidden"                      : d_hidden,
        "batch_size"                    : batch_size,
        "k"                             : k,
        "topk_aux"                      : topk_aux,
        "topk_apply_relu"               : topk_apply_relu,
        "iters"                         : resolved_iters,
        "warmup"                        : resolved_warmup,
        "lr"                            : resolved_lr,
        "results"                       : rows,
        "variant_count"                 : len(rows),
        "best_latency_ms"               : min(row["avg_step_latency_ms"] for row in rows),
        "best_throughput_examples_per_s": max(row["throughput_examples_per_s"] for row in rows),
        }


def run_bench_sae_dynamic(**kwargs) -> dict[str, Any]:
    return _run_bench_sae_impl(encoder_type="dynamic", **kwargs)


def run_bench_sae_topk(**kwargs) -> dict[str, Any]:
    return _run_bench_sae_impl(encoder_type="topk", **kwargs)


def run_bench_sae(**kwargs) -> dict[str, Any]:
    return {
        "dynamic": run_bench_sae_dynamic(**kwargs),
        "topk"   : run_bench_sae_topk(**kwargs),
        }
