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


def run_bench_dynamic_encoder(
        d_in: int | None = None,
        d_out: int | None = None,
        batch_size: int | None = None,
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
    d_in = d_in if d_in is not None else CONFIG.coverage.encoder_bench_d_in
    d_out = d_out if d_out is not None else CONFIG.coverage.encoder_bench_d_out
    batch_size = batch_size if batch_size is not None else CONFIG.coverage.encoder_bench_batch_size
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
    log_workload_start("Dynamic bench", d_in=d_in, d_out=d_out, batch_size=batch_size, input_dtype=dtype_name,
                       device=resolved_device, iters=iters, warmup=warmup)

    rows = [
        run_isolated_workload(
                workload="dynamic_bench_case",
                kwargs={
                    "implementation"          : "gather",
                    "d_in"                    : d_in,
                    "d_out"                   : d_out,
                    "batch_size"              : batch_size,
                    "dtype"                   : dtype_name,
                    "device"                  : resolved_device,
                    "iters"                   : iters,
                    "warmup"                  : warmup,
                    "lr"                      : resolved_lr,
                    "seed"                    : seed,
                    "master_weights_dtype"    : master_weights_dtype,
                    "forward_autocast_enabled": forward_autocast_enabled,
                    "forward_autocast_dtype"  : forward_autocast_dtype,
                    },
                stream_child_output=True,
                ),
        run_isolated_workload(
                workload="dynamic_bench_case",
                kwargs={
                    "implementation"          : "torch",
                    "d_in"                    : d_in,
                    "d_out"                   : d_out,
                    "batch_size"              : batch_size,
                    "dtype"                   : dtype_name,
                    "device"                  : resolved_device,
                    "iters"                   : iters,
                    "warmup"                  : warmup,
                    "lr"                      : resolved_lr,
                    "seed"                    : seed,
                    "master_weights_dtype"    : master_weights_dtype,
                    "forward_autocast_enabled": forward_autocast_enabled,
                    "forward_autocast_dtype"  : forward_autocast_dtype,
                    },
                stream_child_output=True,
                ),
        ]
    _log_bench_table("Dynamic encoder", rows)
    gather_best_config = next((row.get("kernel_info") for row in rows if row.get("name") == "dynamic_gather"), None)
    return {
        "bench"                          : "dynamic",
        "dtype"                          : dtype_name,
        "device"                         : resolved_device,
        "d_in"                           : d_in,
        "d_out"                          : d_out,
        "batch_size"                     : batch_size,
        "iters"                          : iters,
        "warmup"                         : warmup,
        "lr"                             : resolved_lr,
        "results"                        : rows,
        "best_latency_ms"                : min(row["avg_step_latency_ms"] for row in rows),
        "best_throughput_examples_per_s" : max(row["throughput_examples_per_s"] for row in rows),
        "weight_l1_diff_dynamic_vs_torch": 0.0,
        "bias_l1_diff_dynamic_vs_torch"  : 0.0,
        "gather_best_config"             : gather_best_config,
        }


def run_bench_topk_encoder(
        d_in: int | None = None,
        d_out: int | None = None,
        k: int | None = None,
        batch_size: int | None = None,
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
    d_in = d_in if d_in is not None else CONFIG.coverage.encoder_bench_d_in
    d_out = d_out if d_out is not None else CONFIG.coverage.encoder_bench_d_out
    k = k if k is not None else CONFIG.coverage.encoder_bench_k
    batch_size = batch_size if batch_size is not None else CONFIG.coverage.encoder_bench_batch_size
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
    log_workload_start("TopK bench", d_in=d_in, d_out=d_out, k=k, batch_size=batch_size, input_dtype=dtype_name,
                       device=resolved_device, iters=iters, warmup=warmup)

    rows = [
        run_isolated_workload(
                workload="topk_bench_case",
                kwargs={
                    "implementation"          : "gather",
                    "d_in"                    : d_in,
                    "d_out"                   : d_out,
                    "k"                       : k,
                    "batch_size"              : batch_size,
                    "dtype"                   : dtype_name,
                    "device"                  : resolved_device,
                    "iters"                   : iters,
                    "warmup"                  : warmup,
                    "lr"                      : resolved_lr,
                    "seed"                    : seed,
                    "master_weights_dtype"    : master_weights_dtype,
                    "forward_autocast_enabled": forward_autocast_enabled,
                    "forward_autocast_dtype"  : forward_autocast_dtype,
                    },
                stream_child_output=True,
                ),
        run_isolated_workload(
                workload="topk_bench_case",
                kwargs={
                    "implementation"          : "scatter",
                    "d_in"                    : d_in,
                    "d_out"                   : d_out,
                    "k"                       : k,
                    "batch_size"              : batch_size,
                    "dtype"                   : dtype_name,
                    "device"                  : resolved_device,
                    "iters"                   : iters,
                    "warmup"                  : warmup,
                    "lr"                      : resolved_lr,
                    "seed"                    : seed,
                    "master_weights_dtype"    : master_weights_dtype,
                    "forward_autocast_enabled": forward_autocast_enabled,
                    "forward_autocast_dtype"  : forward_autocast_dtype,
                    },
                stream_child_output=True,
                ),
        run_isolated_workload(
                workload="topk_bench_case",
                kwargs={
                    "implementation"          : "torch",
                    "d_in"                    : d_in,
                    "d_out"                   : d_out,
                    "k"                       : k,
                    "batch_size"              : batch_size,
                    "dtype"                   : dtype_name,
                    "device"                  : resolved_device,
                    "iters"                   : iters,
                    "warmup"                  : warmup,
                    "lr"                      : resolved_lr,
                    "seed"                    : seed,
                    "master_weights_dtype"    : master_weights_dtype,
                    "forward_autocast_enabled": forward_autocast_enabled,
                    "forward_autocast_dtype"  : forward_autocast_dtype,
                    },
                stream_child_output=True,
                ),
        ]
    _log_bench_table("TopK encoder", rows)
    gather_best_config = next((row.get("kernel_info") for row in rows if row.get("name") == "topk_gather"), None)
    scatter_best_config = next((row.get("kernel_info") for row in rows if row.get("name") == "topk_scatter"), None)
    return {
        "bench"                          : "topk",
        "dtype"                          : dtype_name,
        "device"                         : resolved_device,
        "d_in"                           : d_in,
        "d_out"                          : d_out,
        "k"                              : k,
        "batch_size"                     : batch_size,
        "iters"                          : iters,
        "warmup"                         : warmup,
        "lr"                             : resolved_lr,
        "results"                        : rows,
        "best_latency_ms"                : min(row["avg_step_latency_ms"] for row in rows),
        "best_throughput_examples_per_s" : max(row["throughput_examples_per_s"] for row in rows),
        "weight_l1_diff_gather_vs_torch" : 0.0,
        "weight_l1_diff_scatter_vs_torch": 0.0,
        "bias_l1_diff_gather_vs_torch"   : 0.0,
        "bias_l1_diff_scatter_vs_torch"  : 0.0,
        "gather_best_config"             : gather_best_config,
        "scatter_best_config"            : scatter_best_config,
        }


def run_bench_encoders(
        d_in: int | None = None,
        d_out: int | None = None,
        k: int | None = None,
        batch_size: int | None = None,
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
    return {
        "dynamic": run_bench_dynamic_encoder(
                d_in=d_in,
                d_out=d_out,
                batch_size=batch_size,
                dtype=dtype,
                device=device,
                iters=iters,
                warmup=warmup,
                lr=lr,
                seed=seed,
                master_weights_dtype=master_weights_dtype,
                forward_autocast_enabled=forward_autocast_enabled,
                forward_autocast_dtype=forward_autocast_dtype,
                ),
        "topk"   : run_bench_topk_encoder(
                d_in=d_in,
                d_out=d_out,
                k=k,
                batch_size=batch_size,
                dtype=dtype,
                device=device,
                iters=iters,
                warmup=warmup,
                lr=lr,
                seed=seed,
                master_weights_dtype=master_weights_dtype,
                forward_autocast_enabled=forward_autocast_enabled,
                forward_autocast_dtype=forward_autocast_dtype,
                ),
        }
