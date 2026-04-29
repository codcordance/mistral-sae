"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import torch

from mistral_sae.common import Device
from mistral_sae.config import CONFIG
from mistral_sae.coverage._benchmarking import log_model_comparison_table
from mistral_sae.coverage._integration_harness import run_isolated_workload
from mistral_sae.coverage._scenario_artifacts import load_artifact
from mistral_sae.logging import logger

FP32_GATE_MAX_ABS = CONFIG.coverage.parity_max_abs_gate
FP32_GATE_MEAN_ABS = CONFIG.coverage.parity_mean_abs_gate


def _dual_gate(lhs: torch.Tensor, rhs: torch.Tensor, *, max_abs_gate: float, mean_abs_gate: float) -> tuple[
    bool, float, float]:
    diff = (lhs - rhs).abs()
    max_abs_diff = float(diff.max().item())
    mean_abs_diff = float(diff.mean().item())
    return bool(max_abs_diff <= max_abs_gate and mean_abs_diff <= mean_abs_gate), max_abs_diff, mean_abs_diff


def run_test_dynamic_encoder(
        d_in: int | None = None,
        d_out: int | None = None,
        batch_size: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        max_abs_gate: float | None = None,
        mean_abs_gate: float | None = None,
        seed: int | None = None,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        target_nnz_per_sample: int | None = None,
        ) -> dict[str, float | bool | str | int]:
    """Compare dynamic sparse encoder custom gather kernel against torch implementation."""

    d_in = d_in if d_in is not None else CONFIG.coverage.dynamic_parity_d_in
    d_out = d_out if d_out is not None else CONFIG.coverage.dynamic_parity_d_out
    batch_size = batch_size if batch_size is not None else CONFIG.coverage.dynamic_parity_batch_size
    max_abs_gate = max_abs_gate if max_abs_gate is not None else CONFIG.coverage.parity_max_abs_gate
    mean_abs_gate = mean_abs_gate if mean_abs_gate is not None else CONFIG.coverage.parity_mean_abs_gate
    seed = seed if seed is not None else CONFIG.coverage.parity_seed
    dtype_name = dtype or CONFIG.coverage.parity_dtype
    shared_kwargs = {
        "d_in"                    : d_in,
        "d_out"                   : d_out,
        "batch_size"              : batch_size,
        "dtype"                   : dtype_name,
        "device"                  : device,
        "seed"                    : seed,
        "master_weights_dtype"    : master_weights_dtype or CONFIG.coverage.parity_master_weights_dtype,
        "forward_autocast_enabled": forward_autocast_enabled if forward_autocast_enabled is not None else
        CONFIG.coverage.parity_forward_autocast_enabled,
        "forward_autocast_dtype"  : forward_autocast_dtype or CONFIG.coverage.parity_forward_autocast_dtype,
        "target_nnz_per_sample"   : target_nnz_per_sample if target_nnz_per_sample is not None else
        CONFIG.coverage.dynamic_parity_target_nnz_per_sample,
        }
    custom = run_isolated_workload(
            workload="dynamic_parity_case",
            kwargs={**shared_kwargs, "implementation": "gather"},
            stream_child_output=True,
            )
    torch_impl = run_isolated_workload(
            workload="dynamic_parity_case",
            kwargs={**shared_kwargs, "implementation": "torch"},
            stream_child_output=True,
            )

    custom_payload = load_artifact(custom["artifact_path"])
    torch_payload = load_artifact(torch_impl["artifact_path"])

    torch_custom = custom_payload["torch"]
    torch_reference = torch_payload["torch"]
    grad_weight_custom = custom_payload["grad_weight"]
    grad_weight_torch = torch_payload["grad_weight"]
    grad_bias_custom = custom_payload["grad_bias"]
    grad_bias_torch = torch_payload["grad_bias"]

    forward_allclose, forward_max_abs_diff, forward_mean_abs_diff = _dual_gate(
            torch_custom,
            torch_reference,
            max_abs_gate=max_abs_gate,
            mean_abs_gate=mean_abs_gate,
            )
    grad_weight_allclose, grad_weight_max_abs_diff, grad_weight_mean_abs_diff = _dual_gate(
            grad_weight_custom,
            grad_weight_torch,
            max_abs_gate=max_abs_gate,
            mean_abs_gate=mean_abs_gate,
            )

    grad_bias_max_abs_diff = 0.0
    grad_bias_mean_abs_diff = 0.0
    bias_allclose = True
    if grad_bias_custom is not None and grad_bias_torch is not None:
        bias_allclose, grad_bias_max_abs_diff, grad_bias_mean_abs_diff = _dual_gate(
                grad_bias_custom,
                grad_bias_torch,
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )

    log_model_comparison_table([
        ("torch", torch_impl["latency_ms"], torch_impl["peak_mem_gb"], "-"),
        ("dynamic_gather", custom["latency_ms"], custom["peak_mem_gb"], f"{forward_max_abs_diff:.6e}"),
        ])
    logger.info(
            "Dynamic gradients -> max_abs_diff(weight)=%.6e, max_abs_diff(bias)=%.6e",
            grad_weight_max_abs_diff,
            grad_bias_max_abs_diff,
            )

    return {
        "test"                               : "dynamic",
        "dtype"                              : dtype_name,
        "device"                             : device or "cuda",
        "d_in"                               : d_in,
        "d_out"                              : d_out,
        "batch_size"                         : batch_size,
        "absolute_error_forward_vs_torch"    : float(forward_max_abs_diff),
        "absolute_error_grad_weight_vs_torch": float(grad_weight_max_abs_diff),
        "absolute_error_grad_bias_vs_torch"  : float(grad_bias_max_abs_diff),
        "forward_max_abs_diff"               : float(forward_max_abs_diff),
        "forward_mean_abs_diff"              : float(forward_mean_abs_diff),
        "grad_weight_max_abs_diff"           : float(grad_weight_max_abs_diff),
        "grad_weight_mean_abs_diff"          : float(grad_weight_mean_abs_diff),
        "grad_bias_max_abs_diff"             : float(grad_bias_max_abs_diff),
        "grad_bias_mean_abs_diff"            : float(grad_bias_mean_abs_diff),
        "latency_torch_ms"                   : float(torch_impl["latency_ms"]),
        "latency_custom_ms"                  : float(custom["latency_ms"]),
        "peak_mem_torch_gb"                  : float(torch_impl["peak_mem_gb"]),
        "peak_mem_custom_gb"                 : float(custom["peak_mem_gb"]),
        "forward_allclose"                   : forward_allclose,
        "grad_weight_allclose"               : grad_weight_allclose,
        "grad_bias_allclose"                 : bias_allclose,
        "allclose"                           : forward_allclose and grad_weight_allclose and bias_allclose,
        }


def run_test_topk_encoder(
        d_in: int | None = None,
        d_out: int | None = None,
        k: int | None = None,
        batch_size: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        max_abs_gate: float | None = None,
        mean_abs_gate: float | None = None,
        seed: int | None = None,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, float | bool | str | int]:
    """Compare TopK sparse encoder gather/scatter kernels against torch implementation."""

    d_in = d_in if d_in is not None else CONFIG.coverage.topk_parity_d_in
    d_out = d_out if d_out is not None else CONFIG.coverage.topk_parity_d_out
    k = k if k is not None else CONFIG.coverage.topk_parity_k
    batch_size = batch_size if batch_size is not None else CONFIG.coverage.topk_parity_batch_size
    max_abs_gate = max_abs_gate if max_abs_gate is not None else CONFIG.coverage.parity_max_abs_gate
    mean_abs_gate = mean_abs_gate if mean_abs_gate is not None else CONFIG.coverage.parity_mean_abs_gate
    seed = seed if seed is not None else CONFIG.coverage.parity_seed
    dtype_name = dtype or CONFIG.coverage.parity_dtype
    shared_kwargs = {
        "d_in"                    : d_in,
        "d_out"                   : d_out,
        "k"                       : k,
        "batch_size"              : batch_size,
        "dtype"                   : dtype_name,
        "device"                  : device,
        "seed"                    : seed,
        "master_weights_dtype"    : master_weights_dtype or CONFIG.coverage.parity_master_weights_dtype,
        "forward_autocast_enabled": forward_autocast_enabled if forward_autocast_enabled is not None else
        CONFIG.coverage.parity_forward_autocast_enabled,
        "forward_autocast_dtype"  : forward_autocast_dtype or CONFIG.coverage.parity_forward_autocast_dtype,
        }
    gather = run_isolated_workload(
            workload="topk_parity_case",
            kwargs={**shared_kwargs, "implementation": "gather"},
            stream_child_output=True,
            )
    scatter = run_isolated_workload(
            workload="topk_parity_case",
            kwargs={**shared_kwargs, "implementation": "scatter"},
            stream_child_output=True,
            )
    torch_impl = run_isolated_workload(
            workload="topk_parity_case",
            kwargs={**shared_kwargs, "implementation": "torch"},
            stream_child_output=True,
            )

    gather_payload = load_artifact(gather["artifact_path"])
    scatter_payload = load_artifact(scatter["artifact_path"])
    torch_payload = load_artifact(torch_impl["artifact_path"])

    def _metrics(lhs: dict, rhs: dict, suffix: str):
        forward_allclose, forward_max_abs_diff, forward_mean_abs_diff = _dual_gate(
                lhs["torch"],
                rhs["torch"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )
        grad_weight_allclose, grad_weight_max_abs_diff, grad_weight_mean_abs_diff = _dual_gate(
                lhs["grad_weight"],
                rhs["grad_weight"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )
        bias_max_abs_diff = 0.0
        bias_mean_abs_diff = 0.0
        bias_allclose = True
        if lhs["grad_bias"] is not None and rhs["grad_bias"] is not None:
            bias_allclose, bias_max_abs_diff, bias_mean_abs_diff = _dual_gate(
                    lhs["grad_bias"],
                    rhs["grad_bias"],
                    max_abs_gate=max_abs_gate,
                    mean_abs_gate=mean_abs_gate,
                    )
        return {
            f"absolute_error_forward_{suffix}"    : forward_max_abs_diff,
            f"absolute_error_grad_weight_{suffix}": grad_weight_max_abs_diff,
            f"absolute_error_grad_bias_{suffix}"  : bias_max_abs_diff,
            f"forward_max_abs_diff_{suffix}"      : forward_max_abs_diff,
            f"forward_mean_abs_diff_{suffix}"     : forward_mean_abs_diff,
            f"grad_weight_max_abs_diff_{suffix}"  : grad_weight_max_abs_diff,
            f"grad_weight_mean_abs_diff_{suffix}" : grad_weight_mean_abs_diff,
            f"grad_bias_max_abs_diff_{suffix}"    : bias_max_abs_diff,
            f"grad_bias_mean_abs_diff_{suffix}"   : bias_mean_abs_diff,
            f"forward_allclose_{suffix}"          : forward_allclose,
            f"grad_weight_allclose_{suffix}"      : grad_weight_allclose,
            f"grad_bias_allclose_{suffix}"        : bias_allclose,
            }

    gather_metrics = _metrics(gather_payload, torch_payload, "gather_vs_torch")
    scatter_metrics = _metrics(scatter_payload, torch_payload, "scatter_vs_torch")

    log_model_comparison_table([
        ("torch", torch_impl["latency_ms"], torch_impl["peak_mem_gb"], "-"),
        ("topk_gather",
         gather["latency_ms"],
         gather["peak_mem_gb"],
         f"{gather_metrics['absolute_error_forward_gather_vs_torch']:.6e}"),
        ("topk_scatter",
         scatter["latency_ms"],
         scatter["peak_mem_gb"],
         f"{scatter_metrics['absolute_error_forward_scatter_vs_torch']:.6e}"),
        ])

    allclose = (
            gather_metrics["forward_allclose_gather_vs_torch"]
            and scatter_metrics["forward_allclose_scatter_vs_torch"]
            and gather_metrics["grad_weight_allclose_gather_vs_torch"]
            and scatter_metrics["grad_weight_allclose_scatter_vs_torch"]
            and gather_metrics["grad_bias_allclose_gather_vs_torch"]
            and scatter_metrics["grad_bias_allclose_scatter_vs_torch"]
    )

    return {
        "test"               : "topk",
        "dtype"              : dtype_name,
        "device"             : device or "cuda",
        "d_in"               : d_in,
        "d_out"              : d_out,
        "k"                  : k,
        "batch_size"         : batch_size,
        **{key: float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value for
           key, value in gather_metrics.items()},
        **{key: float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value for
           key, value in scatter_metrics.items()},
        "latency_torch_ms"   : float(torch_impl["latency_ms"]),
        "latency_gather_ms"  : float(gather["latency_ms"]),
        "latency_scatter_ms" : float(scatter["latency_ms"]),
        "peak_mem_torch_gb"  : float(torch_impl["peak_mem_gb"]),
        "peak_mem_gather_gb" : float(gather["peak_mem_gb"]),
        "peak_mem_scatter_gb": float(scatter["peak_mem_gb"]),
        "allclose"           : allclose,
        }
