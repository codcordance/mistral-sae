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


def _decoder_display_impl(implementation: str) -> str:
    if implementation == "sparse":
        return "gather"
    return implementation


def _dual_gate(lhs: torch.Tensor, rhs: torch.Tensor, *, max_abs_gate: float, mean_abs_gate: float) -> tuple[
    bool, float, float]:
    diff = (lhs - rhs).abs()
    max_abs_diff = float(diff.max().item())
    mean_abs_diff = float(diff.mean().item())
    return bool(max_abs_diff <= max_abs_gate and mean_abs_diff <= mean_abs_gate), max_abs_diff, mean_abs_diff


def _run_test_decoder_impl(
        *,
        dynamic: bool,
        d_in: int | None = None,
        d_out: int | None = None,
        batch_size: int | None = None,
        points_per_sample: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        max_abs_gate: float | None = None,
        mean_abs_gate: float | None = None,
        seed: int | None = None,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, float | bool | str | int]:
    d_in = d_in if d_in is not None else CONFIG.coverage.decoder_parity_d_in
    d_out = d_out if d_out is not None else CONFIG.coverage.decoder_parity_d_out
    batch_size = batch_size if batch_size is not None else CONFIG.coverage.decoder_parity_batch_size
    points_per_sample = points_per_sample if points_per_sample is not None else (
        CONFIG.coverage.decoder_parity_points_per_sample)
    max_abs_gate = max_abs_gate if max_abs_gate is not None else CONFIG.coverage.parity_max_abs_gate
    mean_abs_gate = mean_abs_gate if mean_abs_gate is not None else CONFIG.coverage.parity_mean_abs_gate
    seed = seed if seed is not None else CONFIG.coverage.parity_seed
    dtype_name = dtype or CONFIG.coverage.parity_dtype
    shared_kwargs = {
        "d_in"                    : d_in,
        "d_out"                   : d_out,
        "batch_size"              : batch_size,
        "points_per_sample"       : points_per_sample,
        "dtype"                   : dtype_name,
        "device"                  : device,
        "seed"                    : seed,
        "master_weights_dtype"    : master_weights_dtype or CONFIG.coverage.parity_master_weights_dtype,
        "forward_autocast_enabled": forward_autocast_enabled if forward_autocast_enabled is not None else
        CONFIG.coverage.parity_forward_autocast_enabled,
        "forward_autocast_dtype"  : forward_autocast_dtype or CONFIG.coverage.parity_forward_autocast_dtype,
        "dynamic"                 : dynamic,
        }

    runs = {
        implementation: run_isolated_workload(
                workload="decoder_parity_case",
                kwargs={**shared_kwargs, "implementation": implementation},
                stream_child_output=True,
                )
        for implementation in ("torch", "bag", "gather")
        }
    payloads = {name: load_artifact(run["artifact_path"]) for name, run in runs.items()}
    torch_payload = payloads["torch"]

    comparisons: dict[str, dict[str, float | bool]] = {}
    for implementation in ("bag", "gather"):
        payload = payloads[implementation]
        recon_allclose, recon_max_abs_diff, recon_mean_abs_diff = _dual_gate(
                torch_payload["recon"],
                payload["recon"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )
        grad_weight_allclose, grad_weight_max_abs_diff, grad_weight_mean_abs_diff = _dual_gate(
                torch_payload["grad_weight"],
                payload["grad_weight"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )
        sparsity_term_allclose, sparsity_term_max_abs_diff, sparsity_term_mean_abs_diff = _dual_gate(
                torch_payload["sparsity_term"],
                payload["sparsity_term"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )

        grad_bias_max_abs_diff = 0.0
        grad_bias_mean_abs_diff = 0.0
        grad_bias_allclose = True
        if torch_payload["grad_bias"] is not None and payload["grad_bias"] is not None:
            grad_bias_allclose, grad_bias_max_abs_diff, grad_bias_mean_abs_diff = _dual_gate(
                    torch_payload["grad_bias"],
                    payload["grad_bias"],
                    max_abs_gate=max_abs_gate,
                    mean_abs_gate=mean_abs_gate,
                    )

        comparisons[implementation] = {
            "recon_max_abs_diff"         : recon_max_abs_diff,
            "recon_mean_abs_diff"        : recon_mean_abs_diff,
            "grad_weight_max_abs_diff"   : grad_weight_max_abs_diff,
            "grad_weight_mean_abs_diff"  : grad_weight_mean_abs_diff,
            "grad_bias_max_abs_diff"     : grad_bias_max_abs_diff,
            "grad_bias_mean_abs_diff"    : grad_bias_mean_abs_diff,
            "sparsity_term_max_abs_diff" : sparsity_term_max_abs_diff,
            "sparsity_term_mean_abs_diff": sparsity_term_mean_abs_diff,
            "recon_allclose"             : recon_allclose,
            "grad_weight_allclose"       : grad_weight_allclose,
            "grad_bias_allclose"         : grad_bias_allclose,
            "sparsity_term_allclose"     : sparsity_term_allclose,
            }

    recon_max_abs_diff = max(float(comparisons["bag"]["recon_max_abs_diff"]),
                             float(comparisons["gather"]["recon_max_abs_diff"]))
    grad_weight_max_abs_diff = max(
            float(comparisons["bag"]["grad_weight_max_abs_diff"]),
            float(comparisons["gather"]["grad_weight_max_abs_diff"]),
            )
    grad_bias_max_abs_diff = max(
            float(comparisons["bag"]["grad_bias_max_abs_diff"]),
            float(comparisons["gather"]["grad_bias_max_abs_diff"]),
            )
    grad_bias_mean_abs_diff = max(
            float(comparisons["bag"]["grad_bias_mean_abs_diff"]),
            float(comparisons["gather"]["grad_bias_mean_abs_diff"]),
            )
    sparsity_term_diff = max(
            float(comparisons["bag"]["sparsity_term_max_abs_diff"]),
            float(comparisons["gather"]["sparsity_term_max_abs_diff"]),
            )
    sparsity_term_mean_diff = max(
            float(comparisons["bag"]["sparsity_term_mean_abs_diff"]),
            float(comparisons["gather"]["sparsity_term_mean_abs_diff"]),
            )
    recon_allclose = bool(comparisons["bag"]["recon_allclose"]) and bool(comparisons["gather"]["recon_allclose"])
    grad_weight_allclose = bool(comparisons["bag"]["grad_weight_allclose"]) and bool(
            comparisons["gather"]["grad_weight_allclose"])
    grad_bias_allclose = bool(comparisons["bag"]["grad_bias_allclose"]) and bool(
            comparisons["gather"]["grad_bias_allclose"])
    sparsity_term_allclose = bool(comparisons["bag"]["sparsity_term_allclose"]) and bool(
            comparisons["gather"]["sparsity_term_allclose"])

    log_model_comparison_table([
        ("decoder/torch", runs["torch"]["latency_ms"], runs["torch"]["peak_mem_gb"], "-"),
        (
            "decoder/bag",
            runs["bag"]["latency_ms"],
            runs["bag"]["peak_mem_gb"],
            f"{float(comparisons['bag']['recon_max_abs_diff']):.6e}",
            ),
        (
            "decoder/gather",
            runs["gather"]["latency_ms"],
            runs["gather"]["peak_mem_gb"],
            f"{float(comparisons['gather']['recon_max_abs_diff']):.6e}",
            ),
        ])
    logger.info(
            "Decoder parity (%s) -> max_abs_diff(recon)=%.6e, max_abs_diff(weight_grad)=%.6e, max_abs_diff("
            "bias_grad)=%.6e, max_abs_diff(sparsity_term)=%.6e",
            "dynamic" if dynamic else "default",
            recon_max_abs_diff,
            grad_weight_max_abs_diff,
            grad_bias_max_abs_diff,
            sparsity_term_diff,
            )

    return {
        "test"                                        : "decoder_dynamic" if dynamic else "decoder",
        "dtype"                                       : dtype_name,
        "device"                                      : device or "cuda",
        "d_in"                                        : d_in,
        "d_out"                                       : d_out,
        "batch_size"                                  : batch_size,
        "points_per_sample"                           : points_per_sample,
        "dynamic"                                     : dynamic,
        "baseline_implementation"                     : _decoder_display_impl("torch"),
        "other_implementations"                       : [_decoder_display_impl("bag"), _decoder_display_impl("gather")],
        "absolute_error_recon_torch_vs_bag"           : float(comparisons["bag"]["recon_max_abs_diff"]),
        "absolute_error_grad_weight_torch_vs_bag"     : float(comparisons["bag"]["grad_weight_max_abs_diff"]),
        "absolute_error_grad_bias_torch_vs_bag"       : float(comparisons["bag"]["grad_bias_max_abs_diff"]),
        "absolute_error_sparsity_term_torch_vs_bag"   : float(comparisons["bag"]["sparsity_term_max_abs_diff"]),
        "absolute_error_recon_torch_vs_gather"        : float(comparisons["gather"]["recon_max_abs_diff"]),
        "absolute_error_grad_weight_torch_vs_gather"  : float(comparisons["gather"]["grad_weight_max_abs_diff"]),
        "absolute_error_grad_bias_torch_vs_gather"    : float(comparisons["gather"]["grad_bias_max_abs_diff"]),
        "absolute_error_sparsity_term_torch_vs_gather": float(comparisons["gather"]["sparsity_term_max_abs_diff"]),
        "recon_max_abs_diff"                          : float(recon_max_abs_diff),
        "recon_mean_abs_diff"                         : max(
                float(comparisons["bag"]["recon_mean_abs_diff"]),
                float(comparisons["gather"]["recon_mean_abs_diff"]),
                ),
        "grad_weight_max_abs_diff"                    : float(grad_weight_max_abs_diff),
        "grad_weight_mean_abs_diff"                   : max(
                float(comparisons["bag"]["grad_weight_mean_abs_diff"]),
                float(comparisons["gather"]["grad_weight_mean_abs_diff"]),
                ),
        "grad_bias_max_abs_diff"                      : float(grad_bias_max_abs_diff),
        "grad_bias_mean_abs_diff"                     : float(grad_bias_mean_abs_diff),
        "sparsity_term_max_abs_diff"                  : float(sparsity_term_diff),
        "sparsity_term_mean_abs_diff"                 : float(sparsity_term_mean_diff),
        "latency_torch_ms"                            : float(runs["torch"]["latency_ms"]),
        "latency_bag_ms"                              : float(runs["bag"]["latency_ms"]),
        "latency_gather_ms"                           : float(runs["gather"]["latency_ms"]),
        "peak_mem_torch_gb"                           : float(runs["torch"]["peak_mem_gb"]),
        "peak_mem_bag_gb"                             : float(runs["bag"]["peak_mem_gb"]),
        "peak_mem_gather_gb"                          : float(runs["gather"]["peak_mem_gb"]),
        "recon_allclose"                              : recon_allclose,
        "grad_weight_allclose"                        : grad_weight_allclose,
        "grad_bias_allclose"                          : grad_bias_allclose,
        "sparsity_term_allclose"                      : sparsity_term_allclose,
        "allclose"                                    : recon_allclose and grad_weight_allclose and
                                                        grad_bias_allclose and sparsity_term_allclose,
        }


def run_test_decoder(**kwargs) -> dict[str, float | bool | str | int]:
    return _run_test_decoder_impl(dynamic=False, **kwargs)


def run_test_decoder_dynamic(**kwargs) -> dict[str, float | bool | str | int]:
    return _run_test_decoder_impl(dynamic=True, **kwargs)
