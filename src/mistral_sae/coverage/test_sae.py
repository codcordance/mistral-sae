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
    return implementation


def _encoder_display_impl(implementation: str) -> str:
    return implementation


def _canonical_encoder_type(encoder_type: str) -> str:
    return encoder_type


def _sae_display_name(*, encoder_type: str, encoder_implementation: str, decoder_implementation: str) -> str:
    return (f"{_canonical_encoder_type(encoder_type)}/{_encoder_display_impl(encoder_implementation)}-"
            f"{_decoder_display_impl(decoder_implementation)}")


def _dual_gate(lhs: torch.Tensor, rhs: torch.Tensor, *, max_abs_gate: float, mean_abs_gate: float) -> tuple[
    bool, float, float]:
    diff = (lhs - rhs).abs()
    max_abs_diff = float(diff.max().item())
    mean_abs_diff = float(diff.mean().item())
    return bool(max_abs_diff <= max_abs_gate and mean_abs_diff <= mean_abs_gate), max_abs_diff, mean_abs_diff


def _encoder_impls(encoder_type: str) -> tuple[str, ...]:
    if encoder_type == "dynamic":
        return "torch", "gather"
    if encoder_type == "topk":
        return "torch", "gather", "scatter"
    raise ValueError(f"Unsupported SAE encoder_type: {encoder_type}")


def _run_test_sae_impl(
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
        max_abs_gate: float | None = None,
        mean_abs_gate: float | None = None,
        seed: int | None = None,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, float | bool | str | int | list[dict[str, float | bool | str]]]:
    canonical_encoder_type = _canonical_encoder_type(encoder_type)
    d_in = d_in if d_in is not None else CONFIG.coverage.sae_parity_d_in
    d_hidden = d_hidden if d_hidden is not None else CONFIG.coverage.sae_parity_d_hidden
    batch_size = batch_size if batch_size is not None else CONFIG.coverage.sae_parity_batch_size
    k = k if k is not None else CONFIG.coverage.sae_parity_k
    topk_aux = topk_aux if topk_aux is not None else CONFIG.coverage.sae_parity_topk_aux
    topk_apply_relu = topk_apply_relu if topk_apply_relu is not None else CONFIG.coverage.sae_parity_topk_apply_relu
    max_abs_gate = max_abs_gate if max_abs_gate is not None else CONFIG.coverage.parity_max_abs_gate
    mean_abs_gate = mean_abs_gate if mean_abs_gate is not None else CONFIG.coverage.parity_mean_abs_gate
    seed = seed if seed is not None else CONFIG.coverage.parity_seed
    dtype_name = dtype or CONFIG.coverage.parity_dtype
    encoder_impls = _encoder_impls(canonical_encoder_type)
    decoder_impls = ("torch", "bag", "gather")
    shared_kwargs = {
        "encoder_type"            : canonical_encoder_type,
        "d_in"                    : d_in,
        "d_hidden"                : d_hidden,
        "batch_size"              : batch_size,
        "k"                       : k,
        "topk_aux"                : topk_aux,
        "topk_apply_relu"         : topk_apply_relu,
        "dtype"                   : dtype_name,
        "device"                  : device,
        "seed"                    : seed,
        "master_weights_dtype"    : master_weights_dtype or CONFIG.coverage.parity_master_weights_dtype,
        "forward_autocast_enabled": forward_autocast_enabled if forward_autocast_enabled is not None else
        CONFIG.coverage.parity_forward_autocast_enabled,
        "forward_autocast_dtype"  : forward_autocast_dtype or CONFIG.coverage.parity_forward_autocast_dtype,
        }

    runs: list[dict[str, str | float | int]] = []
    for encoder_implementation in encoder_impls:
        for decoder_implementation in decoder_impls:
            run = run_isolated_workload(
                    workload="sae_parity_case",
                    kwargs={
                        **shared_kwargs,
                        "encoder_implementation": encoder_implementation,
                        "decoder_implementation": decoder_implementation,
                        },
                    stream_child_output=True,
                    )
            runs.append({
                "name"                  : _sae_display_name(
                        encoder_type=canonical_encoder_type,
                        encoder_implementation=encoder_implementation,
                        decoder_implementation=decoder_implementation,
                        ),
                "encoder_implementation": encoder_implementation,
                "decoder_implementation": decoder_implementation,
                "latency_ms"            : float(run["latency_ms"]),
                "peak_mem_gb"           : float(run["peak_mem_gb"]),
                "artifact_path"         : run["artifact_path"],
                })

    payloads = {
        str(run["name"]): load_artifact(str(run["artifact_path"]))
        for run in runs
        }
    baseline = runs[0]
    baseline_payload = payloads[str(baseline["name"])]

    rows: list[dict[str, float | bool | str]] = []
    table_rows: list[tuple[str, float, float, str]] = []
    for run in runs:
        payload = payloads[str(run["name"])]
        if run["name"] == baseline["name"]:
            row = {
                "name"                             : str(run["name"]),
                "encoder_implementation"           : _encoder_display_impl(str(run["encoder_implementation"])),
                "decoder_implementation"           : _decoder_display_impl(str(run["decoder_implementation"])),
                "latency_ms"                       : float(run["latency_ms"]),
                "peak_mem_gb"                      : float(run["peak_mem_gb"]),
                "encoder_torch_max_abs_diff"       : 0.0,
                "encoder_torch_mean_abs_diff"      : 0.0,
                "recon_max_abs_diff"               : 0.0,
                "recon_mean_abs_diff"              : 0.0,
                "sparsity_term_max_abs_diff"       : 0.0,
                "sparsity_term_mean_abs_diff"      : 0.0,
                "grad_encoder_weight_max_abs_diff" : 0.0,
                "grad_encoder_weight_mean_abs_diff": 0.0,
                "grad_decoder_weight_max_abs_diff" : 0.0,
                "grad_decoder_weight_mean_abs_diff": 0.0,
                "grad_encoder_bias_max_abs_diff"   : 0.0,
                "grad_encoder_bias_mean_abs_diff"  : 0.0,
                "grad_decoder_bias_max_abs_diff"   : 0.0,
                "grad_decoder_bias_mean_abs_diff"  : 0.0,
                "encoder_torch_allclose"           : True,
                "recon_allclose"                   : True,
                "sparsity_term_allclose"           : True,
                "grad_encoder_weight_allclose"     : True,
                "grad_decoder_weight_allclose"     : True,
                "grad_encoder_bias_allclose"       : True,
                "grad_decoder_bias_allclose"       : True,
                "allclose"                         : True,
                }
            table_rows.append((str(run["name"]), float(run["latency_ms"]), float(run["peak_mem_gb"]), "-"))
            rows.append(row)
            continue

        encoder_torch_allclose, encoder_torch_max_abs_diff, encoder_torch_mean_abs_diff = _dual_gate(
                payload["encoder_torch"],
                baseline_payload["encoder_torch"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )
        recon_allclose, recon_max_abs_diff, recon_mean_abs_diff = _dual_gate(
                payload["recon"],
                baseline_payload["recon"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )
        sparsity_term_allclose, sparsity_term_max_abs_diff, sparsity_term_mean_abs_diff = _dual_gate(
                payload["sparsity_term"],
                baseline_payload["sparsity_term"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )
        grad_encoder_weight_allclose, grad_encoder_weight_max_abs_diff, grad_encoder_weight_mean_abs_diff = _dual_gate(
                payload["grad_encoder_weight"],
                baseline_payload["grad_encoder_weight"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )
        grad_decoder_weight_allclose, grad_decoder_weight_max_abs_diff, grad_decoder_weight_mean_abs_diff = _dual_gate(
                payload["grad_decoder_weight"],
                baseline_payload["grad_decoder_weight"],
                max_abs_gate=max_abs_gate,
                mean_abs_gate=mean_abs_gate,
                )

        grad_encoder_bias_max_abs_diff = 0.0
        grad_encoder_bias_mean_abs_diff = 0.0
        grad_encoder_bias_allclose = True
        if payload["grad_encoder_bias"] is not None and baseline_payload["grad_encoder_bias"] is not None:
            grad_encoder_bias_allclose, grad_encoder_bias_max_abs_diff, grad_encoder_bias_mean_abs_diff = _dual_gate(
                    payload["grad_encoder_bias"],
                    baseline_payload["grad_encoder_bias"],
                    max_abs_gate=max_abs_gate,
                    mean_abs_gate=mean_abs_gate,
                    )

        grad_decoder_bias_max_abs_diff = 0.0
        grad_decoder_bias_mean_abs_diff = 0.0
        grad_decoder_bias_allclose = True
        if payload["grad_decoder_bias"] is not None and baseline_payload["grad_decoder_bias"] is not None:
            grad_decoder_bias_allclose, grad_decoder_bias_max_abs_diff, grad_decoder_bias_mean_abs_diff = _dual_gate(
                    payload["grad_decoder_bias"],
                    baseline_payload["grad_decoder_bias"],
                    max_abs_gate=max_abs_gate,
                    mean_abs_gate=mean_abs_gate,
                    )

        allclose = (
                encoder_torch_allclose
                and recon_allclose
                and sparsity_term_allclose
                and grad_encoder_weight_allclose
                and grad_decoder_weight_allclose
                and grad_encoder_bias_allclose
                and grad_decoder_bias_allclose
        )

        row = {
            "name"                             : str(run["name"]),
            "encoder_implementation"           : _encoder_display_impl(str(run["encoder_implementation"])),
            "decoder_implementation"           : _decoder_display_impl(str(run["decoder_implementation"])),
            "latency_ms"                       : float(run["latency_ms"]),
            "peak_mem_gb"                      : float(run["peak_mem_gb"]),
            "encoder_torch_max_abs_diff"       : float(encoder_torch_max_abs_diff),
            "encoder_torch_mean_abs_diff"      : float(encoder_torch_mean_abs_diff),
            "recon_max_abs_diff"               : float(recon_max_abs_diff),
            "recon_mean_abs_diff"              : float(recon_mean_abs_diff),
            "sparsity_term_max_abs_diff"       : float(sparsity_term_max_abs_diff),
            "sparsity_term_mean_abs_diff"      : float(sparsity_term_mean_abs_diff),
            "grad_encoder_weight_max_abs_diff" : float(grad_encoder_weight_max_abs_diff),
            "grad_encoder_weight_mean_abs_diff": float(grad_encoder_weight_mean_abs_diff),
            "grad_decoder_weight_max_abs_diff" : float(grad_decoder_weight_max_abs_diff),
            "grad_decoder_weight_mean_abs_diff": float(grad_decoder_weight_mean_abs_diff),
            "grad_encoder_bias_max_abs_diff"   : float(grad_encoder_bias_max_abs_diff),
            "grad_encoder_bias_mean_abs_diff"  : float(grad_encoder_bias_mean_abs_diff),
            "grad_decoder_bias_max_abs_diff"   : float(grad_decoder_bias_max_abs_diff),
            "grad_decoder_bias_mean_abs_diff"  : float(grad_decoder_bias_mean_abs_diff),
            "encoder_torch_allclose"           : bool(encoder_torch_allclose),
            "recon_allclose"                   : bool(recon_allclose),
            "sparsity_term_allclose"           : bool(sparsity_term_allclose),
            "grad_encoder_weight_allclose"     : bool(grad_encoder_weight_allclose),
            "grad_decoder_weight_allclose"     : bool(grad_decoder_weight_allclose),
            "grad_encoder_bias_allclose"       : bool(grad_encoder_bias_allclose),
            "grad_decoder_bias_allclose"       : bool(grad_decoder_bias_allclose),
            "allclose"                         : bool(allclose),
            }
        rows.append(row)
        table_rows.append((
            str(run["name"]),
            float(run["latency_ms"]),
            float(run["peak_mem_gb"]),
            f"{float(recon_max_abs_diff):.6e}",
            ))

    log_model_comparison_table(table_rows, implementation_width=24)

    max_recon_max_abs_diff = max(float(row["recon_max_abs_diff"]) for row in rows)
    max_recon_mean_abs_diff = max(float(row["recon_mean_abs_diff"]) for row in rows)
    max_grad_encoder_weight_max_abs_diff = max(float(row["grad_encoder_weight_max_abs_diff"]) for row in rows)
    max_grad_encoder_weight_mean_abs_diff = max(float(row["grad_encoder_weight_mean_abs_diff"]) for row in rows)
    max_grad_decoder_weight_max_abs_diff = max(float(row["grad_decoder_weight_max_abs_diff"]) for row in rows)
    max_grad_decoder_weight_mean_abs_diff = max(float(row["grad_decoder_weight_mean_abs_diff"]) for row in rows)
    max_sparsity_term_max_abs_diff = max(float(row["sparsity_term_max_abs_diff"]) for row in rows)
    max_sparsity_term_mean_abs_diff = max(float(row["sparsity_term_mean_abs_diff"]) for row in rows)
    max_grad_encoder_bias_max_abs_diff = max(float(row["grad_encoder_bias_max_abs_diff"]) for row in rows)
    max_grad_encoder_bias_mean_abs_diff = max(float(row["grad_encoder_bias_mean_abs_diff"]) for row in rows)
    max_grad_decoder_bias_max_abs_diff = max(float(row["grad_decoder_bias_max_abs_diff"]) for row in rows)
    max_grad_decoder_bias_mean_abs_diff = max(float(row["grad_decoder_bias_mean_abs_diff"]) for row in rows)

    allclose = all(bool(row["allclose"]) for row in rows)
    logger.info(
            "SAE %s parity -> max_abs_diff(recon)=%.6e, max_abs_diff(grad_encoder_weight)=%.6e, max_abs_diff("
            "grad_decoder_weight)=%.6e",
            canonical_encoder_type,
            max_recon_max_abs_diff,
            max_grad_encoder_weight_max_abs_diff,
            max_grad_decoder_weight_max_abs_diff,
            )

    return {
        "test"                                 : f"sae_{canonical_encoder_type}",
        "encoder_type"                         : canonical_encoder_type,
        "dtype"                                : dtype_name,
        "device"                               : device or CONFIG.llm.device,
        "d_in"                                 : d_in,
        "d_hidden"                             : d_hidden,
        "batch_size"                           : batch_size,
        "k"                                    : k,
        "topk_aux"                             : topk_aux,
        "topk_apply_relu"                      : topk_apply_relu,
        "variant_count"                        : len(rows),
        "max_recon_max_abs_diff"               : float(max_recon_max_abs_diff),
        "max_recon_mean_abs_diff"              : float(max_recon_mean_abs_diff),
        "max_grad_encoder_weight_max_abs_diff" : float(max_grad_encoder_weight_max_abs_diff),
        "max_grad_encoder_weight_mean_abs_diff": float(max_grad_encoder_weight_mean_abs_diff),
        "max_grad_decoder_weight_max_abs_diff" : float(max_grad_decoder_weight_max_abs_diff),
        "max_grad_decoder_weight_mean_abs_diff": float(max_grad_decoder_weight_mean_abs_diff),
        "max_sparsity_term_max_abs_diff"       : float(max_sparsity_term_max_abs_diff),
        "max_sparsity_term_mean_abs_diff"      : float(max_sparsity_term_mean_abs_diff),
        "max_grad_encoder_bias_max_abs_diff"   : float(max_grad_encoder_bias_max_abs_diff),
        "max_grad_encoder_bias_mean_abs_diff"  : float(max_grad_encoder_bias_mean_abs_diff),
        "max_grad_decoder_bias_max_abs_diff"   : float(max_grad_decoder_bias_max_abs_diff),
        "max_grad_decoder_bias_mean_abs_diff"  : float(max_grad_decoder_bias_mean_abs_diff),
        "results"                              : rows,
        "allclose"                             : allclose,
        }


def run_test_sae_dynamic(**kwargs) -> dict[str, float | bool | str | int | list[dict[str, float | bool | str]]]:
    return _run_test_sae_impl(encoder_type="dynamic", **kwargs)


def run_test_sae_topk(**kwargs) -> dict[str, float | bool | str | int | list[dict[str, float | bool | str]]]:
    return _run_test_sae_impl(encoder_type="topk", **kwargs)
