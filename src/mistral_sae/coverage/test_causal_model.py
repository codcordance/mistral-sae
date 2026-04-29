"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import torch

from mistral_sae.common import Device
from mistral_sae.config import CONFIG
from mistral_sae.coverage._benchmarking import log_model_comparison_table
from mistral_sae.coverage._integration_harness import run_isolated_workload
from mistral_sae.coverage._lm_shared import generate_lm_batch
from mistral_sae.coverage._scenario_artifacts import load_artifact, save_artifact


def run_test_causal_model(
        model_id: str | None = None,
        seq_len: int | None = None,
        batch_size: int | None = None,
        max_new_tokens: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        ) -> dict[str, float]:
    """Compare generated tokens from base conditional and causal Mistral models."""

    model_id = model_id or CONFIG.llm.model_id
    seq_len = seq_len if seq_len is not None else CONFIG.llm.seq_token_len
    batch_size = batch_size if batch_size is not None else CONFIG.llm.batch_size
    max_new_tokens = max_new_tokens if max_new_tokens is not None else CONFIG.coverage.max_new_tokens
    dtype_name = dtype or CONFIG.llm.dtype
    resolved_device = device or CONFIG.llm.device
    input_ids, attention_mask = generate_lm_batch(
            model_id=model_id,
            seq_len=seq_len,
            batch_size=batch_size,
            device="cpu",
            )
    base_batch_artifact = save_artifact({"input_ids": input_ids, "attention_mask": attention_mask})
    causal_batch_artifact = save_artifact({"input_ids": input_ids, "attention_mask": attention_mask})

    base = run_isolated_workload(
            workload="causal_case",
            kwargs={
                "implementation"     : "default",
                "model_id"           : model_id,
                "seq_len"            : seq_len,
                "batch_size"         : batch_size,
                "max_new_tokens"     : max_new_tokens,
                "dtype"              : dtype_name,
                "device"             : resolved_device,
                "batch_artifact_path": base_batch_artifact,
                },
            stream_child_output=True,
            )
    causal = run_isolated_workload(
            workload="causal_case",
            kwargs={
                "implementation"     : "causal",
                "model_id"           : model_id,
                "seq_len"            : seq_len,
                "batch_size"         : batch_size,
                "max_new_tokens"     : max_new_tokens,
                "dtype"              : dtype_name,
                "device"             : resolved_device,
                "batch_artifact_path": causal_batch_artifact,
                },
            stream_child_output=True,
            )

    new_tokens_0 = load_artifact(base["artifact_path"])
    new_tokens_1 = load_artifact(causal["artifact_path"])
    absolute_error_causal_vs_base = (new_tokens_1.to(torch.int64) - new_tokens_0.to(torch.int64)).abs().sum().item()

    rows: list[tuple[str, float, float, str]] = [
        ("default", base["latency_ms"], base["peak_mem_gb"], "-"),
        ("only lm", causal["latency_ms"], causal["peak_mem_gb"], f"{absolute_error_causal_vs_base:.6e}"),
        ]
    log_model_comparison_table(rows)

    return {
        "absolute_error_causal_vs_base": absolute_error_causal_vs_base,
        "dtype"                        : dtype_name,
        "latency_base_ms"              : float(base["latency_ms"]),
        "latency_causal_ms"            : float(causal["latency_ms"]),
        "footprint_base_gb"            : float(base["peak_mem_gb"]),
        "footprint_causal_gb"          : float(causal["peak_mem_gb"]),
        }
