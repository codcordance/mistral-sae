"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from mistral_sae.common import Device
from mistral_sae.config import CONFIG
from mistral_sae.coverage._benchmarking import log_model_comparison_table
from mistral_sae.coverage._integration_harness import run_isolated_workload
from mistral_sae.coverage._lm_shared import generate_lm_batch
from mistral_sae.coverage._scenario_artifacts import load_artifact, save_artifact


def run_test_sliced_model(
        model_id: str | None = None,
        seq_len: int | None = None,
        batch_size: int | None = None,
        max_layer: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        ) -> dict[str, float]:
    """Compare hidden states from full causal and sliced causal Mistral models."""

    model_id = model_id or CONFIG.llm.model_id
    seq_len = seq_len if seq_len is not None else CONFIG.llm.seq_token_len
    batch_size = batch_size if batch_size is not None else CONFIG.llm.batch_size
    max_layer = max_layer if max_layer is not None else CONFIG.llm.sae_layer
    dtype_name = dtype or CONFIG.llm.dtype
    resolved_device = device or CONFIG.llm.device
    input_ids, attention_mask = generate_lm_batch(
            model_id=model_id,
            seq_len=seq_len,
            batch_size=batch_size,
            device="cpu",
            )
    batch_payload = {"input_ids": input_ids, "attention_mask": attention_mask}
    base_batch_artifact = save_artifact(batch_payload)
    causal_batch_artifact = save_artifact(batch_payload)
    sliced_batch_artifact = save_artifact(batch_payload)

    base = run_isolated_workload(
            workload="sliced_case",
            kwargs={
                "implementation"     : "default",
                "model_id"           : model_id,
                "seq_len"            : seq_len,
                "batch_size"         : batch_size,
                "max_layer"          : max_layer,
                "dtype"              : dtype_name,
                "device"             : resolved_device,
                "batch_artifact_path": base_batch_artifact,
                },
            stream_child_output=True,
            )
    causal = run_isolated_workload(
            workload="sliced_case",
            kwargs={
                "implementation"     : "causal",
                "model_id"           : model_id,
                "seq_len"            : seq_len,
                "batch_size"         : batch_size,
                "max_layer"          : max_layer,
                "dtype"              : dtype_name,
                "device"             : resolved_device,
                "batch_artifact_path": causal_batch_artifact,
                },
            stream_child_output=True,
            )
    sliced = run_isolated_workload(
            workload="sliced_case",
            kwargs={
                "implementation"     : "sliced",
                "model_id"           : model_id,
                "seq_len"            : seq_len,
                "batch_size"         : batch_size,
                "max_layer"          : max_layer,
                "dtype"              : dtype_name,
                "device"             : resolved_device,
                "batch_artifact_path": sliced_batch_artifact,
                },
            stream_child_output=True,
            )

    hidden_states_0 = load_artifact(base["artifact_path"])
    hidden_states_1 = load_artifact(causal["artifact_path"])
    hidden_states_2 = load_artifact(sliced["artifact_path"])

    absolute_error_causal_vs_base = (hidden_states_1 - hidden_states_0).abs().sum().item()
    absolute_error_sliced_vs_base = (hidden_states_2 - hidden_states_0).abs().sum().item()

    rows: list[tuple[str, float, float, str]] = [
        ("default", base["latency_ms"], base["peak_mem_gb"], "-"),
        ("only lm", causal["latency_ms"], causal["peak_mem_gb"], f"{absolute_error_causal_vs_base:.6e}"),
        ("sliced lm", sliced["latency_ms"], sliced["peak_mem_gb"], f"{absolute_error_sliced_vs_base:.6e}"),
        ]
    log_model_comparison_table(rows)

    return {
        "absolute_error_causal_vs_base": absolute_error_causal_vs_base,
        "absolute_error_sliced_vs_base": absolute_error_sliced_vs_base,
        "dtype"                        : dtype_name,
        "latency_base_ms"              : float(base["latency_ms"]),
        "latency_causal_ms"            : float(causal["latency_ms"]),
        "latency_sliced_ms"            : float(sliced["latency_ms"]),
        "footprint_base_gb"            : float(base["peak_mem_gb"]),
        "footprint_causal_gb"          : float(causal["peak_mem_gb"]),
        "footprint_sliced_gb"          : float(sliced["peak_mem_gb"]),
        }
