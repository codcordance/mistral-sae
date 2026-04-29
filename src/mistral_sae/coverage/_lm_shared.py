"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import torch
from transformers.tokenization_mistral_common import MistralCommonBackend
from typing_extensions import Any, Callable, cast

from mistral_sae.common import Device, is_cuda_device, parse_dtype
from mistral_sae.config import CONFIG
from mistral_sae.coverage._benchmarking import (
    generate_batch,
    get_model_vram_footprint,
    offload_model,
    time_ms,
    )


def resolve_lm_workload_args(
        *,
        model_id: str | None,
        seq_len: int | None,
        batch_size: int | None,
        dtype: str | None,
        device: Device | None,
        ) -> dict[str, Any]:
    resolved_model_id = model_id or CONFIG.llm.model_id
    resolved_seq_len = seq_len if seq_len is not None else CONFIG.llm.seq_token_len
    resolved_batch_size = batch_size if batch_size is not None else CONFIG.llm.batch_size
    dtype_name = dtype or CONFIG.llm.dtype
    resolved_device = cast(Device, device or CONFIG.llm.device)
    return {
        "model_id"   : resolved_model_id,
        "seq_len"    : resolved_seq_len,
        "batch_size" : resolved_batch_size,
        "dtype_name" : dtype_name,
        "device"     : resolved_device,
        "model_dtype": parse_dtype(dtype_name),
        "use_cuda"   : is_cuda_device(resolved_device),
        }


def generate_lm_batch(*, model_id: str, seq_len: int, batch_size: int, device: Device):
    tokenizer = MistralCommonBackend.from_pretrained(model_id)
    return generate_batch(tokenizer, seq_len, batch_size, device=device)


def run_lm_model_step(
        *,
        model_cls,
        model_id: str,
        model_dtype: torch.dtype,
        device: Device,
        run_label: str,
        measure_fn: Callable,
        measure_args: tuple[Any, ...],
        output_to_cpu: Callable[[Any], Any],
        use_cuda: bool,
        from_pretrained_kwargs: dict[str, Any] | None = None,
        ) -> tuple[Any, float, float]:
    model = model_cls.from_pretrained(model_id, dtype=model_dtype, **(from_pretrained_kwargs or {})).to(device=device)
    model.eval()
    with torch.inference_mode():
        out, latency_ms = time_ms(measure_fn, model, *measure_args, use_cuda=use_cuda)
    projected = output_to_cpu(out)
    footprint_gb = get_model_vram_footprint(model)

    offload_model(model, device)
    return projected, float(latency_ms), float(footprint_gb)
