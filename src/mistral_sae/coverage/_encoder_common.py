"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from typing_extensions import Any, cast

from mistral_sae.common import Device, is_cuda_device, parse_dtype
from mistral_sae.config import CONFIG


def actual_use_cuda_events(device: Device) -> bool:
    return str(device).startswith("cuda") and torch.cuda.is_available()


def clone_optional_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor.detach().cpu().clone()


def clone_input_to_device(x_cpu: torch.Tensor, device: Device) -> torch.Tensor:
    return x_cpu.to(device=device)


def forward_autocast_context(
        device_type: str,
        *,
        autocast_enabled: bool,
        autocast_dtype: torch.dtype,
        ):
    if not autocast_enabled:
        return nullcontext()
    if device_type != "cuda" or not torch.cuda.is_available():
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=autocast_dtype)


def resolve_encoder_runtime(
        *,
        dtype: str,
        device: Device | None,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, Any]:
    resolved_device = cast(Device, device or CONFIG.llm.device)
    resolved_dtype = parse_dtype(dtype)
    resolved_model_dtype = parse_dtype(master_weights_dtype or CONFIG.mixed_precision.master_weights_dtype)
    resolved_autocast_enabled = (
        CONFIG.mixed_precision.forward_autocast_enabled
        if forward_autocast_enabled is None else forward_autocast_enabled
    )
    resolved_autocast_dtype = parse_dtype(forward_autocast_dtype or CONFIG.mixed_precision.forward_autocast_dtype)
    return {
        "device"          : resolved_device,
        "input_dtype"     : resolved_dtype,
        "model_dtype"     : resolved_model_dtype,
        "autocast_enabled": resolved_autocast_enabled,
        "autocast_dtype"  : resolved_autocast_dtype,
        "use_cuda_events" : actual_use_cuda_events(resolved_device),
        "is_cuda_device"  : is_cuda_device(resolved_device),
        }
