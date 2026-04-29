"""
Shared lightweight type aliases and data containers.
"""

from dataclasses import dataclass

import torch
from pydantic import Field
from typing_extensions import Annotated, Literal, TypeAlias

# Probability used for dataset sampling knobs.
Probability = Annotated[float, Field(ge=0.0, le=1.0)]
# Supported execution devices.
Device = Literal["cuda", "cpu"]
# Attention implementations validated in this project.
SupportedAttentionImplementation = Literal["sdpa", "flash_attention_2"]
# Runtime context wrapper for inference execution.
SupportedContextMode = Literal["no_grad", "inference_mode"]
# torch.compile variants currently supported in benchmarks/model loading.
SupportedCompileVariant = Literal[
    "none",
    "inductor_default",
    "inductor_reduce_overhead",
    "inductor_max_autotune",
    "inductor_max_autotune_cudagraphs",
]
# Allowed precision levels for torch matmul kernels.
SupportedFloat32MatMulPrecision = Literal["highest", "high", "medium"]

SupportedEncoderKernel: TypeAlias = Literal["gather", "scatter"]
SupportedEncoderType: TypeAlias = Literal["dynamic", "topk"]
SupportedEncoderImpl: TypeAlias = SupportedEncoderKernel | Literal["torch"]
SupportedDecoderImpl: TypeAlias = Literal["torch", "bag", "gather"]


@dataclass(frozen=True)
class COORepr:
    idxB: torch.Tensor
    idxH: torch.Tensor
    act: torch.Tensor


def parse_dtype(dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    s = str(dtype).lower()
    if s in ("fp32", "float32", "torch.float32"):
        return torch.float32
    if s in ("bf16", "bfloat16", "torch.bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16", "half", "torch.float16"):
        return torch.float16
    raise ValueError(f"Unsupported dtype: {dtype}")
