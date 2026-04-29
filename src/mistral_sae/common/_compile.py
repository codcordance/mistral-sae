"""
@author Concordance / Rémy SIAHAAN
"""

from contextlib import AbstractContextManager
from dataclasses import dataclass

import torch
from typing_extensions import Any, Callable

from mistral_sae.common._typing import (
    Device,
    SupportedAttentionImplementation,
    SupportedCompileVariant,
    SupportedContextMode,
    SupportedFloat32MatMulPrecision,
    )


@dataclass(frozen=True)
class CompileSpec:
    """One compile run specification for benchmark matrices."""

    variant: SupportedCompileVariant
    fullgraph: bool | None


def compile_kwargs(variant: SupportedCompileVariant) -> dict:
    """Return torch.compile kwargs for a given compile variant."""
    if variant == "inductor_default":
        return {"backend": "inductor"}
    if variant == "inductor_reduce_overhead":
        return {"backend": "inductor", "mode": "reduce-overhead"}
    if variant == "inductor_max_autotune":
        return {"backend": "inductor", "mode": "max-autotune-no-cudagraphs"}
    if variant == "inductor_max_autotune_cudagraphs":
        return {"backend": "inductor", "options": {"max_autotune": True, "triton.cudagraphs": True}}
    raise ValueError(f"Unsupported compile variant: {variant}")


def context_factory(mode: SupportedContextMode) -> Callable[[], AbstractContextManager]:
    """Map a context mode to its torch context manager factory."""
    if mode == "no_grad":
        return torch.no_grad
    return torch.inference_mode


def is_cuda_device(device: Device | str) -> bool:
    """Return True when `device` targets CUDA and CUDA is available."""
    return str(device).startswith("cuda") and torch.cuda.is_available()


def apply_float32_matmul_precision(float32_matmul_precision: SupportedFloat32MatMulPrecision) -> None:
    """Apply the configured float32 matmul precision to torch runtime."""
    torch.set_float32_matmul_precision(float32_matmul_precision)


def prepare_compile_runtime(float32_matmul_precision: SupportedFloat32MatMulPrecision) -> None:
    """Reset torch dynamo state and apply matmul precision before compiling."""
    # noinspection PyProtectedMember
    torch._dynamo.reset()
    apply_float32_matmul_precision(float32_matmul_precision)


def compile_with_variant(
        target: Any,
        *,
        compile_variant: SupportedCompileVariant,
        fullgraph: bool,
        float32_matmul_precision: SupportedFloat32MatMulPrecision,
        prepare_runtime: Callable[[SupportedFloat32MatMulPrecision], None] | None = None,
        ) -> Any:
    """Compile a callable/module according to project compile presets."""
    if compile_variant == "none":
        return target
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is not available in this runtime.")
    prepare_fn = prepare_runtime or prepare_compile_runtime
    prepare_fn(float32_matmul_precision)
    kwargs = compile_kwargs(compile_variant)
    kwargs["fullgraph"] = fullgraph
    return torch.compile(target, **kwargs)


def is_unsupported_attention_fullgraph_combo(
        attn_implementation: SupportedAttentionImplementation,
        fullgraph: bool,
        ) -> bool:
    """Return True when using flash_attention_2 with fullgraph=True."""
    return attn_implementation == "flash_attention_2" and fullgraph


def iter_compile_specs(
        compile_variants: tuple[SupportedCompileVariant, ...],
        fullgraph_values: tuple[bool, ...],
        ) -> list[CompileSpec]:
    """Build the compile-spec matrix from compile variants and fullgraph options."""
    specs: list[CompileSpec] = []
    for variant in compile_variants:
        if variant == "none":
            specs.append(CompileSpec(variant=variant, fullgraph=None))
            continue
        for fullgraph in fullgraph_values:
            specs.append(CompileSpec(variant=variant, fullgraph=fullgraph))
    return specs


def tokens_activations_per_second(seq_len: int, batch_size: int, latency_ms: float) -> float:
    """Compute throughput in token activations/second from latency in milliseconds."""
    if latency_ms <= 0:
        return float("inf")
    return (seq_len * batch_size * 1000.0) / latency_ms
