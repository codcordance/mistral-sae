"""
Benchmark/runtime helpers used by coverage workloads.
"""

from __future__ import annotations

import argparse
import gc
import time
from dataclasses import dataclass

import torch
from datasets import load_dataset, tqdm
from typing_extensions import Any, Callable, cast

from mistral_sae.common import (
    Device,
    SupportedAttentionImplementation,
    SupportedCompileVariant,
    SupportedContextMode,
    SupportedFloat32MatMulPrecision,
    apply_float32_matmul_precision,
    compile_with_variant,
    context_factory,
    is_cuda_device,
    parse_dtype,
    tokens_activations_per_second,
    )
from mistral_sae.config import CONFIG
from mistral_sae.lm.modeling_lm_mistral3 import SlicedMistral3ForCausalLM
from mistral_sae.logging import logger

DEFAULT_BENCH_NUM_ITERS = 30
DEFAULT_BENCH_NUM_WARMUP_ITERS = 3
DEFAULT_BENCH_MAX_NEW_TOKENS = 3
DEFAULT_BENCH_STREAM_DATASET = True
DEFAULT_BENCH_LEAVE_TQDM = True
DEFAULT_BENCH_CLEANUP_MEMORY = True


@dataclass(frozen=True)
class LMBenchRuntime:
    model_id: str
    max_layer: int
    dtype_name: str
    model_dtype: torch.dtype
    device: Device
    iters: int
    warmup: int
    use_cuda_events: bool
    tokenizer: Any


def resolve_lm_bench_runtime(
        *,
        model_id: str | None,
        max_layer: int | None,
        dtype: str | None,
        device: Device | None,
        iters: int | None,
        warmup: int | None,
        tokenizer_loader: Callable[[str], Any],
        ) -> LMBenchRuntime:
    apply_float32_matmul_precision(CONFIG.compilation.float32_matmul_precision)

    resolved_model_id = model_id or CONFIG.llm.model_id
    resolved_max_layer = max_layer if max_layer is not None else CONFIG.llm.sae_layer
    resolved_dtype_name = dtype or CONFIG.llm.dtype
    resolved_device = cast(Device, device or CONFIG.llm.device)
    resolved_iters = iters if iters is not None else CONFIG.coverage.num_iters
    resolved_warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters

    return LMBenchRuntime(
            model_id=resolved_model_id,
            max_layer=resolved_max_layer,
            dtype_name=resolved_dtype_name,
            model_dtype=parse_dtype(resolved_dtype_name),
            device=resolved_device,
            iters=resolved_iters,
            warmup=resolved_warmup,
            use_cuda_events=is_cuda_device(resolved_device),
            tokenizer=tokenizer_loader(resolved_model_id),
            )


def parse_csv_int_tuple(raw: str) -> tuple[int, ...]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected a comma-separated list of integers.")
    try:
        return tuple(int(value) for value in values)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer list: {raw}") from exc


def log_model_comparison_table(
        rows: list[tuple[str, float, float, str]],
        *,
        implementation_width: int = 18,
        ) -> None:
    implementation_width = max(implementation_width, len("implementation"))
    table_lines = [
        f"{'implementation':<{implementation_width}} |   latency (ms) | peak memory (GB) | absolute error vs baseline",
        f"{'-' * implementation_width}-+-{'-' * 14}-+-{'-' * 16}-+-{'-' * 26}",
        ]
    for name, latency_ms, footprint_gb, error_vs_base in rows:
        implementation = name.replace("_", " ")
        table_lines.append(
                f"{implementation:<{implementation_width}} | {latency_ms:>14.3f} | {footprint_gb:>16.3f} | "
                f"{error_vs_base:>26}"
                )
    logger.info("Comparison table:\n%s", "\n".join(table_lines))


def reset_runtime_peak_memory(device: Device | str) -> None:
    if is_cuda_device(device):
        torch.cuda.reset_peak_memory_stats()


def synchronize_runtime(device: Device | str) -> None:
    if is_cuda_device(device):
        torch.cuda.synchronize()


def runtime_allocated_memory_gb(device: Device | str) -> float:
    if is_cuda_device(device):
        return float(torch.cuda.memory_allocated() / 1e9)
    return 0.0


def runtime_peak_memory_gb(device: Device | str) -> float:
    if is_cuda_device(device):
        return float(torch.cuda.max_memory_allocated() / 1e9)
    return 0.0


def runtime_incremental_peak_memory_gb(
        device: Device | str,
        *,
        baseline_allocated_gb: float,
        ) -> float:
    return max(0.0, runtime_peak_memory_gb(device) - baseline_allocated_gb)


def runtime_reserved_memory_gb(device: Device | str) -> float:
    if is_cuda_device(device):
        return float(torch.cuda.memory_reserved() / 1e9)
    return 0.0


def runtime_memory_state_gb(device: Device | str) -> dict[str, float]:
    return {
        "allocated_gb": runtime_allocated_memory_gb(device),
        "reserved_gb" : runtime_reserved_memory_gb(device),
        "peak_gb"     : runtime_peak_memory_gb(device),
        }


def log_runtime_memory_state(device: Device | str, label: str) -> dict[str, float]:
    state = runtime_memory_state_gb(device)
    logger.info(
            "%s -> allocated_gb=%.3f, reserved_gb=%.3f, peak_gb=%.3f",
            label,
            state["allocated_gb"],
            state["reserved_gb"],
            state["peak_gb"],
            )
    return state


def release_runtime_memory(device: Device | str, *, cleanup_memory: bool = True) -> dict[str, float]:
    synchronize_runtime(device)
    gc.collect()
    if cleanup_memory and is_cuda_device(device):
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        synchronize_runtime(device)
    return runtime_memory_state_gb(device)


def offload_model(model: Any, device: Device | str) -> None:
    if hasattr(model, "zero_grad"):
        model.zero_grad(set_to_none=True)
    if is_cuda_device(device) and hasattr(model, "to"):
        model.to(device="cpu")
        synchronize_runtime(device)


def pause_for_vram_settle(
        device: Device | str,
        *,
        seconds: float,
        label: str,
        cleanup_memory: bool = True,
        ) -> dict[str, float]:
    if not is_cuda_device(device) or seconds <= 0:
        release_runtime_memory(device, cleanup_memory=cleanup_memory)
        reset_runtime_peak_memory(device)
        return runtime_memory_state_gb(device)
    logger.info("%s -> releasing runtime memory and sleeping %.1f seconds.", label, seconds)
    release_runtime_memory(device, cleanup_memory=cleanup_memory)
    time.sleep(seconds)
    release_runtime_memory(device, cleanup_memory=cleanup_memory)
    reset_runtime_peak_memory(device)
    return runtime_memory_state_gb(device)


def prepare_runtime_for_model_load(
        device: Device | str,
        *,
        label: str,
        pause_seconds: float = 0.0,
        cleanup_memory: bool = True,
        ) -> dict[str, float]:
    if pause_seconds > 0:
        pause_for_vram_settle(
                device,
                seconds=pause_seconds,
                label=label,
                cleanup_memory=cleanup_memory,
                )
    else:
        release_runtime_memory(device, cleanup_memory=cleanup_memory)
        reset_runtime_peak_memory(device)
    reset_runtime_peak_memory(device)
    return log_runtime_memory_state(device, label=label)


def average_step_latency_ms(
        step_fn: Callable[[], Any],
        *,
        iters: int,
        warmup: int,
        use_cuda_events: bool,
        ) -> float:
    if use_cuda_events:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        for _ in range(warmup):
            step_fn()
        torch.cuda.synchronize()

        start.record()
        for _ in range(iters):
            step_fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end)) / float(iters)

    for _ in range(warmup):
        step_fn()

    t0 = time.perf_counter()
    for _ in range(iters):
        step_fn()
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / float(iters)


def generate_batch(
        tokenizer,
        seq_len: int,
        batch_size: int,
        device: Device = "cuda",
        stream_dataset: bool | None = None,
        mimic_padding: bool = False,
        pad_prob: float = 0.5,
        pad_len: int | None = None,
        ):
    stream_dataset = CONFIG.coverage.stream_dataset if stream_dataset is None else stream_dataset
    if not hasattr(generate_batch, "iterator"):
        dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=stream_dataset)
        if stream_dataset:
            generate_batch.iterator = iter(dataset.shuffle(buffer_size=1000))
        else:
            generate_batch.iterator = iter(dataset.shuffle(seed=42))

    input_ids_list = []
    for _ in range(batch_size):
        text_buffer = ""
        while len(text_buffer) < seq_len * 10:
            try:
                sample = next(generate_batch.iterator)
                text_buffer += sample["text"] + "\n\n"
            except StopIteration:
                dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=stream_dataset)
                if stream_dataset:
                    generate_batch.iterator = iter(dataset.shuffle(buffer_size=1000))
                else:
                    generate_batch.iterator = iter(dataset.shuffle(seed=42))

        tokenized = tokenizer.encode(text_buffer, return_tensors="pt")
        input_ids_list.append(tokenized[:, :seq_len])

    input_ids = torch.cat(input_ids_list, dim=0).to(device)
    attention_mask = torch.ones_like(input_ids).to(device)

    if mimic_padding:
        if pad_len is None:
            pad_len = seq_len // 10
        for i in range(batch_size):
            if torch.rand(1).item() <= pad_prob:
                num_zeros = torch.randint(1, pad_len + 1, (1,)).item()
                attention_mask[i, :num_zeros] = 0

    return input_ids, attention_mask


def time_ms(func, *args, use_cuda_events: bool | None = None, use_cuda: bool | None = None):
    if use_cuda_events is None:
        use_cuda_events = use_cuda if use_cuda is not None else torch.cuda.is_available()
    if use_cuda_events and torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = func(*args)
        end.record()
        torch.cuda.synchronize()
        return result, start.elapsed_time(end)

    t0 = time.perf_counter()
    result = func(*args)
    return result, (time.perf_counter() - t0) * 1000.0


def generate_next_tokens(model, input_ids, attention_mask, max_new_tokens: int | None = None):
    max_new_tokens = max_new_tokens if max_new_tokens is not None else CONFIG.coverage.max_new_tokens
    return model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            do_sample=False,
            )


def generate_with_hidden_states(model, input_ids, attention_mask):
    return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            )


def generate_wout_hidden_states(model, input_ids, attention_mask):
    return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=False,
            )


def bench_latency(
        tokenizer,
        model,
        generation_function,
        seq_len: int,
        batch_size: int,
        mimic_padding: bool = False,
        pad_prob: float = 0.5,
        pad_len: int | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        use_cuda_events: bool | None = None,
        leave_tqdm: bool | None = None,
        stream_dataset: bool | None = None,
        ):
    iters = iters if iters is not None else CONFIG.coverage.num_iters
    warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    leave_tqdm = CONFIG.coverage.leave_tqdm if leave_tqdm is None else leave_tqdm
    stream_dataset = CONFIG.coverage.stream_dataset if stream_dataset is None else stream_dataset
    if use_cuda_events is None:
        use_cuda_events = torch.cuda.is_available() and str(getattr(model, "device", "")).startswith("cuda")

    for _ in tqdm(range(warmup), desc="Warmup", leave=leave_tqdm, disable=not leave_tqdm):
        input_ids, attention_mask = generate_batch(
                tokenizer,
                seq_len,
                batch_size,
                device=model.device,
                stream_dataset=stream_dataset,
                mimic_padding=mimic_padding,
                pad_prob=pad_prob,
                pad_len=pad_len,
                )
        generation_function(model, input_ids, attention_mask)

    total_elapsed = 0.0
    for _ in tqdm(range(iters), desc="Profiling", leave=leave_tqdm, disable=not leave_tqdm):
        input_ids, attention_mask = generate_batch(
                tokenizer,
                seq_len,
                batch_size,
                device=model.device,
                stream_dataset=stream_dataset,
                mimic_padding=mimic_padding,
                pad_prob=pad_prob,
                pad_len=pad_len,
                )
        _, elapsed_ms = time_ms(
                generation_function,
                model,
                input_ids,
                attention_mask,
                use_cuda_events=use_cuda_events,
                )
        total_elapsed += elapsed_ms

    if iters <= 0:
        return 0.0
    return total_elapsed / iters


def get_model_vram_footprint(model, factor: int = 1000 ** 3):
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / factor


def bench_load_sliced_model(
        model_id: str,
        dtype: torch.dtype,
        device: Device,
        max_layer: int,
        attn_implementation: SupportedAttentionImplementation,
        ) -> SlicedMistral3ForCausalLM:
    model = SlicedMistral3ForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            max_layer=max_layer,
            attn_implementation=attn_implementation,
            ).to(device=device)
    model.eval()
    return model


def bench_run_single_case(
        *,
        model_id: str,
        dtype: torch.dtype,
        device: Device,
        max_layer: int,
        attn_implementation: SupportedAttentionImplementation,
        context_mode: SupportedContextMode,
        compile_variant: SupportedCompileVariant,
        fullgraph: bool,
        tokenizer,
        seq_len: int,
        batch_size: int,
        generation_function: Callable,
        mimic_padding: bool,
        pad_prob: float,
        pad_len: int | None,
        iters: int,
        warmup: int,
        use_cuda_events: bool,
        float32_matmul_precision: SupportedFloat32MatMulPrecision,
        cleanup_memory: bool | None = None,
        ) -> dict[str, Any]:
    cleanup_memory = CONFIG.coverage.cleanup_memory if cleanup_memory is None else cleanup_memory
    run_context = context_factory(context_mode)
    model = None
    try:
        baseline_state = prepare_runtime_for_model_load(
                device,
                label="Memory before load",
                pause_seconds=0.0,
                cleanup_memory=cleanup_memory,
                )
        model = bench_load_sliced_model(
                model_id=model_id,
                dtype=dtype,
                device=device,
                max_layer=max_layer,
                attn_implementation=attn_implementation,
                )
        model = compile_with_variant(
                model,
                compile_variant=compile_variant,
                fullgraph=fullgraph,
                float32_matmul_precision=float32_matmul_precision,
                )

        reset_runtime_peak_memory(device)
        with run_context():
            latency_ms = bench_latency(
                    tokenizer=tokenizer,
                    model=model,
                    generation_function=generation_function,
                    seq_len=seq_len,
                    batch_size=batch_size,
                    mimic_padding=mimic_padding,
                    pad_prob=pad_prob,
                    pad_len=pad_len,
                    iters=iters,
                    warmup=warmup,
                    use_cuda_events=use_cuda_events,
                    )

        throughput = tokens_activations_per_second(seq_len, batch_size, latency_ms)
        peak_mem_gb = runtime_incremental_peak_memory_gb(
                device,
                baseline_allocated_gb=baseline_state["allocated_gb"],
                )
        return {
            "context"                 : context_mode,
            "attn_implementation"     : attn_implementation,
            "compile_variant"         : compile_variant,
            "fullgraph"               : fullgraph,
            "seq_len"                 : seq_len,
            "batch_size"              : batch_size,
            "latency_ms"              : float(latency_ms),
            "tokens_activations_per_s": float(throughput),
            "peak_mem_gb"             : float(peak_mem_gb),
            "status"                  : "ok",
            "error"                   : None,
            }
    except Exception as exc:
        return {
            "context"                 : context_mode,
            "attn_implementation"     : attn_implementation,
            "compile_variant"         : compile_variant,
            "fullgraph"               : fullgraph,
            "seq_len"                 : seq_len,
            "batch_size"              : batch_size,
            "latency_ms"              : float("nan"),
            "tokens_activations_per_s": float("nan"),
            "peak_mem_gb"             : float("nan"),
            "status"                  : "error",
            "error"                   : str(exc),
            }
    finally:
        gc.collect()
        if use_cuda_events and torch.cuda.is_available():
            release_runtime_memory(device, cleanup_memory=cleanup_memory)


__all__ = [
    "LMBenchRuntime",
    "average_step_latency_ms",
    "DEFAULT_BENCH_CLEANUP_MEMORY",
    "DEFAULT_BENCH_LEAVE_TQDM",
    "DEFAULT_BENCH_MAX_NEW_TOKENS",
    "DEFAULT_BENCH_NUM_ITERS",
    "DEFAULT_BENCH_NUM_WARMUP_ITERS",
    "DEFAULT_BENCH_STREAM_DATASET",
    "bench_run_single_case",
    "generate_batch",
    "generate_next_tokens",
    "generate_with_hidden_states",
    "generate_wout_hidden_states",
    "get_model_vram_footprint",
    "log_model_comparison_table",
    "log_runtime_memory_state",
    "offload_model",
    "parse_csv_int_tuple",
    "prepare_runtime_for_model_load",
    "release_runtime_memory",
    "reset_runtime_peak_memory",
    "resolve_lm_bench_runtime",
    "runtime_incremental_peak_memory_gb",
    "time_ms",
    ]
