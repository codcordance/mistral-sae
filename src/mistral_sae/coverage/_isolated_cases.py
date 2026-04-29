"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import math
import tempfile

import torch
from transformers import Mistral3ForConditionalGeneration
from transformers.tokenization_mistral_common import MistralCommonBackend
from typing_extensions import Any, Callable, cast

from mistral_sae.common import Device, compile_with_variant, is_cuda_device
from mistral_sae.config import CONFIG, configuration
from mistral_sae.coverage._benchmarking import (average_step_latency_ms, bench_run_single_case, generate_next_tokens,
                                                generate_with_hidden_states, generate_wout_hidden_states, offload_model,
                                                reset_runtime_peak_memory, resolve_lm_bench_runtime,
                                                runtime_incremental_peak_memory_gb, time_ms)
from mistral_sae.coverage._common import log_workload_start, prepare_workload_runtime, release_workload_runtime
from mistral_sae.coverage._encoder_common import clone_optional_tensor, forward_autocast_context, \
    resolve_encoder_runtime
from mistral_sae.coverage._lm_shared import generate_lm_batch, resolve_lm_workload_args, run_lm_model_step
from mistral_sae.coverage._scenario_artifacts import load_artifact, save_artifact
from mistral_sae.decoders import BagDecoder, SparseDecoder, SparseDecoderOutput, TorchDecoder
from mistral_sae.encoders import DynamicEncoderOutput, DynamicSparseEncoder, TopKEncoderOutput, TopKSparseEncoder, \
    TorchDynamicSparseEncoder, TorchTopKSparseEncoder
from mistral_sae.lm.modeling_lm_mistral3 import Mistral3ForCausalLM, SlicedMistral3ForCausalLM
from mistral_sae.logging import logger
from mistral_sae.sae import SAE, SAETrainer, latest_sae_checkpoint_path, list_sae_checkpoints


def _cpu_lm_batch(*, model_id: str, seq_len: int, batch_size: int) -> dict[str, torch.Tensor]:
    input_ids, attention_mask = generate_lm_batch(
            model_id=model_id,
            seq_len=seq_len,
            batch_size=batch_size,
            device="cpu",
            )
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def _run_encoder_forward_backward(
        model,
        x: torch.Tensor,
        loss_fn: Callable,
        *,
        autocast_enabled: bool,
        autocast_dtype: torch.dtype,
        ):
    model.zero_grad(set_to_none=True)
    with forward_autocast_context(
            x.device.type,
            autocast_enabled=autocast_enabled,
            autocast_dtype=autocast_dtype,
            ):
        out = model(x)
        loss = loss_fn(out)
    loss.backward()
    loss_value = float(loss.detach().item())
    return out, loss_value


def _initialize_linear_parameters(model, *, d_in: int, d_out: int, seed: int, bias_mode: str) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    bound = 1.0 / (d_in ** 0.5)
    with torch.no_grad():
        weight = torch.empty((d_out, d_in), device="cpu", dtype=model.weight.dtype)
        weight.uniform_(-bound, bound, generator=generator)
        model.weight.copy_(weight.to(device=model.weight.device))
        if model.bias is not None:
            if bias_mode == "dynamic":
                model.bias.copy_((-1.5 * torch.ones_like(model.bias)).to(device=model.bias.device))
            else:
                bias = torch.empty((d_out,), device="cpu", dtype=model.bias.dtype)
                bias.uniform_(-bound, bound, generator=generator)
                model.bias.copy_(bias.to(device=model.bias.device))


def _make_dynamic_model(
        *,
        implementation: str,
        d_in: int,
        d_out: int,
        device: Device,
        model_dtype: torch.dtype,
        seed: int,
        ):
    if implementation == "gather":
        model = DynamicSparseEncoder(d_in, d_out, kernel="gather", device=device, dtype=model_dtype)
    else:
        model = TorchDynamicSparseEncoder(d_in, d_out, device=device, dtype=model_dtype)
    _initialize_linear_parameters(model, d_in=d_in, d_out=d_out, seed=seed, bias_mode="dynamic")
    return model


def _make_topk_model(
        *,
        implementation: str,
        d_in: int,
        d_out: int,
        k: int,
        device: Device,
        model_dtype: torch.dtype,
        seed: int,
        ):
    if implementation == "gather":
        model = TopKSparseEncoder(d_in, d_out, k, kernel="gather", device=device, dtype=model_dtype)
    elif implementation == "scatter":
        model = TopKSparseEncoder(d_in, d_out, k, kernel="scatter", device=device, dtype=model_dtype)
    else:
        model = TorchTopKSparseEncoder(d_in, d_out, k, device=device, dtype=model_dtype)
    _initialize_linear_parameters(model, d_in=d_in, d_out=d_out, seed=seed, bias_mode="topk")
    return model


def _encoder_artifact_payload(*, out, model) -> dict[str, Any]:
    return {
        "torch"      : out.to_dense().cpu(),
        "grad_weight": model.weight.grad.detach().cpu().clone(),
        "grad_bias"  : clone_optional_tensor(model.bias.grad if model.bias is not None else None),
        }


def _random_sparse_batch(
        *,
        batch_size: int,
        dimension: int,
        max_points: int,
        min_points: int,
        generator: torch.Generator,
        device: Device,
        dtype: torch.dtype,
        ) -> DynamicEncoderOutput:
    if not (0 <= min_points <= max_points <= dimension):
        raise ValueError("Require 0 <= min_points <= max_points <= dimension")

    n_points_per_batch = torch.randint(
            min_points,
            max_points + 1,
            (batch_size,),
            generator=generator,
            device=device,
            )
    total_points = int(n_points_per_batch.sum().item())
    if total_points == 0:
        empty_idx = torch.empty(0, device=device, dtype=torch.long)
        empty_act = torch.empty(0, device=device, dtype=dtype)
        return DynamicEncoderOutput(batch_size, dimension, empty_idx, empty_idx, empty_act)

    k_max = int(n_points_per_batch.max().item())
    idx_h_bk = torch.empty((batch_size, k_max), device=device, dtype=torch.long)

    for k in range(k_max):
        candidate = torch.randint(dimension, (batch_size,), generator=generator, device=device)
        if k > 0:
            duplicates = (idx_h_bk[:, :k] == candidate.unsqueeze(1)).any(dim=1)
            while bool(duplicates.any()):
                replacements = torch.randint(
                        dimension,
                        (int(duplicates.sum().item()),),
                        generator=generator,
                        device=device,
                        )
                candidate[duplicates] = replacements
                duplicates = (idx_h_bk[:, :k] == candidate.unsqueeze(1)).any(dim=1)
        idx_h_bk[:, k] = candidate

    act_bk = torch.rand((batch_size, k_max), generator=generator, device=device, dtype=dtype)
    active_mask = torch.arange(k_max, device=device).unsqueeze(0) < n_points_per_batch.unsqueeze(1)
    idx_b = torch.arange(batch_size, device=device, dtype=torch.long).repeat_interleave(n_points_per_batch)
    idx_h = idx_h_bk[active_mask]
    act = act_bk[active_mask]
    if idx_b.numel() > 1 and bool((idx_b[1:] < idx_b[:-1]).any()):
        raise RuntimeError("_random_sparse_batch expected idx_b sorted by batch.")

    return DynamicEncoderOutput(
            batch_size=batch_size,
            dimension=dimension,
            idxB=idx_b,
            idxH=idx_h,
            act=act,
            )


def _random_topk_batch(
        *,
        batch_size: int,
        dimension: int,
        points_per_sample: int,
        generator: torch.Generator,
        device: Device,
        dtype: torch.dtype,
        ) -> TopKEncoderOutput:
    if not (0 < points_per_sample <= dimension):
        raise ValueError("Require 0 < points_per_sample <= dimension")

    idx_h_bk = torch.empty((batch_size, points_per_sample), device=device, dtype=torch.long)
    for k in range(points_per_sample):
        candidate = torch.randint(dimension, (batch_size,), generator=generator, device=device)
        if k > 0:
            duplicates = (idx_h_bk[:, :k] == candidate.unsqueeze(1)).any(dim=1)
            while bool(duplicates.any()):
                replacements = torch.randint(
                        dimension,
                        (int(duplicates.sum().item()),),
                        generator=generator,
                        device=device,
                        )
                candidate[duplicates] = replacements
                duplicates = (idx_h_bk[:, :k] == candidate.unsqueeze(1)).any(dim=1)
        idx_h_bk[:, k] = candidate

    act_bk = torch.rand((batch_size, points_per_sample), generator=generator, device=device, dtype=dtype)
    return TopKEncoderOutput(
            batch_size=batch_size,
            dimension=dimension,
            idx_BK=idx_h_bk,
            act_BK=act_bk,
            )


def _topk_to_dynamic_output(x_topk: TopKEncoderOutput) -> DynamicEncoderOutput:
    x_coo = x_topk.to_coo()
    return DynamicEncoderOutput(
            batch_size=x_topk.batch_size,
            dimension=x_topk.dimension,
            idxB=x_coo.idxB,
            idxH=x_coo.idxH,
            act=x_coo.act,
            )


def _decoder_loss(out: SparseDecoderOutput) -> torch.Tensor:
    return out.recon.square().mean() + out.sparsity_term.square()


def _sample_decoder_parameters(*, d_in: int, d_out: int, seed: int, dtype: torch.dtype) -> tuple[
    torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    bound = 1.0 / (d_in ** 0.5)
    weight = torch.empty((d_out, d_in), device="cpu", dtype=dtype)
    bias = torch.empty((d_out,), device="cpu", dtype=dtype)
    weight.uniform_(-bound, bound, generator=generator)
    bias.uniform_(-bound, bound, generator=generator)
    return weight, bias


def _initialize_decoder_model(*, model, implementation: str, weight: torch.Tensor, bias: torch.Tensor) -> None:
    with torch.no_grad():
        if implementation == "torch":
            model.weight.copy_(weight.to(device=model.weight.device, dtype=model.weight.dtype))
            model.bias.copy_(bias.to(device=model.bias.device, dtype=model.bias.dtype))
            return
        if implementation in {"bag", "gather"}:
            model.weight.copy_(weight.t().to(device=model.weight.device, dtype=model.weight.dtype))
            model.bias.copy_(bias.to(device=model.bias.device, dtype=model.bias.dtype))
            return
    raise ValueError(f"Unknown decoder implementation: {implementation}")


def _make_decoder_model(
        *,
        implementation: str,
        d_in: int,
        d_out: int,
        device: Device,
        model_dtype: torch.dtype,
        seed: int,
        ):
    weight, bias = _sample_decoder_parameters(d_in=d_in, d_out=d_out, seed=seed, dtype=model_dtype)
    if implementation == "torch":
        model = TorchDecoder(d_in, d_out, device=device, dtype=model_dtype)
        _initialize_decoder_model(model=model, implementation=implementation, weight=weight, bias=bias)
        return model
    if implementation == "bag":
        model = BagDecoder(d_in, d_out, device=device, dtype=model_dtype)
        _initialize_decoder_model(model=model, implementation=implementation, weight=weight, bias=bias)
        return model
    if implementation == "gather":
        model = SparseDecoder(d_in, d_out, device=device, dtype=model_dtype)
        _initialize_decoder_model(model=model, implementation=implementation, weight=weight, bias=bias)
        return model
    raise ValueError(f"Unknown decoder implementation: {implementation}")


def _decoder_artifact_payload(*, out: SparseDecoderOutput, model, implementation: str) -> dict[str, Any]:
    if implementation == "torch":
        grad_weight = model.weight.grad.detach().cpu().clone()
    else:
        grad_weight = model.weight.grad.detach().cpu().clone().t()
    return {
        "recon"        : out.recon.detach().cpu().clone(),
        "sparsity_term": out.sparsity_term.detach().cpu().clone(),
        "grad_weight"  : grad_weight,
        "grad_bias"    : clone_optional_tensor(model.bias.grad if model.bias is not None else None),
        }


def _decoder_display_impl(implementation: str) -> str:
    return implementation


def _encoder_display_impl(implementation: str) -> str:
    return implementation


def _sae_decoder_grad_as_encoder_layout(model: SAE) -> torch.Tensor:
    grad = model.decoder_weight.grad.detach()
    if model.decoder.stores_weight_as_transpose:
        return grad
    return grad.transpose(0, 1)


def _initialize_sae_parameters(
        model: SAE,
        *,
        encoder_type: str,
        seed: int,
        ) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    d_in = model.dimension
    d_hidden = model.latent_dimension
    bound = 1.0 / (d_in ** 0.5)

    with torch.no_grad():
        encoder_weight = torch.empty((d_hidden, d_in), device="cpu", dtype=model.encoder_weight.dtype)
        encoder_weight.uniform_(-bound, bound, generator=generator)
        model.encoder_weight.copy_(encoder_weight.to(device=model.encoder_weight.device))

        if model.encoder_bias is not None:
            if encoder_type == "dynamic":
                model.encoder_bias.copy_(
                        (-1.5 * torch.ones_like(model.encoder_bias)).to(device=model.encoder_bias.device))
            else:
                encoder_bias = torch.empty((d_hidden,), device="cpu", dtype=model.encoder_bias.dtype)
                encoder_bias.uniform_(-bound, bound, generator=generator)
                model.encoder_bias.copy_(encoder_bias.to(device=model.encoder_bias.device))

        decoder_weight = torch.empty((d_hidden, d_in), device="cpu", dtype=model.decoder_weight_as_encoder_layout.dtype)
        decoder_weight.uniform_(-bound, bound, generator=generator)
        model.decoder_weight_as_encoder_layout.copy_(
                decoder_weight.to(device=model.decoder_weight_as_encoder_layout.device))

        if model.decoder_bias is not None:
            decoder_bias = torch.empty((d_in,), device="cpu", dtype=model.decoder_bias.dtype)
            decoder_bias.uniform_(-bound, bound, generator=generator)
            model.decoder_bias.copy_(decoder_bias.to(device=model.decoder_bias.device))


def _calibrate_dynamic_bias_for_target_nnz(
        *,
        weight_HD: torch.Tensor,
        bias_H: torch.Tensor | None,
        d_in: int,
        target_nnz_per_sample: int,
        ) -> float | None:
    if bias_H is None:
        return None
    target = int(max(1, min(target_nnz_per_sample, weight_HD.shape[0] - 1)))
    target_prob = target / float(weight_HD.shape[0])
    target_prob = float(min(max(target_prob, 1e-6), 0.499999))

    with torch.no_grad():
        weight_var = float(weight_HD.detach().float().var(unbiased=False).item())
        std_preact = math.sqrt(max(1e-12, d_in * weight_var))
        q = 1.0 - target_prob
        z_value = float((math.sqrt(2.0) * torch.erfinv(
                torch.tensor(2.0 * q - 1.0, device=weight_HD.device, dtype=torch.float32))).item())
        bias_value = -std_preact * z_value
        bias_H.fill_(bias_value)
    return bias_value


def _resolve_bag_master_dtype(
        *,
        decoder_implementation: str,
        device: Device,
        model_dtype: torch.dtype,
        workload: str,
        ) -> torch.dtype:
    """
    CUDA embedding-bag backward currently does not support bfloat16.
    Force float32 master weights for decoder implementation 'bag' in that case.
    """
    if decoder_implementation == "bag" and is_cuda_device(device) and model_dtype == torch.bfloat16:
        logger.warning(
                "%s: decoder_implementation='bag' does not support CUDA backward in bfloat16; forcing "
                "master_weights_dtype=float32.",
                workload,
                )
        return torch.float32
    return model_dtype


def _make_sae_model(
        *,
        encoder_type: str,
        encoder_implementation: str,
        decoder_implementation: str,
        dimension: int,
        latent_dimension: int,
        topk: int,
        topk_aux: int,
        topk_apply_relu: bool,
        device: Device,
        model_dtype: torch.dtype,
        seed: int,
        ) -> SAE:
    model = SAE(
            dimension=dimension,
            latent_dimension=latent_dimension,
            encoder_type=encoder_type,
            encoder_implementation=encoder_implementation,
            decoder_implementation=decoder_implementation,
            topk=topk,
            topk_aux=topk_aux,
            topk_apply_relu=topk_apply_relu,
            tied_init=False,
            device=device,
            dtype=model_dtype,
            )
    _initialize_sae_parameters(model, encoder_type=encoder_type, seed=seed)
    return model


def _sae_artifact_payload(*, encoder_out, decoder_out: SparseDecoderOutput, model: SAE) -> dict[str, Any]:
    grad_encoder_bias = model.encoder_bias.grad if model.encoder_bias is not None else None
    grad_decoder_bias = model.decoder_bias.grad if model.decoder_bias is not None else None
    return {
        "encoder_torch"      : encoder_out.to_dense().detach().cpu().clone(),
        "recon"              : decoder_out.recon.detach().cpu().clone(),
        "sparsity_term"      : decoder_out.sparsity_term.detach().cpu().clone(),
        "grad_encoder_weight": model.encoder_weight.grad.detach().cpu().clone(),
        "grad_decoder_weight": _sae_decoder_grad_as_encoder_layout(model).cpu().clone(),
        "grad_encoder_bias"  : clone_optional_tensor(grad_encoder_bias),
        "grad_decoder_bias"  : clone_optional_tensor(grad_decoder_bias),
        }


def _sae_loss(out: SparseDecoderOutput) -> torch.Tensor:
    return out.recon.square().mean() + out.sparsity_term.square()


class _SyntheticActivationDataset:
    def __init__(self, *, dimension: int, batch_size: int, seed: int, dtype: torch.dtype = torch.float32):
        self.embedding_dim = int(dimension)
        self._batch_size = int(batch_size)
        self._dtype = dtype
        self._generator = torch.Generator(device="cpu").manual_seed(seed)
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def __iter__(self):
        if not self.loaded:
            raise RuntimeError("Synthetic activation dataset must be loaded before iteration.")
        while True:
            yield torch.randn(
                    (self._batch_size, self.embedding_dim),
                    generator=self._generator,
                    device="cpu",
                    dtype=self._dtype,
                    )


def run_causal_case(
        *,
        implementation: str,
        model_id: str | None = None,
        seq_len: int | None = None,
        batch_size: int | None = None,
        max_new_tokens: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        batch_artifact_path: str | None = None,
        ) -> dict[str, Any]:
    runtime = resolve_lm_workload_args(model_id=model_id, seq_len=seq_len, batch_size=batch_size, dtype=dtype,
                                       device=device)
    resolved_device = cast(Device, runtime["device"])
    resolved_seq_len = runtime["seq_len"]
    max_new_tokens = max_new_tokens if max_new_tokens is not None else CONFIG.coverage.max_new_tokens

    model_map = {
        "default": (Mistral3ForConditionalGeneration, "default"),
        "causal" : (Mistral3ForCausalLM, "only lm"),
        }
    model_cls, row_name = model_map[implementation]

    log_workload_start(
            f"Causal/{implementation}",
            model_id=runtime["model_id"],
            dtype=runtime["dtype_name"],
            seq_len=resolved_seq_len,
            batch_size=runtime["batch_size"],
            max_new_tokens=max_new_tokens,
            device=resolved_device,
            )
    batch_payload = (
        load_artifact(batch_artifact_path)
        if batch_artifact_path is not None else
        _cpu_lm_batch(model_id=runtime["model_id"], seq_len=resolved_seq_len, batch_size=runtime["batch_size"])
    )
    prepare_workload_runtime(resolved_device)
    input_ids = batch_payload["input_ids"].to(device=resolved_device)
    attention_mask = batch_payload["attention_mask"].to(device=resolved_device)
    tokens, latency_ms, footprint_gb = run_lm_model_step(
            model_cls=model_cls,
            model_id=runtime["model_id"],
            model_dtype=runtime["model_dtype"],
            device=resolved_device,
            run_label=f"{implementation} generation",
            measure_fn=generate_next_tokens,
            measure_args=(input_ids, attention_mask, max_new_tokens),
            output_to_cpu=lambda out: out[:, resolved_seq_len:].detach().cpu(),
            use_cuda=runtime["use_cuda"],
            )
    state = release_workload_runtime(resolved_device)
    return {
        "row_name"          : row_name,
        "latency_ms"        : float(latency_ms),
        "peak_mem_gb"       : float(footprint_gb),
        "artifact_path"     : save_artifact(tokens),
        "final_memory_state": state,
        }


def run_sliced_case(
        *,
        implementation: str,
        model_id: str | None = None,
        seq_len: int | None = None,
        batch_size: int | None = None,
        max_layer: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        batch_artifact_path: str | None = None,
        ) -> dict[str, Any]:
    runtime = resolve_lm_workload_args(model_id=model_id, seq_len=seq_len, batch_size=batch_size, dtype=dtype,
                                       device=device)
    resolved_device = cast(Device, runtime["device"])
    max_layer = max_layer if max_layer is not None else CONFIG.llm.sae_layer

    mapping = {
        "default": (Mistral3ForConditionalGeneration,
                    generate_with_hidden_states,
                    lambda out: out.hidden_states[max_layer].detach().cpu(),
                    {},
                    "default"),
        "causal" : (Mistral3ForCausalLM,
                    generate_with_hidden_states,
                    lambda out: out.hidden_states[max_layer].detach().cpu(),
                    {},
                    "only lm"),
        "sliced" : (SlicedMistral3ForCausalLM,
                    generate_wout_hidden_states,
                    lambda out: out[0].detach().cpu(),
                    {"max_layer": max_layer},
                    "sliced lm"),
        }
    model_cls, measure_fn, output_to_cpu, extra_kwargs, row_name = mapping[implementation]

    log_workload_start(
            f"Sliced/{implementation}",
            model_id=runtime["model_id"],
            dtype=runtime["dtype_name"],
            seq_len=runtime["seq_len"],
            batch_size=runtime["batch_size"],
            max_layer=max_layer,
            device=resolved_device,
            )
    batch_payload = (
        load_artifact(batch_artifact_path)
        if batch_artifact_path is not None else
        _cpu_lm_batch(model_id=runtime["model_id"], seq_len=runtime["seq_len"], batch_size=runtime["batch_size"])
    )
    prepare_workload_runtime(resolved_device)
    input_ids = batch_payload["input_ids"].to(device=resolved_device)
    attention_mask = batch_payload["attention_mask"].to(device=resolved_device)
    hidden_states, latency_ms, footprint_gb = run_lm_model_step(
            model_cls=model_cls,
            model_id=runtime["model_id"],
            model_dtype=runtime["model_dtype"],
            device=resolved_device,
            run_label=f"{implementation} hidden states",
            measure_fn=measure_fn,
            measure_args=(input_ids, attention_mask),
            output_to_cpu=output_to_cpu,
            use_cuda=runtime["use_cuda"],
            from_pretrained_kwargs=extra_kwargs,
            )
    state = release_workload_runtime(resolved_device)
    return {
        "row_name"          : row_name,
        "latency_ms"        : float(latency_ms),
        "peak_mem_gb"       : float(footprint_gb),
        "artifact_path"     : save_artifact(hidden_states),
        "final_memory_state": state,
        }


def run_compile_case(
        *,
        model_id: str | None = None,
        seq_len: int | None = None,
        batch_size: int | None = None,
        max_layer: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        mimic_padding: bool = False,
        pad_prob: float = 0.5,
        pad_len: int | None = None,
        context_mode: str,
        attn_implementation: str,
        compile_variant: str,
        fullgraph: bool,
        ) -> dict[str, Any]:
    runtime = resolve_lm_bench_runtime(
            model_id=model_id,
            max_layer=max_layer,
            dtype=dtype,
            device=device,
            iters=iters,
            warmup=warmup,
            tokenizer_loader=MistralCommonBackend.from_pretrained,
            )
    resolved_seq_len = seq_len if seq_len is not None else CONFIG.llm.seq_token_len
    resolved_batch_size = batch_size if batch_size is not None else CONFIG.llm.batch_size
    log_workload_start(
            "Compile case",
            context=context_mode,
            attn_implementation=attn_implementation,
            compile_variant=compile_variant,
            fullgraph=fullgraph,
            seq_len=resolved_seq_len,
            batch_size=resolved_batch_size,
            device=runtime.device,
            )
    row = bench_run_single_case(
            model_id=runtime.model_id,
            dtype=runtime.model_dtype,
            device=runtime.device,
            max_layer=runtime.max_layer,
            attn_implementation=attn_implementation,
            context_mode=context_mode,
            compile_variant=compile_variant,
            fullgraph=fullgraph,
            tokenizer=runtime.tokenizer,
            seq_len=resolved_seq_len,
            batch_size=resolved_batch_size,
            generation_function=generate_wout_hidden_states,
            mimic_padding=mimic_padding,
            pad_prob=pad_prob,
            pad_len=pad_len,
            iters=runtime.iters,
            warmup=runtime.warmup,
            use_cuda_events=runtime.use_cuda_events,
            float32_matmul_precision=CONFIG.compilation.float32_matmul_precision,
            )
    return row


def run_seq_batch_case(
        *,
        model_id: str | None = None,
        seq_len: int,
        batch_size: int,
        max_layer: int | None = None,
        dtype: str | None = None,
        device: Device | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        mimic_padding: bool = False,
        pad_prob: float = 0.5,
        pad_len: int | None = None,
        context_mode: str,
        attention_implementation: str,
        compile_variant: str,
        fullgraph: bool,
        ) -> dict[str, Any]:
    runtime = resolve_lm_bench_runtime(
            model_id=model_id,
            max_layer=max_layer,
            dtype=dtype,
            device=device,
            iters=iters,
            warmup=warmup,
            tokenizer_loader=MistralCommonBackend.from_pretrained,
            )
    log_workload_start(
            "Seq/batch case",
            seq_len=seq_len,
            batch_size=batch_size,
            context=context_mode,
            attn_implementation=attention_implementation,
            compile_variant=compile_variant,
            fullgraph=fullgraph,
            device=runtime.device,
            )
    return bench_run_single_case(
            model_id=runtime.model_id,
            dtype=runtime.model_dtype,
            device=runtime.device,
            max_layer=runtime.max_layer,
            attn_implementation=attention_implementation,
            context_mode=context_mode,
            compile_variant=compile_variant,
            fullgraph=fullgraph,
            tokenizer=runtime.tokenizer,
            seq_len=seq_len,
            batch_size=batch_size,
            generation_function=generate_wout_hidden_states,
            mimic_padding=mimic_padding,
            pad_prob=pad_prob,
            pad_len=pad_len,
            iters=runtime.iters,
            warmup=runtime.warmup,
            use_cuda_events=runtime.use_cuda_events,
            float32_matmul_precision=CONFIG.compilation.float32_matmul_precision,
            )


def run_dynamic_parity_case(
        *,
        implementation: str,
        d_in: int,
        d_out: int,
        batch_size: int,
        dtype: str,
        device: Device | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        target_nnz_per_sample: int | None = None,
        ) -> dict[str, Any]:
    runtime = resolve_encoder_runtime(dtype=dtype, device=device, master_weights_dtype=master_weights_dtype,
                                      forward_autocast_enabled=forward_autocast_enabled,
                                      forward_autocast_dtype=forward_autocast_dtype)
    resolved_device = cast(Device, runtime["device"])
    generator = torch.Generator(device=resolved_device).manual_seed(seed)
    x = torch.randn((batch_size, d_in), generator=generator, device=resolved_device, dtype=runtime["input_dtype"])
    log_workload_start(f"Dynamic/{implementation}", d_in=d_in, d_out=d_out, batch_size=batch_size, input_dtype=dtype,
                       master_weights_dtype=runtime["model_dtype"],
                       forward_autocast_enabled=runtime["autocast_enabled"],
                       forward_autocast_dtype=runtime["autocast_dtype"], device=resolved_device)
    baseline = prepare_workload_runtime(resolved_device)
    model = _make_dynamic_model(
            implementation=implementation,
            d_in=d_in,
            d_out=d_out,
            device=resolved_device,
            model_dtype=runtime["model_dtype"],
            seed=seed,
            )
    _ = _calibrate_dynamic_bias_for_target_nnz(
            weight_HD=model.weight,
            bias_H=model.bias,
            d_in=d_in,
            target_nnz_per_sample=target_nnz_per_sample if target_nnz_per_sample is not None else max(1, min(64,
                                                                                                             d_out -
                                                                                                             1)),
            )
    reset_runtime_peak_memory(resolved_device)
    (out, loss_value), latency_ms = time_ms(
            lambda: _run_encoder_forward_backward(
                    model,
                    x,
                    lambda payload: payload.act.square().mean(),
                    autocast_enabled=runtime["autocast_enabled"],
                    autocast_dtype=runtime["autocast_dtype"],
                    ),
            use_cuda_events=is_cuda_device(resolved_device),
            )
    peak_mem_gb = runtime_incremental_peak_memory_gb(resolved_device, baseline_allocated_gb=baseline["allocated_gb"])
    artifact_path = save_artifact(_encoder_artifact_payload(out=out, model=model))
    offload_model(model, resolved_device)
    state = release_workload_runtime(resolved_device)
    return {
        "implementation"    : implementation,
        "peak_mem_gb"       : float(peak_mem_gb),
        "last_loss"         : loss_value,
        "latency_ms"        : float(latency_ms),
        "artifact_path"     : artifact_path,
        "final_memory_state": state}


def run_topk_parity_case(
        *,
        implementation: str,
        d_in: int,
        d_out: int,
        k: int,
        batch_size: int,
        dtype: str,
        device: Device | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, Any]:
    runtime = resolve_encoder_runtime(dtype=dtype, device=device, master_weights_dtype=master_weights_dtype,
                                      forward_autocast_enabled=forward_autocast_enabled,
                                      forward_autocast_dtype=forward_autocast_dtype)
    resolved_device = cast(Device, runtime["device"])
    generator = torch.Generator(device=resolved_device).manual_seed(seed)
    x = torch.randn((batch_size, d_in), generator=generator, device=resolved_device, dtype=runtime["input_dtype"])
    log_workload_start(f"TopK/{implementation}", d_in=d_in, d_out=d_out, k=k, batch_size=batch_size, input_dtype=dtype,
                       master_weights_dtype=runtime["model_dtype"],
                       forward_autocast_enabled=runtime["autocast_enabled"],
                       forward_autocast_dtype=runtime["autocast_dtype"], device=resolved_device)
    baseline = prepare_workload_runtime(resolved_device)
    model = _make_topk_model(
            implementation=implementation,
            d_in=d_in,
            d_out=d_out,
            k=k,
            device=resolved_device,
            model_dtype=runtime["model_dtype"],
            seed=seed,
            )
    reset_runtime_peak_memory(resolved_device)
    (out, loss_value), latency_ms = time_ms(
            lambda: _run_encoder_forward_backward(
                    model,
                    x,
                    lambda payload: payload.act_BK.square().mean(),
                    autocast_enabled=runtime["autocast_enabled"],
                    autocast_dtype=runtime["autocast_dtype"],
                    ),
            use_cuda_events=is_cuda_device(resolved_device),
            )
    peak_mem_gb = runtime_incremental_peak_memory_gb(resolved_device, baseline_allocated_gb=baseline["allocated_gb"])
    artifact_path = save_artifact(_encoder_artifact_payload(out=out, model=model))
    offload_model(model, resolved_device)
    state = release_workload_runtime(resolved_device)
    return {
        "implementation"    : implementation,
        "peak_mem_gb"       : float(peak_mem_gb),
        "last_loss"         : loss_value,
        "latency_ms"        : float(latency_ms),
        "artifact_path"     : artifact_path,
        "final_memory_state": state}


def _resolve_encoder_kernel_info(model) -> str | None:
    if not hasattr(model, "kernel"):
        return None
    kernel_name = getattr(model, "kernel", None)
    try:
        if kernel_name == "gather":
            from mistral_sae.kernels.triton import tSpMM_gather_kernel
            best_config = getattr(tSpMM_gather_kernel, "best_config", None)
            if best_config is None:
                return None
            return f"[tSpMM_gather_kernel] {best_config}"
        if kernel_name == "scatter":
            from mistral_sae.kernels.triton import tSpMM_scatter_kernel
            best_config = getattr(tSpMM_scatter_kernel, "best_config", None)
            if best_config is None:
                return None
            return f"[tSpMM_scatter_kernel] {best_config}"
    except Exception:
        return None
    return None


def _resolve_decoder_kernel_info(implementation: str) -> tuple[str, ...]:
    if implementation != "gather":
        return ()
    try:
        from mistral_sae.kernels.triton import SpMM_gather_norm_kernel
        from mistral_sae.kernels.triton import tSpMM_gather_kernel
        fwd_cfg = getattr(SpMM_gather_norm_kernel, "best_config", None)
        bwd_cfg = getattr(tSpMM_gather_kernel, "best_config", None)
        entries = []
        if fwd_cfg is not None:
            entries.append(f"[SpMM_gather_norm_kernel] {fwd_cfg}")
        if bwd_cfg is not None:
            entries.append(f"[tSpMM_gather_kernel] {bwd_cfg}")
        return tuple(entries)
    except Exception:
        return ()


def run_dynamic_bench_case(
        *,
        implementation: str,
        d_in: int,
        d_out: int,
        batch_size: int,
        dtype: str,
        device: Device | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        lr: float | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        target_nnz_per_sample: int | None = None,
        ) -> dict[str, Any]:
    runtime = resolve_encoder_runtime(dtype=dtype, device=device, master_weights_dtype=master_weights_dtype,
                                      forward_autocast_enabled=forward_autocast_enabled,
                                      forward_autocast_dtype=forward_autocast_dtype)
    resolved_device = cast(Device, runtime["device"])
    iters = iters if iters is not None else CONFIG.coverage.num_iters
    warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    resolved_lr = lr if lr is not None else CONFIG.sae.base_lr
    log_workload_start(f"Dynamic bench/{implementation}", d_in=d_in, d_out=d_out, batch_size=batch_size,
                       input_dtype=dtype, master_weights_dtype=runtime["model_dtype"],
                       forward_autocast_enabled=runtime["autocast_enabled"],
                       forward_autocast_dtype=runtime["autocast_dtype"], device=resolved_device, iters=iters,
                       warmup=warmup)
    baseline = prepare_workload_runtime(resolved_device)
    model = _make_dynamic_model(
            implementation=implementation,
            d_in=d_in,
            d_out=d_out,
            device=resolved_device,
            model_dtype=runtime["model_dtype"],
            seed=seed,
            )
    _ = _calibrate_dynamic_bias_for_target_nnz(
            weight_HD=model.weight,
            bias_H=model.bias,
            d_in=d_in,
            target_nnz_per_sample=target_nnz_per_sample if target_nnz_per_sample is not None else max(1, min(64,
                                                                                                             d_out -
                                                                                                             1)),
            )
    generator = torch.Generator(device=resolved_device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=resolved_lr,
                                  betas=(CONFIG.optimizer.adamw_beta1, CONFIG.optimizer.adamw_beta2),
                                  eps=CONFIG.optimizer.adamw_epsilon, weight_decay=CONFIG.optimizer.adamw_weight_decay)
    last_loss = {"value": float("nan")}

    def step_fn() -> None:
        x = torch.randn((batch_size, d_in), generator=generator, device=resolved_device, dtype=runtime["input_dtype"])
        optimizer.zero_grad(set_to_none=True)
        with forward_autocast_context(str(resolved_device), autocast_enabled=runtime["autocast_enabled"],
                                      autocast_dtype=runtime["autocast_dtype"]):
            out = model(x)
            loss = out.act.square().mean()
        loss.backward()
        optimizer.step()
        last_loss["value"] = float(loss.detach().item())

    reset_runtime_peak_memory(resolved_device)
    latency_ms = average_step_latency_ms(step_fn, iters=iters, warmup=warmup,
                                         use_cuda_events=is_cuda_device(resolved_device))
    peak_mem_gb = runtime_incremental_peak_memory_gb(resolved_device, baseline_allocated_gb=baseline["allocated_gb"])
    kernel_info = _resolve_encoder_kernel_info(model)
    if kernel_info:
        from mistral_sae.logging import logger
        logger.info("%s", kernel_info)
    offload_model(model, resolved_device)
    release_workload_runtime(resolved_device)
    throughput = float("inf") if latency_ms <= 0 else (batch_size * 1000.0) / float(latency_ms)
    return {
        "name"                     : f"dynamic_{implementation}",
        "kernel_info"              : kernel_info,
        "avg_step_latency_ms"      : float(latency_ms),
        "throughput_examples_per_s": float(throughput),
        "peak_mem_gb"              : float(peak_mem_gb),
        "last_loss"                : last_loss["value"]}


def run_topk_bench_case(
        *,
        implementation: str,
        d_in: int,
        d_out: int,
        k: int,
        batch_size: int,
        dtype: str,
        device: Device | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        lr: float | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, Any]:
    runtime = resolve_encoder_runtime(dtype=dtype, device=device, master_weights_dtype=master_weights_dtype,
                                      forward_autocast_enabled=forward_autocast_enabled,
                                      forward_autocast_dtype=forward_autocast_dtype)
    resolved_device = cast(Device, runtime["device"])
    iters = iters if iters is not None else CONFIG.coverage.num_iters
    warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    resolved_lr = lr if lr is not None else CONFIG.sae.base_lr
    log_workload_start(f"TopK bench/{implementation}", d_in=d_in, d_out=d_out, k=k, batch_size=batch_size,
                       input_dtype=dtype, master_weights_dtype=runtime["model_dtype"],
                       forward_autocast_enabled=runtime["autocast_enabled"],
                       forward_autocast_dtype=runtime["autocast_dtype"], device=resolved_device, iters=iters,
                       warmup=warmup)
    baseline = prepare_workload_runtime(resolved_device)
    model = _make_topk_model(
            implementation=implementation,
            d_in=d_in,
            d_out=d_out,
            k=k,
            device=resolved_device,
            model_dtype=runtime["model_dtype"],
            seed=seed,
            )
    generator = torch.Generator(device=resolved_device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=resolved_lr,
                                  betas=(CONFIG.optimizer.adamw_beta1, CONFIG.optimizer.adamw_beta2),
                                  eps=CONFIG.optimizer.adamw_epsilon, weight_decay=CONFIG.optimizer.adamw_weight_decay)
    last_loss = {"value": float("nan")}

    def step_fn() -> None:
        x = torch.randn((batch_size, d_in), generator=generator, device=resolved_device, dtype=runtime["input_dtype"])
        optimizer.zero_grad(set_to_none=True)
        with forward_autocast_context(str(resolved_device), autocast_enabled=runtime["autocast_enabled"],
                                      autocast_dtype=runtime["autocast_dtype"]):
            out = model(x)
            loss = out.act_BK.square().mean()
        loss.backward()
        optimizer.step()
        last_loss["value"] = float(loss.detach().item())

    reset_runtime_peak_memory(resolved_device)
    latency_ms = average_step_latency_ms(step_fn, iters=iters, warmup=warmup,
                                         use_cuda_events=is_cuda_device(resolved_device))
    peak_mem_gb = runtime_incremental_peak_memory_gb(resolved_device, baseline_allocated_gb=baseline["allocated_gb"])
    kernel_info = _resolve_encoder_kernel_info(model)
    if kernel_info:
        from mistral_sae.logging import logger
        logger.info("%s", kernel_info)
    offload_model(model, resolved_device)
    release_workload_runtime(resolved_device)
    throughput = float("inf") if latency_ms <= 0 else (batch_size * 1000.0) / float(latency_ms)
    return {
        "name"                     : f"topk_{implementation}",
        "kernel_info"              : kernel_info,
        "avg_step_latency_ms"      : float(latency_ms),
        "throughput_examples_per_s": float(throughput),
        "peak_mem_gb"              : float(peak_mem_gb),
        "last_loss"                : last_loss["value"]}


def run_decoder_parity_case(
        *,
        implementation: str,
        d_in: int,
        d_out: int,
        batch_size: int,
        dtype: str,
        points_per_sample: int | None = None,
        device: Device | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        dynamic: bool = False,
        ) -> dict[str, Any]:
    runtime = resolve_encoder_runtime(
            dtype=dtype,
            device=device,
            master_weights_dtype=master_weights_dtype,
            forward_autocast_enabled=forward_autocast_enabled,
            forward_autocast_dtype=forward_autocast_dtype,
            )
    resolved_device = cast(Device, runtime["device"])
    points_per_sample = points_per_sample if points_per_sample is not None else (
        CONFIG.coverage.decoder_parity_points_per_sample)
    generator = torch.Generator(device=resolved_device).manual_seed(seed)
    x_topk = _random_topk_batch(
            batch_size=batch_size,
            dimension=d_in,
            points_per_sample=points_per_sample,
            generator=generator,
            device=resolved_device,
            dtype=runtime["input_dtype"],
            )
    x = _topk_to_dynamic_output(x_topk) if dynamic else x_topk
    log_workload_start(
            f"Decoder parity/{_decoder_display_impl(implementation)}",
            d_in=d_in,
            d_out=d_out,
            points_per_sample=points_per_sample,
            batch_size=batch_size,
            input_dtype=dtype,
            master_weights_dtype=runtime["model_dtype"],
            forward_autocast_enabled=runtime["autocast_enabled"],
            forward_autocast_dtype=runtime["autocast_dtype"],
            device=resolved_device,
            )
    baseline = prepare_workload_runtime(resolved_device)
    model = _make_decoder_model(
            implementation=implementation,
            d_in=d_in,
            d_out=d_out,
            device=resolved_device,
            model_dtype=runtime["model_dtype"],
            seed=seed,
            )
    reset_runtime_peak_memory(resolved_device)
    use_forward_autocast = runtime["autocast_enabled"]

    def _run_step():
        model.zero_grad(set_to_none=True)
        with forward_autocast_context(
                str(resolved_device),
                autocast_enabled=use_forward_autocast,
                autocast_dtype=runtime["autocast_dtype"],
                ):
            out = model(x)
            loss = _decoder_loss(out)
        loss.backward()
        return out, float(loss.detach().item())

    (out, loss_value), latency_ms = time_ms(
            _run_step,
            use_cuda_events=is_cuda_device(resolved_device),
            )
    peak_mem_gb = runtime_incremental_peak_memory_gb(
            resolved_device,
            baseline_allocated_gb=baseline["allocated_gb"],
            )
    artifact_path = save_artifact(
            _decoder_artifact_payload(out=out, model=model, implementation=implementation)
            )
    offload_model(model, resolved_device)
    state = release_workload_runtime(resolved_device)
    return {
        "implementation"    : _decoder_display_impl(implementation),
        "peak_mem_gb"       : float(peak_mem_gb),
        "last_loss"         : loss_value,
        "latency_ms"        : float(latency_ms),
        "artifact_path"     : artifact_path,
        "final_memory_state": state,
        }


def run_decoder_bench_case(
        *,
        implementation: str,
        d_in: int,
        d_out: int,
        batch_size: int,
        dtype: str,
        points_per_sample: int | None = None,
        device: Device | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        lr: float | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        dynamic: bool = False,
        ) -> dict[str, Any]:
    runtime = resolve_encoder_runtime(
            dtype=dtype,
            device=device,
            master_weights_dtype=master_weights_dtype,
            forward_autocast_enabled=forward_autocast_enabled,
            forward_autocast_dtype=forward_autocast_dtype,
            )
    resolved_device = cast(Device, runtime["device"])
    points_per_sample = points_per_sample if points_per_sample is not None else (
        CONFIG.coverage.decoder_bench_points_per_sample)
    iters = iters if iters is not None else CONFIG.coverage.num_iters
    warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    resolved_lr = lr if lr is not None else CONFIG.sae.base_lr
    log_workload_start(
            f"Decoder bench/{_decoder_display_impl(implementation)}",
            d_in=d_in,
            d_out=d_out,
            points_per_sample=points_per_sample,
            batch_size=batch_size,
            input_dtype=dtype,
            master_weights_dtype=runtime["model_dtype"],
            forward_autocast_enabled=runtime["autocast_enabled"],
            forward_autocast_dtype=runtime["autocast_dtype"],
            device=resolved_device,
            iters=iters,
            warmup=warmup,
            )
    baseline = prepare_workload_runtime(resolved_device)
    model = _make_decoder_model(
            implementation=implementation,
            d_in=d_in,
            d_out=d_out,
            device=resolved_device,
            model_dtype=runtime["model_dtype"],
            seed=seed,
            )
    generator = torch.Generator(device=resolved_device).manual_seed(seed)
    optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=resolved_lr,
            betas=(CONFIG.optimizer.adamw_beta1, CONFIG.optimizer.adamw_beta2),
            eps=CONFIG.optimizer.adamw_epsilon,
            weight_decay=CONFIG.optimizer.adamw_weight_decay,
            )
    last_loss = {"value": float("nan")}
    use_forward_autocast = runtime["autocast_enabled"]

    def step_fn() -> None:
        x_topk = _random_topk_batch(
                batch_size=batch_size,
                dimension=d_in,
                points_per_sample=points_per_sample,
                generator=generator,
                device=resolved_device,
                dtype=runtime["input_dtype"],
                )
        x = _topk_to_dynamic_output(x_topk) if dynamic else x_topk
        optimizer.zero_grad(set_to_none=True)
        with forward_autocast_context(
                str(resolved_device),
                autocast_enabled=use_forward_autocast,
                autocast_dtype=runtime["autocast_dtype"],
                ):
            out = model(x)
            loss = _decoder_loss(out)
        loss.backward()
        optimizer.step()
        last_loss["value"] = float(loss.detach().item())

    reset_runtime_peak_memory(resolved_device)
    latency_ms = average_step_latency_ms(
            step_fn,
            iters=iters,
            warmup=warmup,
            use_cuda_events=is_cuda_device(resolved_device),
            )
    peak_mem_gb = runtime_incremental_peak_memory_gb(
            resolved_device,
            baseline_allocated_gb=baseline["allocated_gb"],
            )
    kernel_info_lines = _resolve_decoder_kernel_info(implementation)
    if kernel_info_lines:
        from mistral_sae.logging import logger
        for line in kernel_info_lines:
            logger.info("%s", line)
    kernel_info = " | ".join(kernel_info_lines) if kernel_info_lines else None
    offload_model(model, resolved_device)
    release_workload_runtime(resolved_device)
    throughput = float("inf") if latency_ms <= 0 else (batch_size * 1000.0) / float(latency_ms)
    return {
        "name"                     : f"decoder/{_decoder_display_impl(implementation)}",
        "kernel_info"              : kernel_info,
        "avg_step_latency_ms"      : float(latency_ms),
        "throughput_examples_per_s": float(throughput),
        "peak_mem_gb"              : float(peak_mem_gb),
        "last_loss"                : last_loss["value"],
        }


def run_sae_parity_case(
        *,
        encoder_type: str,
        encoder_implementation: str,
        decoder_implementation: str,
        d_in: int,
        d_hidden: int,
        batch_size: int,
        dtype: str,
        device: Device | None = None,
        k: int | None = None,
        topk_aux: int | None = None,
        topk_apply_relu: bool | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, Any]:
    canonical_encoder_type = encoder_type
    model_encoder_type = encoder_type
    k = k if k is not None else CONFIG.coverage.sae_parity_k
    topk_aux = topk_aux if topk_aux is not None else CONFIG.coverage.sae_parity_topk_aux
    topk_apply_relu = topk_apply_relu if topk_apply_relu is not None else CONFIG.coverage.sae_parity_topk_apply_relu
    runtime = resolve_encoder_runtime(
            dtype=dtype,
            device=device,
            master_weights_dtype=master_weights_dtype,
            forward_autocast_enabled=forward_autocast_enabled,
            forward_autocast_dtype=forward_autocast_dtype,
            )
    resolved_device = cast(Device, runtime["device"])
    generator = torch.Generator(device=resolved_device).manual_seed(seed + 7)
    x = torch.randn((batch_size, d_in), generator=generator, device=resolved_device, dtype=runtime["input_dtype"])

    log_workload_start(
            "SAE parity case",
            encoder_type=canonical_encoder_type,
            encoder_implementation=_encoder_display_impl(encoder_implementation),
            decoder_implementation=_decoder_display_impl(decoder_implementation),
            d_in=d_in,
            d_hidden=d_hidden,
            k=k,
            batch_size=batch_size,
            input_dtype=dtype,
            master_weights_dtype=runtime["model_dtype"],
            forward_autocast_enabled=runtime["autocast_enabled"],
            forward_autocast_dtype=runtime["autocast_dtype"],
            device=resolved_device,
            )
    baseline = prepare_workload_runtime(resolved_device)
    model = _make_sae_model(
            encoder_type=model_encoder_type,
            encoder_implementation=encoder_implementation,
            decoder_implementation=decoder_implementation,
            dimension=d_in,
            latent_dimension=d_hidden,
            topk=k,
            topk_aux=topk_aux,
            topk_apply_relu=topk_apply_relu,
            device=resolved_device,
            model_dtype=runtime["model_dtype"],
            seed=seed,
            )
    reset_runtime_peak_memory(resolved_device)

    def _run_step():
        model.zero_grad(set_to_none=True)
        with forward_autocast_context(
                str(resolved_device),
                autocast_enabled=runtime["autocast_enabled"],
                autocast_dtype=runtime["autocast_dtype"],
                ):
            encoder_out, decoder_out = model(x)
            loss = _sae_loss(decoder_out)
        loss.backward()
        return encoder_out, decoder_out, float(loss.detach().item())

    (encoder_out, decoder_out, loss_value), latency_ms = time_ms(
            _run_step,
            use_cuda_events=is_cuda_device(resolved_device),
            )
    peak_mem_gb = runtime_incremental_peak_memory_gb(
            resolved_device,
            baseline_allocated_gb=baseline["allocated_gb"],
            )
    artifact_path = save_artifact(
            _sae_artifact_payload(
                    encoder_out=encoder_out,
                    decoder_out=decoder_out,
                    model=model,
                    )
            )
    offload_model(model, resolved_device)
    state = release_workload_runtime(resolved_device)
    return {
        "encoder_type"          : canonical_encoder_type,
        "encoder_implementation": _encoder_display_impl(encoder_implementation),
        "decoder_implementation": _decoder_display_impl(decoder_implementation),
        "peak_mem_gb"           : float(peak_mem_gb),
        "last_loss"             : loss_value,
        "latency_ms"            : float(latency_ms),
        "artifact_path"         : artifact_path,
        "final_memory_state"    : state,
        }


def run_sae_bench_case(
        *,
        encoder_type: str,
        encoder_implementation: str,
        decoder_implementation: str,
        d_in: int,
        d_hidden: int,
        batch_size: int,
        dtype: str,
        device: Device | None = None,
        k: int | None = None,
        topk_aux: int | None = None,
        topk_apply_relu: bool | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        lr: float | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, Any]:
    canonical_encoder_type = encoder_type
    model_encoder_type = encoder_type
    k = k if k is not None else CONFIG.coverage.sae_bench_k
    topk_aux = topk_aux if topk_aux is not None else CONFIG.coverage.sae_bench_topk_aux
    topk_apply_relu = topk_apply_relu if topk_apply_relu is not None else CONFIG.coverage.sae_bench_topk_apply_relu
    runtime = resolve_encoder_runtime(
            dtype=dtype,
            device=device,
            master_weights_dtype=master_weights_dtype,
            forward_autocast_enabled=forward_autocast_enabled,
            forward_autocast_dtype=forward_autocast_dtype,
            )
    resolved_device = cast(Device, runtime["device"])
    resolved_model_dtype = _resolve_bag_master_dtype(
            decoder_implementation=decoder_implementation,
            device=resolved_device,
            model_dtype=runtime["model_dtype"],
            workload="SAE bench case",
            )
    resolved_iters = iters if iters is not None else CONFIG.coverage.num_iters
    resolved_warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    resolved_lr = lr if lr is not None else CONFIG.sae.base_lr
    step_input_dtype = runtime["input_dtype"] if runtime["autocast_enabled"] else resolved_model_dtype

    log_workload_start(
            "SAE bench case",
            encoder_type=canonical_encoder_type,
            encoder_implementation=_encoder_display_impl(encoder_implementation),
            decoder_implementation=_decoder_display_impl(decoder_implementation),
            d_in=d_in,
            d_hidden=d_hidden,
            k=k,
            batch_size=batch_size,
            input_dtype=dtype,
            master_weights_dtype=resolved_model_dtype,
            forward_autocast_enabled=runtime["autocast_enabled"],
            forward_autocast_dtype=runtime["autocast_dtype"],
            device=resolved_device,
            iters=resolved_iters,
            warmup=resolved_warmup,
            )
    baseline = prepare_workload_runtime(resolved_device)
    model = _make_sae_model(
            encoder_type=model_encoder_type,
            encoder_implementation=encoder_implementation,
            decoder_implementation=decoder_implementation,
            dimension=d_in,
            latent_dimension=d_hidden,
            topk=k,
            topk_aux=topk_aux,
            topk_apply_relu=topk_apply_relu,
            device=resolved_device,
            model_dtype=resolved_model_dtype,
            seed=seed,
            )
    if canonical_encoder_type == "dynamic":
        from mistral_sae.logging import logger
        calibrated_bias = _calibrate_dynamic_bias_for_target_nnz(
                weight_HD=model.encoder_weight,
                bias_H=model.encoder_bias,
                d_in=model.dimension,
                target_nnz_per_sample=max(1, min(k, model.latent_dimension - 1)),
                )
        if calibrated_bias is not None:
            logger.info(
                    "SAE dynamic bias calibration -> target_nnz_per_sample=%d, calibrated_bias=%.6f",
                    max(1, k),
                    calibrated_bias,
                    )
    generator = torch.Generator(device=resolved_device).manual_seed(seed + 7)
    optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=resolved_lr,
            betas=(CONFIG.optimizer.adamw_beta1, CONFIG.optimizer.adamw_beta2),
            eps=CONFIG.optimizer.adamw_epsilon,
            weight_decay=CONFIG.optimizer.adamw_weight_decay,
            )
    last_loss = {"value": float("nan")}

    def step_fn() -> None:
        x = torch.randn((batch_size, d_in), generator=generator, device=resolved_device, dtype=step_input_dtype)
        optimizer.zero_grad(set_to_none=True)
        with forward_autocast_context(
                str(resolved_device),
                autocast_enabled=runtime["autocast_enabled"],
                autocast_dtype=runtime["autocast_dtype"],
                ):
            _, decoder_out = model(x)
            loss = _sae_loss(decoder_out)
        loss.backward()
        optimizer.step()
        last_loss["value"] = float(loss.detach().item())

    reset_runtime_peak_memory(resolved_device)
    latency_ms = average_step_latency_ms(
            step_fn,
            iters=resolved_iters,
            warmup=resolved_warmup,
            use_cuda_events=is_cuda_device(resolved_device),
            )
    peak_mem_gb = runtime_incremental_peak_memory_gb(
            resolved_device,
            baseline_allocated_gb=baseline["allocated_gb"],
            )

    kernel_info_lines: list[str] = []
    encoder_kernel_info = _resolve_encoder_kernel_info(model.encoder)
    if encoder_kernel_info:
        kernel_info_lines.append(encoder_kernel_info)
    decoder_kernel_lines = _resolve_decoder_kernel_info(decoder_implementation)
    kernel_info_lines.extend(decoder_kernel_lines)
    if kernel_info_lines:
        from mistral_sae.logging import logger
        for line in kernel_info_lines:
            logger.info("%s", line)

    offload_model(model, resolved_device)
    release_workload_runtime(resolved_device)
    throughput = float("inf") if latency_ms <= 0 else (batch_size * 1000.0) / float(latency_ms)
    return {
        "name"                     : f"{canonical_encoder_type}/{_encoder_display_impl(encoder_implementation)}-"
                                     f"{_decoder_display_impl(decoder_implementation)}",
        "kernel_info"              : " | ".join(kernel_info_lines) if kernel_info_lines else None,
        "avg_step_latency_ms"      : float(latency_ms),
        "throughput_examples_per_s": float(throughput),
        "peak_mem_gb"              : float(peak_mem_gb),
        "last_loss"                : last_loss["value"],
        }


def run_sae_compile_case(
        *,
        encoder_type: str,
        encoder_implementation: str,
        decoder_implementation: str,
        d_in: int,
        d_hidden: int,
        batch_size: int,
        dtype: str,
        compile_variant: str,
        device: Device | None = None,
        k: int | None = None,
        topk_aux: int | None = None,
        topk_apply_relu: bool | None = None,
        iters: int | None = None,
        warmup: int | None = None,
        lr: float | None = None,
        seed: int = 42,
        master_weights_dtype: str | None = None,
        forward_autocast_enabled: bool | None = None,
        forward_autocast_dtype: str | None = None,
        ) -> dict[str, Any]:
    canonical_encoder_type = encoder_type
    k = k if k is not None else CONFIG.coverage.sae_compile_k
    topk_aux = topk_aux if topk_aux is not None else CONFIG.coverage.sae_compile_topk_aux
    topk_apply_relu = topk_apply_relu if topk_apply_relu is not None else CONFIG.coverage.sae_compile_topk_apply_relu
    runtime = resolve_encoder_runtime(
            dtype=dtype,
            device=device,
            master_weights_dtype=master_weights_dtype,
            forward_autocast_enabled=forward_autocast_enabled,
            forward_autocast_dtype=forward_autocast_dtype,
            )
    resolved_device = cast(Device, runtime["device"])
    resolved_model_dtype = _resolve_bag_master_dtype(
            decoder_implementation=decoder_implementation,
            device=resolved_device,
            model_dtype=runtime["model_dtype"],
            workload="SAE compile case",
            )
    resolved_iters = iters if iters is not None else CONFIG.coverage.num_iters
    resolved_warmup = warmup if warmup is not None else CONFIG.coverage.num_warmup_iters
    resolved_lr = lr if lr is not None else CONFIG.sae.base_lr
    step_input_dtype = runtime["input_dtype"] if runtime["autocast_enabled"] else resolved_model_dtype

    log_workload_start(
            "SAE compile case",
            encoder_type=canonical_encoder_type,
            encoder_implementation=_encoder_display_impl(encoder_implementation),
            decoder_implementation=_decoder_display_impl(decoder_implementation),
            compile_variant=compile_variant,
            d_in=d_in,
            d_hidden=d_hidden,
            k=k,
            batch_size=batch_size,
            input_dtype=dtype,
            master_weights_dtype=resolved_model_dtype,
            forward_autocast_enabled=runtime["autocast_enabled"],
            forward_autocast_dtype=runtime["autocast_dtype"],
            device=resolved_device,
            iters=resolved_iters,
            warmup=resolved_warmup,
            )

    baseline = prepare_workload_runtime(resolved_device)
    model = None
    try:
        model = _make_sae_model(
                encoder_type=canonical_encoder_type,
                encoder_implementation=encoder_implementation,
                decoder_implementation=decoder_implementation,
                dimension=d_in,
                latent_dimension=d_hidden,
                topk=k,
                topk_aux=topk_aux,
                topk_apply_relu=topk_apply_relu,
                device=resolved_device,
                model_dtype=resolved_model_dtype,
                seed=seed,
                )
        if canonical_encoder_type == "dynamic":
            _ = _calibrate_dynamic_bias_for_target_nnz(
                    weight_HD=model.encoder_weight,
                    bias_H=model.encoder_bias,
                    d_in=model.dimension,
                    target_nnz_per_sample=max(1, min(k, model.latent_dimension - 1)),
                    )
        model = compile_with_variant(
                model,
                compile_variant=cast(Any, compile_variant),
                fullgraph=False,
                float32_matmul_precision=CONFIG.compilation.float32_matmul_precision,
                )
        generator = torch.Generator(device=resolved_device).manual_seed(seed + 7)
        optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=resolved_lr,
                betas=(CONFIG.optimizer.adamw_beta1, CONFIG.optimizer.adamw_beta2),
                eps=CONFIG.optimizer.adamw_epsilon,
                weight_decay=CONFIG.optimizer.adamw_weight_decay,
                )
        last_loss = {"value": float("nan")}

        def step_fn() -> None:
            x_BD = torch.randn((batch_size, d_in), generator=generator, device=resolved_device, dtype=step_input_dtype)
            optimizer.zero_grad(set_to_none=True)
            with forward_autocast_context(
                    str(resolved_device),
                    autocast_enabled=runtime["autocast_enabled"],
                    autocast_dtype=runtime["autocast_dtype"],
                    ):
                _, decoder_out = model(x_BD)
                loss = _sae_loss(decoder_out)
            loss.backward()
            optimizer.step()
            last_loss["value"] = float(loss.detach().item())

        reset_runtime_peak_memory(resolved_device)
        latency_ms = average_step_latency_ms(
                step_fn,
                iters=resolved_iters,
                warmup=resolved_warmup,
                use_cuda_events=is_cuda_device(resolved_device),
                )
        peak_mem_gb = runtime_incremental_peak_memory_gb(
                resolved_device,
                baseline_allocated_gb=baseline["allocated_gb"],
                )
        throughput = float("inf") if latency_ms <= 0 else (batch_size * 1000.0) / float(latency_ms)
        return {
            "compile_variant"          : compile_variant,
            "latency_ms"               : float(latency_ms),
            "throughput_examples_per_s": float(throughput),
            "peak_mem_gb"              : float(peak_mem_gb),
            "last_loss"                : float(last_loss["value"]),
            "status"                   : "ok",
            "error"                    : None,
            }
    except Exception as exc:
        return {
            "compile_variant"          : compile_variant,
            "latency_ms"               : float("nan"),
            "throughput_examples_per_s": float("nan"),
            "peak_mem_gb"              : float("nan"),
            "last_loss"                : float("nan"),
            "status"                   : "error",
            "error"                    : str(exc),
            }
    finally:
        if model is not None:
            offload_model(model, resolved_device)
        release_workload_runtime(resolved_device)


def run_sae_trainer_checkpoint_resume_case(
        *,
        dimension: int = 64,
        latent_dimension: int = 512,
        batch_size: int = 64,
        num_steps_first: int = 4,
        num_steps_second: int = 6,
        seed: int = 42,
        device: Device = "cpu",
        ) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="msae_sae_ckpt_") as tmpdir:
        common_sae_cfg = {
            "device"                          : device,
            "batch_size"                      : batch_size,
            "input_dtype"                     : "float32",
            "num_steps"                       : num_steps_first,
            "base_lr"                         : 5e-5,
            "grad_clip"                       : 1.0,
            "latent_dimension"                : latent_dimension,
            "encoder_type"                    : "dynamic",
            "encoder_implementation"          : "torch",
            "decoder_implementation"          : "torch",
            "start_with_torch"                : False,
            "switch_to_config_impl_after_step": None,
            "lambda_value"                    : 0.0,
            "lambda_schedule_enabled"         : False,
            "lr_schedule_enabled"             : False,
            "dead_latent_resampling_enabled"  : False,
            "checkpoint_enabled"              : True,
            "checkpoint_directory"            : tmpdir,
            "checkpoint_save_every_steps"     : 2,
            "checkpoint_save_final"           : True,
            "checkpoint_keep_last_n"          : None,
            "checkpoint_resume"               : True,
            "checkpoint_save_optimizer_state" : True,
            "checkpoint_load_optimizer_state" : True,
            "checkpoint_strict_shapes"        : True,
            }
        common_mixed_precision_cfg = {
            "master_weights_dtype"     : "float32",
            "forward_autocast_enabled" : False,
            "forward_autocast_dtype"   : "bfloat16",
            "backward_autocast_enabled": False,
            "gradient_dtype"           : "float32",
            }

        with configuration(
                sae=common_sae_cfg,
                mixed_precision=common_mixed_precision_cfg,
                compilation={"sae_compile_variant": "none"},
                optimizer={
                    "optimizer_name"    : "adamw",
                    "adamw_beta1"       : 0.9,
                    "adamw_beta2"       : 0.999,
                    "adamw_epsilon"     : 1e-15,
                    "adamw_weight_decay": 0.0,
                    },
                ):
            dataset_first = _SyntheticActivationDataset(
                    dimension=dimension,
                    batch_size=batch_size,
                    seed=seed,
                    dtype=torch.float32,
                    )
            trainer_first = SAETrainer(dataset_first)
            trainer_first.train(resume=False)
            first_step = int(trainer_first.step)
            first_tokens_seen = int(trainer_first.tokens_seen)
            checkpoints_after_first = list_sae_checkpoints(tmpdir)

        with configuration(
                sae={**common_sae_cfg, "num_steps": num_steps_second},
                mixed_precision=common_mixed_precision_cfg,
                compilation={"sae_compile_variant": "none"},
                optimizer={
                    "optimizer_name"    : "adamw",
                    "adamw_beta1"       : 0.9,
                    "adamw_beta2"       : 0.999,
                    "adamw_epsilon"     : 1e-15,
                    "adamw_weight_decay": 0.0,
                    },
                ):
            dataset_second = _SyntheticActivationDataset(
                    dimension=dimension,
                    batch_size=batch_size,
                    seed=seed + 1,
                    dtype=torch.float32,
                    )
            trainer_second = SAETrainer(dataset_second)
            trainer_second.load(resume=True)
            resumed_step = int(trainer_second.step)
            trainer_second.train(resume=True)
            final_step = int(trainer_second.step)
            final_tokens_seen = int(trainer_second.tokens_seen)
            checkpoints_after_second = list_sae_checkpoints(tmpdir)
            latest_checkpoint = latest_sae_checkpoint_path(tmpdir)

    return {
        "status"                       : "ok",
        "dimension"                    : int(dimension),
        "latent_dimension"             : int(latent_dimension),
        "batch_size"                   : int(batch_size),
        "num_steps_first"              : int(num_steps_first),
        "num_steps_second"             : int(num_steps_second),
        "first_step"                   : first_step,
        "resumed_step"                 : resumed_step,
        "final_step"                   : final_step,
        "first_tokens_seen"            : first_tokens_seen,
        "final_tokens_seen"            : final_tokens_seen,
        "checkpoint_count_after_first" : len(checkpoints_after_first),
        "checkpoint_count_after_second": len(checkpoints_after_second),
        "latest_checkpoint_exists"     : bool(latest_checkpoint is not None),
        }


def run_sae_trainer_switch_case(
        *,
        dimension: int = 64,
        latent_dimension: int = 1024,
        batch_size: int = 64,
        num_steps: int = 6,
        switch_after_step: int = 2,
        seed: int = 42,
        device: Device = "cuda",
        ) -> dict[str, Any]:
    with configuration(
            sae={
                "device"                          : device,
                "batch_size"                      : batch_size,
                "input_dtype"                     : "float32",
                "num_steps"                       : num_steps,
                "base_lr"                         : 5e-5,
                "grad_clip"                       : 1.0,
                "latent_dimension"                : latent_dimension,
                "encoder_type"                    : "dynamic",
                "encoder_implementation"          : "gather",
                "decoder_implementation"          : "gather",
                "start_with_torch"                : True,
                "switch_to_config_impl_after_step": switch_after_step,
                "lambda_value"                    : 0.0,
                "lambda_schedule_enabled"         : False,
                "lr_schedule_enabled"             : False,
                "dead_latent_resampling_enabled"  : False,
                "checkpoint_enabled"              : False,
                },
            mixed_precision={
                "master_weights_dtype"     : "float32",
                "forward_autocast_enabled" : False,
                "forward_autocast_dtype"   : "bfloat16",
                "backward_autocast_enabled": False,
                "gradient_dtype"           : "float32",
                },
            compilation={"sae_compile_variant": "none"},
            optimizer={
                "optimizer_name"    : "adamw",
                "adamw_beta1"       : 0.9,
                "adamw_beta2"       : 0.999,
                "adamw_epsilon"     : 1e-15,
                "adamw_weight_decay": 0.0,
                },
            ):
        dataset = _SyntheticActivationDataset(
                dimension=dimension,
                batch_size=batch_size,
                seed=seed,
                dtype=torch.float32,
                )
        trainer = SAETrainer(dataset)
        trainer.load(resume=False)
        initial_encoder_impl = str(trainer.sae.encoder_implementation)
        initial_decoder_impl = str(trainer.sae.decoder_implementation)
        trainer.train(resume=False)
        final_encoder_impl = str(trainer.sae.encoder_implementation)
        final_decoder_impl = str(trainer.sae.decoder_implementation)

    switched = (
            initial_encoder_impl == "torch"
            and initial_decoder_impl == "torch"
            and final_encoder_impl == "gather"
            and final_decoder_impl == "gather"
    )

    return {
        "status"                        : "ok",
        "dimension"                     : int(dimension),
        "latent_dimension"              : int(latent_dimension),
        "batch_size"                    : int(batch_size),
        "num_steps"                     : int(num_steps),
        "switch_after_step"             : int(switch_after_step),
        "initial_encoder_implementation": initial_encoder_impl,
        "initial_decoder_implementation": initial_decoder_impl,
        "final_encoder_implementation"  : final_encoder_impl,
        "final_decoder_implementation"  : final_decoder_impl,
        "switched"                      : bool(switched),
        }
