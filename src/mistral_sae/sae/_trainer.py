"""
@author Concordance / Rémy SIAHAAN
"""

from __future__ import annotations

import logging
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from typing_extensions import Any, cast

from mistral_sae.common import Device, compile_with_variant, is_cuda_device, parse_dtype
from mistral_sae.config import CONFIG
from mistral_sae.data import ActivationDataset
from mistral_sae.logging import logger
from mistral_sae.sae._checkpoint import (latest_sae_checkpoint_path, list_sae_checkpoints, load_sae_checkpoint,
                                         save_sae_checkpoint)
from mistral_sae.sae._sae import SAE


class _NullWandbRun:
    def log(self, *_args, **_kwargs) -> None:
        return None

    def finish(self) -> None:
        return None


def _linear_schedule(
        *,
        enabled: bool,
        step: int,
        start_step: int,
        end_step: int,
        start_value: float,
        end_value: float,
        default_value: float,
        ) -> float:
    if not enabled:
        return float(default_value)
    if end_step <= start_step:
        return float(end_value if step >= end_step else start_value)
    if step <= start_step:
        return float(start_value)
    if step >= end_step:
        return float(end_value)
    alpha = float(step - start_step) / float(end_step - start_step)
    return float(start_value + alpha * (end_value - start_value))


def _float_is_finite(value: float) -> bool:
    return math.isfinite(float(value))


class SAETrainer:
    activation_dataset: ActivationDataset
    sae: SAE
    optimizer: torch.optim.Optimizer
    loaded: bool
    step: int
    tokens_seen: int
    latent_activity_ema: torch.Tensor

    def __init__(
            self,
            activation_dataset: ActivationDataset,
            *,
            sae: SAE | None = None,
            reporter: Any | None = None,
            ) -> None:
        self.activation_dataset = activation_dataset
        self.sae = sae if sae is not None else cast(SAE, None)
        self.reporter = reporter
        self.loaded = False
        self.step = 0
        self.tokens_seen = 0
        self._iter = None
        self._dimension = 0
        self._latent_dimension = 0
        self._target_encoder_impl = CONFIG.sae.encoder_implementation
        self._target_decoder_impl = CONFIG.sae.decoder_implementation
        self._impl_switch_done = True
        self._wandb_module = None
        self._wandb_run = _NullWandbRun()
        self._scaler = None
        self._compiled_sae = None
        self._nonfinite_steps = 0

    def _notify_reporter(self, method_name: str, **payload: Any) -> None:
        reporter = self.reporter
        if reporter is None:
            return
        method = getattr(reporter, method_name, None)
        if method is None:
            return
        try:
            method(**payload)
        except Exception as exc:
            logger.warning("Reporter callback %s failed: %s", method_name, str(exc))

    @property
    def device(self) -> Device:
        return cast(Device, CONFIG.sae.device)

    @property
    def input_dtype(self) -> torch.dtype:
        return parse_dtype(CONFIG.sae.input_dtype)

    @property
    def model_dtype(self) -> torch.dtype:
        return parse_dtype(CONFIG.mixed_precision.master_weights_dtype)

    @property
    def autocast_dtype(self) -> torch.dtype:
        return parse_dtype(CONFIG.mixed_precision.forward_autocast_dtype)

    def _resolve_latent_dimension(self, d_in: int) -> int:
        if CONFIG.sae.latent_dimension is not None:
            return int(CONFIG.sae.latent_dimension)
        return int(round(float(d_in) * float(CONFIG.sae.latent_multiplier)))

    def _build_sae(
            self,
            *,
            dimension: int,
            latent_dimension: int,
            encoder_implementation: str,
            decoder_implementation: str,
            ) -> SAE:
        return SAE(
                dimension=dimension,
                latent_dimension=latent_dimension,
                encoder_type=CONFIG.sae.encoder_type,
                encoder_implementation=cast(Any, encoder_implementation),
                decoder_implementation=cast(Any, decoder_implementation),
                topk=int(CONFIG.sae.topk),
                topk_aux=int(CONFIG.sae.topk_aux),
                topk_apply_relu=bool(CONFIG.sae.topk_apply_relu),
                tied_init=bool(CONFIG.sae.tied_init),
                device=self.device,
                dtype=self.model_dtype,
                )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        name = str(CONFIG.optimizer.optimizer_name).lower()
        kwargs = {
            "lr"          : float(CONFIG.sae.base_lr),
            "betas"       : (float(CONFIG.optimizer.adamw_beta1), float(CONFIG.optimizer.adamw_beta2)),
            "eps"         : float(CONFIG.optimizer.adamw_epsilon),
            "weight_decay": float(CONFIG.optimizer.adamw_weight_decay),
            }
        if name == "adamw":
            return torch.optim.AdamW(self.sae.parameters(), **kwargs)
        if name == "adam":
            return torch.optim.Adam(self.sae.parameters(), **kwargs)
        raise ValueError(f"Unsupported optimizer_name={CONFIG.optimizer.optimizer_name}")

    def _configure_scaler(self) -> None:
        use_scaler = (
                is_cuda_device(self.device)
                and bool(CONFIG.mixed_precision.forward_autocast_enabled)
                and self.autocast_dtype == torch.float16
        )
        self._scaler = torch.amp.GradScaler(enabled=use_scaler)

    def _forward_autocast_context(self):
        if not CONFIG.mixed_precision.forward_autocast_enabled:
            return nullcontext()
        if not is_cuda_device(self.device):
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def _backward_autocast_context(self):
        if not CONFIG.mixed_precision.backward_autocast_enabled:
            return nullcontext()
        if not is_cuda_device(self.device):
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def _prepare_batch(self, x: torch.Tensor) -> torch.Tensor:
        if CONFIG.mixed_precision.forward_autocast_enabled and is_cuda_device(self.device):
            dtype = self.input_dtype
        else:
            dtype = self.model_dtype
        return x.to(device=self.device, dtype=dtype, non_blocking=CONFIG.llm.non_blocking)

    def _current_lambda(self) -> float:
        return _linear_schedule(
                enabled=bool(CONFIG.sae.lambda_schedule_enabled),
                step=self.step,
                start_step=int(CONFIG.sae.lambda_schedule_start_step),
                end_step=int(CONFIG.sae.lambda_schedule_end_step),
                start_value=float(CONFIG.sae.lambda_schedule_start_value),
                end_value=float(CONFIG.sae.lambda_schedule_end_value),
                default_value=float(CONFIG.sae.lambda_value),
                )

    def _current_lr(self) -> float:
        scale = _linear_schedule(
                enabled=bool(CONFIG.sae.lr_schedule_enabled),
                step=self.step,
                start_step=int(CONFIG.sae.lr_schedule_start_step),
                end_step=int(CONFIG.sae.lr_schedule_end_step),
                start_value=float(CONFIG.sae.lr_schedule_start_scale),
                end_value=float(CONFIG.sae.lr_schedule_end_scale),
                default_value=1.0,
                )
        return float(CONFIG.sae.base_lr) * float(scale)

    def _set_optimizer_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)

    def _safe_quantile(self, values: torch.Tensor, q: float) -> float:
        flat = values.reshape(-1).to(dtype=torch.float32)
        numel = int(flat.numel())
        if numel == 0:
            return 0.0
        if numel == 1:
            return float(flat[0].item())

        if q <= 0.0:
            return float(flat.min().item())
        if q >= 1.0:
            return float(flat.max().item())

        max_points = 1_000_000
        if numel > max_points:
            stride = int(math.ceil(numel / float(max_points)))
            flat = flat[::stride]
            numel = int(flat.numel())

        try:
            return float(torch.quantile(flat, q).item())
        except RuntimeError:
            k = int(round(q * (numel - 1))) + 1
            k = min(max(1, k), numel)
            return float(flat.kthvalue(k).values.item())

    def _should_log_step(self) -> bool:
        return self.step % max(1, int(CONFIG.sae.log_every)) == 0

    def _should_log_heavy_step(self) -> bool:
        heavy_every = int(CONFIG.sae.more_metrics_every)
        if heavy_every == 0:
            return False
        return self._should_log_step() and self.step % heavy_every == 0

    def _core_sparsity_metrics(self, encoder_out) -> dict[str, float]:
        coo = encoder_out.to_coo()
        abs_act = coo.act.detach().abs()
        denom = max(1, int(encoder_out.batch_size) * int(encoder_out.dimension))
        l1 = float(abs_act.sum().item()) / float(denom)
        batch_size = max(1, int(encoder_out.batch_size))
        nnz_by_token = coo.idxB.bincount(minlength=batch_size).to(dtype=torch.float32)

        return {
            "l1_mean"   : float(l1),
            "nnz/mean"  : float(nnz_by_token.mean().item()),
            "nnz/median": self._safe_quantile(nnz_by_token, 0.5),
            "nnz/p90"   : self._safe_quantile(nnz_by_token, 0.9),
            "nnz/p99"   : self._safe_quantile(nnz_by_token, 0.99),
            }

    def _dead_latent_count(self) -> int:
        threshold = float(CONFIG.sae.dead_latent_activity_threshold)
        return int((self.latent_activity_ema < threshold).sum().item())

    def _heavy_diagnostic_metrics(self, *, encoder_out, x: torch.Tensor, recon: torch.Tensor) -> dict[str, float]:
        coo = encoder_out.to_coo()
        batch_size = max(1, int(encoder_out.batch_size))
        latent_dim = max(1, int(encoder_out.dimension))

        latent_counts = coo.idxH.bincount(minlength=latent_dim).to(dtype=torch.float32)
        latent_freq = latent_counts / float(batch_size)

        active_pos = coo.act.detach().to(dtype=torch.float32)
        active_pos = active_pos[active_pos > 0]

        residual = (x.detach() - recon.detach()).to(dtype=torch.float32)
        x_float = x.detach().to(dtype=torch.float32)
        residual_flat = residual.reshape(-1)
        x_flat = x_float.reshape(-1)

        residual_norm = float(torch.linalg.vector_norm(residual_flat).item())
        x_centered = x_flat - x_flat.mean()
        residual_centered = residual_flat - residual_flat.mean()
        corr_denom = torch.sqrt((x_centered.square().sum() * residual_centered.square().sum()).clamp_min(1e-12))
        corr = float((x_centered * residual_centered).sum().div(corr_denom).item())

        residual_var = float(residual_flat.var(unbiased=False).item())
        x_var = float(x_flat.var(unbiased=False).item())
        explained_variance = float(1.0 - (residual_var / max(x_var, 1e-12)))

        return {
            "latent_freq/mean"           : float(latent_freq.mean().item()),
            "latent_freq/p50"            : self._safe_quantile(latent_freq, 0.5),
            "latent_freq/p90"            : self._safe_quantile(latent_freq, 0.9),
            "latent_freq/p99"            : self._safe_quantile(latent_freq, 0.99),
            "latent_freq/max"            : float(latent_freq.max().item()) if latent_freq.numel() > 0 else 0.0,
            "latent_freq/pct_0p1_to_1"   : float(
                    ((latent_freq > 0.001) & (latent_freq < 0.01)).float().mean().item() * 100.0),
            "latent_freq/pct_1_to_10"    : float(
                    ((latent_freq > 0.01) & (latent_freq < 0.1)).float().mean().item() * 100.0),
            "latent_freq/pct_gt_10"      : float((latent_freq > 0.1).float().mean().item() * 100.0),
            "active_amp/mean"            : float(active_pos.mean().item()) if active_pos.numel() > 0 else 0.0,
            "active_amp/std"             : float(
                    active_pos.std(unbiased=False).item()) if active_pos.numel() > 0 else 0.0,
            "active_amp/p99"             : self._safe_quantile(active_pos, 0.99),
            "residual/norm"              : residual_norm,
            "residual/corr_x"            : corr,
            "residual/explained_variance": explained_variance,
            }

    def _update_activity_ema(self, encoder_out) -> None:
        coo = encoder_out.to_coo()
        activity = torch.zeros((self._latent_dimension,), device=self.device, dtype=torch.float32)
        activity.scatter_add_(0, coo.idxH, coo.act.detach().abs().to(dtype=torch.float32))
        activity /= float(max(1, encoder_out.batch_size))
        decay = float(CONFIG.sae.dead_latent_activity_ema_decay)
        self.latent_activity_ema.mul_(decay).add_((1.0 - decay) * activity)

    def _zero_optimizer_state_for_dead_latents(self, dead_indices: torch.Tensor) -> None:
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                state = self.optimizer.state.get(parameter, None)
                if not state:
                    continue
                for key in ("exp_avg", "exp_avg_sq"):
                    tensor = state.get(key, None)
                    if tensor is None:
                        continue
                    if parameter is self.sae.encoder_weight and tensor.ndim == 2:
                        tensor[dead_indices, :] = 0
                    elif parameter is self.sae.encoder_bias and tensor.ndim == 1:
                        tensor[dead_indices] = 0
                    elif parameter is self.sae.decoder_weight and tensor.ndim == 2:
                        if self.sae.decoder.stores_weight_as_transpose:
                            tensor[dead_indices, :] = 0
                        else:
                            tensor[:, dead_indices] = 0

    def _resample_dead_latents(self) -> int:
        if not CONFIG.sae.dead_latent_resampling_enabled:
            return 0
        if int(CONFIG.sae.dead_latent_resample_every_steps) <= 0:
            return 0
        if self.step < int(CONFIG.sae.dead_latent_resample_min_step):
            return 0
        if self.step % int(CONFIG.sae.dead_latent_resample_every_steps) != 0:
            return 0

        dead_mask = self.latent_activity_ema < float(CONFIG.sae.dead_latent_activity_threshold)
        dead_indices = dead_mask.nonzero(as_tuple=False).flatten()
        if dead_indices.numel() == 0:
            return 0

        with torch.no_grad():
            decoder_weight = self.sae.decoder_weight_as_encoder_layout
            encoder_weight = self.sae.encoder_weight
            encoder_bias = self.sae.encoder_bias

            new_rows = torch.randn(
                    (dead_indices.numel(), self._dimension),
                    device=self.device,
                    dtype=decoder_weight.dtype,
                    )
            new_rows = torch.nn.functional.normalize(new_rows, p=2.0, dim=1)

            row_norms = torch.linalg.vector_norm(decoder_weight, dim=1)
            live_norms = row_norms[~dead_mask]
            if live_norms.numel() > 0:
                target_norm = float(live_norms.mean().item())
            else:
                target_norm = float(CONFIG.sae.dead_latent_fallback_decoder_row_norm)
            new_rows = new_rows * target_norm

            decoder_weight[dead_indices, :] = new_rows
            encoder_weight[dead_indices, :] = new_rows
            if encoder_bias is not None:
                encoder_bias[dead_indices] = 0
            self.latent_activity_ema[dead_indices] = 0

        self._zero_optimizer_state_for_dead_latents(dead_indices)
        return int(dead_indices.numel())

    def _needs_switch(self) -> bool:
        if self._impl_switch_done:
            return False
        switch_step = CONFIG.sae.switch_to_config_impl_after_step
        if switch_step is None:
            return False
        return self.step >= int(switch_step)

    def _switch_to_target_implementation(self) -> None:
        if self._impl_switch_done:
            return
        logger.info(
                "Switching SAE implementations at step=%d -> encoder=%s decoder=%s",
                self.step,
                self._target_encoder_impl,
                self._target_decoder_impl,
                )
        target = self._build_sae(
                dimension=self._dimension,
                latent_dimension=self._latent_dimension,
                encoder_implementation=self._target_encoder_impl,
                decoder_implementation=self._target_decoder_impl,
                )
        with torch.no_grad():
            target.encoder_weight.copy_(self.sae.encoder_weight)
            if target.encoder_bias is not None and self.sae.encoder_bias is not None:
                target.encoder_bias.copy_(self.sae.encoder_bias)
            target.decoder_weight_as_encoder_layout.copy_(self.sae.decoder_weight_as_encoder_layout)
            if target.decoder_bias is not None and self.sae.decoder_bias is not None:
                target.decoder_bias.copy_(self.sae.decoder_bias)
        self.sae = target.to(device=self.device)
        self._configure_sae_compilation()
        self.optimizer = self._build_optimizer()
        self._set_optimizer_lr(self._current_lr())
        self._configure_scaler()
        self._impl_switch_done = True

    def _checkpoint_path_to_resume(self) -> Path | None:
        explicit_path = CONFIG.sae.checkpoint_resume_path
        if explicit_path is not None:
            path = Path(explicit_path)
            return path if path.exists() else None
        return latest_sae_checkpoint_path(CONFIG.sae.checkpoint_directory)

    def _prune_checkpoints(self) -> None:
        keep_last_n = CONFIG.sae.checkpoint_keep_last_n
        if keep_last_n is None or keep_last_n <= 0:
            return
        checkpoints = list_sae_checkpoints(CONFIG.sae.checkpoint_directory)
        if len(checkpoints) <= keep_last_n:
            return
        for path in checkpoints[: len(checkpoints) - keep_last_n]:
            path.unlink(missing_ok=True)

    def _save_checkpoint(self, *, final: bool = False) -> Path | None:
        if not CONFIG.sae.checkpoint_enabled:
            return None
        if final:
            if not CONFIG.sae.checkpoint_save_final:
                return None
            filename = f"sae_final_step_{self.step:08d}.pt"
        else:
            save_every = int(CONFIG.sae.checkpoint_save_every_steps)
            if save_every <= 0 or self.step <= 0 or self.step % save_every != 0:
                return None
            filename = f"sae_step_{self.step:08d}.pt"

        path = Path(CONFIG.sae.checkpoint_directory) / filename
        saved = save_sae_checkpoint(
                path,
                sae=self.sae,
                step=self.step,
                tokens_seen=self.tokens_seen,
                optimizer=self.optimizer,
                trainer_state={"latent_activity_ema": self.latent_activity_ema.detach().cpu().clone()},
                save_optimizer_state=bool(CONFIG.sae.checkpoint_save_optimizer_state),
                )
        self._prune_checkpoints()
        return saved

    def _resume_if_requested(self, *, resume: bool | None) -> None:
        should_resume = bool(CONFIG.sae.checkpoint_resume) if resume is None else bool(resume)
        if not should_resume or not bool(CONFIG.sae.checkpoint_enabled):
            return
        path = self._checkpoint_path_to_resume()
        if path is None:
            logger.info("No SAE checkpoint found; starting from scratch.")
            return

        state = load_sae_checkpoint(
                path,
                sae=self.sae,
                optimizer=self.optimizer,
                load_optimizer_state=bool(CONFIG.sae.checkpoint_load_optimizer_state),
                strict_shapes=bool(CONFIG.sae.checkpoint_strict_shapes),
                map_location=self.device,
                )
        self.step = int(state.step)
        self.tokens_seen = int(state.tokens_seen)
        latent_activity = state.trainer_state.get("latent_activity_ema")
        if isinstance(latent_activity, torch.Tensor):
            self.latent_activity_ema.copy_(latent_activity.to(device=self.device, dtype=self.latent_activity_ema.dtype))
        logger.info("Resumed SAE training from checkpoint=%s", str(path))

    def _init_wandb(self) -> None:
        if not CONFIG.wandb.enabled:
            self._wandb_module = None
            self._wandb_run = _NullWandbRun()
            return
        try:
            import wandb
        except Exception as exc:
            logger.warning("wandb is enabled but import failed: %s. Continuing without wandb.", str(exc))
            self._wandb_module = None
            self._wandb_run = _NullWandbRun()
            return

        self._wandb_module = wandb
        self._wandb_run = wandb.init(
                project=CONFIG.wandb.project,
                name=CONFIG.wandb.run_name,
                entity=CONFIG.wandb.entity,
                group=CONFIG.wandb.group,
                tags=CONFIG.wandb.tags,
                mode=CONFIG.wandb.mode,
                config={
                    "dimension"             : self._dimension,
                    "latent_dimension"      : self._latent_dimension,
                    "num_steps"             : CONFIG.sae.num_steps,
                    "base_lr"               : CONFIG.sae.base_lr,
                    "lambda"                : CONFIG.sae.lambda_value,
                    "encoder_type"          : CONFIG.sae.encoder_type,
                    "encoder_implementation": self.sae.encoder_implementation,
                    "decoder_implementation": self.sae.decoder_implementation,
                    },
                )
        self._rebind_logger_stream_to_stdout()

    def _wandb_log(self, payload: dict[str, Any]) -> None:
        if self._wandb_module is None:
            return
        self._wandb_run.log(payload, step=self.step)

    def _rebind_logger_stream_to_stdout(self) -> None:
        rebind = getattr(logger, "rebind_stdout", None)
        if callable(rebind):
            rebind()
            return
        py_logger = getattr(logger, "_logger", None)
        if not isinstance(py_logger, logging.Logger):
            return
        for handler in py_logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                try:
                    handler.setStream(sys.stdout)
                except Exception:
                    continue

    def _build_or_validate_sae(self) -> None:
        if self.sae is not None:
            self.sae.to(device=self.device)
            self._dimension = int(self.sae.dimension)
            self._latent_dimension = int(self.sae.latent_dimension)
            self._impl_switch_done = (
                    self.sae.encoder_implementation == self._target_encoder_impl
                    and self.sae.decoder_implementation == self._target_decoder_impl
            )
            return

        self._dimension = int(self.activation_dataset.embedding_dim)
        self._latent_dimension = self._resolve_latent_dimension(self._dimension)
        if self._latent_dimension <= 0:
            raise ValueError(f"Invalid latent_dimension={self._latent_dimension}.")

        if CONFIG.sae.start_with_torch:
            initial_encoder_impl = "torch"
            initial_decoder_impl = "torch"
            self._impl_switch_done = (
                    initial_encoder_impl == self._target_encoder_impl
                    and initial_decoder_impl == self._target_decoder_impl
            )
        else:
            initial_encoder_impl = self._target_encoder_impl
            initial_decoder_impl = self._target_decoder_impl
            self._impl_switch_done = True

        self.sae = self._build_sae(
                dimension=self._dimension,
                latent_dimension=self._latent_dimension,
                encoder_implementation=initial_encoder_impl,
                decoder_implementation=initial_decoder_impl,
                )

    def _configure_sae_compilation(self) -> None:
        self._compiled_sae = self.sae
        compile_variant = CONFIG.compilation.sae_compile_variant
        if compile_variant == "none":
            return
        self._compiled_sae = compile_with_variant(
                self.sae,
                compile_variant=compile_variant,
                fullgraph=False,
                float32_matmul_precision=CONFIG.compilation.float32_matmul_precision,
                )
        logger.info(
                "SAE compilation enabled: variant=%s",
                compile_variant,
                )

    def load(self, *, resume: bool | None = None) -> None:
        if self.loaded:
            return
        self.activation_dataset.load()
        self._build_or_validate_sae()
        self._configure_sae_compilation()
        self.optimizer = self._build_optimizer()
        self._configure_scaler()
        self._set_optimizer_lr(self._current_lr())

        self.latent_activity_ema = torch.zeros((self._latent_dimension,), device=self.device, dtype=torch.float32)
        self._iter = iter(self.activation_dataset)
        self._resume_if_requested(resume=resume)
        if self._needs_switch():
            self._switch_to_target_implementation()
        self._init_wandb()
        self.loaded = True
        logger.info(
                "Loaded SAETrainer (d_in=%d, d_hidden=%d, device=%s, encoder=%s/%s, decoder=%s)",
                self._dimension,
                self._latent_dimension,
                self.device,
                self.sae.encoder_type,
                self.sae.encoder_implementation,
                self.sae.decoder_implementation,
                )
        self._notify_reporter(
                "on_loaded",
                d_in=self._dimension,
                d_hidden=self._latent_dimension,
                step=self.step,
                device=self.device,
                encoder_type=self.sae.encoder_type,
                encoder_implementation=self.sae.encoder_implementation,
                decoder_implementation=self.sae.decoder_implementation,
                )

    def _next_batch(self) -> torch.Tensor:
        assert self._iter is not None
        try:
            x = next(self._iter)
        except StopIteration:
            self._iter = iter(self.activation_dataset)
            x = next(self._iter)
        return self._prepare_batch(x)

    def _clip_grad(self) -> float:
        max_norm = float(CONFIG.sae.grad_clip)
        if max_norm <= 0:
            return 0.0
        grad_norm = torch.nn.utils.clip_grad_norm_(self.sae.parameters(), max_norm=max_norm)
        if isinstance(grad_norm, torch.Tensor):
            return float(grad_norm.detach().item())
        return float(grad_norm)

    @staticmethod
    def _tensor_is_finite(x: torch.Tensor) -> bool:
        return bool(torch.isfinite(x).all().item())

    def _grads_are_finite(self) -> bool:
        for parameter in self.sae.parameters():
            if parameter.grad is None:
                continue
            if not self._tensor_is_finite(parameter.grad.detach()):
                return False
        return True

    def _sanitize_nonfinite_states(self) -> int:
        fixed = 0
        with torch.no_grad():
            for parameter in self.sae.parameters():
                bad = ~torch.isfinite(parameter)
                if bool(bad.any().item()):
                    fixed += int(bad.sum().item())
                    parameter[bad] = 0
            for state in self.optimizer.state.values():
                if not isinstance(state, dict):
                    continue
                for value in state.values():
                    if not isinstance(value, torch.Tensor):
                        continue
                    bad = ~torch.isfinite(value)
                    if bool(bad.any().item()):
                        fixed += int(bad.sum().item())
                        value[bad] = 0
        return fixed

    def _nonfinite_metrics(self, *, lr: float, lmbda: float) -> dict[str, Any]:
        metrics = {
            "step"                : self.step,
            "tokens_seen"         : self.tokens_seen,
            "loss"                : float("nan"),
            "recon_mse"           : float("nan"),
            "sparsity_term"       : float("nan"),
            "lambda"              : float(lmbda),
            "lr"                  : float(lr),
            "grad_norm"           : float("nan"),
            "latent_activity_mean": float(self.latent_activity_ema.mean().item()),
            "num_dead_resampled"  : 0,
            }
        if CONFIG.sae.dead_latent_resampling_enabled:
            metrics["num_dead_latents"] = int(self._dead_latent_count())
        return metrics

    def _skip_nonfinite_step(self, *, reason: str, lr: float, lmbda: float) -> dict[str, Any]:
        self.optimizer.zero_grad(set_to_none=True)
        self._nonfinite_steps += 1
        logger.warning("Non-finite values detected (%s) at step=%d. Skipping optimizer step.", reason, self.step)
        metrics = self._nonfinite_metrics(lr=lr, lmbda=lmbda)
        self._wandb_log(metrics)
        self._notify_reporter("on_step", step=self.step, metrics=metrics)
        self.step += 1
        self._save_checkpoint(final=False)
        return metrics

    def _train_step(self) -> dict[str, Any]:
        if self._needs_switch():
            self._switch_to_target_implementation()

        x = self._next_batch()
        self.tokens_seen += int(x.shape[0])
        lr = self._current_lr()
        lmbda = self._current_lambda()
        self._set_optimizer_lr(lr)
        if not self._tensor_is_finite(x):
            return self._skip_nonfinite_step(reason="input batch", lr=lr, lmbda=lmbda)
        self.optimizer.zero_grad(set_to_none=True)

        with self._forward_autocast_context():
            encoder_out, decoder_out = self._compiled_sae(x)
            recon_mse = F.mse_loss(decoder_out.recon, x, reduction="none").sum(dim=1).mean()
            sparsity_term = decoder_out.sparsity_term
            loss = recon_mse + (lmbda * sparsity_term)
        loss_value = float(loss.detach().item())
        recon_value = float(recon_mse.detach().item())
        sparsity_value = float(sparsity_term.detach().item())
        if not (_float_is_finite(loss_value) and _float_is_finite(recon_value) and _float_is_finite(sparsity_value)):
            return self._skip_nonfinite_step(reason="forward outputs", lr=lr, lmbda=lmbda)

        grad_norm = 0.0
        scaler_enabled = bool(self._scaler is not None and self._scaler.is_enabled())
        if scaler_enabled:
            self._scaler.scale(loss).backward()
            self._scaler.unscale_(self.optimizer)
            if not self._grads_are_finite():
                self._scaler.update()
                return self._skip_nonfinite_step(reason="gradients", lr=lr, lmbda=lmbda)
            grad_norm = self._clip_grad()
            if not _float_is_finite(grad_norm):
                self._scaler.update()
                return self._skip_nonfinite_step(reason="gradient norm", lr=lr, lmbda=lmbda)
            self._scaler.step(self.optimizer)
            self._scaler.update()
        else:
            with self._backward_autocast_context():
                loss.backward()
            if not self._grads_are_finite():
                return self._skip_nonfinite_step(reason="gradients", lr=lr, lmbda=lmbda)
            grad_norm = self._clip_grad()
            if not _float_is_finite(grad_norm):
                return self._skip_nonfinite_step(reason="gradient norm", lr=lr, lmbda=lmbda)
            self.optimizer.step()

        self._update_activity_ema(encoder_out)
        num_resampled = self._resample_dead_latents()
        should_log = self._should_log_step()
        should_log_heavy = self._should_log_heavy_step()

        metrics = {
            "step"                : self.step,
            "tokens_seen"         : self.tokens_seen,
            "loss"                : loss_value,
            "recon_mse"           : recon_value,
            "sparsity_term"       : sparsity_value,
            "lambda"              : float(lmbda),
            "lr"                  : float(lr),
            "grad_norm"           : float(grad_norm),
            "latent_activity_mean": float(self.latent_activity_ema.mean().item()),
            "num_dead_resampled"  : int(num_resampled),
            }
        if CONFIG.sae.dead_latent_resampling_enabled:
            metrics["num_dead_latents"] = int(self._dead_latent_count())

        if should_log:
            metrics.update(self._core_sparsity_metrics(encoder_out))
            if should_log_heavy:
                metrics.update(self._heavy_diagnostic_metrics(encoder_out=encoder_out, x=x, recon=decoder_out.recon))
            fixed = self._sanitize_nonfinite_states()
            if fixed > 0:
                self._nonfinite_steps += 1
                logger.warning("Non-finite parameter/state values reset at step=%d (count=%d).", self.step, fixed)

            logger.info(
                    "SAE/optimization | step=%d loss=%.6e recon_mse=%.6e sparsity_term=%.6e lambda=%.6e lr=%.6e "
                    "grad_norm=%.6e tokens_seen=%d",
                    self.step,
                    metrics["loss"],
                    metrics["recon_mse"],
                    metrics["sparsity_term"],
                    metrics["lambda"],
                    metrics["lr"],
                    metrics["grad_norm"],
                    metrics["tokens_seen"],
                    )
            logger.info(
                    "SAE/nnz_per_token | mean=%.2f median=%.2f p90=%.2f p99=%.2f l1_mean=%.6e",
                    metrics["nnz/mean"],
                    metrics["nnz/median"],
                    metrics["nnz/p90"],
                    metrics["nnz/p99"],
                    metrics["l1_mean"],
                    )
            if CONFIG.sae.dead_latent_resampling_enabled:
                logger.info(
                        "SAE/dead_latents | dead_count=%d resampled=%d activity_ema_mean=%.6e",
                        metrics["num_dead_latents"],
                        metrics["num_dead_resampled"],
                        metrics["latent_activity_mean"],
                        )
            if should_log_heavy:
                logger.info(
                        "SAE/latent_freq | mean=%.6f p50=%.6f p90=%.6f p99=%.6f max=%.6f pct_0p1_to_1=%.3f%% "
                        "pct_1_to_10=%.3f%% pct_gt_10=%.3f%%",
                        metrics["latent_freq/mean"],
                        metrics["latent_freq/p50"],
                        metrics["latent_freq/p90"],
                        metrics["latent_freq/p99"],
                        metrics["latent_freq/max"],
                        metrics["latent_freq/pct_0p1_to_1"],
                        metrics["latent_freq/pct_1_to_10"],
                        metrics["latent_freq/pct_gt_10"],
                        )
                logger.info(
                        "SAE/active_amplitude | mean=%.6e std=%.6e p99=%.6e",
                        metrics["active_amp/mean"],
                        metrics["active_amp/std"],
                        metrics["active_amp/p99"],
                        )
                logger.info(
                        "SAE/residual | norm=%.6e corr_x=%.6f explained_variance=%.6f",
                        metrics["residual/norm"],
                        metrics["residual/corr_x"],
                        metrics["residual/explained_variance"],
                        )
            self._wandb_log(metrics)
        elif metrics["num_dead_resampled"] > 0:
            self._wandb_log(metrics)

        self._notify_reporter("on_step", step=self.step, metrics=metrics)
        self.step += 1
        self._save_checkpoint(final=False)
        return metrics

    def train(self, *, resume: bool | None = None) -> SAE:
        self.load(resume=resume)
        self.sae.train()
        logger.info("Starting SAE training loop (step=%d, num_steps=%d).", self.step, CONFIG.sae.num_steps)
        self._notify_reporter("on_train_start", step=self.step, num_steps=int(CONFIG.sae.num_steps))

        try:
            while self.step < int(CONFIG.sae.num_steps):
                self._train_step()
            self._save_checkpoint(final=True)
            logger.info("SAE training completed at step=%d.", self.step)
            self._notify_reporter("on_train_end", step=self.step)
            return self.sae
        finally:
            self.close()

    def close(self) -> None:
        if self._wandb_module is not None:
            self._wandb_run.finish()
            self._wandb_module = None
            self._wandb_run = _NullWandbRun()
