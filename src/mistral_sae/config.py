"""
@author Concordance / Rémy SIAHAAN

Context-aware configuration utility for TOML-based settings management. Allows file loading and generation
from Pydantic models, with commenting of unset (Optional/None) values and support for field descriptions as inline
comments. A global, read-only CONFIG object proxies the settings.

Settings are loaded from `MSAE_CONFIG_PATH` (environment variable; default to
./msae-config.toml in working directory) via `load_toml`. When the file is
missing, defaults are used in-memory unless `MSAE_CREATE_CONFIG_IF_MISSING=true`.

Usage:
- Access values: Use the global `CONFIG` object (e.g., `CONFIG.llm.device`).
- Update session: Use `configure(...)` for global updates or the `with configuration(...):` context manager for
thread-safe temporary overrides.

Note: The generator is optimized for flat structures within primary sections (e.g., [section] key = value). Nested
sub-tables and TOML array items ([[section]]) are not recursively handled during file generation to ensure output
predictability. However, these structures can still be manually defined in the TOML file and will be correctly
loaded into the Pydantic models.
"""

from __future__ import annotations

import sys

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # Python 3.10

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType
from typing_extensions import Any, Iterator, Optional, cast, List, Literal

from etils.epy import pretty_repr
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mistral_sae.logging import logger
from mistral_sae.common import (
    SupportedCompileVariant,
    Device,
    ImmutableAttributeError,
    SupportedAttentionImplementation,
    SupportedContextMode,
    SupportedFloat32MatMulPrecision,
    SupportedEncoderType,
    SupportedEncoderImpl,
    SupportedDecoderImpl,
    SupportedModelFamily,
    ENV_CONFIG_PATH,
    ENV_CONFIG_ENABLE_LOGGING,
    ENV_CONFIG_CREATE_IF_MISSING,
    get_env_bool,
    get_env_str,
    )


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, frozen=True)


# -------------------------
class TextDataConfig(_ConfigModel):
    shuffle_seed: int = Field(42, description="Seed for shuffling when loading a training dataset.")
    reload_shuffle_seed: int = Field(58, description="Seed for shuffling when reloading a training dataset.")
    continue_final_message: bool = Field(
            True,
            description="Whether to tell the model to continue the final message (setting to false add instruct "
                        "tokens).",
            )
    P_PDBOOKS: float = Field(0.97, description="Probability of selecting the PDBooks dataset.")
    P_CLAIRE: float = Field(0.01, description="Probability of selecting the Claire dataset.")
    P_TULU: float = Field(0.02, description="Probability of selecting the Tulu dataset.")
    P_FINEWEB: float = Field(0.0, description="Probability of selecting the FineWeb (English web text) dataset.")
    P_ULTRACHAT: float = Field(
            0.0,
            description="Probability of selecting the UltraChat-200k (English instruct) dataset.",
            )
    CHUNK_LEN_PDBOOKS: int = Field(2048)
    CHUNK_LEN_CLAIRE: int = Field(2048)
    CHUNK_LEN_FINEWEB: int = Field(2048)
    STREAM_SHUFFLE_BUFFER: int = Field(
            10000,
            description="Shuffle buffer size used for streaming datasets (e.g. FineWeb).",
            )


class LanguageModelConfig(_ConfigModel):
    model_id: str = Field("mistralai/Mistral-Small-3.2-24B-Instruct-2506", description="model id on Hugging Face.")
    model_family: SupportedModelFamily = Field(
            "mistral",
            description="LM/tokenizer stack to use ('mistral' = custom sliced Mistral 3 modeling; "
                        "'minimax' = stock HF AutoModelForCausalLM with hooked residual-stream extraction).",
            )
    trust_remote_code: bool = Field(
            False,
            description="Pass trust_remote_code to HF from_pretrained (required for models shipping a custom "
                        "config/modeling, e.g. MiniMax-M3).",
            )
    device_map: Optional[str] = Field(
            None,
            description="HF accelerate device_map for sharding a large model across GPUs (e.g. 'auto', 'balanced'). "
                        "When set, the model is NOT moved with .to(device) and torch.compile is disabled. "
                        "Use 'auto' to spread MiniMax-M3 across the 8xB200.",
            )
    max_memory: Optional[dict[str, str]] = Field(
            None,
            description="Optional per-device memory cap passed to accelerate alongside device_map "
                        "(e.g. {\"0\": \"180GiB\", ..., \"cpu\": \"0GiB\"} to forbid CPU/disk offload).",
            )
    early_exit: bool = Field(
            True,
            description="For hooked extraction (minimax family): stop the forward pass right after the SAE layer "
                        "instead of running the full stack. Saves compute on the layers above sae_layer.",
            )
    dtype: str = Field("bfloat16", description="torch dtype for the model")
    device: Device = Field("cuda", description="Device, only \"cuda\" or \"cpu\" are supported.")
    non_blocking: bool = Field(True, description="Whether to use non-blocking transfers to device after tokenization.")
    context_mode: SupportedContextMode = Field(
            "inference_mode",
            description="Autograd context used for inference/benchmarking ('no_grad' or 'inference_mode').",
            )
    attention_implementation: SupportedAttentionImplementation = Field(
            "flash_attention_2",
            description="Attention backend to use. Currently only support \"sdpa\" and \"flash_attention_2\".",
            )
    batch_size: int = Field(16, description="Batch size (number of sequence) for LLM inference.")
    seq_token_len: int = Field(256, description="Strict sequence length (in tokens) for LLM inference when compiled.")
    sae_layer: int = Field(
            30,
            description="Transformer layer after which to place the SAE. For training, only the layer up to this one "
                        "are "
                        "loaded and used.",
            )


class SAEConfig(_ConfigModel):
    device: Device = Field("cuda", description="Device used for SAE training.")
    batch_size: int = Field(2048, description="Target SAE batch size in tokens for training.")
    num_steps: int = Field(600_000, description="Planned number of SAE optimization steps.")
    base_lr: float = Field(5e-5, description="Base learning rate for SAE training.")
    grad_clip: float = Field(1.0, description="Gradient clipping max norm for SAE training.")
    log_every: int = Field(50, description="Trainer logging period (in optimization steps).")
    more_metrics_every: int = Field(
            50,
            description="Period (in optimization steps) for heavy diagnostic metrics. 0 to disable; "
                        "if > 0, must be a multiple of log_every."
            )
    input_dtype: str = Field("bfloat16", description="Input activation dtype for SAE training batches.")

    latent_multiplier: float = Field(56.0, description="Multiplier used to infer SAE latent dim from input dim.")
    latent_dimension: Optional[int] = Field(None, description="If set, overrides latent_multiplier.")
    encoder_type: SupportedEncoderType = Field("dynamic", description="SAE encoder type ('dynamic' or 'topk').")
    encoder_implementation: SupportedEncoderImpl = Field(
            "gather",
            description="Encoder implementation ('torch', 'gather', 'scatter').",
            )
    decoder_implementation: SupportedDecoderImpl = Field(
            "gather",
            description="Decoder implementation ('torch', 'bag', 'gather').",
            )
    topk: int = Field(64, description="Top-k value when encoder_type='topk'.")
    topk_aux: int = Field(0, description="Auxiliary top-k branch size (currently not fully implemented).")
    topk_apply_relu: bool = Field(True, description="Whether to apply ReLU on selected TopK activations.")
    tied_init: bool = Field(True, description="Whether to apply tied initialization when building SAE from config.")
    start_with_torch: bool = Field(
            True,
            description="If true, start training with torch/torch implementations and switch later.",
            )
    switch_to_config_impl_after_step: Optional[int] = Field(
            50_000,
            description="Step at which to switch from torch/torch to configured implementations.",
            )
    nnz_approx_threshold: float = Field(1e-8, description="Threshold used to compute nnz_approx metric.")

    lambda_value: float = Field(5.0, description="Weight for the sparsity term in SAE loss.")
    lambda_schedule_enabled: bool = Field(True, description="Enable linear schedule for lambda.")
    lambda_schedule_start_step: int = Field(0, description="Start step for lambda linear schedule.")
    lambda_schedule_end_step: int = Field(30_000, description="End step for lambda linear schedule.")
    lambda_schedule_start_value: float = Field(0.0, description="Start lambda value for linear schedule.")
    lambda_schedule_end_value: float = Field(5.0, description="End lambda value for linear schedule.")

    lr_schedule_enabled: bool = Field(True, description="Enable linear learning-rate scale schedule.")
    lr_schedule_start_step: int = Field(480_000, description="Start step for LR scale linear schedule.")
    lr_schedule_end_step: int = Field(600_000, description="End step for LR scale linear schedule.")
    lr_schedule_start_scale: float = Field(1.0, description="Start LR scale for linear schedule.")
    lr_schedule_end_scale: float = Field(0.2, description="End LR scale for linear schedule.")

    dead_latent_resampling_enabled: bool = Field(
            False,
            description="Enable dead latent resampling and dead-latent count logging.",
            )
    dead_latent_resample_every_steps: int = Field(0, description="Resample period in steps.")
    dead_latent_resample_min_step: int = Field(1, description="Minimum step before enabling resampling.")
    dead_latent_activity_ema_decay: float = Field(0.99, description="EMA decay for latent activity.")
    dead_latent_activity_threshold: float = Field(1e-6, description="Dead-latent threshold on activity EMA.")
    dead_latent_fallback_decoder_row_norm: float = Field(
            0.1,
            description="Fallback decoder row norm when all latents are dead during resampling.",
            )

    checkpoint_enabled: bool = Field(True, description="Enable SAE checkpointing.")
    checkpoint_directory: str = Field("checkpoints", description="Directory for SAE checkpoints.")
    checkpoint_save_every_steps: int = Field(10000, description="Checkpoint save period in steps.")
    checkpoint_save_final: bool = Field(True, description="Save final checkpoint at training end.")
    checkpoint_keep_last_n: Optional[int] = Field(2, description="If set, keep only the latest N checkpoints.")
    checkpoint_resume: bool = Field(True, description="Resume from latest checkpoint by default.")
    checkpoint_resume_path: Optional[str] = Field(
            None,
            description="If set, resume specifically from this checkpoint path.",
            )
    checkpoint_save_optimizer_state: bool = Field(True, description="Persist optimizer state into checkpoints.")
    checkpoint_load_optimizer_state: bool = Field(True, description="Restore optimizer state from checkpoints.")
    checkpoint_strict_shapes: bool = Field(True, description="Enforce strict shape checks when loading checkpoints.")

    @model_validator(mode="after")
    def _validate_logging_schedule(self) -> SAEConfig:
        log_every = int(self.log_every)
        more_metrics_every = int(self.more_metrics_every)

        if log_every <= 0:
            raise ValueError("sae.log_every must be > 0.")
        if more_metrics_every < 0:
            raise ValueError("sae.more_metrics_every must be >= 0.")
        if more_metrics_every == 0:
            return self
        if more_metrics_every < log_every:
            raise ValueError("sae.more_metrics_every must be >= sae.log_every (or 0 to disable).")
        if more_metrics_every % log_every != 0:
            raise ValueError("sae.more_metrics_every must be a multiple of sae.log_every (or 0 to disable).")
        return self


class MixedPrecisionConfig(_ConfigModel):
    master_weights_dtype: str = Field(
            "bfloat16",
            description="Master SAE parameter dtype used for trainable weights.",
            )
    forward_autocast_enabled: bool = Field(
            False,
            description="Enable autocast during SAE forward and loss computation.",
            )
    forward_autocast_dtype: str = Field(
            "bfloat16",
            description="Autocast dtype for SAE forward and loss computation.",
            )
    backward_autocast_enabled: bool = Field(
            False,
            description="Enable autocast during backward. Defaults to false for FP32 gradient accumulation.",
            )
    gradient_dtype: str = Field(
            "bfloat16",
            description="Gradient dtype expected after backward.",
            )


class OptimizerConfig(_ConfigModel):
    optimizer_name: Literal["adamw", "adam"] = Field(
            "adamw",
            description="Optimizer used by SAE trainer.",
            )
    moments_dtype: str = Field(
            "bfloat16",
            description="AdamW optimizer moments dtype target for SAE training.",
            )
    adamw_beta1: float = Field(0.9, description="AdamW beta1.")
    adamw_beta2: float = Field(0.999, description="AdamW beta2.")
    adamw_epsilon: float = Field(1e-15, description="AdamW epsilon.")
    adamw_weight_decay: float = Field(0.0, description="AdamW weight decay.")


class WandbConfig(_ConfigModel):
    enabled: bool = Field(True, description="Enable Weights and Biases logging.")
    project: str = Field("MistralSAE", description="W&B project (used when enabled).")
    run_name: Optional[str] = Field(None, description="If None, auto-generate.")
    entity: Optional[str] = Field(None, description="Optional W&B entity.")
    group: Optional[str] = Field(None, description="Optional W&B group.")
    tags: Optional[List[str]] = Field(None, description="Optional W&B tags.")
    mode: Optional[str] = Field(None, description="Optional W&B mode (e.g. 'offline').")


class AppConfig(_ConfigModel):
    host: str = Field("127.0.0.1", description="Host/IP used by the steering web app server.")
    port: int = Field(8000, ge=1, le=65535, description="Port used by the steering web app server.")
    default_feature_id: int = Field(184859, ge=0, description="Default steering SAE feature index in the web UI.")
    clamp_scale: float = Field(3.0, description="Global clamp scale multiplier applied to user steering value.")
    max_new_tokens: int = Field(256, ge=1, description="Maximum number of generated tokens per response.")

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_feature_id(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if "default_feature_id" not in data and "feature_id" in data:
            data = dict(data)
            data["default_feature_id"] = data.pop("feature_id")
        return data


class CompilationConfig(_ConfigModel):
    float32_matmul_precision: SupportedFloat32MatMulPrecision = Field(
            "high",
            description="torch float32 matmul precision setting ('highest', 'high', or 'medium').",
            )
    llm_compile_variant: SupportedCompileVariant = Field(
            "inductor_max_autotune",
            description="torch.compile preset for the LLM. Can be \"none\", \"inductor_default\", "
                        "\"inductor_reduce_overhead\", \"inductor_max_autotune\" or "
                        "\"inductor_max_autotune_cudagraphs\".",
            )
    llm_fullgraph: bool = Field(
            False,
            description="LLM torch.compile fullgraph flag. Must remain false with "
                        "attention_implementation='flash_attention_2'.",
            )
    sae_compile_variant: SupportedCompileVariant = Field(
            "inductor_max_autotune",
            description="torch.compile preset for SAE training/inference. Same accepted values as llm_compile_variant.",
            )


class TritonKernelConfig(_ConfigModel):
    autotune_enabled: bool = Field(
            True,
            description="Enable Triton autotune for sparse kernels.",
            )
    gather_block_tokens: int = Field(
            8,
            ge=1,
            description="BLOCK_TOKENS for encoder gather kernel when autotune is disabled.",
            )
    gather_block_d: int = Field(
            512,
            ge=1,
            description="BLOCK_D for encoder gather kernel when autotune is disabled.",
            )
    gather_num_warps: int = Field(
            1,
            ge=1,
            description="num_warps for encoder gather kernel when autotune is disabled.",
            )
    gather_num_stages: int = Field(
            4,
            ge=1,
            description="num_stages for encoder gather kernel when autotune is disabled.",
            )
    gather_norm_block_latents: int = Field(
            8,
            ge=1,
            description="BLOCK_LATENTS for decoder gather kernel when autotune is disabled.",
            )
    gather_norm_block_d: int = Field(
            128,
            ge=1,
            description="BLOCK_D for decoder gather kernel when autotune is disabled.",
            )
    gather_norm_num_warps: int = Field(
            1,
            ge=1,
            description="num_warps for decoder gather kernel when autotune is disabled.",
            )
    gather_norm_num_stages: int = Field(
            3,
            ge=1,
            description="num_stages for decoder gather kernel when autotune is disabled.",
            )
    scatter_block_d: int = Field(
            128,
            ge=1,
            description="BLOCK_D for encoder scatter kernel when autotune is disabled.",
            )
    scatter_num_warps: int = Field(
            4,
            ge=1,
            description="num_warps for encoder scatter kernel when autotune is disabled.",
            )
    scatter_num_stages: int = Field(
            4,
            ge=1,
            description="num_stages for encoder scatter kernel when autotune is disabled.",
            )


class CoverageConfig(_ConfigModel):
    force_config: bool = Field(
            False,
            description="If true, ignore test-provided workload overrides and run coverage with config-only values.",
            )
    num_iters: int = Field(30, ge=1, description="Default number of measured iterations for coverage benchmarks.")
    num_warmup_iters: int = Field(3, ge=0, description="Default number of warmup iterations for coverage benchmarks.")
    max_new_tokens: int = Field(3, ge=1, description="Default max_new_tokens for causal coverage tests.")
    stream_dataset: bool = Field(True, description="Whether coverage LM batch generation streams datasets.")
    leave_tqdm: bool = Field(True, description="Whether progress bars are shown during coverage benches.")
    cleanup_memory: bool = Field(True, description="Whether coverage workloads aggressively cleanup CUDA memory.")

    llm_seq_lens: list[int] = Field(
            default_factory=lambda: [4096, 2048, 1024, 512, 256],
            description="Default sequence lengths for seq/batch coverage bench.",
            )
    llm_batch_sizes: list[int] = Field(
            default_factory=lambda: [32, 16, 8, 4, 2, 1],
            description="Default batch sizes for seq/batch coverage bench.",
            )
    compile_contexts: list[SupportedContextMode] = Field(
            default_factory=lambda: ["no_grad", "inference_mode"],
            description="Default contexts for LLM compile coverage bench.",
            )
    compile_attn_implementations: list[SupportedAttentionImplementation] = Field(
            default_factory=lambda: ["sdpa", "flash_attention_2"],
            description="Default attention implementations for LLM compile coverage bench.",
            )
    compile_variants: list[SupportedCompileVariant] = Field(
            default_factory=lambda: [
                "none",
                "inductor_default",
                "inductor_reduce_overhead",
                "inductor_max_autotune",
                "inductor_max_autotune_cudagraphs",
                ],
            description="Default compile variants for compile coverage benches.",
            )
    compile_fullgraph_values: list[bool] = Field(
            default_factory=lambda: [False, True],
            description="Default fullgraph sweep values for LLM compile coverage bench.",
            )

    dynamic_parity_d_in: int = Field(64, ge=1, description="Default d_in for dynamic encoder parity.")
    dynamic_parity_d_out: int = Field(512, ge=1, description="Default d_out for dynamic encoder parity.")
    dynamic_parity_batch_size: int = Field(64, ge=1, description="Default batch size for dynamic encoder parity.")
    dynamic_parity_target_nnz_per_sample: int = Field(64, ge=1,
                                                      description="Default target nnz/sample for dynamic encoder "
                                                                  "parity.")

    topk_parity_d_in: int = Field(64, ge=1, description="Default d_in for topk encoder parity.")
    topk_parity_d_out: int = Field(512, ge=1, description="Default d_out for topk encoder parity.")
    topk_parity_k: int = Field(16, ge=1, description="Default k for topk encoder parity.")
    topk_parity_batch_size: int = Field(64, ge=1, description="Default batch size for topk encoder parity.")

    encoder_bench_d_in: int = Field(5120, ge=1, description="Default d_in for encoder benches.")
    encoder_bench_d_out: int = Field(286720, ge=1, description="Default d_out for encoder benches.")
    encoder_bench_k: int = Field(64, ge=1, description="Default k for topk encoder bench.")
    encoder_bench_batch_size: int = Field(4096, ge=1, description="Default batch size for encoder benches.")

    decoder_parity_d_in: int = Field(128, ge=1, description="Default d_in for decoder parity.")
    decoder_parity_d_out: int = Field(512, ge=1, description="Default d_out for decoder parity.")
    decoder_parity_batch_size: int = Field(128, ge=1, description="Default batch size for decoder parity.")
    decoder_parity_points_per_sample: int = Field(32, ge=1, description="Default points_per_sample for decoder parity.")

    decoder_bench_d_in: int = Field(286720, ge=1, description="Default d_in for decoder benches.")
    decoder_bench_d_out: int = Field(5120, ge=1, description="Default d_out for decoder benches.")
    decoder_bench_batch_size: int = Field(4096, ge=1, description="Default batch size for decoder benches.")
    decoder_bench_points_per_sample: int = Field(64, ge=1, description="Default points_per_sample for decoder benches.")

    sae_parity_d_in: int = Field(64, ge=1, description="Default d_in for SAE parity.")
    sae_parity_d_hidden: int = Field(512, ge=1, description="Default d_hidden for SAE parity.")
    sae_parity_batch_size: int = Field(64, ge=1, description="Default batch size for SAE parity.")
    sae_parity_k: int = Field(16, ge=1, description="Default k for SAE topk parity.")
    sae_parity_topk_aux: int = Field(0, ge=0, description="Default topk_aux for SAE parity.")
    sae_parity_topk_apply_relu: bool = Field(True, description="Default topk_apply_relu for SAE parity.")

    sae_bench_d_in: int = Field(5120, ge=1, description="Default d_in for SAE benches.")
    sae_bench_d_hidden: int = Field(286720, ge=1, description="Default d_hidden for SAE benches.")
    sae_bench_batch_size: int = Field(4096, ge=1, description="Default batch size for SAE benches.")
    sae_bench_k: int = Field(64, ge=1, description="Default k for SAE topk bench.")
    sae_bench_topk_aux: int = Field(0, ge=0, description="Default topk_aux for SAE bench.")
    sae_bench_topk_apply_relu: bool = Field(True, description="Default topk_apply_relu for SAE bench.")

    sae_compile_d_in: int = Field(5120, ge=1, description="Default d_in for SAE compile bench.")
    sae_compile_d_hidden: int = Field(286720, ge=1, description="Default d_hidden for SAE compile bench.")
    sae_compile_batch_size: int = Field(4096, ge=1, description="Default batch size for SAE compile bench.")
    sae_compile_k: int = Field(64, ge=1, description="Default k for SAE compile bench.")
    sae_compile_topk_aux: int = Field(0, ge=0, description="Default topk_aux for SAE compile bench.")
    sae_compile_topk_apply_relu: bool = Field(True, description="Default topk_apply_relu for SAE compile bench.")
    sae_compile_encoder_type: SupportedEncoderType = Field("dynamic",
                                                           description="Default SAE encoder type for compile bench.")
    sae_compile_encoder_implementation: SupportedEncoderImpl = Field("gather",
                                                                     description="Default SAE encoder implementation "
                                                                                 "for compile bench.")
    sae_compile_decoder_implementation: SupportedDecoderImpl = Field("gather",
                                                                     description="Default SAE decoder implementation "
                                                                                 "for compile bench.")

    parity_max_abs_gate: float = Field(1e-3, ge=0.0, description="Default max-abs gate for parity checks.")
    parity_mean_abs_gate: float = Field(1e-5, ge=0.0, description="Default mean-abs gate for parity checks.")
    parity_seed: int = Field(42, description="Default seed for parity/bench coverage workloads.")
    parity_dtype: str = Field("float32", description="Default dtype for coverage parity workloads.")
    parity_master_weights_dtype: str = Field("float32",
                                             description="Default master weights dtype for parity workloads.")
    parity_forward_autocast_enabled: bool = Field(False, description="Default forward autocast for parity workloads.")
    parity_forward_autocast_dtype: str = Field("bfloat16",
                                               description="Default forward autocast dtype for parity workloads.")

    bench_dtype: str = Field("bfloat16", description="Default dtype for coverage bench workloads.")
    bench_master_weights_dtype: str = Field("float32", description="Default master weights dtype for bench workloads.")
    bench_forward_autocast_enabled: bool = Field(True, description="Default forward autocast for bench workloads.")
    bench_forward_autocast_dtype: str = Field("bfloat16",
                                              description="Default forward autocast dtype for bench workloads.")


class MSAEConfig(_ConfigModel):
    textdata: TextDataConfig = TextDataConfig()
    llm: LanguageModelConfig = LanguageModelConfig()
    sae: SAEConfig = SAEConfig()
    mixed_precision: MixedPrecisionConfig = MixedPrecisionConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    kernels: TritonKernelConfig = TritonKernelConfig()
    compilation: CompilationConfig = CompilationConfig()
    wandb: WandbConfig = WandbConfig()
    app: AppConfig = AppConfig()
    coverage: CoverageConfig = CoverageConfig()


# -------------------------

_context_name = "MSAE_CONFIG"
_current: ContextVar[MSAEConfig] = ContextVar(_context_name, default=MSAEConfig())


class _ConfigProxy:
    __slots__ = ()

    def __str__(self):
        return _current.get().__str__()

    def __getattr__(self, name: str):
        return getattr(_current.get(), name)

    def __setattr__(self, name: str, value):
        raise ImmutableAttributeError(name)

    def __delattr__(self, name: str):
        raise ImmutableAttributeError(name)


CONFIG: MSAEConfig = cast(MSAEConfig, cast(object, _ConfigProxy()))


def _deep_update(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _with_values(**overrides: Any) -> MSAEConfig:
    current = _current.get()
    base = current.model_dump()
    merged = _deep_update(base, overrides)
    return MSAEConfig.model_validate(merged)


def configure(**overrides: Any) -> MSAEConfig:
    new_cfg = _with_values(**overrides)
    _current.set(new_cfg)
    return new_cfg


@contextmanager
def configuration(**overrides: Any) -> Iterator[MSAEConfig]:
    token = _current.set(_with_values(**overrides))
    try:
        yield _current.get()
    finally:
        _current.reset(token)


env_path = get_env_str(ENV_CONFIG_PATH)
DEFAULT_CONFIG_PATH = Path(env_path) if env_path else Path.cwd() / "msae-config.toml"
ENABLE_CONFIG_LOGGING_ENV = ENV_CONFIG_ENABLE_LOGGING.name
CREATE_MISSING_CONFIG_ENV = ENV_CONFIG_CREATE_IF_MISSING.name


def _env_flag(name: str, *, default: bool = False) -> bool:
    return get_env_bool(name, default=default)


def load_toml(path: str | Path | None = None, *, apply: bool = True) -> MSAEConfig:
    target_path = Path(path) if path else DEFAULT_CONFIG_PATH

    if not target_path.exists():
        if _env_flag(CREATE_MISSING_CONFIG_ENV, default=False):
            dump_toml(target_path)
            logger.info(f"Missing configuration file created at {target_path}")
        else:
            cfg = MSAEConfig()
            if apply:
                _current.set(cfg)
            if _env_flag(ENABLE_CONFIG_LOGGING_ENV, default=True):
                logger.info(f"Configuration file not found at {target_path}; using default in-memory configuration.")
            return cfg

    raw_cfg = tomllib.loads(target_path.read_text(encoding="utf-8"))
    cfg = MSAEConfig.model_validate(raw_cfg)
    if apply:
        _current.set(cfg)
    if _env_flag(ENABLE_CONFIG_LOGGING_ENV, default=True):
        logger.info(f"Configuration loaded from {target_path}: {pretty_repr(cfg)}")
    return cfg


def dump_toml(path: str | Path | None = None, cfg: MSAEConfig | None = None) -> None:
    import tomli_w

    target_path = Path(path) if path else DEFAULT_CONFIG_PATH

    if cfg is None:
        cfg = _current.get()

    final_toml_parts = []

    for section_name, field_info in cfg.model_fields.items():
        section_obj = getattr(cfg, section_name)

        if section_obj is not None:
            final_toml_parts.append(f"[{section_name}]")

            for name, info in section_obj.model_fields.items():
                value = getattr(section_obj, name)
                desc = f"# {info.description}" if info.description else ""
                if isinstance(value, BaseModel):
                    value = value.model_dump()

                if value is not None:
                    line = tomli_w.dumps({name: value}).strip()
                    final_toml_parts.append(f"{line} {desc}")
                else:
                    final_toml_parts.append(f"#{name} = {desc}")

            final_toml_parts.append("")

    target_path.write_text("\n".join(final_toml_parts), encoding="utf-8")


class _ConfigSubModule(ModuleType):
    def __setattr__(self, name, value):
        if name == "CONFIG":
            raise ImmutableAttributeError(name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _ConfigSubModule

__all__ = [
    "CONFIG",
    "MSAEConfig",
    "configure",
    "configuration",
    "load_toml",
    "dump_toml",
    ]
