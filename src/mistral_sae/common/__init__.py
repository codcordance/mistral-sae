"""
@author Concordance / Rémy SIAHAAN
"""

from etils import epy

# noinspection PyTypeChecker
with (epy.lazy_api_imports(globals())):
    from mistral_sae.common._misc import chunk_text
    from mistral_sae.common._typing import (
        Probability,
        Device,
        SupportedAttentionImplementation,
        SupportedModelFamily,
        Conversation,
        SupportedContextMode,
        SupportedCompileVariant,
        SupportedFloat32MatMulPrecision,
        SupportedEncoderKernel,
        SupportedEncoderType,
        SupportedEncoderImpl,
        SupportedDecoderImpl,
        COORepr,
        parse_dtype
        )
    from mistral_sae.common._compile import (
        CompileSpec,
        compile_kwargs,
        context_factory,
        is_cuda_device,
        apply_float32_matmul_precision,
        prepare_compile_runtime,
        compile_with_variant,
        iter_compile_specs,
        is_unsupported_attention_fullgraph_combo,
        tokens_activations_per_second,
        )
    from mistral_sae.common._misc import (
        logwarn,
        )
    from mistral_sae.common._env import (
        EnvVar,
        PROJECT_ENV_VARS,
        ENV_CONFIG_PATH,
        ENV_CONFIG_ENABLE_LOGGING,
        ENV_CONFIG_CREATE_IF_MISSING,
        ENV_HF_SAE_REPO,
        get_env_raw,
        get_env_str,
        get_env_bool,
        get_env_int,
        get_env_float,
        env_defaults,
        resolve_config_path,
        )
    from mistral_sae.common._checkpoint_inventory import (
        SAEArtifact,
        ArtifactKind,
        is_sae_pretrained_dir,
        discover_sae_artifacts,
        )
    from mistral_sae.common._errors import (
        ImmutableAttributeError,
        ModelCompileAttentionImplementationError,
        NotLoadedError,
        TritonNotAvailableError,
        KernelError,
        )

__all__ = ['chunk_text', 'ImmutableAttributeError', 'NotLoadedError', 'Probability', 'Device',
           'SupportedAttentionImplementation', 'SupportedModelFamily', 'Conversation',
           'SupportedContextMode', 'SupportedCompileVariant',
           'CompileSpec', 'SupportedFloat32MatMulPrecision', 'SupportedEncoderKernel',
           'SupportedEncoderType', 'SupportedEncoderImpl', 'SupportedDecoderImpl',
           'compile_kwargs', 'context_factory', 'is_cuda_device', 'apply_float32_matmul_precision',
           'prepare_compile_runtime', 'compile_with_variant', 'iter_compile_specs',
           'is_unsupported_attention_fullgraph_combo', 'tokens_activations_per_second', 'parse_dtype',
           'EnvVar', 'PROJECT_ENV_VARS', 'ENV_CONFIG_PATH', 'ENV_CONFIG_ENABLE_LOGGING',
           'ENV_CONFIG_CREATE_IF_MISSING', 'ENV_HF_SAE_REPO', 'get_env_raw', 'get_env_str', 'get_env_bool',
           'get_env_int', 'get_env_float',
           'env_defaults', 'resolve_config_path',
           'ModelCompileAttentionImplementationError', 'logwarn',
           'TritonNotAvailableError', 'KernelError', 'COORepr',
           'SAEArtifact', 'ArtifactKind', 'is_sae_pretrained_dir', 'discover_sae_artifacts']
