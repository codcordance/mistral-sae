"""
@author Concordance / Remy SIAHAAN
"""

from etils import epy

# noinspection PyTypeChecker
with epy.lazy_api_imports(globals()):
    from mistral_sae.coverage._integration_harness import (
        coverage_force_config_enabled,
        run_isolated_workload,
        skip_unless_cuda,
        skip_unless_cuda_and_triton,
        )
    from mistral_sae.coverage._isolated_cases import (
        run_causal_case,
        run_compile_case,
        run_sae_compile_case,
        run_decoder_bench_case,
        run_decoder_parity_case,
        run_dynamic_bench_case,
        run_dynamic_parity_case,
        run_sae_bench_case,
        run_sae_parity_case,
        run_sae_trainer_checkpoint_resume_case,
        run_sae_trainer_switch_case,
        run_seq_batch_case,
        run_sliced_case,
        run_topk_bench_case,
        run_topk_parity_case,
        )
    from mistral_sae.coverage._lm_shared import run_lm_model_step
    from mistral_sae.coverage._subprocess_runner import run_workload
    from mistral_sae.coverage.bench_compile_sae import run_bench_compile_sae
    from mistral_sae.coverage.bench_compile_methods import run_bench_compile_methods
    from mistral_sae.coverage.bench_decoders import run_bench_decoder, run_bench_decoder_dynamic
    from mistral_sae.coverage.bench_encoders import run_bench_dynamic_encoder, run_bench_encoders, \
        run_bench_topk_encoder
    from mistral_sae.coverage.bench_sae import run_bench_sae, run_bench_sae_dynamic, run_bench_sae_topk
    from mistral_sae.coverage.bench_seq_batch import run_bench_seq_batch
    from mistral_sae.coverage.test_causal_model import run_test_causal_model
    from mistral_sae.coverage.test_decoders import run_test_decoder, run_test_decoder_dynamic
    from mistral_sae.coverage.test_encoders import run_test_dynamic_encoder, run_test_topk_encoder
    from mistral_sae.coverage.test_sae import run_test_sae_dynamic, run_test_sae_topk
    from mistral_sae.coverage.test_sae_trainer import run_test_sae_trainer_checkpoint_resume, \
        run_test_sae_trainer_switch
    from mistral_sae.coverage.test_sliced_model import run_test_sliced_model

__all__ = [
    "run_isolated_workload",
    "coverage_force_config_enabled",
    "skip_unless_cuda",
    "skip_unless_cuda_and_triton",
    "run_workload",
    "run_lm_model_step",
    "run_causal_case",
    "run_sliced_case",
    "run_compile_case",
    "run_sae_compile_case",
    "run_seq_batch_case",
    "run_dynamic_parity_case",
    "run_topk_parity_case",
    "run_dynamic_bench_case",
    "run_topk_bench_case",
    "run_sae_parity_case",
    "run_sae_bench_case",
    "run_sae_trainer_checkpoint_resume_case",
    "run_sae_trainer_switch_case",
    "run_decoder_parity_case",
    "run_decoder_bench_case",
    "run_test_causal_model",
    "run_test_sliced_model",
    "run_test_decoder",
    "run_test_decoder_dynamic",
    "run_test_dynamic_encoder",
    "run_test_topk_encoder",
    "run_test_sae_dynamic",
    "run_test_sae_topk",
    "run_test_sae_trainer_checkpoint_resume",
    "run_test_sae_trainer_switch",
    "run_bench_compile_sae",
    "run_bench_compile_methods",
    "run_bench_seq_batch",
    "run_bench_decoder",
    "run_bench_decoder_dynamic",
    "run_bench_dynamic_encoder",
    "run_bench_encoders",
    "run_bench_topk_encoder",
    "run_bench_sae",
    "run_bench_sae_dynamic",
    "run_bench_sae_topk",
    ]
