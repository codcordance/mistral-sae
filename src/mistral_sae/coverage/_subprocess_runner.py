"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from typing_extensions import Any, Callable

from mistral_sae.config import configuration
from mistral_sae.coverage._isolated_cases import (run_causal_case, run_compile_case, run_decoder_bench_case,
                                                  run_decoder_parity_case, run_dynamic_bench_case,
                                                  run_dynamic_parity_case, run_sae_bench_case, run_sae_compile_case,
                                                  run_sae_parity_case, run_sae_trainer_checkpoint_resume_case,
                                                  run_sae_trainer_switch_case, run_seq_batch_case, run_sliced_case,
                                                  run_topk_bench_case, run_topk_parity_case)
from mistral_sae.coverage.bench_compile_methods import run_bench_compile_methods
from mistral_sae.coverage.bench_compile_sae import run_bench_compile_sae
from mistral_sae.coverage.bench_decoders import run_bench_decoder, run_bench_decoder_dynamic
from mistral_sae.coverage.bench_encoders import run_bench_dynamic_encoder, run_bench_topk_encoder
from mistral_sae.coverage.bench_sae import run_bench_sae_dynamic, run_bench_sae_topk
from mistral_sae.coverage.bench_seq_batch import run_bench_seq_batch
from mistral_sae.coverage.test_causal_model import run_test_causal_model
from mistral_sae.coverage.test_decoders import run_test_decoder, run_test_decoder_dynamic
from mistral_sae.coverage.test_encoders import run_test_dynamic_encoder, run_test_topk_encoder
from mistral_sae.coverage.test_sae import run_test_sae_dynamic, run_test_sae_topk
from mistral_sae.coverage.test_sae_trainer import run_test_sae_trainer_checkpoint_resume, run_test_sae_trainer_switch
from mistral_sae.coverage.test_sliced_model import run_test_sliced_model

_WORKLOADS: dict[str, Callable[..., dict[str, Any]]] = {
    "causal_test"                       : run_test_causal_model,
    "sliced_test"                       : run_test_sliced_model,
    "compile_bench"                     : run_bench_compile_methods,
    "sae_compile_bench"                 : run_bench_compile_sae,
    "seq_batch_bench"                   : run_bench_seq_batch,
    "decoder_parity"                    : run_test_decoder,
    "decoder_parity_dynamic"            : run_test_decoder_dynamic,
    "dynamic_parity"                    : run_test_dynamic_encoder,
    "topk_parity"                       : run_test_topk_encoder,
    "sae_dynamic_parity"                : run_test_sae_dynamic,
    "sae_topk_parity"                   : run_test_sae_topk,
    "sae_trainer_checkpoint_resume_test": run_test_sae_trainer_checkpoint_resume,
    "sae_trainer_switch_test"           : run_test_sae_trainer_switch,
    "decoder_bench"                     : run_bench_decoder,
    "decoder_bench_dynamic"             : run_bench_decoder_dynamic,
    "dynamic_bench"                     : run_bench_dynamic_encoder,
    "topk_bench"                        : run_bench_topk_encoder,
    "sae_dynamic_bench"                 : run_bench_sae_dynamic,
    "sae_topk_bench"                    : run_bench_sae_topk,
    "causal_case"                       : run_causal_case,
    "sliced_case"                       : run_sliced_case,
    "compile_case"                      : run_compile_case,
    "sae_compile_case"                  : run_sae_compile_case,
    "seq_batch_case"                    : run_seq_batch_case,
    "decoder_parity_case"               : run_decoder_parity_case,
    "dynamic_parity_case"               : run_dynamic_parity_case,
    "topk_parity_case"                  : run_topk_parity_case,
    "sae_parity_case"                   : run_sae_parity_case,
    "decoder_bench_case"                : run_decoder_bench_case,
    "dynamic_bench_case"                : run_dynamic_bench_case,
    "topk_bench_case"                   : run_topk_bench_case,
    "sae_bench_case"                    : run_sae_bench_case,
    "sae_trainer_checkpoint_resume_case": run_sae_trainer_checkpoint_resume_case,
    "sae_trainer_switch_case"           : run_sae_trainer_switch_case,
    }


def run_workload(*, workload: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    if workload not in _WORKLOADS:
        raise ValueError(f"Unsupported workload: {workload}")
    if torch.cuda.is_available() and "device" in kwargs and kwargs["device"] == "cuda":
        torch.cuda.empty_cache()
    with configuration():
        return _WORKLOADS[workload](**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single coverage workload in an isolated subprocess.")
    parser.add_argument("--workload", required=True, choices=tuple(sorted(_WORKLOADS)))
    parser.add_argument("--kwargs-json", required=True)
    args = parser.parse_args()

    kwargs = json.loads(args.kwargs_json)
    result = run_workload(workload=args.workload, kwargs=kwargs)
    print("MSAE_SUBPROCESS_RESULT=" + json.dumps({"pid": os.getpid(), "result": result}))


if __name__ == "__main__":
    main()
