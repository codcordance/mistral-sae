"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from mistral_sae.common import Device
from mistral_sae.coverage._integration_harness import run_isolated_workload


def run_test_sae_trainer_checkpoint_resume(
        *,
        dimension: int = 64,
        latent_dimension: int = 512,
        batch_size: int = 64,
        num_steps_first: int = 4,
        num_steps_second: int = 6,
        seed: int = 42,
        device: Device = "cpu",
        ) -> dict:
    return run_isolated_workload(
            workload="sae_trainer_checkpoint_resume_case",
            kwargs={
                "dimension"       : dimension,
                "latent_dimension": latent_dimension,
                "batch_size"      : batch_size,
                "num_steps_first" : num_steps_first,
                "num_steps_second": num_steps_second,
                "seed"            : seed,
                "device"          : device,
                },
            stream_child_output=True,
            )


def run_test_sae_trainer_switch(
        *,
        dimension: int = 64,
        latent_dimension: int = 1024,
        batch_size: int = 64,
        num_steps: int = 6,
        switch_after_step: int = 2,
        seed: int = 42,
        device: Device = "cuda",
        ) -> dict:
    return run_isolated_workload(
            workload="sae_trainer_switch_case",
            kwargs={
                "dimension"        : dimension,
                "latent_dimension" : latent_dimension,
                "batch_size"       : batch_size,
                "num_steps"        : num_steps,
                "switch_after_step": switch_after_step,
                "seed"             : seed,
                "device"           : device,
                },
            stream_child_output=True,
            )
