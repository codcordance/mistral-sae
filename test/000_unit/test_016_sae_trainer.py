"""
@author Concordance / Remy SIAHAAN
"""

import unittest
from unittest.mock import patch

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage.test_sae_trainer import (
    run_test_sae_trainer_checkpoint_resume,
    run_test_sae_trainer_switch,
    )


class TestSAETrainerUnit(unittest.TestCase):
    @patch("mistral_sae.coverage.test_sae_trainer.run_isolated_workload")
    def test_01_checkpoint_resume_wrapper(self, mock_run_isolated):
        mock_run_isolated.return_value = {
            "status"                  : "ok",
            "first_step"              : 4,
            "resumed_step"            : 4,
            "final_step"              : 6,
            "latest_checkpoint_exists": True,
            }
        result = run_test_sae_trainer_checkpoint_resume(
                dimension=32,
                latent_dimension=128,
                batch_size=16,
                num_steps_first=4,
                num_steps_second=6,
                seed=42,
                device="cpu",
                )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["final_step"], 6)
        self.assertTrue(result["latest_checkpoint_exists"])
        self.assertEqual(mock_run_isolated.call_count, 1)
        self.assertEqual(mock_run_isolated.call_args.kwargs["workload"], "sae_trainer_checkpoint_resume_case")

    @patch("mistral_sae.coverage.test_sae_trainer.run_isolated_workload")
    def test_02_switch_wrapper(self, mock_run_isolated):
        mock_run_isolated.return_value = {
            "status"                        : "ok",
            "initial_encoder_implementation": "torch",
            "initial_decoder_implementation": "torch",
            "final_encoder_implementation"  : "gather",
            "final_decoder_implementation"  : "gather",
            "switched"                      : True,
            }
        result = run_test_sae_trainer_switch(
                dimension=32,
                latent_dimension=128,
                batch_size=16,
                num_steps=5,
                switch_after_step=2,
                seed=42,
                device="cuda",
                )
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["switched"])
        self.assertEqual(mock_run_isolated.call_count, 1)
        self.assertEqual(mock_run_isolated.call_args.kwargs["workload"], "sae_trainer_switch_case")


if __name__ == "__main__":
    unittest.main()
