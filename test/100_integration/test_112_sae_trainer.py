"""
@author Concordance / Remy SIAHAAN
"""

import unittest

from mistral_sae.config import load_toml

load_toml()

from mistral_sae.coverage import run_isolated_workload, skip_unless_cuda_and_triton


class TestSAETrainerIntegration(unittest.TestCase):
    def test_01_integration_sae_trainer_checkpoint_resume(self):
        result = run_isolated_workload(
                workload="sae_trainer_checkpoint_resume_test",
                kwargs={
                    "dimension"       : 32,
                    "latent_dimension": 256,
                    "batch_size"      : 16,
                    "num_steps_first" : 4,
                    "num_steps_second": 6,
                    "seed"            : 42,
                    "device"          : "cpu",
                    },
                )

        self.assertIsInstance(result, dict)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["first_step"], 4)
        self.assertEqual(result["resumed_step"], 4)
        self.assertEqual(result["final_step"], 6)
        self.assertGreater(result["checkpoint_count_after_first"], 0)
        self.assertGreater(result["checkpoint_count_after_second"], 0)
        self.assertTrue(result["latest_checkpoint_exists"])

    def test_02_integration_sae_trainer_switch(self):
        skip_unless_cuda_and_triton(self)
        result = run_isolated_workload(
                workload="sae_trainer_switch_test",
                kwargs={
                    "dimension"        : 64,
                    "latent_dimension" : 1024,
                    "batch_size"       : 64,
                    "num_steps"        : 6,
                    "switch_after_step": 2,
                    "seed"             : 42,
                    "device"           : "cuda",
                    },
                )

        self.assertIsInstance(result, dict)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["initial_encoder_implementation"], "torch")
        self.assertEqual(result["initial_decoder_implementation"], "torch")
        self.assertEqual(result["final_encoder_implementation"], "gather")
        self.assertEqual(result["final_decoder_implementation"], "gather")
        self.assertTrue(result["switched"])


if __name__ == "__main__":
    unittest.main()
