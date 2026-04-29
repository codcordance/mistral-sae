# SAE Trainer Coverage Results (RTX PRO 6000 Blackwell)

Run source: integration coverage logs, Nvidia RTX PRO 6000 Blackwell Server Edition.

## Checkpoint & Resume Test

Verified the ability to save, load, and resume training for the SAE Trainer.

* `d_in=32, d_hidden=256, device=cpu, encoder=dynamic/torch, decoder=torch`
* Step 0: `loss=1.263593e+02 recon=1.263593e+02 sparsity=2.600192e+02`
* Saved checkpoints up to step 4, then cleanly resumed from step 4 for additional steps up to step 6. 

## Switch Implementations Test

Verified the ability to switch encoder and decoder implementations mid-training.

* Initial: `d_in=64, d_hidden=1024, device=cuda, encoder=dynamic/torch, decoder=torch`
* Step 0: `loss=2.041903e+03 recon=2.041903e+03 sparsity=2.179349e+03`
* Switch at step 2 -> `encoder=gather`, `decoder=gather`
* Training completed cleanly up to step 6.
