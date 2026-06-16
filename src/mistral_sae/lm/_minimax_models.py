"""
@author Concordance / Rémy SIAHAAN

Public wrapper for the MiniMax-M3 activation provider, mirroring the ``*MistralModel`` wrappers.
"""

from mistral_sae.lm._minimax_model_for_sae import MiniMaxModelForSAE


class MiniMaxModel(MiniMaxModelForSAE):
    """
    Default LM wrapper used by the training/data pipelines for the MiniMax family.

    Extraction is done by hooking the residual stream after ``CONFIG.llm.sae_layer`` decoder layers,
    with optional early-exit, on a model sharded across GPUs via ``CONFIG.llm.device_map``.
    """


__all__ = ["MiniMaxModel"]
