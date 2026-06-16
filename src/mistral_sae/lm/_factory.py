"""
@author Concordance / Rémy SIAHAAN

Model-family factory: builds the right activation provider from ``CONFIG.llm.model_family``.
"""

from mistral_sae.config import CONFIG
from mistral_sae.lm._minimax_models import MiniMaxModel
from mistral_sae.lm._mistral_model_for_sae import MistralModelForSAE
from mistral_sae.lm._mistral_models import SlicedMistralModel


def build_model_for_sae() -> MistralModelForSAE:
    """
    Instantiate the activation-extraction model selected by ``CONFIG.llm.model_family``.

    - ``"mistral"``: custom sliced Mistral 3 backbone (loads only the first ``sae_layer`` layers).
    - ``"minimax"``: stock HF causal LM with hooked, optionally early-exiting residual-stream extraction,
      shardable across GPUs via ``CONFIG.llm.device_map``.
    """
    family = CONFIG.llm.model_family
    if family == "mistral":
        return SlicedMistralModel(max_layer=CONFIG.llm.sae_layer)
    if family == "minimax":
        return MiniMaxModel()
    raise ValueError(f"Unsupported model_family: {family!r} (expected 'mistral' or 'minimax').")


__all__ = ["build_model_for_sae"]
