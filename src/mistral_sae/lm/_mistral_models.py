"""
@author Concordance / Remy SIAHAAN
"""
import torch
from transformers import Mistral3ForConditionalGeneration
from typing_extensions import override

from mistral_sae.config import CONFIG
from mistral_sae.lm._mistral_model_for_sae import MistralModelForSAE
from mistral_sae.lm.modeling_lm_mistral3 import Mistral3ForCausalLM, SlicedMistral3ForCausalLM


class MistralModel(MistralModelForSAE):
    """Default LM wrapper used by training/data pipelines (causal variant)."""

    def __init__(self, model_cls: type[torch.nn.Module] = Mistral3ForCausalLM, **kwargs):
        super().__init__(model_cls=model_cls, **kwargs)


class DefaultMistralModel(MistralModelForSAE):
    def __init__(self, **kwargs):
        kwargs.pop("compile_variant", None)
        super().__init__(Mistral3ForConditionalGeneration, compile_variant="none", **kwargs)


class CausalMistralModel(MistralModelForSAE):
    def __init__(self, **kwargs):
        kwargs.pop("compile_variant", None)
        super().__init__(Mistral3ForCausalLM, compile_variant="none", **kwargs)


class SlicedMistralModel(MistralModelForSAE):
    def __init__(self, *, max_layer: int | None = None, **kwargs):
        resolved_max_layer = max_layer if max_layer is not None else CONFIG.llm.sae_layer
        super().__init__(SlicedMistral3ForCausalLM, max_layer=resolved_max_layer, **kwargs)

    def _extra_from_pretrained_kwargs(self) -> dict:
        return {"max_layer": self.max_layer}

    @override
    def _forward_for_layer_activations(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=False,
                )

    # noinspection PyMethodMayBeStatic
    @override
    def _extract_layer_tensor(self, outputs, layer_idx: int) -> torch.Tensor:
        _ = layer_idx
        if isinstance(outputs, tuple):
            tensor = outputs[0]
        elif hasattr(outputs, "last_hidden_state"):
            tensor = outputs.last_hidden_state
        else:
            tensor = outputs
        if not torch.is_tensor(tensor):
            raise ValueError("Sliced model output must be a tensor, a tuple, or expose last_hidden_state.")
        return tensor


__all__ = ["MistralModel", "DefaultMistralModel", "CausalMistralModel", "SlicedMistralModel"]
