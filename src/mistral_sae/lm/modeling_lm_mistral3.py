"""
@author Concordance / Rémy SIAHAAN

Based on https://github.com/huggingface/transformers/blob/main/src/transformers/models/mistral3/modeling_mistral3.py

Lightweight Mistral 3 language-model variants derived from the HF multimodal model.

`Mistral3ForCausalLM` keeps standard causal LM behavior (`lm_head` and
generation) but loads only the language stack and ignores vision/projector
weights.

`SlicedMistral3ForCausalLM` is a backbone-only variant for feature extraction:
it can load only the first `max_layer` layers, has no LM head, and removes the
final normalization layer.
"""

# License from modeling_mistral3.py

# Copyright 2025 HuggingFace Inc. team. All rights reserved.
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import torch
from torch import nn
from transformers import AutoModel, Cache, GenerationMixin, Mistral3Config, PreTrainedModel
# noinspection PyProtectedMember
from transformers.models.mistral3.modeling_mistral3 import Mistral3CausalLMOutputWithPast, Mistral3ModelOutputWithPast
from transformers.utils import TransformersKwargs
from typing_extensions import Unpack


# transformers 5.2.0
# from transformers.utils.generic import check_model_inputs


# noinspection SpellCheckingInspection
class Mistral3PreTrainedLM(PreTrainedModel):
    config: Mistral3Config
    base_model_prefix = "model"
    input_modalities = "text"
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = "past_key_values"

    _supports_flash_attn = True
    _supports_sdpa = True

    _can_compile_fullgraph = True
    _supports_flex_attn = True
    _supports_attention_backend = True


class Mistral3LM(Mistral3PreTrainedLM):
    _checkpoint_conversion_mapping = {
        r"^language_model.model": "language_model",
        }

    def __init__(self, config: Mistral3Config):
        super().__init__(config)

        self.language_model = AutoModel.from_config(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    # @check_model_inputs(tie_last_hidden_states=False) removed for transformers 5.2.0
    def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: Cache | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            use_cache: bool | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            cache_position: torch.LongTensor | None = None,
            **kwargs: Unpack[TransformersKwargs],
            ) -> tuple | Mistral3ModelOutputWithPast:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        outputs = self.language_model(
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=True,
                cache_position=cache_position,
                **kwargs,
                )

        return Mistral3ModelOutputWithPast(
                last_hidden_state=outputs.last_hidden_state,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_hidden_states=None,
                )


class Mistral3ForCausalLM(Mistral3PreTrainedLM, GenerationMixin):
    """
    Text-only Mistral 3 causal LM with `lm_head` and generation support.

    This mirrors the usual HF causal LM interface while skipping multimodal
    modules and ignoring their checkpoint weights on load.
    """
    _checkpoint_conversion_mapping = {
        r"^language_model.model"  : "model.language_model",
        r"^language_model.lm_head": "lm_head",
        }
    _keys_to_ignore_on_load_unexpected = [
        r"vision_tower\.",
        r"multi_modal_projector\.",
        ]
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, config: Mistral3Config):
        super().__init__(config)
        self.model = Mistral3LM(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    # noinspection PyUnusedLocal
    # @check_model_inputs(tie_last_hidden_states=False) #remove for transformers 5.2.0
    def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            pixel_values: torch.FloatTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: Cache | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            labels: torch.LongTensor | None = None,
            use_cache: bool | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
            cache_position: torch.LongTensor | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            image_sizes: torch.Tensor | None = None,
            **kwargs: Unpack[TransformersKwargs],
            ) -> tuple | Mistral3CausalLMOutputWithPast:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                cache_position=cache_position,
                **kwargs,
                )

        hidden_states = outputs[0]
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                    logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
                    )

        return Mistral3CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_hidden_states=outputs.image_hidden_states,
                )

    def prepare_inputs_for_generation(
            self,
            input_ids,
            past_key_values=None,
            inputs_embeds=None,
            pixel_values=None,
            attention_mask=None,
            cache_position=None,
            logits_to_keep=None,
            is_first_iteration=False,
            **kwargs,
            ):
        model_inputs = super().prepare_inputs_for_generation(
                input_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                logits_to_keep=logits_to_keep,
                is_first_iteration=is_first_iteration,
                **kwargs,
                )

        return model_inputs


class SlicedMistral3ForCausalLM(Mistral3LM):
    """
    Sliced Mistral 3 backbone for feature extraction.

    This variant has no LM head, can truncate to `max_layer` at load time, and
    replaces the final norm with identity to expose pre-norm hidden states.
    """
    _checkpoint_conversion_mapping = {
        r"^language_model.model": "language_model",
        }
    _keys_to_ignore_on_load_unexpected = [
        r"vision_tower\.",
        r"multi_modal_projector\.",
        r"lm_head\.",
        r"language_model\.layers\.\d+\.",
        r"language_model\.norm\.",
        ]

    # No tied weights for sliced model

    def __init__(self, config: Mistral3Config):
        super().__init__(config)

        # Replace the final normalization with Identity
        self.language_model.norm = nn.Identity()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, max_layer=None, **kwargs):
        if max_layer is not None:
            config = kwargs.get('config')
            if config is None:
                config = Mistral3Config.from_pretrained(pretrained_model_name_or_path)
            config.text_config.num_hidden_layers = max_layer
            kwargs['config'] = config

        return super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)


__all__ = ["Mistral3LM", "Mistral3PreTrainedLM", "Mistral3ForCausalLM", "SlicedMistral3ForCausalLM"]
