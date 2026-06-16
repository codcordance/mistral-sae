"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import torch
from typing_extensions import List, Tuple, Type, cast

from mistral_sae.common import (Conversation, Device, ModelCompileAttentionImplementationError, NotLoadedError,
                                SupportedAttentionImplementation, SupportedCompileVariant, SupportedContextMode,
                                SupportedFloat32MatMulPrecision, apply_float32_matmul_precision, compile_with_variant,
                                context_factory, is_unsupported_attention_fullgraph_combo, logwarn, parse_dtype,
                                prepare_compile_runtime)
from mistral_sae.config import CONFIG
from mistral_sae.lm._batch_tokenizer import MistralBatchTokenizer
from mistral_sae.logging import logger


class MistralModelForSAE:
    loaded: bool
    model_id: str
    dtype: torch.dtype
    device: Device
    compile_enabled: bool
    float32_matmul_precision: SupportedFloat32MatMulPrecision
    context_mode: SupportedContextMode
    compile_variant: SupportedCompileVariant
    attention_implementation: SupportedAttentionImplementation
    fullgraph: bool
    tokenizer: MistralBatchTokenizer
    model: torch.nn.Module
    embedding_dim: int
    max_layer: int | None

    def __init__(
            self,
            model_cls: Type[torch.nn.Module],
            *,
            model_id: str | None = None,
            dtype: torch.dtype | None = None,
            device: Device | None = None,
            float32_matmul_precision: SupportedFloat32MatMulPrecision | None = None,
            context_mode: SupportedContextMode | None = None,
            compile_variant: SupportedCompileVariant | None = None,
            attention_implementation: SupportedAttentionImplementation | None = None,
            full_graph: bool | None = None,
            max_layer: int | None = None,
            ):
        self.loaded = False
        self._model_cls = model_cls
        self._first_compiled_iteration = True

        self.model_id = model_id or CONFIG.llm.model_id
        self.dtype = dtype if dtype is not None else parse_dtype(CONFIG.llm.dtype)
        self.device = cast(Device, device or CONFIG.llm.device)
        self.compile_variant = cast(SupportedCompileVariant, compile_variant or CONFIG.compilation.llm_compile_variant)
        self.float32_matmul_precision = cast(SupportedFloat32MatMulPrecision,
                                             float32_matmul_precision or CONFIG.compilation.float32_matmul_precision)
        self.context_mode = cast(SupportedContextMode, context_mode or CONFIG.llm.context_mode)
        self.compile_enabled = self.compile_variant != "none"
        self.attention_implementation = cast(SupportedAttentionImplementation,
                                             attention_implementation or CONFIG.llm.attention_implementation)
        self.fullgraph = CONFIG.compilation.llm_fullgraph if full_graph is None else full_graph
        self.max_layer = max_layer

        self.tokenizer = self._build_tokenizer()
        logger.info(
                "Instantiated %s: model_cls=%s, model_id=%s, dtype=%s, device=%s, compile_variant=%s, compile=%s, "
                "attn_implementation=%s, fullgraph=%s, context_mode=%s",
                self.__class__.__name__,
                self._model_cls.__name__,
                self.model_id,
                self.dtype,
                self.device,
                self.compile_variant,
                self.compile_enabled,
                self.attention_implementation,
                self.fullgraph,
                self.context_mode,
                )

    # noinspection PyMethodMayBeStatic
    def _build_tokenizer(self):
        """
        Factory hook for the batch tokenizer. Subclasses targeting other model families
        (e.g. MiniMax via the HF tokenizer) override this to swap the tokenizer without
        re-implementing __init__. The returned object must expose the
        ``load`` / ``tokenize_batch_free`` / ``tokenize_batch_strict`` interface.
        """
        return MistralBatchTokenizer()

    # noinspection PyMethodMayBeStatic
    def _extra_from_pretrained_kwargs(self) -> dict:
        """
        hook to avoid duplicating load() logic across model types.
        BaseMistralModel.load() builds common kwargs (torch_dtype, attn_implementation) and then
        merges _extra_from_pretrained_kwargs().
        """
        return {}

    # noinspection PyMethodMayBeStatic
    def _forward_for_layer_activations(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            ):
        return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
                )

    # noinspection PyMethodMayBeStatic
    def _extract_layer_tensor(
            self,
            outputs,
            layer_idx: int,
            ) -> torch.Tensor:
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None:
            raise ValueError("Model output does not contain hidden_states.")
        if layer_idx >= len(hidden_states):
            raise ValueError(f"Requested layer_idx={layer_idx} but model returned "
                             f"{len(hidden_states)} hidden states.")
        return hidden_states[layer_idx]

    def _validate_compile_options(self) -> None:
        if self.compile_enabled and is_unsupported_attention_fullgraph_combo(
                self.attention_implementation,
                self.fullgraph,
                ):
            raise ModelCompileAttentionImplementationError(
                    "compile_variant != 'none' with attention_implementation='flash_attention_2' requires "
                    "fullgraph=False."
                    )

    def _compile_model(self) -> None:
        if not self.compile_enabled:
            return
        self.model = compile_with_variant(
                self.model,
                compile_variant=self.compile_variant,
                fullgraph=self.fullgraph,
                float32_matmul_precision=self.float32_matmul_precision,
                prepare_runtime=prepare_compile_runtime,
                )

    def load(self):
        if self.loaded:
            return

        self._validate_compile_options()
        apply_float32_matmul_precision(self.float32_matmul_precision)

        self.tokenizer.load()

        from_pretrained_kwargs = {
            "torch_dtype"        : self.dtype,
            "attn_implementation": self.attention_implementation,
            }
        from_pretrained_kwargs.update(self._extra_from_pretrained_kwargs())
        self.model = cast(
                torch.nn.Module,
                self._model_cls.from_pretrained(
                        self.model_id,
                        **from_pretrained_kwargs,
                        ),
                )
        self.model.to(self.device)
        self.model.eval()

        self._compile_model()

        input_embeddings = self.model.get_input_embeddings()
        self.embedding_dim = input_embeddings.embedding_dim

        self.loaded = True
        logger.info(
                "Loaded %s: model_id=%s, embedding_dim=%s",
                self.__class__.__name__, self.model_id, self.embedding_dim
                )

    # noinspection PyPep8Naming
    def get_layer_activations_from_batch(
            self,
            batch: List[Conversation],
            ) -> torch.Tensor:
        if not self.loaded:
            raise NotLoadedError()

        layer_idx = CONFIG.llm.sae_layer
        with context_factory(self.context_mode)():
            if self.compile_enabled and self._first_compiled_iteration:
                logger.info("first iteration, compiling...")
            if self.compile_enabled:
                input_ids, attention_mask = self.tokenizer.tokenize_batch_strict(batch)
            else:
                input_ids, attention_mask = self.tokenizer.tokenize_batch_free(batch)

            outputs = self._forward_for_layer_activations(input_ids, attention_mask)
            self._first_compiled_iteration = False

            h_BTd = self._extract_layer_tensor(outputs, layer_idx)
            h_kept_Nd = h_BTd[attention_mask.bool()]
            return h_kept_Nd

    @logwarn("Work in progress")
    def get_activations_and_ids(
            self,
            batch: List[Conversation],
            ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.loaded:
            raise NotLoadedError()

        layer_idx = CONFIG.llm.sae_layer
        with context_factory(self.context_mode)():
            input_ids, attention_mask = self.tokenizer.tokenize_batch_free(batch)
            outputs = self._forward_for_layer_activations(input_ids, attention_mask)
            h = self._extract_layer_tensor(outputs, layer_idx)
            mask = attention_mask.bool()
            h_kept = h.reshape(-1, h.shape[-1])[mask.reshape(-1)]
            ids_kept = input_ids.reshape(-1)[mask.reshape(-1)]
            return h_kept.to(self.device, torch.float32), ids_kept.to(self.device)
