"""
@author Concordance / Rémy SIAHAAN

Hooked residual-stream extraction for large HF models that ship their own (MoE / sparse-attention)
modeling code, currently MiniMax-M3.

Unlike the Mistral path -- which subclasses the HF modeling to physically truncate the layer stack --
MiniMax-M3 is a ~428B MoE multimodal model whose modeling lives behind ``trust_remote_code``; rewriting a
"sliced" variant of it is impractical and fragile. Instead we load the stock ``AutoModelForCausalLM`` and:

  * shard it across the GPUs with accelerate's ``device_map`` (e.g. ``"auto"`` over the 8xB200), so a model
    that does not fit on a single 192GB card is split layer-wise across devices;
  * register a forward hook on the decoder layer feeding the SAE to capture its residual-stream output;
  * optionally raise a sentinel to early-exit the forward pass right after that layer, skipping every layer
    (and the LM head) above ``sae_layer`` -- the bulk of the FLOPs for a deep extraction point.

The captured tensor is moved back to a single device before masking, which matters precisely because
``device_map`` may place the hooked layer on a different GPU than the embeddings.
"""

from __future__ import annotations

import torch
from torch import nn
from typing_extensions import override

from mistral_sae.common import NotLoadedError, apply_float32_matmul_precision
from mistral_sae.config import CONFIG
from mistral_sae.lm._hf_tokenizer import HFBatchTokenizer
from mistral_sae.lm._mistral_model_for_sae import MistralModelForSAE
from mistral_sae.logging import logger


class _EarlyExitSignal(Exception):
    """Raised inside the capture hook to unwind the forward pass once the SAE layer has been seen."""


# Candidate attribute paths to the decoder-layer ``nn.ModuleList`` across HF model layouts.
_LAYER_PATHS = (
    "model.layers",
    "model.model.layers",
    "model.language_model.layers",
    "model.model.language_model.layers",
    "language_model.model.layers",
    "model.language_model.model.layers",
    )


class MiniMaxModelForSAE(MistralModelForSAE):
    """
    Activation provider backed by a stock HF causal LM with hooked, optionally early-exiting extraction.

    Reuses :meth:`MistralModelForSAE.get_layer_activations_from_batch` (tokenize -> forward -> mask) and only
    overrides loading, the forward, and the layer-tensor extraction.
    """

    def __init__(self, **kwargs):
        # No torch.compile for the large sharded model: incompatible with device_map and custom MoE code.
        kwargs.setdefault("compile_variant", "none")
        # The concrete class is resolved lazily in load(); pass a marker so base logging stays meaningful.
        super().__init__(_HFAutoCausalLMMarker, **kwargs)
        self._early_exit: bool = bool(CONFIG.llm.early_exit)
        self._layers: nn.ModuleList | None = None
        self._hook_handle = None
        self._captured: torch.Tensor | None = None

    @override
    def _build_tokenizer(self):
        return HFBatchTokenizer()

    # -- loading -----------------------------------------------------------------------------------------

    @override
    def load(self):
        if self.loaded:
            return

        from transformers import AutoModelForCausalLM

        apply_float32_matmul_precision(self.float32_matmul_precision)
        self.tokenizer.load()

        self.model = self._load_hf_model(AutoModelForCausalLM)
        if CONFIG.llm.device_map is None:
            # Single-device placement; with device_map set, accelerate already placed every shard.
            self.model.to(self.device)
        self.model.eval()

        self.embedding_dim = self.model.get_input_embeddings().embedding_dim
        self._layers = self._locate_decoder_layers()
        self._register_capture_hook()

        self.loaded = True
        logger.info(
                "Loaded %s: model_id=%s, embedding_dim=%s, n_layers=%s, sae_layer=%s, device_map=%s, "
                "max_memory=%s, attn=%s, early_exit=%s",
                self.__class__.__name__, self.model_id, self.embedding_dim, len(self._layers),
                CONFIG.llm.sae_layer, CONFIG.llm.device_map, CONFIG.llm.max_memory,
                self.attention_implementation, self._early_exit,
                )

    def _load_hf_model(self, auto_cls):
        load_kwargs = {
            "torch_dtype"      : self.dtype,
            "trust_remote_code": CONFIG.llm.trust_remote_code,
            }
        if CONFIG.llm.device_map is not None:
            load_kwargs["device_map"] = CONFIG.llm.device_map
            if CONFIG.llm.max_memory is not None:
                load_kwargs["max_memory"] = CONFIG.llm.max_memory

        # Honor the requested attention backend, but fall back to the model default if it rejects it
        # (custom MoE/sparse-attention models may not expose an sdpa/eager path). The check runs at config
        # time, before the 854GB of weights are read, so the retry is cheap.
        try:
            return auto_cls.from_pretrained(
                    self.model_id,
                    attn_implementation=self.attention_implementation,
                    **load_kwargs,
                    )
        except (ValueError, TypeError, KeyError) as exc:
            logger.warning(
                    "from_pretrained(%s, attn_implementation=%s) failed (%s); retrying with model default.",
                    self.model_id, self.attention_implementation, exc,
                    )
            return auto_cls.from_pretrained(self.model_id, **load_kwargs)

    # -- layer location + hook ---------------------------------------------------------------------------

    def _num_layers_hint(self) -> int | None:
        cfg = getattr(self.model, "config", None)
        if cfg is None:
            return None
        n = getattr(cfg, "num_hidden_layers", None)
        if n is None:
            text_cfg = getattr(cfg, "text_config", None)
            n = getattr(text_cfg, "num_hidden_layers", None)
        return int(n) if n is not None else None

    def _locate_decoder_layers(self) -> nn.ModuleList:
        for path in _LAYER_PATHS:
            obj = self.model
            for attr in path.split("."):
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if isinstance(obj, nn.ModuleList) and len(obj) > 0:
                logger.info("Located decoder layers at model.%s (n=%d).", path, len(obj))
                return obj

        # Fallback: scan for a ModuleList matching the configured depth, else the longest one.
        target = self._num_layers_hint()
        best: nn.ModuleList | None = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 0:
                if target is not None and len(module) == target:
                    logger.info("Located decoder layers by scan at %s (n=%d).", name, len(module))
                    return module
                if best is None or len(module) > len(best):
                    best = module
        if best is not None:
            logger.warning(
                    "Could not match decoder layers by name/depth; using longest ModuleList (n=%d). "
                    "Verify sae_layer points at the residual stream you expect.", len(best),
                    )
            return best
        raise RuntimeError(
                f"Could not locate decoder layers on {self.model_id} for hooked extraction. "
                "Set model.layers path explicitly or use output_hidden_states extraction.",
                )

    def _register_capture_hook(self) -> None:
        sae_layer = CONFIG.llm.sae_layer
        n_layers = len(self._layers)
        if not (1 <= sae_layer <= n_layers):
            raise ValueError(
                    f"sae_layer={sae_layer} is out of range for hooked extraction; the model has {n_layers} "
                    f"decoder layers (expected 1..{n_layers}, capturing the output of layer index sae_layer-1).",
                    )
        target = self._layers[sae_layer - 1]
        self._hook_handle = target.register_forward_hook(self._capture_hook)

    def _capture_hook(self, _module, _inputs, output):
        # Decoder layers return either a bare hidden-state tensor or a tuple whose first element is it.
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        self._captured = hidden
        if self._early_exit:
            raise _EarlyExitSignal()

    # -- forward / extraction (overrides used by get_layer_activations_from_batch) -----------------------

    @override
    def _forward_for_layer_activations(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        if not self.loaded:
            raise NotLoadedError()

        self._captured = None
        try:
            self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                    )
        except _EarlyExitSignal:
            pass

        if self._captured is None:
            raise RuntimeError(
                    "Hooked extraction captured no activation; the forward pass never reached the SAE layer. "
                    "Check sae_layer and the located decoder-layer module.",
                    )

        # device_map may have placed the hooked layer on a different GPU than the attention mask; bring the
        # residual stream back to the configured device so masking/SAE training run on one device.
        return self._captured.to(self.device)

    # noinspection PyMethodMayBeStatic
    @override
    def _extract_layer_tensor(self, outputs, layer_idx: int) -> torch.Tensor:
        _ = layer_idx
        if not torch.is_tensor(outputs):
            raise ValueError("Hooked extraction must yield a residual-stream tensor.")
        return outputs

    def unload_hook(self) -> None:
        """Remove the capture hook (mainly for tests / re-loading)."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None


class _HFAutoCausalLMMarker:
    """Marker type so base ``__init__`` logging shows a meaningful name before the real Auto class loads."""


__all__ = ["MiniMaxModelForSAE"]
