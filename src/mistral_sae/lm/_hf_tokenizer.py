"""
@author Concordance / Rémy SIAHAAN

Generic Hugging Face batch tokenizer used by non-Mistral families (currently MiniMax-M3).

It mirrors the public interface of :class:`MistralBatchTokenizer`
(``load`` / ``pad_id`` / ``tokenize_batch_free`` / ``tokenize_batch_strict`` / ``tokenize_batch``)
so it can be dropped in via ``MistralModelForSAE._build_tokenizer`` without touching the
activation-extraction pipeline.

It consumes model-agnostic ``Conversation`` objects (lists of message dicts) and turns them
into token ids through the model's own ``chat_template`` (``apply_chat_template``). Message
content given as a list of parts (``[{"type": "text", "text": ...}]``, the shape produced by the
data layer) is flattened to plain text first, since we only train on text activations.
"""

from __future__ import annotations

from torch import Tensor, tensor
from typing_extensions import Any, List

from mistral_sae.common import Conversation, NotLoadedError
from mistral_sae.config import CONFIG
from mistral_sae.logging import logger


class HFBatchTokenizer:
    """
    Wrapper around a Hugging Face ``AutoTokenizer`` providing left-padded batch tokenization
    of chat conversations, matching the :class:`MistralBatchTokenizer` interface.
    """
    loaded: bool
    model_id: str
    tokenizer: Any
    pad_id: int

    def __init__(self):
        self.loaded = False
        self.model_id = CONFIG.llm.model_id
        logger.info("Instantiated HFBatchTokenizer for model_id=%s", self.model_id)

    def load(self):
        if self.loaded:
            return

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                trust_remote_code=CONFIG.llm.trust_remote_code,
                padding_side="left",
                )

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            # Fall back to EOS for decoder-only tokenizers that ship without an explicit pad token.
            pad_id = self.tokenizer.eos_token_id
            if pad_id is not None and self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        if pad_id is None:
            raise ValueError(
                    f"Tokenizer for {self.model_id} exposes neither pad_token_id nor eos_token_id; "
                    "cannot build padded batches."
                    )
        self.pad_id = int(pad_id)

        self.loaded = True
        logger.info("Loaded HFBatchTokenizer for model_id=%s (pad_id=%s)", self.model_id, self.pad_id)

    # noinspection PyMethodMayBeStatic
    def _normalize_content(self, content: Any) -> str:
        """Flatten a message ``content`` (str or list of ``{"type": "text", "text": ...}`` parts) to text."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    # Only text parts are kept; we extract text-only residual activations.
                    if part.get("type", "text") == "text":
                        parts.append(str(part.get("text", "")))
                else:
                    parts.append(str(part))
            return "".join(parts)
        return str(content)

    def _normalize_conversation(self, conversation: Conversation) -> List[dict]:
        return [
            {"role": message["role"], "content": self._normalize_content(message.get("content", ""))}
            for message in conversation
            ]

    def _encode(self, conversation: Conversation) -> list[int]:
        if not self.loaded:
            raise NotLoadedError()

        messages = self._normalize_conversation(conversation)
        return self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                continue_final_message=CONFIG.textdata.continue_final_message,
                )

    def tokenize_batch_free(
            self,
            batch: List[Conversation],
            ) -> tuple[Tensor, Tensor]:
        """
        Tokenizes a batch of conversations with free shape (left-padded to the batch max length).

        Args:
            batch (List[Conversation]): A list of conversations.

        Returns:
            tuple[Tensor, Tensor]: A tuple containing input_ids and attention_mask tensors.
        """
        if not self.loaded:
            raise NotLoadedError()

        llm_device = CONFIG.llm.device
        non_blocking = CONFIG.llm.non_blocking

        all_token = [self._encode(conv) for conv in batch]
        max_len = max((len(tokens) for tokens in all_token), default=0)

        batch_input_ids = []
        batch_attention_mask = []

        # Left padding for each conversation.
        for tokens in all_token:
            padding_length = max_len - len(tokens)
            batch_input_ids.append([self.pad_id] * padding_length + tokens)
            batch_attention_mask.append([0] * padding_length + [1] * len(tokens))

        input_ids = tensor(batch_input_ids).to(llm_device, non_blocking=non_blocking)
        attention_mask = tensor(batch_attention_mask).to(llm_device, non_blocking=non_blocking)

        return input_ids, attention_mask

    def tokenize_batch_strict(
            self,
            batch: List[Conversation],
            ) -> tuple[Tensor, Tensor]:
        """
        Tokenizes a batch of conversations to exactly ``CONFIG.llm.seq_token_len`` tokens.

        Sequences longer than ``seq_token_len`` are truncated (keeping the oldest/first tokens),
        shorter ones are left-padded. Produces constant-shape tensors for compiled inference.

        Args:
            batch (List[Conversation]): A list of conversations.

        Returns:
            tuple[Tensor, Tensor]: A tuple containing input_ids and attention_mask tensors.
        """
        if not self.loaded:
            raise NotLoadedError()

        seq_len = CONFIG.llm.seq_token_len
        llm_device = CONFIG.llm.device
        non_blocking = CONFIG.llm.non_blocking

        batch_input_ids = []
        batch_attention_mask = []

        for conv in batch:
            tokens = self._encode(conv)

            if len(tokens) > seq_len:
                tokens = tokens[:seq_len]
                attention_mask = [1] * seq_len
            else:
                padding_length = seq_len - len(tokens)
                tokens = [self.pad_id] * padding_length + tokens
                attention_mask = [0] * padding_length + [1] * (seq_len - padding_length)

            batch_input_ids.append(tokens)
            batch_attention_mask.append(attention_mask)

        input_ids = tensor(batch_input_ids).to(llm_device, non_blocking=non_blocking)
        attention_mask = tensor(batch_attention_mask).to(llm_device, non_blocking=non_blocking)

        return input_ids, attention_mask

    def tokenize_batch(
            self,
            batch: List[Conversation],
            ) -> tuple[Tensor, Tensor]:
        """
        Route to strict tokenization when the LM is compiled (constant shapes), else free tokenization.
        """
        if CONFIG.compilation.llm_compile_variant != "none":
            return self.tokenize_batch_strict(batch)
        else:
            return self.tokenize_batch_free(batch)
