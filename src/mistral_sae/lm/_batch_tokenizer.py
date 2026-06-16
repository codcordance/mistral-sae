"""
@author Concordance / Rémy SIAHAAN
"""

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from torch import Tensor, tensor
from typing_extensions import List

from mistral_sae.common import Conversation, NotLoadedError
from mistral_sae.config import CONFIG
from mistral_sae.logging import logger


class MistralBatchTokenizer:
    """
    A wrapper class for the MistralTokenizer, providing methods for loading the tokenizer
    and tokenizing batches of chat completion requests.
    """
    loaded: bool
    model_id: str
    tokenizer: MistralTokenizer
    pad_id: int

    def __init__(self):
        """
        Initializes the MSAETokenizer.
        """
        self.loaded = False
        self.model_id = CONFIG.llm.model_id
        logger.info("Instantiated MistralBatchTokenizer for model_id=%s", self.model_id)

    def load(self):
        """
        Loads the Mistral tokenizer from Hugging Face Hub.
        This method should be called before any tokenization operations.
        """
        if self.loaded:
            return

        self.tokenizer = MistralTokenizer.from_hf_hub(self.model_id)
        self.pad_id = self.tokenizer.instruct_tokenizer.tokenizer.pad_id
        self.loaded = True
        logger.info("Loaded MistralBatchTokenizer for model_id=%s", self.model_id)

    def _encode(self, conversation: Conversation) -> list[int]:
        if not self.loaded:
            raise NotLoadedError()

        req = ChatCompletionRequest(
                messages=conversation,
                continue_final_message=CONFIG.textdata.continue_final_message,
                )
        return self.tokenizer.encode_chat_completion(req).tokens

    def tokenize_batch_free(
            self,
            batch: List[Conversation],
            ) -> tuple[Tensor, Tensor]:
        """
        Tokenizes a batch of conversations, with free shape.

        Pads the tokenized sequences to the maximum length within the batch
        and creates attention masks. Padding is applied to the left.

        Args:
            batch (List[Conversation]): A list of conversations.

        Returns:
            tuple[Tensor, Tensor]: A tuple containing input_ids and attention_mask tensors.
        """
        if not self.loaded:
            raise NotLoadedError()

        all_token = []
        max_len = -1
        llm_device = CONFIG.llm.device
        non_blocking = CONFIG.llm.non_blocking

        for conv in batch:
            tokens = self._encode(conv)
            all_token.append(tokens)
            if (l := len(tokens)) > max_len:
                max_len = l

        batch_input_ids = []
        batch_attention_mask = []

        # Pads tokens on the left for each conversation
        for tokens in all_token:
            padding_length = max_len - len(tokens)
            padded_tokens = [self.pad_id] * padding_length + tokens
            attention_mask = [0] * padding_length + [1] * len(tokens)

            batch_input_ids.append(padded_tokens)
            batch_attention_mask.append(attention_mask)

        input_ids = tensor(batch_input_ids).to(llm_device, non_blocking=non_blocking)
        attention_mask = tensor(batch_attention_mask).to(llm_device, non_blocking=non_blocking)

        return input_ids, attention_mask

    def tokenize_batch_strict(
            self,
            batch: List[Conversation],
            ) -> tuple[Tensor, Tensor]:
        """
        Tokenizes a batch of conversations with a strict sequence length.

        Sequences longer than ``CONFIG.llm.seq_token_len`` are truncated (keeping the oldest/first tokens),
        and shorter sequences are left-padded to exactly ``CONFIG.llm.seq_token_len``.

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
        Route to the right batch tokenization depending on if the model is compiled or not:
        - if the model is compiled, use the strict tokenization to ensure shape consistency
        - if the model is not compiled, use the free tokenization to allow for a minimal amount of padding
        """
        if CONFIG.compilation.llm_compile_variant != "none":
            return self.tokenize_batch_strict(batch)
        else:
            return self.tokenize_batch_free(batch)
