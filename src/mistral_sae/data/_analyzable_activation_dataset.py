"""
@author Concordance / Rémy SIAHAAN
"""

import torch
from torch.utils.data import IterableDataset

from mistral_sae.common import NotLoadedError, logwarn
from mistral_sae.data._td_manager import TextDatasetsManager
from mistral_sae.lm import MistralModel


class AnalyzableActivationDataset(IterableDataset):
    """
    A variant of ActivationDataset that yields activations and their corresponding
    token IDs for sequential analysis. It does not shuffle tokens.
    """

    @logwarn("Work in progress")
    def __init__(
            self,
            td_manager: TextDatasetsManager,
            model: MistralModel,
            llm_batch_size: int = 16,
            target_tokens_per_batch: int = 2048,
            ):
        super().__init__()
        self.td_manager = td_manager
        self.model = model
        self.llm_batch_size = llm_batch_size
        self.target_tokens_per_batch = target_tokens_per_batch
        self.loaded = False

    @logwarn("Work in progress")
    def load(self):
        if self.loaded:
            return
        self.td_manager.load()
        self.model.load()
        self.embedding_dim = self.model.embedding_dim
        self.loaded = True

    @logwarn("Work in progress")
    def __iter__(self):
        if not self.loaded:
            raise NotLoadedError()

        buffer_activations = None
        buffer_token_ids = None

        while True:
            # Accumulate enough tokens to form a target batch
            while buffer_activations is None or buffer_activations.size(0) < self.target_tokens_per_batch:
                # Sample text and get activations and token IDs from the model
                batch_requests = self.td_manager.sample_batch(self.llm_batch_size)

                # We need both the activations and the original token IDs that produced them
                activations, token_ids_tensor = self.model.get_activations_and_ids(batch_requests)

                if buffer_activations is None:
                    buffer_activations = activations
                    buffer_token_ids = token_ids_tensor
                else:
                    buffer_activations = torch.cat([buffer_activations, activations], dim=0)
                    buffer_token_ids = torch.cat([buffer_token_ids, token_ids_tensor], dim=0)

            # Yield a batch of the target size
            k = self.target_tokens_per_batch
            batch_activations = buffer_activations[:k]
            batch_token_ids = buffer_token_ids[:k]

            # Keep the remainder for the next iteration
            buffer_activations = buffer_activations[k:]
            buffer_token_ids = buffer_token_ids[k:]

            yield batch_activations, batch_token_ids
