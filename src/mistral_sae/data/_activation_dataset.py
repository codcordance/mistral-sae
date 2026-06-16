"""
@author Concordance / Rémy SIAHAAN

llm were used for the docstring
"""

import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset

from mistral_sae.common import NotLoadedError, logwarn
from mistral_sae.config import CONFIG
from mistral_sae.data._td_manager import TextDatasetsManager
from mistral_sae.lm import MistralModelForSAE
from mistral_sae.logging import logger


class ActivationDataset(IterableDataset):
    """
    IterableDataset that generates batches of activations from a language model.

    This dataset continuously samples text batches from a TextDatasetsManager,
    feeds them to a MistralModel to obtain layer activations, and then yields
    batches of these activations of a specified target size.

    Attributes:
        td_manager (TextDatasetsManager): Manages the text datasets for sampling.
        model (MistralModel): Language model used to generate activations.
        loaded (bool): A flag indicating whether the manager and model have been loaded.
    """
    td_manager: TextDatasetsManager
    model: MistralModelForSAE
    loaded: bool
    embedding_dim: int
    alpha: Tensor | None

    def __init__(
            self,
            td_manager: TextDatasetsManager,
            model: MistralModelForSAE,
            ):
        super().__init__()

        self.td_manager = td_manager
        self.model = model

        self.alpha = None
        self.loaded = False
        logger.info("Instantiated ActivationDataset")

    def load(self):
        """
        Loads the underlying TextDatasetsManager and MistralModel if not already loaded.
        """
        if self.loaded:
            return

        self.td_manager.load()
        self.model.load()
        self.embedding_dim = self.model.embedding_dim

        self.loaded = True
        logger.info("Loaded ActivationDataset with embedding_dim=%s", self.embedding_dim)

    # noinspection PyPep8Naming
    def __iter__(self):
        """
        Iterates indefinitely, yielding batches of activations.

        It continuously samples text, gets activations from the model,
        buffers them, and yields chunks of `target_tokens_per_batch` activations.

        Yields:
            torch.Tensor: A tensor of activations with shape `(target_tokens_per_batch, d)`,
                          where `d` is the activation dimension.
        Raises:
            RuntimeError: If the dataset is not loaded before iteration.
            ValueError: If activation dimensions are inconsistent.
        """
        if not self.loaded:
            raise NotLoadedError()

        buffer = None  # (N_buffer, d)
        d = None

        batch_size = CONFIG.llm.batch_size
        k = CONFIG.sae.batch_size

        while True:
            while buffer is None or buffer.size(0) < k:
                batch_conversations = self.td_manager.sample_batch(batch_size)

                acts_Nd = self.model.get_layer_activations_from_batch(batch_conversations)  # forward llm (N_forward, d)

                if acts_Nd.ndim != 2:  # should not happen - shape should be constant for compilation purposes
                    raise ValueError(f"Activations should be 2-dimensional, got shape {acts_Nd.shape}")

                if buffer is None:
                    buffer = acts_Nd
                    d = acts_Nd.size(1)
                else:
                    # concatenate along token dimension
                    if acts_Nd.size(1) != d:  # should also not happen, same point
                        raise ValueError("Activations shape is inconsistent.")
                    buffer = torch.cat([buffer, acts_Nd], dim=0)

            # activations (cf. anthropic)
            perm = torch.randperm(buffer.size(0), device=buffer.device)
            buffer = buffer[perm]

            batch_sae = buffer[:k]  # (target_tokens_per_batch, d)
            remaining = buffer[k:]  # (N_buffer - target_tokens_per_batch, d)

            # normalization (cf. anthropic)
            if self.alpha is None:
                mean_sq_norm = (buffer.pow(2).sum(dim=1)).mean()
                d = self.model.embedding_dim
                self.alpha = (d / mean_sq_norm).sqrt()

            batch_sae = batch_sae * self.alpha

            buffer = remaining if remaining.size(0) > 0 else None

            yield batch_sae

    @classmethod
    @logwarn("Not used in the current implementation. TODO: better parallelism between the llm and the sae pipeline.")
    def id_collate(cls, batch):
        """
        A simple collate function that returns the first item in the batch.
        This is used when `batch_size=None` in DataLoader to prevent automatic batching.

        Args:
            batch (list): A list containing a single item (the activation tensor).

        Returns:
            torch.Tensor: The activation tensor.
        """
        return batch[0]

    @logwarn("Not used in the current implementation. TODO: better parallelism between the llm and the sae pipeline.")
    def get_data_loader(self, num_workers: int = 0) -> DataLoader:
        """
        Returns a DataLoader configured to iterate over this ActivationDataset.

        Args:
            num_workers (int): Number of subprocesses to use for data loading. Defaults to 0.

        Returns:
            DataLoader: A DataLoader instance for this dataset.
        """
        return DataLoader(self, batch_size=None, collate_fn=self.id_collate, num_workers=num_workers)
