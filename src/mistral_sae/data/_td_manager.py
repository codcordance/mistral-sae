"""
@author Concordance / Rémy SIAHAAN
"""

import functools
import math
import random

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from typing_extensions import Iterator, List

from mistral_sae.common import NotLoadedError
from ._text_dataset import TextDataset


class TextDatasetsManager:
    """
    Manages a collection of TextDataset objects, providing functionality to load,
    sample, and reload data from them.

    The manager handles proportional sampling from multiple datasets based on
    their assigned probabilities.
    """
    datasets: List[TextDataset]
    cum_prob: float
    probs: List[float]
    loaded: bool
    iters: List[Iterator[ChatCompletionRequest]]

    def __init__(self, datasets: List[TextDataset]):
        """
        Initializes the DatasetManager with a list of datasets.

        Args:
            datasets: A list of TextDataset objects to be managed.
        """
        self.datasets = datasets
        self.cum_prob = sum(dataset.prob for dataset in datasets)
        self.probs = [dataset.prob / self.cum_prob for dataset in datasets]
        self.loaded = False
        self.iters = []

    def load(self):
        """
        Loads all managed datasets by initializing their iterators.
        This method should be called once before sampling.
        """
        if self.loaded:
            return

        for dataset in self.datasets:
            self.iters.append(dataset.load())

        self.loaded = True

    @functools.cache
    def _get_counts(self, batch_size: int) -> List[int]:
        """
        Compute the number of samples to draw from each dataset for a given batch size,
        proportional to their assigned probabilities.

        Args:
            batch_size: The total number of samples desired in the batch.

        Returns:
            A list of integers, where each element represents the number of samples
            to draw from the corresponding dataset.
        """
        raw_counts = [batch_size * prob for prob in self.probs]
        counts = [math.floor(c) for c in raw_counts]

        # Distributes remaining samples based on fractional parts
        while sum(counts) < batch_size:
            remainders = [c - math.floor(c) for c in raw_counts]
            idx = max(range(len(self.probs)), key=lambda i: remainders[i])
            counts[idx] += 1

        return counts

    def sample_batch(self, batch_size: int) -> List[ChatCompletionRequest]:
        """
        Samples a batch of ChatCompletionRequest objects from the managed datasets.
        The samples are drawn proportionally based on dataset probabilities.
        If a dataset's iterator is exhausted, it is reloaded.

        Args:
            batch_size: The desired number of samples in the batch.

        Returns:
            A randomly shuffled list of ChatCompletionRequest objects forming the batch.
        """
        if not self.loaded:
            raise NotLoadedError()

        counts = self._get_counts(batch_size)
        batch: List[ChatCompletionRequest] = []
        iters = self.iters

        for i, (it, c) in enumerate(zip(self.iters, counts)):
            # Appends samples and reloads exhausted iterators if needed
            for _ in range(c):
                try:
                    batch.append(next(it))
                except StopIteration:
                    self.iters[i] = self.datasets[i].reload()
                    iters[i] = self.iters[i]
                    batch.append(next(iters[i]))

        random.shuffle(batch)
        return batch
