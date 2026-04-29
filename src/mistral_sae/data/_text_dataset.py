"""
@author Concordance / Rémy SIAHAAN
"""

import abc

from datasets import Dataset, load_dataset
from mistral_common.protocol.instruct.messages import ChatMessageType
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from pydantic import validate_call
from typing_extensions import Iterator, List

from mistral_sae.common import NotLoadedError, Probability
from mistral_sae.config import CONFIG
from mistral_sae.logging import logger


class TextDataset(abc.ABC):
    """
    Abstract base class for processing and iterating over the datasets.

    The method parse_entry must be implemented by subclasses and return a
    list of conversations (a conversation
    """
    loaded: bool
    path: str
    split: str
    dataset: Dataset
    prob: Probability

    def __new__(cls, *args, **kwargs):
        if cls == TextDataset:
            raise TypeError("Cannot instantiate TextDataset directly.")
        return super().__new__(cls)

    @validate_call
    def __init__(self, path: str, split: str, prob: Probability):
        """
        Initializes the dataset object.

        Args:
            path: The path to the dataset, as recognized by huggingface datasets.load_dataset.
            split: The name of the dataset split to use (e.g., "train", "test").
            prob: Probability for the dataset manager to pick an entry from this dataset.
        """
        self.loaded = False
        self.path = path
        self.split = split
        self.prob = prob
        logger.info("Instantiated text dataset: path=%s, split=%s, prob=%s", self.path, self.split, self.prob)

    def load(self) -> Iterator[ChatCompletionRequest]:
        """
        Loads the dataset from the specified path and split, shuffles it, and returns an iterator.

        Returns:
            An iterator over the dataset, yielding `ChatCompletionRequest` objects."""
        self.dataset = load_dataset(self.path, split=self.split).shuffle(seed=CONFIG.textdata.shuffle_seed)
        self.loaded = True
        logger.info("Loaded text dataset: path=%s, split=%s", self.path, self.split)
        return iter(self)

    def reload(self) -> Iterator[ChatCompletionRequest]:
        """
        Reloads and reshuffles the dataset.

        This method is useful for re-iterating over the dataset with a new shuffle order.
        """
        if not self.loaded:
            raise NotLoadedError()

        self.dataset = self.dataset.shuffle(seed=CONFIG.textdata.reload_shuffle_seed)
        logger.info("Reloaded text dataset: path=%s, split=%s", self.path, self.split)
        return iter(self)

    @abc.abstractmethod
    def parse_entry(self, entry: dict) -> List[List[ChatMessageType]]:
        """
        Parses a single entry from the dataset.

        This abstract method must be implemented by subclasses to define how
        a dictionary-like entry is transformed into a list of conversations.

        Args:
            entry: A single data entry from the dataset.

        Returns:
            A list of conversations, where each conversation is a list of
            `ChatMessageType` objects.
        """
        ...

    def _parse_request(self, entry: dict) -> List[ChatCompletionRequest]:
        return [
            ChatCompletionRequest(messages=conv, continue_final_message=CONFIG.textdata.continue_final_message)
            for conv in self.parse_entry(entry)
            ]

    def __iter__(self) -> Iterator[ChatCompletionRequest]:
        """
        Creates an iterator that yields chat completion requests one by one.

        This method processes one dataset entry at a time, making it memory-efficient
        for large datasets. It parses an entry, gets a list of requests, and yields
        each request individually before moving to the next entry.

        Yields:
            A `ChatCompletionRequest` object.
        """
        if not self.loaded:
            raise "Dataset not loaded!"

        for entry in self.dataset:
            for request in self._parse_request(entry):
                yield request
