"""
@author Concordance / Rémy SIAHAAN
"""

import abc

from datasets import Dataset, load_dataset
from mistral_common.protocol.instruct.messages import ChatMessageType
from pydantic import validate_call
from typing_extensions import Iterator, List

from mistral_sae.common import Conversation, NotLoadedError, Probability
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
    name: str | None
    streaming: bool
    buffer_size: int | None
    dataset: Dataset
    prob: Probability
    # NB: this class yields model-agnostic ``Conversation`` objects (lists of message dicts).
    # Family-specific encoding (Mistral instruct template vs HF chat template) happens in the
    # per-family batch tokenizer, not here.

    def __new__(cls, *args, **kwargs):
        if cls == TextDataset:
            raise TypeError("Cannot instantiate TextDataset directly.")
        return super().__new__(cls)

    @validate_call
    def __init__(
            self,
            path: str,
            split: str,
            prob: Probability,
            *,
            name: str | None = None,
            streaming: bool = False,
            buffer_size: int | None = None,
            ):
        """
        Initializes the dataset object.

        Args:
            path: The path to the dataset, as recognized by huggingface datasets.load_dataset.
            split: The name of the dataset split to use (e.g., "train", "test").
            prob: Probability for the dataset manager to pick an entry from this dataset.
            name: Optional HF dataset config name (e.g. "sample-10BT" for FineWeb).
            streaming: Stream the dataset instead of downloading it fully (for very large corpora).
            buffer_size: Shuffle buffer size when streaming; defaults to CONFIG.textdata.STREAM_SHUFFLE_BUFFER.
        """
        self.loaded = False
        self.path = path
        self.split = split
        self.prob = prob
        self.name = name
        self.streaming = streaming
        self.buffer_size = buffer_size
        logger.info(
                "Instantiated text dataset: path=%s, name=%s, split=%s, prob=%s, streaming=%s",
                self.path, self.name, self.split, self.prob, self.streaming,
                )

    def _shuffle(self, dataset, seed: int):
        if self.streaming:
            buffer_size = self.buffer_size if self.buffer_size is not None else CONFIG.textdata.STREAM_SHUFFLE_BUFFER
            return dataset.shuffle(seed=seed, buffer_size=buffer_size)
        return dataset.shuffle(seed=seed)

    def load(self) -> Iterator[Conversation]:
        """
        Loads the dataset from the specified path and split, shuffles it, and returns an iterator.

        Returns:
            An iterator over the dataset, yielding `Conversation` objects."""
        load_kwargs = {"split": self.split}
        if self.name is not None:
            load_kwargs["name"] = self.name
        if self.streaming:
            load_kwargs["streaming"] = True
        self.dataset = self._shuffle(load_dataset(self.path, **load_kwargs), CONFIG.textdata.shuffle_seed)
        self.loaded = True
        logger.info("Loaded text dataset: path=%s, split=%s, streaming=%s", self.path, self.split, self.streaming)
        return iter(self)

    def reload(self) -> Iterator[Conversation]:
        """
        Reloads and reshuffles the dataset.

        This method is useful for re-iterating over the dataset with a new shuffle order.
        """
        if not self.loaded:
            raise NotLoadedError()

        self.dataset = self._shuffle(self.dataset, CONFIG.textdata.reload_shuffle_seed)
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

    def _parse_conversations(self, entry: dict) -> List[Conversation]:
        return self.parse_entry(entry)

    def __iter__(self) -> Iterator[Conversation]:
        """
        Creates an iterator that yields conversations one by one.

        This method processes one dataset entry at a time, making it memory-efficient
        for large datasets. It parses an entry, gets a list of conversations, and yields
        each conversation individually before moving to the next entry. Turning a
        conversation into token ids (instruct/chat template) is the tokenizer's job.

        Yields:
            A `Conversation` (list of message dicts).
        """
        if not self.loaded:
            raise NotLoadedError()

        for entry in self.dataset:
            for conversation in self._parse_conversations(entry):
                yield conversation
