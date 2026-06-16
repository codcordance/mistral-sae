"""
@author Concordance / Rémy SIAHAAN

Text datasets with wrappers for generating instruct templates (as we are using an instruct model).

Sampling probabilities are read live from ``CONFIG.textdata`` at construction time, so a config/TOML
override (or a ``configuration(...)`` context) is honored. ``build_text_datasets`` returns exactly the
datasets whose probability is > 0, which is how the active mix is selected for a given run.
"""

from typing_extensions import List

from mistral_sae.common import chunk_text
from mistral_sae.config import CONFIG
from mistral_sae.data._text_dataset import TextDataset
from mistral_sae.logging import logger

# NB: ChatMessageType is just a message dict here (e.g. {"role": ..., "content": ...}); the data layer is
# model-agnostic and the per-family tokenizer turns these into tokens.
ChatMessageType = dict


def _text_to_user_conversations(text: str, *, max_len: int, prefer_linebreak: bool = False
                                ) -> List[List[ChatMessageType]]:
    """Chunk a raw text document into one single-user-message conversation per chunk."""
    chunks = chunk_text(text, max_len=max_len, prefer_linebreak=prefer_linebreak)
    return [[{"role": "user", "content": [{"type": "text", "text": chunk}]}] for chunk in chunks]


# noinspection PyPep8Naming
class DS_PDBooks(TextDataset):
    def __init__(self):
        super().__init__("PleIAs/French-PD-Books", "train", CONFIG.textdata.P_PDBOOKS)
        logger.info("Instantiated DS_PDBooks")

    def parse_entry(self, entry: dict) -> List[List[ChatMessageType]]:
        return _text_to_user_conversations(entry["complete_text"], max_len=CONFIG.textdata.CHUNK_LEN_PDBOOKS)


# noinspection PyPep8Naming
class DS_Claire(TextDataset):
    def __init__(self):
        super().__init__("OpenLLM-France/Claire-Dialogue-French-0.1", "train+test", CONFIG.textdata.P_CLAIRE)
        logger.info("Instantiated DS_Claire")

    def parse_entry(self, entry: dict) -> List[List[ChatMessageType]]:
        return _text_to_user_conversations(
                entry["text"], max_len=CONFIG.textdata.CHUNK_LEN_CLAIRE, prefer_linebreak=True,
                )


# noinspection PyPep8Naming
class DS_Tulu(TextDataset):
    def __init__(self):
        super().__init__("allenai/tulu-3-sft-mixture", "train", CONFIG.textdata.P_TULU)
        logger.info("Instantiated DS_Tulu")

    def parse_entry(self, entry: dict) -> List[List[ChatMessageType]]:
        return [_parse_role_messages(entry["messages"])]


# noinspection PyPep8Naming
class DS_FineWeb(TextDataset):
    """English web-text pretraining data (FineWeb ``sample-10BT``), streamed to avoid a full download."""

    def __init__(self):
        super().__init__(
                "HuggingFaceFW/fineweb",
                "train",
                CONFIG.textdata.P_FINEWEB,
                name="sample-10BT",
                streaming=True,
                )
        logger.info("Instantiated DS_FineWeb")

    def parse_entry(self, entry: dict) -> List[List[ChatMessageType]]:
        return _text_to_user_conversations(entry["text"], max_len=CONFIG.textdata.CHUNK_LEN_FINEWEB)


# noinspection PyPep8Naming
class DS_UltraChat(TextDataset):
    """English multi-turn instruct data (UltraChat-200k)."""

    def __init__(self):
        super().__init__("HuggingFaceH4/ultrachat_200k", "train_sft", CONFIG.textdata.P_ULTRACHAT)
        logger.info("Instantiated DS_UltraChat")

    def parse_entry(self, entry: dict) -> List[List[ChatMessageType]]:
        return [_parse_role_messages(entry["messages"])]


def _parse_role_messages(messages: list) -> List[ChatMessageType]:
    """Convert a list of {role, content} dicts into a single conversation, skipping empty messages."""
    conversation: List[ChatMessageType] = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if len(content) > 0:
            if role == "system":
                conversation.append({"role": "system", "content": content})
            elif role == "user" or role == "assistant":
                conversation.append({"role": role, "content": [{"type": "text", "text": content}]})
    return conversation


# Registry of all available datasets; build_text_datasets keeps the ones with probability > 0.
_DATASET_REGISTRY: tuple[type[TextDataset], ...] = (
    DS_PDBooks,
    DS_Claire,
    DS_Tulu,
    DS_FineWeb,
    DS_UltraChat,
    )


def build_text_datasets() -> List[TextDataset]:
    """
    Instantiate every registered dataset and keep those enabled (probability > 0) for this run.

    Selection is therefore fully config-driven: set the ``[textdata] P_*`` knobs to choose the mix
    (e.g. enable FineWeb/UltraChat for an English MiniMax run, the French corpora for the default).
    """
    enabled = [ds for ds in (cls() for cls in _DATASET_REGISTRY) if ds.prob > 0]
    if not enabled:
        raise ValueError(
                "No text dataset is enabled: set at least one [textdata] P_* probability > 0 in the config.",
                )
    logger.info("Enabled %d text dataset(s): %s", len(enabled), [type(ds).__name__ for ds in enabled])
    return enabled


__all__ = ["DS_PDBooks", "DS_Claire", "DS_Tulu", "DS_FineWeb", "DS_UltraChat", "build_text_datasets"]
