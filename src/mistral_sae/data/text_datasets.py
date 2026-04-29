"""
@author Concordance / Rémy SIAHAAN

Text datasets with wrappers for generating instruct templates (as we are using an instruct model).
"""

from mistral_common.protocol.instruct.messages import ChatMessageType
from typing_extensions import List

from mistral_sae.common import chunk_text
from mistral_sae.config import CONFIG
from mistral_sae.data._text_dataset import TextDataset
from mistral_sae.logging import logger

# Probabilities computed by estimate on the first 100 entries:
# (dataset length) x (#conversations on the first 100 entries) / (#all conversations on 3 datasets)
# don't have to be normalized (the sum can be != 1)
P_PDBOOKS = CONFIG.textdata.P_PDBOOKS
P_CLAIRE = CONFIG.textdata.P_CLAIRE
P_TULU = CONFIG.textdata.P_TULU


# noinspection PyPep8Naming
class DS_PDBooks(TextDataset):
    def __init__(self):
        super().__init__("PleIAs/French-PD-Books", "train", P_PDBOOKS)
        logger.info("Instantiated DS_PDBooks")

    def parse_entry(self, entry: dict) -> List[List[ChatMessageType]]:
        chunks = chunk_text(entry["complete_text"], max_len=CONFIG.textdata.CHUNK_LEN_PDBOOKS)
        conversations = []

        for chunk in chunks:
            conversations.append([
                {"role": "user", "content": [{"type": "text", "text": chunk}]}
                ])

        return conversations


# noinspection PyPep8Naming
class DS_Claire(TextDataset):
    def __init__(self):
        super().__init__("OpenLLM-France/Claire-Dialogue-French-0.1", "train+test", P_CLAIRE)
        logger.info("Instantiated DS_Claire")

    def parse_entry(self, entry: dict) -> List[List[ChatMessageType]]:
        chunks = chunk_text(entry["text"], max_len=CONFIG.textdata.CHUNK_LEN_CLAIRE, prefer_linebreak=True)
        conversations = []

        for chunk in chunks:
            conversations.append([
                {"role": "user", "content": [{"type": "text", "text": chunk}]}
                ])

        return conversations


# noinspection PyPep8Naming
class DS_Tulu(TextDataset):
    def __init__(self):
        super().__init__("allenai/tulu-3-sft-mixture", "train", P_TULU)
        logger.info("Instantiated DS_Tulu")

    def parse_entry(self, entry: dict) -> List[List[ChatMessageType]]:
        messages = entry["messages"]
        conversation = []

        for message in messages:
            role = message["role"]
            content = message["content"]

            if len(content) > 0:
                if role == "system":
                    conversation.append({"role": "system", "content": content})
                elif role == "user" or role == "assistant":
                    conversation.append({"role": role, "content": [{"type": "text", "text": content}]})

        return [conversation]


__all__ = ["DS_PDBooks", "DS_Claire", "DS_Tulu"]
