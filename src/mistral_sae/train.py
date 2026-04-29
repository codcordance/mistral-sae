"""
@author Concordance / Rémy SIAHAAN

Edit this file if you want to change the datasets or Model.
"""

from __future__ import annotations

from typing_extensions import Any

from mistral_sae.common import resolve_config_path
from mistral_sae.config import CONFIG, load_toml
from mistral_sae.data import ActivationDataset, DS_Claire, DS_PDBooks, DS_Tulu, TextDatasetsManager
from mistral_sae.lm import SlicedMistralModel
from mistral_sae.sae import SAETrainer


def run_training(*, reporter: Any | None = None) -> None:
    load_toml(resolve_config_path())
    model = SlicedMistralModel(max_layer=CONFIG.llm.sae_layer)
    ds_pdbooks = DS_PDBooks()
    ds_claire = DS_Claire()
    ds_tulu = DS_Tulu()
    td_manager = TextDatasetsManager([ds_pdbooks, ds_claire, ds_tulu])
    ds_act = ActivationDataset(td_manager=td_manager, model=model)
    trainer = SAETrainer(ds_act, reporter=reporter)
    trainer.load()
    trainer.train()
