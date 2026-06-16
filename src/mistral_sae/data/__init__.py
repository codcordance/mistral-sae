"""
@author Concordance / Rémy SIAHAAN
"""

from etils import epy

# noinspection PyTypeChecker
with epy.lazy_api_imports(globals()):
    from mistral_sae.data._text_dataset import TextDataset

    from mistral_sae.data._activation_dataset import ActivationDataset
    from mistral_sae.data._td_manager import TextDatasetsManager
    from mistral_sae.data.text_datasets import (
        DS_PDBooks,
        DS_Claire,
        DS_Tulu,
        DS_FineWeb,
        DS_UltraChat,
        build_text_datasets,
        )
    # work in progress on AnalyzableActivationDataset
    # from mistral_sae.data._analyzable_activation_dataset import AnalyzableActivationDataset

__all__ = [
    'TextDataset',
    'ActivationDataset',
    'TextDatasetsManager',
    'DS_PDBooks',
    'DS_Claire',
    'DS_Tulu',
    'DS_FineWeb',
    'DS_UltraChat',
    'build_text_datasets',
    # 'AnalyzableActivationDataset',
    ]
# Import
