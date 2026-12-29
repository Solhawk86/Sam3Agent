'''闭集类别词典公共导出。'''

from .aquaov255 import (
    AQUAOV255_CATEGORIES,
    AQUAOV255_PALETTE,
    AQUAOV255_VOCABULARY,
)
from .base import CategoryEntry, ClosedSetVocabulary
from .suim import SUIM_VOCABULARY
from .usis10k import USIS10K_VOCABULARY
from .loader import load_vocabulary, load_vocabulary_from_yaml
from .mas3k import (
    MAS3K_CATEGORIES,
    MAS3K_PALETTE,
    MAS3K_VOCABULARY,
)

__all__ = [
    "AQUAOV255_CATEGORIES",
    "AQUAOV255_PALETTE",
    "AQUAOV255_VOCABULARY",
    "CategoryEntry",
    "ClosedSetVocabulary",
    "MAS3K_CATEGORIES",
    "MAS3K_PALETTE",
    "MAS3K_VOCABULARY",
    "SUIM_VOCABULARY",
    "USIS10K_VOCABULARY",
    "load_vocabulary",
    "load_vocabulary_from_yaml",
]
