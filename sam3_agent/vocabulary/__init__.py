'''闭集类别词典公共导出。'''

from .loader import load_vocabulary, load_vocabulary_from_yaml
from .mas3k import (
    MAS3K_CATEGORIES,
    MAS3K_PALETTE,
    MAS3K_VOCABULARY,
    CategoryEntry,
    ClosedSetVocabulary,
    normalize_category,
    render_vocabulary_for_prompt,
)

__all__ = [
    "CategoryEntry",
    "ClosedSetVocabulary",
    "MAS3K_CATEGORIES",
    "MAS3K_PALETTE",
    "MAS3K_VOCABULARY",
    "load_vocabulary",
    "load_vocabulary_from_yaml",
    "normalize_category",
    "render_vocabulary_for_prompt",
]
