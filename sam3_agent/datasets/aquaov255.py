'''AquaOV255 的原始 16 位类别索引图。'''

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..semantic import IGNORE_INDEX
from ..vocabulary import AQUAOV255_VOCABULARY, ClosedSetVocabulary
from .base import DatasetSpec, DatasetSplit


def decode_mask(
    mask: Image.Image, image: Path, vocabulary: ClosedSetVocabulary
) -> np.ndarray:
    '''保留零起始类别，忽略原始背景 65535 和类别表之外的标签 254。'''

    if mask.mode not in {"I", "I;16", "I;16B", "I;16L"}:
        raise ValueError(f"Expected a 16-bit AquaOV255 mask for {image.name}")
    raw = np.asarray(mask)
    valid = (raw >= 0) & (raw < len(vocabulary.entries))
    invalid = ~valid & (raw != 65535) & (raw != 254)
    if invalid.any():
        raise ValueError(f"Unknown AquaOV255 label {raw[invalid][0]} in {image.name}")
    return np.where(valid, raw, IGNORE_INDEX).astype(np.uint8)


AQUAOV255 = DatasetSpec(
    vocabulary=AQUAOV255_VOCABULARY,
    splits={"all": DatasetSplit("images", "masks")},
    default_split="all",
    pattern="*.jpg",
    mask_suffix=".png",
    decode=decode_mask,
)
