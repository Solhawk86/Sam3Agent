'''将 SUIM 的 RGB 位编码映射到 Earth2Ocean 的七类顺序。'''

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..semantic import IGNORE_INDEX
from ..vocabulary import SUIM_VOCABULARY, ClosedSetVocabulary
from .base import DatasetSpec, DatasetSplit


# 原始位序来自 SUIM/INFO.txt，水体 000 不参与前景评价。
_RGB_TO_ID = np.full(8, IGNORE_INDEX, dtype=np.uint8)
for entry, (red, green, blue) in zip(SUIM_VOCABULARY.entries, SUIM_VOCABULARY.palette):
    _RGB_TO_ID[(red >> 7) * 4 + (green >> 7) * 2 + (blue >> 7)] = entry.class_id


def decode_mask(
    mask: Image.Image, image: Path, vocabulary: ClosedSetVocabulary
) -> np.ndarray:
    '''按通道高位量化非纯色边界，保留所有场景区域和物体类别。'''

    if mask.mode != "RGB":
        raise ValueError(f"Expected an RGB SUIM mask for {image.name}")
    bits = np.asarray(mask) >> 7
    codes = bits[..., 0] * 4 + bits[..., 1] * 2 + bits[..., 2]
    return _RGB_TO_ID[codes]


SUIM = DatasetSpec(
    vocabulary=SUIM_VOCABULARY,
    splits={
        "train_val": DatasetSplit(
            "train_val/images", "train_val/masks", Path(__file__).with_name("suim_train_val.txt")
        ),
        "test": DatasetSplit("TEST/images", "TEST/masks"),
    },
    default_split="train_val",
    pattern="*.jpg",
    mask_suffix=".bmp",
    decode=decode_mask,
)
