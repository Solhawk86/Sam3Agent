'''MAS3K_new 的原图和二值前景标注。'''

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..semantic import IGNORE_INDEX
from ..vocabulary import MAS3K_VOCABULARY, ClosedSetVocabulary
from .base import DatasetSpec, DatasetSplit
from .labels import FilenameRule, extract_label


LABEL_RULE = FilenameRule(
    regex=r"^MAS_[^_]+_([^_]+)_(?:Cam|Com)_\d+$",
    replacement=r"\1",
    underscore_replacement=" ",
    require_match=True,
)


def decode_mask(
    mask: Image.Image, image: Path, vocabulary: ClosedSetVocabulary
) -> np.ndarray:
    '''仅在离线评估时读取文件名类别，将二值前景赋为对应的类别编号。'''

    if mask.mode != "L":
        raise ValueError(f"Expected a grayscale MAS3K mask for {image.name}")
    category = extract_label(image, LABEL_RULE)
    entry = vocabulary.by_name(category)
    if entry is None:
        raise ValueError(f"Unknown MAS3K category {category!r} in {image.name}")
    return np.where(np.asarray(mask) > 127, entry.class_id, IGNORE_INDEX).astype(np.uint8)


MAS3K = DatasetSpec(
    vocabulary=MAS3K_VOCABULARY,
    splits={
        "test": DatasetSplit("test/Image", "test/binary_label"),
        "train": DatasetSplit("train/Image", "train/Mask"),
    },
    default_split="test",
    pattern="MAS_*.jpg",
    mask_suffix=".png",
    decode=decode_mask,
    filename_rule=LABEL_RULE,
)
