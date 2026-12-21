'''数据集描述只记录相对布局和标注协议，实际根目录由运行配置指定。'''

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from ..vocabulary import ClosedSetVocabulary
from .labels import FilenameRule


@dataclass(frozen=True)
class DatasetSplit:
    '''指定一个划分的图片目录、真值目录和可选的有序图片清单。'''

    images: str
    masks: str
    manifest: Path | None = None


@dataclass(frozen=True)
class DatasetSpec:
    '''绑定类别次序、可用划分、匹配规则及像素解码器。'''

    vocabulary: ClosedSetVocabulary
    splits: dict[str, DatasetSplit]
    default_split: str
    pattern: str
    mask_suffix: str
    decode: Callable[[Image.Image, Path, ClosedSetVocabulary], np.ndarray]
    filename_rule: FilenameRule | None = None

    def split(self, name: str) -> DatasetSplit:
        '''检查划分是否存在，避免错误配置落到其他划分。'''

        if name not in self.splits:
            raise ValueError(
                f"Unknown dataset.split {name!r} for {self.vocabulary.name}, "
                f"available: {', '.join(self.splits)}"
            )
        return self.splits[name]
