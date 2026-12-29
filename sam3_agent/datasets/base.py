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
    '''指定图片和标注目录，可按清单或按顺序合并的子目录选图。'''

    images: str
    masks: str
    manifest: Path | None = None
    image_subdirs: tuple[str, ...] = (".",)


@dataclass(frozen=True)
class DatasetSpec:
    '''绑定类别次序、可用划分、匹配规则及像素解码器。'''

    vocabulary: ClosedSetVocabulary
    splits: dict[str, DatasetSplit]
    default_split: str
    pattern: str
    mask_suffix: str | None = None
    decode: Callable[[Image.Image, Path, ClosedSetVocabulary], np.ndarray] | None = None
    filename_rule: FilenameRule | None = None
    load_annotations: Callable[[Path, Path, ClosedSetVocabulary], tuple[Path, np.ndarray]] | None = None

    def __post_init__(self) -> None:
        '''每个数据集只选用逐图掩码或共享标注文件中的一种读取方式。'''

        if self.load_annotations is None:
            if not self.mask_suffix or self.decode is None:
                raise ValueError("Dataset requires mask_suffix and decode, or load_annotations")
        elif self.mask_suffix is not None or self.decode is not None:
            raise ValueError("load_annotations cannot be combined with mask_suffix or decode")

    def split(self, name: str) -> DatasetSplit:
        '''检查划分是否存在，避免错误配置落到其他划分。'''

        if name not in self.splits:
            raise ValueError(
                f"Unknown dataset.split {name!r} for {self.vocabulary.name}, "
                f"available: {', '.join(self.splits)}"
            )
        return self.splits[name]
