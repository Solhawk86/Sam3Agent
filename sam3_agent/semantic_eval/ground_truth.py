'''按注册的数据集协议定位标注并校验尺寸。'''

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..datasets import DatasetSpec
from ..semantic import IGNORE_INDEX


@dataclass(frozen=True)
class GroundTruthSample:
    '''保留整张语义图，只有单类图像才具有唯一的图像级标签。'''

    image_path: Path
    gt_mask_path: Path
    gt_semantic: np.ndarray
    class_ids: tuple[int, ...]
    class_names: tuple[str, ...]

    @property
    def gt_binary(self) -> np.ndarray:
        '''返回所有有效类别的并集。'''

        return self.gt_semantic != IGNORE_INDEX

    @property
    def class_id(self) -> int | None:
        '''兼容单类别样本的类别编号。'''

        return self.class_ids[0] if len(self.class_ids) == 1 else None

    @property
    def class_name(self) -> str | None:
        '''兼容单类别样本的规范类别名。'''

        return self.class_names[0] if len(self.class_names) == 1 else None


def resolve_gt_mask_path(image_path: Path, gt_dir: Path | None, suffix: str = ".png") -> Path:
    '''只读取指定目录下按数据集后缀配对的真值文件。'''

    if gt_dir is None:
        raise ValueError("Specify dataset.root or evaluation.gt_dir for evaluation")
    expected = gt_dir / f"{image_path.stem}{suffix}"
    if not expected.is_file():
        raise FileNotFoundError(f"Ground truth mask not found: {expected}")
    return expected


def load_ground_truth_sample(
    image_path: Path,
    gt_dir: Path | None,
    dataset: DatasetSpec,
) -> GroundTruthSample:
    '''用指定数据集的解码器构建零起始类别图，保留多类别或空标注。'''

    if gt_dir is None:
        raise ValueError("Specify dataset.root or evaluation.gt_dir for evaluation")
    with Image.open(image_path) as image:
        if dataset.load_annotations is not None:
            path, semantic = dataset.load_annotations(image_path, gt_dir, dataset.vocabulary)
        else:
            assert dataset.mask_suffix is not None and dataset.decode is not None
            path = resolve_gt_mask_path(image_path, gt_dir, dataset.mask_suffix)
            with Image.open(path) as mask:
                if image.size != mask.size:
                    raise ValueError(
                        f"GT mask size {mask.size} differs from image size {image.size} for {image_path.name}"
                    )
                semantic = dataset.decode(mask, image_path, dataset.vocabulary)
        if semantic.shape != (image.height, image.width) or semantic.dtype != np.uint8:
            raise ValueError(f"Expected an image-sized uint8 label map for {image_path.name} in {path}")
    counts = np.bincount(semantic.ravel())
    ids = tuple(np.flatnonzero(counts[:IGNORE_INDEX]).tolist())
    if ids and ids[-1] >= len(dataset.vocabulary.entries):
        raise ValueError(f"Unknown decoded class ID {ids[-1]} in {path}")
    return GroundTruthSample(
        image_path=image_path,
        gt_mask_path=path,
        gt_semantic=semantic,
        class_ids=ids,
        class_names=tuple(dataset.vocabulary.entries[i].name for i in ids),
    )
