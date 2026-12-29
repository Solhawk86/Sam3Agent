'''USIS10K 的显著实例划分与 COCO 多类标注解码。'''

from functools import lru_cache
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from ..semantic import build_semantic_map
from ..vocabulary import USIS10K_VOCABULARY, ClosedSetVocabulary
from .base import DatasetSpec, DatasetSplit


_SOURCES = ("train", "val", "test")
_ANNOTATIONS = "multi_class_annotations"


@lru_cache(maxsize=2)
def _annotation_index(path: Path, mtime_ns: int) -> tuple[COCO, dict[str, int]]:
    '''按文件及修改时间缓存索引，隔离各划分从零开始的图片编号。'''

    coco = COCO(str(path))
    categories = {key: value["name"] for key, value in coco.cats.items()}
    expected = {entry.class_id + 1: entry.name for entry in USIS10K_VOCABULARY.entries}
    if categories != expected:
        raise ValueError(f"Unexpected USIS10K categories in {path}: {categories}")
    image_ids = {item["file_name"]: item["id"] for item in coco.imgs.values()}
    return coco, image_ids


def load_annotations(
    image: Path, gt_dir: Path, vocabulary: ClosedSetVocabulary
) -> tuple[Path, np.ndarray]:
    '''从原始划分的多类标注中合并实例，重叠区沿用项目的小目标优先规则。'''

    source = image.stem.partition("_")[0]
    if source not in _SOURCES:
        raise ValueError(f"Unknown USIS10K image prefix: {image.name}")
    path = gt_dir / f"multi_class_{source}_annotations.json"
    coco, image_ids = _annotation_index(path, path.stat().st_mtime_ns)
    if image.name not in image_ids:
        raise ValueError(f"Missing USIS10K image {image.name} in {path}")
    image_id = image_ids[image.name]
    info = coco.imgs[image_id]
    instances = coco.imgToAnns[image_id]
    for instance in instances:
        if instance["category_id"] not in coco.cats:
            raise ValueError(f"Unknown USIS10K category ID {instance['category_id']} for {image.name}")
    outputs = {
        "orig_img_h": info["height"],
        "orig_img_w": info["width"],
        "pred_masks": [coco.annToRLE(item)["counts"] for item in instances],
        "pred_category_ids": [item["category_id"] - 1 for item in instances],
    }
    return path, build_semantic_map(outputs, vocabulary.class_index)


USIS10K = DatasetSpec(
    vocabulary=USIS10K_VOCABULARY,
    splits={
        "val_test": DatasetSplit(".", _ANNOTATIONS, image_subdirs=("val", "test")),
        **{name: DatasetSplit(name, _ANNOTATIONS) for name in _SOURCES},
    },
    default_split="val_test",
    pattern="*.jpg",
    load_annotations=load_annotations,
)
