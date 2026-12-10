'''构造 MAS3K 语义分割真值标签图，并核验尺寸与原图一致。'''

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..batch.prompts import extract_prompt
from ..config.schema import PromptConfig
from ..semantic.outputs import IGNORE_INDEX
from ..vocabulary.mas3k import ClosedSetVocabulary


@dataclass(frozen=True)
class GroundTruthSample:
    '''单张图片的真值类别、语义标签图与二值前景掩码。'''

    image_path: Path
    gt_mask_path: Path
    class_name: str
    class_id: int
    gt_semantic: np.ndarray
    gt_binary: np.ndarray


def resolve_gt_mask_path(image_path: Path, gt_dir: Path | None) -> Path:
    '''优先在 gt_dir 下查找同名 binary_label，支持 train+test 混合列表回退到同级 binary_label 目录。'''

    stem = image_path.stem
    if gt_dir is not None:
        direct = gt_dir / f"{stem}.png"
        if direct.is_file():
            return direct
    sibling = image_path.parent.parent / "binary_label" / f"{stem}.png"
    if sibling.is_file():
        return sibling
    expected = (gt_dir / f"{stem}.png") if gt_dir is not None else sibling
    raise FileNotFoundError(f"Ground truth binary_label not found: {expected}")


def load_ground_truth_sample(
    image_path: Path,
    gt_dir: Path | None,
    prompt_config: PromptConfig,
    vocabulary: ClosedSetVocabulary,
) -> GroundTruthSample:
    '''从文件名提取规范类别并读取 binary_label，构造单通道 uint8 语义真值图。'''

    raw_category = extract_prompt(image_path, prompt_config)
    canonical = vocabulary.normalize_category(raw_category)
    if canonical is None:
        raise ValueError(
            f"GT category {raw_category!r} from {image_path.name} is not in vocabulary {vocabulary.name!r}"
        )
    class_id = vocabulary.class_index[canonical]
    gt_mask_path = resolve_gt_mask_path(image_path, gt_dir)

    with Image.open(image_path) as img:
        img_w, img_h = img.size
    with Image.open(gt_mask_path) as mask_img:
        binary_raw = np.asarray(mask_img.convert("L"))

    if binary_raw.shape != (img_h, img_w):
        raise ValueError(
            f"GT mask shape {binary_raw.shape} differs from image shape {(img_h, img_w)} "
            f"for {image_path.name}"
        )
    gt_binary = binary_raw > 127
    gt_semantic = np.full((img_h, img_w), IGNORE_INDEX, dtype=np.uint8)
    gt_semantic[gt_binary] = np.uint8(class_id)
    return GroundTruthSample(
        image_path=image_path,
        gt_mask_path=gt_mask_path,
        class_name=canonical,
        class_id=class_id,
        gt_semantic=gt_semantic,
        gt_binary=gt_binary,
    )
