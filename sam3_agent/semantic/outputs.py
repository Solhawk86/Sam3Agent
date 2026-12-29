'''闭集语义分割结果的语义标签图、彩色可视化与逐实例掩码导出。'''

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pycocotools.mask as mask_utils
from PIL import Image

from ..vocabulary import ClosedSetVocabulary


IGNORE_INDEX = 255


def decode_rle_mask(rle_counts: str, height: int, width: int) -> np.ndarray:
    '''将单条序列化 RLE 解码为原图尺寸的布尔二维掩码。'''

    decoded = mask_utils.decode({"size": [height, width], "counts": rle_counts})
    if decoded.ndim == 3:
        decoded = decoded[:, :, 0]
    return decoded > 0


def build_union_binary_mask(final_output_dict: dict[str, Any]) -> np.ndarray:
    '''合并已选 RLE，输出原图尺寸的 0/255 二值并集掩码。'''

    height = int(final_output_dict["orig_img_h"])
    width = int(final_output_dict["orig_img_w"])
    merged_mask = np.zeros((height, width), dtype=np.uint8)
    for rle_counts in final_output_dict.get("pred_masks", []):
        merged_mask |= decode_rle_mask(rle_counts, height, width).astype(np.uint8)
    return merged_mask * 255


def build_semantic_map(
    outputs: dict[str, Any],
    class_index: dict[str, int],
    *,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    '''
    根据已接受掩码及其类别生成单通道 uint8 语义标签图。

    像素值为对应类别的 class_id（0..N-1），未被任何掩码覆盖的像素保持 ignore_index（默认 255）。
    冲突解决规则：不同类别掩码重叠时，SAM3 score 高者优先；score 相同时面积小者优先（小目标覆盖大目标）；
    同类掩码直接取并集。
    '''

    height = int(outputs["orig_img_h"])
    width = int(outputs["orig_img_w"])
    semantic_map = np.full((height, width), ignore_index, dtype=np.uint8)

    masks = outputs.get("pred_masks", [])
    scores = outputs.get("pred_scores", [])
    categories = outputs.get("pred_categories")
    category_ids = outputs.get("pred_category_ids")

    if not masks:
        return semantic_map
    if categories is None and category_ids is None:
        raise ValueError("Semantic outputs require pred_categories or pred_category_ids")

    items: list[tuple[float, int, int, np.ndarray]] = []
    for index, rle_counts in enumerate(masks):
        score = float(scores[index]) if index < len(scores) else 0.0
        if category_ids is not None and index < len(category_ids) and category_ids[index] is not None:
            class_id = int(category_ids[index])
        elif categories is not None and index < len(categories) and categories[index] in class_index:
            class_id = int(class_index[categories[index]])
        else:
            raise ValueError(f"Mask #{index} is missing a valid closed-set category")
        binary = decode_rle_mask(rle_counts, height, width)
        area = int(binary.sum())
        if area == 0:
            continue
        items.append((score, area, class_id, binary))

    # 按 (score, -area) 升序绘制，后绘制者覆盖先绘制者：高分胜出，同分小面积胜出。
    items.sort(key=lambda entry: (entry[0], -entry[1]))
    for _score, _area, class_id, binary in items:
        semantic_map[binary] = np.uint8(class_id)
    return semantic_map


def render_semantic_color_map(
    semantic_map: np.ndarray,
    palette: Sequence[tuple[int, int, int]],
    *,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    '''使用词典调色板把单通道语义标签图渲染为 RGB 彩色可视化图像。'''

    height, width = semantic_map.shape
    color = np.zeros((height, width, 3), dtype=np.uint8)
    for class_id, rgb in enumerate(palette):
        mask = semantic_map == class_id
        if np.any(mask):
            color[mask] = np.asarray(rgb, dtype=np.uint8)
    if ignore_index is not None:
        color[semantic_map == ignore_index] = (0, 0, 0)
    return color


def save_semantic_outputs(
    outputs: dict[str, Any],
    result_dir: Path,
    run_dir: Path,
    vocabulary: ClosedSetVocabulary,
    *,
    semantic_mask_output_dir: str | Path | None = None,
    image_stem: str | None = None,
    partial: bool = False,
    save_instance_masks: bool = False,
    save_semantic_color: bool = False,
) -> dict[str, str | None]:
    '''导出语义标签图、可选彩色可视化以及逐实例二值掩码。'''

    semantic_map = build_semantic_map(outputs, vocabulary.class_index)
    semantic_name = "partial_semantic.png" if partial else "pred_semantic.png"
    result_semantic_path = result_dir / semantic_name
    run_semantic_path = run_dir / semantic_name
    semantic_image = Image.fromarray(semantic_map, mode="L")
    semantic_image.save(result_semantic_path)
    semantic_image.save(run_semantic_path)

    exported_semantic_path: Path = result_semantic_path
    if semantic_mask_output_dir is not None and not partial:
        stem = image_stem or Path(outputs["original_image_path"]).stem
        export_dir = Path(semantic_mask_output_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        exported_semantic_path = export_dir / f"{stem}.png"
        semantic_image.save(exported_semantic_path)

    color_path: str | None = None
    if save_semantic_color:
        color_name = (
            "partial_semantic_color.png" if partial else "pred_semantic_color.png"
        )
        color_img = Image.fromarray(
            render_semantic_color_map(semantic_map, vocabulary.palette), mode="RGB"
        )
        color_img.save(result_dir / color_name)
        color_img.save(run_dir / color_name)
        color_path = str(result_dir / color_name)

    if save_instance_masks:
        masks_dir = result_dir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        height = int(outputs["orig_img_h"])
        width = int(outputs["orig_img_w"])
        mask_ids = outputs.get("mask_ids", [])
        categories = outputs.get("pred_categories", [])
        for index, rle_counts in enumerate(outputs.get("pred_masks", [])):
            mask_id = mask_ids[index] if index < len(mask_ids) else f"m{index + 1}"
            category = categories[index] if index < len(categories) else "unknown"
            category = category.replace("/", "_").replace("\\", "_")
            binary = decode_rle_mask(rle_counts, height, width).astype(np.uint8) * 255
            Image.fromarray(binary, mode="L").save(
                masks_dir / f"{mask_id}_{category}.png"
            )

    return {
        "semantic_mask_path": str(exported_semantic_path),
        "semantic_color_path": color_path,
    }
