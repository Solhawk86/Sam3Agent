'''统一网格候选生成和排序设置，批量语义计算与当前评分公式一致。'''

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils

from .memory import PrototypeBank


def point_grid(width: int, height: int, side: int = 32) -> np.ndarray:
    '''在网格单元中心布置独立前景点，坐标使用原图像素单位。'''

    values = (np.arange(side, dtype=np.float32) + .5) / side
    x, y = np.meshgrid(values * width, values * height)
    return np.stack([x.ravel(), y.ravel()], axis=-1)


def semantic_batch(features: torch.Tensor, masks: np.ndarray, bank: PrototypeBank) -> np.ndarray:
    '''将覆盖率加权池化向量化，保持现有 SGQAScorer 的数学定义。'''

    assert masks.ndim == 3 and masks.any(axis=(1, 2)).all()
    coverage = torch.cat([
        F.interpolate(torch.from_numpy(masks[start:start + 16].astype(np.float32))[:, None],
                      size=features.shape[:2], mode='area')[:, 0].flatten(1)
        for start in range(0, len(masks), 16)])
    pooled = coverage @ features.reshape(-1, features.shape[-1]) / coverage.sum(1, keepdim=True)
    assert torch.isfinite(pooled).all() and (pooled.norm(dim=1) > 1e-8).all()
    similarities = F.normalize(pooled, dim=1) @ bank.prototypes.T
    classes = torch.stack([similarities[:, bank.class_indices == index].max(1).values
                           for index in range(len(bank.classes))], dim=1)
    return classes.numpy()


def predict_inst_bool(model: Any, state: dict, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    '''复用相同解码与后处理，直接传输布尔掩码以避免巨大的 float32 副本。'''

    predictor = model.inst_interactive_predictor
    original = predictor.predict

    def predict_bool(point_coords, point_labels, box, multimask_output, return_logits):
        '''只更改官方 predict 的最终 CPU 转换，保留原始提示与解码路径。'''

        mask_input, coordinates, labels, boxes = predictor._prep_prompts(
            point_coords, point_labels, box, None, True)
        masks, scores, _ = predictor._predict(coordinates, labels, boxes, mask_input,
                                               multimask_output, return_logits=return_logits)
        return masks.squeeze(0).detach().cpu().numpy(), scores.squeeze(0).float().detach().cpu().numpy(), None

    predictor.predict = predict_bool
    try:
        masks, scores, _ = model.predict_inst(
            state, point_coords=points[:, None, :],
            point_labels=np.ones((len(points), 1), dtype=np.int32), box=None,
            multimask_output=True, return_logits=False)
    finally:
        predictor.predict = original
    return masks, scores


def generate_pool(model: Any, processor: Any, image: Image.Image, features: torch.Tensor,
                  bank: PrototypeBank, side: int = 32, batch_size: int = 64,
                  iou_threshold: float = .4) -> tuple[list[dict], dict]:
    '''每点独立生成三个候选，共同过滤后保留所有 RLE 和三种分数。'''

    points = point_grid(image.width, image.height, side)
    records = []
    stats = {'points': len(points), 'raw_candidates': 0, 'below_iou_threshold': 0,
             'empty_after_iou_filter': 0}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        state = processor.set_image(image)
        for start in range(0, len(points), batch_size):
            chunk = points[start:start + batch_size]
            # [B, 1, 2] 表示 B 个独立单点提示，不是一个含 B 个正点的提示。
            masks, scores = predict_inst_bool(model, state, chunk)
            masks = np.asarray(masks).reshape(len(chunk) * 3, image.height, image.width).astype(bool, copy=False)
            native = np.asarray(scores).reshape(-1)
            assert len(native) == len(masks) and np.isfinite(native).all()
            stats['raw_candidates'] += len(native)
            good = native > iou_threshold
            stats['below_iou_threshold'] += int((~good).sum())
            nonempty = masks.any(axis=(1, 2))
            stats['empty_after_iou_filter'] += int((good & ~nonempty).sum())
            indices = np.flatnonzero(good & nonempty)
            if not len(indices):
                continue
            kept = masks[indices]
            # CPU float32，与当前模块的特征、覆盖率和余弦定义相同。
            class_scores = semantic_batch(features, kept, bank)
            raw_cosine = class_scores.max(axis=1)
            semantic = np.clip(raw_cosine, 0, 1)
            rles = [mask_utils.encode(np.asfortranarray(mask.view(np.uint8))) for mask in kept]
            boxes = mask_utils.toBbox(rles)
            areas = mask_utils.area(rles)
            for i, original in enumerate(indices):
                score = float(native[original])
                xywh = boxes[i].tolist()
                records.append({
                    'candidate': int(start * 3 + original), 'point_index': int(start + original // 3),
                    'point_xy': points[start + original // 3].tolist(), 'multimask_index': int(original % 3),
                    'sam3_score': score, 'dino_score': float(semantic[i]), 'raw_cosine': float(raw_cosine[i]),
                    'sgqa_score': float(np.sqrt(float(semantic[i]) * np.clip(score, 0, 1))),
                    'predicted_class': bank.classes[int(class_scores[i].argmax())],
                    'area': int(areas[i]), 'bbox_xywh': xywh,
                    'rle': {'size': [image.height, image.width], 'counts': rles[i]['counts'].decode()},
                })
    return records, stats


def ranked_box_nms(records: list[dict], method: str, threshold: float = .5, limit: int = 100) -> list[int]:
    '''各方法共用类别无关框 NMS，只替换排序分数并稳定打破同分。'''

    if not records:
        return []
    boxes = np.asarray([row['bbox_xywh'] for row in records], dtype=float)
    boxes[:, 2:] += boxes[:, :2]
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    order = np.argsort(-np.asarray([r[f'{method}_score'] for r in records]), kind='stable')
    keep = []
    while len(order) and len(keep) < limit:
        index = int(order[0])
        keep.append(index)
        rest = order[1:]
        intersection = np.maximum(0, np.minimum(boxes[index, 2:], boxes[rest, 2:]) -
                                   np.maximum(boxes[index, :2], boxes[rest, :2])).prod(1)
        overlap = intersection / np.maximum(areas[index] + areas[rest] - intersection, 1e-12)
        order = rest[overlap <= threshold]
    return keep
