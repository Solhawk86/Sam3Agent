'''复现 Earth2Ocean / mmseg IoUMetric 主指标以及含背景、前景、识别和提示词补充指标。'''

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from ..semantic.outputs import IGNORE_INDEX
from ..sgqa.evaluation_metrics import mask_metrics
from ..vocabulary import ClosedSetVocabulary
from .ground_truth import GroundTruthSample


def _safe_percent_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    '''安全计算百分比商值，分母为 0 的位置返回 NaN。'''

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(den > 0, (num.astype(np.float64) / den.astype(np.float64)) * 100.0, np.nan)
    return ratio


def _round_or_none(value: float) -> float | None:
    '''将有限浮点数保留两位小数，NaN 转为 None 以便 JSON 序列化。'''

    return None if np.isnan(value) else round(float(value), 2)


class SemanticMetricAccumulator:
    '''跨图累计 Earth2Ocean 前景主指标、含背景指标、前景二值指标与混淆矩阵。'''

    def __init__(self, vocabulary: ClosedSetVocabulary) -> None:
        '''按词典类别数初始化全部像素与图像级统计累加器。'''

        self.vocabulary = vocabulary
        self.num_classes = len(vocabulary.entries)
        # Earth2Ocean 前景主指标（ignore_index=255）
        self.intersect = np.zeros(self.num_classes, dtype=np.int64)
        self.area_pred = np.zeros(self.num_classes, dtype=np.int64)
        self.area_label = np.zeros(self.num_classes, dtype=np.int64)
        # 含背景指标（索引 num_classes 表示背景）
        self.intersect_bg = np.zeros(self.num_classes + 1, dtype=np.int64)
        self.area_pred_bg = np.zeros(self.num_classes + 1, dtype=np.int64)
        self.area_label_bg = np.zeros(self.num_classes + 1, dtype=np.int64)
        # 混淆矩阵
        self.confusion_pixel = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.confusion_image = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        # 类别无关前景累计 TP/FP/FN
        self.fg_tp = 0
        self.fg_fp = 0
        self.fg_fn = 0
        self.per_image_rows: list[dict[str, Any]] = []
        # 阶段 A 识别统计
        self.rec_images = 0
        self.rec_hits = 0
        self.rec_recall_sum = 0.0
        self.rec_total_predicted = 0
        self.rec_precision_sum = 0.0
        # 失败状态统计
        self.status_counts: dict[str, int] = defaultdict(int)
        # 提示词使用统计: (gt_class, prompt) -> [uses, accepted_uses]
        self.prompt_stats: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])

    def update(
        self,
        gt_semantic: np.ndarray,
        pred_semantic: np.ndarray,
        gt_class_id: int | None = None,
        *,
        image_name: str = "",
        status: str = "success",
        recognized_categories: Sequence[str] | None = None,
        prompt_outcomes: Sequence[tuple[str, bool]] | None = None,
    ) -> dict[str, Any]:
        '''累加单张图片的像素级与图像级统计，并返回逐图记录。'''

        if gt_semantic.shape != pred_semantic.shape:
            raise ValueError(
                f"Prediction shape {pred_semantic.shape} differs from GT shape {gt_semantic.shape}"
            )
        num_classes = self.num_classes
        gt = gt_semantic.astype(np.int64, copy=False)
        pred = pred_semantic.astype(np.int64, copy=False)

        # 1. Earth2Ocean 协议：仅在 gt != 255 的前景区域统计
        valid = gt != IGNORE_INDEX
        p_valid = pred[valid]
        g_valid = gt[valid]
        img_intersect = np.bincount(g_valid[p_valid == g_valid], minlength=num_classes)
        img_area_pred = np.bincount(p_valid[p_valid < num_classes], minlength=num_classes)
        img_area_label = np.bincount(g_valid, minlength=num_classes)
        gt_ids = np.flatnonzero(img_area_label).tolist()
        gt_names = [self.vocabulary.entries[i].name for i in gt_ids]
        single_id = gt_ids[0] if len(gt_ids) == 1 else None
        if gt_class_id is not None and gt_class_id != single_id:
            raise ValueError(f"Image label {gt_class_id} conflicts with GT classes {gt_ids}")
        self.intersect += img_intersect
        self.area_pred += img_area_pred
        self.area_label += img_area_label

        # 像素级混淆矩阵（仅在 GT 前景且预测落在 0..num_classes-1 处统计）
        in_range = p_valid < num_classes
        if np.any(in_range):
            flat_idx = g_valid[in_range] * num_classes + p_valid[in_range]
            self.confusion_pixel += np.bincount(
                flat_idx, minlength=num_classes * num_classes
            ).reshape(num_classes, num_classes)

        # 2. 含背景变体：未覆盖像素（255）映射为背景类 num_classes
        gt_bg = np.where(gt == IGNORE_INDEX, num_classes, gt)
        pred_bg = np.where(pred >= num_classes, num_classes, pred)
        self.intersect_bg += np.bincount(
            gt_bg[pred_bg == gt_bg], minlength=num_classes + 1
        )
        self.area_pred_bg += np.bincount(pred_bg.ravel(), minlength=num_classes + 1)
        self.area_label_bg += np.bincount(gt_bg.ravel(), minlength=num_classes + 1)

        # 3. 类别无关前景二值指标（复用 sgqa.evaluation_metrics.mask_metrics）
        gt_fg = gt != IGNORE_INDEX
        pred_fg = pred < num_classes
        fg_stats = mask_metrics(pred_fg, gt_fg)
        self.fg_tp += fg_stats["tp"]
        self.fg_fp += fg_stats["fp"]
        self.fg_fn += fg_stats["fn"]

        # 多类别场景没有唯一的图像级真值，Top-1 和图像混淆矩阵仅统计单类图。
        gt_class_name = " | ".join(gt_names)
        pred_counts = np.bincount(pred[pred < num_classes], minlength=num_classes)
        top1_class_id = int(np.argmax(pred_counts)) if pred_counts.any() else None
        top1_class_name = (
            self.vocabulary.entries[top1_class_id].name if top1_class_id is not None else ""
        )
        if single_id is not None and top1_class_id is not None:
            self.confusion_image[single_id, top1_class_id] += 1

        # 阶段 A 按整张图的真值类别集合计算召回与精度。
        rec_hit: bool | None = None
        rec_count: int | None = None
        if recognized_categories is not None and gt_names:
            predicted = set(recognized_categories)
            rec_count = len(predicted)
            hits = len(predicted.intersection(gt_names))
            rec_hit = hits > 0
            self.rec_images += 1
            self.rec_hits += hits
            self.rec_recall_sum += hits / len(gt_names)
            self.rec_total_predicted += rec_count
            self.rec_precision_sum += hits / rec_count if rec_count else 0.0

        # 6. 提示词使用统计
        if prompt_outcomes and gt_names:
            for prompt, accepted in prompt_outcomes:
                bucket = self.prompt_stats[(gt_class_name, prompt)]
                bucket[0] += 1
                if accepted:
                    bucket[1] += 1

        self.status_counts[status] += 1
        row = {
            "image_name": image_name,
            "gt_class": gt_class_name,
            "gt_class_id": "" if single_id is None else single_id,
            "gt_class_ids": gt_ids,
            "pred_top1_class": top1_class_name or "",
            "pred_top1_class_id": "" if top1_class_id is None else top1_class_id,
            "top1_correct": "" if single_id is None else int(top1_class_id == single_id),
            "fg_iou": round(float(fg_stats["iou"]), 6),
            "fg_dice": round(float(fg_stats["dice"]), 6),
            "fg_precision": round(float(fg_stats["precision"]), 6),
            "fg_recall": round(float(fg_stats["recall"]), 6),
            "rec_hit": "" if rec_hit is None else int(rec_hit),
            "rec_count": "" if rec_count is None else rec_count,
            "status": status,
        }
        self.per_image_rows.append(row)
        return row

    def compute(self, split_info: dict[str, Any] | None = None) -> dict[str, Any]:
        '''汇总全部主指标与补充指标，生成结构化评估字典。'''

        union = self.area_pred + self.area_label - self.intersect
        iou_per_class = _safe_percent_ratio(self.intersect, union)
        acc_per_class = _safe_percent_ratio(self.intersect, self.area_label)

        miou = float(np.nanmean(iou_per_class)) if np.any(~np.isnan(iou_per_class)) else np.nan
        macc = float(np.nanmean(acc_per_class)) if np.any(~np.isnan(acc_per_class)) else np.nan
        total_label = int(self.area_label.sum())
        aacc = (
            (float(self.intersect.sum()) / float(total_label)) * 100.0
            if total_label > 0
            else np.nan
        )

        union_bg = self.area_pred_bg + self.area_label_bg - self.intersect_bg
        iou_bg = _safe_percent_ratio(self.intersect_bg, union_bg)
        miou_with_bg = float(np.nanmean(iou_bg)) if np.any(~np.isnan(iou_bg)) else np.nan
        miou_fg_only = (
            float(np.nanmean(iou_bg[: self.num_classes]))
            if np.any(~np.isnan(iou_bg[: self.num_classes]))
            else np.nan
        )

        fg_union = self.fg_tp + self.fg_fp + self.fg_fn
        fg_global_iou = (self.fg_tp / fg_union) if fg_union > 0 else 1.0
        fg_global_dice = (
            (2 * self.fg_tp) / (2 * self.fg_tp + self.fg_fp + self.fg_fn)
            if (2 * self.fg_tp + self.fg_fp + self.fg_fn) > 0
            else 1.0
        )
        fg_mean_iou = (
            float(np.mean([row["fg_iou"] for row in self.per_image_rows]))
            if self.per_image_rows
            else 0.0
        )
        fg_mean_dice = (
            float(np.mean([row["fg_dice"] for row in self.per_image_rows]))
            if self.per_image_rows
            else 0.0
        )
        single_results = [
            row["top1_correct"] for row in self.per_image_rows if row["top1_correct"] != ""
        ]
        top1_acc = float(np.mean(single_results)) * 100.0 if single_results else np.nan

        per_class_rows = []
        for entry in self.vocabulary.entries:
            cid = entry.class_id
            per_class_rows.append(
                {
                    "class_id": cid,
                    "class_name": entry.name,
                    "iou": _round_or_none(iou_per_class[cid]),
                    "acc": _round_or_none(acc_per_class[cid]),
                    f"iou_{self.num_classes + 1}": _round_or_none(iou_bg[cid]),
                    "intersect": int(self.intersect[cid]),
                    "union": int(union[cid]),
                    "area_pred": int(self.area_pred[cid]),
                    "area_label": int(self.area_label[cid]),
                }
            )

        prompt_rows = [
            {
                "gt_class": gt_class,
                "text_prompt": prompt,
                "uses": uses,
                "accepted_uses": accepted_uses,
                "accept_rate": round(accepted_uses / uses, 4) if uses else 0.0,
            }
            for (gt_class, prompt), (uses, accepted_uses) in sorted(
                self.prompt_stats.items(),
                key=lambda item: (item[0][0], -item[1][0], item[0][1]),
            )
        ]

        return {
            "split": split_info or {},
            "num_images": len(self.per_image_rows),
            "earth2ocean": {
                "aAcc": _round_or_none(aacc),
                "mIoU": _round_or_none(miou),
                "mAcc": _round_or_none(macc),
            },
            f"with_background_{self.num_classes + 1}": {
                "mIoU_with_bg": _round_or_none(miou_with_bg),
                "mIoU_fg_only": _round_or_none(miou_fg_only),
                "bg_IoU": _round_or_none(iou_bg[self.num_classes]),
            },
            "class_agnostic_foreground": {
                "mean_iou": round(fg_mean_iou * 100.0, 2),
                "mean_dice": round(fg_mean_dice * 100.0, 2),
                "global_iou": round(fg_global_iou * 100.0, 2),
                "global_dice": round(fg_global_dice * 100.0, 2),
            },
            "image_level": {
                "evaluated_images": len(single_results),
                "top1_accuracy": _round_or_none(top1_acc),
            },
            "stage_a_recognition": {
                "evaluated_images": self.rec_images,
                "recall": round((self.rec_recall_sum / self.rec_images) * 100.0, 2)
                if self.rec_images
                else None,
                "mean_precision": round(
                    (self.rec_precision_sum / self.rec_images) * 100.0, 2
                )
                if self.rec_images
                else None,
                "micro_precision": round(
                    (self.rec_hits / self.rec_total_predicted) * 100.0, 2
                )
                if self.rec_total_predicted
                else None,
                "avg_predicted_categories": round(
                    self.rec_total_predicted / self.rec_images, 3
                )
                if self.rec_images
                else None,
            },
            "status_counts": dict(self.status_counts),
            "per_class": per_class_rows,
            "prompt_usage": prompt_rows,
        }


def load_prediction_artifacts(
    sample: GroundTruthSample,
    output_dir: Path | None,
    semantic_mask_dir: Path | None,
) -> tuple[np.ndarray, str, list[str] | None, list[tuple[str, bool]]]:
    '''读取单张图的预测语义图、运行状态、阶段 A 识别类别与提示词接受统计。'''

    stem = sample.image_path.stem
    height, width = sample.gt_semantic.shape
    empty_pred = np.full((height, width), IGNORE_INDEX, dtype=np.uint8)

    result_dir = (output_dir / "result" / stem) if output_dir is not None else None
    semantic_path: Path | None = None
    if semantic_mask_dir is not None and (semantic_mask_dir / f"{stem}.png").is_file():
        semantic_path = semantic_mask_dir / f"{stem}.png"
    elif result_dir is not None and (result_dir / "pred_semantic.png").is_file():
        semantic_path = result_dir / "pred_semantic.png"
    elif result_dir is not None and (result_dir / "partial_semantic.png").is_file():
        semantic_path = result_dir / "partial_semantic.png"

    status = "missing"
    if result_dir is not None:
        if (result_dir / "pred.json").is_file():
            status = "success"
        elif (result_dir / "partial_pred.json").is_file():
            status = "partial"
        elif (result_dir / "error.txt").is_file():
            status = "error"
    elif semantic_path is not None:
        status = "success"

    if semantic_path is not None:
        with Image.open(semantic_path) as sem_img:
            pred = np.asarray(sem_img.convert("L"), dtype=np.uint8)
        if pred.shape != (height, width):
            pred = np.asarray(
                Image.fromarray(pred, mode="L").resize(
                    (width, height), Image.Resampling.NEAREST
                ),
                dtype=np.uint8,
            )
    else:
        pred = empty_pred

    recognized: list[str] | None = None
    if result_dir is not None:
        rec_path = result_dir / "recognition.json"
        if rec_path.is_file():
            rec_data = json.loads(rec_path.read_text(encoding="utf-8"))
            recognized = [
                str(item["category"])
                for item in rec_data.get("categories", [])
                if isinstance(item, dict) and "category" in item
            ]
        else:
            for pred_name in ("pred.json", "partial_pred.json"):
                pred_json = result_dir / pred_name
                if pred_json.is_file():
                    data = json.loads(pred_json.read_text(encoding="utf-8"))
                    rec_summary = data.get("recognition")
                    if isinstance(rec_summary, dict):
                        recognized = [
                            str(item["category"])
                            for item in rec_summary.get("categories", [])
                            if isinstance(item, dict) and "category" in item
                        ]
                    break

    prompt_outcomes: list[tuple[str, bool]] = []
    if result_dir is not None and (result_dir / "runs").is_dir():
        memory_files = sorted((result_dir / "runs").glob("*/memory.json"))
        if memory_files:
            mem = json.loads(memory_files[-1].read_text(encoding="utf-8"))
            candidates = mem.get("candidates", {})
            accepted_ids = {
                cid
                for cid, cand in candidates.items()
                if isinstance(cand, dict) and cand.get("status") == "accepted"
            }
            for attempt in mem.get("attempts", {}).values():
                if not isinstance(attempt, dict) or attempt.get("branch") != "text":
                    continue
                prompt = str(attempt.get("arguments", {}).get("text_prompt", "")).strip()
                if not prompt:
                    continue
                mask_ids = attempt.get("mask_ids", []) or []
                prompt_outcomes.append((prompt, any(mid in accepted_ids for mid in mask_ids)))

    return pred, status, recognized, prompt_outcomes
