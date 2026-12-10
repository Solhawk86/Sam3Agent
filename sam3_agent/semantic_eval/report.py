'''输出 mmseg 风格逐类表格及全套评估 JSON/CSV 报告。'''

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from ..segmentation_memory.storage import write_json_atomic
from ..sgqa.evaluation_metrics import write_csv
from .metrics import SemanticMetricAccumulator


def format_mmseg_table(summary: dict[str, Any]) -> str:
    '''格式化与 mmseg IoUMetric 及 Earth2Ocean 解析脚本兼容的逐类指标表格。'''

    per_class = summary["per_class"]
    name_width = max(len("Class"), *(len(row["class_name"]) for row in per_class))
    val_width = 7
    border = f"+-{'-' * name_width}-+-{'-' * val_width}-+-{'-' * val_width}-+"

    lines = [
        border,
        f"| {'Class':^{name_width}} | {'IoU':^{val_width}} | {'Acc':^{val_width}} |",
        border,
    ]
    for row in per_class:
        iou_str = "nan" if row["iou"] is None else f"{row['iou']:.2f}"
        acc_str = "nan" if row["acc"] is None else f"{row['acc']:.2f}"
        lines.append(
            f"| {row['class_name']:<{name_width}} | {iou_str:>{val_width}} | {acc_str:>{val_width}} |"
        )
    lines.append(border)

    e2o = summary["earth2ocean"]
    sum_border = f"+-{'-' * val_width}-+-{'-' * val_width}-+-{'-' * val_width}-+"
    aacc_str = "nan" if e2o["aAcc"] is None else f"{e2o['aAcc']:.2f}"
    miou_str = "nan" if e2o["mIoU"] is None else f"{e2o['mIoU']:.2f}"
    macc_str = "nan" if e2o["mAcc"] is None else f"{e2o['mAcc']:.2f}"
    lines.extend(
        [
            "",
            sum_border,
            f"| {'aAcc':^{val_width}} | {'mIoU':^{val_width}} | {'mAcc':^{val_width}} |",
            sum_border,
            f"| {aacc_str:>{val_width}} | {miou_str:>{val_width}} | {macc_str:>{val_width}} |",
            sum_border,
        ]
    )
    return "\n".join(lines) + "\n"


def _write_confusion_csv(
    path: Path,
    matrix: np.ndarray,
    class_names: tuple[str, ...],
) -> None:
    '''将 N x N 混淆矩阵导出为带行列类别名的 CSV 文件。'''

    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gt\\pred", *class_names])
        for row_idx, name in enumerate(class_names):
            writer.writerow([name, *matrix[row_idx].tolist()])


def write_evaluation_reports(
    eval_dir: Path,
    accumulator: SemanticMetricAccumulator,
    summary: dict[str, Any],
) -> dict[str, Path]:
    '''将全部汇总 JSON、逐类/逐图 CSV、混淆矩阵、提示词统计和 mmseg 表格写入 eval_dir。'''

    eval_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": eval_dir / "metrics.json",
        "per_class": eval_dir / "per_class.csv",
        "per_image": eval_dir / "per_image.csv",
        "confusion_pixel": eval_dir / "confusion_pixel.csv",
        "confusion_image": eval_dir / "confusion_image.csv",
        "prompt_usage": eval_dir / "prompt_usage.csv",
        "results_table": eval_dir / "results_table.txt",
    }

    write_json_atomic(paths["metrics"], summary)
    write_csv(paths["per_class"], summary["per_class"])
    write_csv(paths["per_image"], accumulator.per_image_rows)
    _write_confusion_csv(
        paths["confusion_pixel"],
        accumulator.confusion_pixel,
        accumulator.vocabulary.names,
    )
    _write_confusion_csv(
        paths["confusion_image"],
        accumulator.confusion_image,
        accumulator.vocabulary.names,
    )
    write_csv(paths["prompt_usage"], summary["prompt_usage"])
    paths["results_table"].write_text(format_mmseg_table(summary), encoding="utf-8")
    return paths
