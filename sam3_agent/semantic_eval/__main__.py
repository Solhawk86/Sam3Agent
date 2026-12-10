'''离线语义分割评估命令行入口：python -m sam3_agent.semantic_eval --config ...'''

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from ..batch.runner import resolve_images
from ..config.factory import build_run_config
from ..config.loader import load_config
from ..vocabulary.loader import load_vocabulary
from .ground_truth import load_ground_truth_sample
from .metrics import SemanticMetricAccumulator, load_prediction_artifacts
from .report import format_mmseg_table, write_evaluation_reports


def build_parser() -> argparse.ArgumentParser:
    '''构造离线语义分割评估命令行参数解析器。'''

    parser = argparse.ArgumentParser(
        description="Evaluate closed-set semantic segmentation predictions under Earth2Ocean protocol."
    )
    parser.add_argument(
        "--config",
        default="mas3k_semantic_config.yaml",
        help="Path to YAML run configuration.",
    )
    parser.add_argument("--image-dir", default=None, help="Override input.image_dir.")
    parser.add_argument("--image-list", default=None, help="Override input.image_list.")
    parser.add_argument("--pattern", default=None, help="Override input.pattern.")
    parser.add_argument("--start-index", type=int, default=None, help="Override input.start_index.")
    parser.add_argument("--limit", type=int, default=None, help="Override input.limit.")
    parser.add_argument("--output-dir", default=None, help="Override output.output_dir.")
    parser.add_argument("--semantic-mask-dir", default=None, help="Override output.semantic_mask_dir.")
    parser.add_argument("--gt-dir", default=None, help="Override evaluation.gt_dir.")
    parser.add_argument("--eval-dir", default=None, help="Override evaluation.eval_dir.")
    parser.add_argument(
        "--split-name",
        default=None,
        help="Optional split label recorded in metrics.json (e.g. mas3k_test_1141 or mas3k_full_2909).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> dict:
    '''加载配置、逐图累计语义指标并导出全套评估报告。'''

    args = build_parser().parse_args(argv)
    workspace_root = Path.cwd()
    raw_config, config_path = load_config(args.config, workspace_root)
    config = build_run_config(raw_config, config_path, workspace_root, args)
    vocabulary = load_vocabulary(config.vocabulary.name, config.vocabulary.path)

    gt_dir = (
        Path(args.gt_dir).expanduser()
        if args.gt_dir is not None
        else config.evaluation.gt_dir
    )
    eval_dir = (
        Path(args.eval_dir).expanduser()
        if args.eval_dir is not None
        else (config.evaluation.eval_dir or (config.output.output_dir / "eval"))
    )

    image_paths, image_source = resolve_images(config)
    accumulator = SemanticMetricAccumulator(vocabulary)
    for image_path in image_paths:
        sample = load_ground_truth_sample(
            image_path=image_path,
            gt_dir=gt_dir,
            prompt_config=config.prompt,
            vocabulary=vocabulary,
        )
        pred, status, recognized, prompt_outcomes = load_prediction_artifacts(
            sample,
            output_dir=config.output.output_dir,
            semantic_mask_dir=config.output.semantic_mask_dir,
        )
        accumulator.update(
            sample.gt_semantic,
            pred,
            sample.class_id,
            image_name=image_path.name,
            status=status,
            recognized_categories=recognized,
            prompt_outcomes=prompt_outcomes,
        )

    split_info = {
        "split_name": args.split_name or str(image_source),
        "image_source": str(image_source),
        "num_images": len(image_paths),
        "vocabulary": vocabulary.name,
        "num_classes": len(vocabulary.entries),
    }
    summary = accumulator.compute(split_info=split_info)
    report_paths = write_evaluation_reports(eval_dir, accumulator, summary)
    print(format_mmseg_table(summary))
    print(f"Saved evaluation reports to: {eval_dir}")
    for key, path in report_paths.items():
        print(f"  {key}: {path}")
    return summary


if __name__ == "__main__":
    main()
