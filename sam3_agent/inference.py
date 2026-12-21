# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

'''单图推理及完整、部分结果的独立导出。'''

import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .agent_core import agent_inference
from .segmentation_memory.storage import write_json_atomic
from .semantic.outputs import build_union_binary_mask, save_semantic_outputs
from .tools.protocol import SingleImageSegmentationBackend
from .vocabulary import ClosedSetVocabulary


def get_result_dir(output_dir: str, image_path: str) -> str:
    '''按照图片文件名定位单图结果目录。'''

    image_basename = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(output_dir, "result", image_basename)


def _build_union_binary_mask(final_output_dict: dict[str, Any]) -> np.ndarray:
    '''合并已选 RLE，输出原图尺寸的零或 255 二值掩码。'''

    return build_union_binary_mask(final_output_dict)


def save_final_binary_mask(
    final_output_dict: dict[str, Any], output_path: str | Path
) -> None:
    '''保存接受集合的二值并集，不引入候选状态以外的筛选。'''

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_build_union_binary_mask(final_output_dict)).save(output_path)


def run_single_image_inference(
    image_path: str,
    *,
    vocabulary: ClosedSetVocabulary,
    llm_config: dict[str, Any],
    send_generate_request: Callable[..., Any],
    segmentation_tool: SingleImageSegmentationBackend,
    output_dir: str = "agent_output",
    debug: bool = False,
    max_generations: int = 20,
    final_mask_output_dir: str | None = None,
    verbose: bool = False,
    max_box_tasks_per_round: int = 4,
    recognition_max_retries: int = 2,
    recognition_min_confidence: float = 0.3,
    semantic_mask_output_dir: str | None = None,
    save_instance_masks: bool = False,
    save_semantic_color: bool = False,
) -> dict[str, Any]:
    '''执行批量记忆推理，仅将完整结果写入可跳过的完成文件。'''

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    result_dir = Path(get_result_dir(output_dir, image_path))
    result_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = result_dir / "pred.json"
    output_image_path = result_dir / "pred.png"
    history_path = result_dir / "history.json"
    final_mask_path = (
        Path(final_mask_output_dir) / f"{Path(image_path).stem}.png"
        if final_mask_output_dir is not None
        else result_dir / "pred_mask.png"
    )
    if output_json_path.exists():
        saved = json.loads(output_json_path.read_text(encoding="utf-8"))
        categories = saved.get("pred_categories", [])
        class_index = vocabulary.class_index
        if (
            saved.get("mode") != "closed_set_semantic"
            or not (result_dir / "pred_semantic.png").is_file()
            or saved.get("vocabulary") not in (None, vocabulary.name)
            or not categories
            or any(name not in class_index for name in categories)
            or saved.get("pred_category_ids") != [class_index[name] for name in categories]
        ):
            raise ValueError(f"Incompatible prediction in {result_dir}. Use a separate output directory.")
        return {
            "status": "skipped",
            "result_dir": str(result_dir),
            "output_json_path": str(output_json_path),
            "output_image_path": str(output_image_path),
            "agent_history_path": str(history_path),
            "final_mask_path": str(final_mask_path),
            "llm_name": llm_config["name"],
        }

    history, outputs, rendered = agent_inference(
        image_path,
        send_generate_request=send_generate_request,
        segmentation_tool=segmentation_tool,
        output_dir=output_dir,
        debug=debug,
        max_generations=max_generations,
        llm_log_dir=str(result_dir),
        verbose=verbose,
        max_box_tasks_per_round=max_box_tasks_per_round,
        vocabulary=vocabulary,
        recognition_max_retries=recognition_max_retries,
        recognition_min_confidence=recognition_min_confidence,
    )
    outputs["image_path"] = image_path
    outputs["vocabulary"] = vocabulary.name
    partial = outputs["status"] == "partial"
    if partial:
        output_json_path = result_dir / "partial_pred.json"
        output_image_path = result_dir / "partial_pred.png"
        final_mask_path = result_dir / "partial_mask.png"
        history_path = result_dir / "partial_history.json"

    run_dir = Path(outputs["run_dir"])
    run_recognition_path = run_dir / "recognition.json"
    if run_recognition_path.exists():
        (result_dir / "recognition.json").write_text(
            run_recognition_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    rendered.save(output_image_path)
    rendered.save(run_dir / output_image_path.name)
    save_final_binary_mask(outputs, final_mask_path)
    save_final_binary_mask(
        outputs, run_dir / ("partial_mask.png" if partial else "pred_mask.png")
    )
    semantic_paths = save_semantic_outputs(
        outputs,
        result_dir,
        run_dir,
        vocabulary,
        semantic_mask_output_dir=semantic_mask_output_dir,
        image_stem=Path(image_path).stem,
        partial=partial,
        save_instance_masks=save_instance_masks,
        save_semantic_color=save_semantic_color,
    )
    write_json_atomic(history_path, history)
    write_json_atomic(run_dir / "history.json", history)
    write_json_atomic(run_dir / output_json_path.name, outputs)
    # 完成 JSON 最后写入，失败的导出不会被下一次运行当作成功跳过。
    write_json_atomic(output_json_path, outputs)
    result_summary = {
        "status": outputs["status"],
        "termination_reason": outputs["termination_reason"],
        "result_dir": str(result_dir),
        "run_dir": str(run_dir),
        "output_json_path": str(output_json_path),
        "output_image_path": str(output_image_path),
        "agent_history_path": str(history_path),
        "final_mask_path": str(final_mask_path),
        "llm_name": llm_config["name"],
        "statistics": outputs["statistics"],
    }
    result_summary.update(semantic_paths)
    return result_summary
