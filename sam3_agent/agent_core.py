# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

'''批量分割 Agent 的公共入口。'''

from typing import Any, Callable

from PIL import Image

from .llm_client import send_generate_request
from .paths import DEFAULT_OUTPUT_DIR
from .recognition.runner import run_category_recognition
from .tools.protocol import SingleImageSegmentationBackend
from .vocabulary import ClosedSetVocabulary


def agent_inference(
    img_path: str,
    *,
    vocabulary: ClosedSetVocabulary,
    debug: bool = False,
    send_generate_request: Callable[..., Any] = send_generate_request,
    segmentation_tool: SingleImageSegmentationBackend | None = None,
    max_generations: int = 20,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    llm_log_dir: str | None = None,
    verbose: bool = True,
    max_box_tasks_per_round: int = 4,
    recognition_max_retries: int = 2,
    recognition_min_confidence: float = 0.3,
) -> tuple[list[dict[str, Any]], dict[str, Any], Image.Image]:
    '''先识别图片中的类别，再按词典审核分割结果。'''

    from .segmentation_memory.runner import run_memory_agent

    if segmentation_tool is None:
        raise ValueError("segmentation_tool is required")
    recognition = run_category_recognition(
        image_path=img_path,
        request=send_generate_request,
        vocabulary=vocabulary,
        max_retries=recognition_max_retries,
        min_confidence=recognition_min_confidence,
        verbose=verbose,
    )
    return run_memory_agent(
        image_path=img_path,
        backend=segmentation_tool,
        request=send_generate_request,
        max_generations=max_generations,
        max_boxes=max_box_tasks_per_round,
        output_dir=output_dir,
        result_dir=llm_log_dir,
        verbose=verbose,
        debug=debug,
        vocabulary=vocabulary,
        recognition=recognition,
    )
