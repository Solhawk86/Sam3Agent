# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

'''批量分割 Agent 的公共入口。'''

from typing import Any, Callable

from PIL import Image

from .llm_client import send_generate_request
from .recognition.runner import run_category_recognition
from .tools.protocol import SingleImageSegmentationBackend
from .vocabulary.mas3k import MAS3K_VOCABULARY, ClosedSetVocabulary


def agent_inference(
    img_path: str,
    initial_text_prompt: str | None = None,
    debug: bool = False,
    send_generate_request: Callable[..., Any] = send_generate_request,
    segmentation_tool: SingleImageSegmentationBackend | None = None,
    max_generations: int = 20,
    output_dir: str = "agent_output",
    llm_log_dir: str | None = None,
    verbose: bool = True,
    max_box_tasks_per_round: int = 4,
    *,
    mode: str = "exact_prompt",
    vocabulary: ClosedSetVocabulary | None = None,
    recognition_max_retries: int = 2,
    recognition_min_confidence: float = 0.3,
) -> tuple[list[dict[str, Any]], dict[str, Any], Image.Image]:
    '''运行单图批量审核与分割；闭集模式先执行阶段 A 识别再进入分割循环。'''

    from .segmentation_memory.runner import run_memory_agent

    if segmentation_tool is None:
        raise ValueError("segmentation_tool is required")
    if mode == "closed_set_semantic":
        active_vocabulary = vocabulary or MAS3K_VOCABULARY
        recognition = run_category_recognition(
            image_path=img_path,
            request=send_generate_request,
            vocabulary=active_vocabulary,
            max_retries=recognition_max_retries,
            min_confidence=recognition_min_confidence,
            verbose=verbose,
        )
        return run_memory_agent(
            image_path=img_path,
            query="",
            backend=segmentation_tool,
            request=send_generate_request,
            max_generations=max_generations,
            max_boxes=max_box_tasks_per_round,
            output_dir=output_dir,
            result_dir=llm_log_dir,
            verbose=verbose,
            debug=debug,
            mode=mode,
            vocabulary=active_vocabulary,
            recognition=recognition,
        )

    if initial_text_prompt is None:
        raise ValueError("initial_text_prompt is required in exact_prompt mode")
    return run_memory_agent(
        image_path=img_path,
        query=initial_text_prompt,
        backend=segmentation_tool,
        request=send_generate_request,
        max_generations=max_generations,
        max_boxes=max_box_tasks_per_round,
        output_dir=output_dir,
        result_dir=llm_log_dir,
        verbose=verbose,
        debug=debug,
        mode=mode,
    )
