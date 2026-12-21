'''对整个批次进行无副作用的前置校验。'''

from dataclasses import dataclass
from typing import Any

from ..tools.coordinates import validate_box
from ..tools.protocol import require_exact_arguments
from .models import Branch, SegmentationMemory
from .review import ReviewChange, require_category, require_list, validate_review


@dataclass(frozen=True)
class SegmentationTask:
    '''描述一项独立 SAM 请求，参数已规范化。'''

    branch: Branch
    arguments: dict[str, Any]


@dataclass(frozen=True)
class BatchDecision:
    '''保存整条已验证的决策，执行阶段不再解析模型参数。'''

    review: dict[str, Any]
    changes: list[ReviewChange]
    tasks: list[SegmentationTask]
    finish: bool
    finish_reason: str | None


def validate_decision(
    arguments: dict[str, Any],
    memory: SegmentationMemory,
    max_boxes: int,
) -> BatchDecision:
    '''按本次运行的类别索引验证整个决策，失败时不改变状态。'''

    require_exact_arguments(
        "advance_segmentation", arguments,
        {"review", "text_prompt", "text_category", "boxes", "finish", "finish_reason"},
    )
    changes = validate_review(arguments["review"], memory)
    tasks = []
    text, category = arguments["text_prompt"], arguments["text_category"]
    if (text is None) != (category is None):
        raise ValueError("text_prompt and text_category must both be null or both be non-null")
    if text is not None:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text_prompt must be null or a non-empty string")
        name = require_category(category, memory.class_index, "text_category")
        tasks.append(SegmentationTask("text", {"text_prompt": text.strip(), "text_category": name}))

    boxes = require_list(arguments["boxes"], "boxes")
    if len(boxes) > max_boxes:
        raise ValueError(f"At most {max_boxes} box tasks are allowed")
    for item in boxes:
        require_exact_arguments("box task", item, {"box", "category"})
        box = validate_box(item["box"], memory.width, memory.height)
        name = require_category(item["category"], memory.class_index, "boxes[].category")
        tasks.append(SegmentationTask("box", {"box": box, "category": name}))

    finish, reason = arguments["finish"], arguments["finish_reason"]
    if not isinstance(finish, bool):
        raise ValueError("finish must be a boolean")
    if finish:
        if tasks or reason != "complete":
            raise ValueError("Finishing requires no tasks and a valid finish_reason")
        updates = {change.mask_id: change for change in changes}
        accepted = False
        for key, candidate in memory.candidates.items():
            final = updates.get(key, candidate)
            if final.status == "pending":
                raise ValueError("Review all pending masks before finishing")
            if final.status == "accepted":
                require_category(final.category, memory.class_index, f"Accepted mask {key}")
                accepted = True
        if not accepted:
            raise ValueError("complete requires accepted masks")
    elif reason is not None or not (changes or tasks):
        raise ValueError("Continuing requires an action and a null finish_reason")
    return BatchDecision(arguments["review"], changes, tasks, finish, reason)
