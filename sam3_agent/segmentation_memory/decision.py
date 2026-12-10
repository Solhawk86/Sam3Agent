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
    *,
    closed_set: bool = False,
    valid_categories: set[str] | None = None,
) -> BatchDecision:
    '''验证所有字段及审核后的结束条件，失败时不执行任何操作。'''

    expected_keys = {
        "review",
        "text_prompt",
        "boxes",
        "finish",
        "finish_reason",
    }
    if closed_set:
        if not valid_categories:
            raise ValueError(
                "Closed-set decision validation requires a non-empty valid_categories set"
            )
        expected_keys.add("text_category")
    require_exact_arguments("advance_segmentation", arguments, expected_keys)
    changes = validate_review(
        arguments["review"],
        memory,
        closed_set=closed_set,
        valid_categories=valid_categories,
    )
    tasks = []
    text = arguments["text_prompt"]
    if closed_set:
        text_category = arguments["text_category"]
        if (text is None) != (text_category is None):
            raise ValueError(
                "text_prompt and text_category must both be null or both be non-null"
            )
        if text is not None:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("text_prompt must be null or a non-empty string")
            canonical_text_category = require_category(
                text_category, valid_categories or set(), "text_category"
            )
            tasks.append(
                SegmentationTask(
                    "text",
                    {
                        "text_prompt": text.strip(),
                        "text_category": canonical_text_category,
                    },
                )
            )
    elif text is not None:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text_prompt must be null or a non-empty string")
        tasks.append(SegmentationTask("text", {"text_prompt": text.strip()}))

    boxes = require_list(arguments["boxes"], "boxes")
    if len(boxes) > max_boxes:
        raise ValueError(f"At most {max_boxes} box tasks are allowed")
    for item in boxes:
        if closed_set:
            require_exact_arguments("box task", item, {"box", "category"})
            box = validate_box(item["box"], memory.width, memory.height)
            box_category = require_category(
                item["category"], valid_categories or set(), "boxes[].category"
            )
            tasks.append(
                SegmentationTask("box", {"box": box, "category": box_category})
            )
        else:
            require_exact_arguments("box task", item, {"box"})
            box = validate_box(item["box"], memory.width, memory.height)
            tasks.append(SegmentationTask("box", {"box": box}))

    finish, reason = arguments["finish"], arguments["finish_reason"]
    if not isinstance(finish, bool):
        raise ValueError("finish must be a boolean")
    if finish:
        allowed_reasons = ("complete",) if closed_set else ("complete", "no_target")
        if tasks or reason not in allowed_reasons:
            raise ValueError(
                "Finishing requires no tasks and a valid finish_reason"
            )
        updated_status = {change.mask_id: change.status for change in changes}
        updated_category = {
            change.mask_id: change.category
            for change in changes
            if change.category is not None
        }
        statuses = [
            updated_status.get(key, item.status) for key, item in memory.candidates.items()
        ]
        if "pending" in statuses:
            raise ValueError("Review all pending masks before finishing")
        if (reason == "complete") != ("accepted" in statuses):
            raise ValueError(
                "complete requires accepted masks; no_target requires none"
            )
        if closed_set:
            for key, item in memory.candidates.items():
                final_status = updated_status.get(key, item.status)
                if final_status == "accepted":
                    final_category = updated_category.get(key, item.category)
                    if final_category not in (valid_categories or set()):
                        raise ValueError(
                            f"Accepted mask {key} must have a valid closed-set category before finishing"
                        )
    elif reason is not None or not (changes or tasks):
        raise ValueError("Continuing requires an action and a null finish_reason")
    return BatchDecision(
        arguments["review"], changes, tasks, finish, reason
    )
