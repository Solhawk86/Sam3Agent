'''从持久状态重建模型上下文，保留完整工具调用配对。'''

import json
import re
from dataclasses import asdict
from typing import Any

from .models import Attempt, SegmentationMemory
from .rendering import CLOSEUPS_PER_PAGE

_PATH_TOKEN_PATTERN = re.compile(
    r"(?:[A-Za-z]:)?(?:(?:\.{1,2}[\\/])|[\\/])[^\s'\",;:}\]]+"
    r"|(?<![A-Za-z0-9_])(?:[A-Za-z0-9_.-]+[\\/]){2,}[^\s'\",;:}\]]+"
)

_PUBLIC_ATTEMPT_FIELDS = (
    "attempt_id",
    "round_number",
    "branch",
    "arguments",
    "status",
    "mask_ids",
    "reused_attempt_id",
    "error",
    "elapsed_sec",
)


def _sanitize_error_message(error: str) -> str:
    '''移除错误文本中的本地文件路径，避免向模型泄露文件名或目录。'''

    if not error:
        return ""
    return _PATH_TOKEN_PATTERN.sub("<path>", str(error))


def public_attempt(attempt: Attempt | dict[str, Any]) -> dict[str, Any]:
    '''生成模型可见的调用记录视图，剥离本地路径并清理错误文本。'''

    raw = asdict(attempt) if isinstance(attempt, Attempt) else dict(attempt)
    result = {key: raw.get(key) for key in _PUBLIC_ATTEMPT_FIELDS}
    result["error"] = _sanitize_error_message(result.get("error") or "")
    return result


def _public_event(event: dict[str, Any]) -> dict[str, Any]:
    '''清理历史事件中的调用记录，避免嵌套的本地路径进入上下文。'''

    if "attempt" not in event:
        return event
    cleaned = dict(event)
    cleaned["attempt"] = public_attempt(event["attempt"])
    return cleaned


def memory_summary(memory: SegmentationMemory, remaining: int) -> dict[str, Any]:
    '''汇总全部有效候选、待审核项及最近的重要历史。'''

    current_attempts = [
        item
        for item in memory.attempts.values()
        if item.round_number == memory.round_number
    ]
    related_ids = {mask_id for item in current_attempts for mask_id in item.mask_ids}
    shown = [
        item
        for item in memory.candidates.values()
        if item.status in {"accepted", "pending"}
        or item.mask_id in memory.visible_ids
        or item.mask_id in related_ids
    ]
    recent = memory.notable_events[-5:]
    historical_ids = set()
    for event in recent:
        review = event.get("review", {})
        historical_ids.update(item["mask_id"] for item in review.get("reject", []))
        for item in review.get("replace", []):
            historical_ids.update(item["old_mask_ids"] + item["new_mask_ids"])
    memory.presented_ids = sorted({item.mask_id for item in shown} | historical_ids)
    attempts = {item.attempt_id: memory.attempts[item.attempt_id] for item in shown}
    summary: dict[str, Any] = {
        "image_width": memory.width,
        "image_height": memory.height,
        "box_coordinates": "original image pixels [x1,y1,x2,y2]",
    }
    if memory.mode == "closed_set_semantic":
        tried_by_category: dict[str, list[str]] = {}
        for item in memory.attempts.values():
            if item.branch != "text":
                continue
            category = str(item.arguments.get("text_category") or "unknown")
            prompt = item.arguments["text_prompt"]
            bucket = tried_by_category.setdefault(category, [])
            if prompt not in bucket:
                bucket.append(prompt)
        summary["recognized_categories"] = memory.recognized_categories
        tried_prompts: Any = {
            key: sorted(values) for key, values in sorted(tried_by_category.items())
        }
    else:
        summary["query"] = memory.query
        tried_prompts = sorted(
            {
                item.arguments["text_prompt"]
                for item in memory.attempts.values()
                if item.branch == "text"
            }
        )
    summary.update(
        {
            "candidates": [item.describe() for item in shown],
            "sources": {
                key: {"branch": item.branch, "arguments": item.arguments}
                for key, item in attempts.items()
            },
            "visible_mask_ids": memory.visible_ids,
            "inspection_mask_ids": memory.inspection_ids,
            "tried_text_prompts": tried_prompts,
            "recent_events": [_public_event(event) for event in recent],
            "batch_attempts": [public_attempt(item) for item in current_attempts],
            "remaining_llm_requests": remaining,
        }
    )
    return summary


def build_messages(
    system_prompt: str,
    memory: SegmentationMemory,
    remaining: int,
    latest_pair: list[dict[str, Any]],
    board_paths: list[str] | None,
) -> list[dict[str, Any]]:
    '''保留原图、摘要、最近调用配对、概览及按需请求的局部图。'''

    summary = memory_summary(memory, remaining)
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": memory.image_path},
                {"type": "text", "text": json.dumps(summary, ensure_ascii=False)},
            ],
        },
        *latest_pair,
    ]
    if board_paths:
        content = [
            {
                "type": "text",
                "text": (
                    "Current overview of accepted/pending masks. Any following "
                    "close-up page contains only masks requested with inspect_masks, "
                    "listed in inspection_mask_ids. All views show this same image "
                    "and use stable IDs. Review the original and overview directly; "
                    "request inspect_masks only when more detail is needed, and use "
                    "any supplied close-ups before requesting them again. "
                    "Use original image pixels for boxes."
                ),
            },
            {"type": "image", "image": board_paths[0]},
        ]
        for index, path in enumerate(board_paths[1:]):
            start = index * CLOSEUPS_PER_PAGE
            ids = memory.inspection_ids[start:start + CLOSEUPS_PER_PAGE]
            content.extend([
                {
                    "type": "text",
                    "text": (
                        f"Close-ups Page {index + 1}/{len(board_paths) - 1}: "
                        f"{', '.join(ids)}. Read left-to-right, top-to-bottom."
                    ),
                },
                {"type": "image", "image": path},
            ])
        messages.append({"role": "user", "content": content})
    return messages
