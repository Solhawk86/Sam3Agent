'''批量推理失败分类与重试策略：网络错误最多重试 3 次，达到生成上限不重试。'''

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


DEFAULT_MAX_NETWORK_RETRIES = 3

GENERATION_LIMIT_MESSAGE = re.compile(
    r"Exceeded maximum number of allowed generation requests \(\d+\)"
)

GENERATION_LIMIT_REASONS = frozenset({"budget_exhausted", "generation_limit"})
NETWORK_TERMINATION_REASONS = frozenset({"llm_network_error", "llm_no_response"})


def classify_exception(exc: BaseException) -> str:
    '''将异常归类为 network、generation_limit 或 other，对齐 sam3 重试口径。'''

    from openai import APIConnectionError, APIStatusError

    if isinstance(exc, (APIConnectionError, ConnectionError, TimeoutError)):
        return "network"
    if isinstance(exc, APIStatusError) and (
        exc.status_code in (408, 429) or 500 <= exc.status_code < 600
    ):
        return "network"
    if isinstance(exc, ValueError) and GENERATION_LIMIT_MESSAGE.fullmatch(str(exc)):
        return "generation_limit"
    if isinstance(exc, RuntimeError) and "LLM returned no response" in str(exc):
        return "network"
    return "other"


def classify_run_result(
    status: str,
    termination_reason: str | None,
) -> str | None:
    '''根据单图返回状态与终止原因归类失败类型；成功或跳过返回 None。'''

    if status in {"success", "skipped"}:
        return None
    if termination_reason in GENERATION_LIMIT_REASONS:
        return "generation_limit"
    if termination_reason in NETWORK_TERMINATION_REASONS:
        return "network"
    return termination_reason or "other"


def should_retry_failure(failure_reason: str | None) -> bool:
    '''仅对网络错误允许重试；达到 20 次上限及其他非网络错误不重试。'''

    return failure_reason == "network"


def previously_reached_generation_limit(
    result_dir: Path,
    previous_entry: dict[str, Any] | None = None,
) -> bool:
    '''判断图片在历史运行中是否已达到生成次数上限，达到则跳过不再重试。'''

    if isinstance(previous_entry, dict):
        if previous_entry.get("success"):
            return False
        if previous_entry.get("failure_reason") == "generation_limit":
            return True
        if previous_entry.get("termination_reason") in GENERATION_LIMIT_REASONS:
            return True

    partial_pred = result_dir / "partial_pred.json"
    if partial_pred.is_file():
        try:
            payload = json.loads(partial_pred.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if (
            isinstance(payload, dict)
            and payload.get("termination_reason") in GENERATION_LIMIT_REASONS
        ):
            return True

    error_path = result_dir / "error.txt"
    if error_path.is_file():
        last_line = (
            error_path.read_text(encoding="utf-8", errors="replace")
            .rstrip()
            .rsplit("\n", 1)[-1]
        )
        if GENERATION_LIMIT_MESSAGE.fullmatch(last_line.removeprefix("ValueError: ")):
            return True
    return False
