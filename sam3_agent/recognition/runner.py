'''阶段 A 闭集类别识别执行器，支持校验失败重试并落盘 recognition.json。'''

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from ..llm_client import LLMResponse
from ..segmentation_memory.storage import write_json_atomic
from ..vocabulary.mas3k import ClosedSetVocabulary
from .prompt import build_recognition_messages
from .schema import (
    DECLARE_CATEGORIES_TOOL_NAME,
    declare_categories_tool_definition,
    validate_recognition_payload,
)


@dataclass(frozen=True)
class RecognizedCategory:
    '''单个被识别出的闭集类别及其置信度、依据与建议分割短语。'''

    category: str
    class_id: int
    confidence: float
    evidence: str
    attributes: tuple[str, ...]
    sam3_phrases: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        '''序列化为可 JSON 落盘的字典。'''

        return {
            "category": self.category,
            "class_id": self.class_id,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "attributes": list(self.attributes),
            "sam3_phrases": list(self.sam3_phrases),
        }


@dataclass(frozen=True)
class RecognitionResult:
    '''阶段 A 完整识别结果，同时支持导出 Earth2Ocean 兼容 JSON 格式。'''

    caption: str
    categories: tuple[RecognizedCategory, ...]
    raw_categories: tuple[RecognizedCategory, ...]
    requests_used: int
    elapsed_sec: float

    def to_earth2ocean_dict(self) -> dict[str, Any]:
        '''导出与 Earth2Ocean MLLM 推理文件字段一致的兼容格式。'''

        return {
            "Captioning": self.caption,
            "Objects": [item.category for item in self.categories],
            "Attributes": {
                item.category: list(item.attributes) for item in self.categories
            },
        }

    def to_summary_dict(self) -> dict[str, Any]:
        '''导出供阶段 B 与 pred.json 使用的精简摘要。'''

        return {
            "caption": self.caption,
            "categories": [item.to_dict() for item in self.categories],
            "requests_used": self.requests_used,
            "elapsed_sec": self.elapsed_sec,
        }

    def to_dict(self) -> dict[str, Any]:
        '''导出写入 recognition.json 的完整结构，包含 Earth2Ocean 兼容视图。'''

        return {
            "caption": self.caption,
            "categories": [item.to_dict() for item in self.categories],
            "raw_categories": [item.to_dict() for item in self.raw_categories],
            "requests_used": self.requests_used,
            "elapsed_sec": self.elapsed_sec,
            "earth2ocean": self.to_earth2ocean_dict(),
        }


def _filter_by_confidence(
    categories: list[RecognizedCategory],
    min_confidence: float,
) -> tuple[RecognizedCategory, ...]:
    '''按置信度阈值筛选候选类别；若全部低于阈值则保留置信度最高的一项。'''

    ordered = sorted(categories, key=lambda item: (-item.confidence, item.class_id))
    kept = [item for item in ordered if item.confidence >= min_confidence]
    if not kept:
        kept = ordered[:1]
    return tuple(kept)


def run_category_recognition(
    image_path: str,
    request: Callable[..., Any],
    vocabulary: ClosedSetVocabulary,
    *,
    max_retries: int = 2,
    min_confidence: float = 0.3,
    run_dir: str | Path | None = None,
    verbose: bool = False,
) -> RecognitionResult:
    '''执行阶段 A 闭集类别识别，校验失败时把错误回传给模型并重试。'''

    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be an integer >= 0")

    start = time.perf_counter()
    messages = build_recognition_messages(image_path, vocabulary)
    tool_definition = declare_categories_tool_definition(vocabulary.names)
    max_attempts = 1 + max_retries
    last_error = "No valid recognition response received"

    for attempt in range(1, max_attempts + 1):
        if verbose:
            print(
                f"Recognition attempt {attempt}/{max_attempts}: {Path(image_path).name}"
            )
        response = request(
            messages,
            tools=[tool_definition],
            tool_choice="required",
            parallel_tool_calls=False,
        )
        if not isinstance(response, LLMResponse) or len(response.tool_calls) != 1:
            last_error = (
                "Expected exactly one tool call to declare_categories"
                if response is not None
                else "LLM returned no response during category recognition"
            )
            messages = [
                *messages,
                {
                    "role": "user",
                    "content": f"Invalid response ({last_error}). Call `declare_categories` once with valid arguments.",
                },
            ]
            continue

        call = response.tool_calls[0]
        error_message: str | None = None
        parsed: dict[str, Any] | None = None
        if call.name != DECLARE_CATEGORIES_TOOL_NAME:
            error_message = (
                f"Unknown tool {call.name!r}; must call {DECLARE_CATEGORIES_TOOL_NAME!r}"
            )
        else:
            try:
                raw_arguments = json.loads(call.arguments)
            except (json.JSONDecodeError, TypeError) as error:
                error_message = f"Invalid JSON arguments: {error}"
            else:
                try:
                    parsed = validate_recognition_payload(raw_arguments, vocabulary)
                except ValueError as error:
                    error_message = str(error)

        if error_message is not None or parsed is None:
            last_error = error_message or "Invalid recognition arguments"
            messages = [
                *messages,
                response.as_assistant_message(),
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(
                        {"status": "invalid_recognition", "message": last_error},
                        ensure_ascii=False,
                    ),
                },
            ]
            continue

        raw_entries = [
            RecognizedCategory(
                category=item["category"],
                class_id=item["class_id"],
                confidence=item["confidence"],
                evidence=item["evidence"],
                attributes=tuple(item["attributes"]),
                sam3_phrases=tuple(item["sam3_phrases"]),
            )
            for item in parsed["categories"]
        ]
        filtered_entries = _filter_by_confidence(raw_entries, min_confidence)
        result = RecognitionResult(
            caption=parsed["caption"],
            categories=filtered_entries,
            raw_categories=tuple(raw_entries),
            requests_used=attempt,
            elapsed_sec=time.perf_counter() - start,
        )
        if run_dir is not None:
            write_json_atomic(Path(run_dir) / "recognition.json", result.to_dict())
        return result

    raise RuntimeError(
        f"Category recognition failed after {max_attempts} attempts: {last_error}"
    )
