'''阶段 A 类别识别工具 `declare_categories` 的严格 JSON schema 与校验。'''

from __future__ import annotations

from typing import Any, Sequence

from ..tools.protocol import require_exact_arguments
from ..vocabulary.mas3k import ClosedSetVocabulary


DECLARE_CATEGORIES_TOOL_NAME = "declare_categories"


def _object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    '''构造全部字段必填且禁止额外字段的严格对象 schema。'''

    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def declare_categories_schema(names: Sequence[str]) -> dict[str, Any]:
    '''根据闭集词典生成 declare_categories 工具的参数 schema。'''

    canonical_names = list(names)
    if not canonical_names:
        raise ValueError("Category names must not be empty")
    category_item = _object_schema(
        {
            "category": {
                "type": "string",
                "enum": canonical_names,
                "description": "One canonical category name from the closed-set vocabulary.",
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Recognition confidence in [0, 1].",
            },
            "evidence": {
                "type": "string",
                "minLength": 1,
                "description": "Concise visual evidence observed in the image.",
            },
            "attributes": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "description": "Short observable visual attributes of this category in the image.",
            },
            "sam3_phrases": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {"type": "string", "minLength": 1},
                "description": (
                    "One to three suggested SAM3 segmentation phrases ordered by priority; "
                    "common English aliases outside the vocabulary names are allowed."
                ),
            },
        }
    )
    return _object_schema(
        {
            "caption": {
                "type": "string",
                "minLength": 1,
                "description": "One-sentence description of the underwater scene.",
            },
            "categories": {
                "type": "array",
                "minItems": 1,
                "items": category_item,
                "description": (
                    "At least one unique canonical category present as a salient target in the image."
                ),
            },
        }
    )


def declare_categories_tool_definition(names: Sequence[str]) -> dict[str, Any]:
    '''构造 OpenAI 兼容的 declare_categories 原生函数工具定义。'''

    return {
        "type": "function",
        "function": {
            "name": DECLARE_CATEGORIES_TOOL_NAME,
            "description": (
                "Declare the closed-set target categories present in the image, "
                "along with scene caption, visual evidence, attributes, and suggested SAM3 phrases."
            ),
            "parameters": declare_categories_schema(names),
            "strict": True,
        },
    }


def validate_recognition_payload(
    arguments: Any,
    vocabulary: ClosedSetVocabulary,
) -> dict[str, Any]:
    '''校验并规范化阶段 A 工具返回参数，拒绝非法类别、重复类别或空列表。'''

    require_exact_arguments(
        DECLARE_CATEGORIES_TOOL_NAME,
        arguments,
        {"caption", "categories"},
    )
    caption = arguments["caption"]
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("caption must be a non-empty string")
    raw_categories = arguments["categories"]
    if not isinstance(raw_categories, list) or not raw_categories:
        raise ValueError("categories must be a non-empty array")

    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for index, item in enumerate(raw_categories):
        require_exact_arguments(
            f"categories[{index}]",
            item,
            {"category", "confidence", "evidence", "attributes", "sam3_phrases"},
        )
        canonical = vocabulary.normalize_category(item["category"])
        if canonical is None:
            raise ValueError(
                f"Unknown category {item['category']!r}; must belong to {vocabulary.name} vocabulary"
            )
        if canonical in seen:
            raise ValueError(f"Duplicate category {canonical!r} in categories")
        seen.add(canonical)

        confidence = item["confidence"]
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not (0.0 <= float(confidence) <= 1.0)
        ):
            raise ValueError(f"Invalid confidence for {canonical!r}: must be a number in [0, 1]")

        evidence = item["evidence"]
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError(f"evidence for {canonical!r} must be a non-empty string")

        attributes = item["attributes"]
        if not isinstance(attributes, list) or any(
            not isinstance(attr, str) or not attr.strip() for attr in attributes
        ):
            raise ValueError(f"attributes for {canonical!r} must be an array of non-empty strings")

        phrases = item["sam3_phrases"]
        if (
            not isinstance(phrases, list)
            or not (1 <= len(phrases) <= 3)
            or any(not isinstance(phrase, str) or not phrase.strip() for phrase in phrases)
        ):
            raise ValueError(
                f"sam3_phrases for {canonical!r} must contain 1 to 3 non-empty strings"
            )

        validated.append(
            {
                "category": canonical,
                "class_id": vocabulary.class_index[canonical],
                "confidence": float(confidence),
                "evidence": evidence.strip(),
                "attributes": [attr.strip() for attr in attributes],
                "sam3_phrases": [phrase.strip() for phrase in phrases],
            }
        )

    return {
        "caption": caption.strip(),
        "categories": validated,
    }
