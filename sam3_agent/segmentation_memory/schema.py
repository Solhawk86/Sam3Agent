'''分割决策与按需细看工具的严格 JSON schema。'''

from typing import Any, Sequence

from ..tools.single_image_tool_utils import PIXEL_BOX_SCHEMA


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    '''构造所有字段必填且禁止额外字段的对象定义。'''

    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def advance_schema(max_boxes: int) -> dict[str, Any]:
    '''按批次限制生成统一决策工具的参数定义。'''

    identifier = {
        "type": "string",
        "minLength": 1,
        "description": "A non-empty mask ID present in the current memory summary.",
    }
    reason = {
        "type": "string",
        "minLength": 1,
        "description": "A non-empty reason for the mask review decision.",
    }
    review_item = object_schema({"mask_id": identifier, "reason": reason})
    review_item["description"] = (
        "One mask review item containing a current mask ID and a non-empty reason."
    )
    identifiers = {
        "type": "array",
        "items": identifier,
        "minItems": 1,
        "description": "A non-empty array of mask IDs.",
    }
    replacement = object_schema(
        {
            "old_mask_ids": identifiers,
            "new_mask_ids": identifiers,
            "reason": reason,
        }
    )
    replacement["description"] = (
        "Replace one or more accepted masks with one or more current masks; both "
        "ID arrays and the reason must be non-empty."
    )
    review = object_schema(
        {
            "accept": {
                "type": "array",
                "items": review_item,
                "description": "Masks to mark as accepted; may be empty.",
            },
            "reject": {
                "type": "array",
                "items": review_item,
                "description": "Masks to mark as rejected; may be empty.",
            },
            "replace": {
                "type": "array",
                "items": replacement,
                "description": "Accepted-mask replacement operations; may be empty.",
            },
        }
    )
    review["description"] = (
        "Status updates for masks visible in the current memory summary. A mask ID "
        "must not appear in conflicting or repeated review operations."
    )
    return object_schema(
        {
            "review": review,
            "text_prompt": {
                "type": ["string", "null"],
                "minLength": 1,
                "description": (
                    "One non-empty text phrase for segmentation, or null when no "
                    "text task is requested."
                ),
            },
            "boxes": {
                "type": "array",
                "maxItems": max_boxes,
                "items": object_schema({"box": PIXEL_BOX_SCHEMA}),
                "description": (
                    f"Zero to {max_boxes} instance boxes in original-image pixel "
                    "coordinates; each item must contain exactly one box."
                ),
            },
            "finish": {
                "type": "boolean",
                "description": "Whether to terminate the agent after this decision.",
            },
            "finish_reason": {
                "type": ["string", "null"],
                "enum": ["complete", "no_target", None],
                "description": (
                    "Termination reason: complete or no_target when finish is true; "
                    "null when finish is false."
                ),
            },
        }
    )


def advance_schema_closed_set(
    max_boxes: int,
    names: Sequence[str],
) -> dict[str, Any]:
    '''生成闭集语义分割模式的决策参数 schema，强制类别枚举并移除 no_target。'''

    canonical_names = list(names)
    if not canonical_names:
        raise ValueError("Closed-set schema requires a non-empty category list")
    category_enum = {
        "type": "string",
        "enum": canonical_names,
        "description": "One canonical category name from the closed-set vocabulary.",
    }
    identifier = {
        "type": "string",
        "minLength": 1,
        "description": "A non-empty mask ID present in the current memory summary.",
    }
    reason = {
        "type": "string",
        "minLength": 1,
        "description": "A non-empty reason for the mask review decision.",
    }
    accept_item = object_schema(
        {"mask_id": identifier, "category": category_enum, "reason": reason}
    )
    accept_item["description"] = (
        "One accepted mask with its canonical closed-set category and a non-empty reason."
    )
    reject_item = object_schema({"mask_id": identifier, "reason": reason})
    reject_item["description"] = (
        "One rejected mask containing a current mask ID and a non-empty reason."
    )
    identifiers = {
        "type": "array",
        "items": identifier,
        "minItems": 1,
        "description": "A non-empty array of mask IDs.",
    }
    replacement = object_schema(
        {
            "old_mask_ids": identifiers,
            "new_mask_ids": identifiers,
            "category": category_enum,
            "reason": reason,
        }
    )
    replacement["description"] = (
        "Replace one or more accepted masks with one or more current masks, assigning "
        "the canonical closed-set category to all new_mask_ids."
    )
    review = object_schema(
        {
            "accept": {
                "type": "array",
                "items": accept_item,
                "description": "Masks to mark as accepted with their canonical category; may be empty.",
            },
            "reject": {
                "type": "array",
                "items": reject_item,
                "description": "Masks to mark as rejected; may be empty.",
            },
            "replace": {
                "type": "array",
                "items": replacement,
                "description": "Accepted-mask replacement operations with canonical category; may be empty.",
            },
        }
    )
    review["description"] = (
        "Status updates for masks visible in the current memory summary. A mask ID "
        "must not appear in conflicting or repeated review operations."
    )
    return object_schema(
        {
            "review": review,
            "text_prompt": {
                "type": ["string", "null"],
                "minLength": 1,
                "description": (
                    "One non-empty free-form SAM3 text phrase, or null when no text "
                    "task is requested. Must be null iff text_category is null."
                ),
            },
            "text_category": {
                "type": ["string", "null"],
                "enum": [*canonical_names, None],
                "description": (
                    "Canonical closed-set category intended for text_prompt, or null "
                    "when text_prompt is null."
                ),
            },
            "boxes": {
                "type": "array",
                "maxItems": max_boxes,
                "items": object_schema(
                    {"box": PIXEL_BOX_SCHEMA, "category": category_enum}
                ),
                "description": (
                    f"Zero to {max_boxes} instance boxes in original-image pixel "
                    "coordinates, each paired with its canonical closed-set category."
                ),
            },
            "finish": {
                "type": "boolean",
                "description": "Whether to terminate the agent after this decision.",
            },
            "finish_reason": {
                "type": ["string", "null"],
                "enum": ["complete", None],
                "description": (
                    "Termination reason: complete when finish is true; null when finish is false."
                ),
            },
        }
    )


def inspect_schema() -> dict[str, Any]:
    '''定义按需细看一至四个已呈现候选的参数。'''

    return object_schema(
        {
            "mask_ids": {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "items": {"type": "string", "minLength": 1},
                "description": (
                    "One to four unique mask IDs present in the current memory "
                    "summary. Only these masks receive close-ups, in this order."
                ),
            },
        }
    )
