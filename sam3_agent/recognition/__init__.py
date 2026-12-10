'''阶段 A 闭集类别识别模块的公共导出。'''

from .prompt import build_recognition_messages, load_recognition_system_prompt
from .runner import RecognitionResult, RecognizedCategory, run_category_recognition
from .schema import (
    DECLARE_CATEGORIES_TOOL_NAME,
    declare_categories_schema,
    declare_categories_tool_definition,
    validate_recognition_payload,
)

__all__ = [
    "DECLARE_CATEGORIES_TOOL_NAME",
    "RecognitionResult",
    "RecognizedCategory",
    "build_recognition_messages",
    "declare_categories_schema",
    "declare_categories_tool_definition",
    "load_recognition_system_prompt",
    "run_category_recognition",
    "validate_recognition_payload",
]
