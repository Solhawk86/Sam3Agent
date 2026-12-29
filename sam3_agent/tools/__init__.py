'''按需导出工具，协议和 Agent 逻辑可独立于实际分割后端导入。'''

from importlib import import_module
from typing import Any

from .protocol import (
    AgentTool,
    SegmentationResult,
    SegmentationTool,
    SingleImageSegmentationBackend,
    ToolContext,
    ToolRegistry,
    ToolResult,
)


_TOOL_MODULES = {
    "AdvanceSegmentationTool": "advance_segmentation",
    "InspectMasksTool": "inspect_masks",
    "RefineInstanceWithBackgroundPointsTool": "refine_instance_with_background_points",
    "Sam3Tool": "single_image_backend",
    "SegmentInstanceWithBoxTool": "segment_instance_with_box",
    "SegmentInstanceWithForegroundPointsTool": "segment_instance_with_foreground_points",
    "SegmentInstanceWithPointsAndBoxTool": "segment_instance_with_points_and_box",
    "SegmentPhraseTool": "segment_phrase",
    "SegmentPhraseWithVisualExamplesTool": "segment_phrase_with_visual_examples",
    "SegmentVisualExamplesTool": "segment_visual_examples",
    "build_agent_tool_registry": "registration",
}

__all__ = [
    "AgentTool",
    "SegmentationResult",
    "SegmentationTool",
    "SingleImageSegmentationBackend",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    *_TOOL_MODULES,
]


def __getattr__(name: str) -> Any:
    '''首次访问公开工具时加载对应模块并缓存导出。'''

    if name not in _TOOL_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{_TOOL_MODULES[name]}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
