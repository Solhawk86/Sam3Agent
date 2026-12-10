'''批量记忆 Agent 的唯一工具注册入口。'''

from typing import Sequence

from .advance_segmentation import AdvanceSegmentationTool
from .inspect_masks import InspectMasksTool
from .protocol import SingleImageSegmentationBackend, ToolRegistry


def build_agent_tool_registry(
    segmentation_tool: SingleImageSegmentationBackend,
    max_box_tasks_per_round: int = 4,
    *,
    mode: str = "exact_prompt",
    vocabulary_names: Sequence[str] = (),
) -> ToolRegistry:
    '''注册批量决策和按需细看工具，按模式绑定精确查询或闭集 schema。'''

    return ToolRegistry(
        [
            AdvanceSegmentationTool(
                segmentation_tool,
                max_box_tasks_per_round,
                mode=mode,
                vocabulary_names=vocabulary_names,
            ),
            InspectMasksTool(),
        ]
    )
