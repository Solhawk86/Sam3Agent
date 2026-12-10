'''按模型指定的稳定编号返回局部图，不触发分割或额外模型请求。'''

import time

from ..segmentation_memory.rendering import render_closeup_pages, render_overview
from ..segmentation_memory.review import require_list
from ..segmentation_memory.schema import inspect_schema
from .protocol import BaseAgentTool, ToolContext, ToolResult, require_exact_arguments


class InspectMasksTool(BaseAgentTool):
    '''仅细看一至四个已呈现的候选，保留其审核状态与稳定编号。'''

    name = "inspect_masks"
    description = (
        "Inspect one to four selected masks when the original image and overview "
        "do not resolve boundary, occlusion, overlap, or candidate differences. "
        "Returns an overview and a labeled close-up page for only these masks "
        "on the next turn. Does not segment, accept, reject, or replace masks. "
        "Inspection is optional for masks already visible in the overview."
    )
    parameters_schema = inspect_schema()
    requires_masks = True
    requires_memory = True

    def execute(self, context: ToolContext, arguments: dict) -> ToolResult:
        '''完整校验编号后生成局部证据，并记录本轮可见候选和检查事件。'''

        session = context.memory_session
        if session is None:
            raise RuntimeError("inspect_masks requires a memory session")
        memory = session.memory
        try:
            require_exact_arguments(self.name, arguments, {"mask_ids"})
            mask_ids = require_list(arguments["mask_ids"], "mask_ids")
            if not 1 <= len(mask_ids) <= 4:
                raise ValueError("Inspection requires one to four mask IDs")
            if any(
                not isinstance(key, str)
                or key not in memory.candidates
                or key not in memory.presented_ids
                for key in mask_ids
            ):
                raise ValueError(
                    "Inspection requires existing IDs present in the current memory summary"
                )
            if len(set(mask_ids)) != len(mask_ids):
                raise ValueError("Inspection IDs must be unique")
        except ValueError as error:
            return ToolResult(
                {"status": "invalid_decision", "message": str(error)}, success=False
            )

        start = time.perf_counter()
        overview = render_overview(memory)
        pages = render_closeup_pages(memory, mask_ids)
        prefix = f"round_{memory.round_number:03d}"
        overview_path = session.rounds_dir / f"{prefix}_overview.png"
        overview.save(overview_path)
        image_paths = [str(overview_path)]
        for index, page in enumerate(pages, 1):
            path = session.rounds_dir / f"{prefix}_closeups_{index:03d}.png"
            page.save(path)
            image_paths.append(str(path))
        memory.statistics.render_seconds += time.perf_counter() - start
        session.save_event(
            "masks_inspected",
            {"mask_ids": list(mask_ids), "image_paths": image_paths},
        )
        return ToolResult(
            content={
                "status": memory.status,
                "visible_mask_ids": memory.visible_ids,
                "inspection_mask_ids": memory.inspection_ids,
            },
            image_path=str(overview_path),
            image_paths=image_paths,
        )
