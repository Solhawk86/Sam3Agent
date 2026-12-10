'''批量审核、分割和结束的 Agent 工具。'''

import time
from typing import Sequence

from ..segmentation_memory.decision import validate_decision
from ..segmentation_memory.execution import execute_tasks
from ..segmentation_memory.messages import public_attempt
from ..segmentation_memory.rendering import render_overview
from ..segmentation_memory.review import apply_review
from ..segmentation_memory.schema import advance_schema, advance_schema_closed_set
from .protocol import (
    BaseAgentTool,
    SingleImageSegmentationBackend,
    ToolContext,
    ToolResult,
)


class AdvanceSegmentationTool(BaseAgentTool):
    '''一次提交旧候选审核和下一批 SAM 任务，不在工具内部调用 LLM。'''

    name = "advance_segmentation"
    description = (
        "Review already visible masks, then optionally segment one text prompt and "
        "multiple pixel boxes, or finish. Results include an overview of "
        "accepted/pending masks. Review masks from the original and overview; "
        "call inspect_masks separately only when close-up detail is needed."
    )

    def __init__(
        self,
        backend: SingleImageSegmentationBackend,
        max_boxes: int = 4,
        *,
        mode: str = "exact_prompt",
        vocabulary_names: Sequence[str] = (),
    ):
        '''注入持久化 SAM 后端、定位框上限以及闭集模式参数。'''

        self.backend = backend
        self.max_boxes = max_boxes
        self.mode = mode
        self.closed_set = mode == "closed_set_semantic"
        self.valid_categories = set(vocabulary_names)
        if self.closed_set:
            self.parameters_schema = advance_schema_closed_set(
                max_boxes, vocabulary_names
            )
        else:
            self.parameters_schema = advance_schema(max_boxes)

    def execute(self, context: ToolContext, arguments: dict) -> ToolResult:
        '''先验证整条决策，再更新审核、执行任务并生成统一反馈。'''

        session = context.memory_session
        if session is None:
            raise RuntimeError("advance_segmentation requires a memory session")
        memory = session.memory
        try:
            decision = validate_decision(
                arguments,
                memory,
                self.max_boxes,
                closed_set=self.closed_set,
                valid_categories=self.valid_categories,
            )
        except ValueError as error:
            return ToolResult(
                {"status": "invalid_decision", "message": str(error)}, success=False
            )
        apply_review(memory, decision.changes, decision.review)
        if decision.changes:
            session.save_event("review_applied", {"review": decision.review})

        attempts = []
        if decision.finish:
            memory.status = "success"
            memory.termination_reason = decision.finish_reason
        else:
            batch = execute_tasks(decision.tasks, self.backend, context, session)
            attempts = [public_attempt(memory.attempts[key]) for key in batch.attempt_ids]
            if batch.fatal_error:
                memory.status = "partial"
                memory.termination_reason = "backend_error"

        start = time.perf_counter()
        overview = render_overview(memory)
        prefix = f"round_{memory.round_number:03d}"
        overview_path = session.rounds_dir / f"{prefix}_overview.png"
        overview.save(overview_path)
        image_paths = [str(overview_path)]
        memory.inspection_ids = []
        memory.visible_ids = [
            item.mask_id for item in memory.candidates.values()
            if item.status in {"accepted", "pending"}
        ]
        memory.statistics.render_seconds += time.perf_counter() - start
        session.save_event(
            "batch_completed",
            {
                "attempt_ids": [item["attempt_id"] for item in attempts],
                "status": memory.status,
            },
        )
        return ToolResult(
            content={
                "status": memory.status,
                "attempts": attempts,
                "visible_mask_ids": memory.visible_ids,
                "inspection_mask_ids": memory.inspection_ids,
                "termination_reason": memory.termination_reason,
            },
            image_path=str(overview_path),
            terminal=memory.status != "running",
            success=memory.status != "partial",
            image_paths=image_paths,
        )
