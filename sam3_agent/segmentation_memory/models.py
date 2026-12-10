'''单图候选状态与调用记录，不保存 GPU 对象。'''

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pycocotools.mask as mask_utils


MaskStatus = Literal["pending", "accepted", "rejected", "superseded"]
Branch = Literal["text", "box"]


@dataclass
class Candidate:
    '''保存稳定编号、原始 RLE 与当前审核结论。'''

    mask_id: str
    attempt_id: str
    branch: Branch
    rle: str
    box: list[float]
    score: float
    area: int
    status: MaskStatus = "pending"
    reason: str = ""
    proposed_category: str | None = None
    category: str | None = None

    def describe(self) -> dict[str, Any]:
        '''返回可提供给模型的摘要，排除大体积 RLE。'''

        data = asdict(self)
        del data["rle"]
        data["box_normalized_xywh"] = data.pop("box")
        return data


@dataclass
class Attempt:
    '''记录一次执行或复用，执行错误不会进入成功请求索引。'''

    attempt_id: str
    round_number: int
    branch: Branch
    arguments: dict[str, Any]
    status: str = "running"
    mask_ids: list[str] = field(default_factory=list)
    output_json: str = ""
    reused_attempt_id: str | None = None
    error: str = ""
    elapsed_sec: float = 0.0


@dataclass
class RunStatistics:
    '''分别统计请求、分割、可视化和存储的实际开销。'''

    llm_requests: int = 0
    llm_seconds: float = 0.0
    text_calls: int = 0
    text_seconds: float = 0.0
    box_calls: int = 0
    box_seconds: float = 0.0
    cache_hits: int = 0
    render_seconds: float = 0.0
    storage_seconds: float = 0.0
    startup_seconds: float = 0.0
    total_seconds: float = 0.0


@dataclass
class SegmentationMemory:
    '''维护单次运行的真实状态，聊天摘要不承担状态存储职责。'''

    image_path: str
    query: str
    width: int
    height: int
    run_id: str
    candidates: dict[str, Candidate] = field(default_factory=dict)
    attempts: dict[str, Attempt] = field(default_factory=dict)
    request_index: dict[str, str] = field(default_factory=dict)
    review_history: list[dict[str, Any]] = field(default_factory=list)
    notable_events: list[dict[str, Any]] = field(default_factory=list)
    visible_ids: list[str] = field(default_factory=list)
    inspection_ids: list[str] = field(default_factory=list)
    presented_ids: list[str] = field(default_factory=list)
    statistics: RunStatistics = field(default_factory=RunStatistics)
    round_number: int = 0
    status: str = "running"
    termination_reason: str | None = None
    mode: str = "exact_prompt"
    recognized_categories: list[dict[str, Any]] = field(default_factory=list)
    class_index: dict[str, int] = field(default_factory=dict)

    def start_attempt(self, branch: Branch, arguments: dict[str, Any]) -> Attempt:
        '''在单图内分配稳定调用编号。'''

        attempt = Attempt(
            f"t{len(self.attempts) + 1}", self.round_number, branch, arguments
        )
        self.attempts[attempt.attempt_id] = attempt
        return attempt

    @staticmethod
    def request_key(branch: Branch, arguments: dict[str, Any]) -> str:
        '''用完整规范化参数索引请求，剥离类别字段以便同短语/同框复用 SAM 结果。'''

        sam_arguments = {
            key: value
            for key, value in arguments.items()
            if key not in {"category", "text_category"}
        }
        return json.dumps([branch, sam_arguments], sort_keys=True, allow_nan=False)

    def add_candidates(
        self,
        attempt: Attempt,
        outputs: dict[str, Any],
        proposed_category: str | None = None,
    ) -> None:
        '''先验证全部候选，再原子加入结果库，避免半次导入。'''

        if (outputs["orig_img_w"], outputs["orig_img_h"]) != (self.width, self.height):
            raise ValueError("Segmentation output dimensions differ from input image")
        masks = outputs["pred_masks"]
        boxes, scores = outputs["pred_boxes"], outputs["pred_scores"]
        if not (len(masks) == len(boxes) == len(scores)):
            raise ValueError("Segmentation masks, boxes and scores must align")
        if proposed_category is None:
            proposed_category = (
                attempt.arguments.get("text_category")
                or attempt.arguments.get("category")
            )
        new_candidates = []
        for index, (rle, box, score) in enumerate(zip(masks, boxes, scores), 1):
            if not isinstance(rle, str):
                raise ValueError(
                    "Segmentation masks must contain serialized RLE counts"
                )
            candidate = Candidate(
                mask_id=f"m{len(self.candidates) + index}",
                attempt_id=attempt.attempt_id,
                branch=attempt.branch,
                rle=rle,
                box=[float(value) for value in box],
                score=float(score),
                area=int(
                    mask_utils.area({"size": [self.height, self.width], "counts": rle})
                ),
                proposed_category=proposed_category,
            )
            new_candidates.append(candidate)
        for candidate in new_candidates:
            self.candidates[candidate.mask_id] = candidate
            attempt.mask_ids.append(candidate.mask_id)

    def outputs(self, mask_ids: list[str] | None = None) -> dict[str, Any]:
        '''组装兼容原有格式的结果，闭集模式下同步导出逐掩码类别与编号。'''

        candidates = (
            [self.candidates[mask_id] for mask_id in mask_ids]
            if mask_ids is not None
            else [
                item for item in self.candidates.values() if item.status == "accepted"
            ]
        )
        result: dict[str, Any] = {
            "original_image_path": self.image_path,
            "orig_img_h": self.height,
            "orig_img_w": self.width,
            "pred_boxes": [item.box for item in candidates],
            "pred_scores": [item.score for item in candidates],
            "pred_masks": [item.rle for item in candidates],
            "mask_ids": [item.mask_id for item in candidates],
        }
        if self.mode == "closed_set_semantic":
            pred_categories = [item.category for item in candidates]
            pred_category_ids = [
                self.class_index[name] if name in self.class_index else None
                for name in pred_categories
            ]
            result["mode"] = self.mode
            result["pred_categories"] = pred_categories
            result["pred_category_ids"] = pred_category_ids
            result["image_categories"] = list(
                dict.fromkeys(name for name in pred_categories if name is not None)
            )
        return result
