'''给已有候选计算全类别语义匹配及 SGQA 分数。'''

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..helpers.mask_overlap_removal import _decode_single_mask
from .encoder import MASFeatureEncoder, file_sha256
from .memory import PrototypeBank, mask_coverage


SCORE_SOURCES = {"predicted_iou", "concept_confidence_proxy"}


@dataclass(frozen=True)
class CandidateQuality:
    '''保留各信号的实际来源，文本分数不可解释为预测 IoU。'''

    best_class: str
    raw_cosine: float
    semantic_score: float
    native_score: float
    quality_input: float
    score_source: str
    fusion_score: float

    def to_dict(self) -> dict:
        '''转换为可序列化的独立评分记录。'''

        return asdict(self)


class SGQAScorer:
    '''使用冻结编码器和离线原型库评分，不修改候选或调用 SAM。'''

    def __init__(self, encoder, bank: PrototypeBank):
        '''检查原型库和编码器一致性，并初始化单图缓存。'''

        bank.validate()
        if encoder.fingerprint != bank.encoder_fingerprint:
            raise ValueError("Prototype bank and encoder configurations do not match")
        self.encoder, self.bank = encoder, bank
        self._image_key = None
        self._features = None
        self._shape = None

    @classmethod
    def from_config(cls, config: dict, bank_path: str | Path) -> "SGQAScorer":
        '''通过独立配置加载 MAS 编码器与原型库。'''

        return cls(MASFeatureEncoder(config["encoder"]), PrototypeBank.load(bank_path))

    def clear_cache(self) -> None:
        '''释放当前查询图的 CPU 特征缓存。'''

        self._image_key = self._features = self._shape = None

    def score(
        self,
        image_path: str | Path,
        masks: Sequence[np.ndarray],
        native_scores: Sequence[float],
        score_sources: str | Sequence[str],
    ) -> list[CandidateQuality]:
        '''保持候选顺序，以全库最大余弦相似度计算几何平均分数。'''

        sources = [score_sources] * len(masks) if isinstance(score_sources, str) else list(score_sources)
        if not (len(masks) == len(native_scores) == len(sources)):
            raise ValueError("Masks, native scores and score sources must align")
        if any(source not in SCORE_SOURCES for source in sources):
            raise ValueError(f"score_sources must be one of {sorted(SCORE_SOURCES)}")
        scores = [float(value) for value in native_scores]
        if any(not math.isfinite(value) for value in scores):
            raise ValueError("Native scores must be finite")
        semantic_scores = self.semantic_scores(image_path, masks)
        results = []
        for similarities, native, source in zip(semantic_scores, scores, sources):
            index = int(similarities.argmax())
            raw = float(similarities[index])
            semantic, quality = min(1.0, max(0.0, raw)), min(1.0, max(0.0, native))
            results.append(CandidateQuality(
                self.bank.classes[index], raw, semantic, native, quality,
                source, math.sqrt(semantic * quality),
            ))
        return results

    def semantic_scores(
        self, image_path: str | Path, masks: Sequence[np.ndarray],
    ) -> torch.Tensor:
        '''返回每个候选对每类原型的最大余弦分数，不假造几何质量。'''

        if not len(masks):
            return torch.empty((0, len(self.bank.classes)), dtype=torch.float32)
        path = Path(image_path).resolve()
        key = (str(path), file_sha256(path))
        if key != self._image_key:
            features, shape = self.encoder.extract(path)
            self._image_key, self._features, self._shape = key, features, shape
        features = self._features
        if features.shape[-1] != self.bank.prototypes.shape[-1]:
            raise ValueError("Feature dimension differs from prototype bank")
        results = []
        for mask in masks:
            coverage = mask_coverage(mask, self._shape, tuple(features.shape[:2]))
            pooled = (features * coverage[..., None]).sum(dim=(0, 1)) / coverage.sum()
            if not torch.isfinite(pooled).all() or pooled.norm() <= 1e-8:
                raise ValueError("Candidate feature is non-finite or zero")
            similarities = self.bank.prototypes @ F.normalize(pooled, dim=0)
            results.append(torch.stack([
                similarities[self.bank.class_indices == index].max()
                for index in range(len(self.bank.classes))
            ]))
        return torch.stack(results)

    def score_outputs(self, image_path: str | Path, outputs: dict, score_source: str) -> dict:
        '''读取项目现有 RLE 候选格式，生成独立评分结果而不改写输入。'''

        height, width = outputs["orig_img_h"], outputs["orig_img_w"]
        masks = [_decode_single_mask(mask, height, width) for mask in outputs["pred_masks"]]
        qualities = self.score(image_path, masks, outputs["pred_scores"], score_source)
        return {
            "original_image_path": str(Path(image_path).resolve()),
            "encoder_fingerprint": self.bank.encoder_fingerprint,
            "candidate_qualities": [
                {"candidate_index": index, **quality.to_dict()}
                for index, quality in enumerate(qualities)
            ],
        }
