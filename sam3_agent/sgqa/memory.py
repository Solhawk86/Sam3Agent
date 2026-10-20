'''构建、保存与校验少样本类别原型库。'''

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .encoder import file_sha256


def mask_coverage(mask: np.ndarray, image_shape: tuple[int, int], grid: tuple[int, int]) -> torch.Tensor:
    '''把原图二值前景映射为 patch 覆盖率，保留小目标的非零权重。'''

    array = np.asarray(mask)
    if array.ndim != 2 or tuple(array.shape) != tuple(image_shape):
        raise ValueError(f"Mask must have image shape {image_shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Mask contains non-finite values")
    if not np.any(array > 0):
        raise ValueError("Empty foreground mask")
    tensor = torch.from_numpy((array > 0).astype(np.float32))[None, None]
    return F.interpolate(tensor, size=grid, mode="area")[0, 0]


def spherical_kmeans(
    features: torch.Tensor, clusters: int = 4, seed: int = 42, max_iter: int = 100,
) -> torch.Tensor:
    '''对归一化前景特征执行可复现的余弦 K-Means。'''

    x = torch.as_tensor(features, dtype=torch.float32, device="cpu")
    if x.ndim != 2 or not len(x) or not torch.isfinite(x).all():
        raise ValueError("Expected a nonempty finite feature matrix")
    if clusters < 1 or max_iter < 1:
        raise ValueError("clusters and max_iter must be positive")
    x = x[x.norm(dim=1) > 1e-8]
    if not len(x):
        raise ValueError("All foreground features have zero norm")
    x = F.normalize(x, dim=1)
    generator = torch.Generator().manual_seed(seed)
    centers = [x[torch.randint(len(x), (1,), generator=generator).item()]]
    for _ in range(1, min(clusters, len(x))):
        distances = (1 - x @ torch.stack(centers).T).min(dim=1).values.clamp_min(0)
        if distances.max() <= 1e-6:
            break
        index = torch.multinomial(distances, 1, generator=generator).item()
        centers.append(x[index])
    centers = torch.stack(centers)
    for _ in range(max_iter):
        similarities = x @ centers.T
        assignments = similarities.argmax(dim=1)
        updated = []
        for index in range(len(centers)):
            selected = x[assignments == index]
            if not len(selected):
                continue
            center = selected.mean(dim=0)
            if center.norm() <= 1e-8:
                center = selected[0]
            updated.append(F.normalize(center, dim=0))
        new_centers = torch.stack(updated)
        converged = new_centers.shape == centers.shape and torch.allclose(
            new_centers, centers, atol=1e-5, rtol=0,
        )
        centers = new_centers
        if converged:
            break
    return centers


@dataclass
class PrototypeBank:
    '''保存按类别排列的归一化原型及其来源元数据。'''

    classes: list[str]
    prototypes: torch.Tensor
    class_indices: torch.Tensor
    encoder_fingerprint: str
    metadata: dict

    def validate(self) -> None:
        '''拒绝损坏、缺类或非有限原型，避免静默输出错误类别。'''

        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError("Prototype classes must be nonempty and unique")
        p, labels = self.prototypes, self.class_indices
        if p.ndim != 2 or not len(p) or not torch.isfinite(p).all():
            raise ValueError("Invalid prototype matrix")
        if labels.ndim != 1 or len(labels) != len(p) or labels.dtype != torch.int64:
            raise ValueError("Invalid prototype class indices")
        if set(labels.tolist()) != set(range(len(self.classes))):
            raise ValueError("Prototype indices must cover exactly the bank classes")
        if not torch.allclose(p.norm(dim=1), torch.ones(len(p)), atol=1e-4):
            raise ValueError("Prototypes must be L2 normalized")

    def save(self, path: str | Path) -> None:
        '''独占创建库文件，避免无意覆盖已有实验产物。'''

        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            torch.save({
                "version": 1, "classes": self.classes,
                "prototypes": self.prototypes.cpu(),
                "class_indices": self.class_indices.cpu(),
                "encoder_fingerprint": self.encoder_fingerprint,
                "metadata": self.metadata,
            }, handle)

    @classmethod
    def load(cls, path: str | Path) -> "PrototypeBank":
        '''安全加载本模块格式的原型库并校验内容。'''

        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.pop("version", None) != 1:
            raise ValueError("Unsupported SGQA bank version")
        bank = cls(**payload)
        bank.validate()
        return bank


def build_memory(
    manifest: dict,
    encoder,
    *,
    clusters_per_class: int = 4,
    seed: int = 42,
    progress: Callable[[str], None] | None = None,
) -> PrototypeBank:
    '''从显式抽样清单构库，每类提取完成后释放前景特征。'''

    samples = manifest.get("samples", [])
    if not samples:
        raise ValueError("Support manifest is empty")
    classes = sorted({sample["class_name"] for sample in samples})
    prototypes, indices, audited_samples = [], [], []
    for class_index, name in enumerate(classes):
        selected = [item for item in samples if item["class_name"] == name]
        foreground = []
        for index, sample in enumerate(selected, 1):
            features, shape = encoder.extract(sample["image_path"])
            with Image.open(sample["mask_path"]) as image:
                coverage = mask_coverage(np.asarray(image), shape, tuple(features.shape[:2]))
            foreground.append(features[coverage > 0])
            audited_samples.append({
                **sample, "image_sha256": file_sha256(sample["image_path"]),
                "mask_sha256": file_sha256(sample["mask_path"]),
            })
            if progress and (index % 10 == 0 or index == len(selected)):
                progress(f"{name}: features {index}/{len(selected)}")
        centers = spherical_kmeans(
            torch.cat(foreground), clusters=clusters_per_class, seed=seed,
        )
        prototypes.append(centers)
        indices.extend([class_index] * len(centers))
        if progress:
            progress(f"{name}: {len(centers)} prototypes")
    bank = PrototypeBank(
        classes, torch.cat(prototypes), torch.tensor(indices, dtype=torch.int64),
        encoder.fingerprint,
        {
            "encoder": encoder.signature,
            "clusters_per_class": clusters_per_class, "kmeans_seed": seed,
            "support": {**manifest, "samples": audited_samples},
            "mask_pooling": "area_coverage", "foreground_selection": "coverage_gt_zero",
        },
    )
    bank.validate()
    return bank
