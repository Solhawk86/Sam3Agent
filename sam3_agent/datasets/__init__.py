'''闭集推理与评估共用的数据集注册表。'''

from .aquaov255 import AQUAOV255
from .base import DatasetSpec, DatasetSplit
from .mas3k import MAS3K
from .suim import SUIM
from .usis10k import USIS10K


DATASETS: dict[str, DatasetSpec] = {}


def register_dataset(spec: DatasetSpec) -> None:
    '''按词典标识注册数据集，重复注册或默认划分无效时直接报错。'''

    key = spec.vocabulary.name.strip().lower()
    if not key or key in DATASETS:
        raise ValueError(f"Empty or duplicate dataset.type {key!r}")
    spec.split(spec.default_split)
    DATASETS[key] = spec


def get_dataset(name: str) -> DatasetSpec:
    '''按显式类型选择数据集，不根据路径或图片内容推断类型。'''

    if not isinstance(name, str):
        raise ValueError("dataset.type must be a string")
    key = name.strip().lower()
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset.type {name!r}, available: {', '.join(DATASETS)}")
    return DATASETS[key]


for builtin in (AQUAOV255, MAS3K, SUIM, USIS10K):
    register_dataset(builtin)
