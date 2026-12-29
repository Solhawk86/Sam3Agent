'''从配置绑定已注册的数据集及其划分。'''

from dataclasses import replace
from pathlib import Path
from typing import Any

from ..datasets import get_dataset
from ..vocabulary import load_vocabulary
from .loader import resolve_path, section
from .schema import DatasetConfig


def build_dataset_config(raw: dict[str, Any], base_dir: Path) -> DatasetConfig:
    '''只接受显式数据集，旧模式或顶层词典配置必须先迁移。'''

    options = section(raw, "dataset")
    if not options.get("type") or not options.get("root"):
        raise ValueError("dataset.type and dataset.root are required")
    if "prompt" in raw or "task" in raw or "vocabulary" in raw:
        raise ValueError(
            "Remove task, prompt and vocabulary sections. Use dataset.type, "
            "dataset.root, dataset.split and optionally dataset.vocabulary_path."
        )
    spec = get_dataset(options["type"])
    root = resolve_path(options["root"], base_dir)
    split = options.get("split", spec.default_split)
    if not isinstance(split, str):
        raise ValueError("dataset.split must be a string")
    path = resolve_path(options.get("vocabulary_path"), base_dir)
    if path is not None:
        spec = replace(spec, vocabulary=load_vocabulary(spec.vocabulary.name, path))
    return DatasetConfig(spec, root, split.strip().lower())
