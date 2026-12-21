'''按名称或 YAML 文件加载闭集类别词典。'''

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from .base import CategoryEntry, ClosedSetVocabulary, default_palette


def load_vocabulary_from_yaml(path: str | Path) -> ClosedSetVocabulary:
    '''从 YAML 配置文件解析闭集词典。'''

    yaml_path = Path(path).expanduser()
    with yaml_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Vocabulary YAML must be a mapping: {yaml_path}")
    vocab_name = str(raw.get("name") or yaml_path.stem)
    items = raw.get("categories")
    if not isinstance(items, list) or not items:
        raise ValueError(f"Vocabulary YAML must define a non-empty 'categories' list: {yaml_path}")

    entries: list[CategoryEntry] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Category entry #{index} must be a mapping")
        class_id = item.get("class_id", index)
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise ValueError(f"Category entry #{index} class_id must be an integer")
        name = str(item.get("name", "")).strip()
        description = str(item.get("description", "")).strip()
        phrases_raw = item.get("sam3_phrases")
        if not isinstance(phrases_raw, list) or not phrases_raw:
            raise ValueError(f"Category {name!r} must define non-empty sam3_phrases")
        phrases = tuple(str(phrase).strip() for phrase in phrases_raw)
        entries.append(CategoryEntry(class_id, name, description, phrases))

    raw_palette = raw.get("palette")
    if raw_palette is not None:
        if not isinstance(raw_palette, list):
            raise ValueError("Vocabulary palette must be a list of RGB triples")
        palette = tuple(
            (int(rgb[0]), int(rgb[1]), int(rgb[2]))
            for rgb in raw_palette
        )
    else:
        palette = default_palette(len(entries))

    return ClosedSetVocabulary(
        name=vocab_name,
        entries=tuple(entries),
        palette=palette,
    )


def load_vocabulary(
    name: str | None = None,
    path: str | Path | None = None,
) -> ClosedSetVocabulary:
    '''读取独立词典或使用数据集注册的类别顺序与提示词。'''

    from ..datasets import get_dataset

    if not name:
        if path is None:
            raise ValueError("Specify a registered dataset name or a vocabulary YAML path")
        return load_vocabulary_from_yaml(path)
    builtin = get_dataset(name).vocabulary
    if path is None:
        return builtin
    custom = load_vocabulary_from_yaml(path)
    if custom.names != builtin.names:
        raise ValueError(f"Vocabulary categories must match {name} in class ID order")
    return replace(custom, name=builtin.name, prompt_profile=builtin.prompt_profile)
