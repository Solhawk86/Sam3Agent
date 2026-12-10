'''按名称或 YAML 文件加载闭集类别词典。'''

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .mas3k import (
    MAS3K_PALETTE,
    MAS3K_VOCABULARY,
    CategoryEntry,
    ClosedSetVocabulary,
)


_BUILTIN_VOCABULARIES: dict[str, ClosedSetVocabulary] = {
    "mas3k": MAS3K_VOCABULARY,
}


def _default_palette(count: int) -> tuple[tuple[int, int, int], ...]:
    '''在自定义词典未指定调色板时复用 MAS3K 调色板并按需补齐颜色。'''

    if count <= len(MAS3K_PALETTE):
        return MAS3K_PALETTE[:count]
    colors = list(MAS3K_PALETTE)
    while len(colors) < count:
        idx = len(colors)
        colors.append(((idx * 53) % 256, (idx * 97) % 256, (idx * 193) % 256))
    return tuple(colors)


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
        palette = _default_palette(len(entries))

    return ClosedSetVocabulary(
        name=vocab_name,
        entries=tuple(entries),
        palette=palette,
    )


def load_vocabulary(
    name: str | None = "mas3k",
    path: str | Path | None = None,
) -> ClosedSetVocabulary:
    '''按外部 YAML 路径优先，否则按内置名称加载闭集词典。'''

    if path is not None:
        return load_vocabulary_from_yaml(path)
    key = (name or "mas3k").strip().lower()
    if key not in _BUILTIN_VOCABULARIES:
        available = ", ".join(sorted(_BUILTIN_VOCABULARIES))
        raise ValueError(f"Unknown vocabulary {name!r}; available: {available}")
    return _BUILTIN_VOCABULARIES[key]
