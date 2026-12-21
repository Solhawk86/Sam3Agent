'''通用闭集词典定义、规范化与提示词渲染。'''

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_NORMALIZE_PATTERN = re.compile(r"[\s_-]+")


@dataclass(frozen=True)
class CategoryEntry:
    '''
    闭集词典中的单个类别，名称与 Earth2Ocean 类别表保持一致。
    '''

    class_id: int
    name: str
    description: str
    sam3_phrases: tuple[str, ...]


@dataclass(frozen=True)
class ClosedSetVocabulary:
    '''
    封装闭集语义分割所需的类别列表、调色板及规范化查询接口。
    '''

    name: str
    entries: tuple[CategoryEntry, ...]
    palette: tuple[tuple[int, int, int], ...]
    prompt_profile: str = "closed_set"

    def __post_init__(self) -> None:
        '''校验类别编号连续、名称唯一且每类至少含有一个分割短语。'''

        if not self.entries:
            raise ValueError("Vocabulary must contain at least one category")
        if len(self.entries) > 255:
            raise ValueError("Semantic masks reserve ID 255 for ignored pixels")
        seen: set[str] = set()
        for expected_id, entry in enumerate(self.entries):
            if entry.class_id != expected_id:
                raise ValueError(
                    f"Expected contiguous class_id {expected_id}, got {entry.class_id}"
                )
            if not entry.name.strip():
                raise ValueError(f"Empty category name at class_id={entry.class_id}")
            key = _normalize_key(entry.name)
            if key in seen:
                raise ValueError(f"Duplicate category name: {entry.name!r}")
            seen.add(key)
            if not entry.sam3_phrases or any(not p.strip() for p in entry.sam3_phrases):
                raise ValueError(
                    f"Category {entry.name!r} must provide non-empty sam3_phrases"
                )
        if len(self.palette) < len(self.entries):
            raise ValueError("Vocabulary palette must have at least as many colors as classes")

    @property
    def names(self) -> tuple[str, ...]:
        '''返回按 class_id 排序的规范类别名元组。'''

        return tuple(entry.name for entry in self.entries)

    @property
    def class_index(self) -> dict[str, int]:
        '''返回规范类别名到整数 class_id 的映射。'''

        return {entry.name: entry.class_id for entry in self.entries}

    def by_name(self, name: str) -> CategoryEntry | None:
        '''按规范名或可规范化变体查找对应类别条目。'''

        canonical = self.normalize_category(name)
        if canonical is None:
            return None
        return self.entries[self.class_index[canonical]]

    def normalize_category(self, name: Any) -> str | None:
        '''忽略大小写、空格和下划线，将输入映射到规范类别名；无法映射返回 None。'''

        if not isinstance(name, str) or not name.strip():
            return None
        target = _normalize_key(name)
        for entry in self.entries:
            if _normalize_key(entry.name) == target:
                return entry.name
        return None

    def system_prompt(self, *, recognition: bool = False) -> str:
        '''读取显式绑定的阶段提示词，缺失时直接报错。'''

        stage = "recognition" if recognition else "system"
        filename = f"{self.prompt_profile}_{stage}_prompt.txt"
        return (Path(__file__).parents[1] / "system_prompts" / filename).read_text(encoding="utf-8")

    def render_for_prompt(self) -> str:
        '''将词典渲染为紧凑 JSON 文本，供阶段 A 与阶段 B 提示词使用。'''

        payload = [
            {
                "id": entry.class_id,
                "name": entry.name,
                "description": entry.description,
                "suggested_phrases": list(entry.sam3_phrases),
            }
            for entry in self.entries
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2)


def _normalize_key(text: str) -> str:
    '''剥离空白与下划线并转为小写，用于规范类别匹配。'''

    return _NORMALIZE_PATTERN.sub("", text.strip()).lower()


_BASE_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
    (128, 0, 128), (0, 128, 128), (192, 0, 0), (0, 192, 0), (0, 0, 192),
    (192, 192, 0), (192, 0, 192), (0, 192, 192), (64, 0, 0), (0, 64, 0),
    (0, 0, 64), (64, 64, 0), (64, 0, 64), (0, 64, 64), (255, 128, 0),
    (255, 0, 128), (128, 255, 0), (0, 255, 128), (128, 0, 255), (0, 128, 255),
    (255, 64, 0), (255, 0, 64), (64, 255, 0), (0, 255, 64), (64, 0, 255),
    (0, 64, 255), (255, 192, 0),
)


def default_palette(count: int) -> tuple[tuple[int, int, int], ...]:
    '''按类别数量生成确定性调色板。'''

    if count <= len(_BASE_PALETTE):
        return _BASE_PALETTE[:count]
    colors = list(_BASE_PALETTE)
    while len(colors) < count:
        idx = len(colors)
        colors.append(((idx * 53) % 256, (idx * 97) % 256, (idx * 193) % 256))
    return tuple(colors)
