'''构造阶段 A 闭集类别识别的提示词与输入消息。'''

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..vocabulary import ClosedSetVocabulary, load_vocabulary


def load_recognition_system_prompt(vocabulary_name: str | None = None) -> str:
    '''按内置数据集名称加载识别提示词，无名称时返回通用模板。'''

    if vocabulary_name is not None:
        return load_vocabulary(vocabulary_name).system_prompt(recognition=True)
    prompt_path = Path(__file__).parents[1] / "system_prompts" / "closed_set_recognition_prompt.txt"
    return prompt_path.read_text(encoding="utf-8")


def build_recognition_messages(
    image_path: str,
    vocabulary: ClosedSetVocabulary,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    '''拼装阶段 A 消息：系统提示词 + 原图 + 闭集词典，不传入文件名。'''

    prompt_text = (
        system_prompt
        if system_prompt is not None
        else vocabulary.system_prompt(recognition=True)
    )
    user_text = (
        "Identify all visible target categories specified by the task.\n"
        "Every target belongs strictly to the closed-set vocabulary below, and the "
        "image contains at least one target from this vocabulary.\n"
        "Call `declare_categories` once with your recognition result.\n\n"
        f"Closed-set vocabulary ({len(vocabulary.entries)} classes):\n"
        f"{vocabulary.render_for_prompt()}"
    )
    return [
        {"role": "system", "content": prompt_text},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": user_text},
            ],
        },
    ]
