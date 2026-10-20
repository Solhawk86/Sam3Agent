'''读取独立 SGQA 配置并复用项目的路径和提示词配置。'''

from pathlib import Path

from ..config.loader import load_config as read_yaml
from ..config.loader import resolve_path
from ..config.schema import PromptConfig


def load_config(path: str | Path) -> dict:
    '''加载 SGQA 配置，相对路径以该配置所在目录为基准。'''

    data, resolved = read_yaml(path, Path.cwd())
    base = resolved.resolve().parent
    for group, keys in {
        "data": ("image_dir", "mask_dir", "prompt_config"),
        "encoder": ("mas_root", "mas_config", "checkpoint"),
        "output": ("directory",),
    }.items():
        if not isinstance(data.get(group), dict):
            raise ValueError(f"Missing SGQA config section: {group}")
        for key in keys:
            value = resolve_path(data[group].get(key), base)
            if value is None:
                raise ValueError(f"Missing SGQA config: {group}.{key}")
            data[group][key] = str(value.resolve())
    data["config_path"] = str(resolved.resolve())
    return data


def load_prompt_config(path: str | Path) -> PromptConfig:
    '''直接读取项目已有 prompt 规则，不在 SGQA 重写类别提取。'''

    data, _ = read_yaml(path, Path.cwd())
    if not isinstance(data.get("prompt"), dict):
        raise ValueError(f"Missing prompt section: {path}")
    return PromptConfig(**data["prompt"])
