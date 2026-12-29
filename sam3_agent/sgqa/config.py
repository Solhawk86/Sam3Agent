'''读取独立 SGQA 配置并复用数据集的离线类别解析规则。'''

from pathlib import Path

from ..config.loader import load_config as read_yaml
from ..config.loader import resolve_path
from ..datasets import get_dataset
from ..datasets.labels import FilenameRule


def load_config(path: str | Path) -> dict:
    '''加载 SGQA 配置，相对路径以该配置所在目录为基准。'''

    data, resolved = read_yaml(path, Path.cwd())
    base = resolved.resolve().parent
    for group, keys in {
        "data": ("image_dir", "mask_dir"),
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
    for key in ("test_image_dir", "test_mask_dir"):
        value = resolve_path(data["data"].get(key), base)
        if value is not None:
            data["data"][key] = str(value.resolve())
    data["config_path"] = str(resolved.resolve())
    return data


def load_label_rule(dataset: str) -> FilenameRule:
    '''SGQA 仅支持能从文件名读取类别的二值标注数据集。'''

    rule = get_dataset(dataset).filename_rule
    if rule is None:
        raise ValueError(f"SGQA requires a filename label rule for {dataset!r}")
    return rule
