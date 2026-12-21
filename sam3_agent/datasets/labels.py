import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FilenameRule:
    """供离线标签解析使用的文件名规则。"""

    regex: str
    replacement: str
    underscore_replacement: str
    require_match: bool
    normalize_class_name: bool = False


def extract_label(image_path: Path, config: FilenameRule) -> str:
    '''按配置去除文件名元数据，默认保留类别词的原始大小写和拼写。'''

    match = re.match(config.regex, image_path.stem)
    if match is None and config.require_match:
        raise ValueError(f"Cannot extract label from filename: {image_path.name}")

    label = re.sub(config.regex, config.replacement, image_path.stem)
    label = label.replace("_", config.underscore_replacement)
    if config.normalize_class_name:
        label = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", label)
        label = " ".join(label.lower().split())
    label = label.strip()
    if not label:
        raise ValueError(f"Cannot extract label from filename: {image_path.name}")
    return label
