'''从 MAS3K 训练集构建可追溯的分组抽样清单。'''

import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from ..batch.prompts import extract_prompt
from ..config.schema import PromptConfig


def sample_support(
    image_dir: str | Path,
    mask_dir: str | Path,
    prompt_config: PromptConfig,
    *,
    class_mapping: dict[str, str] | None = None,
    shots: int = 50,
    seed: int = 42,
) -> dict:
    '''复用名称提取，按最终类别无放回抽样并校验选中标注。'''

    if isinstance(shots, bool) or not isinstance(shots, int) or shots <= 0:
        raise ValueError("shots must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    image_dir, mask_dir = Path(image_dir).resolve(), Path(mask_dir).resolve()
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"Missing image/mask directory: {image_dir}, {mask_dir}")
    mapping = {}
    for source, target in (class_mapping or {}).items():
        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError("class_mapping must contain string names")
        source, target = source.strip().lower(), target.strip().lower()
        if not source or not target:
            raise ValueError("Class names cannot be empty")
        mapping[source] = target
    groups = defaultdict(list)
    original_counts = Counter()
    for image in sorted(image_dir.iterdir()):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        original = extract_prompt(image, prompt_config)
        source = original.lower()
        target = mapping.get(source, source)
        mask = mask_dir / f"{image.stem}.png"
        if not mask.is_file():
            raise FileNotFoundError(f"Missing support mask: {mask}")
        groups[target].append({
            "image_path": str(image), "mask_path": str(mask),
            "source_class": source, "source_label": original, "class_name": target,
        })
        original_counts[source] += 1
    if not groups:
        raise ValueError(f"No support images found: {image_dir}")
    unknown = mapping.keys() - original_counts.keys()
    if unknown:
        raise ValueError(f"Mapping contains absent source classes: {sorted(unknown)}")
    samples, statistics = [], {}
    for name, pool in sorted(groups.items()):
        # 类别独立随机流，增加其他类别不会改变本类的抽样结果。
        digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        # 合并组按原始子类均衡抽样，防止大子类挤掉稀有子类。
        strata = defaultdict(list)
        for item in pool:
            strata[item["source_class"]].append(item)
        for members in strata.values():
            rng.shuffle(members)
        chosen = []
        while len(chosen) < min(shots, len(pool)):
            active = sorted(key for key, members in strata.items() if members)
            rng.shuffle(active)
            for key in active:
                if len(chosen) == min(shots, len(pool)):
                    break
                chosen.append(strata[key].pop())
        chosen.sort(key=lambda item: item["image_path"])
        for item in chosen:
            with Image.open(item["image_path"]) as image, Image.open(item["mask_path"]) as mask:
                pixels = np.asarray(mask)
                if image.size != mask.size or pixels.ndim != 2:
                    raise ValueError(f"Support mask dimensions differ: {item['mask_path']}")
                if not np.any(pixels > 0):
                    raise ValueError(f"Empty support mask: {item['mask_path']}")
        samples.extend(chosen)
        statistics[name] = {
            "available": len(pool), "selected": len(chosen),
            "source_counts": dict(sorted(Counter(x["source_class"] for x in pool).items())),
            "selected_source_counts": dict(sorted(Counter(x["source_class"] for x in chosen).items())),
        }
    return {
        "version": 1, "seed": seed, "shots_per_class": shots,
        "sampling": "source_class_balanced_without_replacement",
        "image_dir": str(image_dir), "mask_dir": str(mask_dir),
        "class_mapping": mapping, "original_counts": dict(sorted(original_counts.items())),
        "classes": statistics, "samples": samples,
    }
