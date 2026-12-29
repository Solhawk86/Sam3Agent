'''通过 MAS ddp 已有入口加载水下 LoRA 主干并提取 patch 特征。'''

import hashlib
import importlib
import json
import subprocess
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..config.loader import load_config


def file_sha256(path: str | Path) -> str:
    '''流式计算文件摘要，用于识别实际权重与参考数据。'''

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_mas_loader(root: Path):
    '''导入指定 MAS 的加载器，隔离其历史顶层 utils 导入。'''

    if root.name != "MAS" or not (root / "model/backbone_utils.py").is_file():
        raise ValueError(f"Expected MAS checkout containing model/backbone_utils.py: {root}")
    if str(root.parent) not in sys.path:
        sys.path.insert(0, str(root.parent))
    package = importlib.import_module("MAS")
    if root not in [Path(p).resolve() for p in package.__path__]:
        raise RuntimeError("A different MAS package is already imported")
    mas_utils = importlib.import_module("MAS.utils")
    old_utils = sys.modules.get("utils")
    try:
        sys.modules["utils"] = mas_utils
        module = importlib.import_module("MAS.model.backbone_utils")
    finally:
        if old_utils is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = old_utils
    if Path(module.__file__).resolve() != root / "model/backbone_utils.py":
        raise RuntimeError("MAS backbone loader comes from a different checkout")
    return module.build_backbone


class MASFeatureEncoder:
    '''复用 MAS 构造与 LoRA 注入，严格恢复给定完整 checkpoint。'''

    def __init__(self, config: dict):
        '''校验分支、构造配置和完整权重，并缓存可复现的编码器签名。'''

        self.device = torch.device(config.get("device", "cuda:0"))
        self.image_size = config.get("image_size", 512)
        if not isinstance(self.image_size, int) or self.image_size <= 0 or self.image_size % 16:
            raise ValueError("image_size must be a positive multiple of 16")
        root = Path(config["mas_root"]).resolve()
        branch = subprocess.check_output(
            ["git", "-C", str(root), "branch", "--show-current"], text=True,
        ).strip()
        if branch != config.get("mas_branch", "ddp"):
            raise ValueError(f"MAS branch is {branch!r}, expected {config.get('mas_branch', 'ddp')!r}")
        cfg, _ = load_config(config["mas_config"], Path.cwd())
        cfg = deepcopy(cfg)
        checkpoint = Path(config["checkpoint"]).resolve()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(state, dict) or "patch_embed.proj.weight" not in state:
            raise ValueError("Expected a complete MAS student backbone state_dict")
        cfg.setdefault("student", {}).update(config.get("student_overrides", {}))
        cfg.setdefault("train", {}).update(config.get("train_overrides", {}))
        cfg["finetuned_weights"] = str(checkpoint)
        base = Path(cfg["pretrained_weights"]).expanduser()
        if not base.is_absolute():
            base = Path(config["mas_config"]).resolve().parent / base
        cfg["pretrained_weights"] = str(base)
        rank = cfg["train"].get("lora_rank", 8)
        for key, value in state.items():
            if ".lora_a_" in key and value.shape[0] != rank:
                raise ValueError(f"MAS LoRA rank {rank} mismatches {key}: {tuple(value.shape)}")
        self.signature = {
            "loader": "MAS.model.backbone_utils.build_backbone",
            "mas_branch": branch,
            "mas_commit": subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
            ).strip(),
            "mas_sources": {
                name: file_sha256(root / name) for name in
                ("model/backbone_utils.py", "model/Dino_LoRA.py", "utils.py")
            },
            "checkpoint_sha256": file_sha256(checkpoint),
            "student": cfg["student"],
            "lora": {key: cfg["train"].get(key) for key in
                     ("lora_layers", "lora_rank", "lora_alpha", "lora_dropout")},
            "image_size": self.image_size, "feature_layer": "last_normalized_patches",
            "resize": "PIL_bicubic_square", "normalization": "imagenet",
        }
        # MAS 内部在默认 CUDA 设备构建，必须先切到请求的设备。
        device_context = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
        with device_context:
            self.model = import_mas_loader(root)(cfg, self.device)
            self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)
        self.feature_dim = int(self.model.embed_dim)
        self.signature["feature_dim"] = self.feature_dim
        self.fingerprint = hashlib.sha256(
            json.dumps(self.signature, sort_keys=True).encode()
        ).hexdigest()

    def extract(self, image_path: str | Path) -> tuple[torch.Tensor, tuple[int, int]]:
        '''返回 CPU float32 的 H×W×D patch 特征和原图高宽。'''

        with Image.open(image_path) as source:
            image = source.convert("RGB")
        size = (image.height, image.width)
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        array = np.array(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mean = tensor.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = tensor.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        context = torch.autocast("cuda", dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()
        with torch.inference_mode(), context:
            tokens = self.model.forward_features((tensor - mean) / std)["x_norm_patchtokens"][0]
        grid = self.image_size // int(self.model.patch_size)
        features = tokens.reshape(grid, grid, self.feature_dim).float().cpu()
        if not torch.isfinite(features).all():
            raise ValueError(f"Non-finite DINO features: {image_path}")
        return features, size
