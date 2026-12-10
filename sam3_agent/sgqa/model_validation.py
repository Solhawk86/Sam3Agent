'''检查水下模型的真实权重加载、LoRA 生效和原型库兼容性。'''

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import load_config
from .encoder import MASFeatureEncoder
from .memory import PrototypeBank


def validate_encoder(encoder: MASFeatureEncoder, config: dict, bank: PrototypeBank, image: Path) -> dict:
    '''逐参数比较 checkpoint，并用实际图像验证 LoRA 前向贡献。'''

    checkpoint = torch.load(config['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    loaded = encoder.model.state_dict()
    assert set(loaded) == set(checkpoint), 'State keys differ'
    mismatches = [key for key in loaded if not torch.equal(loaded[key].detach().cpu(), checkpoint[key].to(loaded[key].dtype))]
    assert not mismatches, f'Loaded weights differ: {mismatches[:5]}'
    adapters = [module for module in encoder.model.modules() if hasattr(module, 'lora_a_q') and hasattr(module, 'scaling')]
    assert len(adapters) == 24, 'Expected 24 Q/V LoRA layers'
    assert all(module.rank == 8 and module.alpha == 16 for module in adapters)
    assert not encoder.model.training and not any(p.requires_grad for p in encoder.model.parameters())
    assert encoder.fingerprint == bank.encoder_fingerprint, 'Bank encoder fingerprint differs'
    enabled, shape = encoder.extract(image)
    repeated, _ = encoder.extract(image)
    scales = [module.scaling for module in adapters]
    try:
        for module in adapters:
            module.scaling = 0.0
        disabled, _ = encoder.extract(image)
    finally:
        for module, scale in zip(adapters, scales):
            module.scaling = scale
    delta = enabled - disabled
    assert enabled.shape == (32, 32, 1024) and torch.isfinite(enabled).all()
    assert delta.abs().max() > 1e-6, 'LoRA does not affect image features'
    return {
        'status': 'passed', 'device': str(encoder.device), 'encoder_signature': encoder.signature,
        'encoder_fingerprint': encoder.fingerprint, 'bank_fingerprint_matches': True,
        'strict_state_keys_and_values_match': True, 'state_tensor_count': len(loaded),
        'checkpoint_mismatches': mismatches, 'frozen_eval_mode': True,
        'lora_layers': len(adapters), 'lora_rank': 8, 'lora_alpha': 16, 'lora_scaling': scales,
        'lora_nonzero_b_tensors': sum(bool(value.count_nonzero()) for key, value in checkpoint.items() if '.lora_b_' in key),
        'image': str(image), 'image_shape': list(shape), 'feature_shape': list(enabled.shape),
        'repeat_max_abs_difference': float((enabled - repeated).abs().max()),
        'lora_enabled_vs_disabled': {
            'max_abs_difference': float(delta.abs().max()),
            'relative_l2_difference': float(delta.norm() / enabled.norm()),
            'mean_patch_cosine': float(F.cosine_similarity(enabled, disabled, dim=-1).mean()),
        },
        'alpha_provenance': 'Matches MAS config_m2f_segmentation.yaml and fewshot_configs/mas3k_50shot_seed2024.yaml; alpha is not stored in the checkpoint.',
        'scope': 'Confirms the specified checkpoint and LoRA are used correctly; does not independently certify its training data or underwater generalization.',
    }


def main() -> None:
    '''在指定 GPU 执行模型检查并保存可追溯结果。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='sgqa_config.yaml')
    parser.add_argument('--gpu-id', type=int, default=2)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    config['encoder']['device'] = f'cuda:{args.gpu_id}'
    torch.set_num_threads(4)
    torch.cuda.set_device(args.gpu_id)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    encoder = MASFeatureEncoder(config['encoder'])
    bank = PrototypeBank.load(args.bank)
    image = Path(bank.metadata['support']['samples'][0]['image_path'])
    result = validate_encoder(encoder, config['encoder'], bank, image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
