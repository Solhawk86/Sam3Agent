'''验证独立 SGQA 的采样、聚类、持久化与评分，不加载真实模型。'''

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from sam3_agent.sgqa.config import load_config, load_prompt_config
from sam3_agent.sgqa.memory import PrototypeBank, build_memory, mask_coverage, spherical_kmeans
from sam3_agent.sgqa.sampling import sample_support
from sam3_agent.sgqa.scoring import SGQAScorer


@pytest.fixture
def support_data(tmp_path):
    '''创建多个原始类别的图像及白前景标注。'''

    images, masks = tmp_path / 'Image', tmp_path / 'Mask'
    images.mkdir()
    masks.mkdir()
    for name, count in [('Crab', 4), ('SeaHorse', 3), ('Grouper', 2), ('Fish', 2)]:
        for index in range(count):
            stem = f'MAS_Test_{name}_Cam_{index}'
            Image.new('RGB', (8, 4), (100, 90, 50)).save(images / f'{stem}.jpg')
            Image.fromarray(np.full((4, 8), 255, dtype=np.uint8)).save(masks / f'{stem}.png')
    prompt = load_prompt_config(Path(__file__).parents[1] / 'agent_config.yaml')
    return images, masks, prompt


def test_sampling_reuses_extractor_and_is_reproducible(support_data):
    '''检查既有类别提取、显式合并、稀有类别与固定种子。'''

    images, masks, prompt = support_data
    kwargs = {'class_mapping': {'grouper': 'fish'}, 'shots': 3, 'seed': 42}
    result = sample_support(images, masks, prompt, **kwargs)
    assert result == sample_support(images, masks, prompt, **kwargs)
    assert result['original_counts']['seahorse'] == 3
    assert result['classes']['fish']['available'] == 4
    assert result['classes']['fish']['selected'] == 3
    assert set(result['classes']['fish']['selected_source_counts']) == {'grouper', 'fish'}
    assert len({x['image_path'] for x in result['samples']}) == len(result['samples'])
    all_samples = sample_support(images, masks, prompt, shots=50)
    assert all_samples['classes']['grouper']['selected'] == 2


def test_sampling_calls_existing_function(support_data, monkeypatch):
    '''确保名称提取直接委托现有函数，而非复制解析逻辑。'''

    from sam3_agent.sgqa import sampling
    original = sampling.extract_prompt
    calls = []

    def tracked(path, config):
        '''记录对已有提取器的委托调用。'''

        calls.append(path)
        return original(path, config)

    monkeypatch.setattr(sampling, 'extract_prompt', tracked)
    sampling.sample_support(*support_data)
    assert len(calls) == 11


def test_sampling_rejects_empty_mask_and_unknown_mapping(support_data):
    '''拒绝配置拼写错误与没有前景的参考标注。'''

    images, masks, prompt = support_data
    with pytest.raises(ValueError, match='absent source'):
        sample_support(images, masks, prompt, class_mapping={'typo': 'fish'})
    Image.new('L', (8, 4)).save(masks / 'MAS_Test_Crab_Cam_0.png')
    with pytest.raises(ValueError, match='Empty support'):
        sample_support(images, masks, prompt)


def test_default_mapping_has_reasonable_boundaries():
    '''鱼类合并不吸收头足类、海豚或海星，常见类别保持独立。'''

    config = load_config(Path(__file__).parents[1] / 'sgqa_config.yaml')
    mapping = config['data']['class_mapping']
    assert config['data']['shots_per_class'] == 50
    assert mapping['clownfish'] == 'fish'
    assert mapping['electricray'] == mapping['mantaray'] == mapping['stingaree'] == 'ray'
    for name in ('crab', 'seahorse', 'grouper', 'cuttlefish', 'dolphin', 'starfish'):
        assert name not in mapping


def test_cosine_kmeans_and_degenerate_features():
    '''余弦聚类可复现，相同或不足的样本不会产生空原型。'''

    x = torch.tensor([[1., .1], [1., -.1], [.1, 1.], [-.1, 1.]])
    p = spherical_kmeans(x, 2, 42)
    assert torch.equal(p, spherical_kmeans(x, 2, 42))
    assert torch.allclose(p.norm(dim=1), torch.ones(2))
    assert (F.normalize(x, dim=1) @ p.T).max(dim=1).values.min() > .99
    one = spherical_kmeans(torch.ones(2, 3), 4)
    assert one.shape == (1, 3)
    with pytest.raises(ValueError, match='zero norm'):
        spherical_kmeans(torch.zeros(2, 3))


def test_coverage_preserves_tiny_foreground():
    '''单像素目标在缩小到 patch 网格后仍有贡献。'''

    mask = np.zeros((63, 91), dtype=np.uint8)
    mask[30, 40] = 255
    assert mask_coverage(mask, mask.shape, (2, 3)).sum() > 0
    with pytest.raises(ValueError, match='image shape'):
        mask_coverage(mask, (10, 10), (2, 3))


class FakeEncoder:
    '''为 CPU 测试返回左右两种语义特征。'''

    fingerprint = 'fake-v1'
    signature = {'model': 'fake'}

    def __init__(self):
        '''记录提取次数，用于验证单图缓存。'''

        self.calls = 0

    def extract(self, path):
        '''返回两种正交特征和真实图像尺寸。'''

        self.calls += 1
        with Image.open(path) as image:
            shape = (image.height, image.width)
        return torch.tensor([[[1., 0.], [0., 1.]]]), shape


@pytest.fixture
def scorer_fixture(tmp_path):
    '''建立含两个类别的可手算原型库和查询图像。'''

    path = tmp_path / 'query.png'
    Image.new('RGB', (8, 4)).save(path)
    bank = PrototypeBank(['crab', 'fish'], torch.eye(2), torch.arange(2), 'fake-v1', {})
    encoder = FakeEncoder()
    scorer = SGQAScorer(encoder, bank)
    left = np.zeros((4, 8), dtype=np.uint8)
    left[:, :4] = 1
    return path, bank, encoder, scorer, left


def test_scoring_math_sources_order_and_cache(scorer_fixture):
    '''全库匹配与几何平均数值正确，文本来源显式保留且候选不重排。'''

    path, _, encoder, scorer, left = scorer_fixture
    result = scorer.score(path, [left, 1-left], [.25, .81],
                          ['predicted_iou', 'concept_confidence_proxy'])
    assert [q.best_class for q in result] == ['crab', 'fish']
    assert [q.fusion_score for q in result] == pytest.approx([.5, .9])
    assert result[1].score_source == 'concept_confidence_proxy'
    scorer.score(path, [left], [1.], 'predicted_iou')
    assert encoder.calls == 1
    Image.new('RGB', (8, 4), 'red').save(path)
    scorer.score(path, [left], [1.], 'predicted_iou')
    assert encoder.calls == 2
    scorer.clear_cache()
    scorer.score(path, [left], [1.], 'predicted_iou')
    assert encoder.calls == 3


def test_scoring_negative_cosine_and_clipping(scorer_fixture):
    '''负语义相似度不会开方异常，超界原始分数仍可追溯。'''

    path, _, encoder, _, left = scorer_fixture
    bank = PrototypeBank(['other'], torch.tensor([[-1., 0.]]), torch.tensor([0]), 'fake-v1', {})
    result = SGQAScorer(encoder, bank).score(path, [left], [1.2], 'predicted_iou')[0]
    assert result.raw_cosine == -1
    assert result.fusion_score == 0
    assert result.native_score == 1.2 and result.quality_input == 1


def test_scoring_validates_inputs(scorer_fixture):
    '''空列表无需编码，其他无效输入不能产生假评分。'''

    path, _, encoder, scorer, left = scorer_fixture
    assert scorer.score(path, [], [], 'predicted_iou') == []
    assert encoder.calls == 0
    with pytest.raises(ValueError, match='align'):
        scorer.score(path, [left], [], 'predicted_iou')
    with pytest.raises(ValueError, match='finite'):
        scorer.score(path, [left], [float('nan')], 'predicted_iou')
    with pytest.raises(ValueError, match='score_sources'):
        scorer.score(path, [left], [.5], 'guessed_score')
    with pytest.raises(ValueError, match='Empty foreground'):
        scorer.score(path, [np.zeros_like(left)], [.5], 'predicted_iou')


def test_bank_roundtrip_compatibility_and_no_overwrite(scorer_fixture, tmp_path):
    '''库可安全回读，禁止不匹配编码器和隐式覆盖。'''

    _, bank, encoder, _, _ = scorer_fixture
    path = tmp_path / 'bank.pt'
    bank.save(path)
    loaded = PrototypeBank.load(path)
    assert torch.equal(loaded.prototypes, bank.prototypes)
    with pytest.raises(FileExistsError):
        bank.save(path)
    loaded.encoder_fingerprint = 'other'
    with pytest.raises(ValueError, match='do not match'):
        SGQAScorer(encoder, loaded)


def test_bank_rejects_invalid_indices_and_vectors(scorer_fixture):
    '''拒绝遗漏类别与非归一化原型，避免加载损坏的库。'''

    _, bank, _, _, _ = scorer_fixture
    bank.class_indices = torch.tensor([0, 0])
    with pytest.raises(ValueError, match='cover exactly'):
        bank.validate()
    bank.class_indices = torch.arange(2)
    bank.prototypes *= 2
    with pytest.raises(ValueError, match='L2 normalized'):
        bank.validate()


def test_build_memory_tracks_manifest(support_data):
    '''完整假模型构库保留类别、样本指纹及每类原型。'''

    manifest = sample_support(*support_data, shots=1)
    bank = build_memory(manifest, FakeEncoder(), clusters_per_class=4)
    assert bank.classes == ['crab', 'fish', 'grouper', 'seahorse']
    assert len(bank.prototypes) == 8
    assert all(len(s['mask_sha256']) == 64 for s in bank.metadata['support']['samples'])


def test_score_existing_rle_outputs_is_nonmutating(scorer_fixture):
    '''已有候选 JSON 的分数和掩码不被覆盖，评分另行输出。'''

    from pycocotools import mask as mask_utils
    path, _, _, scorer, left = scorer_fixture
    rle = mask_utils.encode(np.asfortranarray(left))['counts'].decode()
    outputs = {'orig_img_h': 4, 'orig_img_w': 8, 'pred_masks': [rle], 'pred_scores': [.25]}
    before = json.dumps(outputs)
    result = scorer.score_outputs(path, outputs, 'predicted_iou')
    assert result['candidate_qualities'][0]['fusion_score'] == .5
    assert json.dumps(outputs) == before
