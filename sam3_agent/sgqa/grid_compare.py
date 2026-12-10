'''比较统一协议下 GT 框与全图网格候选的排序效果。'''

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .evaluation_metrics import paired_bootstrap
from .grid_evaluation import METHODS, save_json


def main() -> None:
    '''在确认评估图像与后处理一致后，保存配对对照和同图可视化。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=Path, default=Path('result/sgqa_grid_eval_20261020_gpu1'))
    parser.add_argument('--boxes', type=Path, default=Path('result/sgqa_gt_box_control_20261020'))
    args = parser.parse_args()
    configs = [json.loads((p / 'run_config.json').read_text()) for p in (args.grid, args.boxes)]
    for key in ('bank_sha256', 'encoder_fingerprint', 'predicted_iou_filter', 'nms', 'nms_threshold', 'max_detections', 'classes', 'sam_loader_sha256'):
        assert configs[0][key] == configs[1][key], key
    summaries = [json.loads((p / 'summary.json').read_text()) for p in (args.grid, args.boxes)]
    records = [{r['image']: r for r in (json.loads(f.read_text()) for f in (p / 'images').glob('*.json'))}
               for p in (args.grid, args.boxes)]
    assert set(records[0]) == set(records[1]), 'Image sets differ'
    assert all(s['missing_images'] == 0 for s in summaries), 'Experiment incomplete'
    names = sorted(records[0])
    result = {'paired_images': len(names), 'shared_settings_verified': True, 'protocols': {},
              'score_gain_interaction': {},
              'interpretation': 'Compares SGQA versus geometric ranking within each candidate-source condition; connected-region proxy AP is not verified instance AP.'}
    lines = ['GT 框与网格：同模型、同原型库、同过滤、同 NMS、同指标的对照',
             f'配对图像 {len(names)} 张；候选来源改变，其他列出的后处理设置一致。',
             '所有 AP 均为连通区域代理 AP。', '',
             '来源 / 排序：带类别代理 AP / 无类别代理 AP / Top-1 前景 IoU / 候选质量相关性']
    for protocol, summary in zip(('grid', 'gt_box'), summaries):
        result['protocols'][protocol] = {}
        for method in METHODS:
            data = summary['methods'][method]
            item = {'class_aware_AP': data['class_aware_component_proxy']['AP'],
                    'class_agnostic_AP': data['class_agnostic_component_proxy']['AP'],
                    'top1_iou': data['top1_iou'],
                    'spearman': summary['candidate_scores'].get(method, {}).get('spearman')}
            result['protocols'][protocol][method] = item
            lines.append(f'{protocol} / {method}: {100 * item["class_aware_AP"]:.3f}% / '
                         f'{100 * item["class_agnostic_AP"]:.3f}% / {100 * item["top1_iou"]:.3f}% / {item["spearman"]}')
        for baseline in ('sam3', 'dino', 'paper_baseline'):
            gain = result['protocols'][protocol]['sgqa']['class_aware_AP'] - result['protocols'][protocol][baseline]['class_aware_AP']
            result['protocols'][protocol][f'sgqa_AP_gain_over_{baseline}'] = gain
            lines.append(f'{protocol}: SGQA 相对 {baseline} 的代理 AP 变化 {gain * 100:+.3f} 个百分点。')
    for metric in ('top1_iou', 'top100_iou', 'top100_recall_0.5'):
        differences = []
        for name in names:
            grid, box = (items[name]['metrics'] for items in records)
            differences.append((grid[f'sgqa_{metric}'] - grid[f'sam3_{metric}']) -
                               (box[f'sgqa_{metric}'] - box[f'sam3_{metric}']))
        result['score_gain_interaction'][metric] = paired_bootstrap(differences)
    lines.extend(['', '结论应依据 SGQA 在两种候选来源下相对基线的变化，不能仅比较两种任务的绝对分数。',
                  'GT 框提供真实定位；全图网格还包含背景候选，任务难度和语义筛选需求不同。',
                  '本实验不改变原型构建和水下模型，因此不能检验它们各自的替代方案，也不能证明原论文在原数据集上的结果。'])
    save_json(args.grid / 'candidate_source_comparison.json', result)
    (args.grid / 'candidate_source_comparison.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    examples = ['MAS_Coelenterate_JellyFish_Com_317.jpg', 'MAS_MarineFish_SurgeonFish_Com_1961.jpg',
                'MAS_Arthropod_Crab_Cam_362.jpg']
    examples = [name for name in examples if name in records[0]]
    fig, axes = plt.subplots(len(examples), 6, figsize=(18, 3.5 * len(examples)), squeeze=False)
    for row_index, name in enumerate(examples):
        stem = Path(name).stem
        with Image.open(Path(configs[0]['image_dir']) / name) as image:
            axes[row_index, 0].imshow(image.convert('RGB'))
        axes[row_index, 0].set_title(records[0][name]['target_class'])
        paths = [(Path(configs[0]['gt_dir']) / f'{stem}.png', 'GT')]
        for method in ('sam3', 'dino', 'sgqa'):
            value = records[0][name]['metrics'][f'{method}_top1_iou']
            paths.append((args.grid / 'masks' / f'{method}_top1' / f'{stem}.png', f'grid {method}: {value:.3f}'))
        value = records[1][name]['metrics']['sgqa_top1_iou']
        paths.append((args.boxes / 'masks' / 'sgqa_top1' / f'{stem}.png', f'GT-box sgqa: {value:.3f}'))
        for column, (path, title) in enumerate(paths, 1):
            with Image.open(path) as mask:
                axes[row_index, column].imshow(mask, cmap='gray', vmin=0, vmax=255)
            axes[row_index, column].set_title(title)
        for axis in axes[row_index]:
            axis.axis('off')
    fig.tight_layout()
    fig.savefig(args.grid / 'figures' / 'candidate_source_examples.png', dpi=150)
    plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
