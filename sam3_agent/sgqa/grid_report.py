'''汇总全图网格候选实验，明确区分连通区域代理 AP 和前景质量。'''

import argparse
import contextlib
import copy
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .evaluation_metrics import paired_bootstrap, score_diagnostics, write_csv
from .grid_evaluation import METHODS, save_json


def component_ap(dataset: dict, predictions: list[dict], class_aware: bool) -> dict:
    '''按 COCO 算法评价连通区域代理标注，不冒充人工实例 AP。'''

    if not predictions:
        return {key: 0.0 for key in ('AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large', 'AR1', 'AR10', 'AR100')}
    with contextlib.redirect_stdout(io.StringIO()):
        ground = COCO()
        ground.dataset = dataset
        ground.createIndex()
        detected = ground.loadRes(copy.deepcopy(predictions))
        evaluator = COCOeval(ground, detected, 'segm')
        evaluator.params.useCats = int(class_aware)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    keys = ('AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large', 'AR1', 'AR10', 'AR100', 'AR_small', 'AR_medium', 'AR_large')
    result = {key: float(value) if value >= 0 else None for key, value in zip(keys, evaluator.stats)}
    if class_aware:
        result['per_class_AP'] = {}
        precision = evaluator.eval['precision']
        for index, category in enumerate(dataset['categories']):
            values = precision[:, :, index, 0, -1]
            values = values[values >= 0]
            result['per_class_AP'][category['name']] = float(values.mean()) if len(values) else None
    return result


def make_plots(directory: Path, summary: dict, candidates: list[dict]) -> None:
    '''绘制统一候选池的质量关系和代理 AP 对照。'''

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    folder = directory / 'figures'
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    indices = rng.choice(len(candidates), size=min(30000, len(candidates)), replace=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method, axis in zip(('sam3', 'dino', 'sgqa'), axes):
        axis.hexbin([candidates[i][f'{method}_score'] for i in indices],
                    [candidates[i]['iou'] for i in indices], gridsize=45, mincnt=1, bins='log')
        rho = summary['candidate_scores'][method]['spearman']
        axis.set(xlabel=f'{method} score', ylabel='Best GT component IoU', title=f'{method}: rho={rho:.3f}', xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout(); fig.savefig(folder / 'score_vs_iou.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, key in zip(axes, ('class_aware_component_proxy', 'class_agnostic_component_proxy')):
        axis.bar(METHODS, [summary['methods'][m][key]['AP'] * 100 for m in METHODS])
        axis.set(ylabel='Component proxy AP (%)', title=key)
        axis.tick_params(axis='x', rotation=20)
    fig.tight_layout(); fig.savefig(folder / 'component_proxy_ap.png', dpi=160); plt.close(fig)


def main() -> None:
    '''从持久化候选和每图记录汇总，支持部分结果并显式报告覆盖率。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory
    settings = json.loads((directory / 'run_config.json').read_text())
    all_rows = [json.loads(path.read_text()) for path in sorted((directory / 'images').glob('*.json'))]
    rows = [row for row in all_rows if not row['support_overlap']]
    assert rows, 'No completed non-overlapping images'
    dataset = {'info': {}, 'licenses': [],
               'images': [{'id': r['image_id'], 'file_name': r['image'], 'height': r['height'], 'width': r['width']} for r in rows],
               'annotations': [ann for row in rows for ann in row['annotations']],
               'categories': [{'id': index + 1, 'name': name} for index, name in enumerate(settings['classes'])]}
    save_json(directory / 'gt_component_proxy_coco.json', dataset)
    candidates = []
    with gzip.open(directory / 'per_candidate.csv.gz', 'wt', encoding='utf-8-sig', newline='') as table:
        fields = ['image', 'target_class', 'candidate', 'point_index', 'multimask_index', 'sam3_score',
                  'dino_score', 'sgqa_score', 'raw_cosine', 'predicted_class', 'area', 'best_component_iou',
                  'class_correct', 'class_aware_iou']
        writer = csv.DictWriter(table, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            with gzip.open(directory / 'candidates' / f'{Path(row["image"]).stem}.json.gz', 'rt') as handle:
                records = json.load(handle)['records']
            candidates.extend({**{key: r[key] for key in ('sam3_score', 'dino_score', 'sgqa_score', 'class_aware_iou')},
                               'iou': r['best_component_iou']} for r in records)
            writer.writerows({'image': row['image'], 'target_class': row['target_class'],
                              **{key: r[key] for key in fields[2:]}} for r in records)
    summary = {'subset_selection': settings.get('subset_selection', 'All configured test images'),
               'images_expected': settings['n_images'], 'images_completed': len(all_rows),
               'images_evaluated': len(rows), 'missing_images': settings['n_images'] - len(all_rows),
               'overlap_images': len(all_rows) - len(rows),
               'raw_candidates': sum(r['candidate_counts']['raw_candidates'] for r in rows),
               'retained_candidates': len(candidates), 'gt_components': len(dataset['annotations']),
               'methods': {}, 'candidate_scores': {}, 'candidate_class_aware_scores': {},
               'paired_image_differences': {}, 'per_class': {},
               'total_image_seconds': sum(r['seconds'] for r in all_rows),
               'peak_cuda_memory_gb': max(r['peak_cuda_memory_gb'] for r in all_rows),
               'pool_recall_0.5_image_mean': float(np.mean([r['metrics']['pool_recall_0.5'] for r in rows])),
               'pool_recall_0.75_image_mean': float(np.mean([r['metrics']['pool_recall_0.75'] for r in rows])),
               'metric_warning': 'All AP/AR use GT connected-region proxy annotations, not verified instance GT.'}
    for method in METHODS:
        print(f'Computing AP: {method}', flush=True)
        predictions = [prediction for row in rows for prediction in row['predictions'][method]]
        save_json(directory / f'{method}_detections.json', {'detections': predictions})
        metrics = {key.removeprefix(f'{method}_'): float(np.mean([r['metrics'][key] for r in rows]))
                   for key in rows[0]['metrics'] if key.startswith(f'{method}_')}
        metrics['class_aware_component_proxy'] = component_ap(dataset, predictions, True)
        metrics['class_agnostic_component_proxy'] = component_ap(dataset, predictions, False)
        summary['methods'][method] = metrics
        if method != 'paper_baseline':
            summary['candidate_scores'][method] = score_diagnostics(candidates, f'{method}_score')
            summary['candidate_class_aware_scores'][method] = score_diagnostics(candidates, f'{method}_score', 'class_aware_iou')
    for method in ('dino', 'sgqa', 'paper_baseline'):
        for metric in ('top1_iou', 'top100_iou', 'top100_recall_0.5'):
            summary['paired_image_differences'][f'{method}_minus_sam3_{metric}'] = paired_bootstrap([
                r['metrics'][f'{method}_{metric}'] - r['metrics'][f'sam3_{metric}'] for r in rows])
    for category in sorted({row['target_class'] for row in rows}):
        subset = [r for r in rows if r['target_class'] == category]
        summary['per_class'][category] = {'images': len(subset), **{
            method: {'top1_iou': float(np.mean([r['metrics'][f'{method}_top1_iou'] for r in subset])),
                     'AP': summary['methods'][method]['class_aware_component_proxy']['per_class_AP'][category]}
            for method in METHODS}}
    save_json(directory / 'summary.json', summary)
    write_csv(directory / 'per_image.csv', [
        {**{k: r[k] for k in ('image', 'image_id', 'target_class', 'original_class', 'components', 'candidates_retained', 'seconds')}, **r['metrics']}
        for r in rows])
    make_plots(directory, summary, candidates)
    lines = ['同候选池排序实验',
             f'{settings.get("execution_description", "GPU " + str(settings["gpu_id"]))}；完成 {len(all_rows)}/{settings["n_images"]} 张；主统计 {len(rows)} 张。',
             '统计范围：' + settings.get('subset_selection', 'All configured test images'),
             '停止记录：' + settings.get('stop_note', '见运行配置。'),
             settings.get('candidate_description', '32×32 个独立单点，每点 3 候选') + '；统一 predicted_iou > 0.4；类别无关框 NMS IoU=0.5；最多 100 个检测。',
             f'原始候选 {summary["raw_candidates"]}；过滤后 {len(candidates)}；GT 连通区域 {summary["gt_components"]}。',
             ('模型验证见 model_validation.json；复用上次 GT 框实验同一原型库。'
              if (directory / 'model_validation.json').exists() else '复用历史候选与原始模型分数；此次统计不加载模型。'),
             '', '方法：带类别代理 AP / 无类别代理 AP / Top-1 前景 IoU / Top-100 前景 IoU / 质量 Spearman']
    for method, metrics in summary['methods'].items():
        rho = summary['candidate_scores'].get(method, {}).get('spearman')
        lines.append(f'{method}: {100 * metrics["class_aware_component_proxy"]["AP"]:.3f}% / '
                     f'{100 * metrics["class_agnostic_component_proxy"]["AP"]:.3f}% / '
                     f'{100 * metrics["top1_iou"]:.3f}% / {100 * metrics["top100_iou"]:.3f}% / {rho}')
    sgqa = summary['methods']['sgqa']
    for baseline in ('sam3', 'dino', 'paper_baseline'):
        change = (sgqa['class_aware_component_proxy']['AP'] - summary['methods'][baseline]['class_aware_component_proxy']['AP']) * 100
        lines.append(f'SGQA 相比 {baseline} 的带类别连通区域代理 AP 变化：{change:+.3f} 个百分点。')
    lines.extend(['', '解释边界：',
                  '所有方法共享生成和过滤后的候选池，区别仅为 NMS 排序与最终分数；paper_baseline 用几何 NMS、语义置信度。',
                  '网格候选的生成与评分不使用 GT；GT 框对照的定位使用 GT。两者均不以真实类别筛选候选。',
                  'AP 由 COCOeval 计算，但 GT 是连通区域代理，不能宣称复现原论文 COCO 实例 AP。',
                  '图像前景并集包含背景假阳性，因此 Top-100 IoU 不能替代检测 AP。',
                  '本次使用框 IoU、类别无关 NMS；论文未明确这些细节。',
                  '更换候选方式的同时加入了统一过滤和 NMS；与旧 GT 框结果的差异不能全部归因于点提示。'])
    (directory / 'report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
