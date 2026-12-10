'''GT 框对照实验的离线统计，不向模型提供真实质量。'''

import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr


METHODS = ('sam3', 'dino', 'sgqa', 'oracle', 'gt_assisted')


def mask_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    '''计算二值掩码的重叠、误分与漏分指标。'''

    p, t = np.asarray(prediction, dtype=bool), np.asarray(target, dtype=bool)
    if p.shape != t.shape:
        raise ValueError('Prediction/target shapes differ')
    tp = int((p & t).sum())
    fp, fn = int((p & ~t).sum()), int((~p & t).sum())
    union = tp + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        'iou': tp / union if union else 1.0,
        'dice': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        'precision': precision, 'recall': recall,
        'miss_fraction': 1 - recall,
        'leakage_fraction': fp / (tp + fp) if tp + fp else 0.0,
        'pixel_error': (fp + fn) / p.size,
        'tp': tp, 'fp': fp, 'fn': fn,
    }


def write_csv(path: Path, records: list[dict]) -> None:
    '''以稳定字段顺序导出逐候选或逐图记录。'''

    if not records:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def paired_bootstrap(differences: list[float], seed: int = 42) -> dict:
    '''按图像配对自助抽样估计平均提升的区间，不混淆候选独立性。'''

    x = np.asarray(differences, dtype=float)
    if not len(x):
        return {'mean_delta': None, 'ci95': None, 'n_images': 0}
    rng = np.random.default_rng(seed)
    values = [float(rng.choice(x, size=len(x), replace=True).mean()) for _ in range(2000)]
    return {
        'mean_delta': float(x.mean()), 'ci95': np.quantile(values, [.025, .975]).tolist(),
        'n_images': len(x), 'improved': int((x > 1e-6).sum()),
        'worsened': int((x < -1e-6).sum()), 'unchanged': int((abs(x) <= 1e-6).sum()),
    }


def score_diagnostics(records: list[dict], score_key: str, iou_key: str = 'iou') -> dict:
    '''计算分数与真实质量的相关性及阈值识别能力，AP 不是分割 AP。'''

    score = np.asarray([row[score_key] for row in records], dtype=float)
    quality = np.asarray([row[iou_key] for row in records], dtype=float)
    result = {'count': len(score)}
    if not len(score):
        return result
    result.update({
        'score_mean': float(score.mean()), 'score_std': float(score.std()),
        'score_quantiles': np.quantile(score, [0, .1, .5, .9, 1]).tolist(),
        'mae_to_true_iou': float(np.abs(score - quality).mean()),
        'rmse_to_true_iou': float(np.sqrt(np.mean((score - quality) ** 2))),
        'spearman': float(spearmanr(score, quality).statistic)
        if np.ptp(score) and np.ptp(quality) else None,
    })
    for threshold in (.5, .75):
        labels = quality >= threshold
        positives, negatives = int(labels.sum()), int((~labels).sum())
        auc, ap = None, None
        if positives and negatives:
            ranks = rankdata(score)
            auc = float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))
        if positives:
            order = np.argsort(-score, kind='stable')
            sorted_score, sorted_labels = score[order], labels[order]
            ends = np.r_[np.flatnonzero(np.diff(sorted_score)), len(score) - 1]
            tp = np.cumsum(sorted_labels)[ends]
            recall, precision = tp / positives, tp / (ends + 1)
            ap = float(np.sum(np.diff(np.r_[0, recall]) * precision))
        result[f'iou_ge_{threshold}'] = {
            'positive_count': positives, 'auroc': auc, 'quality_detection_ap': ap,
        }
    bins = []
    for index in range(10):
        low, high = index / 10, (index + 1) / 10
        selected = (score >= low) & (score < high if index < 9 else score <= high)
        if selected.any():
            bins.append({'lower': low, 'upper': high, 'count': int(selected.sum()),
                         'mean_score': float(score[selected].mean()),
                         'mean_true_iou': float(quality[selected].mean())})
    result['quality_bins'] = bins
    return result


def summarize(images: list[dict], candidates: list[dict], groups: list[dict], gt_rows: list[dict]) -> dict:
    '''汇总同候选池的排序、前景并集、类别匹配和配对比较。'''

    clean = [row for row in images if row['status'] == 'ok' and not row['support_overlap']]
    names = {row['image'] for row in clean}
    cs = [row for row in candidates if row['image'] in names]
    gs = [row for row in groups if row['image'] in names]
    gr = [row for row in gt_rows if row['image'] in names]
    classes = sorted({row['target_class'] for row in clean})
    summary = {
        'images_attempted': len(images), 'images_evaluated': len(clean),
        'failed_images': sum(row['status'] != 'ok' for row in images),
        'support_overlap_images': sum(row.get('support_overlap', False) for row in images),
        'components_evaluated': len(gs), 'candidates_evaluated': len(cs),
        'evaluation_classes': classes,
        'methods': {}, 'per_class': {}, 'paired_image_iou': {}, 'score_diagnostics': {},
    }
    if not clean:
        return summary
    for method in METHODS:
        selected = {key: float(np.mean([row[f'{method}_{key}'] for row in clean]))
                    for key in ('iou', 'dice', 'precision', 'recall', 'miss_fraction', 'leakage_fraction', 'pixel_error')}
        selected['image_iou_median'] = float(np.median([row[f'{method}_iou'] for row in clean]))
        selected['image_iou_ge_0.5'] = float(np.mean([row[f'{method}_iou'] >= .5 for row in clean]))
        selected['image_iou_ge_0.75'] = float(np.mean([row[f'{method}_iou'] >= .75 for row in clean]))
        selected['component_iou'] = float(np.mean([row[f'{method}_iou'] for row in gs])) if gs else None
        selected['component_oracle_regret'] = float(np.mean([row['oracle_iou'] - row[f'{method}_iou'] for row in gs])) if gs else None
        selected['oracle_quality_hit_rate'] = float(np.mean([abs(row['oracle_iou'] - row[f'{method}_iou']) <= 1e-12 for row in gs])) if gs else None
        summary['methods'][method] = selected
    for name in classes:
        subset = [row for row in clean if row['target_class'] == name]
        truth = [row for row in gr if row['target_class'] == name]
        summary['per_class'][name] = {
            'n_images': len(subset), 'gt_top1_accuracy': float(np.mean([row['top1_correct'] for row in truth])),
            **{f'{method}_iou': float(np.mean([row[f'{method}_iou'] for row in subset])) for method in METHODS},
        }
    summary['gt_semantics'] = {
        'top1_accuracy': float(np.mean([row['top1_correct'] for row in gr])),
        'top3_accuracy': float(np.mean([row['top3_correct'] for row in gr])),
        'macro_accuracy': float(np.mean([row['gt_top1_accuracy'] for row in summary['per_class'].values()])),
        'mean_true_class_cosine': float(np.mean([row['true_class_cosine'] for row in gr])),
        'mean_top1_cosine': float(np.mean([row['top1_cosine'] for row in gr])),
    }
    for method in ('dino', 'sgqa', 'gt_assisted'):
        summary['paired_image_iou'][f'{method}_minus_sam3'] = paired_bootstrap(
            [row[f'{method}_iou'] - row['sam3_iou'] for row in clean])
    summary['paired_image_iou']['sgqa_minus_dino'] = paired_bootstrap(
        [row['sgqa_iou'] - row['dino_iou'] for row in clean])
    for method in ('sam3', 'dino', 'sgqa'):
        summary['score_diagnostics'][method] = score_diagnostics(cs, f'{method}_score')
        pairs, correct, ties = 0, 0, 0
        group_correlations = []
        for group in gs:
            pool = group['candidate_records']
            x = [r[f'{method}_score'] for r in pool]
            y = [r['iou'] for r in pool]
            if np.ptp(x) and np.ptp(y):
                group_correlations.append(float(spearmanr(x, y).statistic))
            for i in range(len(pool)):
                for j in range(i):
                    delta = y[i] - y[j]
                    if abs(delta) <= 1e-12:
                        continue
                    pairs += 1
                    score_delta = x[i] - x[j]
                    ties += int(abs(score_delta) <= 1e-12)
                    correct += int(score_delta * delta > 0 and abs(score_delta) > 1e-12)
        summary['score_diagnostics'][method].update({
            'within_component_pairs': pairs,
            'pairwise_concordance': (correct + .5 * ties) / pairs if pairs else None,
            'mean_within_component_spearman': float(np.mean(group_correlations)) if group_correlations else None,
        })
    summary['candidate_pool'] = {
        'oracle_component_iou_ge_0.5': float(np.mean([row['oracle_iou'] >= .5 for row in gs])) if gs else None,
        'oracle_component_iou_ge_0.75': float(np.mean([row['oracle_iou'] >= .75 for row in gs])) if gs else None,
        'sam3_sgqa_same_choice_rate': float(np.mean([row['sam3_index'] == row['sgqa_index'] for row in gs])) if gs else None,
        'mean_candidate_class_accuracy': float(np.mean([row['class_correct'] for row in cs])) if cs else None,
        'empty_candidates': sum(row['empty_mask'] for row in cs),
    }
    for method in METHODS:
        summary['methods'][method]['macro_class_image_iou'] = float(np.mean([
            row[f'{method}_iou'] for row in summary['per_class'].values()]))
    return summary


def save_plots(directory: Path, images: list[dict], candidates: list[dict], gt_rows: list[dict], classes: list[str]) -> None:
    '''输出真实质量散点、选择效果与 GT 类别混淆图。'''

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, method in zip(axes, ('sam3', 'dino', 'sgqa')):
        axis.scatter([r[f'{method}_score'] for r in candidates], [r['iou'] for r in candidates], s=3, alpha=.25)
        axis.set(xlabel=f'{method} score', ylabel='IoU against prompted GT component', title=method, xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout(); fig.savefig(directory / 'score_vs_iou.png', dpi=160); plt.close(fig)
    clean = [r for r in images if r['status'] == 'ok' and not r['support_overlap']]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, method in zip(axes, ('dino', 'sgqa')):
        axis.scatter([r['sam3_iou'] for r in clean], [r[f'{method}_iou'] for r in clean], s=5, alpha=.4)
        axis.plot([0, 1], [0, 1], '--', color='gray')
        axis.set(xlabel='SAM3 selection image IoU', ylabel=f'{method} selection image IoU', xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout(); fig.savefig(directory / 'selection_comparison.png', dpi=160); plt.close(fig)
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for row in gt_rows:
        if not row['support_overlap']:
            confusion[classes.index(row['target_class']), classes.index(row['predicted_class'])] += 1
    fig, axis = plt.subplots(figsize=(12, 11))
    axis.imshow(confusion, cmap='Blues')
    axis.set_xticks(range(len(classes)), classes, rotation=90)
    axis.set_yticks(range(len(classes)), classes)
    axis.set(xlabel='Predicted class', ylabel='GT mapped class', title='GT foreground semantic matching (counts)')
    for i, j in zip(*np.nonzero(confusion)):
        axis.text(j, i, str(confusion[i, j]), ha='center', va='center', fontsize=7,
                  color='white' if confusion[i, j] > max(1, confusion.max()/2) else 'black')
    fig.tight_layout(); fig.savefig(directory / 'gt_confusion.png', dpi=160); plt.close(fig)
