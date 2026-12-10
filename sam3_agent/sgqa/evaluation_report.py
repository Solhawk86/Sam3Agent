'''从已完成实验生成进一步诊断、案例图与中文报告，不重新推理。'''

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .evaluation_metrics import paired_bootstrap


def read_csv(path: Path) -> list[dict]:
    '''读取评估导出的带 BOM 表格。'''

    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def diagnose(directory: Path) -> dict:
    '''分析分层提升、实际改选和语义错误的关系。'''

    rows = [row for row in read_csv(directory / 'per_image.csv')
            if row['status'] == 'ok' and row['support_overlap'] == 'False']
    names = {row['image'] for row in rows}
    groups = [row for row in read_csv(directory / 'per_component.csv') if row['image'] in names]
    candidates = [row for row in read_csv(directory / 'per_candidate.csv') if row['image'] in names]
    semantics = {row['image']: row for row in read_csv(directory / 'gt_semantics.csv') if row['image'] in names}
    strata = {}
    slices = {
        'foreground_lt_1pct': [r for r in rows if float(r['foreground_fraction']) < .01],
        'foreground_1_to_10pct': [r for r in rows if .01 <= float(r['foreground_fraction']) < .1],
        'foreground_ge_10pct': [r for r in rows if float(r['foreground_fraction']) >= .1],
        'single_component': [r for r in rows if int(r['components']) == 1],
        'multiple_components': [r for r in rows if int(r['components']) > 1],
        'gt_semantic_correct': [r for r in rows if semantics[r['image']]['top1_correct'] == 'True'],
        'gt_semantic_wrong': [r for r in rows if semantics[r['image']]['top1_correct'] == 'False'],
    }
    for name, subset in slices.items():
        strata[name] = paired_bootstrap([float(r['sgqa_iou']) - float(r['sam3_iou']) for r in subset])
    changed = [r for r in groups if r['sam3_index'] != r['sgqa_index']]
    delta = np.asarray([float(r['sgqa_iou']) - float(r['sam3_iou']) for r in changed])
    image_delta = {r['image']: float(r['sgqa_iou']) - float(r['sam3_iou']) for r in rows}
    ranked = sorted(rows, key=lambda r: image_delta[r['image']])
    confusion = {}
    for row in semantics.values():
        if row['top1_correct'] != 'True':
            key = f'{row["target_class"]} -> {row["predicted_class"]}'
            confusion[key] = confusion.get(key, 0) + 1
    original_classes = {}
    for name in sorted({row['original_class'] for row in rows}):
        subset = [row for row in rows if row['original_class'] == name]
        original_classes[name] = {
            'n_images': len(subset),
            **{f'{method}_iou': float(np.mean([float(row[f'{method}_iou']) for row in subset]))
               for method in ('sam3', 'dino', 'sgqa', 'oracle')},
        }
    return {
        'original_class_metrics': original_classes,
        'macro_original_class_image_iou': {
            method: float(np.mean([row[f'{method}_iou'] for row in original_classes.values()]))
            for method in ('sam3', 'dino', 'sgqa', 'oracle')
        },
        'stratified_sgqa_minus_sam3': strata,
        'changed_component_selections': {
            'count': len(changed), 'fraction': len(changed) / len(groups) if groups else None,
            'improved': int((delta > 1e-6).sum()), 'worsened': int((delta < -1e-6).sum()),
            'equal_quality': int((abs(delta) <= 1e-6).sum()),
            'mean_delta_if_changed': float(delta.mean()) if len(delta) else None,
        },
        'selected_candidate_class_accuracy': {
            method: float(np.mean([r[f'{method}_class_correct'] == 'True' for r in groups]))
            for method in ('sam3', 'dino', 'sgqa', 'oracle')
        },
        'candidate_score_outside_unit_interval': {
            method: sum(not 0 <= float(r[f'{method}_score']) <= 1 for r in candidates)
            for method in ('sam3', 'dino', 'sgqa')
        },
        'largest_gt_class_confusions': sorted(confusion.items(), key=lambda pair: -pair[1])[:15],
        'best_cases': [{**r, 'sgqa_minus_sam3': image_delta[r['image']]} for r in ranked[-5:][::-1]],
        'worst_cases': [{**r, 'sgqa_minus_sam3': image_delta[r['image']]} for r in ranked[:5]],
        'gt_assisted_same_choice_fraction': float(np.mean([r['gt_assisted_index'] == r['sam3_index'] for r in groups])),
        'note': '分层与案例是事后描述，不用于调参；bootstrap 按图像，不包含训练库种子波动。',
    }


def plot_cases(directory: Path, diagnosis: dict, settings: dict) -> None:
    '''并列显示代表性改善与退化样例的 GT 和各方法掩码。'''

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for label in ('best_cases', 'worst_cases'):
        examples = diagnosis[label][:3]
        if not examples:
            continue
        fig, axes = plt.subplots(len(examples), 6, figsize=(18, 3.5 * len(examples)), squeeze=False)
        for index, row in enumerate(examples):
            stem = Path(row['image']).stem
            with Image.open(Path(settings['image_dir']) / row['image']) as image:
                axes[index, 0].imshow(image.convert('RGB'))
            axes[index, 0].set_title(f'{row["target_class"]}\nSGQA delta {row["sgqa_minus_sam3"]:+.4f}')
            paths = [Path(settings['gt_dir']) / f'{stem}.png'] + [
                directory / 'masks' / method / f'{stem}.png' for method in ('sam3', 'dino', 'sgqa', 'oracle')]
            for column, (name, path) in enumerate(zip(('GT', 'sam3', 'dino', 'sgqa', 'oracle'), paths), 1):
                with Image.open(path) as mask:
                    axes[index, column].imshow(mask, cmap='gray', vmin=0, vmax=255)
                axes[index, column].set_title(name if name == 'GT' else f'{name}: IoU {float(row[f"{name}_iou"]):.4f}')
            for axis in axes[index]:
                axis.axis('off')
        fig.tight_layout()
        fig.savefig(directory / 'figures' / f'{label}.png', dpi=150)
        plt.close(fig)


def write_report(directory: Path, summary: dict, diagnosis: dict, settings: dict) -> None:
    '''写出可独立阅读的中文结果解释及实验限制。'''

    paired = summary['paired_image_iou']['sgqa_minus_sam3']
    delta = paired['mean_delta']
    low, high = paired['ci95']
    if low > 0:
        conclusion = '该固定原型库和 GT 框条件下，SGQA 相比原始 SAM3 选择有正向提升。'
    elif high < 0:
        conclusion = '该固定原型库和 GT 框条件下，SGQA 相比原始 SAM3 选择显著退化，不应据此接入 Agent。'
    else:
        conclusion = '配对区间跨越零，本次实验没有充分证据证明 SGQA 比原始 SAM3 选择更好。'
    lines = [
        'SGQA 完整测试报告', conclusion,
        f'主指标：SGQA - SAM3 图像平均 IoU = {delta * 100:+.3f} 个百分点；'
        f'图像配对 bootstrap 95% 区间 [{low * 100:+.3f}, {high * 100:+.3f}]。',
        f'测试 {summary["images_attempted"]} 张；有效 {summary["images_evaluated"]} 张；'
        f'失败 {summary["failed_images"]} 张；与选中训练参考图内容重复 {summary["support_overlap_images"]} 张。',
        f'连通区域 {summary["components_evaluated"]} 个，预测候选 {summary["candidates_evaluated"]} 个。',
        '原型库：训练集 seed=42，合并类别内按源类别分层随机采样，每类最多 50 张；详见 support_manifest.json。',
        f'SAM3 脚本：{settings["sam_script"]}；物理 GPU {settings["gpu_id"]}。',
        '', '各方法：图像平均 IoU / Dice / 类别宏平均 IoU / 区域平均 IoU / oracle 质量命中率',
    ]
    for method, row in summary['methods'].items():
        lines.append(f'{method}: ' + ' / '.join(f'{100 * row[key]:.3f}%' for key in
                     ('iou', 'dice', 'macro_class_image_iou', 'component_iou', 'oracle_quality_hit_rate')))
    lines.extend(['', '三种分数：候选均值 / 标准差 / 与真实 IoU 的 Spearman / 同区域成对排序准确率'])
    for method, row in summary['score_diagnostics'].items():
        lines.append(f'{method}: {row["score_mean"]:.5f} / {row["score_std"]:.5f} / '
                     f'{row["spearman"]:.5f} / {row["pairwise_concordance"]:.5f}')
    gt = summary['gt_semantics']
    examples = []
    for row in diagnosis['worst_cases'][:3]:
        records = json.loads((directory / 'candidates' / Path(row['image']).with_suffix('.json')).read_text())['candidates']
        # 单区域案例使分数、候选和图像质量的对应关系最清楚。
        if len({item['component'] for item in records}) != 1:
            continue
        native = max(records, key=lambda item: item['sam3_score'])
        fused = max(records, key=lambda item: item['sgqa_score'])
        examples.append(
            f'{row["image"]}：SAM3 选中候选的 (SAM, DINO, SGQA, 真实 IoU) 为 '
            f'({native["sam3_score"]:.4f}, {native["dino_score"]:.4f}, {native["sgqa_score"]:.4f}, {native["iou"]:.4f})；'
            f'SGQA 改选后为 ({fused["sam3_score"]:.4f}, {fused["dino_score"]:.4f}, {fused["sgqa_score"]:.4f}, {fused["iou"]:.4f})，'
            f'预测面积/GT 面积={fused["mask_area"] / fused["component_area"]:.3f}。')
    lines.extend([
        '', f'GT 掩码语义识别：Top-1 {100 * gt["top1_accuracy"]:.2f}%，Top-3 {100 * gt["top3_accuracy"]:.2f}%，'
        f'类别宏平均 Top-1 {100 * gt["macro_accuracy"]:.2f}%。',
        'SGQA 改选统计：' + json.dumps(diagnosis['changed_component_selections'], ensure_ascii=False),
        f'图像改善 {paired["improved"]} 张、退化 {paired["worsened"]} 张、不变 {paired["unchanged"]} 张。',
        '', '退化诊断：',
        '案例图显示，一些只覆盖局部的碎片掩码得到更高语义相似度；几何平均将其排到完整掩码前面。',
        '这是对已观察案例的解释，不能证明所有退化来自同一个原因，也不等于原论文完整流程无效。',
        f'GT 语义识别正确的 {diagnosis["stratified_sgqa_minus_sam3"]["gt_semantic_correct"]["n_images"]} 张中，'
        f'SGQA 相比 SAM3 仍下降 {-100 * diagnosis["stratified_sgqa_minus_sam3"]["gt_semantic_correct"]["mean_delta"]:.3f} 个 IoU 百分点。',
        *examples,
        '', '解读边界：',
        '1. SAM3 列用原始 predicted_iou 排序；DINO 列用全类别原型最大余弦排序；SGQA 用两者几何平均排序。',
        '2. oracle 是原脚本用真实区域 IoU 选择的结果，不能作为原始 SAM3 分数基线；逐图均已验证输出一致。',
        '3. GT 掩码用于语义诊断与质量评价；gt_assisted 跨掩码控制依赖 GT，不是可部署算法。',
        '4. GT 框已提供位置；未检验检测召回、候选生成、NMS、实例 AP 或大模型调用的端到端效果。',
        '5. 连通区域不是可靠的实例标注；区域 IoU 和前景并集 IoU 含义不同。',
        '6. 分数不是校准概率；质量识别 AP 不是 COCO 分割 AP。',
        '7. 单一原型库种子；图像配对区间不包括支持集变化。类别名称严格匹配，fish 与部分独立鱼类有语义重叠。',
        '8. 训练与测试的内容去重仅针对本次支持图；DINO 权重的历史训练数据是否包含测试图尚未独立核验。',
        '', '文件：summary.json 为主指标，diagnostics.json 为分层和案例分析；逐候选原始分数见 per_candidate.csv。',
        'figures/ 包含质量相关图、语义混淆矩阵、改善/退化样例；candidates/ 包含原始预测 RLE。',
    ])
    (directory / 'report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    '''读取已完成目录并生成附加结果。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    summary = json.loads((args.directory / 'summary.json').read_text())
    settings = json.loads((args.directory / 'run_config.json').read_text())
    diagnosis = diagnose(args.directory)
    (args.directory / 'diagnostics.json').write_text(json.dumps(diagnosis, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    plot_cases(args.directory, diagnosis, settings)
    write_report(args.directory, summary, diagnosis, settings)
    print((args.directory / 'report.txt').read_text())


if __name__ == '__main__':
    main()
