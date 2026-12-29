'''复用 SAM3 GT 框上界脚本，离线比较 SAM3、DINO 与 SGQA。'''

import argparse
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils

from ..datasets.labels import extract_label
from .__main__ import write_json
from .config import load_config, load_label_rule
from .encoder import MASFeatureEncoder, file_sha256
from .evaluation_metrics import METHODS, mask_metrics, save_plots, summarize, write_csv
from .memory import build_memory
from .sampling import sample_support
from .scoring import SGQAScorer


def load_sam_script(path: Path) -> ModuleType:
    '''导入用户指定脚本并保留其模型、组件与候选生成逻辑。'''

    spec = importlib.util.spec_from_file_location('sgqa_gt_box_reference', path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def capture_candidates(script: ModuleType, model: Any, processor: Any, image: Image.Image,
                       labels: np.ndarray, components: list, batch_size: int) -> tuple[np.ndarray, list]:
    '''调用原脚本推理函数，旁路保存其 oracle 选择前的全部候选。'''

    captured = []
    original = script.choose_oracle_candidate

    def capture(masks, scores, target):
        '''保存原始掩码分数配对，并原样调用脚本的 oracle 选择。'''

        captured.append((masks, scores))
        return original(masks, scores, target)

    script.choose_oracle_candidate = capture
    try:
        oracle_union = script.segment_image(model, processor, image, labels, components, batch_size)
    finally:
        script.choose_oracle_candidate = original
    if len(captured) != len(components):
        raise ValueError('Captured candidate groups do not match GT box prompts')
    return oracle_union, captured


def semantic_record(scores: torch.Tensor, classes: list[str], target: str) -> dict:
    '''记录语义 Top-1、Top-3 与真实类别分数，不参与模型选择。'''

    order = torch.argsort(scores, descending=True, stable=True).tolist()
    top3 = [classes[index] for index in order[:3]]
    return {
        'predicted_class': top3[0], 'top1_cosine': float(scores[order[0]]),
        'top1_correct': top3[0] == target, 'top3_correct': target in top3,
        'top3_classes': '|'.join(top3),
        'true_class_cosine': float(scores[classes.index(target)]),
        'top1_top2_margin': float(scores[order[0]] - scores[order[1]]),
    }


def evaluate_image(script: ModuleType, model: Any, processor: Any, scorer: SGQAScorer,
                   image_path: Path, gt_path: Path, target: str, original_class: str,
                   output_dir: Path, overlap: bool, batch_size: int) -> tuple[dict, list, list, dict]:
    '''评价同一图像的 GT 语义及同候选池选择后的前景并集。'''

    started = time.perf_counter()
    with Image.open(image_path) as opened:
        image = opened.convert('RGB')
    gt = script.load_binary_gt(gt_path, image.size)
    labels, components = script.extract_components(gt)
    if not gt.any() or not components:
        raise ValueError('No foreground component meets the reference script minimum area')
    common = {'image': image_path.name, 'target_class': target,
              'original_class': original_class, 'support_overlap': overlap}
    semantic_start = time.perf_counter()
    gt_scores = scorer.semantic_scores(image_path, [gt])[0]
    gt_record = {**common, **semantic_record(gt_scores, scorer.bank.classes, target)}
    gt_record['foreground_fraction'] = float(gt.mean())
    gt_record['note'] = 'GT mask semantic diagnostic; no SAM predicted IoU assigned to GT'
    torch.cuda.synchronize()
    dino_image_seconds = time.perf_counter() - semantic_start
    sam_start = time.perf_counter()
    retry = False
    try:
        oracle, groups = capture_candidates(script, model, processor, image, labels, components, batch_size)
    except torch.cuda.OutOfMemoryError:
        if batch_size == 1:
            raise
        torch.cuda.empty_cache()
        retry = True
        oracle, groups = capture_candidates(script, model, processor, image, labels, components, 1)
    torch.cuda.synchronize()
    sam_seconds = time.perf_counter() - sam_start
    scoring_start = time.perf_counter()
    unions = {method: np.zeros_like(gt) for method in METHODS}
    candidate_rows, group_rows, stored = [], [], []
    for component, (masks, native_scores) in zip(components, groups):
        component_gt = labels == component.label_id
        gt_semantic = scorer.semantic_scores(image_path, [component_gt])[0]
        gt_class = semantic_record(gt_semantic, scorer.bank.classes, target)
        gt_sem = min(1.0, max(0.0, float(gt_semantic.max())))
        pool = []
        for index, (mask, native) in enumerate(zip(masks, native_scores)):
            empty = not mask.any()
            if not np.isfinite(native):
                raise ValueError('SAM3 returned a non-finite predicted IoU')
            if empty:
                # 空掩码保留在固定候选池，语义分数为零并单独计数。
                dino_score, fused, predicted, raw_cosine = 0.0, 0.0, '', None
            else:
                quality = scorer.score(image_path, [mask], [float(native)], 'predicted_iou')[0]
                dino_score, fused = quality.semantic_score, quality.fusion_score
                predicted, raw_cosine = quality.best_class, quality.raw_cosine
            row = {
                **common, 'component': component.label_id, 'candidate': index,
                'component_area': component.area, 'mask_area': int(mask.sum()),
                'sam3_score': float(native), 'dino_score': dino_score, 'raw_cosine': raw_cosine,
                'sgqa_score': fused, 'score_source': 'predicted_iou',
                'predicted_class': predicted, 'class_correct': predicted == target,
                'empty_mask': empty, 'gt_dino_score': gt_sem,
                'gt_assisted_score': float(np.sqrt(gt_sem * np.clip(native, 0, 1))),
                **mask_metrics(mask, component_gt),
            }
            pool.append(row)
            rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
            stored.append({**row, 'rle': {'size': list(mask.shape), 'counts': rle['counts'].decode()},
                           'gt_box_xyxy': list(component.box_xyxy)})
        indices = {method: int(np.argmax([row[f'{method}_score'] for row in pool]))
                   for method in ('sam3', 'dino', 'sgqa', 'gt_assisted')}
        ious = np.asarray([row['iou'] for row in pool])
        ties = np.flatnonzero(np.isclose(ious, ious.max(), rtol=0, atol=1e-12))
        indices['oracle'] = int(ties[np.argmax(native_scores[ties])])
        group = {**common, 'component': component.label_id, 'area': component.area,
                 'gt_predicted_class': gt_class['predicted_class'], 'gt_dino_score': gt_sem,
                 'gt_class_correct': gt_class['top1_correct'],
                 'candidate_records': pool}
        for method, index in indices.items():
            unions[method] |= masks[index]
            group[f'{method}_index'] = index
            group[f'{method}_iou'] = pool[index]['iou']
            group[f'{method}_class_correct'] = pool[index]['class_correct']
        candidate_rows.extend(pool)
        group_rows.append(group)
    if not np.array_equal(unions['oracle'], oracle):
        raise AssertionError('Reconstructed oracle differs from the reference script output')
    record = {
        **common, 'status': 'ok', 'height': gt.shape[0], 'width': gt.shape[1],
        'foreground_fraction': float(gt.mean()), 'components': len(components),
        'ignored_gt_pixels': int(gt.sum()) - sum(c.area for c in components),
        'dino_image_seconds': dino_image_seconds, 'sam_seconds': sam_seconds,
        'scoring_seconds': time.perf_counter() - scoring_start, 'oom_retry_batch1': retry,
    }
    for method, mask in unions.items():
        record.update({f'{method}_{key}': value for key, value in mask_metrics(mask, gt).items()})
        folder = output_dir / 'masks' / method
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / f'{image_path.stem}.png')
    write_json(output_dir / 'candidates' / f'{image_path.stem}.json', {
        'image_path': str(image_path), 'gt_path': str(gt_path),
        'component_min_area': script.DEFAULT_MIN_COMPONENT_AREA, 'candidates': stored,
    })
    record['elapsed_seconds'] = time.perf_counter() - started
    return record, candidate_rows, group_rows, gt_record


def main(argv: list[str] | None = None) -> None:
    '''新建训练参考库并运行完整 GT 框对照，所有产物写入指定目录。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sam-script', type=Path, default=Path('/data/hong/sam3_agent/sam3/scripts/gt_box_image_upper_bound.py'))
    parser.add_argument('--image-dir', type=Path)
    parser.add_argument('--gt-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path('/data/hong/sam3_agent/sam3.pt'))
    parser.add_argument('--gpu-id', type=int, default=3)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--box-batch-size', type=int, default=8)
    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    args.image_dir = args.image_dir or Path(config['data']['test_image_dir'])
    args.gt_dir = args.gt_dir or Path(config['data']['test_mask_dir'])
    config['encoder']['device'] = f'cuda:{args.gpu_id}'
    torch.set_num_threads(config.get('cpu_threads', 4))
    torch.cuda.set_device(args.gpu_id)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    label_rule = load_label_rule(config['data']['dataset'])
    data = config['data']
    manifest = sample_support(data['image_dir'], data['mask_dir'], label_rule,
                              class_mapping=data['class_mapping'], shots=data['shots_per_class'], seed=data['seed'])
    print(f'Building a new bank from {len(manifest["samples"])} training images on GPU {args.gpu_id}', flush=True)
    start = time.perf_counter()
    encoder = MASFeatureEncoder(config['encoder'])
    bank = build_memory(manifest, encoder, clusters_per_class=config['memory']['clusters_per_class'],
                        seed=data['seed'], progress=print)
    bank.save(output_dir / 'prototypes.pt')
    write_json(output_dir / 'support_manifest.json', bank.metadata['support'])
    bank_seconds = time.perf_counter() - start
    scorer = SGQAScorer(encoder, bank)
    support_hashes = {row['image_sha256'] for row in bank.metadata['support']['samples']}
    script = load_sam_script(args.sam_script.resolve())
    images = script.list_images(args.image_dir.resolve(), 0, args.limit)
    if not images:
        raise ValueError('No test images')
    settings = {
        'config': config, 'sam_script': str(args.sam_script.resolve()),
        'sam_script_sha256': file_sha256(args.sam_script),
        'sam_checkpoint': str(args.checkpoint), 'gpu_id': args.gpu_id,
        'gpu_name': torch.cuda.get_device_name(args.gpu_id), 'bank_seconds': bank_seconds,
        'image_dir': str(args.image_dir.resolve()), 'gt_dir': str(args.gt_dir.resolve()),
        'n_images': len(images), 'box_batch_size': args.box_batch_size,
        'min_component_area': script.DEFAULT_MIN_COMPONENT_AREA,
        'interpretation': {
            'primary': 'Three real SAM3 masks per GT-derived component box; all methods share the same pool.',
            'oracle': 'GT component IoU selects a candidate, exactly as the reference script. This is not the SAM score baseline.',
            'gt_assisted': 'GT component DINO semantic score fused with each SAM prediction score; cross-mask oracle diagnostic only.',
            'gt_masks': 'Used to test semantic matching and measure quality, never to select sam3/dino/sgqa outputs.',
            'component_labels': 'Connected regions are prompt regions, not verified object instance annotations.',
            'score_thresholds': 'No fitted rejection thresholds or score tuning on the test set.',
            'macro_accuracy': 'Strict mapped class labels; fish and named fish categories overlap semantically.',
        },
    }
    write_json(output_dir / 'run_config.json', settings)
    print(f'Loading reference SAM3 script; testing {len(images)} images', flush=True)
    start = time.perf_counter()
    model, processor = script.build_model(args.checkpoint.resolve(), args.gpu_id)
    sam_startup_seconds = time.perf_counter() - start
    image_rows, candidate_rows, group_rows, gt_rows = [], [], [], []
    evaluation_start = time.perf_counter()
    for index, image_path in enumerate(images, 1):
        try:
            original = extract_label(image_path, label_rule).lower()
            target = data['class_mapping'].get(original, original)
            if target not in bank.classes:
                raise ValueError(f'Test class is absent from bank: {target}')
            overlap = file_sha256(image_path) in support_hashes
            row, candidates, groups, gt = evaluate_image(
                script, model, processor, scorer, image_path,
                args.gt_dir / f'{image_path.stem}.png', target, original,
                output_dir, overlap, args.box_batch_size,
            )
            image_rows.append(row); candidate_rows.extend(candidates); group_rows.extend(groups); gt_rows.append(gt)
            print(f'[{index}/{len(images)}] {image_path.name} IoU sam={row["sam3_iou"]:.4f} '
                  f'dino={row["dino_iou"]:.4f} sgqa={row["sgqa_iou"]:.4f} oracle={row["oracle_iou"]:.4f}', flush=True)
        except Exception as error:
            traceback.print_exc()
            image_rows.append({'image': image_path.name, 'status': 'error', 'error': str(error), 'support_overlap': False})
            print(f'[{index}/{len(images)}] FAILED {image_path.name}: {error}', flush=True)
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
        with (output_dir / 'progress.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(image_rows[-1], ensure_ascii=False, allow_nan=False) + '\n')
    summary = summarize(image_rows, candidate_rows, group_rows, gt_rows)
    summary['timing'] = {
        'bank_build_seconds': bank_seconds, 'sam_startup_seconds': sam_startup_seconds,
        'evaluation_seconds': time.perf_counter() - evaluation_start,
        **{key: float(sum(row.get(key, 0) for row in image_rows)) for key in
           ('sam_seconds', 'dino_image_seconds', 'scoring_seconds')},
        'peak_cuda_memory_gb': torch.cuda.max_memory_allocated(args.gpu_id) / 1024**3,
    }
    write_json(output_dir / 'summary.json', summary)
    write_csv(output_dir / 'per_image.csv', image_rows)
    write_csv(output_dir / 'per_candidate.csv', candidate_rows)
    write_csv(output_dir / 'per_component.csv', [{k: v for k, v in row.items() if k != 'candidate_records'} for row in group_rows])
    write_csv(output_dir / 'gt_semantics.csv', gt_rows)
    write_csv(output_dir / 'per_class.csv', [{'class_name': key, **value} for key, value in summary['per_class'].items()])
    clean_names = {row['image'] for row in image_rows if row['status'] == 'ok' and not row['support_overlap']}
    save_plots(output_dir / 'figures', image_rows,
               [row for row in candidate_rows if row['image'] in clean_names], gt_rows, bank.classes)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    print(f'Results: {output_dir}', flush=True)


if __name__ == '__main__':
    main()
