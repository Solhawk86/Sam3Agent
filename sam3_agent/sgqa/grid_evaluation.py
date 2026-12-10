'''在同一全图网格候选池上比较几何、语义和 SGQA 排序。'''

import argparse
import gzip
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils

from ..batch.prompts import extract_prompt
from .config import load_config, load_prompt_config
from .encoder import MASFeatureEncoder, file_sha256
from .evaluation_metrics import mask_metrics
from .grid_candidates import generate_pool, ranked_box_nms, point_grid, predict_inst_bool
from .gt_box_evaluation import load_sam_script
from .memory import PrototypeBank
from .scoring import SGQAScorer

METHODS = ('sam3', 'dino', 'sgqa', 'paper_baseline')


def save_json(path: Path, value: dict) -> None:
    '''原子写入完整记录，便于长实验在图像边界续跑。'''

    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def evaluate_pool(records: list[dict], gt: np.ndarray, labels: np.ndarray, components: list,
                  target: str, classes: list[str], image_id: int, output: Path, stem: str) -> dict:
    '''生成模型选择后的质量统计及连通区域代理 COCO 标注，不用 GT 排序。'''

    targets = [mask_utils.encode(np.asfortranarray((labels == component.label_id).astype(np.uint8)))
               for component in components]
    matrix = mask_utils.iou([r['rle'] for r in records], targets, [0] * len(targets)) if records else np.zeros((0, len(targets)))
    best = matrix.max(1) if len(records) else np.zeros(0)
    annotations = []
    for component, rle in zip(components, targets):
        annotations.append({'id': image_id * 100000 + component.label_id, 'image_id': image_id,
                            'category_id': classes.index(target) + 1, 'iscrowd': 0,
                            'area': int(component.area), 'bbox': mask_utils.toBbox(rle).tolist(),
                            'segmentation': {'size': list(gt.shape), 'counts': rle['counts'].decode()}})
    for index, row in enumerate(records):
        row['best_component_iou'] = float(best[index])
        row['class_correct'] = row['predicted_class'] == target
        row['class_aware_iou'] = float(best[index]) if row['class_correct'] else 0.0
    selected = {method: ranked_box_nms(records, method) for method in ('sam3', 'dino', 'sgqa')}
    selected['paper_baseline'] = sorted(selected['sam3'], key=lambda index: -records[index]['dino_score'])
    row, predictions = {}, {}
    for method in METHODS:
        indices = selected[method]
        confidence = 'dino' if method == 'paper_baseline' else method
        predictions[method] = [
            {'image_id': image_id, 'category_id': classes.index(records[i]['predicted_class']) + 1,
             'score': records[i][f'{confidence}_score'], 'segmentation': records[i]['rle']}
            for i in indices]
        row[f'{method}_selected_count'] = len(indices)
        row[f'{method}_top1_component_iou'] = float(best[indices[0]]) if indices else 0.0
        row[f'{method}_top1_class_correct'] = records[indices[0]]['class_correct'] if indices else False
        union = np.zeros_like(gt)
        previous = 0
        for k in (1, 5, 10, 100):
            subset = indices[:k]
            for index in subset[previous:]:
                union |= mask_utils.decode(records[index]['rle']).astype(bool)
            previous = len(subset)
            row.update({f'{method}_top{k}_{name}': value for name, value in mask_metrics(union, gt).items()})
            matched = matrix[subset].max(0) if subset else np.zeros(len(components))
            for threshold in (.5, .75):
                row[f'{method}_top{k}_recall_{threshold}'] = float((matched >= threshold).mean())
            if k in (1, 100) and method != 'paper_baseline':
                folder = output / 'masks' / f'{method}_top{k}'
                folder.mkdir(parents=True, exist_ok=True)
                Image.fromarray(union.astype(np.uint8) * 255).save(folder / f'{stem}.png')
    matched = matrix.max(0) if len(records) else np.zeros(len(components))
    row['pool_recall_0.5'] = float((matched >= .5).mean())
    row['pool_recall_0.75'] = float((matched >= .75).mean())
    row['pool_oracle_mean_component_iou'] = float(matched.mean())
    return {'metrics': row, 'annotations': annotations, 'predictions': predictions,
            'selected_indices': selected}


def main() -> None:
    '''验证模型检查记录后，在固定支持库和统一后处理条件下执行网格实验。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='sgqa_config.yaml')
    parser.add_argument('--gpu-id', type=int, default=1)
    parser.add_argument('--bank', type=Path, default=Path('result/sgqa_gt_box_eval_20261020/prototypes.pt'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for folder in ('images', 'candidates'):
        (output / folder).mkdir(exist_ok=True)
    validation = json.loads(args.validation.read_text())
    assert validation['status'] == 'passed' and validation['device'] == f'cuda:{args.gpu_id}'
    config = load_config(args.config)
    config['encoder']['device'] = f'cuda:{args.gpu_id}'
    torch.set_num_threads(4)
    torch.cuda.set_device(args.gpu_id)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    encoder = MASFeatureEncoder(config['encoder'])
    bank = PrototypeBank.load(args.bank)
    scorer = SGQAScorer(encoder, bank)
    assert encoder.fingerprint == validation['encoder_fingerprint']
    reference = Path('/data/hong/sam3_agent/sam3/scripts/gt_box_image_upper_bound.py')
    script = load_sam_script(reference)
    image_dir = Path('/data/hong/sam3_agent/MAS3K_new/test/Image')
    gt_dir = Path('/data/hong/sam3_agent/MAS3K_new/test/binary_label')
    images = script.list_images(image_dir, 0, args.limit)
    settings = {
        'gpu_id': args.gpu_id, 'bank_path': str(args.bank.resolve()), 'bank_sha256': file_sha256(args.bank),
        'encoder_fingerprint': encoder.fingerprint, 'config': config, 'n_images': len(images),
        'sam_checkpoint': '/data/hong/sam3_agent/sam3.pt', 'sam_loader': str(reference),
        'sam_loader_sha256': file_sha256(reference), 'grid_side': 32, 'masks_per_point': 3,
        'predicted_iou_filter': '> 0.4', 'nms': 'class-agnostic box IoU', 'nms_threshold': .5,
        'max_detections': 100, 'batch_size': args.batch_size, 'image_dir': str(image_dir), 'gt_dir': str(gt_dir),
        'gt_min_component_area': 10, 'classes': bank.classes,
        'method_definitions': {'sam3': 'SAM3 score for NMS and confidence',
                               'dino': 'DINO score for NMS and confidence',
                               'sgqa': 'SGQA score for NMS and confidence',
                               'paper_baseline': 'SAM3 score for NMS; DINO score for confidence'},
        'limitations': ['GT connected regions are proxy instances; AP is not verified instance AP.',
                       'Paper does not specify NMS box/mask or class handling; all methods use the same explicit box NMS.',
                       'No stability filter, crop layers, target-label prefilter or test-set threshold tuning.'],
    }
    if (output / 'run_config.json').exists():
        assert args.resume, 'Output already has a run; use --resume'
        old = json.loads((output / 'run_config.json').read_text())
        assert old == settings, 'Resume settings changed'
    else:
        save_json(output / 'run_config.json', settings)
    prompt_config = load_prompt_config(config['data']['prompt_config'])
    support_hashes = {row['image_sha256'] for row in bank.metadata['support']['samples']}
    print(f'Loading SAM3 on GPU {args.gpu_id}; {len(images)} images, 1024 points/image', flush=True)
    model, processor = script.build_model(Path(settings['sam_checkpoint']), args.gpu_id)
    checked_batch = False
    for image_id, path in enumerate(images, 1):
        record_path = output / 'images' / f'{path.stem}.json'
        if args.resume and record_path.exists():
            continue
        start = time.perf_counter()
        try:
            with Image.open(path) as opened:
                image = opened.convert('RGB')
            original = extract_prompt(path, prompt_config).lower()
            target = config['data']['class_mapping'].get(original, original)
            features, _ = encoder.extract(path)
            if not checked_batch:
                points = point_grid(image.width, image.height)[:4]
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    state = processor.set_image(image)
                    standard, standard_scores, _ = model.predict_inst(
                        state, point_coords=points[:, None, :], point_labels=np.ones((4, 1), dtype=np.int32),
                        box=None, multimask_output=True, return_logits=False)
                    optimized, optimized_scores = predict_inst_bool(model, state, points)
                assert np.array_equal(standard.astype(bool), optimized)
                assert np.array_equal(standard_scores, optimized_scores)
                save_json(output / 'sam_bool_transfer_check.json', {
                    'status': 'passed', 'masks_pixel_identical': True, 'scores_exactly_identical': True,
                    'n_prompts': 4, 'n_masks': 12})
            pool, counts = generate_pool(model, processor, image, features, bank, batch_size=args.batch_size)
            if not checked_batch and pool:
                subset = pool[:3] + pool[-3:]
                actual = scorer.score(path, [mask_utils.decode(r['rle']) for r in subset],
                                      [r['sam3_score'] for r in subset], 'predicted_iou')
                difference = max(abs(r['dino_score'] - q.semantic_score) for r, q in zip(subset, actual))
                assert difference < 2e-6 and all(r['predicted_class'] == q.best_class for r, q in zip(subset, actual))
                save_json(output / 'batch_scoring_check.json', {'max_semantic_difference': difference,
                          'count': len(subset), 'status': 'passed', 'against': 'current SGQAScorer.score'})
                checked_batch = True
            # 候选和模型选择所需分数全部生成后，才读取 GT 用于评价。
            gt = script.load_binary_gt(gt_dir / f'{path.stem}.png', image.size)
            labels, components = script.extract_components(gt)
            assert components, 'No GT components'
            evaluated = evaluate_pool(pool, gt, labels, components, target, bank.classes, image_id, output, path.stem)
            payload = {'image_id': image_id, 'image': path.name, 'image_path': str(path),
                       'height': image.height, 'width': image.width,
                       'target_class': target, 'original_class': original,
                       'support_overlap': file_sha256(path) in support_hashes,
                       'components': len(components), 'candidates_retained': len(pool),
                       'candidate_counts': counts, 'seconds': time.perf_counter() - start,
                       'peak_cuda_memory_gb': torch.cuda.max_memory_allocated(args.gpu_id) / 1024**3,
                       **evaluated}
            temporary = output / 'candidates' / f'{path.stem}.json.gz.tmp'
            with gzip.open(temporary, 'wt', encoding='utf-8', compresslevel=3) as handle:
                json.dump({'image': path.name, 'records': pool}, handle, allow_nan=False)
            temporary.replace(output / 'candidates' / f'{path.stem}.json.gz')
            save_json(record_path, payload)
            print(f'[{image_id}/{len(images)}] {path.name}: kept={len(pool)} '
                  f'top1 IoU sam={evaluated["metrics"]["sam3_top1_iou"]:.3f} '
                  f'dino={evaluated["metrics"]["dino_top1_iou"]:.3f} '
                  f'sgqa={evaluated["metrics"]["sgqa_top1_iou"]:.3f} '
                  f'time={payload["seconds"]:.2f}s', flush=True)
        except Exception as error:
            traceback.print_exc()
            with (output / 'errors.jsonl').open('a') as handle:
                handle.write(json.dumps({'image': path.name, 'error': str(error)}) + '\n')
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            print(f'[{image_id}/{len(images)}] FAILED {path.name}: {error}', flush=True)
    print(f'Inference completed: {output}', flush=True)


if __name__ == '__main__':
    main()
