'''复用旧 GT 框候选，以与网格实验完全相同的后处理和指标建立对照。'''

import argparse
import gzip
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from .grid_evaluation import evaluate_pool, save_json


def main() -> None:
    '''只在 CPU 读取既有候选，保持原始语义、几何和融合分数不变。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('result/sgqa_gt_box_eval_20261020'))
    parser.add_argument('--grid-run', type=Path, default=Path('result/sgqa_grid_eval_20261020_gpu1'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    from types import SimpleNamespace

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir(); (output / 'candidates').mkdir()
    settings = json.loads((args.grid_run / 'run_config.json').read_text())
    settings.update({'grid_side': None, 'gpu_id': None, 'reanalysis_device': 'cpu',
                     'execution_description': '历史 GPU 3 的 GT 框候选，本次仅 CPU 复评',
                     'candidate_source': str(args.source.resolve()),
                     'candidate_description': '每个 GT 框的三个历史候选，保留原始模型分数'})
    save_json(output / 'run_config.json', settings)
    classes = settings['classes']
    for image_id, path in enumerate(sorted((args.source / 'candidates').glob('*.json')), 1):
        start = time.perf_counter()
        stored = json.loads(path.read_text())
        original = stored['candidates']
        first = original[0]
        pool = []
        for index, candidate in enumerate(original):
            if candidate['sam3_score'] <= .4 or candidate['empty_mask']:
                continue
            pool.append({**candidate, 'candidate': index, 'point_index': -1,
                         'multimask_index': candidate['candidate'], 'area': int(mask_utils.area(candidate['rle'])),
                         'bbox_xywh': mask_utils.toBbox(candidate['rle']).tolist()})
        with Image.open(stored['gt_path']) as image:
            gt = np.asarray(image) == 255
        _, labels, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
        components = [SimpleNamespace(label_id=index, area=int(stats[index, cv2.CC_STAT_AREA]))
                      for index in range(1, len(stats)) if stats[index, cv2.CC_STAT_AREA] >= 10]
        result = evaluate_pool(pool, gt, labels, components, first['target_class'], classes,
                               image_id, output, path.stem)
        payload = {'image_id': image_id, 'image': first['image'], 'image_path': stored['image_path'],
                   'height': gt.shape[0], 'width': gt.shape[1], 'target_class': first['target_class'],
                   'original_class': first['original_class'], 'support_overlap': first['support_overlap'],
                   'components': len(components), 'candidates_retained': len(pool),
                   'candidate_counts': {'raw_candidates': len(original),
                                        'below_iou_threshold': sum(r['sam3_score'] <= .4 for r in original)},
                   'seconds': time.perf_counter() - start, 'peak_cuda_memory_gb': 0, **result}
        with gzip.open(output / 'candidates' / f'{path.stem}.json.gz', 'wt', encoding='utf-8') as handle:
            json.dump({'image': first['image'], 'records': pool}, handle, allow_nan=False)
        save_json(output / 'images' / f'{path.stem}.json', payload)
        if image_id % 100 == 0:
            print(f'CPU GT-box control {image_id}', flush=True)
    print(f'CPU GT-box control complete: {image_id}', flush=True)


if __name__ == '__main__':
    main()
