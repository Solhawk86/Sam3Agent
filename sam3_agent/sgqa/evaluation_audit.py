'''不加载模型，独立核查真实实验的掩码、分数与逐图统计。'''

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


def audit(directory: Path) -> dict:
    '''从保存的 RLE 重算 IoU、选择与并集，并逐项比对导出结果。'''

    with (directory / 'per_image.csv').open(encoding='utf-8-sig') as handle:
        images = {r['image']: r for r in csv.DictReader(handle) if r['status'] == 'ok'}
    counters = {'images_verified': 0, 'candidates_verified': 0, 'mask_unions_verified': 0}
    methods = ('sam3', 'dino', 'sgqa', 'gt_assisted', 'oracle')
    for path in sorted((directory / 'candidates').glob('*.json')):
        record = json.loads(path.read_text())
        image_name = Path(record['image_path']).name
        if image_name not in images:
            continue
        with Image.open(record['gt_path']) as opened:
            gt = np.asarray(opened) == 255
        _, labels = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
        pools = {}
        for row in record['candidates']:
            mask = mask_utils.decode(row['rle']).astype(bool)
            target = labels == row['component']
            intersection = int(np.count_nonzero(mask & target))
            union = int(np.count_nonzero(mask | target))
            actual_iou = intersection / union
            assert abs(actual_iou - row['iou']) < 1e-12, (image_name, 'candidate IoU')
            expected = math.sqrt(row['dino_score'] * min(1, max(0, row['sam3_score'])))
            assert abs(expected - row['sgqa_score']) < 1e-12, (image_name, 'SGQA formula')
            pools.setdefault(row['component'], []).append((row, mask))
            counters['candidates_verified'] += 1
        unions = {method: np.zeros_like(gt) for method in methods}
        for pool in pools.values():
            assert len(pool) == 3, (image_name, 'candidate pool size')
            for method in methods:
                if method == 'oracle':
                    best = max(row['iou'] for row, _ in pool)
                    tied = [pair for pair in pool if abs(pair[0]['iou'] - best) <= 1e-12]
                    selected = max(tied, key=lambda pair: pair[0]['sam3_score'])
                else:
                    selected = max(pool, key=lambda pair: pair[0][f'{method}_score'])
                unions[method] |= selected[1]
        for method, mask in unions.items():
            with Image.open(directory / 'masks' / method / f'{path.stem}.png') as opened:
                stored = np.asarray(opened) == 255
            assert np.array_equal(mask, stored), (image_name, method, 'saved mask')
            iou = np.count_nonzero(mask & gt) / np.count_nonzero(mask | gt)
            assert abs(iou - float(images[image_name][f'{method}_iou'])) < 1e-12, (image_name, method, 'image IoU')
            counters['mask_unions_verified'] += 1
        counters['images_verified'] += 1
    assert counters['images_verified'] == len(images), 'Missing candidate files'
    counters['status'] = 'passed'
    counters['checks'] = ['RLE component IoU', 'SGQA formula', 'three candidates per component',
                          'score-selected masks', 'saved PNG unions', 'CSV image IoU']
    return counters


def main() -> None:
    '''运行独立结果审计并保存审计计数。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    result = audit(args.directory)
    (args.directory / 'audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
