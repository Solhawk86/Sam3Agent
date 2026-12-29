'''从保存结果独立核查候选分数、统一 NMS 和输出掩码。'''

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from torchvision.ops import nms

from .grid_evaluation import save_json


def audit_image(path: Path, directory: Path, settings: dict) -> dict:
    '''用 torchvision NMS 和 RLE 并集复核单图记录。'''

    row = json.loads(path.read_text())
    with gzip.open(directory / 'candidates' / f'{path.stem}.json.gz', 'rt') as handle:
        records = json.load(handle)['records']
    assert len(records) == row['candidates_retained']
    expected_raw = settings['grid_side'] ** 2 * 3 if settings['grid_side'] else row['components'] * 3
    assert row['candidate_counts']['raw_candidates'] == expected_raw
    assert len({r['candidate'] for r in records}) == len(records)
    rles = [r['rle'] for r in records]
    if records:
        native = np.array([r['sam3_score'] for r in records])
        semantic = np.array([r['dino_score'] for r in records])
        assert (native > .4).all()
        np.testing.assert_allclose(semantic, np.clip([r['raw_cosine'] for r in records], 0, 1), atol=0, rtol=0)
        np.testing.assert_allclose([r['sgqa_score'] for r in records], np.sqrt(semantic * np.clip(native, 0, 1)), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(mask_utils.area(rles), [r['area'] for r in records])
        boxes = mask_utils.toBbox(rles)
        np.testing.assert_array_equal(boxes, [r['bbox_xywh'] for r in records])
        boxes[:, 2:] += boxes[:, :2]
    with Image.open(Path(settings['gt_dir']) / f'{path.stem}.png') as image:
        gt = np.asarray(image) == 255
    _, labels, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    targets = [mask_utils.encode(np.asfortranarray((labels == index).astype(np.uint8)))
               for index in range(1, len(stats)) if stats[index, cv2.CC_STAT_AREA] >= 10]
    assert len(targets) == row['components']
    if records:
        actual = mask_utils.iou(rles, targets, [0] * len(targets)).max(1)
        np.testing.assert_allclose(actual, [r['best_component_iou'] for r in records], atol=1e-12, rtol=0)
    checked = 0
    for method in ('sam3', 'dino', 'sgqa'):
        if records:
            order = np.argsort(-np.array([r[f'{method}_score'] for r in records]), kind='stable')
            ranks = np.empty(len(records), dtype=np.float32)
            ranks[order] = np.arange(len(records), 0, -1)
            expected = nms(torch.from_numpy(boxes.astype(np.float32)), torch.from_numpy(ranks), .5)[:100].tolist()
        else:
            expected = []
        assert expected == row['selected_indices'][method], (path.name, method, 'NMS')
        for k in (1, 100):
            selected = expected[:k]
            union = mask_utils.decode(mask_utils.merge([rles[i] for i in selected])).astype(bool) if selected else np.zeros_like(gt)
            with Image.open(directory / 'masks' / f'{method}_top{k}' / f'{path.stem}.png') as image:
                saved = np.asarray(image) == 255
            np.testing.assert_array_equal(union, saved)
            iou = np.count_nonzero(union & gt) / np.count_nonzero(union | gt)
            assert abs(iou - row['metrics'][f'{method}_top{k}_iou']) < 1e-12
            checked += 1
    expected_baseline = sorted(row['selected_indices']['sam3'], key=lambda index: -records[index]['dino_score'])
    assert expected_baseline == row['selected_indices']['paper_baseline']
    return {'image': row['image'], 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'candidates': len(records), 'unions': checked, 'status': 'passed'}


def main() -> None:
    '''增量核查已经完整落盘的图像，后续执行可覆盖新完成的结果。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory
    torch.set_num_threads(1)
    settings = json.loads((directory / 'run_config.json').read_text())
    journal = directory / 'audit_progress.jsonl'
    done = {row['image']: row for row in (json.loads(line) for line in journal.read_text().splitlines())} if journal.exists() else {}
    files = sorted((directory / 'images').glob('*.json'))
    for path in files:
        name = f'{path.stem}.jpg'
        if name in done and done[name]['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest():
            continue
        result = audit_image(path, directory, settings)
        with journal.open('a') as handle:
            handle.write(json.dumps(result) + '\n')
        done[name] = result
    summary = {'status': 'passed', 'images_verified': len(done), 'images_expected': settings['n_images'],
               'complete': len(done) == settings['n_images'], 'candidates_verified': sum(r['candidates'] for r in done.values()),
               'saved_mask_unions_verified': sum(r['unions'] for r in done.values()),
               'checks': ['common filter', 'candidate IDs', 'score formula', 'RLE area and boxes',
                          'GT component IoU', 'independent torchvision NMS', 'saved PNG unions', 'image IoU']}
    save_json(directory / 'audit.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
