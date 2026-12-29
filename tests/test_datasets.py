'''验证数据集注册、离线标注解码与多类别统计。'''

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sam3_agent.batch.runner import resolve_images
from sam3_agent.config import RunConfig, build_run_config, load_config
from sam3_agent.datasets import get_dataset
from sam3_agent.semantic_eval import SemanticMetricAccumulator, load_ground_truth_sample
from sam3_agent.vocabulary import load_vocabulary


def _config(tmp_path: Path, name: str, split: str) -> RunConfig:
    '''创建与调用目录无关的闭集运行配置。'''

    return build_run_config(
        {
            "dataset": {"type": name, "root": "data", "split": split},
            "output": {"output_dir": "out"},
        },
        tmp_path / "run.yaml",
        tmp_path / "other",
    )


@pytest.mark.parametrize(
    "name,split,stem,raw,expected",
    [
        ("MAS3K", "test", "MAS_MarineFish_Grouper_Cam_1",
         np.array([[0, 255]], dtype=np.uint8), [[255, 14]]),
        ("mas3k", "train", "MAS_Arthropod_Crab_Com_2",
         np.array([[255, 0]], dtype=np.uint8), [[5, 255]]),
        ("aquaov255", "all", "unrelated",
         np.array([[0, 253, 254, 65535]], dtype=np.uint16), [[0, 253, 255, 255]]),
        ("aquaov255", "all", "empty",
         np.array([[65535]], dtype=np.uint16), [[255]]),
        ("suim", "TEST", "scene",
         np.array([[[0, 0, 0], [0, 0, 255], [0, 255, 0], [0, 255, 255],
                    [255, 0, 0], [255, 0, 255], [255, 255, 0], [255, 255, 255],
                    [127, 128, 128]]], dtype=np.uint8),
         [[255, 3, 1, 5, 0, 4, 2, 6, 5]]),
    ],
)
def test_dataset_round_trip(tmp_path, name, split, stem, raw, expected):
    '''用真实文件格式验证配对路径、规范类别与空标注处理。'''

    config = _config(tmp_path, name, split)
    spec = get_dataset(name)
    images = config.input.image_dir
    gt = config.evaluation.gt_dir
    images.mkdir(parents=True)
    gt.mkdir(parents=True)
    image = images / f"{stem}.jpg"
    Image.new("RGB", (raw.shape[1], raw.shape[0])).save(image)
    Image.fromarray(raw).save(gt / f"{stem}{spec.mask_suffix}")
    assert resolve_images(config)[0] == [image]
    assert config.output.output_dir == tmp_path / "out"
    vocab = config.dataset.spec.vocabulary
    assert vocab is spec.vocabulary
    sample = load_ground_truth_sample(image, gt, spec)
    np.testing.assert_array_equal(sample.gt_semantic, expected)
    assert sample.gt_semantic.dtype == np.uint8
    assert sample.class_ids == tuple(sorted(set(expected[0]) - {255}))
    assert (sample.class_id is None) == (len(sample.class_ids) != 1)


def test_suim_manifest_and_labels(tmp_path):
    '''按参考清单顺序筛选再切片，类别和阶段提示词均来自 SUIM。'''

    from dataclasses import replace

    config = _config(tmp_path, "suim", "train_val")
    assert len(config.input.manifest.read_text().splitlines()) == 1488
    config.input.image_dir.mkdir(parents=True)
    image = config.input.image_dir / "d_r_3_.jpg"
    image.touch()
    config = replace(config, input=replace(config.input, start_index=1, limit=1))
    assert resolve_images(config)[0] == [image]
    vocab = load_vocabulary("suim")
    assert vocab.names[2] == "Fish and vertebrates"
    assert vocab.names[3] == "Human divers"
    assert "SUIM" in vocab.system_prompt(recognition=True)
    assert "SUIM" in vocab.system_prompt()


def test_usis10k_merged_split_and_original_train(tmp_path):
    '''合并划分先按来源和文件名排序再切片，原始训练集单独选取。'''

    from dataclasses import replace

    config = build_run_config(
        {"dataset": {"type": "USIS10K", "root": "data"}, "output": {"output_dir": "out"}},
        tmp_path / "run.yaml", tmp_path,
    )
    assert config.dataset.split == "val_test"
    for split in ("val", "test", "train"):
        folder = config.dataset.root / split
        folder.mkdir(parents=True)
        for index in (2, 1):
            (folder / f"{split}_{index:05d}.jpg").touch()
        (folder / "extra.png").touch()
    paths, _ = resolve_images(config)
    assert [p.name for p in paths] == [
        "val_00001.jpg", "val_00002.jpg", "test_00001.jpg", "test_00002.jpg",
    ]
    sliced = replace(config, input=replace(config.input, start_index=1, limit=2))
    assert resolve_images(sliced)[0] == paths[1:3]
    for split in ("train", "val", "test"):
        single = _config(tmp_path, "usis10k", split)
        assert [p.name for p in resolve_images(single)[0]] == [
            f"{split}_00001.jpg", f"{split}_00002.jpg",
        ]
    (config.dataset.root / "test").rename(config.dataset.root / "missing")
    with pytest.raises(FileNotFoundError, match="test"):
        resolve_images(config)


def test_usis10k_multiclass_instances_and_vocabulary(tmp_path):
    '''验证同号跨划分标注隔离、多片实例、重叠优先级及七类原始名称。'''

    import json

    config = _config(tmp_path, "usis10k", "val_test")
    vocab = load_vocabulary("USIS10K")
    assert vocab.names == (
        "wrecks/ruins", "fish", "reefs", "aquatic plants", "human divers", "robots", "sea-floor",
    )
    assert "USIS10K" in vocab.system_prompt(recognition=True)
    assert "USIS10K" in vocab.system_prompt()
    gt = config.evaluation.gt_dir
    gt.mkdir(parents=True)
    for split, category in (("val", 1), ("test", 7)):
        image = config.dataset.root / split / f"{split}_00001.jpg"
        image.parent.mkdir()
        Image.new("RGB", (5, 2)).save(image)
        data = {
            "images": [{"id": 0, "file_name": image.name, "width": 5, "height": 2}],
            "categories": [{"id": i, "name": name} for i, name in enumerate(vocab.names, 1)],
            "annotations": [
                {"id": 0, "image_id": 0, "category_id": category, "segmentation": [
                    [0, 0, 1, 0, 1, 1, 0, 1], [3, 0, 4, 0, 4, 1, 3, 1],
                ]},
                {"id": 1, "image_id": 0, "category_id": 2,
                 "segmentation": [[0, 0, 4, 0, 4, 2, 0, 2]]},
            ],
        }
        path = gt / f"multi_class_{split}_annotations.json"
        path.write_text(json.dumps(data))
        sample = load_ground_truth_sample(image, gt, config.dataset.spec)
        assert sample.gt_mask_path == path
        assert set(sample.class_names) == {vocab.names[category - 1], "fish"}
        np.testing.assert_array_equal(
            sample.gt_semantic,
            [[category - 1, 1, 1, category - 1, 255], [1, 1, 1, 1, 255]],
        )


def test_usis10k_rejects_foreground_annotations(tmp_path):
    '''禁止用无类别信息的单前景标注冒充七类真值。'''

    config = _config(tmp_path, "usis10k", "train")
    config.input.image_dir.mkdir(parents=True)
    image = config.input.image_dir / "train_00001.jpg"
    Image.new("RGB", (1, 1)).save(image)
    gt = config.evaluation.gt_dir
    gt.mkdir()
    (gt / "multi_class_train_annotations.json").write_text(
        '{"images": [], "annotations": [], "categories": [{"id": 1, "name": "foreground"}]}'
    )
    with pytest.raises(ValueError, match="USIS10K categories"):
        load_ground_truth_sample(image, gt, config.dataset.spec)


def test_missing_directory_or_wrong_encoding_never_switches_dataset(tmp_path):
    '''旁边存在同名标注也不得改读其他目录或改用二值解码。'''

    cfg = _config(tmp_path, "aquaov255", "all")
    cfg.input.image_dir.mkdir(parents=True)
    cfg.evaluation.gt_dir.mkdir()
    image = cfg.input.image_dir / "Diver001.jpg"
    Image.new("RGB", (1, 1)).save(image)
    Image.new("L", (1, 1)).save(cfg.evaluation.gt_dir / "Diver001.png")
    with pytest.raises(FileNotFoundError, match="wrong"):
        load_ground_truth_sample(image, tmp_path / "wrong", cfg.dataset.spec)
    with pytest.raises(ValueError, match="16-bit"):
        load_ground_truth_sample(image, cfg.evaluation.gt_dir, cfg.dataset.spec)


def test_unknown_dataset_or_split_is_rejected(tmp_path):
    '''错误的数据集、划分或缺失的闭集词典应在加载模型前报错。'''

    with pytest.raises(ValueError, match="dataset.type"):
        _config(tmp_path, "unknown", "test")
    with pytest.raises(ValueError, match="dataset.split"):
        _config(tmp_path, "suim", "train")
    with pytest.raises(ValueError, match="dataset.type"):
        build_run_config({}, tmp_path / "a", tmp_path)


def test_multi_label_and_empty_recognition_metrics():
    '''多类按集合统计识别率，空标注和多类场景不参与单标签准确率。'''

    vocab = load_vocabulary("suim")
    acc = SemanticMetricAccumulator(vocab)
    labels = np.array([[0, 0, 2, 255]], dtype=np.uint8)
    acc.update(labels, labels, recognized_categories=[vocab.names[2]])
    empty = np.array([[255]], dtype=np.uint8)
    acc.update(empty, empty, recognized_categories=[vocab.names[1]])
    summary = acc.compute()
    assert summary["stage_a_recognition"]["recall"] == 50
    assert summary["stage_a_recognition"]["mean_precision"] == 100
    assert summary["image_level"]["top1_accuracy"] is None
    assert summary["earth2ocean"]["mIoU"] == 100
    assert summary["with_background_8"]["mIoU_with_bg"] == 100


@pytest.mark.parametrize(
    "name,split", [("suim", "test"), ("mas3k", "train"), ("aquaov255", "all"), ("usis10k", "val_test")]
)
def test_batch_uses_registered_vocabulary_without_gt(tmp_path, monkeypatch, name, split):
    '''使用替身验证闭集批处理不读取文件名类别或真值文件。'''

    from dataclasses import replace

    from sam3_agent import inference
    from sam3_agent.batch.dependencies import build_runner
    from sam3_agent.batch.runner import run_image

    cfg = _config(tmp_path, name, split)
    cfg = replace(cfg, llm=replace(cfg.llm, model="fake", base_url="http://localhost", api_key="test"))
    calls = []

    def capture(**kwargs):
        '''记录单图推理参数。'''

        calls.append(kwargs)
        return {"status": "success"}

    monkeypatch.setattr(inference, "run_single_image_inference", capture)
    runner = build_runner(cfg, sam_tool=object())
    run_image(cfg, runner, 1, (1, tmp_path / "anonymous.jpg"))
    assert "text_prompt" not in calls[0]
    assert calls[0]["vocabulary"] is get_dataset(name).vocabulary


def test_suim_instance_filename_keeps_category_in_one_directory(tmp_path):
    '''SUIM 规范类别名中的斜杠不创建嵌套目录。'''

    from pycocotools import mask as mask_utils
    from sam3_agent.semantic import save_semantic_outputs

    vocab = load_vocabulary("suim")
    rle = mask_utils.encode(np.ones((2, 2), dtype=np.uint8, order="F"))
    outputs = {
        "orig_img_h": 2, "orig_img_w": 2, "pred_categories": [vocab.names[0]],
        "pred_masks": [rle["counts"].decode()], "mask_ids": ["m1"],
    }
    run = tmp_path / "run"
    run.mkdir()
    save_semantic_outputs(outputs, tmp_path, run, vocab, save_instance_masks=True)
    assert (tmp_path / "masks/m1_Robots_instruments.png").is_file()
    assert outputs["pred_categories"] == ["Robots/instruments"]


def test_registered_dataset_inference_and_evaluation(tmp_path, monkeypatch):
    '''用临时数据集验证注册、两阶段推理、语义导出与离线评估。'''

    import json
    import yaml
    from pycocotools import mask as mask_utils
    from sam3_agent import datasets
    from sam3_agent.batch import runner
    from sam3_agent.cli import build_parser
    from sam3_agent.llm_client import FunctionToolCall, LLMResponse
    from sam3_agent.semantic_eval.__main__ import main as evaluate
    from sam3_agent.tools.protocol import SegmentationResult
    from sam3_agent.vocabulary import load_vocabulary_from_yaml

    def decode(mask, image, vocabulary):
        '''把该数据集的一起始标签映射为零起始类别。'''

        return np.where(np.asarray(mask) == 1, 0, 255).astype(np.uint8)

    words = tmp_path / "words.yaml"
    words.write_text("name: demo\ncategories:\n  - {name: Buoy, sam3_phrases: [buoy]}\n")
    spec = datasets.DatasetSpec(
        vocabulary=load_vocabulary_from_yaml(words),
        splits={"val": datasets.DatasetSplit("frames", "annotations")},
        default_split="val", pattern="*.png", mask_suffix=".bmp", decode=decode,
    )
    monkeypatch.setattr(datasets, "DATASETS", datasets.DATASETS.copy())
    datasets.register_dataset(spec)
    with pytest.raises(ValueError, match="duplicate"):
        datasets.register_dataset(spec)
    assert build_parser().parse_args(["--dataset", "demo", "--image", "x.png"]).dataset == "demo"
    raw = {"dataset": {"type": "demo", "root": "."}, "output": {"output_dir": "outputs"}}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = build_run_config(raw, path, tmp_path)
    config.input.image_dir.mkdir()
    Image.new("RGB", (12, 10)).save(config.input.image_dir / "unknown.png")
    mask = np.zeros((10, 12), dtype=np.uint8)
    mask[2:8, 2:9] = 1
    rle = mask_utils.encode(np.asfortranarray(mask))["counts"].decode()

    class Backend:
        def segment_phrase(self, **kwargs):
            '''模拟单次 SAM 文本分割。'''

            assert kwargs["text_prompt"] == "buoy"
            return SegmentationResult("", "", {
                "orig_img_w": 12, "orig_img_h": 10, "pred_masks": [rle],
                "pred_scores": [0.99], "pred_boxes": [[0, 0, 1, 1]],
            })

        def segment_instance_with_box(self, **kwargs):
            '''测试脚本只请求文本分割。'''

            pytest.fail("Unexpected box request")

    expected = [
        ("declare_categories", {"caption": "A buoy", "categories": [{
            "category": "Buoy", "sam3_phrases": ["buoy"], "confidence": 0.98,
            "evidence": "yellow float", "attributes": ["yellow"],
        }]}),
        ("advance_segmentation", {
            "review": {"accept": [], "reject": [], "replace": []},
            "text_prompt": "buoy", "text_category": "Buoy", "boxes": [],
            "finish": False, "finish_reason": None,
        }),
        ("advance_segmentation", {
            "review": {"accept": [{"mask_id": "m1", "category": "Buoy", "reason": "visible"}],
                       "reject": [], "replace": []},
            "text_prompt": None, "text_category": None, "boxes": [],
            "finish": True, "finish_reason": "complete",
        }),
    ]

    def request(messages, tools, **kwargs):
        '''逐步确认当前工具和词典。'''

        name, payload = expected.pop(0)
        assert tools[0]["function"]["name"] == name
        assert "Buoy" in json.dumps(tools)
        return LLMResponse(None, (FunctionToolCall(name, name, json.dumps(payload)),))

    def build(config, **kwargs):
        '''注入假模型并保留真实文件读写。'''

        from sam3_agent.inference import get_result_dir, run_single_image_inference
        return {"name": "fake"}, request, Backend(), get_result_dir, run_single_image_inference

    monkeypatch.setattr(runner, "build_runner", build)
    runner.run_batch(config)
    assert not expected
    result = config.output.output_dir / "result" / "unknown"
    assert json.loads((result / "pred.json").read_text())["pred_categories"] == ["Buoy"]
    config.evaluation.gt_dir.mkdir()
    Image.fromarray(mask).save(config.evaluation.gt_dir / "unknown.bmp")
    summary = evaluate(["--config", str(path)])
    assert summary["earth2ocean"]["mIoU"] == 100
    assert summary["stage_a_recognition"]["recall"] == 100


def test_old_prediction_cannot_skip_semantic_inference(tmp_path):
    '''历史二值结果不能被新流程当成成功结果，也不能被覆盖。'''

    from sam3_agent.inference import run_single_image_inference

    image = tmp_path / "fish.png"
    Image.new("RGB", (2, 2)).save(image)
    old = tmp_path / "result/fish/pred.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"text_prompt":"fish"}')
    with pytest.raises(ValueError, match="Incompatible prediction"):
        run_single_image_inference(
            str(image), vocabulary=get_dataset("suim").vocabulary,
            llm_config={}, send_generate_request=None, segmentation_tool=None,
            output_dir=str(tmp_path),
        )
    assert old.read_text() == '{"text_prompt":"fish"}'


def test_vocabulary_override_preserves_registered_identity(tmp_path):
    '''自定义类别说明保留数据集身份与提示词，顺序错位必须报错。'''

    import yaml

    path = tmp_path / "words.yaml"
    spec = get_dataset("suim")
    entries = [
        {"name": name, "description": "demo", "sam3_phrases": ["test"]}
        for name in spec.vocabulary.names
    ]
    raw = {
        "dataset": {"type": "suim", "root": ".", "vocabulary_path": path.name},
        "output": {"output_dir": "out"},
    }
    path.write_text(yaml.safe_dump({"name": "demo", "categories": entries}))
    run = build_run_config(raw, tmp_path / "config.yaml", tmp_path)
    assert run.dataset.type == "suim"
    assert run.dataset.spec.vocabulary.prompt_profile == "suim"
    assert run.dataset.spec.vocabulary.entries[0].description == "demo"
    path.write_text(yaml.safe_dump({"categories": entries[::-1]}))
    with pytest.raises(ValueError, match="class ID order"):
        build_run_config(raw, tmp_path / "config.yaml", tmp_path)


@pytest.mark.parametrize(
    "name,images,masks",
    [
        ("mas3k", "MAS3K_new/test/Image", "MAS3K_new/test/binary_label"),
        ("aquaov255", "AquaOV255/images", "AquaOV255/masks"),
        ("suim", "SUIM_merged/TEST/images", "SUIM_merged/TEST/masks"),
        ("usis10k", "USIS10K", "USIS10K/multi_class_annotations"),
    ],
)
def test_project_paths(tmp_path, monkeypatch, name, images, masks):
    '''从项目外读取实际配置，校验本地路径和合并数据集的选图规则。'''

    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[1]
    raw, path = load_config(f"{name}_semantic_config.yaml", root)
    config = build_run_config(raw, path, tmp_path)
    assert config.runtime.sam3_root == root / "sam3"
    assert config.runtime.checkpoint_path == root / "sam3/sam3.pt"
    assert config.input.image_dir == root / "dataset" / images
    assert config.evaluation.gt_dir == root / "dataset" / masks
    if name == "suim":
        assert config.input.manifest == root / "sam3_agent/datasets/suim_train_val.txt"
    for directory in (
        config.output.output_dir,
        config.output.final_mask_dir,
        config.output.semantic_mask_dir,
        config.evaluation.eval_dir,
    ):
        assert directory.is_relative_to(root / "results")
