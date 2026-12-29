'''验证批处理只启动 Agent 线程和一个按需加载的模型线程。'''

import json
import subprocess
import sys
from pathlib import Path
from threading import Barrier, Event, current_thread, main_thread

import pytest

from sam3_agent.batch import runner, shared_backend
from sam3_agent.config import RunConfig, build_run_config


def _batch(tmp_path: Path, names: list[str], workers: int = 2) -> RunConfig:
    '''为线程调度测试准备独立的图片目录和配置。'''

    config = build_run_config(
        {
            "dataset": {"type": "mas3k", "root": "data"},
            "input": {"pattern": "*"},
            "output": {"output_dir": "out"},
            "agent": {"agent_processes": workers, "max_network_retries": 1},
            "llm": {"model": "fake", "api_key": "test", "base_url": "http://localhost"},
        },
        tmp_path / "run.yaml",
        tmp_path,
    )
    config.input.image_dir.mkdir(parents=True)
    for name in names:
        (config.input.image_dir / name).touch()
    return config


def test_imports_stay_lightweight():
    '''新解释器中检查入口与远程请求逻辑的导入边界。'''

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import run_agent
from sam3_agent import cli
from sam3_agent.batch import run_batch
heavy = {'torch', 'torchvision', 'sam3', 'matplotlib', 'sam3_agent.tools.single_image_backend'}
assert not (heavy | {'openai', 'cv2'}).intersection(sys.modules)
from sam3_agent.inference import run_single_image_inference
from sam3_agent.segmentation_memory.runner import run_memory_agent
from sam3_agent.tools import SegmentPhraseTool, build_agent_tool_registry
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
""",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_batch_threads_share_one_backend_across_retries(tmp_path, monkeypatch):
    '''验证并发、同名串行、单模型复用、请求计数和主线程摘要写入。'''

    from sam3_agent import inference, llm_client

    config = _batch(tmp_path, ["a.jpg", "a.png", "b.jpg"])
    both_started = Barrier(2, timeout=10)
    first_done = Event()
    model_calls = []
    agents = []
    writers = []

    class FakeBackend:
        def __init__(self, runtime):
            '''记录创建模型的线程。'''

            model_calls.append(("build", current_thread()))

        def prepare(self):
            '''记录模型准备次数。'''

            model_calls.append(("prepare", current_thread()))

        def segment_phrase(self, **kwargs):
            '''模拟文本分割。'''

            model_calls.append(("text", current_thread()))

        def segment_instance_with_box(self, **kwargs):
            '''模拟框分割。'''

            model_calls.append(("box", current_thread()))

        def synchronize(self):
            '''验证设备同步在线程内完成。'''

            model_calls.append(("sync", current_thread()))

    def request(*args, **kwargs):
        '''返回固定响应，禁止实际网络请求。'''

        return "ok"

    def infer(image_path, segmentation_tool, send_generate_request, **kwargs):
        '''两张图片同时运行，第三张等待同名任务完成，网络失败一次。'''

        name = Path(image_path).name
        agents.append((name, current_thread()))
        retry = name == "b.jpg" and sum(n == name for n, _ in agents) == 2
        if name == "a.png":
            assert first_done.is_set()
        elif not retry:
            both_started.wait()
        assert send_generate_request([]) == "ok"
        segmentation_tool.prepare()
        if name == "b.jpg":
            segmentation_tool.segment_instance_with_box(image_path=image_path)
            if not retry:
                raise ConnectionError("temporary failure")
            assert send_generate_request([]) == "ok"
        else:
            segmentation_tool.segment_phrase(image_path=image_path)
            if name == "a.jpg":
                first_done.set()
        return {"status": "success"}

    update = runner.update_summary

    def save(*args, **kwargs):
        '''记录所有写摘要的线程。'''

        writers.append(current_thread())
        update(*args, **kwargs)

    monkeypatch.setattr(shared_backend, "build_sam3_tool", FakeBackend)
    monkeypatch.setattr(llm_client, "send_generate_request", request)
    monkeypatch.setattr(inference, "run_single_image_inference", infer)
    monkeypatch.setattr(runner, "update_summary", save)
    runner.run_batch(config)

    summary = json.loads((config.output.output_dir / "run_summary.json").read_text())
    assert {k: v["llm_requests"] for k, v in summary.items()} == {
        "a.jpg": 1, "a.png": 1, "b.jpg": 2,
    }
    assert all(v["success"] for v in summary.values())
    assert summary["b.jpg"]["full_attempts"] == 2
    assert writers == [main_thread()] * 4
    agent_threads = {t for _, t in agents}
    model_threads = {t for _, t in model_calls}
    assert len(agent_threads) == 2 and len(model_threads) == 1
    assert agent_threads.isdisjoint(model_threads)
    assert all(not t.is_alive() for t in agent_threads | model_threads)
    calls = [name for name, _ in model_calls]
    assert calls[:2] == ["build", "prepare"]
    assert sorted(calls[2::2]) == ["box", "box", "text", "text"]
    assert calls[3::2] == ["sync"] * 4


@pytest.mark.parametrize("names", [[], ["a.jpg"], ["a.jpg", "b.jpg"]])
def test_no_model_for_empty_or_completed_images(tmp_path, monkeypatch, names):
    '''空批次或所有结果均有效时不构建模型，也不发出请求。'''

    from sam3_agent import llm_client

    config = _batch(tmp_path, names)
    for name in names:
        result = config.output.output_dir / "result" / Path(name).stem
        result.mkdir(parents=True)
        (result / "pred_semantic.png").touch()
        (result / "pred.json").write_text(json.dumps({
            "mode": "closed_set_semantic", "vocabulary": "mas3k",
            "pred_categories": ["Crab"], "pred_category_ids": [5],
        }))

    def unexpected(*args, **kwargs):
        '''拦截意外的后端初始化或网络调用。'''

        pytest.fail("Unexpected model or LLM call")

    monkeypatch.setattr(shared_backend, "build_sam3_tool", unexpected)
    monkeypatch.setattr(llm_client, "send_generate_request", unexpected)
    runner.run_batch(config)
    summary = runner.load_summary(config.output.output_dir / "run_summary.json")
    assert {name: v["status"] for name, v in summary.items()} == {
        name: "skipped" for name in names
    }
