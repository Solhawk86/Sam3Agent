import multiprocessing
import time
import traceback
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import partial
from pathlib import Path

from sam3_agent.config.schema import RunConfig
from sam3_agent.vocabulary.loader import load_vocabulary

from .dependencies import build_runner
from .images import iter_images, load_image_list
from .prompts import extract_prompt
from .shared_backend import Sam3Manager
from .summary import build_summary_path, update_summary, write_error_file


def resolve_images(config: RunConfig) -> tuple[list[Path], Path]:
    """根据 image_list 或 image_dir 配置解析本次要处理的图片。"""
    if config.input.image_list is not None:
        return (
            load_image_list(
                config.input.image_list,
                config.workspace_root,
                config.input.start_index,
                config.input.limit,
            ),
            config.input.image_list,
        )

    if config.input.image_dir is None:
        raise ValueError("Missing config: input.image_dir or input.image_list")
    return (
        iter_images(
            config.input.image_dir,
            config.input.pattern,
            config.input.start_index,
            config.input.limit,
        ),
        config.input.image_dir,
    )


def run_batch(config: RunConfig) -> None:
    '''枚举图片，调度 Agent 并在主进程更新运行摘要。'''
    image_paths, image_source = resolve_images(config)

    config.output.output_dir.mkdir(parents=True, exist_ok=True)
    if config.output.final_mask_dir is not None:
        config.output.final_mask_dir.mkdir(parents=True, exist_ok=True)
    if config.output.semantic_mask_dir is not None:
        config.output.semantic_mask_dir.mkdir(parents=True, exist_ok=True)
    summary_path = config.output.summary_path or build_summary_path(
        config.output.output_dir
    )

    total = len(image_paths)
    print(f"Loaded agent config: {config.config_path}", flush=True)
    print(f"Found {total} images in {image_source}", flush=True)
    if total == 0:
        return

    for finished, result in enumerate(image_results(config, image_paths), start=1):
        update_summary(summary_path, **result)
        print(
            f"[{finished}/{total} | {finished / total:6.2%}] "
            f"{result['status'].upper():7s} {result['image_name']}",
            flush=True,
        )


def image_results(config: RunConfig, image_paths: list[Path]):
    '''按图片分派 Agent，汇总写入方只在主进程消费完成结果。'''

    total = len(image_paths)
    workers = min(total, config.agent.agent_processes)
    indexed = enumerate(image_paths, start=1)
    if workers <= 1:
        runner = build_runner(config, verbose=config.agent.verbose)
        for item in indexed:
            yield run_image(config, runner, total, item)
        return

    # 现有输出路径以 stem 为键；同一结果目录的重复输入必须依次处理。
    by_stem = defaultdict(deque)
    for item in indexed:
        by_stem[item[1].resolve().stem].append(item)

    context = multiprocessing.get_context("spawn")
    with Sam3Manager(ctx=context) as manager:
        backend = manager.shared_backend(config.runtime)
        runner = build_runner(config, verbose=config.agent.verbose, sam_tool=backend)
        run = partial(run_image, config, runner, total)
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            ready = deque(by_stem.values())
            pending = {}
            while ready or pending:
                while ready and len(pending) < workers:
                    items = ready.popleft()
                    pending[pool.submit(run, items.popleft())] = items
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    items = pending.pop(future)
                    yield future.result()
                    if items:
                        ready.append(items)


def run_image(config, runner, total, item):
    '''执行单图任务并返回摘要数据，每个任务独立统计 LLM 请求。'''

    idx, image_path = item
    llm_config, request, sam_tool, get_result_dir, run_single_image_inference = runner
    image_path_resolved = str(Path(image_path).resolve())
    result_dir = get_result_dir(str(config.output.output_dir), image_path_resolved)
    llm_requests = 0

    def counted_request(*call_args, **call_kwargs):
        '''记录当前图片发出的 LLM 请求数。'''

        nonlocal llm_requests
        llm_requests += 1
        return request(*call_args, **call_kwargs)

    start_time = time.perf_counter()
    try:
        if config.task.mode == "closed_set_semantic":
            vocabulary = load_vocabulary(
                config.vocabulary.name, config.vocabulary.path
            )
            try:
                gt_hint = extract_prompt(Path(image_path), config.prompt)
            except ValueError:
                gt_hint = "unknown"
            print(
                f"[{idx}/{total}] Start {image_path.name} -> mode=closed_set_semantic (gt={gt_hint})",
                flush=True,
            )
            run_result = run_single_image_inference(
                image_path=image_path_resolved,
                text_prompt=None,
                llm_config=llm_config,
                send_generate_request=counted_request,
                segmentation_tool=sam_tool,
                output_dir=str(config.output.output_dir),
                debug=config.agent.debug,
                max_generations=config.agent.max_generations,
                max_box_tasks_per_round=config.agent.max_box_tasks_per_round,
                final_mask_output_dir=(
                    str(config.output.final_mask_dir)
                    if config.output.final_mask_dir is not None
                    else None
                ),
                verbose=config.agent.verbose,
                mode=config.task.mode,
                vocabulary=vocabulary,
                recognition_max_retries=config.recognition.max_retries,
                recognition_min_confidence=config.recognition.min_confidence,
                semantic_mask_output_dir=(
                    str(config.output.semantic_mask_dir)
                    if config.output.semantic_mask_dir is not None
                    else None
                ),
                save_instance_masks=config.output.save_instance_masks,
                save_semantic_color=config.output.save_semantic_color,
            )
        else:
            prompt = extract_prompt(Path(image_path), config.prompt)
            print(
                f"[{idx}/{total}] Start {image_path.name} -> prompt='{prompt}'",
                flush=True,
            )
            run_result = run_single_image_inference(
                image_path=image_path_resolved,
                text_prompt=prompt,
                llm_config=llm_config,
                send_generate_request=counted_request,
                segmentation_tool=sam_tool,
                output_dir=str(config.output.output_dir),
                debug=config.agent.debug,
                max_generations=config.agent.max_generations,
                max_box_tasks_per_round=config.agent.max_box_tasks_per_round,
                final_mask_output_dir=(
                    str(config.output.final_mask_dir)
                    if config.output.final_mask_dir is not None
                    else None
                ),
                verbose=config.agent.verbose,
            )
        status = run_result["status"]
        statistics = run_result.get("statistics")
    except Exception:
        write_error_file(result_dir, traceback.format_exc())
        status = "error"
        statistics = None

    elapsed_sec = time.perf_counter() - start_time
    return {
        "image_name": image_path.name,
        "success": status in {"success", "skipped"},
        "llm_requests": llm_requests,
        "elapsed_sec": elapsed_sec,
        "status": status,
        "statistics": statistics,
    }
