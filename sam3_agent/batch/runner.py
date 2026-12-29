import time
import traceback
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
from pathlib import Path

from sam3_agent.config.schema import RunConfig
from sam3_agent.paths import get_result_dir

from .dependencies import build_runner
from .images import apply_slice, iter_images, load_image_list
from .retry import (
    classify_exception,
    classify_run_result,
    previously_reached_generation_limit,
    should_retry_failure,
)
from .shared_backend import QueuedSam3
from .summary import build_summary_path, load_summary, update_summary, write_error_file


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
    if not config.input.image_dir.is_dir():
        raise FileNotFoundError(f"Missing dataset image directory: {config.input.image_dir}")
    manifest = config.input.manifest
    if manifest:
        paths = load_image_list(manifest, config.input.image_dir, 0, None)
        selected = [p for p in paths if p.match(config.input.pattern)]
        paths = apply_slice(selected, config.input.start_index, config.input.limit)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Missing image listed in {manifest}: {path}")
        return paths, manifest
    return (
        iter_images(
            config.input.image_dir,
            config.input.pattern,
            config.input.start_index,
            config.input.limit,
            subdirs=config.dataset.spec.split(config.dataset.split).image_subdirs,
        ),
        config.input.image_dir,
    )


def run_batch(config: RunConfig) -> None:
    '''枚举图片，调度 Agent 并在主线程更新运行摘要。'''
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

    previous_summary = load_summary(summary_path)
    pending_paths: list[Path] = []
    for image_path in image_paths:
        result_dir = Path(
            get_result_dir(
                str(config.output.output_dir), str(Path(image_path).resolve())
            )
        )
        previous_entry = previous_summary.get(image_path.name)
        if previously_reached_generation_limit(result_dir, previous_entry):
            if not previous_entry:
                update_summary(
                    summary_path,
                    image_name=image_path.name,
                    success=False,
                    llm_requests=0,
                    elapsed_sec=0.0,
                    status="partial",
                    failure_reason="generation_limit",
                    termination_reason="budget_exhausted",
                )
            print(
                f"SKIP    {image_path.name} (previously reached generation limit)",
                flush=True,
            )
            continue
        pending_paths.append(image_path)

    if not pending_paths:
        return

    workers = min(len(pending_paths), config.agent.agent_processes)
    # 退出时先等所有 Agent 完成，再关闭它们依赖的模型线程。
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam3") as model_pool,
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="agent") as pool,
    ):
        backend = QueuedSam3(config.runtime, model_pool)
        runner = build_runner(config, verbose=config.agent.verbose, sam_tool=backend)
        _run_passes(config, pending_paths, summary_path, runner, pool)


def _run_passes(
    config: RunConfig,
    pending_paths: list[Path],
    summary_path: Path,
    runner: tuple,
    pool: ThreadPoolExecutor,
) -> None:
    '''在主线程汇总完成结果，网络重试复用同一组线程和模型。'''

    max_network_retries = config.agent.max_network_retries
    for retry_round in range(max_network_retries + 1):
        if not pending_paths:
            break
        attempt_number = retry_round + 1
        pass_total = len(pending_paths)
        if retry_round > 0:
            print(
                f"Network retry pass {retry_round}/{max_network_retries}: "
                f"retrying {pass_total} images.",
                flush=True,
            )
        next_retry_paths: list[Path] = []
        seen_retry: set[Path] = set()
        for finished, result in enumerate(
            image_results(config, pending_paths, runner, pool), start=1
        ):
            failure_reason = result.get("failure_reason")
            termination_reason = result.get("termination_reason")
            image_path_str = result.get("image_path")
            update_summary(
                summary_path,
                image_name=result["image_name"],
                success=result["success"],
                llm_requests=result["llm_requests"],
                elapsed_sec=result["elapsed_sec"],
                status=result["status"],
                statistics=result["statistics"],
                failure_reason=failure_reason,
                termination_reason=termination_reason,
                full_attempts=(
                    None if result["status"] == "skipped" else attempt_number
                ),
            )
            if should_retry_failure(failure_reason) and image_path_str is not None:
                retry_path = Path(image_path_str)
                resolved = retry_path.resolve()
                if resolved not in seen_retry:
                    seen_retry.add(resolved)
                    next_retry_paths.append(retry_path)
            detail = (
                f" ({failure_reason}, attempt {attempt_number}/{1 + max_network_retries})"
                if failure_reason
                else ""
            )
            print(
                f"[{finished}/{pass_total} | {finished / pass_total:6.2%}] "
                f"{result['status'].upper():7s} {result['image_name']}{detail}",
                flush=True,
            )
        pending_paths = next_retry_paths


def image_results(
    config: RunConfig, image_paths: list[Path], runner: tuple, pool: ThreadPoolExecutor
):
    '''限制在途任务数量，按完成顺序返回单图结果。'''

    total = len(image_paths)
    workers = min(total, config.agent.agent_processes)
    indexed = enumerate(image_paths, start=1)
    # 现有输出路径以 stem 为键；同一结果目录的重复输入必须依次处理。
    by_stem = defaultdict(deque)
    for item in indexed:
        by_stem[item[1].resolve().stem].append(item)

    run = partial(run_image, config, runner, total)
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
        print(
            f"[{idx}/{total}] Start {image_path.name} -> {config.dataset.type}",
            flush=True,
        )
        run_result = run_single_image_inference(
            image_path=image_path_resolved,
            vocabulary=config.dataset.spec.vocabulary,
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
        status = run_result["status"]
        statistics = run_result.get("statistics")
        termination_reason = run_result.get("termination_reason")
        failure_reason = classify_run_result(status, termination_reason)
    except Exception as exc:
        write_error_file(result_dir, traceback.format_exc())
        status = "error"
        statistics = None
        termination_reason = None
        failure_reason = classify_exception(exc)

    elapsed_sec = time.perf_counter() - start_time
    return {
        "image_name": image_path.name,
        "image_path": image_path_resolved,
        "success": status in {"success", "skipped"},
        "llm_requests": llm_requests,
        "elapsed_sec": elapsed_sec,
        "status": status,
        "statistics": statistics,
        "termination_reason": termination_reason,
        "failure_reason": failure_reason,
    }
