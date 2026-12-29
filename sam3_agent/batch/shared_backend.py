'''将批次内所有分割请求交给同一个 SAM3 线程。'''

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from sam3_agent.config.schema import RuntimeConfig

from .dependencies import build_sam3_tool

if TYPE_CHECKING:
    from sam3_agent.tools.protocol import SegmentationResult
    from sam3_agent.tools.single_image_backend import Sam3Tool


class QueuedSam3:
    '''仅在专用线程上构建和使用后端，调用者同步等待各自的结果。'''

    def __init__(self, runtime: RuntimeConfig, executor: ThreadPoolExecutor):
        '''绑定由批次管理的单线程执行器，跳过的图片不会触发模型加载。'''

        self._runtime = runtime
        self._executor = executor
        self._backend: Sam3Tool | None = None

    def _prepare(self) -> "Sam3Tool":
        '''在模型线程首次加载成功后缓存后端。'''

        if self._backend is None:
            backend = build_sam3_tool(self._runtime)
            backend.prepare()
            self._backend = backend
        return self._backend

    def prepare(self) -> None:
        '''等待共享模型就绪，向当前图片传递初始化错误。'''

        self._executor.submit(self._prepare).result()

    def _segment(self, method: str, kwargs: dict[str, Any]) -> "SegmentationResult":
        '''在模型线程执行分割并等待 GPU 完成当前请求。'''

        backend = self._prepare()
        try:
            return getattr(backend, method)(**kwargs)
        finally:
            backend.synchronize()

    def segment_phrase(self, **kwargs: Any) -> "SegmentationResult":
        '''排队执行文本分割。'''

        return self._executor.submit(self._segment, "segment_phrase", kwargs).result()

    def segment_instance_with_box(self, **kwargs: Any) -> "SegmentationResult":
        '''排队执行框分割。'''

        return self._executor.submit(self._segment, "segment_instance_with_box", kwargs).result()
