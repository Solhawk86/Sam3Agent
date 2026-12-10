'''由独立进程持有 SAM3，按入队顺序逐个执行 Agent 的分割请求。'''

from concurrent.futures import ThreadPoolExecutor
from multiprocessing.managers import BaseManager

from .dependencies import build_sam3_tool


class QueuedSam3:
    '''管理进程可同时接收请求，所有后端调用都交给同一个执行线程。'''

    def __init__(self, runtime, backend_factory=build_sam3_tool):
        '''创建唯一的后端对象，模型权重仍由 prepare 按需加载。'''

        self.backend = backend_factory(runtime)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam3")

    def prepare(self):
        '''在模型线程上准备交互模型。'''

        return self.executor.submit(self.backend.prepare).result()

    def _segment(self, method, kwargs):
        '''在当前请求返回前同步设备，使排队中的下一次调用可安全复用模型。'''

        result = method(**kwargs)
        self.backend.synchronize()
        return result

    def segment_phrase(self, **kwargs):
        '''排队执行文本分割并向原请求者返回结果。'''

        return self.executor.submit(self._segment, self.backend.segment_phrase, kwargs).result()

    def segment_instance_with_box(self, **kwargs):
        '''排队执行框分割并向原请求者返回结果。'''

        return self.executor.submit(self._segment, self.backend.segment_instance_with_box, kwargs).result()


class Sam3Manager(BaseManager):
    '''通过本机进程间通信向 Agent 提供共享后端代理。'''


Sam3Manager.register(
    "shared_backend",
    QueuedSam3,
    exposed=("prepare", "segment_phrase", "segment_instance_with_box"),
)
