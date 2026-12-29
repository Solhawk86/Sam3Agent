from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..datasets import DatasetSpec


@dataclass(frozen=True)
class RuntimeConfig:
    """SAM3 模型与运行环境配置。"""

    sam3_root: Optional[Path]
    checkpoint_path: Optional[Path]
    device: Optional[str]
    confidence_threshold: float
    bpe_path: Optional[Path]
    load_from_hf: bool
    chdir_sam3_root: bool


@dataclass(frozen=True)
class LLMConfig:
    """OpenAI 兼容 LLM API 配置。"""

    provider: str
    name: Optional[str]
    model: Optional[str]
    base_url: Optional[str]
    api_key: Optional[str]
    api_key_env: Optional[str]
    max_tokens: int
    extra_body: dict[str, Any]
    wire_api: str = "chat"
    reasoning_effort: Optional[str] = None
    store: Optional[bool] = None

    def __post_init__(self) -> None:
        '''在发起请求之前校验协议与响应存储开关。'''

        if self.wire_api not in {"chat", "responses"}:
            raise ValueError("llm.wire_api must be chat or responses")
        if self.store is not None and not isinstance(self.store, bool):
            raise ValueError("llm.store must be a boolean")
        if self.reasoning_effort is not None and (
            not isinstance(self.reasoning_effort, str)
            or not self.reasoning_effort.strip()
        ):
            raise ValueError("llm.reasoning_effort must be a non-empty string")


@dataclass(frozen=True)
class InputConfig:
    """批量输入图片配置。"""

    image_dir: Optional[Path]
    image_list: Optional[Path]
    pattern: str
    start_index: int
    limit: Optional[int]
    manifest: Path | None = None


@dataclass(frozen=True)
class OutputConfig:
    """批量输出目录配置。"""

    output_dir: Path
    final_mask_dir: Optional[Path]
    summary_path: Optional[Path]
    semantic_mask_dir: Optional[Path] = None
    save_instance_masks: bool = False
    save_semantic_color: bool = False


@dataclass(frozen=True)
class DatasetConfig:
    '''在读取 YAML 时绑定唯一的数据集协议，推理和评估共享同一份词典。'''

    spec: DatasetSpec
    root: Path
    split: str

    @property
    def type(self) -> str:
        '''返回注册时使用的数据集标识。'''

        return self.spec.vocabulary.name


@dataclass(frozen=True)
class RecognitionConfig:
    '''阶段 A 类别识别的请求预算、重试上限与置信度阈值。'''

    max_requests: int = 1
    max_retries: int = 2
    min_confidence: float = 0.3

    def __post_init__(self) -> None:
        '''校验识别阶段的整数上限与置信度范围。'''

        if isinstance(self.max_requests, bool) or not isinstance(self.max_requests, int) or self.max_requests < 1:
            raise ValueError("recognition.max_requests must be an integer >= 1")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise ValueError("recognition.max_retries must be an integer >= 0")
        if (
            isinstance(self.min_confidence, bool)
            or not isinstance(self.min_confidence, (int, float))
            or not (0.0 <= float(self.min_confidence) <= 1.0)
        ):
            raise ValueError("recognition.min_confidence must be between 0.0 and 1.0")


@dataclass(frozen=True)
class EvaluationConfig:
    '''离线语义分割评估所需的 GT 目录与报告输出目录。'''

    gt_dir: Optional[Path] = None
    eval_dir: Optional[Path] = None


def validate_agent_limits(max_generations: int, max_boxes: int) -> None:
    '''校验请求预算及每批框数量，布尔值不作为整数配置接受。'''

    for name, value, minimum in (
        ("max_generations", max_generations, 0),
        ("max_box_tasks_per_round", max_boxes, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class AgentConfig:
    """Agent 迭代与日志开关配置。"""

    max_generations: int
    debug: bool
    verbose: bool
    max_box_tasks_per_round: int = 4
    agent_processes: int = 1
    max_network_retries: int = 3

    def __post_init__(self) -> None:
        '''在模型加载前拒绝无效运行预算。'''

        validate_agent_limits(self.max_generations, self.max_box_tasks_per_round)
        if type(self.agent_processes) is not int or self.agent_processes < 1:
            raise ValueError("agent_processes must be a positive integer")
        if (
            isinstance(self.max_network_retries, bool)
            or not isinstance(self.max_network_retries, int)
            or self.max_network_retries < 0
        ):
            raise ValueError("max_network_retries must be an integer >= 0")


@dataclass(frozen=True)
class RunConfig:
    """入口运行所需的完整配置快照。"""

    config_path: Path
    workspace_root: Path
    environment: dict[str, Any]
    runtime: RuntimeConfig
    llm: LLMConfig
    input: InputConfig
    output: OutputConfig
    dataset: DatasetConfig
    agent: AgentConfig
    raw: dict[str, Any]
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
