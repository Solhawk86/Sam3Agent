'''验证推理入口的导入边界。'''

import subprocess
import sys
from pathlib import Path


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
