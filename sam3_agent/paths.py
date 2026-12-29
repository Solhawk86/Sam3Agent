'''从当前项目目录定位本地模型和结果。'''

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAM3_ROOT = PROJECT_ROOT / "sam3"
SAM3_CHECKPOINT = SAM3_ROOT / "sam3.pt"
RESULTS = PROJECT_ROOT / "results"
DEFAULT_OUTPUT_DIR = str(RESULTS / "agent_output")


def get_result_dir(output_dir: str, image_path: str) -> str:
    '''按照图片文件名定位单图结果目录。'''

    image_basename = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(output_dir, "result", image_basename)
