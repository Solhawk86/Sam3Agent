'''闭集语义分割结果导出的公共接口。'''

from .outputs import (
    IGNORE_INDEX,
    build_semantic_map,
    build_union_binary_mask,
    decode_rle_mask,
    render_semantic_color_map,
    save_semantic_outputs,
)

__all__ = [
    "IGNORE_INDEX",
    "build_semantic_map",
    "build_union_binary_mask",
    "decode_rle_mask",
    "render_semantic_color_map",
    "save_semantic_outputs",
]
