# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

from threading import Lock

# SAM3 叠图和 Agent 局部视图共用 Matplotlib 的全局字体与绘图状态。
MATPLOTLIB_LOCK = Lock()
