# 独立 SGQA 评分模块

实现位于 `sam3_agent/sgqa/`。模块不接入 Agent、不加载 SAM3，也不改变候选的掩码、原始分数或顺序。它使用离线参考库给已有候选附加语义匹配类别与融合分数。

## 数据与分组

默认配置是 `sgqa_config.yaml`。构库图像来自 `MAS3K_new/train/Image`，标注来自同级 `Mask`，白色为前景。直接调用现有 `sam3_agent.batch.prompts.extract_prompt`，使用 `agent_config.yaml` 的 `prompt` 配置；模块没有另写文件名解析器。

类别名称提取后统一小写。默认分组遵循：

- 至少 50 张的类别独立保留，如 crab、seahorse、grouper、pipefish。
- 不足 50 张的普通鱼类合入 fish；electricray、mantaray、stingaree 合入 ray。
- cuttlefish 是头足类，保持独立。海豚、海豹、水母、海星等不并入 fish。没有合适合并对象的稀有类别保持独立。

当前 37 个原始类别形成 20 个最终类别，共选取 755 张参考图像。每个最终类别最多选 50 张，随机种子 42，样本不足时全选。合并类别在原始子类之间轮流随机抽取，兼顾稀有子类，无放回；原始子类不少于 1 张且配额足够时，每个子类至少被选中一次。种子、映射、原始/最终统计和逐张清单写入 `support_manifest.json`。

分组是明确列出的任务配置，不按名字是否含 `fish` 自动判断。新数据集或数量变化后，应检查并更新 `class_mapping`。重放已有清单可固定全部参考样本。

## 模型加载

模块导入 `/data/hong/MAS` 的 `MAS.model.backbone_utils.build_backbone`，检查当前分支为 `ddp`。使用该项目既有的构造、预训练权重加载和 LoRA 注入流程，不另建 DINO 架构，也不改动 MAS 文件。MAS 内部对 DINOv3 的依赖仍须可用。

水下权重为 `/data/hong/student_backbone_step_100000.pth`，经检查为 ViT-L/16、1024 维、24 层 Q/V LoRA rank=8。配置以 MAS 的 `config_m2f_segmentation.yaml` 为基础，显式启用 checkpoint 中存在的 QKV bias 和 bias mask，并使用 `lora_alpha=16`。alpha 来自现有同权重、同 rank 配置，checkpoint 本身不保存 alpha；如原训练设置不同，应修改后重新构库。

MAS 加载器本身使用 `strict=False`，适配层随后对完整 checkpoint 执行 `strict=True`，缺失、多余或尺寸不符都会失败。模型冻结并使用 eval/inference 模式。MAS 当前加载器需要可用 CUDA，并读取其配置中的本地基础预训练权重。

图像直接缩放为 512×512，ImageNet 标准化，取最后一层归一化 patch 特征。参考掩码通过面积插值映射为 patch 覆盖率，非零覆盖 patch 参加余弦 K-Means；每类默认 4 个原型。查询候选按覆盖率加权池化后进行匹配。库保存权重摘要、MAS 源码摘要、配置、参考文件摘要；不匹配的编码器不能加载该库。

## 命令行

在 `sam3-agent` 目录执行。当前机器已验证 `/home/mil39/anaconda3/envs/sam3/bin/python` 可运行；以下命令以激活该环境后的 `python` 为例。

本机执行完整测试时需设置 `PYTHONNOUSERSITE=1`，避免用户目录里的旧版 torchvision 覆盖 conda 环境版本；无需修改或卸载环境中的包。

```bash
export PYTHONNOUSERSITE=1

# 仅抽样和校验参考图像，不加载模型
python -m sam3_agent.sgqa sample --config sgqa_config.yaml \
  --output-dir outputs/sgqa/sample_preview

# 构建真实库；可覆盖设备，不修改配置文件
python -m sam3_agent.sgqa build-memory --config sgqa_config.yaml --device cuda:3

# 复用已有抽样清单，写入新目录
python -m sam3_agent.sgqa build-memory --config sgqa_config.yaml \
  --manifest outputs/sgqa/sample_preview/support_manifest.json \
  --output-dir outputs/sgqa/replayed --device cuda:3

# 对现有 SAM3 候选 JSON 评分
python -m sam3_agent.sgqa score --config sgqa_config.yaml --device cuda:3 \
  --bank outputs/sgqa/mas3k_grouped_50shot_seed42/prototypes.pt \
  --image /path/to/query.jpg --candidates /path/to/candidates.json \
  --score-source predicted_iou --scores-output /path/to/quality.json
```

候选 JSON 使用项目现有字段：`orig_img_h`、`orig_img_w`、`pred_masks`（压缩 COCO RLE counts 字符串）、`pred_scores`。每次命令只接受一种分数来源；Python 接口允许每个候选指定来源。默认禁止覆盖已有库或结果，重复构库时使用新的输出目录。

如生成这些候选，SAM3 调用方继续使用 `/data/hong/sam3_agent/sam3.pt`；SGQA 仅消费结果，不再加载该权重。

## Python API 与分数含义

```python
from sam3_agent.sgqa import SGQAScorer
from sam3_agent.sgqa.config import load_config

config = load_config("sgqa_config.yaml")
scorer = SGQAScorer.from_config(
    config, "outputs/sgqa/mas3k_grouped_50shot_seed42/prototypes.pt"
)
qualities = scorer.score(
    image_path="query.jpg",
    masks=masks,  # 原图 H×W 数组，非零像素为前景
    native_scores=sam_scores,
    score_sources="predicted_iou",
)
records = [quality.to_dict() for quality in qualities]
```

`semantic_score` 取候选池化特征对所有类别原型的最大余弦值并截断到 [0,1]，`best_class` 为对应类别；保留未截断的 `raw_cosine`。`fusion_score = sqrt(semantic_score × clip(native_score, 0, 1))`。截断是为处理负余弦值及越界预测的明确数值约定，不是概率校准。

- 框/交互分割用 `predicted_iou`，对应论文中的几何质量信号。
- 文本分割用 `concept_confidence_proxy`，SAM3 文本置信度不是预测 IoU，融合结果只是 SGQA 的近似适配。
- `best_class` 与分数回答“最像库里的哪一类”，不保证符合某个 Agent 查询目标。模块不接收查询类别。

查询特征按图像内容缓存，切换图片自动替换，也可调用 `clear_cache()`。空候选直接返回空列表；尺寸不符、空掩码、非有限输入会报错，不伪造零分。

## 验证与论文差异

```bash
python -m pytest -q tests/test_sgqa.py
```

此版本复现原型匹配与几何平均评分，使用用户指定的水下 DINOv3 和已有 SAM3 候选；没有论文的网格候选生成、SGQA 排序和 NMS，也没有 Agent 接入。构库掩码可能覆盖同类多个实例，按整张前景集合使用，不把连通区域擅自当成实例。真实构库和评分冒烟测试用于验证可运行性，不能证明论文 AP 或下游准确率提升。

本机已完成 150 项项目测试、真实权重严格加载、LoRA 前向贡献检查、采样复现与原始 37 类覆盖检查。最终库有 80 个 1024 维原型（20 类，每类 4 个原型）。历史文本候选与框候选均已完成实际评分，结果与验证报告保存在库目录的 `smoke_text_scores.json`、`smoke_box_scores.json` 和 `validation.json`。
