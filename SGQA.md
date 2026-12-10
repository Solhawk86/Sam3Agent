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

核心评分 API 复现原型匹配与几何平均评分，使用用户指定的水下 DINOv3 和已有 SAM3 候选。网格候选生成、SGQA 排序和 NMS 由下文的独立评估入口实现，尚未接入 Agent。构库掩码可能覆盖同类多个实例，按整张前景集合使用，不把连通区域擅自当成实例。真实构库和评分冒烟测试用于验证可运行性，不能证明论文 AP 或下游准确率提升。

对照论文 §3.1、§3.4 和 §4.1，核心最大余弦与几何平均分别对应式 (1)、式 (4)。论文完整流程还要求将 Q 同时用于 NMS 排序及最终检测置信度，并使用 predicted IoU > 0.4、NMS IoU 0.5、最多 100 个检测；独立网格评估入口已实现这些步骤，评分 API 的其他调用方仍需自行处理候选。GT 框内三选一和前景并集 IoU 不等价于论文的全图实例 AP 协议。

掩码到特征网格的具体插值和边界阈值在论文中未明确：当前参考 token 以 coverage > 0 筛选后等权聚类，查询 token 按 coverage 加权平均。这是需要验证的实现约定，不能声称与作者实现完全一致。负余弦截断也是显式数值约定；PCA 在论文中用于诊断可视化，并非语义评分必需步骤。

本机已完成 150 项项目测试、真实权重严格加载、LoRA 前向贡献检查、采样复现与原始 37 类覆盖检查。最终库有 80 个 1024 维原型（20 类，每类 4 个原型）。历史文本候选与框候选均已完成实际评分，结果与验证报告保存在库目录的 `smoke_text_scores.json`、`smoke_box_scores.json` 和 `validation.json`。

## 完整 GT 框对照评估

安装评估依赖 `pip install -e '.[sgqa-eval]'`，使用新输出目录执行：

```bash
PYTHONNOUSERSITE=1 python -m sam3_agent.sgqa.gt_box_evaluation \
  --config sgqa_config.yaml --gpu-id 3 \
  --output-dir result/sgqa_gt_box_eval_new

# 实验结束后，生成中文报告、分层诊断与改善/退化案例图
PYTHONNOUSERSITE=1 python -m sam3_agent.sgqa.evaluation_report \
  result/sgqa_gt_box_eval_new

# 独立解码全部候选，复核公式、真实 IoU、所选掩码和导出统计
PYTHONNOUSERSITE=1 python -m sam3_agent.sgqa.evaluation_audit \
  result/sgqa_gt_box_eval_new
```

该入口重新随机抽取训练集参考图并构库，默认使用配置中的 seed=42、每个合并类别最多 50 张。模型仍由 MAS ddp 代码加载。测试使用完整 `MAS3K_new/test/Image` 和 `test/binary_label`，直接导入并调用 `sam3/scripts/gt_box_image_upper_bound.py` 的模型构造、连通区域提取和推理函数；原脚本不作修改。

每个面积至少 10 像素的 GT 连通区域提供一个框；保留原脚本生成的三个候选及其真实 `predicted_iou`。分别以 SAM3 原始分数、当前模块的全库最大 DINO 余弦分数、SGQA 几何平均分数选择一个候选，再取所有框所选掩码的前景并集。三种方法使用相同候选池，均不以真实 IoU 选结果。原脚本按 GT IoU 选择的结果单列为 componentwise oracle，并检查重建并集与原脚本逐像素一致。

GT 掩码另用于语义 Top-1/Top-3 和混淆矩阵。`gt_assisted` 是将 GT 区域的语义分数与每个预测候选的 SAM3 分数融合的跨掩码诊断；同一框的 GT 语义值固定，通常不会改变 SAM3 排序。它不能解释为对 GT 掩码预测了 IoU，也不能作为可部署方法。空预测候选留在候选池中，评估器将其语义和融合分数设为零并单独统计；核心评分 API 仍拒绝空掩码。

输出包括可复现的抽样清单及原型库、运行配置与原脚本摘要、逐候选 RLE 和三种分数、各方法的 PNG 并集、逐图/逐候选/逐区域/逐类 CSV、`summary.json`、质量散点图与类别混淆图。统计包含 IoU/Dice/误检漏检、类别宏平均、配对图像 bootstrap 95% 区间、候选排序一致性、oracle 差距、质量识别 AUROC/AP 和分数分布。质量识别 AP 不是实例分割 AP；余弦及融合分数不是校准的 IoU，MAE 仅作分数偏差诊断。与支持集文件内容相同的测试图排除出主结果，并报告计数。

这是 GT 框条件下的分数排序实验，不能代表自动检测召回或 Agent 端到端效果；连通区域也不等同于人工实例标注。单次随机库的配对区间只反映图像抽样不确定性，不包含不同支持集种子的变化。

## 网格候选对照与模型验证

先验证指定 checkpoint 逐参数加载一致、24 层 Q/V LoRA 生效、特征可重复及原型库指纹匹配，再用同一原型库运行全图网格实验：

```bash
export PYTHONNOUSERSITE=1
python -m sam3_agent.sgqa.model_validation --gpu-id 1 \
  --bank result/sgqa_gt_box_eval_20261020/prototypes.pt \
  --output result/sgqa_grid_new/model_validation.json
python -m sam3_agent.sgqa.grid_evaluation --gpu-id 1 --batch-size 128 \
  --output-dir result/sgqa_grid_new \
  --validation result/sgqa_grid_new/model_validation.json
python -m sam3_agent.sgqa.grid_report result/sgqa_grid_new
python -m sam3_agent.sgqa.grid_audit result/sgqa_grid_new
```

`--bank` 可指定其他库，默认复用上述 GT 框实验库；`--limit` 仅用于明确的小规模检查。长实验按图像原子保存，可用相同参数加 `--resume` 补跑尚未完成的图像。模型验证能证明指定权重和 LoRA 被实际使用，不独立证明权重的原始训练数据来源；alpha=16 依据 MAS 同权重配置，checkpoint 不保存该超参数。

每图使用 32×32 个网格中心作为 **1024 个独立单点提示**，每点保留三个 SAM3 候选。统一过滤 predicted IoU > 0.4 和空掩码，三种方法共用候选池、类别无关框 NMS IoU=0.5 与全图最多 100 个结果，只替换排序及输出置信度。第四个 `paper_baseline` 对照使用几何 NMS、语义最终置信度。所有方法的类别标签来自同一原型匹配结果，GT 类别不进入候选筛选。论文未明确 NMS 的框/掩码及类别处理，本实验将上述选择显式固定，不能宣称所有细节与作者源码一致。

批量语义路径复用相同的覆盖率加权池化和最大原型余弦，专项测试和真实候选与 `SGQAScorer.score` 对照误差需小于 2e-6。SAM3 布尔输出优化仅省去最终 float32 CPU 副本，实际解码与后处理不变；首次运行逐像素比较原接口输出和预测分数。不改动 SAM3 或 MAS 源文件。

产物含 `model_validation.json`、`run_config.json`、`candidates/*.json.gz`（全部共同过滤后的候选 RLE 及分数）、`images/*.json`（每图选择及指标）、`per_candidate.csv.gz`、`per_image.csv`、`summary.json`、`report.txt` 和图表。`grid_audit` 用独立 torchvision NMS 与 RLE 合并核对已有结果，增量审计的 `complete` 只有覆盖全部预期图像后才为 true。

COCOeval 计算带类别及无类别的 **连通区域代理 AP/AR**；由于标注是二值前景连通区域，不能称为可靠的人工实例 AP。另报候选质量相关性、Top-1/5/10/100 前景并集 IoU、召回率、逐类结果及配对图像区间。大量候选含背景，Top-100 前景 IoU 可能很低，不能单独代表检测排序能力。
