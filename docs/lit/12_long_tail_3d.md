# 12 · 长尾 3D 检测、语义层次与难负样本

> 面向 R4Det Pedestrian/Truck AP 与 BASQ hierarchy/safe-band。核验日期：2026-11-26。
> 证据级：A=原论文与官方关键实现均已核验；B=原论文/元数据已核验但原表或代码未完整复核；C=二手/仅摘要。

## 一句话结论

R4Det 的 KITTI 四类不是 LVIS 式千类长尾，Pedestrian 与 Truck 的低 AP 同时受 **样本量、尺度/几何难度、背景误检、分类—定位错配** 影响。最成熟的做法不是直接搬 Class-Balanced/Seesaw 权重，而是 “层次共享 + 类别条件边界学习 + 严格同协议消融”。

## 1. 先分清三种“不平衡”

| 类型 | 定义 | R4Det 对应 | 首选机制 |
| --- | --- | --- | --- |
| 类别样本不平衡 | 每类实例数差异 | Truck 少、Car 多 | class weight / logit adjustment / Seesaw，需验证 |
| 正负样本不平衡 | dense anchors 中背景远多于 GT | 全类别，尤其 Ped 难负例 | focal/QFL、boundary mining、safe-band |
| 难度/尺度不平衡 | 小目标、远距离、弱雷达回波、遮挡 | Pedestrian 显著，Truck 尺寸差异 | 多尺度特征、语义层次、uncertainty conditioning |

只处理第一类，可能把 Pedestrian 的背景误检放大；只处理第二类，不能解决 Truck 的类条件几何不足。

## 2. 长尾检测方法卡

### LVIS：问题定义与评测基准（证据 B）

- *LVIS: A Dataset for Large Vocabulary Instance Segmentation*，CVPR 2019，arXiv `1908.03195`。
- 1000+ 类、自然 Zipf 分布；rare/common/frequent 三类统计是长尾研究的基础语言。
- 能迁移：用类别频次、每类 AP、false positive 来源拆解问题。
- 不能迁移：LVIS 的类频率与 KITTI 四类完全不同；不能把 Truck 简单称作 LVIS rare class。

### Class-Balanced Loss（证据 B）

- *Class-Balanced Loss Based on Effective Number of Samples*，CVPR 2019，arXiv `1901.05555`。
- effective number `(1-beta^n)/(1-beta)`，权重取其倒数；官方参考为 TensorFlow，commit `1d7857208a2abc03d84e35a9d5383af8225d4b4d`，MIT。
- 适合：真实类别样本数差异明显、head class 淹没 tail 的场景。
- R4Det 风险：dense detection 的有效样本数不是原始 GT 数；背景、ignore、难负例都会改变权重语义。
- 参考实现：`code/long_tail.py::effective_number_weights`。

### EQL / LOCE：分类均衡与特征采样（证据 B）

- 正确标题：*Exploring Classification Equilibrium in Long-Tailed Object Detection*，ICCV 2021，arXiv `2108.07507`。
- EBL 用类别 mean classification score 指导决策边界 margin；MFS 对弱类特征过采样，二者协作。
- 能迁移：监测每类训练期 score 分布，识别 Truck/Ped 的边界偏移。
- 不能直接迁移：MFS 是特征缓存/重采样管线，会引入额外状态与显存；BASQ v2 不应同时加入。

### Seesaw Loss（证据 B）

- *Seesaw Loss for Long-Tailed Instance Segmentation*，CVPR 2021，arXiv `2008.10032`。
- mitigation factor 按累计样本比降低尾部类别受到的过度负样本惩罚；compensation factor 提高误分类惩罚。
- 官方仓库 `megvii-research/SeesawLoss` 已不可达；可核验实现为 MMDetection `v2.28.2` commit `e9cae2d0787cd5c2fc6165a6061f92fa09e48fb1` 的 `seesaw_loss.py`。
- MMDetection 使用 softmax 分类、累计样本 buffer，并对背景/ objectness 通道做专门处理。
- R4Det 风险：R4Det 是 sigmoid per-class 分类；直接套 softmax Seesaw 会改变类别互斥假设。
- 参考实现只覆盖 one-hot `[N,C]`，用于理解公式，不直接替换生产 head。

### DisAlign（证据 B）

- *Distribution Alignment: A Unified Framework for Long-tail Visual Recognition*，CVPR 2021，arXiv `2103.16370`。
- 两阶段：先训练 base model，再做 adaptive score calibration + generalized re-weighting。
- 官方仓库 `Megvii-BaseDetection/DisAlign`，commit `a2fc3500a108cb83e3942293a5675c97ab3a2c6e`，Apache-2.0。
- 能迁移：把训练分布与测试/推理分布分开校准，而不是训练中反复调权重。
- 不能直接迁移：两阶段流程与当前 18e 正式协议不等价；需要独立预登记实验。

### LogitNorm（证据 B）

- *Logit Normalization for Long-tail Object Detection*，arXiv `2203.17020`。
- 对 logit 做归一化，缓解 sampler 导致的 label prior shift 和背景—前景比例失衡。
- 能迁移：作为廉价 baseline，检查 Truck/Ped 是否被 logit scale 偏差压低。
- 风险：会改变 score 分布，因此 top-K/NMS 阈值和 calibration 必须重评；不能与 QFL joint score 无对照叠加。

## 3. 长尾 3D 与层次结构

### LT3D（证据 A）

- *Towards Long-Tailed 3D Detection*，CoRL 2022，arXiv `2211.08691`。
- 正确官方仓库：`neeharperi/LT3D`，commit `e33189aa09f282cf555b64dba1654eb0c14464a6`，Apache-2.0。
- 三项贡献：长尾 3D benchmark、hierarchical loss、层级诊断 metric；并指出 RGB 对细粒度尾部类别重要。
- 已核验代码：coarse heatmap 由组内 fine-class heatmap 相乘得到。
- 外部结果：论文报告全类平均 AP 提升及 stroller 等稀有类显著提升；这是 nuScenes/Argoverse 外部结果，不是 R4Det 已复现。
- BASQ 对应：`Ped/Cyc -> Vulnerable`、`Car/Truck -> Vehicle` 的 train-only hierarchy head；推理仍只输出四细类。
- 风险：R4Det 的粗类只有两组，层次信号弱于 LT3D 多层语义树；必须做 `hierarchy off` 消融。

### LT3D late fusion（证据 B）

- *Long-Tailed 3D Detection via Multi-Modal Fusion*，arXiv `2312.10986`；元数据标记 To appear in IJCV，项目页 `cc50121/lt3d-lf`。
- 独立训练 LiDAR/RGB detector，再做 late fusion；稀有类更依赖 RGB，image-plane association 对深度误差更稳健，score-calibrated fusion 最好。
- 对 R4Det：支持“尾部类别需要语义/图像证据”，但 R4Det 是 radar-camera 融合且 SGCB 已在共享 BEV 上改几何；late fusion 与现有结构不同，不能直接移植。

### SemLT3D（证据 B）

- *SemLT3D: Semantic-Guided Expert Distillation for Camera-only Long-Tailed 3D Object Detection*，CVPR 2026，arXiv `2604.18476`。
- language-guided mixture-of-experts + CLIP-informed semantic projection distillation。
- 证据级 B：论文元数据已核验，官方代码未核验；不把具体增益当已复现事实。
- 对 R4Det：说明“语义先验可帮助尾部类”，但 CLIP/MoE 会显著增加模型与训练复杂度，不适合作为 BASQ v2 默认增量。

## 4. Pedestrian / Truck 的针对性设计

### Pedestrian

主要瓶颈通常是：小尺度正例少、背景结构相似、IoU 软目标噪声大、cls 分数高但定位差。

优先级：

1. Ped/Cyc 层次共享语义特征，保留细类输出。
2. Ped 专属 boundary mining 与 per-class ranking macro。
3. SGCB `logvar/gate` 条件化质量残差，检查是否真正降低高不确定区域的 FP。
4. 多尺度/高分辨率分支属于更大改动；先用 pre-NMS recall 判断是否值得。

### Truck

主要瓶颈通常是：长尾类别先验、大尺寸各向异性旋转框回归、与 Car 语义相似导致误分类、IoU 对角度误差敏感。

优先级：

1. Truck 专属 ranking negative quota 与 class-conditional quality target。
2. Car/Truck 共享 vehicle hierarchy，但监控 Truck 是否被 Car 吸收。
3. 旋转 3D IoU 分箱（角度、尺寸、距离）定位回归误差。
4. 类别权重/Seesaw 只作为单独消融，不与 hierarchy/ranking 同时调。

## 5. 安全监督边界

BASQ safe-band：

- Ped/Cyc：IoU `[0.20, 0.25)`；
- Car/Truck：IoU `[0.35, 0.50)`；
- 只对 `label_weights == 0` 的背景生效，权重 0.1；
- 不改变 label、bbox target、direction target 和正负索引。

它解决的是“分类已经接近正例、定位略差”的边界负例，不是通用类别重加权。当前 +2.16 仅是 post-NMS oracle 上界，不能作为 deployable AP 或论文主结果。

## 6. 对 BASQ v2 的决策

| 候选 | 优先级 | 理由 | 停止条件 |
| --- | --- | --- | --- |
| hierarchy 消融强化 | P0 | 已实现，代价低，直接验证共享是否有效 | Truck AP 降或 Car AP 被吸走 |
| Ped/Truck boundary pair 重排 | P0 | 直接对应 APE/PISA，仍保持推理不变 | pre/post-NMS recall 无改善 |
| Class-Balanced / Seesaw | P1 | 需要独立单变量臂，易与 dense 背景混淆 | 背景 FP 上升或训练不稳 |
| DisAlign 两阶段 | P2 | 流程改造成本高 | 18e 协议无法公平对照 |
| CLIP/MoE | P2 | 复杂度和外部分布风险高 | 无官方可运行实现或收益证据 |

## 7. 代码与证据入口

- 官方/固定 commit：`CODE_INDEX.md`
- clean-room 参考：`code/long_tail.py`
- 项目结果与 oracle 边界：`docs/training_runs_full.md`、`docs/evidence/`
