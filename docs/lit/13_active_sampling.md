# 13 · 主动点采样、pillar 采样与跨模态候选

> 核验日期：2026-11-26。本文只讨论 detector 内部如何选择点/候选，不把“主动学习选帧”混为一谈。

## 一句话结论

AS-Det 的 active sampling 是 **在 pillar/point set 内部学习选择信息点**，不是标注预算下的主动学习。对 R4Det 的价值取决于瓶颈是在“点没采到”还是“采到了但融合/几何没用好”；目前应先做只读召回探针，再决定是否改采样。

## 1. 概念边界

| 机制 | 选择对象 | 训练信号 | 推理开销 | 与 R4Det 的关系 |
| --- | --- | --- | --- | --- |
| PointPillars fixed sampling | 每个 pillar 内固定/随机点 | 无专门采样梯度 | 低 | radar pillar 编码基线 |
| AS-Det active sampling | pillar 内 point/feature | detection loss + distillation/KL | 增加轻量采样网络 | 可能改善稀疏 Ped/远距 Truck 表示 |
| 主动学习 CRB | 选哪些帧/点云去标注 | generalization/信息量/标注成本 | 主要在数据侧 | 与模型内采样不同 |
| BASQ deployment mining | dense anchor candidate | AP ranking/top-K loss | 推理不变 | 已实现，不需重复 |

## 2. PointPillars：固定 pillar 编码的参照（证据 B）

- *PointPillars: Fast Encoders for Object Detection from Point Clouds*，CVPR 2019，arXiv `1812.05784`。
- 将点云组织成竖直 pillar，用 PointNet 学特征，再交给标准 2D BEV backbone/head。
- 论文报告在 KITTI 上兼顾速度与精度；这些是 LiDAR 外部结果，不能直接外推到 4D radar。
- 对 R4Det：radar pillar 的固定采样会丢弃稀疏点分布信息，但 R4Det 的 camera 分支可能补偿部分语义；必须用“仅 radar 分支召回”判断采样是否是瓶颈。

## 3. AS-Det：学习式 point sampling（证据 A）

### 论文与代码身份

- 正式论文：*AS-Det: Active Sampling for Adaptive 3D Object Detection in Point Clouds*，AAAI 2025，DOI `10.1609/aaai.v39i3.32281`。
- 官方仓库：`ZehuanYuan/AS-Det`，commit `4d6b5a8e9a193bcf43fb0e10c09bcc70e6b6f402`，GPL-3.0。
- **身份纠错**：arXiv `2301.09249` 是 Yadan Luo 等人的 *Exploring Active 3D Object Detection from a Generalization Perspective*（ICLR 2023，证据 B），研究主动学习选点云/标注，不是 AS-Det。两者作者、任务、代码均不同。

### 已核验机制

- 输入 point features 与点坐标，soft sampling 产生权重；
- top-k hard index 构造 `hard`；
- straight-through 权重：`score = hard - soft.detach() + soft`；
- 前向使用离散 hard 权重，反向保留 soft 梯度；
- 用 focal KL 将 student sampling 对齐 teacher/多尺度目标，权重 detach。

### 能迁移

- 轻量 sampling module 插入 radar pillar encoder，不改变检测头接口；
- 对 Pedestrian/远距 Truck 等稀疏目标，可学习保留少量高信息点；
- 可与 SGCB 几何残差正交，但必须单变量验证。

### 不能直接迁移

- GPL-3.0 源码不能无审查复制；`code/active_sampling.py` 是 clean-room 数学参考。
- AS-Det 的 LiDAR/4D radar 点云密度、pillar 划分、检测 backbone 与 R4Det 不同。
- 增加采样网络会改变 FLOPs、显存和确定性；正式对照必须报告训练/推理成本。

### R4Det 最小验证

1. 只读探针：对 GT pillar 比较 fixed points 与 density/top-energy points 的 recall，按距离、类别、radar point count 分箱。
2. 若 fixed sampling 已保留高 recall，停止；不要为了“创新”改采样。
3. 若召回缺口集中 Ped/Truck，先做固定 oracle sampling 上界，再决定 AS-Det 式学习采样。
4. 训练臂必须固定 camera 分支、SGCB、batch/world/BPTT/lr，只替换 sampler。

## 4. 仓库已有相关方向

- `07_radar_only.md`：SMURF、RadarNeXt、TransRAD 等 radar 编码/增强工作。
- `02_radar_camera_temporal.md`：跨帧 radar-camera 融合与状态传播。
- `08_multimodal_fusion.md`：候选级融合、稀疏 query、写回结构。

这些文件解决的是“特征如何表示/融合”，AS-Det 解决的是“输入点如何选择”；只有先证明采样瓶颈，叠加才有意义。

## 5. 对当前项目的决策

- **BASQ v1 不需要改 sampler**：它已在 dense anchor 层做 deployment-aligned mining，与 point sampling 不冲突。
- **P0**：radar fixed-sampling recall 探针。
- **P1**：若探针阳性，做 fixed oracle -> learnable sampler 的单变量阶梯。
- **停止条件**：oracle sampling 对 Ped/Truck pre-NMS recall 无提升，或 camera 分支已完全补偿；此时改采样不会提升最终 AP。

## 6. 代码入口

- 官方/固定 commit：`CODE_INDEX.md`
- clean-room 参考：`code/active_sampling.py`
- 测试：`tests/test_lit_reference_code.py`
