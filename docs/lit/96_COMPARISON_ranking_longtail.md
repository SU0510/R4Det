# 96 · 排序/质量 × 长尾/层次：选型综合

> 输入：`11_ranking_ap_quality.md`、`12_long_tail_3d.md`、`13_active_sampling.md` 与现有 05/07/08 卡片。
> 目的：决定哪些机制进入 BASQ v2，哪些只做诊断，哪些明确停止。

## 1. 选型矩阵

| 机制 | 直接瓶颈 | 推理变化 | 实现风险 | 与 SGCB/BASQ 关系 | 决策 |
| --- | --- | --- | --- | --- | --- |
| QFL joint score | cls 与 IoU 表征不一致 | 有：top-K/NMS 用 joint score | 中 | BASQ 基础 | 保留 |
| Varifocal soft target | IoU-aware ranking | 同 QFL | 中 | 可做 loss 单变量消融 | P1 |
| AP-Loss custom backward | 分类 loss 非 AP 目标 | 无 | 高：autograd/optimizer | BASQ pairwise 的上位替代 | 暂缓 |
| APE adaptive pair | ranking pair 信息量低 | 无 | 中：pair 选择超参 | 可改进 boundary ring | P0 探针 |
| TOOD alignment mining | 分类/定位任务不对齐 | 无 | 中：2D center 约束不可搬 | deployment miner 可借鉴 metric | P0 探针 |
| PISA prime samples | 样本 AP 贡献不同 | 无 | 中 | 支持 per-class quota/边界样本 | 已部分覆盖 |
| PAA/FreeAnchor | 固定 assignment 不合理 | 无 | 高：改全监督链 | 与 safe-band 相邻但不等价 | 暂缓 |
| Hierarchy loss | 尾部类语义共享不足 | 无：train-only head | 低 | BASQ 已实现 | P0 消融 |
| Class-Balanced/Seesaw | 类别样本不平衡 | 无 | 中：背景语义改变 | 与 QFL/ranking 可能重复 | P1 独立臂 |
| DisAlign | 训练/测试 prior 不一致 | 校准阶段有 | 高：两阶段协议 | 与 18e 主协议不同 | P2 |
| AS-Det sampler | 输入点信息丢失 | 有：sampler 前向 | 中高：GPL/成本/密度差异 | 与 dense candidate mining 正交 | 先探针 |
| Evidential/ensemble uncertainty | 置信度不可靠/OOD | 有/训练成本高 | 高 | 需先证明 logvar 不足 | P2 |

## 2. 组合与冲突

### 可以组合，但必须单变量验收

- **QFL + TOOD metric mining**：都服务 joint score，但 mining metric 与 loss target 是两层机制。
- **Hierarchy + per-class ranking**：粗类共享特征，细类保持 AP 边界。
- **Safe-band + SGCB uncertainty**：safe-band 定义难负例，uncertainty 提供条件；不能把二者当一个机制解释。
- **Temperature scaling + joint score**：用于 calibration 诊断，不改变排序；AP 与 ECE 必须同时报告。

### 不应同时叠加

- AP-Loss custom backward + pairwise ranking + Varifocal：三者都在改分类优化目标，无法归因。
- Seesaw + Class-Balanced + DisAlign：都在改类别先验/权重，容易把背景误检变化误当尾部收益。
- PAA/FreeAnchor + safe-band：同时改 assignment 与负例权重，正负样本边界会重叠。
- AS-Det sampler + SGCB geometry + hierarchy：多个表示层同时改，无法判断 Ped/Truck 收益来源。

## 3. BASQ v2 的最小实验阶梯

### P0：只读探针，不改训练

1. `raw cls × 3D IoU target` 与 TOOD metric 对现有 boundary candidates 重排。
2. 按 Ped/Truck、距离、radar point count 统计：
   - pre-NMS recall@1000；
   - post-NMS recall@300；
   - FP 中 safe-band 比例；
   - high-IoU FN 比例；
   - joint-score ranking AUC。
3. 输出“现有 miner 已覆盖/未覆盖”的样本清单与证据 JSON。

**停止条件**：重排没有增加高 AP 误差 pair 覆盖，或未覆盖样本主要是回归失败而非排序失败。

### P1：单变量训练臂

按顺序，每次只改一处：

1. hierarchy off/on；
2. boundary pair metric raw -> TOOD-style；
3. QFL -> Varifocal；
4. ranking weight 0.20 -> 预登记的一个替代值；
5. class weight 单独臂，不与前四项叠加。

每个臂固定初始化/resume lineage、world/effective batch、seq_len、BPTT、18e horizon、lr/scheduler、deterministic、物理 GPU 集合。

**停止条件**：连续两个同协议重复中 Ped/Truck AP 无一致改善，或 Car AP 下降超过预登记阈值。

## 4. 验收口径

- 排名主判据：`pts_bbox/KITTI/Overall_3D_moderate` 的 Peak-3 Mean，必须写均值与 3 个 epoch。
- 论文数字：Best Val + epoch。
- 稳定性：ep12–16 mean/median 只作体检。
- 机制指标：pre/post-NMS recall、Ped/Truck AP、ranking AUC、safe-band FP 比例、logvar/gate 分箱误差。
- 外部结果：AP-Loss/Varifocal/TOOD/LT3D/AS-Det 的数字只放在“原论文报告”，不得填入 R4Det 结果表。
- Oracle：safe-band +2.16 是 post-NMS oracle 上界，不是部署结果。

## 5. 当前结论

BASQ v1 已经覆盖最成熟的 QFL + deployment mining + ranking + hierarchy + safe-band 组合。下一步不是扩大模块数量，而是用只读探针证明 **候选边界或排序目标** 仍是瓶颈；若探针阴性，应转向回归/尺度/采样，而不是继续改 loss。
