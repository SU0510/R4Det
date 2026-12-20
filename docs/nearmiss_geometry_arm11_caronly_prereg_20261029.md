# 近失带几何修复 A11 预注册：Car-only rotated-3D IoU（2026-10-29，开跑前冻结）

## 1. 唯一问题

A 簇所有已完成 24e/截断臂里，唯一跨臂同向为正的信号是 Car 3D moderate strict：

- Arm1 全类 IoU：Car@0.5 约 `+5.3`
- A6a `class_weights=[1,0,1,1]`：Car `+3.11`
- C3 高度分箱：Car `+1.11`

但 Arm1、A6a、C3 的 Overall 都没有稳定过门，而且都伴随保护类/其他类损伤。
A6a 的 Car near-miss 只下降 `7.1%`，未过 `≥20%` 机制门，因此“Car 增益来自 Car
自身几何”仍未被证明。

本臂只回答：

> **只给 Car positive anchors 加 rotated-3D IoU 回归梯度时，Car@0.5 是否仍然提升，
> 且 Overall 能否在不伤害 Ped/Cyc/Truck 的情况下过门？**

## 2. 冻结配方与唯一变量

- 基线：`fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022`
  （ep12–16 Overall 3D moderate `38.5453`；三 seed 均值 `37.8594 ± 0.8128`）。
- 源码快照：`4aadf64fa80cd5629256492c3a9c4402c71248ed`（pre-Doppler，包含
  rotated-IoU class-weight 与退化框 sanitize 护栏）。
- config：
  `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_iou3d_caronly_20261029.py`
  - SHA256 `e65b70ec083291bec3d79056ca85291b1be31fc629fd638be6167865a43b387a`
- 唯一研究变量：
  `loss_bbox3d.class_weights=[0.0, 0.0, 1.0, 0.0]`，类别顺序
  `('Pedestrian','Cyclist','Car','Truck')`。即只有 Car 正样本进入 IoU loss。
- 其余保持 baseline：N3、BPTT0、ConcatConv、no2d/noIGDR、anchors、assigner、
  SmoothL1、AdamW、bs2+GA2、24e cosine、lr `1.5e-4`、seed0、deterministic、
  anomaly off、val 每轮 2040 帧、checkpoint interval 2。
- 起点：`checkpoints/pretrained_tj4d.pth`；不使用 Arm1/A6a/C3/Q checkpoint。
- 训练：DDP3 GPU5/6/7；work_dir 待启动脚本写入
  `/data/lurui/work_dirs/iou3d_caronly_seed0_20261029`。

## 3. 启动/健康门

- 前 200 iterations：`loss_bbox3d` 有限；至少一次非零；grad norm `< 50`；无 NaN/OOM。
- ep1 val Overall 3D moderate `>= 10`。
- 任一项失败：受控停止并归因，不跑满 24e。

## 4. 主性能门（seed0 配对）

同时报告 ep12–16（n=5）与 ep12–18（n=7），并对照三 seed 基线作为上下文：

1. Car 3D moderate strict 两个窗口均 `>= +2.0`；
2. Overall 3D moderate 两个窗口均 `>= +1.0` 且同号；
3. Pedestrian loose、Cyclist loose 两个窗口损失均不超过 `1.0`；
4. Truck strict 两个窗口损失不超过 `1.0`；
5. 全轮峰值与 best saved 只作完整记录，不能替代固定窗口裁决。

## 5. 机制门

在 ep14 或 ep16 同 epoch 对照 seed0：

- Car near-miss（0.25–0.5）数量下降 `>= 20%`；
- Car TP 数量增加；
- 不能只出现 Car BEV/2D 提升而 3D strict 不升；
- 若 AP 过门但机制门失败，判为“非 Car 几何路径”，不得进入组合。

## 6. 止损与后续

- ep12–18 若 Overall 相对 seed0 亏超过 `2.0`，允许提前停。
- 不允许根据峰值、单轮或 best saved 更换裁决端点。
- **PASS**：另行预注册 seed1/2，完成论文级三 seed 复现。
- **Car 涨但 Overall 不过门**：A 簇停止继续加 loss；只允许另行评估结构隔离。
- **Car 也不涨**：A 簇整体归档，转 B1 assigner 或 C1 深度监督，不与本臂混合。
- 本 run 不启用 Q、Doppler action、C3、B8 或任何组合模块。

## 7. 预期与证据边界

- 该臂是机制隔离实验，不是超参扫描；`loss_weight` 固定 `1.0`，类别权重固定为上述四元组。
- 单 seed0 通过只能授权 seed1/2 复现，不能直接作为论文最终结论。
- 证据将由训练目录、runtime receipts、完整 24×81 AP 曲线和 Car near-miss/TP 审计组成。
