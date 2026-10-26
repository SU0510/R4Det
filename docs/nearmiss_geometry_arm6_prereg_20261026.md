# 近失带几何修复臂 6 预登记：类别条件旋转 3D IoU 损失（2026-10-26）

## 由来：Arm1 的裁决与类分裂证据

Arm1（全类 IoU 损失，w=1.0）双口径已定档：

| 口径 | 基线 N3 BPTT0 | Arm1 | Δ |
|---|---|---|---|
| ep12–16（n=5） | 38.5453 | 39.2445 | **+0.699** |
| ep12–18（n=7） | 39.2083 | 39.1276 | **−0.081** |

双口径异号且均未过 +1.0 ⇒ **Arm1 按现状不过门**。但逐类拆分显示这不是噪声，
而是稳定、跨 8 个 epoch 无一例外的类分裂（ep12–18 口径）：

| 类 | 基线 | Arm1 | Δ | 判定 |
|---|---|---|---|---|
| Car @0.5 | 52.859 | 58.155 | **+5.30** | 稳定正（ep12–19 每轮 +3.9~+7.0） |
| Truck @0.5 | 28.424 | 29.855 | +1.43 | 弱正（8 轮里 5 正 3 负） |
| Ped @0.25 | 27.633 | 27.689 | +0.06 | 中性 |
| Cyclist @0.25 | 47.917 | 40.811 | **−7.11** | 稳定负（ep12–19 每轮 −4.7~−10.9） |

关键机制线索（Cyc 分档，ep12–16 均值）：**strict −0.36 / loose −5.79**。高分
框几乎没动，掉的全是 0.25–0.5 这一档：IoU 项把 Cyc 本来刚过 0.25 的框推到了
0.25 以下。注意本损失在实现上**没有任何类别条件**（avg_factor 用
`num_total_samples`，与 SmoothL1 同口径；`class_weights` 此前不存在），所以这
不是实现里的类别缩放 bug，而是真实的优化竞争：Car 正样本数量级远多于 Cyc，
共享特征被 IoU 梯度主导。

## 本臂要回答的唯一问题

**把 Cyclist 从 IoU 项里摘掉之后，Car 的增益还在吗？**

- 如果还在 → 类分裂是可拆的，得到一条"只对 0.5 门槛类做几何压制"的可用臂；
- 如果消失 → 说明 Car 的增益本质上是抢 Cyc 的容量，A 簇路线要整体改写。

## 唯一变量与源码边界

- 基线：`fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022`（b403963）。
- 对比臂：Arm1 = 同配置 + 全类 IoU 项（w=1.0）。
- 本臂 config：
  `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_iou3darm_clsw_20261026.py`
  = Arm1 config 的 `loss_bbox3d` 增加 `class_weights=[1.0, 0.0, 1.0, 1.0]`
  （类序 `('Pedestrian','Cyclist','Car','Truck')`，Cyclist 权重 0）。**只改这一个
  数字向量**，不放宽/收紧其它任何东西。
- 代码改动（相对 Arm1，两处、均为 opt-in）：
  1. `mmdet3d/models/losses/rotated_iou_loss_lidar.py`：新增 `class_weights`
     参数与 `needs_labels` 属性；forward 增加 `labels` 参数，按
     `loss * table[labels]` 逐框缩放。
  2. `mmdet3d/models/dense_heads/anchor3d_head.py`：`loss_bbox3d` 调用点用
     `bbox3d_kwargs` 条件传 `labels[pos_inds]`；`needs_labels` 缺省 False ⇒
     **基线路径逐参数不变**。
- 单元校验（CPU，已过）：`tests/test_rotated_iou_class_weights.py`——核与
  `(B,N)` 形状约定、Cyc=0 时 Cyc 框梯度严格为 0、Car 梯度与全类臂逐元素相同、
  Cyc=0.2 时数值等于 `(Car项 + 0.2×Cyc项)/avg_factor`、缺 labels 必须报错。
- 已知边界：`diff_iou_rotated_3d` 的顶点排序 kernel 无 CPU 实现，单元测试用
  可微替身验证**配权逻辑**；几何本身沿用 Arm1 已验证的 yaw 取反约定
  （对评估器 max |ΔIoU| 4.6e-2）。

## 协议

与基线/Arm1 逐项相同：DDP3 GPU5/6/7、每 rank bs2+GA2、seed 0、deterministic、
anomaly off、24e cosine、lr 1.5e-4、val 每轮 2040 帧、checkpoint interval 2、
`pretrained_tj4d.pth`（SHA `5e158ff5…`）起点。
work_dir：`/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_iou3darm_clsw_seed0_20261026`。

## 预登记门（看结果前冻结）

1. **冒烟门（启动后立即）**：前 200 step `loss_bbox3d` 有限、非零，量级与
   Arm1 同期（Arm1 末期 ≈0.24）对比记录；grad_norm < 50；ep1 val ≥ 10。
   不过门 ⇒ 受控停止并归因。
2. **主端点（ep12–16 与 ep12–18 双口径，seed0 配对 vs 基线）**：
   - **有效可保留**：Car@0.5 或 Truck@0.5 至少一类 **≥ +2.0**，另一类不降
     >1.0，且 Overall 双口径 **均 ≥ +1.0 且同号**；
   - **无效**：两类均 < +1.0 ⇒ 判负归档；
   - 中间态 ⇒ 不提前宣传，按下面预测表判读，必要时补 seed1。
3. **保护类（本臂的核心观察对象）**：Ped@0.25、Cyc@0.25 双口径 |Δ| ≤ 1.0。
   Cyc 不要求回到基线以上，只要求**不再被吃**。
4. **机制验收**：跑完对 best saved 重跑 `tools/nearmiss_geometry_audit.py`
   （**对照组必须用基线同 epoch**，ep14/16 两边都有 checkpoint）：
   - Cyc 近失带对数应回到基线 ±10%（Arm1 时应显著高于基线）；
   - Car 近失带对数应比基线降 ≥20%（基线 Car 528 / Truck 154）。
5. **止损纪律**：ep12 前只在崩溃时停；ep12–18 内亏 >2.0 Overall 允许提前停。

## 预测表（先写死，防止事后编故事）

| 结果 | 含义 | 下一步 |
|---|---|---|
| Cyc 回基线、Car ≥+3、Overall ≥+1.5 | **H1：类分裂可拆**——IoU 项是干净可用的几何臂 | 28 日直接上 I 簇组合（A6+深度/高度），并补 seed1 |
| Cyc 回一半（−2~−3）、Car 退到 +2~3、Overall +0.5~1.5 | **H2：半可拆**——存在部分共享容量竞争 | 先 A6+seed1 定号；同时上单卡 screen 试 `class_weights=[1,0.2,1,1]` |
| Cyc 仍 −3 或更差（权重已为 0！） | **H3：不可拆**——IoU 梯度经共享特征伤害 Cyc，与损失权重无关 | 停止在损失层调权重；转 C 簇/独立回归分支，A 簇降级 |
| Car 增益跌到 ~0 | **H4：Car 的收益本质是抢 Cyc 容量** | A 簇整体改写：走 C2/C3 + D1，损失路线归档为负结果 |
| 训练不稳（grad 尖峰、loss_bbox3d 发散） | 实现或数值问题 | H3 保险丝：回归 LR ×0.1 单测一臂，先不判负 |

## 为什么选 Cyc=0 而不是 0.2

计划原文写的是"Ped/Cyc 0.2"，本臂改成 Cyc=0，理由是**归因干净**：0.2 会让
"回多少"混进权重效应，而 0 只有两种结局——回或没回，直接把 H1/H3 分开。
若 H2（半可拆），再用 `[1,0.2,1,1]` 单卡 screen 区分"权重够不够小"。Ped 保持
1.0 不动，因为它在两个口径上都只有 +0.06/+1.05，没有需要消除的伤害。

## 风险与边界（先记）

- 单 seed；效应量结论按 A 线判读规则（|Δ|≥1.0 且双口径同号）执行。
- Cyc 权重 0 会让 Cyc 的几何完全交回 SmoothL1（与基线一致），因此本臂**不能**
  回答"Cyc 的 0.30 m 高度误差怎么修"——那是 C3/F 簇的活。
- 若 H4 成立，Arm1 的 Car +5.3 就不能算作"几何修复机制的贡献"，只能算作
  类间重分配；写论文时必须这么写。

## 修订记录 1（2026-10-26 06:05Z，第一次启动崩溃后、任何比较数据产生之前）

**事实**：首次启动 04:33Z，ep1 val = 23.493 完成后，在 **ep2 第 ~1120–1150 step**
（05:35Z）崩溃，报 `ValueError: rotated IoU boxes must be finite`。崩溃前 50 step
的 loss（1.95）、grad_norm（15.2）、RSSM 统计（stat_mu_diff_sq 1.23）全部正常；
Arm1 同期该统计最高到过 1.81 且无事，故不是 RSSM 爆炸。

**根因**：mmcv `diff_iou_rotated_3d` 的多边形核在解码框某个 extent（w/l/h）退化到
0 或负时，union 为 0 ⇒ 除零 ⇒ inf/NaN。Arm1 跑了 21 个 epoch、约 4 万次迭代没撞上
是运气；本臂只是轨迹不同就撞上了。**与类别掩码无关**（掩码只做逐框乘 0/1）。

**改动**（只影响退化输入，正常框逐位不变）：
- `sanitize_boxes`：`nan_to_num` + 中心钳到 ±1e5 + extent 下限 0.05 m；
- `lidar_to_kernel` 改为 `torch.cat` 的无原地写法（原地 index_put 会触发
  autograd 版本计数冲突，首次修复时踩到）；
- 核输出若仍非有限，写一行诊断（`R4DET_IOU_DIAG_PATH`）并置 0，不再抛异常。

**验证**：`tests/test_rotated_iou_loss_gpu_safety.py`（需要 GPU）通过——普通框上
`sanitize` 与恒等映射逐位相同（差值 0.00e+00）、零 extent / 负 extent / NaN+Inf 行 /
NaN 目标 / 全 NaN 五种输入下 loss 与梯度都有限；`tests/test_rotated_iou_class_weights.py`
（CPU）仍通过。两次启动的源码 sha256 分别记录在两个 work_dir 的
`runtime_source.sha256`，崩溃的那次已改名归档为
`..._iou3darm_clsw_seed0_20261026_crash_ep2_nanfix`。

**对预登记的影响**：无。改动发生在看到任何 ep12 之后的数字之前，且对正常框是恒等
变换，不改变"唯一变量 = class_weights"的表述；但必须在此留痕，避免日后被当成
事后调参。
