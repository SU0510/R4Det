# 近失带几何修复臂 1 预登记：加性可微旋转 3D IoU 回归损失（2026-10-25）

## 问题与证据基础

近失带诊断（2026-10-25，官方评估器 oracle）显示：当前基线 N3 BPTT0 ep18
（Overall 41.3955）上，**仅修复"已检出但 IoU 在 0.25–0.5"的框即可 +4.14
Overall**（Car +8.79 / Truck +7.79）；分量排序 BEV 中心 > 高度 > 尺寸 > 深度 ≫
朝向。本臂检验：在 box 回归上加一个直接优化旋转 3D IoU 的可微损失，能否把近失带
框推过 0.5 线。

**与失败的前作 dense-head G（§141–147，G−C0 −2.0~−4.3）的本质区别**：
G 同时改了锚框网格对齐（主导败因：冻结 head 无法适应移动后的锚框）且其 IoU
项使用了未修正 yaw 约定的核（本轮已验证该约定下核与评估器几何不符，max 误差
0.69）。本臂：锚框/分配/SmoothL1 全部不动，仅**加性** IoU 项；从 pretrained
起点完整 24e 训练；IoU 核经 yaw 取反修正后与评估器对齐（2000 随机近失带对：
max |ΔIoU| 4.6e-2、mean 8e-3，残差与 yaw/长宽比不相关，为 float32 多边形
实现噪声）。

## 唯一变量与源码边界

- 基线：`fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022`（b403963）。
- 本臂 config：
  `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_iou3darm_20261025.py`
  = 基线 config + `pts_bbox_head.loss_bbox3d=dict(type='RotatedIoU3DLossLidar',
  loss_weight=1.0)`，别无其它改动。
- 新增代码：`mmdet3d/models/losses/rotated_iou_loss_lidar.py`（yaw 取反 +
  bottom→center z 包装 mmcv `diff_iou_rotated_3d`）及 `losses/__init__.py`
  一行注册。运行源码为当前 live repo（HEAD bad1f53 + 上述新增；6cf820e 的 Q
  扩展默认关闭，§153 已定向验证）。与基线的 active-path 差异仅本损失项；
  manifest 记录相关文件 sha256。
- 损失形式：`loss_bbox3d = mean_pos( (1 − IoU(decoded_pred, decoded_GT)) )`，
  预测带梯度、目标 detach、正样本上逐对计算；SmoothL1（w=2.0）保持不动。

## 协议

与基线逐项相同：DDP3 GPU5/6/7、每 rank bs2+GA2、seed 0、deterministic、
anomaly off、24e cosine、lr 1.5e-4、val 每轮 2040 帧、checkpoint interval 2、
pretrained_tj4d.pth（SHA 5e158ff5…）起点。
work_dir：`/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_iou3darm_seed0_20261025`。

## 预登记门（看结果前冻结）

1. **冒烟门（启动后立即）**：前 200 step `loss_bbox3d` 有限且非零、量级记录在案；
   grad_norm < 50；ep1 val ≥ 10。不过门 ⇒ 受控停止并归因，不硬跑。
2. **主端点（ep12–16 与 ep12–18 双口径，同 seed 配对 Δ vs 基线）**：
   - **有效可保留**：Car@0.5 或 Truck@0.5 至少一类 **≥ +2.0**，且另一类不降
     >1.0，且 Overall 双口径 **≥ +1.0**；
   - **无效**：两类均 < +1.0 ⇒ 判负归档（附近失带审计对比作为机制归因）；
   - 中间态 ⇒ 等 seed1，不提前宣传。
3. **保护类**：Ped@0.25、Cyc@0.25 |Δ| ≤ 1.0（超过即报"以保护类换主类"并降级）。
4. **机制验收**：训练完成后对 best saved checkpoint 重跑近失带审计
   （`tools/nearmiss_geometry_audit.py`），Car/Truck 近失带对数应显著下降
   （基线 528/154），否则即便 AP 过门也要写"非机制路径"。
5. **止损纪律**：ep12 前只在崩溃时停；ep12–18 内亏 >2.0 Overall 允许提前停。

## 风险与边界（先记）

- loss_weight=1.0 为首轮取值（冒烟时记录与 loss_bbox 的相对量级，若
  IoU 项过弱/过强，允许在冒烟阶段、ep1 之前一次性调整并记录，之后冻结）。
- IoU 损失对零重叠对零梯度（已知性质）；近失带正是梯度最强区，正合目标。
- 单 seed；效应量结论按 A 线判读规则（≥1.0 且双口径同号）执行。
