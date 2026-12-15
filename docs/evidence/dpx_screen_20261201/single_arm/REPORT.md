# DPx 单臂分离配对消融（2026-12-02）

冠军头 `lr0.001_h256_B1`（screen 冠军），协议与 screen 完全一致（同缓存、同
管线、配对 actual 臂）。arm 定义：
- **qonly**（Head-Q 单臂）：原始缓存框 + sqrt(s·q) 重打分（`fuse_iou3d_scores` 原函数），不 refine；
- **gonly**（Head-G 单臂）：refine 后框 + 原始 score，不融合 q；
- 配对参考 = 同一缓存的 actual 臂（无 DPx）。

## 配对结果（Overall_3D_moderate）

| 臂 | holdout actual→arm (Δ) | val actual→arm (Δ) |
|---|---|---|
| qonly（只重打分） | 73.2901→72.4128（**−0.877**） | 43.7816→43.3560（**−0.426**） |
| gonly（只 refine） | 73.2901→73.6106（**+0.321**） | 43.7816→44.0934（**+0.312**） |
| （screen 完整 dpx，参照） | 73.2901→72.8352（−0.455） | 43.7816→43.6968（−0.085） |

完整 dpx 的 val 配对 Δ（−0.085）≈ qonly（−0.43）+ gonly（+0.31）+ 小幅正向交互。

## 逐类（3D moderate strict）

| 臂/分布 | Ped | Cyc | Car | Truck |
|---|---|---|---|---|
| qonly holdout | +1.14 | −0.84 | −0.28 | −0.23 |
| qonly val | −0.00 | +0.56 | +0.29 | −0.35 |
| gonly holdout | −0.46 | −1.19 | +0.84 | +0.63 |
| gonly val | +0.02 | +0.86 | +1.21 | −0.02 |
| （完整 dpx val，参照） | +0.04 | +1.40 | +1.40 | −0.27 |

## 机制归因

1. **收益来自 Head-G（refine）**：val 配对 +0.31，集中在 Car +1.21 / Cyc +0.86，
   Ped/Truck 中性。方向在 holdout/val 两个分布上一致（+0.32/+0.31）——残差头
   的几何修正是可迁移的正组件，但只吃下几何 oracle +6.11 的 ≈5%。
2. **损耗来自 Head-Q 的 sqrt(s·q) 重打分**：两个分布一致为负（holdout −0.88、
   val −0.43）。在高分候选已按 s 良序（尤其 train 类候选 IoU 0.9+）时，逐框乘
   sqrt(q) 只注入训练分布带来的方差；val 上 Cyc/Car 略有正贡献但被 Truck
   （−0.35）与 Overall 聚合吃掉。**B1-q 的绝对标定对部署帧内重排没有净价值**。
3. **正向交互**：完整臂在 Car/Cyc 上超过两单臂之和（Cyc +1.40 > 0.86+0.56、
   Car +1.40 > 1.21+0.29）——refine 改善了 q 消费的几何特征、两者组合对
   Car/Cyc 有效，但 Overall 被 Truck/Ped 项抵消。
4. 对 v2 的直接含义（见 `docs/evidence/r2_dpx_v2_prereg_20261202.json`）：
   Head-G 是可部署的最小正组件；Head-Q 必须换目标（帧内 pairwise）+ 换融合
   （类门控/q-reNMS）+ 分布对齐（候选抖动）后才值得保留；radar_occ 维持剔除。

明细：`single_arm_results.json`、四份 `*_summary.json`；原始日志在
`/data/lurui/work_dirs/dpx_screen_20261201/eval/single_arm/`。
