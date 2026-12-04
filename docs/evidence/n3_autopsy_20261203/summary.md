# n3 终态自动审计 summary（草稿，2026-12-04T03:35:45+0000 自动生成）

> 判定口径：AUC 尺度不变；长度量单位为米，对照 BEV 格距 0.32m 与 §265 常数（0.253m 放置精度 / 0.86m 逐帧 ego 位移）

## A / P1-n3-final：n3 头在自己中位分裂目标上的可读性

- ep18 val pooled AUC = **0.566**（n=15664, pos=7989）；逐边 {'old': '0.563', 'recent': '0.569'}
- 中期拼接：[(12, '0.570'), (16, '0.556'), (18, '0.566')]
- 判读：AUC≈0.57（随机 0.5）且全程无上升趋势 => 头从训练到终态都没有学到中位分裂标签；结合 E/G（标签主体低于 BEV 分辨率）倾向"任务不可学"而非表征失败。

## B / P3-n3-final：冻结候选中心 h/z 行 线性 vs MLP-128 双读出

- ep18: linear 0.561 / mlp 0.572 (train AUC 0.850/0.924, n_train 3067)
- ep4: linear 0.593 / mlp 0.570 (train AUC 0.802/0.803, n_train 3067)
- ep6: linear 0.527 / mlp 0.509 (train AUC 0.811/0.869, n_train 3067)
- ep8: linear 0.454 / mlp 0.502 (train AUC 0.828/0.772, n_train 3067)
- ep10: linear 0.526 / mlp 0.520 (train AUC 0.836/0.883, n_train 3063)
- 判读：MLP-128 救不回（与 v1 P3-nl 同构结论）——残差方向信息不是"藏在 h 的非线性子空间里"，而是标签本身可读信息不足（见 E）。

## C / P5-n3 preNMS 审计

- 逐类逐段 recall（eligible_mixed，2-shard 均值，n3 ep18 vs gpu6base_det ctrl ep18，同卡 GPU6；明细 `c_prenms_summary.json`）：
  - **Pedestrian：pre_nms −0.0301**（n3 0.5895 vs ctrl 0.6196，score-eligible 段即落后，post_nms 收窄到 −0.0080）——最大受伤点在 raw→pre_nms 的打分段；
  - **Truck：raw +0.0335**（n3 raw recall 反而更高）但 pre_nms 即回落到 −0.0093——打分把多检出的框丢了；
  - Car / Cyclist：全段 |Δ| ≤ 0.008，基本持平。
- 判读：n3 相对对照的 AP 损失主要走**打分/排序通道**（score-eligible 之前就分出差距），**不是 NMS 几何通道**；无任何一段呈现机制性增益——与 A 项（头全程随机、未学到东西）自洽：写头没有贡献信息，共享训练的干扰反而让打分段略受损。与 v1 的"Cyc 走 recall / Ped 走排序"双通道异构不同，n3 是"无增益 + Ped 打分受伤"的单薄形态。

## D / P4-n3 存在性语义负例普查（line-revival 情报）

- pairs=5705, 存在性负例=944, pos_per_class={'Car': 10509, 'Cyclist': 4984, 'Pedestrian': 3120, 'Truck': 3467}
- 负例模式合计: {'flags_unknown': 0, 'near_range_edge': 80, 'occluded_ge2': 156, 'true_disappear': 656, 'truncated_ge08': 52}（true_disappear 占 69%，Car 是绝对主力）
- 判读：若复活存在性语义线，负例主体是"GT 消失"（遮挡/出界外的真离开），v1 的 P2 结构在这里重演。

## E / median-ceiling（train split，中位分裂任务上限）

- 匹配对 21101（贡献样本 4668；<2 对被跳过 893；全等残差退化 36）

- 残差中位 0.1771 m = **0.553 个 BEV 格**；残差 < 0.32m（单格）占 **0.641**，< 0.16m（半格）占 0.472，< 0.253m（§265 放置精度）占 0.591

- 标签翻转歧义带：距全体中位 ±0.10m 内 0.301、±0.253m 内 0.700（batch-pool 分裂下这些对的标签随池子组成翻转）

- |disp| 对标签的 AUC = 0.707（train 上明显 >0.5 => 标签相当程度上就是"绝对位移大小"排序，中位流扣除只做了整体平移）

- cos(disp, flow) > 0.9 占 0.613；|disp| < 0.86m（逐帧 ego）占 0.724
- 判读：中位分裂标签的主体低于 h 的空间分辨率（残差 < 单格占 ~2/3），且含大幅"绝对位移排序"成分 => 头接近随机（AUC 0.57）是**任务设计缺陷（不可学）**的证据，而非 RSSM 表征失败。

## F / edge-decomp（old w1 vs recent w2）

- ep18: old AUC 0.563 (bce 0.0731, share 0.333) | recent AUC 0.569 (bce 0.0730, share 0.667)
- ep16: old AUC 0.554 (bce 0.0739, share 0.334) | recent AUC 0.559 (bce 0.0737, share 0.666)
- ep12: old AUC 0.575 (bce 0.0721, share 0.335) | recent AUC 0.565 (bce 0.0715, share 0.665)
- 判读：两条边可读性同样接近随机、单边 BCE 量级相同；recent 边凭 2 倍权重占 ~2/3 监督——"哪条边在提供监督"由权重而非信息量决定。

## G / ego-residual（逐类残差幅度 vs 空间分辨率）

- Car: n=10169, 残差中位 0.2058 m, 残差<0.32m 占 0.594
- Cyclist: n=4600, 残差中位 0.2147 m, 残差<0.32m 占 0.585
- Pedestrian: n=3119, 残差中位 0.1385 m, 残差<0.32m 占 0.854
- Truck: n=3213, 残差中位 0.1570 m, 残差<0.32m 占 0.663
- 判读：Pedestrian 最严重（残差<单格占 ~85%），其小位移分布让"中位分裂残差方向"几乎完全低于网格分辨率——逐类小目标上的任务退化最重。

