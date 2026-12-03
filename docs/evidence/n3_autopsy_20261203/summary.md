# n3 终态自动审计 summary（草稿，2026-12-03T15:09:59+0000 自动生成）

> 判定口径：AUC 尺度不变；长度量单位为米，对照 BEV 格距 0.32m 与 §265 常数（0.253m 放置精度 / 0.86m 逐帧 ego 位移）

## A / P1-n3-final：n3 头在自己中位分裂目标上的可读性

- ep18 读数缺失（捕获失败或 pipeline 未跑 GPU 段）。

## B / P3-n3-final：冻结候选中心 h/z 行 线性 vs MLP-128 双读出

- ep4: linear 0.593 / mlp 0.570 (train AUC 0.802/0.803, n_train 3067)
- ep6: linear 0.527 / mlp 0.509 (train AUC 0.811/0.869, n_train 3067)
- ep8: linear 0.454 / mlp 0.502 (train AUC 0.827/0.772, n_train 3067)
- ep10: linear 0.526 / mlp 0.520 (train AUC 0.836/0.883, n_train 3063)
- 判读：MLP-128 救不回（与 v1 P3-nl 同构结论）——残差方向信息不是"藏在 h 的非线性子空间里"，而是标签本身可读信息不足（见 E）。

## C / P5-n3 preNMS 审计

- 无读数（待 GPU 段）。

- 判读口径：preNMS coverage（geometry/eligible mixed），非官方 moderate AP；n3 vs 对照同卡（GPU6）同协议分片。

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

- ep12: old AUC 0.575 (bce 0.0721, share 0.335) | recent AUC 0.565 (bce 0.0715, share 0.665)
- 判读：两条边可读性同样接近随机、单边 BCE 量级相同；recent 边凭 2 倍权重占 ~2/3 监督——"哪条边在提供监督"由权重而非信息量决定。

## G / ego-residual（逐类残差幅度 vs 空间分辨率）

- Car: n=10169, 残差中位 0.2058 m, 残差<0.32m 占 0.594
- Cyclist: n=4600, 残差中位 0.2147 m, 残差<0.32m 占 0.585
- Pedestrian: n=3119, 残差中位 0.1385 m, 残差<0.32m 占 0.854
- Truck: n=3213, 残差中位 0.1570 m, 残差<0.32m 占 0.663
- 判读：Pedestrian 最严重（残差<单格占 ~85%），其小位移分布让"中位分裂残差方向"几乎完全低于网格分辨率——逐类小目标上的任务退化最重。

