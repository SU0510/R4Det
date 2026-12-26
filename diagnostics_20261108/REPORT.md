# R4Det LACA+SGCB run 只读归因探针 — 最终报告（2026-11-08，GPU4）

- checkpoint：`/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth`（只读）
- 快照：`/data/lurui/source/r4det_laca_sgcb_20261105`（git 2a90473，本次零改动，仅新增 `diagnostics_20261108/`）
- 协议：两臂均用 `tools/test_vod.py --eval bbox --gpu-id 0 --launcher none`，完整 2040 帧，
  日志均含 `USING EVAL TOOLS OF TJ4D DATASET`，anomaly=off（eval 路径默认，见 RECEIPT）。
- off 臂合法性：纯配置恒等（max_delta_trans/size/yaw=0 ⇒ Δ≡0，sgcb_head.py L262/L344 核对无界外加性项），
  运行时自证 `max|refined−baseline bbox_pred|=3.815e-06`（float32 回路噪声级）。
- 因此下文 on−off 差值 = **SGCB 部署期净贡献**（同 checkpoint、同协议、单变量）。

---

## 表 1：探针 1 — 同 checkpoint SGCB on/off 配对 eval（逐类，pts_bbox/KITTI）

| 指标 | on（SGCB 生效） | off（恒等） | off−on（SGCB 贡献） |
|---|---|---|---|
| **Car_3D_moderate_strict** | **62.0788** | **48.5799** | **−13.4989（SGCB +13.50）** |
| Car_3D_easy_strict | 62.3202 | 49.6158 | −12.7044 |
| Car_3D_hard_strict | 59.6971 | 46.7049 | −12.9922 |
| Car_BEV_moderate_strict | 69.3862 | 69.1543 | −0.2319 |
| Car_3D_moderate_loose | 75.4912 | 75.3226 | −0.1686 |
| Car_2D_moderate_strict | 65.2618 | 64.2140 | −1.0478 |
| **Truck_3D_moderate_strict** | 35.0929 | 35.8648 | **+0.7719（SGCB −0.77）** |
| Truck_3D_easy_strict | 39.0372 | 39.7451 | +0.7079 |
| Truck_2D_moderate_strict | 35.5401 | 35.9415 | +0.4014 |
| **Cyclist_3D_moderate_strict** | 29.8994 | 23.2107 | **−6.6887（SGCB +6.69）** |
| Cyclist_3D_moderate_loose | 60.8601 | 59.9328 | −0.9273 |
| Cyclist_BEV_moderate_strict | 40.7412 | 37.8483 | −2.8929 |
| **Pedestrian_3D_moderate_strict** | 0.2194 | 0.6697 | **+0.4503（SGCB −0.45，绝对量极小）** |
| Pedestrian_3D_moderate_loose | 29.1187 | 30.4834 | +1.3647（SGCB −1.36） |
| Pedestrian_BEV_moderate_loose | 31.0664 | 32.0009 | +0.9345 |
| **Overall_3D_moderate** | **46.7876** | **43.7152** | **−3.0724（SGCB +3.07）** |
| Overall_3D_easy / hard | 50.2650 / 44.9942 | 47.3713 / 42.0084 | −2.8937 / −2.9858 |
| Overall_BEV_moderate | 51.8572 | 51.7737 | −0.0835 |
| Overall_2D_moderate | 52.4495 | 52.0562 | −0.3933 |

（完整 81 键逐项对照见 `probe1_ap_paired.json`；27 个 img_bbox 2D 头指标两臂逐位相同——SGCB 只作用于 pts_bbox_head，预期一致。）

**判读（规则已预登记，按规则出结论）**：on 臂 Car strict（62.08）**远高于** off 臂（48.58），
差 +13.50 ≫ 0.5 门槛 ⇒ **候选 c（SGCB 部署期直接伤害 Car）被排除**；Car −3.16 归因转向
LACA/联训（候选 a/b），keypoint 错位假设（候选 d）作为 "SGCB 伤害 Car" 的解释被降权。

**背景对齐**：off 臂（同 checkpoint 去 SGCB）Car strict 48.58 ≪ parity_base 训练记录基线 64.63；
on 臂 62.08 ≈ 该 run 训练 val 的 61.47，off 臂 Overall 43.72 ≈ parity_base ep16 43.51。
即：**联训后 parent head 自身的 Car 定位已大幅退化（比基线低 ~16 分），部署期由 SGCB 的
系统性修正拉回 +13.5 至 62.08，仍比基线低 ~2.6**。SGCB 在这个 checkpoint 里承担了
几乎全部 Car 定位功能——它是补偿者，不是伤害者。

## 表 2：探针 2 — 逐类 gate/Δ 机制统计（全 2040 帧；2a/2b/2c 口径合并）

gate 统计覆盖每类全部 218,557,440 个 anchor；正样本 = head 协议 per-class MaxIoUAssigner
（与 train_mixins.anchor_target_3d_single 完全同逻辑，未做 sampler 下采样）。

| 类别 | gate 均值(全体) | gate>0.1 | gate 均值(正样本) | 正样本 gate>0.3 | GT 被 gate>0.3 覆盖 |
|---|---|---|---|---|---|
| Pedestrian | 0.0055 | 0.43% | 0.0371 | 0.0% | 0.0% |
| Cyclist | 0.0055 | 0.42% | 0.0560 | 0.0% | 0.0% |
| Car | 0.0050 | 0.18% | 0.0712 | 0.09% | 0.19% |
| Truck | 0.0046 | 0.06% | 0.0601 | 0.0% | 0.0% |

|Δ| 分布（reservoir 200k/类，全体 anchor）：

| 类别 | \|Δ_trans\| mean / q90 / q99 | \|Δ_size\| mean | \|Δ_yaw\| mean / q90 |
|---|---|---|---|
| Ped | 1.814 / 2.207 / 2.358 m | 1.646 | 0.160 / 0.225 rad |
| Cyc | 1.806 / 2.207 / 2.355 | 1.646 | 0.159 / 0.225 |
| Car | 1.792 / 2.201 / 2.346 | 1.647 | 0.159 / 0.225 |
| Truck | 1.752 / 2.171 / 2.319 | 1.649 | 0.156 / 0.222 |

Δ 饱和率（|Δ_d|/bound_d > 0.95；bound=[2,2,2,1,1,1,0.5]）：

| 类别 | cx | cy | cz | w | l | h | yaw | 任一维 |
|---|---|---|---|---|---|---|---|---|
| Ped | 0.0% | 0.0% | 6.3% | **100%** | 47.0% | 86.9% | 0.0% | 100% |
| Cyc | 0.0% | 0.0% | 6.0% | **100%** | 46.9% | 86.8% | 0.0% | 100% |
| Car | 0.0% | 0.0% | 5.0% | **100%** | 46.4% | 86.2% | 0.0% | 100% |
| Truck | 0.0% | 0.0% | 3.5% | **100%** | 45.6% | 86.2% | 0.0% | 100% |

Δ 与 GT 残差（GT − decode(anchors, parent bbox_pred)，yaw 用 sin-diff）逐维相关与符号一致率（正样本上）：

| 类别 | corr(cx) | sign(cx) | corr(cy) | corr(yaw) | corr(w) | sign(w) | corr(l) | sign(l) |
|---|---|---|---|---|---|---|---|---|
| Ped | −0.040 | 0.498 | +0.063 | −0.192 | −0.129 | 0.633 | −0.283 | 0.589 |
| Cyc | −0.049 | 0.521 | +0.070 | −0.211 | +0.004 | 0.975 | +0.406 | 0.009 |
| Car | **−0.147** | **0.429** | +0.060 | −0.020 | −0.035 | 1.000 | +0.011 | 0.000 |
| Truck | −0.181 | 0.416 | +0.091 | +0.156 | +0.009 | 1.000 | −0.326 | 0.000 |

（|res|>0.05 掩码版见 `probe2_gate_delta_stats.json`，结论不变。）

**机制解读（三条硬证据）**：
1. **Δ 头已退化为近常数、界饱和输出**：w 维 100% anchor 饱和且符号恒定（Car sign(w)=1.000、
   sign(l)=0.000），四类 |Δ| 分布几乎相同（均值差 <0.07）——Δ 不是逐 anchor 的 GT 残差回归器，
   而是一个几乎与输入无关的系统性形变向量，且被界压住（refiner 想修正更多但 bound=1.0/2.0 不够）。
2. **gate 前景单调开启但整体很小**（probe2d，240 帧原始数组）：Car anchor 距同类 GT BEV 1m 内
   gate 均值 0.049（>0.1 占 5.1%）vs 背景 0.004——12 倍前景梯度；但 gate>0.3 的 anchor 四类都≈0。
3. **实际施加修正 |gate·Δ| 很小**：正样本上 |gate·Δ_trans| ≈ 0.075–0.077 m（近 GT anchor ≈0.05–0.06 m，
   背景 ≈0.007 m）。SGCB 的部署期贡献是"**门控的、厘米级、系统性形变**"。

**修正方向判读规则执行**：Car cx corr=−0.147 / sign=0.429（<0.5，负相关）——但 Truck 同样
负相关（−0.181/0.416），"Car 错而 Truck 对"的判别模式**不成立**；两类的平移 Δ 都不追踪 GT 残差。
结合 Δ 尺寸维的恒定饱和符号（sign(w)=1.0 ⇒ 全体正样本 decoded w 系统性大于 GT w），
SGCB 真正学到的是一个**系统性尺寸/形状偏差校正**（父 head 的 exp(ds) 系统性高估宽度等），
这与探针 1 的 +13.5 Car strict（0.7-IoU 严格口径对系统性几厘米尺寸偏差极其敏感）自洽。
候选 d（keypoint 错位导致 SGCB 伤害 Car）得不到支持：错位确实存在（见表 3），但方向不在 Car。

**余量指标（协调者增补 3 项）**：
- (a) Δ 饱和率：size 三维 46–100%（w 维四类全部 100%）饱和，trans <0.1%，yaw 0%
  ⇒ **容量瓶颈在 size 界（1.0m）与 Δ 头本身（已塌缩为常数）**，升界/增容有明确空间；
- (b) gate 覆盖率：正样本中 gate>0.3 的比例 Car 0.09%（其余 0%），GT 被 gate>0.3 anchor
  覆盖的比例 Car 0.19%（其余 0%）⇒ gate 实际处于"几乎全关"状态；
- (c) gate 均值逐类：0.0046–0.0055（正样本 0.037–0.071）⇒ **gate 使用严重不足，
  升 gate 容量（bias/loss）是比升 Δ 界更基础的一步**。

## 表 3：keypoint 错位量化（probe2b，680 帧 × 每类 655,672,320 个 keypoint，CPU 离线）

anchor 常数 (size,rot) 模式 keypoint（当前 SGCB 采样足迹）vs decoded footprint keypoint
（decoded 的 w,l,yaw 计算的角/中点）的 BEV 距离：

| 类别 | mean | median | P90 | P99 | **>0.5m 占比** | corner mean | centre mean |
|---|---|---|---|---|---|---|---|
| Pedestrian | 0.286 m | 0.240 | 0.604 | 0.770 | **19.7%** | 0.367 | 0.046 |
| Cyclist | 0.171 m | 0.140 | 0.338 | 0.571 | 1.9% | 0.209 | 0.088 |
| Car | 0.279 m | 0.232 | 0.541 | 0.953 | **12.6%** | 0.317 | 0.199 |
| Truck | **1.606 m** | 1.189 | **3.562** | 4.856 | **85.8%** | 2.079 | 0.646 |

- 角点错位 ≫ 中心点（尺寸失配按半臂长放大），Truck（anchor 10.76m 长 vs decoded 实际尺寸）
  最严重：86% 的 keypoint 偏离 decoded 足迹 >0.5m，corner P90 达 4.05m。
- 这是 **decoded-footprint 修复臂（A 臂）的直接依据**：错位在 Truck/Ped/Car 上真实且大幅存在，
  采样位置系统性地偏离待修正框的真实足迹。

## 表 4：探针 3 — Ped 分层特征 ridge 线性探针（参考信息，不作为决策依据）

486 个含 Ped GT 的帧、5,320 个 Ped 正样本；70/30 帧级划分；预测 Ped 中心残差 (cx, cy)：

| 特征 | res_cx ΔMAE / ΔR² | res_cy ΔMAE / ΔR² |
|---|---|---|
| published aligned h/z (512-d) | +0.0012 / −0.128（无增益） | +0.0147 / −0.791（变差） |
| 融合 BEV level feat (256-d) | **−0.0042 / +0.065** | **−0.0123 / +0.169** |
| concat (768-d) | +0.0007 / −0.080 | +0.0731 / −4.799 |

identity baseline MAE：cx 0.123 m / cy 0.099 m。**结论：published h/z 状态对 Ped 几何残差
无线性可读出信息；融合 BEV 特征只有弱信号（R² +0.07/+0.17，MAE 降 4–12mm）**。
对"RSSM 对齐状态承载 Ped 定位信息"的假设不提供支持；与 SGCB Δ 头塌缩为常数的观察一致
（可读出的信号不足以支撑逐 anchor 回归）。图像/深度源探针未做（时间盒内优先级让位于
keypoint 错位量化）。

---

## 四候选归因证据状态

| 候选 | 状态 | 证据 |
|---|---|---|
| **a = LACA（表征侧）** | **支持** | off 臂（LACA-only 表征 + parent head）Car strict 48.58 ≪ 基线 64.63：去 SGCB 后 Car 定位崩塌，伤害在表征/联训侧而非 SGCB；LACA 是两开关中改变表征的那个 |
| **b = 类间竞争/联训动力学** | **支持** | 逐类再分配格局（Truck/Cyc↑ Car↓）在 off 臂依旧存在；Δ 尺寸维恒定符号说明父 head 存在系统性尺寸偏差（联训后 exp(ds) 高估 w）；SGCB 的贡献是补偿该偏差而非造成它 |
| **c = SGCB 部署期伤害 Car** | **排除** | 配对 eval：SGCB on 使 Car strict **+13.50**（62.08 vs 48.58），规则 "on≥off ⇒ 排除" 触发；Overall 3D +3.07、Cyc +6.69 同向 |
| **d = keypoint 错位（SGCB 采样足迹）** | **部分证实（错位存在）但与 Car 下跌无关** | 错位真实且大（Truck 85.8% keypoint >0.5m），但 (i) Car 下跌在 off 臂（无 SGCB 采样）已发生，(ii) SGCB 对 Car 是 +13.5 的正贡献。错位是 **A 臂的升级依据**，不是本次 Car 回吐的原因 |

## 结论

**decoded-footprint 修复臂（A 臂）：建议立项**——keypoint 错位量化（Truck corner 均值 2.08m、
四类 corner 均值 0.21–2.08m、Ped/Car >0.5m 占比 19.7%/12.6%）证明当前采样足迹系统性偏离
decoded 足迹；且 Δ 头已塌缩+size 界饱和+gate 几乎全关三点共同表明 SGCB 当前只交付了其
名义容量的一小部分，A 臂（把采样足迹换成 decoded w,l,yaw 计算）是与已证实的 +3.07 Overall
部署期贡献直接相接、机制上边界清晰的下一步；但需注意其直接受益类按错位量排序应为
**Truck > Ped ≈ Car > Cyc**，对 Car 回吐本身预期帮助有限（Car 下跌不在 SGCB 侧）。

## 未解决风险

1. **gate 在 top-score anchor 上的分布未直接测量**（probe2c 脚本因 eval 路径历史帧分支的
   `keep_pred_grad` 接线问题未能运行；改用 GT 距离分桶代理已覆盖主要结论，但
   "gate×Δ 在最终检测 anchor 上到底多大"仍是从正样本/近 GT 桶外推的）。
2. 本探针 eval 协议（test_mode=True、bs1）与训练期 val（test_mode=False）存在
   ~0.3 分级的系统差（on 臂 46.79 vs 训练记录 ep16 46.50），不影响配对结论，但与
   训练记录数字并读时需注明口径。
3. 原始数组为 1/3 均匀子采样（680/2040 帧，磁盘 96% 满的硬约束）；摘要统计覆盖全量。
4. 单 checkpoint（ep16）、单 seed、双开关同开——a/b 之间的最终拆分仍需
   LACA-only / SGCB-only 单变量臂（归因臂在计划文档 §6 阶段 2）。
