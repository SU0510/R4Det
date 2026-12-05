# DPx screen 2026-12-01/02 — 执行报告

## 2026-12-02 续：GPU 窗口兑现，screen 全流程执行完毕 —— **判定：FAIL**

新缓存 `train_split_fixed`（5706/5706，test pipeline，commit ceabc5f）健康复核
通过：逐帧 max-iou mean **0.8812** / median 0.9005，98%+ 帧有正目标
（`cache_health_audit.json`；对照旧缓存 max-iou median 0.011）。
全流程按预登记漏斗执行，全程 CPU（CUDA_VISIBLE_DEVICES 空）。

### 1. 探索矩阵（21 配置 × 10 epoch，holdout=571 帧只看 holdout）

全表：`exploration_matrix_results.json`；原始曲线 `heads/curve_*.json` +
`matrix_run.log`。要点：
- **逐类 ranking AUC 全部 >0.5**（ep10 最差类 ≥0.94）——信号存在且强；
- **B1 分箱目标一致优于 B2 连续**（同点对比 ≈ +0.010 AUC；B2 最好 0.9522 vs
  B1 最好 0.9632）；
- lr 1e-3、hidden 256 最优；split_trunk / unmatched_weak / posdef_strict 三个
  设计变体均未显著超过核心配置（≤+0.005）；
- 饱和率 ≤0.0013，残差 RMS 0.14-0.16（物理量纲）。
- top-5（按 ep10 holdout AUC）：lr0.001_h256_B1 0.9632 > posdef_strict 0.9615 >
  lr0.003_h256_B1 / split_trunk 0.9611 > lr0.001_h128_B1 0.9604。

### 2. top-5 holdout AP（571 帧官方口径，actual/dpx 双臂）

| 配置 | actual | dpx | Δ |
|---|---|---|---|
| lr0.001_h256_B1 | 73.2901 | **72.8352** | **−0.4549** |
| split_trunk | 73.2901 | 72.5965 | −0.6936 |
| lr0.001_h128_B1 | 73.2901 | 72.3924 | −0.8977 |
| lr0.003_h256_B1 | 73.2901 | 72.3922 | −0.8979 |
| posdef_strict | 73.2901 | 72.2721 | −1.0180 |

**全部 top-5 的 DPx 融合在 holdout 上负增益**。冠军 = 双指标最优
`lr0.001_h256_B1`（holdout AP 72.8352 / holdout AUC 0.9632，lr 1e-3、hidden 256、
B1、共享 trunk、unmatched 纯丢弃、宽正例）。

### 3. 冠军 val 单次 eval（2040 帧，actual+dpx 双臂一次完成）

配对（同管线同预测集）：actual **43.7816** → dpx **43.6968**，**Δ = −0.0848**。
逐类（3D moderate strict）：Ped 0.161→0.197（+0.04）、Cyc 26.36→27.76（+1.40）、
Car 55.28→56.68（+1.40）、Truck 34.34→34.07（−0.27）；四类最大降幅 0.27 ≤ 0.5
（子门过），主门不过。逐类明细 `val_champion_per_class.json`。

**基线对尺**：anatomy probe 的 ep16 原始预测过本 eval 管线精确复现 **42.5520**
（`baseline_parity_check.json`）——eval 引擎无偏。DPx val dump 的 actual 臂读
43.78（+1.23），说明 DPx dump 的原始预测集与 anatomy capture 不同源
（同 checkpoint 同 config；差异来源未在本任务内查尽，dump lineage 待查）。
因此 +1.0 门只能按同管线配对判：**Δ=−0.085，FAIL**（若强行跨管线对 42.5520
读 +1.15，则混淆了预测集差异，违反 baseline_ruler 的同尺原则）。

### 4. 三个判死门逐一判定（冠军头，holdout）

1. **逐输入 shuffle**（`shuffle_gate_lr0.001_h256_B1.json`）：置换
   logvar → ΔAUC −0.0094、h → −0.0551、z → −0.0551（均非冗余）；
   **radar_occ → mean|Δq| 0.0003、ΔAUC 0.0000（对 Head-Q 零贡献）**。
   判定：模块不死（独家时序/不确定度输入有信号），但 occ 冗余（与
   per_class_gating 精神一致，建议后续臂剔除 occ）。
2. **逐类 ranking AUC ≤0.5**：最差类 0.955（holdout ep10）——不判死。
3. **unmatched 残差 wild 且 identity 消融无效**：unmatched mean|res| 0.0166
   （matched 0.0240），clamp 触界率 0.0017（最差帧 0.106）
   （`unmatched_residual_probe.json`）；identity 弱权重消融臂 AUC 差异在噪声内
   （0.9602 vs 0.9632）——不判死。

### 5. 吃下 oracle 比例

排序 oracle +8.93：val 配对读数 **−0.085（≈0%，未吃下）**；几何 oracle
+6.11：未转化（Head-G refine 在 val 上无净增益）；双 oracle 协同 +28.20：
未触及。holdout 上甚至为负（refine 把近完美候选拉离 GT，见下）。

### 6. 结论与机制归因

**screen FAIL**：部署形态（refine → Head-Q → sqrt(s·q)、无二次 NMS）在
+1.0 门上未达标（配对 −0.085）。AUC 0.96 的排序信号存在，但被部署变换吃掉：
- sqrt(s·q) 重打分把 AP 的精度-召回积分重排，净效应 ≈0（Cyc/Car +1.4 被
  Truck/Ped 项抵消）；
- Head-G 的 0.15m RMS 修正在 train-holdout（候选 IoU 0.9+，记忆效应）上把
  高 IoU 案例拉过 0.7 阈值 → AP −0.45；在 val（候选 IoU 0.77）上收益与损耗
  相抵 → −0.085；
- radar_occ 输入冗余。
下一步建议（供主线程决策，未执行）：按 §259 纪律先做机制级消融再谈迭代——
(1) 只保留 Head-Q（q 重打分、不 refine）单臂 holdout/val 配对读数；
(2) 只保留 Head-G（refine、不改分）单臂；(3) 查 DPx dump 与 anatomy capture
的 lineage 差异（43.78 vs 42.55）。判死门三项均未触发，模块未被证伪；
被证伪的是当前部署融合形态的 +1.0 达标能力。

---

# 以下为 2026-12-01 的 BLOCKED 记录（历史存档）

**当时状态**：BLOCKED（未产任何 screen 判定）。探索矩阵 / holdout AP / 冠军 val eval
均未运行。本文件只记录根因、修复尝试与解锁路径。**没有 PASS/FAIL 结论，没有
对 DPx 模块本身的任何归因。**

## 1. 根因（只读探针定位，证据可复算）

任务输入的 train 缓存 `/data/lurui/work_dirs/dpx_feature_cache_20261201/train_split/`
（4902 帧）的**监督目标全部无效**：`iou_s`（dump 脚本自己在缓存内、box 对
gt_box 算的同类最大 IoU）在 train 缓存上接近全零，而同一脚本同一函数在
val 缓存上完全正常：

| 指标 | train_split (4902 帧) | val_split (2040 帧) |
|---|---|---|
| 帧内 pos 框占比 mean | 0.00175 | 0.03335 |
| 帧内 pos 框占比 median | 0.0 | 0.02333 |
| 逐帧 max-iou mean | 0.155 | 0.7613 |
| 逐帧 max-iou median | **0.011** | 0.7779 |
| 有任一 pos 框的帧数 | 709/4902 (14%) | 1993/2040 (98%) |

（`cache_health_audit.json`，逐帧全量复核，非抽样。）

机制定位：train dump 用 `--split train` → `cfg.data.train`（augmented
train_pipeline：`ImageAug3D2 is_train=True` + `GlobalRotScaleTransFlipAll`），
且 `test_mode=True` 在本 mmdet3d 线**不切换 pipeline**——post-NMS 框被 dump 在
增广后坐标系，而 `gt_of`（`get_ann_info`）是原始 GT。iou_s/残差目标因此全部
错位。旁证：该 dump 还在 4900/5706 帧处崩溃（`progress.json` 仍为 running；
`launch_train_gpu7.log` 尾部 `AttributeError: 'SingleRoIExtractor'...`），
缓存不完整。`train_split_partial_4080`（更早一次 dump）同样错位（pos 占比
0.0023）。

直接后果：Head-Q 的分箱目标 ≈ 全 0、Head-G 残差匹配错 GT。在此缓存上跑
探索矩阵，AUC≈0.5、判死门会**机械性误判 DPx 冗余**——违反预登记纪律，未执行。

## 2. CPU 侧修复尝试（全部失败，过程留档）

1. **RNG 精确重放**（`tools/replay_dpx_train_aug_20261201.py`）：已验证
   worker_init_fn 种子公式（worker np seed = worker_id）、每样本 np 消耗
   恰为 10 次调用（ImageAug3D2×5 + GlobalRotScaleTransFlipAll×5；
   `points.shuffle` 走 torch.randperm 不占 np 流）、实例化 pipeline 的
   transform 表与参数逐一核对一致。以训练 GT 算子（rotate(+a)/translate/
   scale/flip 及 4 种约定变体）应用重放参数，box↔GT IoU 全部 ≈0.015-0.017
   （val 基准 0.54）。**重放未复现**。
2. **逐帧独立刚体恢复**（`tools/align_lsq_dpx_20261201.py`，RANSAC+LSQ）：
   val 上正确收敛到 ≈identity（0.49-0.70，等于真实对齐水平）；train 上仅
   ~30% 帧达 0.45-0.65，其余退化（平移 aliasing 至 -35m 量级），均值 0.33。
3. **帧错位假设**（GT 取相邻 ±1..3 帧）：否定（offset 0 最优或并列）。
4. **仿射/结构变体搜索**（含每次样本多 1-2 次抽样的流结构变体、seed 0-59
   全扫）：无一致信号。

结论：**在 CPU、不碰 GPU 的约束下，train 缓存目标不可修复到可用于预登记
screen 的精度。**重放为何未复现属未决细节（不影响结论与修复路径）。

## 3. val 接触声明

探索期唯一一次读 val 缓存是**缓存健康审计**（60 帧抽样 + 后续全量
`iou_s` 只读统计，用于定位根因），未用于任何超参/设计选择；无任何训练、
模型选择或 AP 计算接触 val。冠军 val 单次 eval 仍保留给定案后。

## 4. 已就绪的工具链（全部通过规则 8 机械 smoke，未产出任何结果性数字）

| 文件 | 作用 | 状态 |
|---|---|---|
| `tools/dump_dpx_features_trainfix_20261201.py` | train 分裂改用 val/test pipeline（与健康的 val dump 同构）重 dump；首帧 iou_s<0.1 即熔断 | 就绪，**待 GPU 窗口**（单卡 ~65 分钟 / 5706 帧 @0.66s/帧） |
| `tools/train_dpx_screen_20261201.py` | 向量化缓存训练 runner：lr×hidden{64/128/256}×B1/B2×共享/分 trunk×unmatched drop/weak×posdef wide/strict，每 epoch 输出 holdout 逐类 ranking AUC/分箱准确率/残差 RMS/饱和率；seed 确定性 | 机械 smoke 通过（AUC=nan 是坏目标下的诚实退化值） |
| `tools/eval_dpx_offline_20261201.py` | 离线 KITTI eval（numba CPU IoU 同 42.5520 引擎；actual+dpx 双臂；holdout 子集与 val 全量同一管线；sqrt(s·q) 走 `fuse_iou3d_scores` 原函数） | 机械 smoke 通过（坏缓存上 AP=0 属预期） |
| `exploration_matrix_configs.json` | 21 配置 = 3lr×3hidden×2target + 3 设计变体（split_trunk/unmatched_weak/posdef_strict），epochs 由 10-epoch run 在 ep4/6/10 读出 | 就绪 |
| `split_fit_holdout_seed0.json` | 4902 帧按帧 seed-0 切 4412 fit / 490 holdout（**重 dump 后需在全集 5706 上重切**） | 就绪 |
| `cache_health_audit.json` | 上述健康审计数字 | 就绪 |
| `tools/replay_dpx_train_aug_20261201.py`、`tools/align_probe_dpx_20261201.py`、`tools/align_lsq_dpx_20261201.py` | 根因/修复探针（留档） | — |

主仓改动（需随快照同步，已同步 heads.py 一行到
`r4det_sgcbq_dpx_20261201`）：`me_rssm/dpx/heads.py` `MAX_HIDDEN 128→256`
（对齐 exploration_matrix；design_locked 冻结配置仍 128）。

## 5. 解锁路径（唯一缺口 = 一个 GPU 窗口）

1. GPU 窗口（GPU7 DKP resume 结束后，或经用户批准的空闲卡；本任务全程
   CPU 未碰任何 GPU）：
   `OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=<UUID> python
   tools/dump_dpx_features_trainfix_20261201.py --config <DKP cfg>
   --checkpoint <DKP ep16> --out-dir <新目录> --split train --tag train_fix`
   （在 snapshot 根 `r4det_sgcbq_dpx_20261201` 下执行，与原 dump 同源）。
   首帧熔断保证不再烧完才发现错位。产出 ~5706 帧健康 train 缓存 ≈65 分钟。
2. 在新缓存全集上重切 fit/holdout（同一脚本、seed 0）。
3. 顺序执行：探索矩阵（~1h CPU）→ top3-5 holdout AP（各 ~5-10min）→
   冠军 val 单次 eval（actual+dpx 双臂一次完成，actual 兼作 42.5520 对尺）。
   全部命令与脚本已就绪，无需再开发。
