# 实验事实档案（experiment_factbook）

> 生成：2026-11-18，由实验侧审计子智能体在 `codex/q-quality-screen` 分支以纯只读方式整理。
> 唯一写入即本文件；未改动 training_runs_full.md / todo.md / 任何日志与 config。
> 用途：论文写作的实验事实底稿。每个数字带出处（`§` = docs/training_runs_full.md 节号；
> `[log]` = work_dirs 日志 grep/解析证据；`[json]` = docs/evidence/*.json）。无法追溯的数字
> 一律写「无记录 / doc-only」，绝不估计。

---

## §0 记录口径复述与 Overall 聚合公式

**统一记录口径**（docs/training_runs_full.md 顶部，2026-09-24 定稿；本档案全文遵守）：

1. **区间均值（comparison mean）**：固定窗口 **ep12-16 五轮等权**；窗口不完整的 run 必须写
   实际跨度与样本数（如 12e run 用 ep8-12，4e screen 用 ep1-4/n=4）。
2. **全轮峰值（all-epoch peak）**：所有有 val 记录 epoch 的最高单点，必须写「值@epoch」，
   与权重是否落盘无关。
3. **best saved**：磁盘上实际有权重的 epoch 中 val 最高者，仅用于 checkpoint 可用性，
   不参与性能排名。
4. 禁止用含糊的 `BEST` 单独替代。历史章节（§0–§45 等 2026-09-24 前写入）中的旧 `BEST`
   按顶部口径说明默认指**全轮峰值**；这些 run 的区间均值多数**记录缺失**，逐条标注。

**Overall 聚合公式（代码级验证）**：

- `Overall_3D_moderate` = `(Car_3D_moderate_strict + Truck_3D_moderate_strict
  + Pedestrian_3D_moderate_loose + Cyclist_3D_moderate_loose) / 4`
  （Car/Truck 看 strict、Ped/Cyc 看 loose，四项等权）。
- 代码位置：`mmdet3d/core/evaluation/kitti_utils/eval.py` 的 `kitti_eval()`，Overall 段
  L935–L963：`mAP3d = np.concatenate((mAP3d[:2,:,1], mAP3d[2:4,:,0])).mean(axis=0)`。
  类别顺序 = 数据集 `CLASSES = ('Pedestrian','Cyclist','Car','Truck')`（见 §1），
  故 `[:2]` = Ped/Cyc（min_overlap 索引 1 = loose），`[2:4]` = Car/Truck（索引 0 = strict）。
  BEV / 2D Overall 同样聚合（eval.py L936–L952）。
- 运行日志键名：`pts_bbox/KITTI/Overall_3D_moderate` 等 81 项 AP key（3 指标 × 3 难度 ×
  3 min_overlap × 4 类 + Overall 9 项）。

---

## §1 数据集与评估协议事实

| 项 | 事实 | 代码/配置位置 |
|---|---|---|
| 数据集 | TJ4D（车载 4D radar + camera，KITTI 风格目录） | `mmdet3d/datasets/TJ4D_dataset.py:25`（`class TJ4DDataset(Custom3DDataset)`） |
| 类别（4 类） | `CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')` | `mmdet3d/datasets/TJ4D_dataset.py:59`；config `class_names` 同序（`configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head.py:50`） |
| train 划分 | `TJ4D_infos_train.pkl`，**5706 样本**（实测 pkl 长度） | ann_file 指定于 `configs/r4det/TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py:400`（主线 24e config 链的共同 data 块）；pkl 实测 `data/TJ4D/TJ4D_infos_train.pkl` |
| val 划分 | `TJ4D_infos_val.pkl`，**2040 样本**（实测 pkl 长度）；val 与 test 共用同一 ann_file | 同上 config `:412 / :424`；`split='training'` |
| trainval | `TJ4D_infos_trainval.pkl` 在盘但主线 config 未使用 | `data/TJ4D/` 目录实查 |
| val GT 规模 | 2040 帧 / 9081 GT 实例（审计节引用值） | §108（training_runs_full.md L24225） |
| 时序输入 | `seq_len` 由 config 控制（N=2/3/4 消融）；历史帧连续性失效时标记 `is_prev_frame_valid=False` | `mmdet3d/datasets/TJ4D_dataset.py:240–385` |
| 评估入口 | 训练启动时把 `tools/eval_tools/TJ4D-eval.py` 复制为 kitti eval 实现，日志打印 `USING EVAL TOOLS OF TJ4D DATASET`；VOD 分支同名打印为 `…OF VOD DATASET` | `tools/train_vod.py:139–153` |
| numba-jit 要求 | `TJ4D-eval.py` 与 `mmdet3d/core/evaluation/kitti_utils/eval.py` sha256 须为 `af4079a3beee…`（`@numba.jit` 已恢复），kitti_eval 481.3s→16.56s（29.1×）；违反即配方不合规 | training_runs_full.md 顶部「训练启动前必查」；§104.28 |
| AP 定义 | KITTI 风格 **AP40**：`num_sample_pts=41`、`sums/40*100` | `eval.py:127`（`get_thresholds`）、`eval.py:751` |
| strict / loose | 对全部 4 类统一：**strict = IoU 阈值 0.5**（`lap1=0.5`，min_overlap 索引 0），**loose = IoU 阈值 0.25**（`lap2=0.25`，索引 1）；难度 easy/moderate/hard 按框高/遮挡/截断 | `eval.py:843–849`（overlap 矩阵）、`eval.py:916–918`（postfix 命名） |
| Overall 三口径 | 同一聚合公式作用于 3D / BEV / 2D，分别输出 `Overall_{3D,BEV,2D}_{easy,moderate,hard}`；**主指标 = Overall_3D_moderate** | `eval.py:956–963` |
| GT 往返自检 | 导出+评估链 3D/BEV 无损（达 102.5 理论上限），2D 投影口径存在系统天花板差 | §159 |
| 非训练评估脚本 | `tools/test_vod.py`（standalone eval，探针统一口径用）；评估模式（test_mode, bs1）与训练内 val 有 ~0.2–0.3 级系统差 | §209.6、§223 |

**VoD / KITTI 数据集**：训练记录 §0–§226 中**未见 VoD 或 KITTI 数据集的正式训练/评估实验**。
文中 `tools/train_vod.py`、`tools/test_vod.py`、`vod_dataset.py` 只是脚本沿用名（评估实际走
TJ4D 栈）；磁盘归档提到旧项目「VOD world model」产物与 DreamerV3 参考分数（training_runs_full.md
L1740 附近），属 TJ4D 项目之前的历史遗留，非本项目实验。

---

## §2 Baseline 汇总表

按时间与协议分层。所有数字均为 Overall 3D moderate。

| # | baseline | 协议 / epochs / seed | 区间均值（窗口） | 全轮峰值 | best saved | 出处 | 溯源 |
|---|---|---|---|---|---|---|---|
| B1 | `baseline_temporal`（GRU+deform，无预训练） | 18e，单 seed，无 RSSM | 无记录（旧口径时代） | **34.50 @ep12** | — | §0/§2 表 | **[doc-only]** work_dirs 已删（`work_dirs/baseline_temporal` 不存在，find /data/lurui 无果） |
| B2 | `baseline_rssm`（RSSM v0） | 18e，单 seed | 无记录 | 33.54 @ep17 | — | §0/§2 | **[doc-only]** 目录已删 |
| B3 | motion_align v2 / v3 | 18e，单 seed | 无记录 | 34.01 @ep14 / 33.77 @ep11 | — | §0 | **[doc-only]** |
| B4 | Run 6/7/8（N×hdim 消融，18e） | 18e，单 seed | 无记录 | N3h64 34.27@ep14；N4h128 34.05@ep17；N3h128 32.87@ep17 | — | §7/§8 | **[doc-only]** |
| B5 | Run 9（N4+hdim128+pretrained，30e） | 30e，单 seed | 无记录 | **37.94 @ep19**（当时 ALL-TIME）；no-pretrain 对照 34.71@ep22 ⇒ pretrained +3.23 | ep22 权重在盘 | §9 | **[doc-only]** |
| B6 | Run 10 原始（N4+pretrained+head-v2，4卡 spg4 无累积） | 24e，单 seed（seed0） | 39.0613（ep12-16，本次审计从日志复算） | **40.60 @ep11**（log 实测 40.5950；奇数 epoch 未落盘） | 现盘 ep12=39.26 | §10/§10.7/§17.2 | **[log 已核对]** `work_dirs/rssm_N4_2x4_24e_pretrained_v2_head` |
| B7 | Run 10 三 seed 复现（3卡 spg2+GA2，与 B6 有 4 项协议差异） | 24e，seed 0/1/2 | 38.3902 / 39.1994 / 39.3990（**三 seed 窗口均值 39.00**） | 逐 seed 39.8802@ep16 / 40.5073@ep15 / 40.8800@ep14，**峰值均值 40.42±0.51**（旧口径 headline） | — | §19 | **[log 已核对]** 三 seed 目录逐 epoch 复算全符 |
| B8 | `no2d_igdr` N4 三 seed（fgfull 去 2D/IGDR） | 24e，seed 0/1/2 | **40.4400 ± 1.3475** | seed 间峰值均值 41.8296±1.3843（单 seed 峰值 40.3853@ep14 / 43.1449@ep15 / 41.9586@ep14） | 40.3853@ep14 / 42.2904@ep16 / 41.9586@ep14 | §47/§108 | **[doc-only]**（seed0 窗口 39.2809 由 §150 配对引用） |
| B9 | **matched N3/BPTT0 24e 三 seed（24e 论文基准，冻结）** | 24e，seed 0/1/2，DDP3，commit b403963 | **37.8594 ± 0.8128**（极差 1.5837；seed0 38.5453 / seed1 38.0713 / seed2 36.9616）；次窗口 ep12-18 37.7789±1.3518 | 42.1409@ep9 / 40.0658@ep9 / 39.3082@ep7（不属同一 seed，不可合成） | 41.3900@ep18 / 39.5026@ep8 / 38.6254@ep8 | §174；证据 `docs/evidence/n3_three_seed_baseline_20261029.json` | **[log 已核对]** 三目录逐 epoch 复算全符 |
| B10 | **matched GRU 三 seed（TemporalDeformableFusionBaseline）** | 同 B9 协议，唯一变量 = 融合模块 | 36.6954 / 38.2682 / 39.0040，三 seed 均值 **37.9892** | 39.0101@ep9 / 40.9025@ep8 / 41.5683@ep7 | — | §194 | **[log 已核对]** 三目录复算全符；RSSM−GRU = **−0.1298**（sample std 1.9470）UNRESOLVED |
| B11 | **official_parity N3/18e mask_v2（现役 18e 三卡主线基线）** | 18e，seed0，DDP3 bs2×GA2 | **44.2573** | **45.0920 @ep13** | — | §208.1 | **[log 已核对]** 逐 epoch 复算全符 |
| B12 | official_parity + BalanceV1 noLACA 18e（对照臂） | 同 B11，唯一变量 = KL 三件套 | 42.5992（Δ −1.6581） | 43.1052@ep9（Δ −1.9868） | — | §208.1 | **[log 已核对]** |
| B13 | official_parity 3card LACA+SGCB（§215/§221 判决臂） | 18e，seed0，DDP3，GA2 | **43.5399**（对 B11 −0.7174） | 44.1197@ep11 | ep18 | §221 | **[log 已核对]**（17 val，ep17 无 val 记录） |

引用规则：B9（37.8594±0.8128）只与同协议（matched N3/BPTT0/24e/DDP3）run 配对；
B11（44.2573）是 official_parity 18e 家族的基线；B9 与 B11 **不同栈不同协议，不可直接比大小**。
B7 的 40.42±0.51 是旧口径（全轮峰值均值），写作时必须换用窗口均值 39.00 或改写口径标注。

---

## §3 全量 run 清单（按训练记录九阶段分组）

> 溯源标记：`[log]` = 本次审计在 work_dirs 用 `*.log.json`（mode=val，`pts_bbox/KITTI/Overall_3D_moderate`）
> 逐 epoch 复算过；`[doc-only]` = 数字仅见于训练记录文档（多数 run 目录仍在，未逐一核对）；
> `[dir deleted]` = work_dirs 目录已不存在且全盘搜索无果。日期为记录标注日。
> 「唯一变量」指记录中声明的对照关系；括号内为对照对象。

### 阶段一：RSSM 起步（§0–§6，2026-08 下旬）

| run | config | 唯一变量 | 峰值（旧 BEST） | verdict | 溯源 |
|---|---|---|---|---|---|
| Run1 baseline_temporal | TJ4D-R4Det_baseline_temporal_det3d_2x4_12e.py | 参考 baseline（GRU） | 34.50@ep12 | 最强基线 | [dir deleted] |
| Run2 baseline_rssm | …_baseline_rssm_det3d_2x4_12e.py | GRU→RSSM（kl_scale=0.1, free_nats=0） | 33.54@ep17 | 判负（−0.96） | [dir deleted] |
| Run3 motion_align v1 | …_motion_align_rssm_det3d_2x4_12e.py | +motion-align；KL 仍压死 | 30.89@ep10 | 判负（踩坑跑） | [dir deleted] |
| Run4 motion_align v2 | 同上+KL 超参放开 | kl_scale 0.1→1.0、free_nats 0→1.0、warmup 3→5；**resume v1 续训（混杂变量）** | 34.01@ep14 | 追平 baseline（+3.12 含续训贡献） | [dir deleted] |
| Run5 motion_align v3 | 同 v2 | logstd 上界 3.0→0.0；从头训 | 33.77@ep11 | 持平略降（−0.24） | [dir deleted] |

§6 结论（当时推断，文中已自标注未消融验证）：RSSM 未超 GRU 34.50；两个假设（零初始化残差起步慢、velocity 恒零）后续由 v3 之后的 Xavier+action_dim=0 改动承接。

### 阶段二：主配方定型（§7–§17，2026-09-03～09-24）

| run | § | epochs/seed | 唯一变量 | 区间均值（窗口） | 峰值 | verdict | 溯源 |
|---|---|---|---|---|---|---|---|
| Run6 N3 hdim64 RSSM | §7 | 18e/1 | N=3 | 无记录 | 34.27@ep14 | — | [doc-only] |
| Run7 N4 hdim128 RSSM | §7 | 18e/1 | N=4+hdim128 | 无记录 | 34.05@ep17 | 容量-帧数匹配（单 seed） | [doc-only] |
| Run8 N3 hdim128 | §7 | 18e/1 | hdim 64→128（N3） | 无记录 | 32.87@ep17 | 判负 | [doc-only] |
| N4 hdim64 | §8 | 18e/1 | hdim（N4） | 无记录 | 33.00@ep12 | 判负 | [doc-only] |
| Run9 N4 pretrained 30e | §9 | 30e/1 | +pretrained（vs 34.71 无预训练 30e） | 无记录 | 37.94@ep19 | **+3.23 正收益**（Cyc −4.85 归因） | [doc-only] |
| Run9.7 30e lr2e4 变体 | §9.7 | 30e/1 | lr 1.5e-4→2e-4 | 无记录 | — | 负，未跑完 | [doc-only] |
| Run10 head-v2 原始 | §10 | 24e/1（4卡 spg4） | head v1→v2 | 39.0613 [log 复算] | **40.60@ep11**（未落盘） | **+2.66 峰值正收益**；§10.7 平台复现性评估 | [log] |
| Run10 三 seed | §19 | 24e/3（3卡 spg2 GA2） | seed（+协议 4 项差异） | 38.39/39.20/39.40（均值 39.00） | 峰值均值 40.42±0.51 | 复现成立 | [doc-only] |
| Run11 Truck×3 anchor | §11 | 24e/1 | Truck 多 anchor | 无记录 | 38.45@ep11 | 判负（vs Run10 同窗） | [doc-only] |
| Run12 Car-large + Truck×3 | §12 | 24e/1 | +Car×2 anchor | 无记录 | 38.11@ep14 | 判负 | [doc-only] |
| Run13 Doppler 动静 mask | §13 | 24e/1 | velocity-only mask β=0.5 | 无记录 | 36.21@ep8 | 判负 | [doc-only] |
| Run14 N4+truncated BPTT | §14 | 24e/1 | +BPTT | 无记录 | 37.84@ep14 | 判负 | [doc-only] |
| Run15 N2+BPTT | §15 | 24e/1 | N4→N2（hdim 128→64） | 无记录 | 38.08@ep14 | 判负 | [doc-only] |
| §16 频率加权 Overall 重排 | §16 | 口径实验 | 等权→频率加权 | — | — | 口径效应 +2.7~5.0 改变排名；只作说明不进主表 | [doc-only] |
| §17 checkpoint 制度 | §17 | 制度 | — | — | — | best+last+latest 保留制；后续多次清理见 §17.2 | [doc-only] |

### 阶段三：组件消融与类别专项（§18–§45，2026-09-04～09 中旬）

| run | § | 唯一变量 | 区间均值（ep12-16，n=5 除非注明） | verdict | 溯源 |
|---|---|---|---|---|---|
| no-temporal baseline | §20 | 去时序融合 | 34.6496 | 判负（vs 多 seed 组 38.39 同窗） | [doc-only] |
| deterministic latent | §21 | 随机 latent→确定性 | 37.0806（−1.31 vs 38.39） | 判负 | [doc-only] |
| KL0 seed0 | §22 | KL 梯度关闭 | 39.0634 | seed0 单点为正 → 触发多 seed | [doc-only] |
| FixedNoise posterior | §23 | 后验噪声固定 | 36.3474 | 判负 | [doc-only] |
| PosteriorOnly-Std | §24 | learnable std 去除 | 37.0408 | 判负 | [doc-only] |
| KL0 三 seed | §25 | 同 §22 ×seed1/2 | KL0 37.9448 vs RSSM 38.9962（Δ **−1.05**） | **三 seed 判负**，保留完整 RSSM | [doc-only] |
| Truck residual / detach / tower 三轮 | §26–§28 | Truck 专属回归细化 | 无记录 | 三轮均「伤 Cyc 零和」判负 | [doc-only] |
| Ped λ-recall 拆解 / pedrot4 | §29–§30 | 只读诊断 / anchor 朝向加密 | —（§29 只读） | pedrot4 败 | [doc-only] |
| Ped CenterHead 支线 | §31–§39 | Ped 独立 CenterHead 及 6 轮修复 | 逐臂见各节 | 全线未过门，ep7 隔离训练作对照资产 | [doc-only] |
| 预训练 cross-modal fusion / 共享残差 stem | §40–§41 | 门控短训 | — | 两项门控未过，停止 | [doc-only] |
| max_num 300→600 | §42 | 推理后处理 | — | 未恢复 Cyc loose，停止 | [doc-only] |
| Cyc 离线分解 | §43 | 只读 | — | oracle recall 41 点 PR | [doc-only] |
| CycCls 三 seed | §44 | Cyclist 独立分类分支 | 三 seed 踩线未过（seed2 停 ep18） | **判负** | [doc-only] |
| Run10 checkpoint averaging（ep12+14+16 等权平均权重，独立 eval） | §45 | 权重平均（非选峰） | 平均权重 Overall 40.5152（vs 主线峰值均值 40.42，Δ +0.09）；BEV 48.9652（Δ **+0.4052**） | Overall 维持主线水平；**仅 BEV 达 ≥+0.3 稳定提升** | [doc-only] |

### 阶段四：数据管线修复与补账（§46–§48，2026-09-20～24）

| run | § | 唯一变量 | 区间均值 | 峰值 | verdict | 溯源 |
|---|---|---|---|---|---|---|
| FG-FULL 管线修复+500 样本审计 | §46 | 数据管线（fgfull 家族起点） | 40.0187（FG-FULL N4） | 40.6924@ep16 | 管线修复成立；审计 500 样本 | [doc-only] |
| 补账：fgfull_N4 / N3_h128 / temporal_baseline / no2d 三 seed | §47 | 补记已发生训练 | fgfull_N4 40.0187；no2d_igdr N4 seed0 39.2809（峰值 40.3853@ep14） | — | no2d_igdr 家族起步 | [doc-only] |
| no2d_igdr seed1（截断 ep21） | §48 | seed | 无记录 | — | 截断记录 | [doc-only] |

### 阶段五：低维/机制探针与 MAI/MCI（§49–§90，2026-09-25～10-13）

| run | § | 唯一变量 | 区间均值 | 峰值 | verdict | 溯源 |
|---|---|---|---|---|---|---|
| z_t 因果诊断 | §49 | 冻结 ckpt 重放（只读） | — | — | 机制诊断 | [doc-only] |
| 低维 future-consistent latent 系列（lowdim_z / innovation / delta / spatial / rawnorm / 路线 A/B/C） | §50–§61 | 逐臂见节 | ep6/ep12 门控记录 | — | 路线 A/B ep6 门控败；路线 C ep12 机制首过 2% 但 AP 止损；候选 A/A2-R/C1/F1 **门控全败** | [doc-only] |
| **MAI 三 seed**（MotionAlignedRSSMFusion） | §62–§67 | innovation 后验（vs 同 seed no2d_igdr） | MAI 三 seed 39.8529±0.3850 vs 基线 40.4400±1.3475；配对 Δ **−0.5872±1.4105**（seed0 +? / seed1 −2.5063 / seed2 −0.0985） | 41.4160@ep16（seed0）/ 42.7727@ep6（seed1）/ 41.3163@ep12（seed2） | 机制可复现、**AP 不可复现**；MAI 保留为 MCI 消融组件 | [doc-only] |
| 完整 18e MAI seed0 | §66 | 18e 完整周期 | — | — | 记录 | [doc-only] |
| MCI-RSSM 立项+冒烟；MCI-v2 seed1 24e | §68 / §106 | measurement-conditioned innovation | **39.3786** | **42.9447@ep7**（无权重）；best saved 42.4026@ep12 | 立项；seed1 记录 | [doc-only] |
| z_t 区域分解 / 重建目标契约审计 | §69–§70 | 只读 | — | — | 诊断 | [doc-only] |
| 候选 A / A2-S / A2-R 进度与 ep6 门 | §71–§75 / §82 / §88 | z 语义监督+残差读出 | — | — | 未全门通过 | [doc-only] |
| 候选 C 立项诊断 / 雷达屏蔽对照 / C1 | §76–§87 | 缺测分组可区分性；C1 观测有效性条件化 | — | — | C1 未过冻结门，ep14 归档判负 | [doc-only] |
| F1 可靠性感知前端融合 | §83 / §85 | 立项未训 | — | — | 排程后被 GP-MSF 取代 | [doc-only] |
| §89–§90 七方向审查 | §89–§90 | 结构方向清单 | — | — | 产出 GP-MSF 方向 | [doc-only] |

### 阶段六：GP-MSF 结构线（§91–§110，2026-10-13～18）

| run | § | 唯一变量 | 区间均值（ep12-16） | 峰值 | verdict | 溯源 |
|---|---|---|---|---|---|---|
| GP-MSF 设计/接线/冒烟/修复（无训练） | §91–§102 | — | — | — | 工程修复：消息轴混排 P0、机头向量化 2.36×、成本拆分 | [doc-only] |
| GP-MSF formal 24e BPTT0 seed0 | §103–§104 | GP-MSF on（BPTT0） | **40.6101** [log 复算] | **41.8270@ep15**（=best saved） | armB 参照；过程含 entrypoint 根因（§104.20）与 numba eval 29×（§104.28） | [log] `work_dirs/gpmsf_formal24e_dense_bptt0_seed0` |
| armA（GP-MSF+BPTT1 seed0，ep21 受控停） | §104/§108 | BPTT0→BPTT1（+GP-MSF） | **41.2327**（同 seed 基线 39.2809 ⇒ +1.9518；三 seed 均值 40.4400 ⇒ +0.7927） | **42.1124@ep16**（=best saved；总览表误写 42.1288，见 §7-矛盾#1） | 增益落在 seed 噪声带内（§111 分辨力批判） | [log] `work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0` |
| 现役 RSSM 四点审计 / MCI-v2 seed1 启动 | §105–§106 | 只读/启动 | — | — | 审计 | [doc-only] |
| prior 三视界预测探针 | §107 | 冻结 ep16（只读） | — | — | **PRIOR_BELOW_PERSISTENCE**（prior 不预测下一帧） | [doc-only] |
| armA 增益逐类拆解 / BPTT0 seed1 启动与深挖 | §108–§110 | 只读 | — | — | §109 seed1 被用户切卡停止（§117） | [doc-only] |

### 阶段七：评测协议与候选/后处理审计风暴（§111–§137，2026-10-17～20）

| 实验 | § | 性质 | 关键读数 | verdict | 溯源 |
|---|---|---|---|---|---|
| ep12-16 窗口分辨力自审 | §111 | 只读统计 | 纯 seed 变化可推动窗口均值 ±2.2、Car ±4.6；窗口有效样本仅 1.3–1.5；GP-MSF +0.17/+0.79 全部落在 seed 噪声带 | **方法论红线**：单 seed 窗口差 <±1 不作结论 | [doc-only] |
| G3 干预电池 / OCGR 精修 | §112–§113 | 工具+短训止损 | — | OCGR 止损 | [doc-only] |
| box-query v1 观测器 + 双 seed 复核 | §114–§123 | 实现+12e 筛查 | 双 seed 复核 +1.14120（§123 表） | 最终判负（§118 GT 一致性误报、§121 离线审计、§122 短筛） | [doc-only] |
| BalancedPredictive v1 12e | §116 | 12e 单卡 | 峰值 **42.9290@ep8** [log 复算一致]；ep12 无（窗口不适用） | 一度误读「稳定提升」→ §208 上主线翻案 | [log] `work_dirs/balanced_pred_12e_screen_seed0` |
| 3D 质量监督修复（aligned IoU target） | §124 | 修复落地 | — | 进入 Q 线前置 | [doc-only] |
| pre-NMS 全链审计 | §125–§133 | 只读 | raw→topK 为最大候选损失（1551 GT）；topK 预算非杠杆（±0.03）；legacy quality 重排判负（81 项复现但 AP 不兑现） | 后处理线关闭 | [doc-only] |
| Truck size-only 机制筛 16e | §134 | 16e 机制筛 | — | 机制门 FAIL | [doc-only] |
| BalancedPredictive v2 12e | §135 | 12e | ep12=39.7817（n=1）；峰值 40.1773@ep9 | 低于 v1，未穿门 | [doc-only] |
| MCI-Pred 24e | §136 | 24e | **40.4694**（ep12-16）；峰值 42.0882@ep15 | 成熟窗口高于 MCI-v2 但机制门未执行，不升级 | [doc-only] |
| 类条件候选审计 | §137 | 只读 | 类别切换 oracle 上限 +0.0526 | 停止该线 | [doc-only] |

### 阶段八：修复定稿与 Q/预测/几何三线（§138–§172，2026-10-20～29）

| run | § | 唯一变量 | 区间均值 | 峰值 | verdict | 溯源 |
|---|---|---|---|---|---|---|
| dense-head G 系列（契约探针/G 实现/legacy 复算/lattice 门禁） | §138–§141 | — | — | — | corrected G 建立 | [doc-only] |
| matched C0/G 4e | §142–§143 | dense-head G（head-only 高温） | G−C0 ep4 **−1.9792**（post-fix 回放 −2.0102） | — | **FAIL** | [doc-only] |
| low-lr C0 calibration 2e | §144 | schedule 校准 | 全门 PASS | — | 允许 matched G | [doc-only] |
| N3 BPTT1 pre-fix 24e | §145 | BPTT1（pre-fix） | exploratory | — | 后被 §150/151 覆盖 | [doc-only] |
| post-fix 1e 门控 / 回放 | §146 / §148 | — | — | — | linkage PASS；旧权重回放 −0.0047/−0.0123 | [doc-only] |
| low-lr matched G 2e | §147 | G（低温） | G−C0 **−4.2793** | — | **FAIL**，dense-head 线关闭 | [doc-only] |
| fresh-head cache screen 4e | §149 | persistent-cache | — | — | FAIL | [doc-only] |
| **N3 matched BPTT0 修复包配对** | §150 | 数据流修复包（pre→post 同 ckpt 回放） | 36.0108 → **38.5453**（**+2.5345**）；BEV +2.5910；2D +1.9422 | 37.8082@ep13 → **42.1409@ep9** | 修复包正收益（Truck/Cyc 为主） | [doc-only] |
| final-source matched BPTT0/BPTT1 24e | §151 | BPTT1（final source） | 38.5453 → 38.2262（**−0.3191**） | 42.1409@ep9 → 39.4481@ep6 | **BPTT1 判负**（Truck +5.05 / Cyc −4.10 再分配） | [doc-only] |
| Q-only 2e screen（旧 ckpt） | §152 | +Q（conv_iou） | 同框 ep2 +1.0407（受旧数据流回归压低） | — | 相对信号成立 | [doc-only] |
| post-fix N2 BPTT1 24e | §153 | N2（post-fix） | −1.6328 | 峰值 +0.6326 但后段 −2.4771 | **判负** | [doc-only] |
| Q-only corrected-dataflow 2e | §154 | +Q | **+0.4549**（同框） | — | 预注册 PASS | [doc-only] |
| Q-only seed1 | §155 | seed | +0.4520（两 seed 均值 +0.4535） | — | 复现 PASS | [doc-only] |
| Q-only 4e stability | §156 | 4e | +0.4275（ep4） | — | PASS | [doc-only] |
| BPTT1 commit-chain 审计 | §157 | commit 二分 | 459f3f2 单独 −2.3463；a502959 +2.3953 | — | 修复包净效应解释 | [doc-only] |
| Q integration 100-iter preflight / GT 往返 | §158–§159 | 只读 | — | — | 全 PASS | [doc-only] |
| **DP-0 drop-pred 12e** | §160 | 观测丢弃+KL 平衡+innovation 预测 bundle | ep12=38.3844 [log 复算一致] | 40.2014@ep8 [log 一致] | **三点机制门 FAIL，判负**（预注册偏离：DP-1 未跑改跑 MO-1） | [log] `work_dirs/drop_pred_12e_screen_seed0_20261025` |
| SWA pilot | §161 | 权重平均（只读） | 不适用 | — | 负结果（−0.42/−0.97） | [doc-only] |
| **MO-1 missing-obs 12e** | §162 | drop→missing-obs | ep12=38.0753 [log 复算] | 39.2533@ep9 [log 复算] | 主读数 PARTIAL 但振幅护栏触发 **UNRESOLVED** | [log] `work_dirs/missing_obs_12e_screen_seed0_20261026` |
| **N4 matched BPTT0 重基线 24e** | §163 | N3→N4（matched 栈） | 37.4849（**−1.0604** vs 38.5453）；ep12-18 **−1.7204** [log 两窗口均复算一致] | 38.5919@ep10 [log] | **N4 判负**（缺口 Cyc loose） | [log] `work_dirs/fgfull_N4_no2d_igdr_bptt0_postfix_matched24e_seed0_20261024` |
| 近失带臂 1（全类 rotated-3D IoU） | §164 | IoU 回归损失 | +0.6992（ep12-16）/ −0.0808（ep12-18）；Car +5.18 但 Cyc −5.79 | — | **判负**（主端点不过门） | [doc-only] |
| 近失带臂 6a（Cyclist 权重 0） | §165 | 类条件 IoU | −0.4349 / −1.0655 | — | **NOT RETAINED**（只回收 8%/12% 损伤） | [doc-only] |
| **C3 高度分箱 24e** | §166 | 高度 bin 折进通道 | **−0.7383**（ep12-16）/ −1.4065（ep12-18） | 40.3073@ep6 | **NOT RETAINED**；Truck 三口径同向 +4.20/+4.78/+1.45 为唯一可保留单点 | [doc-only] |
| Cyclist 损伤判别 + seed 噪声地板 | §167 | CPU 逐 GT 对拍（只读） | geoOnly 148/205 边际候选；top-k=5 时 −71 TP；run 间 sd≈1.3 | — | 否掉置信度路径与 Cyc 自身 IoU 梯度；不启动路线 1/hinge | [doc-only] |
| seed1 校准结算 | §168 | seed 复核 | Δ5 Overall −0.4741、Cyc loose −2.6080（低于预注册阈值） | — | A 簇判读保留；A6a ep14 Car 机制门 FAIL；C3 高度信号被取用 | [doc-only] |
| PPR 12e 中间探针 + 完整结算 | §169/§172 | prior-prediction 读出 | ep8-12 均值 38.4738；ep4 峰值 41.6435 | — | **NOT RETAINED**（ep8/ep12 prior 低于 persistence） | [doc-only] |
| Doppler action 数据探针 | §170 | 只读 | 条件性方向运动信号 PASS；v_std 极稀疏 | 6e gate 排期 | [doc-only] |
| 完整 Q integration attempt1/2 | §171 | 全模型 Q 联训 | ep12-16 **38.1499**；Q−seed0 **−0.3954**；三 seed 均值 +0.2905 | — | **NOT RETAINED**（同 checkpoint 重排为正、完整联训损伤共享表示） | [doc-only] |

### 阶段九：official_parity 18e 主线与几何读出/预测线收束（§173–§226，2026-10-29～11-17）

| run | § | 唯一变量 | 区间均值 | 峰值 | verdict | 溯源 |
|---|---|---|---|---|---|---|
| A11 Car-only rotated-3D IoU 24e | §173/§175 | Car-only IoU（vs §174 seed0） | **+0.7842**（ep12-16）/ +0.4485（ep12-18）；Car strict +3.18/+3.65 | — | **NOT RETAINED**（Overall/保护门/near-miss 门 FAIL） | [doc-only] |
| Doppler action 6e gate | §176 | +Doppler action | ep4-6 +1.2784；三 seed 上下文 +1.5509 | — | 过门进 continuation | [doc-only] |
| Doppler ep6→24e continuation | §177/§178 | 18e 延长 | ep12-16/ep12-18 **−1.3923/−2.0756** | 40.7693@ep9 | **NOT RETAINED**（FAIL STOP，Cyc 塌陷） | [doc-only] |
| Q-only ep24 三 producer 复验 | §179 | producer seed 泛化（同框重排） | 三 producer Overall 3D Δ +0.5933/+0.4698/+0.9258，均值 **+0.6630**；BEV +0.5734；2D +0.0269 | — | **GO**（冻结 1125 非 Q tensor 不变；81 项 35 正/46 负需如实报告） | [json] `docs/evidence/qonly_ep24_three_producer_20261031.json` 已核对 |
| KL-balanced PPR 12e | §180 | balanced-KL PPR | ep8-12 38.2343 | 40.6411@ep4 | **NOT RETAINED** | [doc-only] |
| detached candidate-quality readout | §181 | 冻结读出 | — | — | MECHANISM_GO / NOT METHOD_GO | [doc-only] |
| A-4 oracle ceiling | §182 | 只读 oracle | — | — | 弱正，授权 12e 机制筛 | [doc-only] |
| posterior-delta readout S0+12e | §183 | posterior-delta | ep1-8 33.8302（n=8） | 39.6587@ep8 | ep8 M1 FAIL → §187 关闭全局预测线 | [doc-only] |
| 前景门控三探针 | §184 | 只读 | — | — | H_fg 否定 | [doc-only] |
| additive RSSM residual | §185 | 加性残差（frozen Q-only 上） | real−zero +0.0918 | — | FAIL（2D 保护门击穿） | [doc-only] |
| candidate-local RSSM residual F1 | §186 | 空间控制残差 | — | — | 未超 Q-only | [doc-only] |
| WM-0 prior-use frame-drop | §188 | 零训练底数 | k=1 保持 82.61% Overall 3D | — | PRIOR_USE_PARTIAL（BEV/2D 门击穿） | [doc-only] |
| A8 z/height code-weight 24e | §189 | code-weight | 峰值 41.4264@ep9 | — | AP GO FAIL，不扩 seed | [doc-only] |
| WM-1 严格因果 prior 12e | §191 | 因果 prior | ep8-12（n=5） | 37.2917@ep9 | M1_DEPENDENCE_ONLY | [doc-only] |
| ego-motion 因果审计 | §192 | CPU 只读 | t-1/t Doppler 几乎相同 | — | causal-warp 不构成独立变量 | [doc-only] |
| WM-2 compact action RSSM | §193 | action-conditioned | ep8-10（n=3） | 35.8646@ep7 | latent M2-1 PASS 但 AP 未保留，ep11 早停 | [doc-only] |
| **matched GRU 三 seed 结算** | §194 | RSSM vs GRU（matched） | 见 §2-B10 | — | **UNRESOLVED**（−0.1298；不能写等效/一方更优） | [log] |
| winner/loser mediation | §195 | 只读 | 损失先发生在 raw 几何 | — | 归因 | [doc-only] |
| Ped 候选重排 Stage A / frozen quality head 4e | §196/§199 | Ped quality head | ep1-4（n=4）；峰值 37.6674@ep2 | — | POOL_FAIL / **FAIL / NOT RETAINED** | [doc-only] |
| matched-GRU Q-only 三 producer | §197 | GRU 栈 Q-only | 均值 +0.2074（CI 跨 0） | — | **GATE_FAIL / NOT_DEPLOYED**（2D 门击穿） | [doc-only] |
| regression-only counterfactual | §198 | 只读 | — | — | 污染假设仍 UNRESOLVED | [doc-only] |
| candidate-level RSSM/GRU probe | §200 | 只读 | — | — | GATE_FAIL / NO CARRIER | [doc-only] |
| 六 run 复算重审 / box-query corrected preflight | §201–§202 | 只读 | — | — | 审计 | [doc-only] |
| ObjectQueryHead / ObjectBEV 工程验证 | §203–§204 | 工程（无正式 AP） | — | — | B1 BN 失败、B2 安全门阻断，未全面完成 | [doc-only] |
| Pre-RSSM geometry matched retrain | §205 | geometry 前移 | ep12-14（n=3）35.4885，**−2.3229** | — | AP gate FAIL，保护类崩塌 | [doc-only] |
| ObjectBEV RSSM 18e ep12-stop | §206 | ObjectBEV | ep1-12 均值记录 | — | 无严格对照、优化不稳定 | [doc-only] |
| **LACA+SGCB v1 单卡 18e（12e 快验→ep17 判停）** | §207 | +LACA +SGCB（双开关，单卡 GA6） | **46.3990**（对 parity_base 44.2573 **+2.1417**） | **47.5247@ep9** [log 一致] | 筛查级过门但 **Car strict −3.1627 保护门红灯**；单 seed 双开关不可归因 | [log] `work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105` |
| BalanceV1 上主线归因 | §208 | 只读取证 | 见 §2-B12 | — | −1.6581 归因 KL 三件套；pred 支路 BPTT0 死代码（§208.8） | [log]（两 run 均 [log]） |
| SGCB on/off 配对探针 | §209-探针 | 同 ckpt ep16 配对 eval | on 46.7876 / off 43.7152 ⇒ **SGCB 部署期贡献 +3.0724**（Car strict +13.50）；Δ 头塌缩（w 维 100% 饱和） | — | 候选 c（SGCB 伤 Car）排除；a/b 支持；keypoint 错位 Truck 1.606m 最大 | [doc-only]（探针 json 在 diagnostics_20261108/） |
| inline predictor × LACA 18e | §209-inline | 内联 e_t 目标 | ep12-14（n=3）43.1579 | 43.8692@ep12；ep14 42.8513 | **判负**（pred_loss 0.0006 假象、PRIOR_BELOW_PERSISTENCE、深 V 失稳） | [doc-only] |
| bufpred 18e | §210 | v2 跨帧残差 predictor | ep9=44.3218 [log 一致] | 44.3218@ep9 | **用户 ep11 提前终止**（vs SGCB 单卡 47.52@ep9 差 −3.2）；机制判决悬置 | [log] `work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_bufpred_seed0_20261108` |
| SGCB v2（蒸馏+decoded footprint）18e | §211 | 解耦残差+预载 | ep3-10 对 v1 **8/8 全负、均值 −1.40**；ep10 42.3282（−2.9315 最大落差） | — | **判停负结果**（蒸馏预载破坏共生均衡） | [doc-only] |
| B-b fusion-only bptt1 臂 | §212-Bb | bptt1+fusion-only 图 | — | — | **未启动**（两次 launch OOM，用户暂停） | — |
| SGCB v2 warm-start 6e | §212-ws | v1 ep16 + v2 头、只训 SGCB | 峰值对 §209-on 臂 **+0.08**（log 复算 peak 46.8719@ep3，46.8719−46.7876=+0.0843） | 46.8719@ep3 [log] | **FAIL**（< +0.30 门；几何读出线关闭） | [log] `work_dirs/sgcbv2ws_sgcbonly_6e_gpu4_20261110`；**§ 正文已于 2026-11-19 回写至训练记录**（矛盾#2 消解） |
| CBM+SGCB 原始 run（死锁） | §213.0–.2 | +CBM（互锁死锁） | ep1-6 = 18.92/25.40/30.66/37.65/40.44/37.97 | — | ep6 判死锁停（emb/ctx 投影精确全零，CBM 从未工作） | [doc-only] |
| **cbmfix（scratch 重跑）** | §213.3–.4 | 死锁修复（1e-3 break init） | **43.8107** [log 一致]（对 v1 −2.588，prereg 门 ≥45.40 FAIL） | 44.4181@ep15 [log 一致] | **用户判停**（ep17 中段 kill）；ep5 重放分叉 −0.54 已记录 | [log] `work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110` |
| 三卡 SGCB-only 判决 | §215/§221 | 协议（单卡→三卡） | **43.5399** [log 一致]（−0.7174 vs mask_v2） | 44.1197@ep11 [log 一致] | **+2.14 不复现，SGCB 三卡主张塌陷**；Cyc/Truck 增益为单卡特有 | [log] `work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112` |
| probe4 逐类 7 维 oracle-IoU 分解 | §214 | 只读 | BEV 平面 headroom 为高度组 3.6–9.1 倍 | — | 剩余空间定位 | [doc-only] |
| probe5 漏检死亡链（480 帧） | §215.1–.8 | 只读 | 四类 (3) NMS 桶全 0；anchor 桶 Truck 100%/Car 94.2%/Ped 78.3%/Cyc 81.7% | — | 漏检死在 anchor 类分层，不是后处理 | [doc-only] |
| probe6 训练集正样本覆盖 | §216 | CPU 只读 | Truck cov_hq 86.20%；唯一缺口 = 单一 10.76m anchor 对 19m 挂车 | — | 定位 | [doc-only] |
| decoded-footprint 联训 12e | §217 | keypoints 换 decoded（v1 唯一变量） | ep8-12 均值 **43.3574** [log 复算]，对 v1 同窗 46.0474 **−2.6900** | 44.8756@ep9 [log 一致] | **ep12 终审 FAIL，几何读出线终审关闭**（§217.5） | [log] `work_dirs/sgcbv1_dfpt_co12stop_gpu4_20261111` |
| klonly + LACA 18e | §218 | balanced-KL 去 pred 支路 | ep11 42.6472 | — | 未过冻结交接线 43.70 → 看守停跑 | [doc-only] |
| Truck 双尺寸锚点 12e | §219–§220 | +19m 双槽 anchor | ep8 **41.8133** [log 一致]（≤42.0 止损门） | 41.8133@ep8 | **止损关线**（Truck +1.34 被 Cyc −8.35/Ped −3.65 淹没） | [log] `work_dirs/truck2sz_co12stop_gpu4_20261113` |
| Probe 6-eval（评估模式偏差判别） | §222 | 只读配对 | 3card ep16 trainer−standalone −0.20；cbmfix ep16 wrapper 双口径差 +1.90（后判 wrapper 伪影） | — | 引出 probe7 | [doc-only] |
| Probe 7 全家族统一重测 | §223 | 统一 standalone eval | v1 ep14/16 = 46.99/46.79；mask_v2 ep12/18 = 44.97/44.06；3card ep18 43.86；cbmfix ep16 44.05；**CBM 效应改判 −0.21** | — | §222 悬案清算：+1.90 为 wrapper 伪影；ckpt 阶梯不可恢复（ep12/14/16 已清理） | [doc-only] |
| P1 writeback concat 三卡 18e | §222-P1 | RSSM 写回 add→concat+1×1 conv | **44.7836** [log 一致]（对 mask_v2 +0.5263） | 46.3681@ep13 [log 一致] | RUNNING→已完成（结果记录在 §225 引用）；对照门（≥+0.30 强正）满足弱正带 | [log] `work_dirs/writeback_concat_3card_seed0_20261113` |
| LACA-only 单变量臂 | §224 | baseline+LACA（去 SGCB） | 至 ep11 峰值 43.4248@ep7 [log] | — | **RUNNING**（2026-11-18 16:13 UTC 处于 ep12 iter 2400/5706） | [log] |
| SGCB v1 单卡复现 | §223(二) | GPU4→GPU5（同协议复现 §207） | ep12 43.8716 / ep13 45.9422 [log] | 45.9422@ep13 | **RUNNING**（ep14 进行中） | [log] |
| 2×2 因子矩阵补全（baseline / SGCB-only 单卡） | §225 | {LACA}×{SGCB} 缺格 | baseline 臂 ep10 峰值 43.1760@ep10 [log]；SGCB 臂 ep1 23.5437 [log] | — | **RUNNING**（GPU6/GPU7；sgcb 臂 11-18 晨重启后 ep2 进行中） | [log] |
| Probe 8 DEAR 前置验证 | §226 | CPU 只读 | T2 全量改判 union 24.6%（15.2% 作废）；T3 持久率 79.2%；T4 静残差 >1m/s 仅 0.9% | — | 原设计降权，修正方向 A/B 待裁决；EID 模块实现完成未训练（§226.9） | [doc-only]（根目录 dear_evidence_probe*.json） |

**非训练探针/审计实验汇总**（无 val 记录，不适用两口径）：§49/§69–§79/§81/§84/§86/§93–§94/§96/§101–§102/§107/§111/§114/§118/§120–§121/§125–§133/§137/§158–§159/§167/§170/§182/§184/§188/§192/§195/§198/§200–§204/§209-探针/§214–§216/§222/§223(Probe7)/§226。
探针证据文件：`docs/evidence/*.json`、根目录 `dear_evidence_probe*_result*.json`、`dear_fp_autopsy*.json`、
`diagnostics_20261108/`（在 source 快照内）。

---

## §4 消融矩阵（论文可用的重组视角）

> 每行：对照 → 唯一变量 → 数字 → verdict。两口径 = 区间均值（窗口）+ 全轮峰值@ep。

| # | 消融 | 对照组 | 唯一变量 | 涉及 run | 区间均值（窗口） | 全轮峰值 | verdict | 出处 |
|---|---|---|---|---|---|---|---|---|
| A1 | **RSSM vs GRU（matched，论文核心对照）** | matched GRU 三 seed（B10） | 融合模块（MotionAlignedRSSMFusion vs TemporalDeformableFusionBaseline） | §174 三 seed vs §194 GRU 三 seed | 37.8594±0.8128 vs 37.9892（**−0.1298**，配对 +1.85/−0.20/−2.04）；ep18-24 −1.0892 | RSSM 42.1409@ep9(s0)；GRU 41.5683@ep7(s2) | **UNRESOLVED**（不写等效/更优） | §194 [log] |
| A2 | RSSM vs GRU（阶段一，无预训练 18e） | baseline_temporal | RSSM 模块族 | Run1–5 | 无记录 | 34.50 vs 30.89–34.01 | RSSM 判负（历史） | §0 [dir deleted] |
| A3 | **BPTT0 vs BPTT1（matched final-source）** | matched N3 BPTT0 | rssm_bptt_steps 0→1 | §151 两臂 | 38.5453 → 38.2262（**−0.3191**） | 42.1409@ep9 → 39.4481@ep6 | BPTT1 判负 | §151 [doc-only] |
| A4 | BPTT1 commit-chain | 修复包内二分 | commit 459f3f2 / a502959 | §157 | 459f3f2 单独 −2.3463，a502959 恢复 +2.3953 | — | 解释修复包构成 | §157 [doc-only] |
| A5 | **N4 vs N3（matched）** | matched N3 BPTT0 seed0 | seq_len 3→4 | §163 | 37.4849（**−1.0604**）；ep12-18 −1.7204 [log 两窗口复算一致] | 38.5919@ep10 | **N4 判负**（Cyc loose 缺口） | §163 [log] |
| A6 | N2（post-fix BPTT1） | N3 BPTT1 栈 | seq_len 4→2 | §153 | −1.6328（峰值 +0.6326 后段 −2.4771） | — | 判负 | §153 [doc-only] |
| A7 | N/hdim（阶段二，18e） | Run7 N4h128 | N、hdim | Run6/7/8、N4h64 | 无记录 | 34.27/34.05/32.87/33.00 | 单 seed 参考级 | §7–8 [doc-only] |
| A8 | **pretrained 有无（30e）** | N4 30e 无预训练（34.71@ep22） | pretrained_tj4d.pth | Run9 vs §9.0 对照 | 无记录 | 37.94@ep19 vs 34.71@ep22（**+3.23**） | 正收益（Cyc −4.85 归因） | §9 [doc-only] |
| A9 | **head v1 vs v2** | Run9（N4 30e pretrained） | 检测头代际 | Run10 vs Run9 | —（30e vs 24e 不共窗） | 40.60@ep11（24e）vs 37.94@ep19 | 正收益；Run10 三 seed 复现 | §10/§10.3/§19 [log B6] |
| A10 | GP-MSF（BPTT0/BPTT1） | no2d_igdr 同 seed/三 seed | GP-MSF 模块 | §103–§104/§108 | BPTT0 40.6101 [log]；armA 41.2327（+1.9518 同 seed） | 41.8270@ep15 / 42.1124@ep16 [log] | 效应落在 seed 噪声带（§111），不单独立法 | §104/§108/§111 [log] |
| A11 | **official_parity 数据流修复** | pre-fix 同 ckpt 回放 | 修复包（§150 清单） | §150 | 36.0108→38.5453（**+2.5345**） | 37.8082@ep13→42.1409@ep9 | 正收益（N3/BPTT0 matched 栈定型） | §150 [doc-only] |
| A12 | LACA（单变量） | mask_v2 谱系 | use_backward_projection | §224（RUNNING） | 至 ep11 无窗口 | 43.4248@ep7 [log] | 待 ep12-16 | §224 [log] |
| A13 | SGCB v1（单卡，双开关臂） | parity_base mask_v2 | +LACA +SGCB 同开（归因留待分解） | §207 | 46.3990（**+2.1417**） | 47.5247@ep9 | 筛查级过门；Car strict −3.16 保护门红灯；**三卡不复现** | §207/§221 [log] |
| A14 | SGCB 部署期贡献（同 ckpt on/off） | §207 ep16 checkpoint | sgcb Δ 界开关 | §209-探针 | 单点配对：on 46.7876 / off 43.7152（**+3.0724**；Car strict +13.50） | — | SGCB=补偿器（门控系统性形变，cm 级） | §209-探针 [doc-only] |
| A15 | SGCB v2（解耦残差+蒸馏） | v1 | 残差解耦+预载 | §211 | ep3-10 8/8 全负均值 −1.40 | ep10 42.3282 | 判负 | §211 [doc-only] |
| A16 | SGCB warm-start | §209-on 臂 ep16 | 只训 SGCB 6e | §212-ws | +0.08（峰值） [log 复算] | 46.8719@ep3 | FAIL（<+0.30 门）；**读出线关闭** | §212-ws [log] |
| A17 | decoded-footprint keypoints | v1（唯一变量） | keypoints center→decoded | §217 | ep8-12 43.3574（**−2.6900** vs v1 46.0474） | 44.8756@ep9 | FAIL 终审，**线关闭** | §217/§217.5 [log] |
| A18 | CBM（死锁臂 / cbmfix） | v1（单卡 GA6 协议） | +CBM | §213 | 死锁臂 ep6 37.97 判停；cbmfix **43.8107**（−2.588） | cbmfix 44.4181@ep15 | cbmfix prereg FAIL 判停；统一口径后 CBM 效应 **−0.21**（§223 改判） | §213/§221/§222/§223 [log cbmfix] |
| A19 | **Q-only（候选 quality 读出）** | 同 checkpoint Q-off | 只训 conv_iou（12,336 参数） | §152/§154/§155/§156/§179 | +1.0407（旧栈）/ +0.4549 / +0.4520（两 seed +0.4535）/ +0.4275（4e）/ **+0.6630（三 producer ep24）** | — | **GO（唯一跨 producer 稳定为正的机制）**；81 项 35/46 非全胜须如实报告 | §179 [json 已核对] |
| A20 | 完整 Q integration | matched 三 seed | Q 联训 | §171 | 38.1499（seed0 配对 **−0.3954**；三 seed 均值 +0.2905） | — | **NOT RETAINED**（联训损伤共享表示） | §171 [doc-only] |
| A21 | Q-only on GRU 栈 | matched GRU | +Q | §197 | +0.2074（CI 跨 0） | — | GATE_FAIL / NOT_DEPLOYED | §197 [doc-only] |
| A22 | KL0 | 完整 RSSM 三 seed | KL 梯度关闭 | §22/§25 | 37.9448 vs 38.9962（**−1.05**） | — | 三 seed 判负 | §25 [doc-only] |
| A23 | KL 三件套上主线（BalanceV1） | mask_v2 | balancing+per-cell free-bits(+pred 死支路) | §208 | 42.5992（**−1.6581**） | 43.1052@ep9 | 判负，机制归因 KL→0 与 prior 镜像化 | §208 [log] |
| A24 | klonly（去 pred 支路） | mask_v2 ep11 交接线 | balanced-KL-only × LACA | §218 | ep11 42.6472（< 43.70 线） | — | 未过交接线判停 | §218 [doc-only] |
| A25 | 预测线总集（DP-0/MO-1/PPR/kl-balanced PPR/posterior-delta/inline/bufpred/WM-2） | 各自基座 | next-frame prediction 变体 | §160/§162/§169/§172/§180/§183/§187/§209-inline/§210/§193 | DP-0 ep12 38.3844 [log]；PPR ep8-12 38.4738；bal-PPR ep8-12 38.2343；post-delta ep1-8 33.8302；inline ep12-14 43.1579 | DP-0 40.2014@ep8 [log]；MO-1 39.2533@ep9 [log]；PPR 41.6435@ep4 | **全线判负/UNRESOLVED/悬置**；机制侧仅 §188–193 WM 读数存活 | 各节 [log 部分] |
| A26 | WM 系列（prior-use 机制） | — | frame-drop/因果 prior/compact action | §188/§191/§193 | — | — | PRIOR_USE_PARTIAL / M1_DEPENDENCE_ONLY / latent PASS+AP 未保留 | 各节 [doc-only] |
| A27 | C3 高度分箱 | matched N3 栈 | 高度 bin 折进通道 | §166/§168 | **−0.7383** / ep12-18 −1.4065 | 40.3073@ep6 | NOT RETAINED；Truck 三口径 +4.20/+4.78/+1.45 唯一保留单点 | §166 [doc-only] |
| A28 | A11 Car-only IoU | §174 seed0 | Car-only rotated-3D IoU | §175 | +0.7842 / ep12-18 +0.4485；Car strict +3.18 | — | NOT RETAINED（保护门+机制门 FAIL） | §175 [doc-only] |
| A29 | 近失带臂 1 / 臂 6a | matched 栈 | 全类/类条件 IoU 回归 | §164/§165 | +0.6992/−0.0808；−0.4349/−1.0655 | — | 判负 / NOT RETAINED | §164–165 [doc-only] |
| A30 | Doppler mask / Doppler action | Run10 / parity 栈 | velocity mask / action 输入 | §13/§176/§178 | 6e +1.2784 → 24e −1.3923/−2.0756 | Run13 36.21@ep8；Doppler 24e 40.7693@ep9 | 双双判负 | §13/§178 [doc-only] |
| A31 | 类别专项（Truck residual×3 / Ped CenterHead 线 / CycCls / Truck 双锚点） | 各自主线 | 类别专属模块 | §26–§28/§31–§39/§44/§220 | CycCls 踩线未过；truck2sz ep8 41.8133 [log] | — | 全部判负/关线 | 各节 [log truck2sz] |
| A32 | CBM 死锁（工程教训臂） | cbmfix | ctx/emb 零初始化互锁 | §213.2 | ep1-6 曲线 | — | 死锁实证（emb_proj 精确全零）→ 初始化方差 ±3-4 教训 | §213 [doc-only] |
| A33 | writeback concat（P1） | mask_v2 | 写回 add→concat+1×1 conv | §222-P1 | **44.7836（+0.5263）** | 46.3681@ep13 | 弱正带（0~+0.30 强正门判读见记录）；支持 RSSM 读出叙事 | §222-P1/§225 [log] |
| A34 | Truck 双尺寸锚点 | v1 | +19m 槽 | §220 | ep8 41.8133（≤42.0 止损） | 41.8133@ep8 | 止损关线（Truck +1.34 被 Cyc −8.35 淹没） | §220 [log] |
| A35 | checkpoint averaging / SWA | Run10 / matched | 权重平均 | §45/§161 | SWA −0.42/−0.97 | — | 均为负结果 | §45/§161 [doc-only] |

---

## §5 溯源抽查记录

> 工具：只读 python 解析 `work_dirs/<run>/*.log.json` 中 `mode=val` 行的
> `pts_bbox/KITTI/Overall_3D_moderate`（每 epoch 取最后一次 val），计算 ep12-16 等权均值与全轮峰值。
> 抽查共 **20 项**（9 关键 + 11 背景；任务要求 ≥6 关键 + 3 次要）。

### 关键数字抽查（9 项）

| # | 被核数字（文档声明） | 核对命令要点 | 日志实际值 | 一致性 |
|---|---|---|---|---|
| K1 | §174 seed0 窗口 38.5453、峰值 42.1409@ep9 | 解析 `work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/*.log.json`（24 val，ep1-24） | 窗口 [37.6926,39.7747,37.8114,38.6112,38.8367] 均值 38.5453；峰值 42.1409@ep9 | **一致** |
| K2 | §174 seed1 38.0713 / seed2 36.9616；三 seed 37.8594±0.8128 | 同法解析 seed1_20261027、seed2_20261028 | 38.0713（峰值 40.0658@ep9）/ 36.9616（39.3082@ep7）；三 seed 均值 37.8594、样本 std 0.8128 | **一致** |
| K3 | §208 mask_v2 窗口 44.2573、峰值 45.0920@ep13 | 解析 `work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105`（18 val） | 窗口均值 44.2573；峰值 45.0920@ep13 | **一致** |
| K4 | §207 LACA+SGCB v1 窗口 46.3990、峰值 47.5247@ep9 | 解析 `work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105`（16 val，ep17 判停） | 窗口均值 46.3990；峰值 47.5247@ep9 | **一致** |
| K5 | §194 GRU 三 seed 36.6954/38.2682/39.0040（RSSM−GRU −0.1298） | 解析 `…_matched24e_gru_seed{0,1,2}_20261101` | 三窗口均值全符；GRU 峰值 39.0101@ep9 / 40.9025@ep8 / 41.5683@ep7；均值 37.9892，差 −0.1298 | **一致** |
| K6 | §179 Q-only 三 producer +0.6630 GO（+0.5933/+0.4698/+0.9258） | 读 `docs/evidence/qonly_ep24_three_producer_20261031.json` 的 verdict/headline | verdict=GO；overall_3d_moderate per-producer {0:+0.5933, 1:+0.4698, 2:+0.9258}，mean_delta 0.662967 | **一致** |
| K7 | §213.4 cbmfix 窗口 43.8107、峰值 44.4181@ep15 | 解析 `work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110`（16 val） | 窗口均值 43.8107；峰值 44.4181@ep15 | **一致** |
| K8 | §210 bufpred ep9 44.3218、ep11 终止 | 解析 `…_laca_sgcb_bufpred_seed0_20261108`（10 val，ep1-10） | 峰值 44.3218@ep9 | **一致** |
| K9 | 阶段一 GRU baseline_temporal 34.50@ep12 | 找 `work_dirs/baseline_temporal`（及 /data/lurui 全盘 find） | **目录不存在**（Run1–5 目录均已删） | **[doc-only] 无法追溯**（仅训练记录 §0–§2 表与逐 epoch 曲线留存） |

### 背景抽查（10 项）

| # | 被核数字 | 日志实际值 | 一致性 |
|---|---|---|---|
| B1 | §10 Run10 原始 BEST 40.60@ep11（未落盘） | `work_dirs/rssm_N4_2x4_24e_pretrained_v2_head`：峰值 40.5950@ep11；窗口（本次复算）39.0613 | **一致**（40.60 为 40.5950 两位舍入） |
| B1b | §19 三 seed 窗口 38.39/39.20/39.40、峰值 39.88/40.51/40.88 | `work_dirs/run10_headv2_multiseed/seed_{0,1,2}` 逐 epoch 复算：38.3902/39.1994/39.3990；39.8802@ep16/40.5073@ep15/40.8800@ep14 | **一致** |
| B2 | §163 N4 matched −1.0604 / −1.7204 | `…_matched24e_seed0_20261024`（19 val）：窗口 37.4849（38.5453−37.4849=1.0604）；ep12-18 37.4879 vs 39.2083，差 −1.7204 | **一致** |
| B3 | §160 DP-0 ep12 38.3844、峰值 40.2014@ep8 | `work_dirs/drop_pred_12e_screen_seed0_20261025`：ep12=38.3844（12e run 仅 ep12 落窗）；峰值 40.2014@ep8 | **一致** |
| B4 | §162 MO-1（log 抽查） | `work_dirs/missing_obs_12e_screen_seed0_20261026`：ep12=38.0753、峰值 39.2533@ep9 | **一致**（与 §162 UNRESOLVED 叙事相容） |
| B5 | §116 BalancedPredictive v1 峰值 42.9290@ep8 | `work_dirs/balanced_pred_12e_screen_seed0`：峰值 42.9290@ep8 | **一致** |
| B6 | §104/§108 GP-MSF BPTT0 40.6101 / armA 41.2327、42.1124@ep16 | 两目录逐 epoch 复算全符 | **一致**（但阶段总览表写 42.1288，见矛盾#1） |
| B7 | §221 三卡 SGCB-only 43.5399 / 44.1197@ep11 | `…_laca_sgcb_3card_seed0_20261112`（17 val） | **一致** |
| B8 | §222-P1 writeback 44.7836 / 46.3681@ep13 | `work_dirs/writeback_concat_3card_seed0_20261113`（18 val 完整） | **一致** |
| B9 | §220 truck2sz ep8 41.8133 止损 | `work_dirs/truck2sz_co12stop_gpu4_20261113`（8 val） | **一致** |
| B10 | §217 dfpt 曲线 ep8-12（42.25/44.88/42.99/44.77/41.90） | `work_dirs/sgcbv1_dfpt_co12stop_gpu4_20261111`：42.2469/44.8756/42.9886/44.7743/41.9017；ep8-12 均值 43.3574（对 v1 −2.6900） | **一致** |

**结论**：日志可追溯的关键数字 **18/19 全部一致**；唯一不可追溯项为阶段一 Run1–5（目录已删，数字依赖文档表格）。
另发现文档内部一处数字漂移（阶段总览 armA 42.1288 vs 全文与日志 42.1124，见 §7-#1）。

---

## §6 在跑实验现状（2026-11-18 只读检查，时间均换算 UTC+8）

> 任务背景中「§213.3 cbmfix 在跑」与「§217 decoded-footprint 在跑」的快照**已过时**：两者均已收口
> （cbmfix 于 11-12 判停，§213.4；dfpt 于 11-13 01:10 UTC 由 watchdog SIGTERM，§217.5 FAIL）。
> 当前实际在跑 4 个训练臂：

| run | work_dir | GPU | 启动 | 当前进度（11-18 16:13 UTC = 11-19 00:13 +8 时点） | 最新 val |
|---|---|---|---|---|---|
| §224 LACA-only 单变量臂 | `official_parity_N3_18e_rssm_bptt0_laca_gpu4_seed0_20261116` | GPU4 | 11-16 11:07 +8 | **RUNNING**：ep12 iter 2400/5706（~3.3s/iter，ETA ~1.4 天） | ep1-11，峰值 43.4248@ep7 |
| §223 SGCB v1 单卡复现 | `sgcbv1_repro18e_gpu5_20261116` | GPU5 | 11-16 | **RUNNING**：ep14 iter 700/5706（~2.2s/iter，ETA ~17h） | ep1-13；ep12 43.8716、**ep13 45.9422** |
| §225 baseline 单卡格 | `official_parity_N3_18e_rssm_bptt0_gpu1base_seed0_20261116` | GPU6 | 11-16 22:17 +8 | **RUNNING**：ep11 iter 2150/5706（~3.0s/iter） | ep1-10，峰值 43.1760@ep10 |
| §225 SGCB-only 单卡格 | `official_parity_N3_18e_rssm_bptt0_gpu1sgcb_seed0_20261116` | GPU7 | 11-16 22:17 +8（11-18 08:46 UTC 重启，launch.log 有 Traceback 记录，watchdog 接管） | **RUNNING**：ep2 iter 2650/5706（ETA ~3.4 天，**落后 base 臂 9 个 epoch**） | 仅 ep1 23.5437 |

已收口（本轮核对）：§213 cbmfix（16 val，判停）、§217 dfpt（12 val，ep12 FAIL 关线）、
§215/§221 三卡 SGCB（17 val）、§220 truck2sz（8 val 止损）、§222-P1 writeback（18 val 完整）、
§218 klonly、§209-inline、§210 bufpred、§211 v2、§212-Bb（未启动）。
GPU0-3 为外部任务（yanzexin SGDet3D，§225 记录）。

---

## §7 矛盾 / 异常 / 不可追溯清单（编号，供 missing_evidence.md 复用）

> 本节为审计中实际检查到的冲突、撞号与追溯缺口。0 项检查不存在——共 17 项。

1. **armA ep16 数字漂移**：阶段总览表（L78）写「formal 24e armA（ep16=42.1288）」，但正文 8 处
   与 work_dirs 日志（本次复算）均为 **42.1124@ep16**。总览笔误，引用一律用 42.1124。
2. **§212-ws 节体缺失**（**2026-11-19 已消解**：正文已回写至训练记录 §212-ws 节，逐 epoch 曲线/两口径/判决齐备；以下为当时状态）：「SGCB v2 warm-start 6e FAIL（最高 +0.08）」只有总览/TOC/§17 checkpoint
   表三处引用；§211 末尾归位勘误声称移回，但 §211 末尾实际是 §211.4（v2 从头训收口）文本，
   **warm-start 独立小节的正文（逐 epoch 门控过程）不在文档中**。数字可由
   `work_dirs/sgcbv2ws_sgcbonly_6e_gpu4_20261110`（6 val，peak 46.8719@ep3）复算佐证
   （46.8719 − §209-on 臂 46.7876 = +0.0843 ≈ +0.08），但过程性证据（6e 内逐轮配对）无正文。
3. **§209 撞号**：「§209-探针」（LACA+SGCB 归因探针）与「§209-inline」（inline predictor 判负）两节同号。
   外部引用若写「§209」有歧义，必须带后缀。已在文档顶部勘误声明。
4. **§212 撞号**：「§212-Bb」（fusion-only bptt1 臂，未启动）与「§212-ws」（warm-start）同号，同上。
5. **§215 撞内容**：§215 节标题是「协议判决臂：LACA+SGCB 三卡 18e」（11-12 追加），
   但其子节 §215.1–§215.8 是 probe5 漏检死亡链内容（11-10 写入）；阶段总览按「§214–216 = probe4/5/6」
   引用。引用 probe5 结论时应写「§215.1–.8」而非「§215」。
6. **§222 / §223 二次撞号**：§222 = Probe 6-eval（11-14）与「§222 P1 writeback」（11-15）同号；
   §223 = Probe 7（11-15）与「§223 SGCB v1 复现」（11-16）同号。均为并行会话追加，无勘误行
   （顶部勘误只覆盖 §209/§212）。
7. **§222 与 §223 结论冲突（probe7 已清算但 §222 正文未回写）**：§222 记录「cbmfix trainer-val 膨胀
   +0.73/+1.90、影响所有 CBM run 数字可信度」；§223 probe7 证明该膨胀是 probe5/6 runpy wrapper
   伪影，CBM 统一口径效应改判 −0.21。引用 CBM 效应时**只能用 §223 的 −0.21**，不得引用 §222 的悬置区间。
8. **§19 的 40.42±0.51 是旧口径**：三 seed「峰值均值±std」，同节窗口均值实为 39.00。早期文档与
   快照常把 40.42 当 headline；论文引用必须带口径标签或改用 39.00 / matched 三 seed 37.8594±0.8128。
9. **不同栈的窗口均值不可横比**：阶段二–五的 40.44±1.35（no2d_igdr N4 三 seed）、40.0187（FG-FULL N4）、
   40.6101（GP-MSF BPTT0 24e）均属**修复包之前**的 N4/no2d 栈；matched N3 栈是 38.5453/37.8594；
   official_parity 18e 栈是 44.2573。三栈基线相差 4–6 分是数据流/协议差异，不是方法增益。
10. **阶段一–二 run 的区间均值记录缺失**：Run1–15 与 §20–§48 的 run 只有旧 BEST（=全轮峰值），
    ep12-16 窗口均值仅 §19 之后才有；论文若需这些 run 的窗口口径，须回放日志（多数目录仍在，
    但 Run1–5 已删，**永久缺失**）。
11. **§174 best saved 集合漂移**：seed1 证据生成时的 ep4/12/16 权重已被清理，当前 best saved 从
    剩余 {8,24} 复算（39.5026@ep8）；峰值与窗口不受影响。引用 checkpoint 可用性时以 §174.5 当前表为准。
12. **§213.3 resume 重放分叉**：cbmfix 因 ZCode 重启 killed 后从 ep4 resume，ep5 val 重放
    41.1917→40.6563（−0.54）；窗口均值与判定不受影响，但逐 epoch 曲线中 ep5 是双值，引用曲线时需注明。
13. **评估双口径系统差**：训练内 val（DDP val）与 standalone test_vod 有 −0.11~−0.43 的窄带差
    （§223 全臂实测）；§209-探针另有 ~0.3 级差。跨口径数字（如 §207 的 46.3990 训练 val vs §209 的
    46.7876 standalone）不得直接混用。
14. **3card run 目录名混淆**：`work_dirs/` 同时存在 run 目录 `official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112`
    与 config dump 目录 `TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card`（无 val 记录）。
    脚本按 glob 匹配会误取后者。
15. **§212-Bb / §224/§225 部分 run「RUNNING」状态与实际进度差**：§212-Bb 至今未启动（两次 OOM 暂停），
    记录状态「用户暂停」正确；但 §217 在总览仍标「RUNNING」而实际已于 11-13 收口 FAIL（快照未更新）。
    引用 §217 结论用 §217.5。
16. **§104.20 小节号占用 `##` 级**：`## 104.20`（entrypoint 根因）为历史遗留，全库引用「§104.20」
    与「§104」并列存在，检索时注意区分（已保留原样的声明在顶部勘误）。
17. **§3 勘误自认的叙事冲突（保留项）**：§3 表注（v1 Ped 19.87 归因 KL 压死）与 §6.5（KL 死是中性）
    两处推断互相不一致，文档已自行标注「两处均为推断」。论文如引用阶段一归因，只能作为历史假设，
    不得当作已验证结论。

**无法追溯数字汇总**（引用需标 doc-only）：Run1–5 全部逐 epoch 数字（目录已删，#10/#17）；
§212-ws 的逐轮配对过程（#2，**正文已于 2026-11-19 回写**，逐轮曲线见训练记录 §212-ws 节）；
所有标注 [doc-only] 的表格行数字（记录在案但本次未逐一回放日志）。
