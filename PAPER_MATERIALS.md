# PAPER_MATERIALS — R4Det + Motion-Aligned RSSM（ICML 论文准备主索引）

> **用途**：为后续 ICML 论文写作提供可追溯的事实索引；复杂细节放在 [`paper_materials/`](paper_materials/) 子文档，结论必须能回查源码/配置/原始日志。
> **只读声明**：本次只新建/更新论文材料文档（`PAPER_MATERIALS.md`、`paper_materials/*.md`），未修改任何源码、配置、训练日志、权重或结果。
> **快照时间**：2026-12-28T03:46Z（UTC+8 2026-12-28 11:46；训练文件状态快照 03:39Z）；分支 `codex/q-quality-screen`；HEAD `42b33409b3c5116243344f16ccba0ffe59a18eac`。当前 tracked 工作区 clean（仅 untracked 论文材料与 cleanup manifests），见 §18.3。
> **证据标签**：`[CODE]` 当前主仓源码；`[CONFIG]` `mmcv.Config.fromfile` 解析/配置快照；`[LOG]` 原始 `*.log.json` 或 runtime receipt；`[DOC]` 已有文档/README；`[INFERENCE]` 本材料推导；`[UNKNOWN]` 未核验/缺失。
>
> **子文档**：
> - [`paper_materials/architecture.md`](paper_materials/architecture.md) — 基线对象、数据流、阶段配置谱系、SGCB/IGDR/因果边界、注释不一致。
> - [`paper_materials/mathematical_formulation.md`](paper_materials/mathematical_formulation.md) — 逐公式、逐损失、代码行号、梯度/stop-gradient/训练推理差异。
> - [`paper_materials/experiments.md`](paper_materials/experiments.md) — 独立重算的逐 epoch 曲线、Peak-3/Best/ep12–16、类别拆解、纠错。
> - [`paper_materials/training_audit.md`](paper_materials/training_audit.md) — **2026-12-28 全量原始训练文件审计**：695 个 log.json、418 个 run 目录、216 个有 val、73 个 ≥18 val；active/partial/历史 run、StageA、receipt、checkpoint、源码快照与数据 pkl 逐项核对及修正清单。
> - [`paper_materials/code_reference.md`](paper_materials/code_reference.md) — 源码/配置/workdir/receipt 索引与只读复算脚本。
> - [`paper_materials/figures_and_tables.md`](paper_materials/figures_and_tables.md) — 图表规划、图注模板、数据可得性。
> - [`paper_materials/PAPER_MATERIALS.md`](paper_materials/PAPER_MATERIALS.md) — 指向本主文档的短入口（兼容 `paper_materials/` 目录布局）。

---

## 1. Executive Summary

**项目一句话**：在 4D radar-camera 3D 检测器 **R4Det**（TJ4DRadSet，四类 3D 检测）中，把原本确定性的时序融合替换/扩展为 **Motion-Aligned RSSM**：维护稠密 BEV 隐状态 $(h_t,z_t)$，用运动对齐的状态转移、prior/posterior、传感器 grounded 的雷达 occupancy/Doppler/height/RCS 预测与 KL、strict-history H1 监督，再通过 history/aligned-prior consumer 和 SGCB/IGDR 读出接入检测路径；并采用 **StageA 预测式预训练 → StageB 3D 检测微调** 两级协议。

**目前能安全主张的结论**：
- **已完成 18e 主表**：mainline trunk `Peak-3 45.9742 (13/9/14)` vs PathC v5c `Peak-3 48.4050 (12/16/15)`（Best `48.8455@12`）。这是 **officialized stack 上的系统级 bundle 差距**，不是 RSSM 单变量因果。
- PathC+IGDR `Peak-3 47.7604 (15/14/17)` 比 PathC 低 `0.6446`；raw receipt 共 13 个：7 failed、5 running、1 completed（最终 exit 0），跨卡/重启/allocator 混杂，**不能归因于 IGDR**。
- StageA-Max 3e 验收完成（无 NaN；H1 detached-state 探针 38 PASS/1 WARN/0 FAIL，确认无当前帧泄漏；prior rollout/open-loop 代理优于 balance8），但仍是代理证据。
- 当前 active（2026-12-28T03:39Z）：`balance8 Max v2`（GPU7，14 val，Best 45.9747@13）、`StageA-Max Max v13`（GPU6，8 val，Best 44.6261@8）、`Max v13-h1rel r20f05`（GPU5，2 val，Best 34.2357@2，正式 18e 已启动）；`Max v6` 已于 2026-12-27 15:30Z 停止（10 val）。均未完成 18e，不能进入最终主表。
- 全量原始训练日志审计（2026-12-28）另外发现并补录 `PathB v5b`、frozen RSSM PathC、predpretrain StageB、`future_write_v1`、`fwv2abd2_24e`、`fwfrzdepth`、`fwbptt2`、`horizon_h2` 等 run；详见 `paper_materials/training_audit.md` §3。

**最大缺口（Critical）**：缺少 (i) 原始 R4Det 官方配置/权重的同卡复现，(ii) 同卡同协议 **RSSM vs DGTF** 单变量 18e，(iii) consumer/SGCB/IGDR 的 18e 单变量消融，(iv) 多 seed/置信区间/推理开销。详见 §16–§17。

**本次交付**：主文档（本文件，19 节）+ 6 个详细子文档（含 `training_audit.md`）+ `paper_materials/PAPER_MATERIALS.md` 入口；参数规模审计见 §4/§6；原始日志全量核查见 `paper_materials/training_audit.md` 与 §11。

---

## 2. Research Problem and Motivation

### 2.1 任务定义（输入/输出）

- **任务**：TJ4DRadSet 上的 4D 毫米波雷达 + 单目相机 3D 目标检测；类别 `Pedestrian, Cyclist, Car, Truck`（`TJ4D_dataset.py:58-59`）`[CODE]`。
- **输入**：当前帧 + 连续历史帧（配置 `seq_len=3`，old→new；图像 480×640，radar 点 `(x,y,z,Doppler,SNR/RCS)` 5 维；BEV 画布 216×248，范围 `[0,-39.68,-4,69.12,39.68,2]`）`[CONFIG]/[LOG]`。
- **输出**：每帧 3D 检测框（中心/尺寸/朝向/类别）及 KITTI 风格 3D/BEV/2D AP；主指标 `pts_bbox/KITTI/Overall_3D_moderate`。

### 2.2 研究问题

R4Det 的原始时序模块是 `TemporalDeformableFusion`（DGTF）：用当前/上一帧 BEV 特征预测 deformable offset/mask，对上一帧 warp 后做 GRU 式门控（`temporal_r4det_fusion.py:9-119`）`[CODE]`。其特点/限制：
1. 历史信息是上一帧**真实 BEV 特征**，没有显式的内部状态分布；
2. 无 prior/posterior、无 KL、无预测式监督；
3. 没有强制的“当前帧不可见”的 prior 路径与消费者，难以分析 prior 是否真正提供增量信息；
4. 训练/推理的时序路径和辅助分支语义需要明确区分（当前 R4Det 训练采样、推理取均值）。

### 2.3 当前项目动机与假设（必须区分已验证与未验证）

- **动机（`[DOC]`/`[INFERENCE]`）**：4D radar 稀疏、遮挡/低光下单帧检测不稳；若 temporal state 能以概率形式表示“运动后的场景状态”，并通过 grounded predictive signals 约束（雷达 occupancy/Doppler/height/RCS），可能提供比确定性 warp 更可解释、更可校准的时序证据。
- **H1（已部分验证，代理级）**：连续隐状态的预测监督（forecast/prior/posterior occupancy/H1）能学到非平凡 prior/rollout；StageA-Max 的 rollout/open-loop IoU 优于 balance8 `[LOG]`；但这不等价于 3D AP 提升。
- **H2（实现级已验证，AP 未验证）**：在 `align_offset_mode='state_only'` 下，prior 路径不读当前帧特征；H1 detached-state 探针对 encoder/posterior/alignment 梯度为 0 `[CODE]/[LOG]`。
- **H3（待验证）**：history/aligned-prior consumer、SGCB context/prior_readout 能把预测状态变为检测增量；目前只有 500-iter branch-off/梯度证据与 PathC bundle 结果，无 18e consumer 单变量消融。
- **H4（未验证/高风险）**：StageA 预测式预训练初始化会迁移为 StageB AP 收益；StageA 代理指标改善但 v13/v2/v6 均未完成 18e。
- **负结果/纠错**：旧 `free_nats` 方向、recon consumer、部分 SGCB/logvar 版本被证伪或修复；不能把旧配置的机制结论直接搬到当前代码 `[DOC]/[LOG]`。

---

## 3. Repository and Code Structure

### 3.1 仓库顶层结构（实际索引）

`[CODE]` 顶层目录（2026-12-28）：`configs/`（其中 `configs/r4det/` 有 209 个配置）、`mmdet3d/`、`me_rssm/`、`tools/`、`tests/`、`docs/`、`data/`、`checkpoints/`、`work_dirs/`、`assets/`、`slides/`；训练结果主要在仓库外 `/data/lurui/work_dirs/`，源码快照在 `/data/lurui/source/r4det_*`。
- **训练文件盘点（2026-12-28 实测）**：808 个顶层 workdir、695 个 `*.log.json`（418 个 run/log 目录）、372 个 run 含 train/val、216 个含 val、73 个 val≥18、138 个 `epoch_*.pth`、324 个含 `runtime_receipts` 的目录；2026-11-20 后有 val 的 run 共 49 个。完整方法/核对结果见 `training_audit.md`。

| 路径 | 作用 | 关键内容 |
|---|---|---|
| `mmdet3d/models/detectors/R4Det.py` | R4Det 检测器/调度中心 | `IGDRModule`、特征提取、temporal/LACA/SGCB 调用、2D/3D/dense 损失、train/test |
| `mmdet3d/models/fusion_layers/rssm_fusion.py` | RSSM 时间融合 | `BEVRSSMTemporalFusion`、`MotionAlignedRSSMFusion`、KL/forecast/occ/H1/consumer/checkpoint |
| `mmdet3d/models/fusion_layers/temporal_r4det_fusion.py` | DGTF 基线 | `TemporalDeformableFusion`、`TemporalDeformableFusionBaseline`/adapter |
| `mmdet3d/models/necks/BEVCross_modal_attention.py` | cross-modal BEV fusion | `Cross_Modal_Fusion` |
| `mmdet3d/models/img2bev/forward_projection/GeometryDepth_Net.py` | PDF/深度 | Radar-depth GDC、72-bin depth、context |
| `mmdet3d/models/img2bev/forward_projection/ViewTransformerLSS.py` | LSS view transform | lift + voxel pool → BEV |
| `mmdet3d/models/img2bev/backward_projection/backward_projection.py` | LACA | `BackwardProjection`，3 cross + 2 self + gradient checkpoint |
| `mmdet3d/models/img2bev/forward_projection/BEV_FRPN.py` | FRPN | former/latter proposal supervision |
| `me_rssm/sgcb/sgcb_head.py` | SGCB 检测头 | `SGCBAnchor3DHead`、`SGCBRefiner`、prior_readout、aux loss |
| `mmdet3d/datasets/TJ4D_dataset.py` | 数据集/序列构造 | `TJ4DDataset`、历史帧有效性、增强 |
| `mmdet3d/core/evaluation/kitti_utils/eval.py` | KITTI AP | strict/loose、Overall moderate 定义 |
| `mmdet3d/models/detectors/base.py` | 损失汇总/推理基类 | `_parse_losses_fused`、`forward_test` |
| `me_rssm/nan_guard.py` | 累积梯度/NaN 保护 | `NaNGuardCumulativeOptimizerHook` |
| `tools/train_vod.py` | 训练入口 | Config/seed/model/dataset/runner 构建；`--deterministic --seed 0` |
| `tools/` | 评测/诊断工具 | `test_vod.py`、summarize/dump/diagnose 等（具体见 `code_reference.md`） |
| `configs/r4det/*.py` | 配置库 | official/simplified/RSSM StageA/StageB/历史版本 |
| `docs/` | 技术文档/证据 | `training_runs_full.md`、`todo.md`、RSSM 设计/审计报告、`docs/evidence/` |
| `data/` | 数据 | `TJ4D_infos_train.pkl`（5706）、`TJ4D_infos_val.pkl`（2040） |
| `checkpoints/` | 预训练权重 | `pretrained_tj4d.pth`（1.09GB；含 GRU baseline temporal 权重，RSSM 随机初始化）`[DOC]` |

### 3.2 代码阅读入口与材料边界

- 完整模块/行号索引：[`paper_materials/code_reference.md`](paper_materials/code_reference.md)；架构细节：[`paper_materials/architecture.md`](paper_materials/architecture.md)；公式：[`paper_materials/mathematical_formulation.md`](paper_materials/mathematical_formulation.md)。
- 论文引用核心源码时必须回到原始源码；本材料只做导航，不替代代码/日志。
- 历史文档（`docs/R4Det_RSSM_full_report.md`，2026-09-19，commit `a76d194`）记录了更早的 40+ 个 RSSM 实验与失败机制，但代码/配置已变化，只能作为历史背景并标注日期 `[DOC]`。

---

## 4. Baseline Architecture

### 4.1 三个“基线”对象（不可混用）

| 对象 | 配置/代码 | 关键事实 |
|---|---|---|
| **官方 R4Det 完整配置（论文意义）** | `configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py` | `R4Det` + `TemporalDeformableFusion` + `Anchor3DHead`；PDF/GeometryDepth/LSS、radar pillar/SECOND、SRP/PaintBEVFusion、Cross_Modal_Fusion、LACA/FRPN、2D RPN/RoI/mask、props；`freeze_images=True`，`use_box3d_supervision=True`；`use_igdr` 未显式设置但 2D 分支在场，构建模型含 `igdr_fusion`；bs4、workers6、18e；`load_from=work_dirs/TJ4D-R4Det_det3d_2x4_12e-final/epoch_2.pth` **当前不存在** `[CONFIG]` |
| **工作区精简 3D 配置** | `configs/r4det/TJ4D-R4Det_det3d_2x4_12e.py` | `R4Det` + `TemporalDeformableFusion` + `Anchor3DHead`；`ConcatConvFusion`；无 2D RPN/RoI、无 props/msk2d/LACA/SRP/IGDR；`freeze_images=False`；README 将该文件列为 R4Det 权重配置，与 official 描述不一致 `[CONFIG]/[DOC]` |
| **本仓库 mainline `trunk`** | `/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py` | officialized 栈（LACA/SRP/Cross_Modal/2D/IGDR off）+ `MotionAlignedRSSMFusion` 冷启动（`bptt=0`、`free_nats=1.0`、`future_write` on、无 predictive aux/consumer）+ SGCB decodedkp；init `pretrained_tj4d.pth`；bs2×GA6、18e；GPU6；Peak-3 45.9742 `[CONFIG]/[LOG]` |

**其他历史基线（仅作谱系）**：早期 `TemporalDeformableFusion`（Run 1，18e BEST 34.50，日志已删 `[DOC]`）；`No-Temporal`（§20，35.59@20，旧协议 `[DOC]`）；`BEVRSSMTemporalFusion` 无 motion-align（Run 2，33.54，旧协议 `[DOC]`）。这些不能与当前 officialized 18e 主表直接比较。

### 4.2 DGTF 机制（基线时间融合）

`TemporalDeformableFusion` (`temporal_r4det_fusion.py:9-119`) `[CODE]`：
1. `offset_mask_generator(cat(feat_curr, feat_prev))` 预测 offset + mask；
2. `ModulatedDeformConv2d(feat_prev, offset, mask)` 对齐上一帧真实 BEV；
3. GRU 式门控 `z,r=σ(conv_z/r([curr, aligned]))`，`h_t=(1-z)*curr + z*conv_h([curr, r*aligned])`；
4. `output_layer(h_t)`（3×3 ConvModule）输出；
无随机状态、无 prior/posterior、无预测监督。

### 4.3 参数量（实测，非估算）

在 2026-12-27T16:58Z 用当前配置在 CPU 上 `build_model`（未加载预训练权重，重定向 `mask_save_dir/meta_info.figures_path` 到临时目录），统计 `sum(p.numel())` `[CODE]/[CONFIG]`：

| 配置 | 总参数 | 主要构成 |
|---|---:|---|
| `official_9418d1` | **103.077M** | `img_backbone 23.508M`、`img_roi_head 16.541M`（含 mask 2.624M）、`img_rpn_head 0.594M`、`backward_projection 16.409M`、`depth_net 12.119M`、`rangeview_foreground 9.091M`、`PaintBEVFusion 9.293M`、`pts_backbone 4.208M`、`img_neck 3.346M`、`adaptive_collapse_conv 3.443M`、`cross_attention 1.475M`、**`temporal_fusion(DGTF) 1.699M`**、`pts_bbox_head 0.027M` |
| `trunk`（RSSM cold） | **112.153M** | 同样栈；**`temporal_fusion(RSSM) 10.640M`**、**`pts_bbox_head(SGCB) 0.293M`**；无 IGDR |
| `v13`（StageB Max v13） | **114.430M** | 同样栈；**`temporal_fusion 12.631M`**、**`pts_bbox_head 0.448M`**、IGDR on；含 prior_readout/SGCB |
| 可获取计算量 | **未测 FLOPs/latency** `[UNKNOWN]` | 训练日志有 iter time/peak memory，但不是推理 FLOPs；需补测（§17） |

**注意**：参数规模增加主要来自 RSSM（比 DGTF +8.941M）与 SGCB/IGDR，不能把总 AP 差异归因于单一模块，论文需报告同参数量/FLOPs 对照（§16）。

---

## 5. Proposed Architecture

### 5.1 整体数据流（文字 + Mermaid）

```mermaid
flowchart LR
  R["4D Radar points<br/>N x 5"] --> R1["Pillar voxelize 0.16m<br/>RadarPillarFeatureNet"]
  R1 --> R2["PointPillarsScatter + SECOND + SECONDFPN<br/>B x 384 x 248 x 216"]
  I["Image 480x640"] --> I1["ResNet50 + FPN<br/>5 levels 256ch"]
  I1 --> I2["GeometryDepth_Net<br/>72-bin depth + context"]
  I2 --> I3["ViewTransformerLSS<br/>lift/pool -> BEV 256 x 216 x 248"]
  I1 --> RV["MRF3Net range-view foreground"]
  R2 --> SRP["SRP / PaintBEVFusion<br/>(optional local stack)"]
  I3 --> CM["Cross_Modal_Fusion<br/>cross-attention + concat 3x3"]
  SRP --> CM
  CM --> TF["MotionAlignedRSSMFusion<br/>state_only align + ConvGRU + prior/posterior<br/>forecast / occ / KL / H1"]
  TF --> LACA["LACA BackwardProjection<br/>3 cross + 2 self"]
  RV --> LACA
  LACA --> SGCB["SGCBAnchor3DHead<br/>SGCB refiner + prior_readout"]
  TF --> SGCB
  SGCB --> IGDR["IGDR (optional, v13 on)<br/>2D mask/depth -> BEV residual"]
  IGDR --> OUT["3D boxes / KITTI AP"]
  SGCB --> OUT
  H["history_consumer (strict h/z)<br/>aligned_prior_consumer"] --> SGCB
  TF -.-> H
```

（Mermaid 仅示意当前 StageA/B 组件；`SGCB`/`LACA`/`SRP`/`IGDR` 为本地 officialized 扩展，论文需区分原始 R4Det 与新增。）

### 5.2 StageA 预测式预训练 → StageB 检测

- **StageA**（`predpretrain_stageA_v5d_balance8_max_h1feat_ckpt_seed0_gpu5_20261225` 等）：`use_box3d_supervision=False`；3D box head off，但保留 2D RPN/RoI/mask、depth、FRPN former/latter、rangeview、RSSM forecast/occ/KL/H1；3e；无 val AP；初始化 `pretrained_tj4d.pth`（RSSM 随机）`[CONFIG]/[LOG]`。
- **StageB**（PathC/v2/v6/v13/v13-h1rel）：`use_box3d_supervision=True`；加载对应 StageA ep3；18e；每 epoch val；RSSM/consumer/SGCB/IGDR 继续训练；不同版本差异见 §5.3/§11。
- **BPTT 语义**：`seq_len=3`、`rssm_bptt_steps=2` 是 3 帧 teacher-forced 窗口（历史帧 `h/z` checkpoint 链接），**不是** open-loop rollout；当前 StageA/B 的 `future_write=None`，不写未来帧监督 `[CONFIG]/[CODE]`。

### 5.3 当前配置谱系中的关键开关

| 版本 | init | IGDR | 关键 RSSM/consumer 配置 |
|---|---|---:|---|
| trunk | `pretrained_tj4d.pth` | off | `seq_len=3, rssm_bptt_steps=0, free_nats=1.0, future_write` on；未设 `align_offset_mode`（默认 `current_and_state`）；无 forecast/occ/H1/consumer |
| StageA balance8 / Max | `pretrained_tj4d.pth` | off | `seq_len=3,bptt=2,free_nats=0`；forecast 2.5（Max 1.5）、posterior 1.85、prior .65（Max .65/RCS4.5）、KL .25/.025；Max 加 H1 .10/.02；3D box off |
| PathC v5c | StageA v5c ep3 | off | forecast 1.8、post .9、prior .5、history channel_rms/gate1、aligned sgcb_readout、prior_readout；`state_only,bptt2,free_nats=0,future_write=None` |
| PathC+IGDR | PathC v5c ep3 | on | 配置单变量 `use_igdr=True`；13 receipts（7 failed/5 running/1 completed）/跨卡/重启混杂，不能作单变量 |
| B1 final | StageA v4 ep3 | off | **history_consumer off**；aligned_prior on；prior_readout on；KL .5/.05；16 val，log 止于 ep17 iter600 |
| PathB v5b | StageA v5b r2 ep3 | off | **history/aligned consumers off**；prior_readout on；KL .25/.025；11 val，partial |
| frozen RSSM PathC | StageA v5c ep3 | off | `..._3e.py`；history/aligned on；`cumulative_iters=2`；3 val/3 ckpt，completed |
| balance8 Max v2 | balance8 ep3 | off | prior_logstd hinge .02、history channel_rms/gate .5、aligned gate .5、prior_readout；SGCB 旧 snapshot 公式 |
| StageA-Max Max v6 | StageA-Max ep3 | off | prior hinge .04、history channel_rms/reliability prior_logstd、aligned gate .5、SGCB gate .01；已停止 |
| StageA-Max Max v13 | StageA-Max ep3 | on | forecast 1.2、prior .35、hinge .04、history cell_rms/gate .5、SGCB gate 0/logvar[-10,4]/reg .1；active GPU6 |
| v13-h1rel r20f05 | StageA-Max ep3 | on | v13 + H1 raw .20/feat .05/checkpoint + centered reliability（center ln .9，T .25）on history/aligned；正式 18e active GPU5，2 val |

---

## 6. Detailed Module Analysis

> 详细行号/分支见 `paper_materials/architecture.md` 与 `code_reference.md`。所有 shape 以当前代码/配置/日志为准；未运行时验证的 shape 标 `[INFERENCE]`。

### 6.1 模块级速查表

| 模块/源码 | 输入 → 输出 | 计算/实现 | 与前后的关系 / 相对基线 |
|---|---|---|---|
| `R4Det.extract_feat` (`R4Det.py:1489-2346`) | `img_metas, points, img` → 融合 BEV/特征、历史状态 | 按帧调用 radar/camera/PDF/SRP/CrossModal/RSSM/LACA；seq old→new；eval 可预缓存历史帧特征 | 主调度；StageA/B 共用；训练 vs `simple_test` 分支不同 |
| Radar backbone (`pts_voxel_encoder`/`pts_backbone`/`pts_neck`) | points `(N,5)` → BEV `(B,384,248,216)` | pillar 0.16m + PointPillarsScatter + SECOND + FPN | 进入 SRP/CrossModal；official/trunk/v13 同栈 |
| ResNet50+FPN (`img_backbone/neck`) | image `(B,3,480,640)` → 5-level `256ch` | ResNet50 + FPN | 进入 GeometryDepth 与 LSS；`freeze_images=True` |
| `GeometryDepth_Net` (`GeometryDepth_Net.py`) | image levels + radar → 72-bin depth + context | radar-depth GDC + depth net | official/trunk/v13 均 on（`use_radar_depth=True`）；深度损失权重/监督按配置 |
| `ViewTransformerLSS` (`ViewTransformerLSS.py`) | context + depth + calib → BEV image `(B,256,216,248)` | 72-bin lift + voxel pool | 进入 CrossModal/SRP；参数计入 depth/backbone 以外的 LSS 几何 |
| `Cross_Modal_Fusion` (`BEVCross_modal_attention.py`) | radar + image BEV → `(B,256,216,248)` | channel mean/max cross-attn + concat 3×3 conv | official/trunk/v13 同；简化配置用 `ConcatConvFusion` |
| SRP/PaintBEVFusion | radar + depth/rangeview + image → BEV | point-painting/融合 | official/trunk/v13 均 on；简化配置 off |
| `MotionAlignedRSSMFusion` (`rssm_fusion.py:1179-2712`) | `feat_t` + 历史 `h/z` → `feat_out`、`(h,z)`、aux losses/stats | state-only deform align + ConvGRU transition + prior/posterior + output_proj; 训练采样，推理均值 | trunk 冷 RSSM；StageA/B 全量；详见 §7 与子文档 |
| `BackwardProjection` LACA (`backward_projection.py`) | BEV/image levels/rangeview → BEV | 3 cross + 2 self transformer，proposal 当前全 1，rangeview foreground 调制；gradient checkpointing | 在 RSSM 后，送入 SGCB head；official/trunk/v13 on；简化配置 off |
| `SGCBAnchor3DHead` (`sgcb_head.py:703-1160`) | LACA BEV + `sgcb_ctx` + anchors → cls/bbox/dir + aux | 继承 `Anchor3DHead`；9 keypoint context 的 `SGCBRefiner`；optional `prior_readout`；bounded residual | 当前 StageB 检测头；trunk 有 SGCB 但无 prior evidence；v13 head 0.448M |
| `IGDRModule` (`R4Det.py:323-410`) | `S_BEV` support + 2D features → `RC_BEV` 残差 | softmax support 聚合（T=.01）、RMS、`0.25*tanh` 有界 gamma/beta、gate | 仅当前帧检测路径，不进 prior；v13 on，PathC/v6 off |
| `TJ4DDataset` (`TJ4D_dataset.py`) | annotation pkl → seq frames/tensors | 同 seed 历史增强；image_idx 连续性校验；无效历史置零/mask | 三帧 old→new；`RepeatDataset(times=2)` |
| `Base3DDetector._parse_losses_fused` (`base.py`) | losses dict → total loss/stats | 键名含 `loss` 求和；`stat_*` 仅日志 | 所有 loss 汇总；NaN guard 下游 |

### 6.2 参数量分解（实测摘要）

- 总量：official **103.077M**；trunk **112.153M**；v13 **114.430M**（见 §4.3；CPU 构建，未加载权重）。
- v13 关键子模块（相同构建输出）：`pts_backbone 4.208M`、`pts_neck 0.599M`、`img_backbone 23.508M`、`img_neck 3.346M`、`img_rpn_head 0.594M`、`img_roi_head 16.541M`、`depth_net 12.119M`、`rangeview_foreground 9.091M`、`cross_attention 1.475M`、`backward_projection 16.409M`、`temporal_fusion 12.631M`、`adaptive_collapse_conv 3.443M`、`PaintBEVFusion 9.293M`、`pts_bbox_head 0.448M`（其中 SGCB refiner 0.267M、prior_readout 0.154M、基础 conv/cls/reg 0.027M）。
- RSSM 内部（v13，实测）：encoder 0.591M，transition 3.540M，prior_mu/prior_logstd 各 0.590M，posterior_mu/posterior_logstd 各 1.180M，decoder 0.886M，output_proj 0.590M，align_h/z offset_mask 各 0.124M + deform_conv 各 0.590M，forecast/occ heads 约 1.335M，history_gate 0.066M，aligned_prior_readout 0.590M，aligned_prior_gate 0.066M。
- DGTF 内部（official，`TemporalDeformableFusion`）：总 1.699M（offset_mask_generator + deform_conv + conv_z/conv_r/conv_h + output_layer；`[CODE]` 构建/源码）。
- 计算量：**未测 FLOPs/推理延迟**；不要把训练 log 的 `time` 当推理 FLOPs。建议同设备实测（§17）。

### 6.3 关键实现/边界细节

- **训练/推理差异**：`R4Det` 传 `deterministic = not self.training`；训练 `z_t` 重参数化采样，验证/推理 `z_t=μ_q` `[CODE]`。`BEVRSSMTemporalFusion` 类 docstring 的“both use posterior mean”与 detector 实际行为不符（§16）。
- **BPTT/状态**：`rssm_bptt_steps=2` 下历史帧用 `_FutureStateCheckpoint` 连接，卷积权重共享；`reset_for_samples` 使用非 in-place mask。不要把 3 帧 teacher-forced 误写成开环 rollout `[CODE]`。
- **严格历史消费者**：`history_consumer` 仅读 pre-current `(h_prev,z_prev)`，identity transition + prior_mu + output_proj + norm + 零初始化 gate；`aligned_prior_consumer` 在 `state_only` 下读 prior；`sgcb_readout` 返回 channel-RMS readout×reliability/consistency，**绕过 `_ReliabilityGate`**（只有 `bev_residual` 用 gate）`[CODE]`。
- **SGCB/prior_readout**：`SGCBRefiner` 用 decoded 4 corners+4 mids 的 9 个 BEV keypoint（chunk 4096/8192）采样 detached context，bounded delta/logvar/gate；`prior_readout` 在 SGCB head 内对 prior evidence 做 cls/bbox residual（cls cap 1.0，bbox cap .25，末层零初始化）；v13 `loss_gate_weight=0`，logvar [-10,4] `[CODE]`。
- **源码版本边界（2026-12-28 核查）**：当前 HEAD `42b3340` 的核心模型文件与 h1rel snapshot 相同；v13 snapshot 的 `rssm_fusion.py` 缺少后来加入的 `_parse_reliability_range_cfg`；v2 snapshot 的 `sgcb_head.py` 还是旧 NLL 公式 `0.5*(res^2*exp(-logvar)+logvar)`，因此 v2 日志出现负 `loss_sgcb_nll`，不能拿当前 fixed-sigma+calibration 公式解释。详见 `training_audit.md` §5。
- **IGDR/LACA/SRP 归属**：`IGDRModule` 是本地 officialized 组件，v13 才 on；`BackwardProjection` LACA、SRP/PaintBEVFusion 是 officialized 栈的本地实现；论文需明确哪些属于原始 R4Det 论文/官方代码，避免把本地扩展全算新增。`[DOC]/[CODE]`

---

## 7. Mathematical Formulation

> 完整推导/代码行号见 [`paper_materials/mathematical_formulation.md`](paper_materials/mathematical_formulation.md)。以下为核心的代码忠实表述。

### 7.1 状态、对齐与转移

- 稠密 BEV 状态：$h_t\in\mathbb{R}^{B\times128\times216\times248}$（确定性），$z_t\in\mathbb{R}^{B\times256\times216\times248}$（随机），当前观测特征 $f_t\in\mathbb{R}^{B\times256\times216\times248}$ `[CODE]`。
- 运动对齐（`align_offset_mode='state_only'`）：
  $$
  o^h_t,m^h_t = \operatorname{Conv}_{off}([h_{t-1},z_{t-1}]),\quad
  h^{al}_{t-1}=\operatorname{DeformConv}(h_{t-1};o^h_t,m^h_t)
  $$
  $z$ 路径同式（只看历史状态；不读当前 $f_t$）`[CODE]`（`rssm_fusion.py:2131-2155`）。
- ConvGRU 转移：
  $$
  r_t,u_t=\sigma(\operatorname{Conv}_{r,u}([z^{al}_{t-1},h^{al}_{t-1}])),\quad
  \tilde h_t=\tanh(\operatorname{Conv}_{c}([z^{al}_{t-1}, r_t\odot h^{al}_{t-1}]))
  $$
  $$
  h_t=(1-u_t)\odot h^{al}_{t-1}+u_t\odot \tilde h_t
  $$
  （`action_dim=0`；`ConvGRUCell` `rssm_fusion.py:487-536`）。

### 7.2 Prior / Posterior / 采样 / KL

- 观测编码：$e_t=\operatorname{Encoder}(f_t)$（256→128→256）。
- Prior：$(\mu_{p,t},\ell_{p,t})=\operatorname{Conv}_{prior}(h_t)$；posterior：$(\mu_{q,t},\ell_{q,t})=\operatorname{Conv}_{post}([h_t,e_t])$。logstd 有软下界 $\log .1$ 与软上界 $\log(1+\exp(\cdot))$ 约束，实际 clamp 到 `logstd_min/max` `[CODE]`。
- 训练：$z_t=\mu_{q,t}+\sigma(\ell_{q,t})\odot\epsilon,\ \epsilon\sim\mathcal N(0,I)$；推理：$z_t=\mu_{q,t}$；输出 $f^{out}_t=f_t+\operatorname{output\_proj}(z_t)$（`output_proj` 为 3×3 conv）。
- KL（per-element 高斯，逐通道/位置）：
  $$
  \mathrm{KL}_t=\frac12\sum_c\left(\frac{\sigma_q^2+\mu_q^2-\sigma_p^2-2\mu_p\mu_q}{\sigma_p^2}+2\ell_p-2\ell_q\right)
  $$
  最终用 split $\beta_{dyn},\beta_{rep}$、`free_nats=0`，按 3 帧平均；StageB v13 $\beta_{dyn}=0.225,\beta_{rep}=0.0225$（PathC/StageA 配置按各自 config）。

### 7.3 Grounded radar targets 与预测损失

`_build_radar_bev_targets` (`R4Det.py:1303-1357`) `[CODE]`：
- `occ = (projected_count>0)`；`vel=Doppler/20`；`z` 按可见点 min-max 归一；`rcs=col4/15`；`mask=occ`；
- 空间 cell 取均值；只有命中/有效区域参与连续通道 L1。
- **Forecast**：`occ_pred_head([h_{t-1},z_{t-1}])`（`use_prev_z=True`）预测下一步 occupancy；foreground weighted BCE（`fg_alpha=5`），权重 StageA-Max 1.5 / PathC 1.8 / v13 1.2。
- **Posterior/prior 重建**：4 通道 occ BCE + masked L1（vel 1.8, z 2.6, RCS 1.5, occ .7）；posterior 权重 StageB v13 .9 / StageA 1.85；prior 权重 StageB v13 .35 / PathC .5 / StageA .65；prior 使用 `use_logstd/use_prior_sample/separate_continuous_head`。
- **Prior logstd calibration**（v6+）：$x=\ell_p^{raw}-0.05$，upper-tail hinge $\operatorname{mean}((\max(x,0))^2)$，权重 v13/v6 .04、balance8 v2 .02；注意 v6+ 与 `h_t` 共享图，非 detached（§16）。
- **H1 strict-history**：`strict_prior_rollout(h_{t-1},z_{t-1},1)` 产生 prior 4ch raw；`raw H1` 与 radar 目标 MSE，`feature H1` 用 `output_proj(mu_p)` 对 `output_proj(z_post.detach())` 的 channel-RMS 归一化 MSE；StageA-Max .10/.02；v13 正式 run 未启用（v13 日志 `loss_rssm_strict_history_h1=None`）；v13-h1rel r20f05 正式 18e 已启用 raw .20/feat .05（03:39Z 2 val）。
- **历史 residual consumer**：$s=\operatorname{norm}(\operatorname{Conv}_{3x3}(h_{t-1},z_{t-1}))$，$r=g\odot s$（可选 reliability 乘 evidence）；$g$ 零初始化/有界 tanh；`history_consumer` 在 StageB 配置 `cell_rms`（v13）或 `channel_rms`（v2/PathC），gate .5；输出加到当前 BEV（`rssm_fusion.py:1818-1931`）。
- **Aligned-prior consumer**：prior 证据 $[channel\_rms(readout(\mu_p))\odot reliability, reliability, consistency]$；`consistency_mode='none'` 时为全 1；送入 SGCB context / prior_readout（`rssm_fusion.py:1933-2129`）。
- **SGCB**：对 SGCB 采样上下文预测 bounded $\Delta$、logvar、gate，$box^{ref}=box^{dec}+\text{gate}\odot\Delta$；损失使用正 anchor 物理残差、fixed-sigma regression + detached logvar calibration；详见子文档公式与代码行号（`sgcb_head.py:1221-1328`）。
- **IGDR**：$S$ softmax 支持（T=.01）聚合 2D 实例特征，$R_{norm}$、$rc_{rms}$；$\Delta_{\gamma,\beta}=0.25\tanh(\cdot)$；$RC'_{BEV}=RC_{BEV}+G_{bg}\odot(\Delta_\gamma RC_{BEV}+\Delta_\beta rc)$，$G_{bg}=support\cdot\sigma(gate(S_{norm}))$（`R4Det.py:323-410`）。

---

## 8. Loss Functions and Optimization

### 8.1 损失项与日志键

| 损失 | 公式/含义 | 关键权重（当前/各版本） | 来源 |
|---|---|---|---|
| 3D detection (`loss_cls/loss_bbox/loss_dir/loss_sgcb_*`) | Anchor3DHead + SGCB 正 anchor 回归/分类/方向 + SGCB refiner aux | `use_box3d_supervision=True` 时启用；SGCB 权重见 config | `R4Det.py:3300-3449`、`sgcb_head.py:1221-1328` |
| Depth | KLD + abs + SAM2 + relative（edge/global） | `loss_depth_prob`, `relative_loss_weight=.04`, edge 1.5/global .5 | `GeometryDepth_Net.py` / `R4Det.py` |
| FRPN former/latter | BCE + Dice（range-view/dense proposal） | config 权重 | `BEV_FRPN.py` / `R4Det.py` |
| MRF3Net range-view | range-view foreground mask 损失 | config 权重 | `R4Det.py` |
| 2D RPN/RoI/mask | `loss_rpn_*`, `loss_cls`, `loss_bbox`, `loss_mask` | StageA 也保留（3D box off 但 2D/dense on） | `R4Det.py:3300-3449`；训练日志 |
| RSSM KL | split $\beta_{dyn},\beta_{rep}$ Gaussian KL，`free_nats=0`（StageA/B） | StageA .25/.025；StageB .225/.0225 | `rssm_fusion.py:` KL 函数 |
| forecast / posterior_occ / prior_occ | 雷达 grounded occupancy/4ch 目标 | StageA-Max 1.5 / 1.85 / .65；PathC 1.8/.9/.5；v13 1.2/.9/.35 | `rssm_fusion.py:2429-2690` |
| prior_logstd calib | upper-tail hinge | .02 (v2) / .04 (v6,v13) | `rssm_fusion.py:2695` |
| H1 raw/feature | strict-history prior vs radar target / detached posterior feature | StageA-Max .10/.02；v13-h1rel r20f05 正式 18e .20/.05（2 val，未完成） | `rssm_fusion.py:2535, 2618` |
| SGCB logvar calibration | fixed-sigma regression + detached calibration | v13 logvar[-10,4], reg .1, gate weight 0 | `sgcb_head.py:1221-1328` |
| IGDR | 仅当前帧 2D 实例残差（可选） | v13 on；PathC/v6 off | `R4Det.py:323-410` |

总损失由 `Base3DDetector._parse_losses_fused` 对键名含 `loss` 的项求和；`stat_*` 仅记录不入 loss（`base.py`）`[CODE]`。

### 8.2 优化器/调度/训练超参（按配置解析）

| 项 | official 9418d1 | trunk | v13 |
|---|---|---|---|
| Optimizer | AdamW, lr 2e-4, betas (.95,.99), wd .01 | 同左 | 同左 |
| paramwise | `ifgd_fusion.*` lr_mult .1 | 同左 | 额外 align offset_mask lr_mult 0、deform .1、transition/prior .25、encoder/posterior .5 |
| lr scheduler | CosineAnnealing, `min_lr_ratio=1e-5`, `warmup=None`（配置含 warmup 字段但 `warmup=None`） | 同左 | 同左 |
| grad clip | max_norm 35 (L2) | 同左 | 同左 |
| accumulation | 无（bs4；`samples_per_gpu=4`） | `NaNGuardCumulativeOptimizerHook` cumulative_iters=6, bs2 | 同左 |
| precision / EMA | 配置无 fp16 / EMA；train_vod 未启用 AMP/EMA `[CODE]` | 同左 | 同左 |
| epochs | 18 (`runner.max_epochs`) | 18 | 18 |
| checkpoint/eval | interval 1；evaluation interval 1 | 同左 + custom evaluation pipeline | 同左 |
| seed/deterministic | `--seed 0` 默认、`--deterministic` 由发射脚本传入；`set_random_seed` 关闭 cudnn benchmark | 同左 | 同左 |

**训练数据加载**：official `data.samples_per_gpu=4`、`workers_per_gpu=6`；trunk/v13 `samples_per_gpu=2`、`workers_per_gpu=4`、`RepeatDataset(times=2)`；trunk/v13 有效优化器 batch 为 2×6=12（日志 iter 计数到 ~5706/epoch，optimizer step ~951/epoch）`[CONFIG]/[LOG]`。`NaNGuardCumulativeOptimizerHook` 在正常路径应与累积 hook 等价，但会跳过非有限 loss/grad；本次主 run 日志均无 non-finite `[LOG]`。

---

## 9. Training Pipeline

1. **数据准备**：`TJ4DDataset` 从 pkl 构造 `seq_len` 帧 old→new；历史帧按 `image_idx` 连续性验证，无效帧置零并传 valid mask；同 seed 历史增强；`CustomCollect3D2` 将图像/深度堆成 `[N,...]`。
2. **StageA（预测式预训练）**：3 epochs；3D box supervision off；保留 2D RPN/RoI/mask + depth + FRPN + rangeview + RSSM aux；`evaluation.interval` 设为不评 AP（预训练日志无 val AP）；保存 epoch ckpt。
3. **StageB（检测训练）**：18 epochs；加载 StageA ep3；3D box on；RSSM/consumer/SGCB/IGDR 继续；每 epoch val；日志/checkpoint interval=1。
4. **启动与隔离**：正式训练用 systemd user unit（持久化/`systemd-run --user` 等效），显式 `WorkingDirectory`、配置、workdir、resume ckpt、日志、物理 GPU UUID、`TMPDIR`；`Restart=on-failure`/`RestartSec=30`/`StartLimit*`；启动后核对 active/MainPID/cgroup/receipt/首个有限迭代；`require_snapshot_fresh.sh` 和 `SNAPSHOT_BASE` 防止快照落后（AGENTS 规则 11）`[DOC]`。
5. **训练日志与验收**：`*.log.json`、`runtime_receipts/rank_0_pid_*.json`、`launch*.log` 保留；NaN guard 记录 non-finite；验证时每 epoch 写 `pts_bbox/KITTI/Overall_3D_moderate` 与各类别 AP。当前状态（2026-12-28T03:39Z 原始日志）：
   - `stageB_v6_readout_balance8init_max_v2_seed0_gpu7_20261225`：GPU7 active，val 14，Best 45.9747@13，Peak-3 45.8124（13/9/11），train ep15 iter300；memory 21138 MiB；
   - `stageB_v6_readout_stageAmax_max_v13_seed0_gpu6_20261226`：GPU6 active，val 8，Best 44.6261@8，Peak-3 43.7388（8/7/6），train ep9 iter250；memory 20946 MiB；
   - `stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_seed0_gpu5_20261227`：GPU5 active，val 2（33.7676/34.2357），train ep3 iter1500；17:26:56Z 启动成功（此前 5 次失败 receipt）；memory 21034 MiB；
   - `stageB_v6_readout_stageAmax_max_v6_seed0_gpu5_20261225`：inactive，最后 ep11 iter1300，val 10，Best 45.7281@9；receipt 仍 running（stale）；
   - 500-iter preflight `stageB_v13_h1rel_r20f05_preflight500_20261227` 已于 17:02Z completed exit 0，但非正式 18e。
6. **选模/汇报口径**：Peak-3 Mean 唯一主判据（均值+3 epoch）；Best Val 单点+epoch 作论文数字；ep12–16 mean/median 只作稳定性体检；训练过程不做 `best saved` 早停（除非预注册门）`[DOC]`。

---

## 10. Dataset and Evaluation Protocol

### 10.1 数据集

- **TJ4DRadSet**：直接读取 `/data/TJ4D/TJ4D_infos_{train,val}.pkl` 的 `annos['name']`：train 5706 帧、val 2040 帧。四目标类框数：train `Ped 3257 / Cyc 5212 / Car 11649 / Truck 3963`（合计 24081），另有 `Other` 120（raw 总 24201）；val `Ped 999 / Cyc 2153 / Car 4361 / Truck 1404`（合计 8917），另有 `Other` 164（raw 总 9081）。旧文档中的四目标类数一致，但“总框数”若写 24081 需注明不含 `Other`。`[DATA]`
- **输入/模态**：radar `load_dim=8, use_dim=[0,1,2,3,5]`，图像 480×640，单相机；无 ego pose/时间戳/速度标注（历史文档记录，`[DOC]`）。
- **BEV 网格**：`bev_h_=216, bev_w_=248`，point cloud range `[0,-39.68,-4,69.12,39.68,2]`；radar pillar voxel 0.16m，scatter 2× 网格 `[496,432]` 后 SECOND stride 2 回到等效 0.32m；camera LSS downsample 8 → depth 60×80，72 bins。
- **增强/预处理**：`ImageAug3D2`（resize .4–.5, final 480×640, top/bottom crop, rot ±2.7, flip）、`GlobalRotScaleTransFlipAll`（BEV rot ±0.3925, scale .95–1.05, translation std etc）、`LoadPointsFromFile`、`LoadMyDepthFromFile`、`LoadVLSAMAnnotations`、`CustomCollect3D2`；具体按 config 与 train/eval pipeline 区分 `[CONFIG]`。

### 10.2 评测

- `mmdet3d/core/evaluation/kitti_utils/eval.py:707-711, 806-808` 定义：
  $$
  \text{Overall3D}_{moderate}=\tfrac14\left(Car_{strict}^{0.5}+Truck_{strict}^{0.5}+Ped_{loose}^{0.25}+Cyc_{loose}^{0.25}\right)
  $$
  其中 `strict`/`loose` 阈值见代码（Car/Truck 0.5 strict，Ped/Cyc 0.25 loose；AP40；类别顺序与 `TJ4DDataset.CLASSES` 一致）。`[CODE]`
- 主指标 key：`pts_bbox/KITTI/Overall_3D_moderate`；验证日志逐 epoch 记录类别 AP、3D/BEV/2D 等。
- **无测试集独立评测证据**：当前主表均为 val；test split 未作为最终报告 `[UNKNOWN]/[DOC]`。
- **推理/评测设置**：主验证 bs=1、无 TTA；eval 历史帧有 `_eval_frame_cache` 预特征缓存（batch=1、no_grad、非 CBM）；`simple_test` 的 `deterministic=True` 取 posterior 均值；当前帧不缓存 `[CODE]`。

---

## 11. Experimental Results

> 所有数值由 `paper_materials/experiments.md` 从原始 `*.log.json` 独立复算；不使用 `best saved`/doc 汇总值。主表仅包含完成 val 的 run。

### 11.1 完整 18e 主表（raw log 复算）

| Run（workdir 简写） | init/角色 | 卡位 | 完成 val | Peak-3 Mean（epoch） | Best Val@epoch | ep12–16 mean/median |
|---|---|---|---:|---|---:|---|
| trunk `trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209` | 冷 RSSM，bptt0/free_nats1/fw on | GPU6 | 18 | **45.9742**（13/9/14） | 46.7306@13 | 44.9736 / 45.2397 |
| PathC v5c `stageB_pathC_v5c_seed0_gpu7_20261220` | StageA v5c ep3；SGCB+history/aligned consumer+prior readout；no IGDR | GPU7 | 18 | **48.4050**（12/16/15） | **48.8455@12** | 47.9795 / 48.0467 |
| PathC+IGDR `stageB_pathC_v5c_igdr_seed0_gpu6_20261222` | PathC + IGDR | GPU6 | 18 | 47.7604（15/14/17） | 48.6158@15 | 47.3470 / 47.1324 |

**结论边界**：PathC v5c 是完整 18e run 中最高；PathC+IGDR 的 −0.6446 是跨卡/多段/混杂（13 receipts：7 failed/5 running/1 completed），不是 IGDR 净效应；trunk→PathC 是 bundle 差距（RSSM 版本、初始化、aux、consumer、SGCB 等多项变化），不能归因于单一 RSSM `[LOG]/[INFERENCE]`。

**本次 raw-log 审计补出的其它 run**（不能与上表无条件混比；完整表/协议见 `training_audit.md` §3）：

| Run | val | Peak-3（epoch） | Best@epoch | 备注 |
|---|---:|---|---:|---|
| `future_write_v1_18e_20261129` | 18 | 46.6240（15/14/16） | 46.9088@15 | 历史 officialized 栈；receipt completed |
| `fwv2abd2_24e_seed0_gpu5_20261210` | 24 | 46.6502（17/15/20） | 46.7562@17 | **24e** 协议；receipt failed/1；不可与 18e 排名混比 |
| `horizon_h2_18e_seed0_20261206` | 18 | 46.1169（18/17/9） | 46.4938@18 | receipt failed/1；无 ckpt |
| `dkpdet_seed0_gpu7_18e_20261202` | 18 | 45.0699（15/16/14） | 45.3342@15 | 旧 decodedkp baseline；completed |
| `official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128` | 18 | 45.9064（14/12/11） | 46.0454@14 | completed；ckpt 18 |
| `sgcbv1_repro18e_gpu5_20261116` | 18 | 45.7505（13/15/9） | 45.9422@13 | completed |
| `writeback_concat_3card_seed0_20261113` | 18 | 45.4256（13/14/9） | 46.3681@13 | completed |
| `v2ac_18e_seed0_20261203` | 18 | 45.6915（9/14/15） | 45.7770@9 | completed |
| `n3v4_bnclosure_18e_seed0_20261206` | 18 | 44.4604（18/12/17） | 44.6768@18 | completed |
| `n3v3_fix_18e_seed0_20261204` | 18 | 43.8264（8/9/16） | 44.1631@8 | completed |
| `basq_v1_18e_20261128` | 18 | 45.1836（18/7/15） | 45.3101@18 | completed |

### 11.2 未完成/部分结果（2026-12-28T03:39Z；不得进最终主表）

| Run | val epochs | Best Val@epoch | 当前 top-3（临时） | 状态/配置 |
|---|---:|---:|---|---|
| balance8 Max v2（GPU7） | 14 | 45.9747@13 | 45.8124（13/9/11） | active ep15 iter300；memory 21138 MiB；load StageA balance8；no IGDR；SGCB 旧 snapshot |
| StageA-Max Max v13（GPU6） | 8 | 44.6261@8 | 43.7388（8/7/6） | active ep9 iter250；memory 20946 MiB；IGDR on；history cell_rms/reliability |
| v13-h1rel r20f05（GPU5） | 2 | 34.2357@2 | 34.0016（2/1） | active ep3 iter1500；H1 raw .20/feat .05；centered reliability；正式 18e |
| StageA-Max Max v6（GPU5 stopped） | 10 | 45.7281@9 | 44.2586（9/5/8） | stopped 15:30Z，最后 ep11 iter1300；receipt 仍 running（stale） |
| B1 final（GPU5 slot） | 16 | 47.1486@9 | 45.8460（9/8/16） | log 止于 ep17 iter600；receipt running；history_consumer **off**、aligned on、prior_readout on |
| PathB v5b（GPU6） | 11 | 46.2019@9 | 45.5087（9/8/10） | log 止于 ep12 iter350；history/aligned **均 off**、prior_readout on；partial |
| frozen RSSM PathC（3 GPU） | 3 | 36.0451@2 | 34.3098（2/3/1） | receipt completed；`..._3e.py`，`cumulative_iters=2`；只有 3 val |
| predpretrain StageB n3pkg（GPU6） | 10 | 44.0722@6 | 43.5924（6/9/10） | 旧 predictive 路径；receipt running；partial |
| fwfrzdepth_v1 | 16 | 45.9618@12 | 45.8596（12/16/13） | receipt failed/1；last train ep17 iter650 |
| fwbptt2 | 17 | 46.5717@9 | 45.9225（9/16/15） | receipt running；last train ep18 iter350 |
| emabnfix_n3pkg | 8 | 46.3696@14 | 46.0821（14/12/11） | train 达 ep18 iter5700、receipt completed，但 log 仅 8 val；不可当完整 18e |
| c3_seed0（+c3_ep18resume） | 17+1 | 45.8856@12 | 45.0752（12/15/13）；ep18 resume=44.7189 | 两个 workdir；不能未经验证合并 |

所有上述 run 日志 non-finite=0；partial 轨迹不可用于最终排名。

### 11.3 类别拆解（Best Val，直接用 `pts_bbox/KITTI/*_3D_moderate_{loose,strict}` 复算）

| Run@epoch | Ped (loose) | Cyc (loose) | Car (strict) | Truck (strict) | Overall 3D moderate |
|---|---:|---:|---:|---:|---:|
| trunk@13 | 29.4188 | 55.7056 | 63.8162 | 37.9819 | 46.7306 |
| PathC v5c@12 | 29.2737 | 64.0303 | 64.8570 | 37.2209 | 48.8455 |
| PathC+IGDR@15 | 29.5112 | 61.6937 | 64.7053 | 38.5530 | 48.6158 |
| B1@9 | 32.3002 | 54.3281 | 63.6368 | 38.3293 | 47.1486 |
| PathB v5b@9 | 30.3832 | 57.8390 | 61.6880 | 34.8976 | 46.2019 |
| balance8 Max v2@13 | 28.1139 | 54.2392 | 63.4625 | 38.0831 | 45.9747 |
| StageA-Max Max v6@9 | 31.7042 | 54.7025 | 63.0824 | 33.4232 | 45.7281 |
| StageA-Max Max v13@8 | 28.1418 | 60.2182 | 62.5478 | 27.5966 | 44.6261 |
| v13-h1rel r20f05@2 | 19.3399 | 51.8195 | 45.2246 | 20.5589 | 34.2357 |

> 表中的四类数值均直接取自 `pts_bbox/KITTI/{Pedestrian_3D_moderate_loose,Cyclist_3D_moderate_loose,Car_3D_moderate_strict,Truck_3D_moderate_strict}`；各行四数平均严格等于 Overall。前版 root 类别表曾把列/数值错配（与 raw keys 不符），本次已更正；`§406` 另有 Peak-3 类别差，口径不同。不同 best epoch 的类别不可作因果拆解。

### 11.4 StageA 代理验收（无 AP；`stageA_v5d_balance8_max_h1feat_acceptance_20261225`）

- StageA-Max 3e 完成：342 train rows，无 NaN，peak 20.35 GiB，~2.2 s/iter，`status=completed` `[LOG]`。
- val3/prior/rollout：
  - forecast mean .04198 vs balance8 .04210；forecast IoU .4483 vs .4542；posterior IoU .9389 vs .9328；
  - hist_h clip R² .7612 vs .7499；hist_ok .9892 vs .9951；
  - prior corr(mu_q,mu_p) .8201 vs .8036；dead 0；sample corr .9538 vs .9198；KL p99 1.97 vs 2.14；
  - rollout h1/h2/h3 prior decoder IoU **.4370/.3714/.3195** vs balance8 **.3333/.2351/.1845**；within-window open-loop h1/h2 **.4089/.3604** vs **.3228/.2326**。
- H1 detached-state 探针：encoder/posterior/alignment 梯度 exact 0.0；当前帧图像扰动对 raw H1 中位 delta 0；修正后 38 PASS/1 WARN/0 FAIL。**代理指标，不等价于 StageB AP** `[LOG]/[DOC]`。

### 11.5 独立复算命令与原始日志

- 复算脚本/路径见 [`paper_materials/code_reference.md`](paper_materials/code_reference.md) §6；原始 workdirs 见 §18.2。
- 关键日志：trunk `20261209` workdir；PathC `20261220_070151.log.json`；PathC+IGDR `20261222` workdir；v2/v6/v13/h1rel workdir `*.log.json`；receipts `runtime_receipts/rank_0_pid_*.json`；全量审计见 `training_audit.md`。
- **旧值纠错**：`docs/rssm_stageA_stageB_next_directions_20261222.md`/`§381` 中 PathC Peak-3 `47.5013` 是 ep17 部分值，完整 ep18 后应为 **48.4050**；`§406` 为完成值。旧 StageA-Max FAIL 是 probe 假阳性，修正后 0 FAIL（§16）。

---

## 12. Ablation Studies

### 12.1 已存在的机制/消融证据（按强度）

| 证据 | 设置/来源 | 结果/结论 | 限制 |
|---|---|---|---|
| H1 因果性探针 | StageA-Max ep3；detached-state counterfactual | encoder/posterior/alignment 梯度 exact 0.0；当前图像扰动 raw H1 median delta 0.0；transition/prior/output_proj 有梯度 | 证明 H1 无当前帧泄漏，不证明 AP 收益 `[LOG]/[DOC]` |
| Alignment leak audit | 2026-12-19；旧 `current_and_state` vs strict history | 旧主路径当前帧替换导致 offset/aligned/mu_p 泄漏；strict history swap 0 | 仅旧配置；当前 `state_only` 需最终复跑 `[DOC]` |
| StageA-Max vs balance8 | 3e、val3/prior/rollout/open-loop | rollout h1–h3、open-loop h1/h2 显著高；prior corr 高；无 NaN | 代理指标，非 AP `[LOG]` |
| Consumer branch-off | 500-iter v3/v4 单 batch | history gate active 2%→23%，residual/ref ~9.5%；branch-off ΔL_det 小且符号不稳；aligned branch 主要贡献 | 单 batch/早期版本，非 18e AP `[DOC]` |
| v9–v13 预检 | 500-iter gradient/health/预注册 | forecast 1.8→1.2、prior .5→.35 使总 aux/det 更稳；v10/v12 被拒；v13 继续 | 无 val AP；不能写成性能结论 `[DOC]/[LOG]` |
| SGCB/IGDR 诊断 | PathC+IGDR 终态、v8/v9 repair | prior_readout cls residual 4.38×异常（与 prior 特征 corr .911）；SGCB gate/logvar collapse 修复；IGDR run 混杂 | 负/风险证据；不构成单变量 AP `[DOC]` |
| 历史负结果 | 旧 docs：free_nats 方向、recon consumer、A1/A2 leak 等 | 被证伪/修复，可作 Motivation/Analysis 负结果 | 必须标日期/版本，不能混当前配置 `[DOC]` |
| 现有 partial/非单变量 run（2026-12-28 audit） | B1（16 val，history off/aligned on）、PathB（11 val，history/aligned off）、frozen PathC（3 val）、v2/v13/h1rel 等 | 只能作为谱系/早期信号；B1/PathB 的 consumer 差异还同时改了 KL/init；不能当 18e 消融 | 需 P0/P1 同协议完成/单变量重跑 `[LOG]/[INFERENCE]` |

### 12.2 尚缺的关键消融（论文主表前必须补）

- 同卡同协议 **RSSM vs DGTF**（只换 temporal_fusion）；
- StageA 初始化冷启动 vs balance8 vs StageA-Max；
- history consumer / aligned-prior consumer / prior_readout / SGCB refiner / IGDR 的 18e on/off；
- v13 vs v13-h1rel（H1 与 centered reliability 分开）；
- 多 seed 方差、同类参数量/FLOPs 对照、推理开销。

> 当前不同 run 的差异不能冒充消融：v2 vs v13 同时差 init、forecast/prior 权重、history norm、IGDR/SGCB、卡位等；PathC vs PathC+IGDR 虽配置单变量但运行跨卡/多段失败。

---

## 13. Architecture and Visualization Planning

详见 [`paper_materials/figures_and_tables.md`](paper_materials/figures_and_tables.md)。建议最小图表集合：

| 图表 | 表达内容 | 所需数据/来源 | 当前是否可用 |
|---|---|---|---|
| Fig.1 Overall Architecture | 雷达/相机→PDF/LSS→SRP→CrossModal→RSSM→LACA→SGCB/IGDR→head；区分历史状态/当前帧，标注 `state_only` 与 optional 模块 | 源码/配置（`R4Det.py`, `rssm_fusion.py`, `sgcb_head.py`）；Mermaid/矢量图 | 可用（需绘制，未生成图像） |
| Fig.2 核心模块/消费者图 | prior/posterior 路径、KL/forecast/occ/H1、history/aligned-prior/prior_readout；标 stop-gradient/checkpoint | `mathematical_formulation.md` 代码行号 | 可用（未生成图像） |
| Fig.3 基线 vs 当前架构对比 | DGTF 真实 prev BEV warp vs RSSM 内部 h/z + 概率先验/消费者 | `temporal_r4det_fusion.py` vs `rssm_fusion.py` | 可用（未生成图） |
| Fig.4 训练协议 | StageA（3D box off、2D/dense on、3e）→ StageB（box on、18e）；标 val AP 缺失 | configs/logs | 可用（未生成图） |
| Table 1 Main Results | 完整 18e run：trunk/PathC/PathC+IGDR（B1 16e 附注） | `experiments.md` §2 | 可用（已完成数据） |
| Table 2 StageA/ablation | StageA 初始化和 consumer/SGCB/IGDR；当前多数未完成 18e | `experiments.md` §4/§5; 需补 P0/P1 | 部分可用，完整消融缺 |
| Table 3 StageA proxy | balance8 vs StageA-Max forecast/prior/rollout/open-loop | `stageA_v5d...acceptance_summary.json` | 可用（代理） |
| Table 4 训练健康/开销 | 参数量（已实测）、峰值显存、iter time、推理 latency | §4.3/§6.2；latency 需补测 | 参数/训练时间可用；推理缺 |
| 附录：失败/纠错/复现 | 旧 metric 更正、跨卡/失败 run、命令 | `experiments.md` §7、`code_reference.md` | 可用 |

**绘图注意**：不要生成不存在的实验图/数据；未核实原论文组件归属时，图注写“local officialized implementation”；未测 FLOPs/latency 用 `[UNKNOWN]` 不能编造。

---

## 14. Core Contributions

| 贡献候选 | 现有证据 | 可安全措辞 | 尚缺 |
|---|---|---|---|
| **C1 Motion-Aligned dense RSSM + grounded predictive objectives** | 源码/公式完整；StageA-Max H1 无泄漏探针；rollout/open-loop 代理优于 balance8；StageA 3e 完成 | “We formulate a dense motion-aligned stochastic state-space temporal module with sensor-grounded radar occupancy/Doppler/height/RCS supervision, prior/posterior KL and strict-history H1; probes confirm causal isolation under `state_only`.” | 同卡同协议 RSSM vs DGTF AP；官方基线；多 seed |
| **C2 Strict-history / aligned-prior consumers close the loop** | history/aligned prior consumers + SGCB context/prior_readout；PathC 18e 48.4050；梯度通路 alive | “We introduce strict-history and aligned-prior readouts plus SGCB evidence consumption so latent predictions reach detection.” | 18e consumer on/off 消融；branch-off 最终配置 |
| **C3 Two-stage predictive pretraining (StageA→StageB)** | StageA-Max 3e 完成；代理提升；v13/v2/v6 进行中 | “We propose StageA predictive pretraining and report completed proxy diagnostics; full StageB AP validation is ongoing.” | 完整 StageB 18e 初始化对照；StageA 公平性 |
| **C4 Mechanism/negative analysis (SGCB/IGDR/consumer)** | 梯度/branch-off/alignment leak/SGCB logvar repair/v1 失败 | “We provide systematic failure analysis of latent-state consumption and SGCB/IGDR readout pathologies.” | 作为 Analysis/Appendix；不能替代主方法 AP 证据 |

**建议叙事**：若以方法论文投稿，C1+C2+C3 为主但必须先补 §17 P0；若作为机制/分析论文，把“密集概率状态如何被检测利用/为何失败”作为核心，C4 可为主贡献之一（需明确数据/配置/负结果证据）。

---

## 15. Related Work Clues

> 以下只整理仓库中已有的相关工作报告/线索，作为后续文献检索入口；**未在本任务中逐篇核验外部论文**，撰写 ICML 论文前必须回到原始论文核验引用、年份、venue 与贡献，不能直接照抄外部调研中的编号。

### 15.1 仓库内已有线索（`[DOC]`）

- `docs/R4Det_RSSM_full_report.md`（2026-09-19）记录了 R4Det 基座、DGTF/GRU、RSSM 变体（`BEVRSSMTemporalFusion`、`MotionAlignedRSSMFusion`、deterministic/fixed-noise/learnable-std 变体）、时序消融和失败机制；是历史背景，但代码/结果已过时。
- `docs/agent_reports_20261109/B_external_survey.md`（2026-11-09）对外部 2023–2026 时序检测/WM-for-perception 工作做了全文/代码调研，列出路线：
  - **实例/query 传播**：StreamPETR（arXiv 2303.11926）、Sparse4D v2/v3（2305.14018/2311.11722）、DORT、MOTR/MUTR3D/MOTRv2 等；
  - **radar-camera 时序**：CRT-Fusion（2411.03013）、RCBEVDet/++（2403.16440/2409.04979）、Horizon3D（2606.31096，survey 记录代码仅 README）、Sparse4D-Radar、SGDet3D++、4DR360、Doracamom、K-Radar；R4Det 基座（survey 记录 CVPR26/arXiv 2603.11566）；
  - **WM-for-perception**：ViDAR（2312.17655）、UniWorld、UniPAD、DriveWorld（2405.04390）、MIM4D（2403.08760）、OnlineBEV、LAW-for-E2E；
  - **Dreamer/object-centric WM**：Dreamer 4（2509.24527）、DreamerV3（2301.04104）、SAVi/SAVi++（2111.12594/2212.05049）等，survey 记录其无 3D 检测 AP 下游；
  - **检测框精修**：Deformable DETR（2010.04159）、DINO（2203.03605）等。
  - **survey 的结论线索**：确定性实例状态/证据门控/运动对齐已是成熟范式；object-centric 概率状态接入检测 AP 的空白存在，但“空白≠可行”，需要同容量确定性对照、弱观测分层、机制统计与消融。该文件也明确记录检索未命中/无代码项目（如 QuebeRT/PLT 未定位），不可把未确认条目当论文引用。
- 仓库源码/配置还提供方法族线索：`TemporalDeformableFusion`（DGTF/deformable warp）、`MotionAlignedRSSMFusion`（Dreamer 风格 RSSM/ConvGRU）、`SGCBRefiner`（候选/关键点上下文精修 + bounded residual）、`IGDRModule`（2D 实例支持残差）、`BackwardProjection`（BEVFormer/DFA3D 风格 LACA）。

### 15.2 需补的文献核验（写作前）

1. 原始 R4Det 论文/官方代码的准确题名、venue、模块归属（PDF/DGTF/IGDR 哪些是原论文，哪些是本地 officialized 实现）；
2. Dreamer/ViDAR/DriveWorld 等 WM 方法与我们设置的区别（BEV 密集状态 vs 实例状态；检测 AP 目标；grounded radar 目标）；
3. radar-camera 时序检测（CRT-Fusion/RCBEVDet/Horizon3D/Sparse4D-Radar/SGDet3D++）的对照设置、公开代码与同协议 AP；
4. 相关评测/时序策略（StreamPETR/Sparse4D）与严格因果性/prior 泄漏协议；
5. 综述/引用列表需用文献库或原始论文核验，不能仅凭本文件的线索编号。

---

## 16. Limitations and Potential Reviewer Concerns

### 16.1 Critical（不解决可能影响论文成立）

| 问题 | 证据/风险 | 必须的应对 |
|---|---|---|
| **缺少原始 R4Det 官方基线同卡复现** | `official_9418d1` 的 `load_from` 路径缺失；无官方权重/日志；README 指向简化配置 | 用 official 配置/可获得权重同卡复现并冻结；若无法获得权重，明确称“local officialized baseline”而非官方复现 |
| **缺少 RSSM vs DGTF 单变量 18e** | trunk vs PathC 差 RSSM 版本、bptt/free_nats/future_write、aux、consumer、SGCB、init、卡位；无法归因 RSSM | P0 同卡同协议只替换 temporal；另做有/无 predictive aux 两臂 |
| **跨卡/多段运行混杂** | PathC vs PathC+IGDR 跨 GPU、snapshot/stale；13 receipts=7 failed+5 running+1 completed；v2 vs v13 多变量+跨卡 | 固定物理 GPU 集合/snapshot/协议；cross-card 移附录并标混杂；补失败重跑协议 |
| **关键 run 未完成/无多 seed** | v2 14 val、v13 8 val、h1rel 2 val、v6 10 val stopped；B1/PathB 等 partial；所有 AP 单 seed | 完成 18e；至少 3 seeds；完整曲线+Peak-3 规则；禁止以 partial 作最终结论；raw audit 见 `training_audit.md` |
| **无 consumer/SGCB/IGDR 18e 单变量消融** | 只有 500-iter branch-off/梯度/预检；IGDR 混杂负值 | P1 on/off 18e；若不涨，如实作为 negative analysis，不靠 bundle 宣称 |

### 16.2 Important（明显影响说服力）

| 问题 | 证据/风险 | 应对 |
|---|---|---|
| **StageA 不是完全无监督预训练** | StageA 仍训练 2D RPN/RoI/mask + dense/FPN；3D box off | 论文明确“3D box head off, 2D/dense supervision retained”；补 StageB cold vs StageA init 同协议对照 |
| **prior 因果性需限定 `state_only`** | 旧 `current_and_state` 有当前帧泄漏；当前配置 state_only；H1 探针已证无泄漏 | 论文写清配置；最终 checkpoint 复跑 alignment leak audit；若改配置不可沿用结论 |
| **SGCB/IGDR 负结果与版本差异** | PathC+IGDR 混杂 −0.64；v2 snapshot 使用旧 NLL 公式导致负 `loss_sgcb_nll`，当前代码已改 fixed-sigma+calibration；v13 head 修复但无完整 AP | 按最终 config/version 重算；不跨版本比较 scalar；SGCB/IGDR 作为 optional/analysis，若 AP 不涨则保留负结果 |
| **Peak-3/Best/窗口选择与 cherry-pick 风险** | 论文主判据 Peak-3、Best 单点、ep12–16 稳定性 | 展示完整 val 曲线；主表列 Peak-3+epochs/Best；附录稳定性；预注册规则 |
| **参数/计算量增加** | 实测 official 103.077M → trunk 112.153M → v13 114.430M；无 FLOPs/latency | 报告参数量/FLOPs/延迟/显存；同设备对照；不要只报 AP |
| **StageA 代理指标≠AP** | StageA-Max rollout/open-loop 改善但 StageB AP 未知 | 论文不要把代理写成 AP；等 StageB 完整曲线；报告相关性/失败案例 |

### 16.3 Optional / 写作细节

- 报告推理 `ms/frame`、peak memory、参数量/FLOPs（cache/TTA 设置明确）`[UNKNOWN]`。
- 检查所有 `docs/training_runs_full.md` 旧数字/旧 § 号与代码注释（`BEVRSSMTemporalFusion` docstring、`prior_logstd_calib` detached 注释、SGCB `gate_bias=-4`、R4Det “no baseline RPN”注释、`test_TJ4D.sh` 旧配置、README 旧配置）。
- 报告失败/负结果/配置纠错；避免“稳定提升”措辞（单 seed 均值不能称稳定）。
- 论文/附录明确评测协议（bs1、无 TTA、eval cache、历史帧有效 mask、数据/模型版本/snapshot）；引用相关文献前核验原始论文。

## 17. Missing Evidence and Recommended Experiments

### 17.1 缺失证据清单

| 缺失/未知 | 影响 | 当前状态 | 优先级 |
|---|---|---|---|
| 原始 R4Det 官方配置同卡复现 | 无法量化对论文原始基线的提升 | `load_from` 缺失；无独立日志/权重 | **P0** |
| RSSM vs DGTF 单变量 18e | 方法核心因果 | 无；trunk vs PathC 多变量 | **P0** |
| v13 / balance8 v2 / v13-h1rel 完整 18e | 主表/最终排名 | 运行中（03:39Z：v13 8 val、v2 14 val、h1rel 2 val）；需等完成 | **P0** |
| StageA 初始化对照（cold/balance8/Max） | 证明预测式预训练价值 | 无完整 18e | P1 |
| consumer / prior_readout / SGCB / IGDR 18e on/off | 证明读出贡献/决定是否保留 | 仅 500-iter/梯度/混杂 | P1 |
| v13-h1rel 正式 18e | H1/center reliability 的 AP 效果 | 正式 18e active（GPU5，03:39Z 已有 2 val：33.7676/34.2357）；500-iter preflight 已完成 | P1/P0（观察完整曲线） |
| 多 seed、置信区间 | 统计稳健性 | 全部单 seed | P1 |
| 推理 latency/FLOPs/参数量 | 部署/公平比较 | 参数量已测；FLOPs/latency 缺 | P1 |
| 最终配置 alignment leak audit | 因果性防守 | 旧配置 audit；需当前 state_only 复跑 | P1/P2 |
| StageA 代理→StageB AP 相关性 | 解释 proxy 价值 | 缺完整曲线/多 seed | P2 |
| 官方 R4Det `final_tj4d.pth` 可加载性/评测 | 原论文数字对比 | 未核验 | P2 |
| 2D/dense 在 StageA 的精确贡献 | 预训练公平性 | 未做关闭消融 | P2 |
| v6 停机原因/IGDR 多次 OOM 归因 | 复现性/训练成本 | 部分 docs；停机仅操作上下文 | P2 |
| 多卡 DDP/稳定性 | 扩展性 | 主要单卡；有历史 4 卡 eval 记录 | P2 |
| 训练记录/快照完整性 | 可复现性 | raw audit：695 log/372 run/216 val；旧 source snapshot（n3v4/v5paths/stageA_v5d）当前缺失；部分 run receipt 残留 running | P2 |

**raw-log 审计补充（2026-12-28）**：216 个有 val 的 run 中 73 个 val≥18；历史 run 多为不同协议/初始化/epoch 数（含 24e legacy），不能混入当前 18e 主表；本次已修正 B1/PathB/PathC+IGDR receiver 状态、h1rel active 状态、v2/v13 最新曲线、类别拆解列错配及 `Other` 类框数。

### 17.2 最值得补做的实验

**P0（论文主结论必需）**
1. **官方 R4Det 基线同卡复现**：`official_9418d1` 或冻结的官方配置，使用可用官方/本地权重，目标物理 GPU 上 18e；保存完整配置/snapshot/checkpoint/日志；同时报告参数量/显存/推理延迟。拿不到官方权重时，明确标“local officialized baseline”。
2. **RSSM vs DGTF 单变量臂**：同一 officialized 栈、同一 init、同一卡/协议，只换 `temporal_fusion`；至少两组：a) RSSM 无 predictive aux vs DGTF；b) RSSM + predictive aux（StageA/B 完整）vs 无 aux。否则不能声称 RSSM 的净收益。
3. **完成 v13、balance8 v2 与 v13-h1rel 的 18e**：等待自然完成，不在早期 epoch 提前定论；完成后再按 Peak-3/Best/ep12–16 报告。v6 保留为 partial/停训分析，不补成主表；B1/PathB/frozen 等 partial 不可当完整消融。
4. **冻结主协议**：固定物理 GPU 集合、world/batch/GA、seq_len、BPTT、epoch horizon、lr/scheduler、init lineage、deterministic、allocator、snapshot；跨卡 run 只放附录并显式标混杂。

**P1（核心消融）**
5. **StageA 初始化对照**：同 StageB 配置/卡/协议：冷 RSSM vs balance8 ep3 vs StageA-Max ep3；18e 或完整 val。
6. **Consumer/模块单变量**：固定 init/config，分别 on/off history_consumer、aligned_prior_consumer、prior_readout、SGCB refiner、IGDR；先 500-iter grad/branch-off，再选关键臂做 18e。至少完成 history 与 prior_readout 的 18e on/off。
7. **v13 vs v13-h1rel 正式 18e**：先分别验证 H1 与 center reliability（不要同时混两变量）；观察 prior_mu 梯度份额、prior-posterior margin、val AP。
8. **多 seed**：主方法与最强基线至少 3 seeds；报告 Peak-3 mean±std 和完整曲线；单 seed 只能写 preliminary。

**P2（机制/分析补强）**
9. 最终配置 `state_only` 的 alignment leak audit（current-feat swap、prior invariance）；旧 `current_and_state` audit 作历史对照。
10. SGCB/IGDR 健康度/失败消融（gate/logvar/readout 残差、branch-off、on/off）；若不涨，保留为 negative analysis。
11. StageA 代理→AP 相关性（多 ckpt/epoch rollout/open-loop vs StageB AP）；决定 proxy 是否能进正文。
12. 推理/部署指标：`ms/frame`、peak memory、参数量、FLOPs（bs1/bs2、cache/TTA 明确），与 baseline 同设备比较。

---

## 18. Complete Source Code References

### 18.1 核心源码行号索引

| 文件 | 关键位置/符号 | 内容 |
|---|---|---|
| `mmdet3d/models/detectors/R4Det.py` | `IGDRModule` 323–410；`R4Det.__init__` 469–762；`_build_bev_occupancy` 1277–1301；`_build_radar_bev_targets` 1303–1357；`extract_feat` 1489–2346；`forward_train` 2769–3480；`simple_test` 2484–2766；`simple_test_pts` 3537–3597；dense/2D/3D loss 接线 3300–3449 | 检测器总调度、目标构造、LACA/SGCB/IGDR 调用、损失汇总、train/test |
| `mmdet3d/models/fusion_layers/rssm_fusion.py` | checkpoint autograd 135–484；`ConvGRUCell` 487–536；基类 539–1155；`_ReliabilityGate` 1157–1175；`MotionAlignedRSSMFusion` 1179–2712；`strict_history_residual` 1818–1931；aligned consumers 1933–2129；`_deform_align` 2131–2155；forward 2158–2415；forecast/rollout/H1 2429–2618；posterior/prior/calib 2620–2712；其他变体 3099+ | RSSM 状态转移、对齐、KL、预测/重建、H1、consumer、可靠性、变体类 |
| `mmdet3d/models/fusion_layers/temporal_r4det_fusion.py` | `TemporalDeformableFusion` 9–119；baseline adapter/相关类 | DGTF/GRU 基线实现 |
| `me_rssm/sgcb/sgcb_head.py` | `SGCBRefiner` 83–699；`SGCBAnchor3DHead` 703–1160；SGCB/prior_readout loss 1166–1328 | SGCB 精修、prior_readout、bounded residual、aux loss |
| `mmdet3d/models/necks/BEVCross_modal_attention.py` | `Cross_Modal_Fusion` | 雷达/图像 cross-attention BEV 融合 |
| `mmdet3d/models/img2bev/forward_projection/GeometryDepth_Net.py` | depth/radar-depth GDC 类 | PDF/深度预测与 supervised depth |
| `mmdet3d/models/img2bev/forward_projection/ViewTransformerLSS.py` | LSS transform | depth lift + voxel pool → BEV |
| `mmdet3d/models/img2bev/backward_projection/backward_projection.py` | `BackwardProjection` | LACA 3 cross + 2 self，gradient checkpointing |
| `mmdet3d/models/img2bev/forward_projection/BEV_FRPN.py` | FRPN former/latter | proposal/dense supervision |
| `mmdet3d/datasets/TJ4D_dataset.py` | classes 58–59；sequence validity 335–450 | 数据加载、历史帧有效性、同 seed 增强 |
| `mmdet3d/core/evaluation/kitti_utils/eval.py` | 707–711, 806–808 | Overall moderate 定义、strict/loose 阈值 |
| `mmdet3d/models/detectors/base.py` | `_parse_losses_fused`、`forward_test` | loss 汇总/TTA 分支 |
| `me_rssm/nan_guard.py` | `NaNGuardCumulativeOptimizerHook` | 累积梯度/非有限跳过保护 |
| `tools/train_vod.py` | 参数解析、`custom_imports`、seed、model/dataset runner 构建 | 训练入口；`--seed` 默认 0、`--deterministic`、`set_random_seed` |

### 18.2 配置、工作区与证据路径

- **配置**：`configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py`、`configs/r4det/TJ4D-R4Det_det3d_2x4_12e.py`、`configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_rollout.py`、`...stageB_pathC_v5c_18e.py`、`...v6_readout_stageAmax_max_v6_18e.py`、`...v6_readout_stageAmax_max_v13_fc120_prior035_18e.py`（具体路径和快照见 `code_reference.md` §4）。
- **工作区（原始日志/结果）**：
  - `/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/`
  - `/data/lurui/work_dirs/stageB_pathC_v5c_seed0_gpu7_20261220/`（`20261220_070151.log.json`）
  - `/data/lurui/work_dirs/stageB_pathC_v5c_igdr_seed0_gpu6_20261222/`
  - `/data/lurui/work_dirs/stageB_v6_readout_balance8init_max_v2_seed0_gpu7_20261225/`
  - `/data/lurui/work_dirs/stageB_v6_readout_stageAmax_max_v6_seed0_gpu5_20261225/`
  - `/data/lurui/work_dirs/stageB_v6_readout_stageAmax_max_v13_seed0_gpu6_20261226/`
  - StageA 验收：`/data/lurui/work_dirs/stageA_v5d_balance8_max_h1feat_acceptance_20261225/`（`stageAmax_ep3_acceptance_summary.json`, `REPORT.md`）
  - StageA balance8：`/data/lurui/work_dirs/stageA_v5d_AB_split_balance8_acceptance_20261223/`
- **运行配置快照**：trunk 配置见其 workdir；v2/v13/h1rel 配置见 `/data/lurui/source/.../configs/r4det/` 或对应 workdir 副本；v13 workdir receipt `runtime_receipts/rank_0_pid_1639295.json` 指向 `/data/lurui/source/r4det_stageB_v6_stageAmax_max_v13_20261226/configs/r4det/...`；h1rel workdir receipt `rank_0_pid_3095122.json` 指向 `r4det_stageB_v6_stageAmax_max_v13_h1rel_r20f05_20261227` `[LOG]`。
- **审计文档**：`paper_materials/training_audit.md` 记录 695 个 `*.log.json` 的全量复算、active/partial/历史 run、StageA 验收、receipt/checkpoint/源码快照与数据 pkl 核对；`paper_materials/experiments.md` 保留逐 epoch 曲线与纠错。
- **文档证据**：`docs/training_runs_full.md`（§309/§368/§381/§384/§391/§399–§413）、`docs/todo.md`、`docs/rssm_predictive_pretrain_spec.md`、`docs/rssm_pretrain_arm_spec.md`、`docs/rssm_v1_audit_and_revival_20261211.md`、`docs/rssm_stageA_stageB_next_directions_20261222.md`、`docs/stageB_v1_v4_readout_discussion_20261219.md`、`docs/evidence/balance8_handoff_20261224.md`、`docs/evidence/pathC_igdr_diagnosis_20261226/REPORT.md`、`docs/evidence/alignment_leak_audit_20261219/`、`docs/R4Det_RSSM_full_report.md`、`docs/agent_reports_20261109/B_external_survey.md`。

### 18.3 当前工作区状态（只读审计，2026-12-28）

- 本次材料只新增/更新 `PAPER_MATERIALS.md`、`paper_materials/*`；未修改源码/配置/日志/结果。
- 当前 `HEAD=42b33409b3c5116243344f16ccba0ffe59a18eac`；tracked 工作区 clean；仅 untracked 论文材料与其它会话留下的 `docs/evidence/cleanup_manifest_20261227_*`（未触碰）。此前记录的 `M mmdet3d/models/fusion_layers/rssm_fusion.py` 已不存在。
- 当前工作区与 run snapshot 的差异见 `training_audit.md` §5：h1rel snapshot 与当前核心文件相同；v13 snapshot 缺 `_parse_reliability_range_cfg`；v2/v6 snapshot 与当前 code 有差异（v2 旧 SGCB NLL 公式）；旧 `r4det_n3v4_20261206`/`r4det_stageB_v5paths_20261220`/`r4det_stageA_v5d_balance8_max_20261224` 目录当前缺失。
- 本次只读核查：参数规模于 2026-12-27T16:58Z 由 CPU `build_model` 统计；2026-12-28T03:29–03:45Z 扫描 695 个日志、418 个 log 目录、372 个 run、216 个带 val run、73 个 val≥18、138 个 ckpt、324 个 receipt 目录；直接核对 3 个 active run、6 个关键配置、StageA 验收 JSON、数据 pkl（含 `Other` 类）与源码快照；未运行任何训练/测试/写操作。

---

## 19. Terminology and Notation Dictionary

| 术语/符号 | 定义/代码位置 | 备注 |
|---|---|---|
| DGTF | Deformable Gated Temporal Fusion；`TemporalDeformableFusion` (`temporal_r4det_fusion.py:9-119`) | 原始基线时序融合，当前 trunk/RSSM 前身 |
| MotionAlignedRSSMFusion | 当前 RSSM 时间融合 (`rssm_fusion.py:1179`) | StageA/B；trunk 也使用但冷启动/无 aux |
| $h_t$ | 128-ch 确定性 BEV 状态，$B×128×216×248$ | `hidden_dim=128`；ConvGRU 传播 |
| $z_t$ | 256-ch 随机 BEV 状态，$B×256×216×248$ | 训练采样、推理均值；`latent_dim=256` |
| `state_only` | alignment offset/mask 只读历史 $(h_{t-1},z_{t-1})$，不读当前 $f_t$ | 当前 StageA/B 因果边界；旧 `current_and_state` 有泄漏 |
| `align_offset_mode` | `only_history`/`state_only`/`current_and_state` 等配置项 | 当前配置 `state_only`（见 `rssm_fusion.py:2145-2149`） |
| BPTT2 | `seq_len=3, rssm_bptt_steps=2` 的 teacher-forced 3 帧窗 | 非 open-loop rollout；历史帧状态 checkpoint |
| `free_nats` | KL per-element 下界；StageA/B 为 0；trunk 为 1.0 | 当前 predictive stage 不用 free nats |
| forecast_occ | 从 $(h_{t-1},z_{t-1})$ 预测下一帧 radar occupancy | `rssm_fusion.py:2429`；fg_alpha=5 |
| posterior_occ / prior_occ | 4 通道 radar 目标重建（occ/vel/z/RCS） | `rssm_fusion.py:2620/2656` |
| prior_logstd_calib | 上尾 hinge 校准项（v6+）；与 $h_t$ 共享图 | `rssm_fusion.py:2695`；非 detached |
| H1 | strict-history 1-step prior raw+feature 监督 | `rssm_fusion.py:2535`；StageA-Max .10/.02 |
| history_consumer | 只读 pre-current $(h,z)$ 的 residual 分支 | `rssm_fusion.py:1818-1931` |
| aligned_prior_consumer | 从 prior 分布生成 SGCB evidence 的读出 | `rssm_fusion.py:2094`；`consistency_mode=none` |
| prior_readout | SGCB head 中 prior evidence → cls/bbox residual | `sgcb_head.py:726-790, 1033-1130`；cap 1.0/.25 |
| SGCB | State-Guided Contextual Box refinement | `me_rssm/sgcb/`；`decoded_4corners_4mids` |
| LACA | `BackwardProjection` localization-aware backward projection | `backward_projection.py`；3 cross+2 self |
| IGDR | Instance-Guided Dynamic Refinement | `R4Det.py:323-410`；v13 on |
| PDF | 几何深度/LSS/radar-depth GDC 等前投影组件 | README 术语；代码分布见 §6/architecture |
| AP40 | KITTI 40-point interpolated AP | `eval.py` |
| Overall3D moderate | 四类加权公式（§10） | 主指标 `pts_bbox/KITTI/Overall_3D_moderate` |
| Peak-3 Mean | 全部 val epoch top-3 等权均值，同值取 epoch 靠后 | 论文主判据；必须列三个 epoch |
| Best Val | 最大单点 val + epoch | 论文数字；不作排名唯一依据 |
| ep12–16 | 第 12–16 epoch 窗口 mean/median | 仅稳定性体检，不参与排名 |
| `_eval_frame_cache` | eval B=1/no_grad 历史帧特征预缓存 | 当前帧不缓存；推理协议需注明 |
| `NaNGuardCumulativeOptimizerHook` | 累积梯度 + 非有限 loss/grad 跳过 | `me_rssm/nan_guard.py`；正常路径等价 cumulative hook |
| `pretrained_tj4d.pth` | 预训练权重（backbone/neck/depth/radar + GRU temporal 部分） | RSSM 结构不匹配 → 随机初始化 `[DOC]` |
| StageA / StageB | 预测式预训练（3D box off）/ 检测微调（box on） | 3e / 18e；StageA 保留 2D/dense 监督 |
| B1 / PathB / frozen PathC | StageB 历史对照臂 | B1：16 val，history off/aligned on；PathB：11 val，history/aligned off；frozen：3 val；均不能替代 18e 单变量消融 |
| v13-h1rel r20f05 | v13 + H1 raw .20/feat .05 + centered reliability（ln .9, T .25） | GPU5 active 18e，03:39Z 2 val；不是 preflight（preflight 为单独 500-iter 目录） |
| runtime receipt | `runtime_receipts/rank_0_pid_*.json` | `running` 可能是 stale；需与 systemd/最后 train 行核对 |

---

### 附：本次交付与验证摘要

- **新增/更新文档**：`PAPER_MATERIALS.md`（本文件，19 节）、`paper_materials/architecture.md`、`mathematical_formulation.md`、`experiments.md`、`training_audit.md`、`code_reference.md`、`figures_and_tables.md`、`paper_materials/PAPER_MATERIALS.md`（短入口）。
- **只读验证**：19 节标题/子文档链接/关键源码路径校验；参数规模 CPU 构建统计；2026-12-28 raw log audit（695 log.json / 418 dirs / 372 run / 216 val / 73 ≥18 val）；active 3 run 与 systemd/receipt 核对；数据 pkl 直接计数；源码 snapshot `cmp`；`git status` 确认未触碰既有修改。
- **未完成（不是本只读任务产物）**：§17 P0 正式训练/评测（官方基线、RSSM-vs-DGTF 单变量、v13/v2/h1rel 完整 18e、多 seed等）。
