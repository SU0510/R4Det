# MyFusion ↔ R4Det official_parity 对齐清单

日期：2026-11-08
对照双方：

- **ours**：R4Det `official_parity`（`r4det_officialized_bundle_20261104`，N3/18e/BPTT0 + RSSM）
- **theirs**：MyFusion `tj4d/joint/_records/01_depth8_baselines`（`E1onA1_S5_p1ep12_depth8`，4 seed）

已确认**不需要对齐**的部分（2026-11-07 核实）：

- 数据：`/home/yanzexin/MyFusion/data/TJ4D` → `readlink` 得 `/data/TJ4D`，两边同一份文件
  （val `8c27e699…`，train `0eb60b28…`，逐字节相同）。
- 评估器：`kitti_utils/eval.py` 逐行 diff 仅 IoU 后端与类名查表大小写两处；难度定义一致
  （`CLASS_NAMES = ['car','pedestrian','cyclist','truck']`，`range_gt=√(x²+y²+z²)`，0–50 easy / 50–70 moderate）。
- IoU 后端等价性：已实测确认。
- ⚠️ 注意：SGDet3D 官方仓库那版 eval.py 用 `z` 前向距离 0–25/25–50，直接搬会导致口径不一致。

---

## A. 训练协议（必须统一）

- [ ] **A1. 初始化权重**
  - ours：官方 `pretrained_tj4d.pth`（含 LACA/backward_projection 97 个权重键）
  - theirs：`tj4d/pretrain_radc_depth8_ep18/epoch_12_pillar_age.pth`（joint 预训练 **ep12**，含 RADC/EGSI 权重）
  - 需二选一并写进报告：
    1. 都从官方 `pretrained_tj4d.pth` 起（新模块随机初始化，严格对照但对方 RADC/EGSI 会吃亏）；
    2. 都从联合预训练起（需为本侧补等价热启动）。
- [ ] **A2. 有效 batch**
  - ours：3 GPU × bs2 × GA2 = **12**（1902 iter/epoch）
  - theirs：4 GPU × bs2 = **8**，无梯度累积（1427 iter/epoch）
  - 统一到 12（对方改 bs2×GA… 或 bs3×4）。
- [ ] **A3. warmup**
  - ours：无（`warmup=None`）
  - theirs：`linear`，500 iters，`warmup_ratio=0.01`
  - 统一；建议两边都关，或都开同一配置。
- [ ] **A4. `optimizer.paramwise_cfg`**
  - ours：`ifgd_fusion.conv_gamma/conv_beta/ebev_bn` lr×0.1
  - theirs：无
  - 建议两边都去掉。
- [ ] **A5. `data.workers_per_gpu`**
  - ours：2；theirs：4
  - 固定同一个值（不改数值，但会改变数据投喂顺序）。
- [ ] **A6. determinism 与 seed**
  - 两边都开 `--deterministic`，seed 一一对应。

已一致、不需要动：`lr=2e-4`、AdamW betas (0.95, 0.99)、wd 0.01、18e cosine、`min_lr_ratio=1e-5`、grad clip 35。

## B. 监督权重（四个，直接影响收敛）

- [ ] **B1. `depth_net.foreground_loss_alpha`**：ours 5.0 / theirs 0.0
- [ ] **B2. `depth_net.loss_sam2_weight`**：ours 0.02 / theirs 无（0）
- [ ] **B3. `depth_net.relative_loss_weight`**：ours 0.04 / theirs 无（0）
- [ ] **B4. `loss_bev_seg`**：ours 0.1 / theirs 无（0）

已一致：`depth_net.loss_prob_weight 0.1`、`loss_abs_weight 0.01`、`loss_range_seg 0.1`、
`proposal_layer.loss_weight 0.1`、`rangeview_foreground.loss_box/loss_seg 0.1`、
head `loss_cls 1.0 / loss_bbox 2.0`。

## C. 结构裁剪（可选，减少一个变量）

- [ ] **C1. 我方 2D 分支**：`img_rpn_head` + `img_roi_head` + `FCNMaskHead`
  - 事实：2D 分支输出只有在 `igdr_fusion is not None`（即 `use_igdr=True`）时才被 3D 头消费；
    且 `freeze_images=True` 会冻结 image backbone 与 neck。因此 IGDR 关闭时这部分的 loss
    只训练 2D 头本身，对 3D AP 贡献接近零。
  - 建议：我方关掉 2D 分支，而不是要求对方新增。
  - ⚠️ `use_msk2d_supervision` 必须保留：`use_sa_radarnet`（SRP）/ EGSI 依赖 range-view logit，
    关掉会直接 `RuntimeError`。

## D. 已对齐，不动

infos pkl、难度定义、IoU 后端、8 anchor（4 尺寸 × 2 朝向，sizes/ranges 逐值相同）、
NMS 全参数（`nms_pre 1000`、`max_num 300`、`score_thr 0.0`、`nms_thr 0.5`）、
`loss_cls 1.0 / loss_bbox 2.0`、MRF3Net、FRPN、`Cross_Modal_Fusion`、LSS、`freeze_images=True`、
图像 480×640、bda/ida 增广、类别顺序、`use_props/box3d/depth/msk2d` 四个监督开关。

## E. 不允许对齐（这是各自的变量）

- 时序模块：RSSM `MotionAlignedRSSMFusion` ↔ `TemporalIntervalConditionedGate`
- 时序输入构造：连续 3 帧 `seq_len=3` ↔ `DopplerCompensatedHistory` + `frame_interval` lookup
- 雷达-图像关联：SRP（`use_sa_radarnet=True`）↔ EGSI（`painting_mode='egsi_s5'`、`extra_point_channels=1`）
- 雷达深度：GDC（`depth_net.use_radar_depth=True`）↔ RADC（`use_radc`、evidence pooling、variance cap 25）

---

## 附：超参数出处

`lr=2e-4 / 18e cosine / 无 warmup / clip 35 / 损失权重 / 8 anchor / NMS` 全部来自官方
`SU0510/R4Det@9418d11949f41e802b583d99e69c825387082094` 的
`configs/r4det/TJ4D-R4Det_det3d_2x4_12e.py`（文件名写 12e，实际 `max_epochs=18`）。
该文件与 `r4det_officialized_bundle_20261104` 里的 `..._official_9418d1.py` 逐字节相同（diff 0 行）。

官方 9418d1 默认 **LACA（`use_backward_projection=True`）与 IGDR（`use_igdr=True`）都是开启的**；
我方 parity 把两者都关了，仅 SGCB 那次把 LACA 重新打开。

我方 parity 相对 9418d1 的实质改动（只有这些）：

| 项 | 9418d1 | 我方 parity |
|---|---|---|
| `temporal_fusion` | `TemporalDeformableFusion` | `MotionAlignedRSSMFusion`（seq_len 3 / BPTT0） |
| `use_backward_projection` | True | False |
| `use_igdr` | True（默认） | False |
| `pts_voxel_encoder.in_channels` | 5 | 6 |
| `data.samples_per_gpu` | 4 | 2 |
| `optimizer_config` | 纯 clip | 加 `GradientCumulativeOptimizerHook(2)` |
| `workers_per_gpu` | 6 | 2 |
| `checkpoint_config.interval` | 1 | 2 |

## 执行顺序建议

1. 先定 A1（初始化权重）与 A2（有效 batch）；
2. 统一 A3–A6；
3. B1–B4 一次改完；
4. 最后决定 C1；
5. 每步跑一个短臂确认无 NaN / 无掉点，再把曲线并到同一张表比较。
