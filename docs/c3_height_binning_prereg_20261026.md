# C3 高度保维（height binning）预注册 — 2026-10-26

> 状态：**已实现 + CPU 单测通过**（§5 全部代码项完成；100-iter smoke 待 GPU5/6/7 释放后做）。
> 前置裁决：A6a（类别条件 IoU，Cyc=0）在 ep12–16 判 **H3**（Cyc 权重已为 0 仍 `−5.32`），
> 见 `docs/nearmiss_geometry_arm6_prereg_20261026.md` 的裁决段。A 簇（损失层调权）就此降级，
> 按 `docs/geometry_improvement_plan_20261025.md` 的 C 簇顺序进入 C3。

## 1. 由来与关键发现

A 簇两臂的净效应是「Car 近失带转 TP 是真的，代价由 Cyclist 付」，且 Cyc 的损失
没能被类别权重切开（A6a 判 H3）。所以下一步不再在损失层找可用平台，回到几何侧。

**定位 C3 时发现一个必须先纠正的前提**：计划原文写的「lifting 后高度取均值丢弃了垂直
结构」，在现役配置下**均值其实是空操作**——

- `mmdet3d/models/detectors/R4Det.py:1202` 的 `img_bev_feats.mean(-1)` 作用在
  `[B, 256, 216, 248, Z]` 的 `Z` 轴上；
- `Z` 由 `grid_config.zbound=[-4, 2, 6.0]` 与 `voxel_size=[0.32, 0.32, 6.00]` 决定，
  即 `Z = (2 − (−4)) / 6.0 = 1`（`configs/r4det/..._head.py` 继承链最终在
  `TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py:19-23`）；
- `ViewTransformerLSS.voxel_pooling`（`mmdet3d/models/img2bev/forward_projection/ViewTransformerLSS.py:91-96`）
  在 splat 阶段就已经把 z 压成 1 bin（`bev_pool` 是累加，不是平均），
  注释掉的 `final2 = bev_pool(..., nx[2]*self.num_in_height, ...)` 说明作者想过这条路。

⇒ **C3 不是「把 mean 换成 bin」，而是要先让 splat 侧真的产生 Z>1，再把 Z 折进通道。**
这是本次预注册与计划原文的唯一实质偏离，且它是**实现前提**，不是判据变更。

## 2. 唯一变量

| | 基线 | C3 臂 |
|---|---|---|
| `voxel_size[2]` | `6.00` | `2.00`（⇒ `Z = 3`，每 bin 2 m，覆盖 z∈[−4,2]） |
| 高度处理 | `mean(-1)`（Z=1 时为空操作） | `fold_height(..., 'channel')`：Z 折进通道，`256×3 = 768` |
| 其余 | 不变 | 不变 |

除上表两项外不引入任何新超参、不改学习率/调度/数据。若实现时发现下游通道适配必须
改动 fusion/head 的输入通道数，那是同一变量的必要连带（不单独记为新变量），但必须在
smoke 记录里写清。

### 2.1 实现落地事实（2026-10-26 实测）

- 开关：`R4Det(height_fold='mean'|'channel')`，默认 `'mean'`，**现役所有臂逐位不变**
  （`mmdet3d/models/detectors/R4Det.py:404-405, 486-490`，调用点
  `R4Det.py:1208` 原 `mean(-1)` 处；实现 `mmdet3d/models/utils/height_fold.py`）。
  `'channel'` 采用 bin-major 布局 `z*C + c`，与 `voxel_pooling` 返回的
  `[B,C,X,Y,Z]` 轴序一致，不做跨 bin 混合。
- 臂 config：`configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_c3height_20261026.py`。
  解析结果：`height_fold=channel`；`zbound=[-4,2,2.0]`（`grid_config` /
  `img_view_transformer.grid_config` / `depth_net.grid_config` 三处同步 ⇒ Z=3）；
  `RCFusion` = `ConcatConvFusion(img=768, rad=384, out=256)`。
- **splat 侧 Z 已实测**（直接构造 `ViewTransformerLSS` 读 `nx`/`dx`，不看配置推断）：
  基线 `nx=[216, 248, 1]`、`dx=[0.32, 0.32, 6.0]`；C3 臂 `nx=[216, 248, 3]`、
  `dx=[0.32, 0.32, 2.0]`，x/y 不变 ⇒ Z=3 真的发生，不会退化成 `mean` 的等价空操作。
- 形状隔离已核对：`pts_voxel_layer.voxel_size` 仍为 `[0.16, 0.16, 6.0]`，
  anchor `sizes` 六组与基线完全一致（点云/雷达分支不动）。`aux_feats_image` 在
  仓库内无消费者，`use_sa_radarnet` 的 `adaptive_collapse_conv` 不走 LSS 路径，
  因此唯一变形的张量是图像 BEV（`[B,256,X,Y,3] → [B,768,X,Y]`）与融合输入宽度。
- **融合层不构成初始化混淆**：`pretrained_tj4d.pth` 里的是旧实现
  `cross_attention.reduce_mixBEV.*`，现役 `ConcatConvFusion` 的
  `cross_attention.fusion_conv.{conv,bn}.*` 在基线 A6a 的加载报告里明确列于
  `missing keys`（run log 第 1832 行）。即**两臂的融合卷积都是随机初始化**，
  扩宽输入不额外丢失预训练权重；同理 `img_view_transformer` / `depth_net`
  在 checkpoint 中命中 0 个键，图像分支两臂同样从零训练。故不派生新 checkpoint，
  `load_from` 保持原样。

## 3. 判据（看结果前冻结）

- **主端点（双口径）**：`pts_bbox/KITTI/Overall_3D_moderate` 对 N3 BPTT0 postfix 基线
  ep12–16（n=5）与 ep12–18（n=7）**均 ≥ +1.0 且同号**。异号或未过 1.0 ⇒ 判负。
- **机制端点（C3 的存在理由，必须先于 AP 看）**：高度分量。
  - Cyclist 3D moderate 的 `|Δh|`（A6a/Arm1 审计口径）应从 **0.30 m 档下降**；
  - Car 高度误差不应变差；
  - Ped 的 height 误差同样纳入观察。
- **保护类**：Ped/Cyc 的 Overall 贡献 `|Δ| ≤ 1.0`；Cyc 至少不再像 A 簇那样被吃掉。
- **预算门**：训练 s/iter 增幅 ≤ 25%（基线 1.0 s/iter），单卡显存 ≤ 20 GB；
  超预算 ⇒ 先降 bin 数到 2 或退回 C4（learnable gate），并在台账写明。
- **止损**：ep12 前只在崩溃时停；ep12–18 内亏 > 2.0 允许提前停。

## 4. 失败条件的机制读法（负结果也要有归因）

| 结果 | 读法 |
|---|---|
| 高度误差降、AP 不动 | 高度信息确实被取用，但检测头不依赖它 ⇒ 转 C2（radar depth）或 D1（Truck 尺寸） |
| 高度误差不动 | splat 稀疏导致多数 BEV cell 只有 1 个高度 bin 有值，折叠后等于复制 ⇒ 需先看 z 方向占用率 |
| Cyc 继续掉 | 通道数 ×3 抬高了共享特征的竞争，与 A 簇同源 ⇒ 记「容量竞争」而非「高度无信息」 |
| 显存/速度超预算 | 结构有效但不可持续 ⇒ 退回 C4（可学习加权均值），并记录两者差值 |

## 5. 实现清单

1. ~~`mmdet3d/models/detectors/R4Det.py:1202` —— `mean(-1)` 改为可选的高度折叠；
   需要一个 config 开关（例如 `height_fold='mean' | 'channel'`），默认 `mean` 保证
   现役行为逐位不变。~~ **已完成**：`fold_height(feats, mode)` 落在
   `mmdet3d/models/utils/height_fold.py`，`R4Det.__init__` 新增 `height_fold='mean'`
   并对非法值报 `ValueError`，调用点 `R4Det.py:1208`。
2. ~~折叠后通道数变化的下游适配点~~ **已完成 / 已排除**：唯一消费方是
   `cross_attention`（`ConcatConvFusion`），臂内通过 `RCFusion.img_channels=768`
   适配；`aux_feats_image` 无消费者、voxel-painting 分支不在 LSS 路径，
   点云/雷达/anchor 形状均不变（详见 §2.1）。
3. ~~新臂 config~~ **已完成**：
   `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_c3height_20261026.py`
   （只改 `zbound` 第三项、`height_fold`、`RCFusion.img_channels`；
   继承 N3 BPTT0 postfix 同源 commit `b403963`）。
4. ~~单测（CPU）~~ **已完成**：`tests/test_height_fold.py` 5 条全过——
   `Z=1` 时 `channel` 与 `mean` 数值等价、bin-major 布局 `z*C+c` 无跨 bin 混合、
   每个 bin 的梯度独立保留、非法 mode 报错、`R4Det` 默认值为 `'mean'`。
   另 `tests/test_a6a_monitor.py` 5 条覆盖夜间监控（与本臂无关，但同一批验证）。
5. 100-iter smoke：**待 GPU5/6/7 空闲**。要求：loss 有限、`loss_bbox3d` /
   `loss_iou` 量级与基线同期一致、grad_norm < 50、s/iter 与显存进台账。

## 6. 与 A 簇的关系

A 簇结论不变：损失层的旋转 IoU 项在 Car 上有效、在 Cyc 上造成净损失，且与类别权重无关。
本臂**不再叠加任何 IoU 损失改动**；若 C3 有效，A 胜者与 C3 的组合属于 I 簇（计划 §I2），
必须等 C3 双口径定号后再排。

## 7. 记录要求

成功的臂按项目统一口径记：区间均值（ep12–16 n=5、ep12–18 n=7）、全轮峰值（值+epoch）、
best saved 单列、逐 epoch 曲线、逐类拆解、高度分量诊断、s/iter 与显存。

## 8. 正式 24e run 的启动与值守（2026-10-26 冻结）

- **work_dir**：`/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_c3height24e_seed0_20261026`
  （与 smoke 的 work_dir 分开，避免 watchdog 把 smoke 当成正式 run）。
- **启动**：`me_rssm/sanity/launch_c3height_24e.sh`（内部走
  `tools/dist_train_runtime.sh <cfg> 3 --detect-anomaly off --deterministic`，DDP3 on GPU5/6/7）。
  三条硬拒绝：进程已在跑、GPU5/6/7 仍占 >2 GB、work_dir 已有 checkpoint 但未给 `--resume-from`。
- **前置 smoke**：`me_rssm/sanity/c3height_smoke_100iter.py`（100 iter，无 val）。smoke 未过
  §3 预算门则不启动正式 run，并记录原因。
- **值守/续训**：系统 cron 每 10 min 跑 `me_rssm/sanity/watch_c3_run.sh`：
  存活 → `c3height_watch.py` 追加状态行（epoch/iter/loss/eta + s/iter、显存、grad 三项预算门）；
  进程消失且未到 ep24 → 立刻用 `--resume-from latest.pth` 续训（保 optimizer 与 epoch 计数，
  不是 load_from 重开），连续 4 次失败后停止重启并写 `GAVE UP`，留给人工判断。
  日志：`night_watch_20261026.md`（台账）、`watch_cron.log`、`watch_restart.log`。
- **记录口径不变**：结算仍按 ep12–16（n=5）+ ep12–18（n=7）双口径 + 全轮峰值（值+epoch）+
  best saved 单列；提前停止只能是机制/预算原因，且必须写清停在哪个 epoch、为什么。

### 5.5 100-iter smoke 结果（2026-10-26 17:59–18:02Z，DDP3 GPU5/6/7）

work_dir `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_c3height_smoke100_20261026`；
三 rank receipt 均 `completed / exit 0 / anomaly off`；无 Traceback / OOM / NaN。

| 读点 | C3 smoke | 基线同期（Epoch[1] 同 iter） | 判 |
|---|---|---|---|
| s/iter（steady，iter100） | `1.089` | `0.975`（基线长 run steady ≈1.0） | **+9%，≤ +25% PASS** |
| 单卡显存 | `10 383 MB` | `10 044 MB` | **PASS（≤20 GB，+3.4%）** |
| grad_norm | `16.5` | `14.8` | **PASS（<50）** |
| loss_iou | `0.241` | `0.157` | 同量级（init 尺度，+54% 绝对差 0.084） |
| loss_bbox | `1.271` | `1.327` | 一致（−4%） |
| loss_cls | `1.006` | `0.921` | 一致（+9%） |

一处需要如实记下的差异：smoke 的 cosine-100iter 调度下 iter100 `loss_rssm_kl=1.13` 而基线
同期 `0.00`；但正式 run 的 iter50 已复现基线形态（`loss_rssm_kl=0.0000`、
`stat_kl_raw_mean=9.54`、`clamped_ratio` 高），说明这是 smoke 调度/数据顺序造成的
iteration 级差异，不是 C3 的系统性偏移。仍列为 ep1–3 的观察项。

### 5.6 正式 run 启动事实（2026-10-26 18:04Z）

- 启动：`me_rssm/sanity/launch_c3height_24e.sh`（无 `--resume-from`，全新 work_dir）。
- `TJ4D-..._c3height_20261026.py` 经 runtime 入口进入，三 rank receipt
  `status=running / anomaly=off`；`LAUNCHED` 标记已写入，watchdog 从 18:10Z 起每 10 min 接管。
- 首 50 iter：`time 1.44 s`（含 data warmup）、`memory 10 388 MB`、
  `loss_rssm_kl 0.0000 / stat_kl_raw_mean 9.54`，与基线早期同形。

### 5.7 早期 val 读数（只记录，不裁决；判据仍在 ep12–16/ep12–18）

| ep | 基线 | C3 | Δ | Car b/a | Ped b/a | Cyc b/a | Truck b/a |
|---|---|---|---|---|---|---|---|
| 1 | 20.246 | 23.919 | +3.672 | 29.0/43.0 | 16.3/17.8 | 25.5/21.5 | 10.2/13.4 |
| 2 | 31.559 | 33.052 | +1.493 | 46.6/50.4 | 23.0/25.4 | 34.2/35.6 | 22.5/20.8 |
| 3 | 34.543 | 33.234 | -1.309 | 53.3/52.3 | 24.4/27.7 | 42.1/35.5 | 18.3/17.5 |

读法（写死在此，避免事后找解释）：
- ep1 是初始化最敏感的点，**不能当作高度结构有效的证据**：两臂融合卷积都是随机初始化，
  C3 的 fan-in 1152 vs 640 会改变早期特征统计（两臂同 seed 同数据序，增强次序一致）；
  ep1 `Car +14.0` 主要反映初始化差异。
- ep1→ep3 的 Δ 依次 `+3.67 / +1.49 / −1.31`，**没有单调优势**，ep3 转负几乎全部来自
  `Cyc 35.5 vs 42.1`。这与 A 簇「Car 涨 / Cyc 掉」的签名同向，进入 ep12+ 时必须看 Cyc 是否复现。
- 判据不因早期为正而放宽：仍要 ep12–16（n=5）与 ep12–18（n=7）双口径均 ≥ +1.0。
