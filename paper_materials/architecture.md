# R4Det + RSSM 架构与数据流参考

> 生成快照：2026-12-28T03:46Z（UTC+8 2026-12-28 11:46；raw 训练文件审计 03:29–03:45Z）。主仓分支 `codex/q-quality-screen`，HEAD `42b33409b3c5116243344f16ccba0ffe59a18eac`。训练日志/配置/receipt/源码快照核对见 [`training_audit.md`](training_audit.md)。
> 本文是 `PAPER_MATERIALS.md` 的架构子文档；所有实现结论以主仓代码与 resolved config 为准。
> 证据标签：`[CODE]` 当前工作区源码；`[CONFIG]` `mmcv.Config.fromfile` 解析结果或快照配置副本；`[LOG]` 原始训练日志；`[DOC]` 文档/README；`[INFERENCE]` 推导；`[UNKNOWN]` 未验证。

## 0. 四个不能混用的“基线/当前”对象

| 名称 | 配置与实现 | 关键构成 | 证据 |
|---|---|---|---|
| **论文原始 R4Det 全量配置** | `configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py` | ResNet50+FPN、LSS、`GeometryDepth_Net`（radar depth GDC）、SRP（`use_sa_radarnet=True`）、`Cross_Modal_Fusion`、LACA（`use_backward_projection=True`）、FRPN/props、2D RPN+RoI/mask、DGTF（`TemporalDeformableFusion`）、Anchor3DHead、IGDR 默认启用（`use_igdr=True` 且配置含 2D RPN/RoI）、`freeze_images=True`、bs4、lr 2e-4、18 epoch；`load_from` 指向 `work_dirs/TJ4D-R4Det_det3d_2x4_12e-final/epoch_2.pth`（该文件当前不在工作区） | `[CONFIG]`；`R4Det.py:751-756` 在 `use_igdr and with_rpn and with_roi_head` 时构建 IGDR；README 将 `TJ4D-R4Det_det3d_2x4_12e.py` 列为 R4Det 权重配置，但该文件是旧/精简版，见下 |
| **工作区精简 3D 配置** | `configs/r4det/TJ4D-R4Det_det3d_2x4_12e.py` | 无 `img_rpn_head`/`img_roi_head`、`use_props_supervision=False`、`use_msk2d_supervision=False`、`use_backward_projection=False`、`use_sa_radarnet=False`、`freeze_images=False`、`ConcatConvFusion`、DGTF、Anchor3DHead；因无 2D RPN/RoI，`use_igdr` 默认值 True 也不会构建 IGDR；bs4、lr 2e-4、18 epoch；`load_from` 同样指向不存在的 `work_dirs/TJ4D-R4Det_det3d_2x4_12e-final/epoch_2.pth` | `[CONFIG]`；`[DOC]` README 的 Model Zoo 链接与此文件存在配置/描述不一致 |
| **本仓库主线 `trunk` 锚点** | `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py`（快照副本位于 `/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/`） | 官方化 stack：LACA、SRP、`Cross_Modal_Fusion`、SGCB head（`decoded_4corners_4mids`）、`use_igdr=False`、`MotionAlignedRSSMFusion`（冷启动 RSSM，`free_nats=1.0`、`bptt=0`、`future_write` n3pkg 开启、无 predictive aux、无 history/prior consumer）、`load_from=checkpoints/pretrained_tj4d.pth`、bs2×GA6、18e | `[CONFIG]` 快照配置副本；`[DOC]` `training_runs_full.md` §309/§406 |
| **当前 StageA→StageB 系统** | StageA：`TJ4D-R4Det_rssmpretrain_stageA_v5d_balance8_max_h1feat_ckpt_...` 对应配置 `TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_rollout.py`；StageB：`TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_fc120_prior035_18e.py` / `..._balance8init_max_v2_18e.py` | StageA：关闭 3D box supervision、保留 2D RPN/RoI/mask + depth/props/rangeview、BPTT2、forecast+posterior_occ+prior_occ（+H1）；StageB：重开 3D box、初始化 StageA/Max checkpoint、SGCB + history consumer + aligned-prior consumer + prior readout；v13 还启用 IGDR、SGCB repair、cell-RMS/reliability | `[CONFIG]`/`[CODE]`；本文件第 2–5 节 |

> `[INFERENCE]` 论文里“相对原始 R4Det 的改进”与“相对本仓库主线 trunk 的改进”是两条不同比较线。前者必须使用官方 R4Det 全量配置和同协议训练；后者已有 trunk 完整 18e 日志，但两者卡位/快照/训练协议不同。不要把 PathC 的 +2 AP 等同为纯 RSSM 模块收益。

## 1. 整体数据流

```mermaid
flowchart TD
  A["TJ4D sequence<br/>N=3 frames old→new<br/>points, img, GT, depth/masks"] --> B["Camera stream<br/>ResNet50+FPN → 5 levels<br/>GeometryDepth_Net<br/>depth 72 bins + context 256"]
  B --> C["LSS ViewTransformerLSS<br/>lift + voxel pool → BEV image feature"]
  B --> D["MRF3Net range-view foreground<br/>(mask/SRP)"]
  A --> E["Radar stream<br/>RadarPillarFeatureNet<br/>SECOND + SECONDFPN → BEV radar feature 384"]
  D --> F["SRP voxel painting + PaintBEVFusion<br/>(use_sa_radarnet=True)"]
  E --> F
  C --> G["Cross_Modal_Fusion<br/>channel mean/max cross-attention<br/>concat + 3x3 conv → 256 ch"]
  F --> G
  G --> H["FRPN former<br/>BEV proposal supervision"]
  G --> I["Temporal module<br/>baseline: TemporalDeformableFusion<br/>current: MotionAlignedRSSMFusion"]
  I --> J["LACA BackwardProjection<br/>BEV query + LSS BEV<br/>3 cross + 2 self transformer layers<br/>gradient_checkpointing=True"]
  J --> K["FRPN latter<br/>BEV proposal supervision"]
  I --> L["SGCB context<br/>detached aligned h/z + radar occ<br/>+ prior evidence"]
  L --> M["SGCBAnchor3DHead / prior_readout<br/>cls + bbox/dir + bounded box refinement"]
  K --> M
  J --> N["Optional IGDRModule<br/>2D RoI/mask → BEV instance map<br/>bounded residual on RC_BEV"]
  N --> M
  M --> O["3D outputs / losses"]
```

具体到 `R4Det.extract_feat` 的顺序（`[CODE]` `mmdet3d/models/detectors/R4Det.py:1489-2346`）：

1. 相机分支：`extract_img_feat` (`R4Det.py:1398-1420`) → 5 个 FPN level；`GeometryDepth_Net` 输入 5×256=1280 通道、下采样 8 倍（训练 480×640 → 60×80），输出 72-bin 深度概率与 256 通道 context (`GeometryDepth_Net.py:338-398`)；`ViewTransformerLSS` 将 context 按 72 深度 bin 抬升并 voxel-pool 到 BEV (`ViewTransformerLSS.py:130-167`)。
2. 深度监督与 GDC：`GeometryDepth_Net.get_depth_loss` (`GeometryDepth_Net.py:142-248`) 含 KLD 概率损失、Smooth-L1 绝对深度、SAM2 深度监督、SigmoidRankingLoss 相对深度；`use_radar_depth=True` 时先由稀疏雷达图生成 radar depth volume，经 `DepthVolumeEncoder` 与 `DepthAggregation` 融合到 mono depth (`GeometryDepth_Net.py:338-373`)。
3. SRP/range-view：MRF3Net 在 `context.squeeze(1)` 上产生 range-view foreground logit；`use_sa_radarnet=True` 时在历史帧也运行（无梯度）以保持训练/推理输入契约 (`R4Det.py:1605-1632`)。随后将范围内点云 voxel-paint 到 BEV 并用 `PaintBEVFusion` 融合 (`R4Det.py:1634-1693`)。
4. 雷达分支：`LoadPointsFromFile` 读取 8 维点，取 `[0,1,2,3,5]` 五维作为 pillar 输入；voxel size `[0.32,0.32,6.0]`（scatter 使用 2× 网格）；`RadarPillarFeatureNet` → `PointPillarsScatter` → `SECOND` → `SECONDFPN`（输出 384 通道）(`R4Det.py:1259-1275`，`configs/...` `pts_*`)。
5. `Cross_Modal_Fusion`：对 image/radar BEV 分别取通道 mean/max 生成 1 通道 attention，互相调制后 concat 并经 3×3 ConvModule 降到 256 通道 (`BEVCross_modal_attention.py:12-50`)。
6. 时间模块之前，`FRPN` former 在融合 BEV 上产生 `bev_mask_logit['former']`（仅训练当前帧有监督，历史帧为空占位）(`R4Det.py:1735-1739`)。
7. `MotionAlignedRSSMFusion`：见第 2 节；输出 `bev_feats = output_proj(z_t) + feat_t`，并按配置叠加 strict-history residual。
8. `BackwardProjection` (LACA)：当 `use_backward_projection=True` 时，当前代码把 `proposal=torch.ones(...)`、`backward_use_pv_logits=True`、`backward_use_depth_prob=True` 传入；`search_img_feats` 先乘以 range-view foreground sigmoid (`R4Det.py:2250-2285`)。因此在当前实现中 LACA 的 `proposal` 是全 1，并不是用 FRPN 稀疏 mask；FRPN former/latter 的监督仍存在。LACA 使用 3 层 cross + 2 层 self transformer，`gradient_checkpointing=True`（配置与 `BackwardProjection.py:27-55, 85-125, 127-205`）。
9. `SGCB context` 注入：`extract_feat` 在时间融合后读取 `_sgcb_aligned=(h_aligned.detach(), z_aligned.detach())`、`pts_bev_feats.detach().abs().mean(dim=1)` 作为 radar occupancy，并可选附带 `_last_aligned_prior_evidence` (`R4Det.py:2215-2249`)；`SGCBAnchor3DHead.set_sgcb_ctx` 保存这些上下文 (`sgcb_head.py:889-903`)。head 输入是 LACA 之后的 `pts_feats`，但 h/z/prior 上下文来自 LACA 之前的 RSSM 输出；这是明确的设计事实。
10. 2D 分支与 IGDR：`forward_train` 中 `with_rpn`、`with_roi_head` 分支先训练 2D RPN/RoI/mask (`R4Det.py:3300-3359`)；随后若 `igdr_fusion` 存在且有 2D 实例特征/mask，则 `_build_bev_instance_map` 将 2D mask 沿估计深度投影到 BEV 并生成每实例支持图 `S_BEV`，`IGDRModule` 对 LACA 后的 `RC_BEV` 做有界残差 (`R4Det.py:3366-3413`，`R4Det.py:323-410`)。最后才进入 `forward_pts_train` / 3D head (`R4Det.py:3415-3419`)。
11. 稠密监督：depth loss (`R4Det.py:3420-3430`)、FRPN former/latter (`3431-3445`)、range-view mask (`3446-3449`) 与 RSSM/SGCB 损失汇总 (`3174-3291`)。

## 2. 时间模块：DGTF 基线 vs 当前 RSSM

### 2.1 原始 DGTF（`TemporalDeformableFusion`）

`[CODE] mmdet3d/models/fusion_layers/temporal_r4det_fusion.py:9-119`

- 输入当前帧 BEV `f_t` 与上一帧 BEV `f_{t-1}`；`offset_mask_generator([f_t, f_{t-1}])` 预测 deformable offsets/mask；`h_{t-1}^{align} = ModulatedDeformConv2d(f_{t-1}, offset, mask)`。
- GRU 式门控：`z_t=σ(conv_z([f_t,h_{t-1}^{align}]))`，`r_t=σ(conv_r([f_t,h_{t-1}^{align}]))`；`tilde h_t=conv_h([f_t, r_t⊙h_{t-1}^{align}])`；`h_t=(1-z_t)⊙f_t + z_t⊙tilde h_t`；3×3 conv output。
- 没有随机 latent、没有 prior/posterior、没有显式状态转移概率、没有 KL/预测损失；状态是隐式卷积特征。`TemporalDeformableFusionBaseline` 只是把相同 DGTF 适配为 R4Det 六元返回（`prev_feat` 缓存），用于旧接口兼容（`temporal_r4det_fusion.py:122-178`）。
- 配置 `seq_len` 未显式写出时 R4Det 默认 `seq_len=2`、`rssm_bptt_steps=1`，但 DGTF 自己只看 `prev_feat`；R4Det 的序列循环在 `seq_len=2` 下仍会调用历史帧（`bptt_steps=1` 但 fusion 不使用 `detach_state` 语义）。

### 2.2 当前 `MotionAlignedRSSMFusion`（StageA/StageB）

`[CODE] mmdet3d/models/fusion_layers/rssm_fusion.py:539-1016, 1179-2712`

每个时间步输入 `f_t ∈ R^{B×256×H×W}`（H=216, W=248），维护：
- 确定性状态 `h_t ∈ R^{B×128×H×W}`；
- 随机状态 `z_t ∈ R^{B×256×H×W}`；
- 初始状态 `h_0=z_0=0`（`MotionAlignedRSSMFusion.forward` 在 `h_state/z_state` 为空或形状不匹配时创建零张量，`rssm_fusion.py:2215-2225`）。

前向步骤（`[CODE] rssm_fusion.py:2215-2415`）：

1. **previous-state forecast**：若处于训练/aux 模式、`forecast_cfg` 启用、`not fresh_state` 且 `detach_state=True`，先取 `h_state,z_state` 的当前值（即上一步状态）送入 `occ_pred_head` 预测当前帧 radar BEV occupancy。此步在 alignment/transition 之前，避免当前帧 feat 泄漏 (`rssm_fusion.py:2226-2237`)。`use_prev_z=True` 时 head 输入是 `[h_{t-1}, z_{t-1}]`，否则只接 `h_{t-1}` (`rssm_fusion.py:2417-2426`)。
2. **state alignment**：`state_only` 模式下 `align_feat = zeros_like(feat)`，offset/mask conv 只看历史 state；再用 `ModulatedDeformConv2d` 对齐 `h_{t-1}` 和 `z_{t-1}` (`rssm_fusion.py:2131-2155, 2278-2297`)。当前 StageA/StageB 配置均为 `align_offset_mode='state_only'`、`align_mode='deform'`；因此当前配置下 prior 分支不读取当前帧 feat（与旧 `current_and_state` 泄漏审计不同；见 §6.3）。
3. **ConvGRU transition**：`action_dim=0`（当前配置），所以 `x=z_aligned`；`h_t=transition(x, h_aligned)`；`ConvGRUCell` 含 reset/update/candidate 3 个 3×3 conv (`rssm_fusion.py:487-536, 2299-2304`)。
4. **prior**：`mu_p=prior_mu(h_t)`, `logstd_p=prior_logstd(h_t)`。
5. **observation encoder**：`e_t=encoder(f_t)`，两层 3×3 ConvModule（256→hidden_dim=128→256）(`rssm_fusion.py:629-649, 2320-2321`)。
6. **posterior**：`[h_t,e_t]` 经 `posterior_mu/posterior_logstd` 得到 `mu_q, logstd_q` (`2324-2343`)。
7. **z_t selection**：`use_posterior=True`；训练时 `deterministic=False` → `sample(mu_q,logstd_q)`（重参数化）；推理时 `deterministic=True` → `z_t=mu_q` (`2345-2349`)。R4Det 默认 `rssm_deterministic = not self.training` (`R4Det.py:1772-1773`；`extract_feat` 在 1772 行附近)。这与 `BEVRSSMTemporalFusion` 类 docstring 中“训练和验证都用 posterior mean”的表述不一致，**以 R4Det 实际调用为准**。
8. **KL**：若 `sample_valid` 给出有效 mask，仅在有效样本上计算；当前配置 `free_nats=0`、`kl_beta_dyn=0.225/0.25`、`kl_beta_rep=0.0225/0.025`（见第 3 节公式）。
9. **reconstruction**：`forecast_cfg` 启用时 `reconstruction=None`（关闭死 copy-recon）；`posterior_occ_head`（启用时）从 `[h_t,z_t]` 解 4 通道 radar 统计量。
10. **detection output**：`output = output_proj(z_t) + f_t`（残差旁路保留）`rssm_fusion.py:2398-2399`。
11. **state storage**：`detach_state=True` → `h_state=h_t.detach(), z_state=z_t.detach()`；BPTT 历史帧 `detach_state=False` 保留图 (`2401-2407`)。

### 2.3 BPTT2 历史帧的 checkpoint 语义

`[CODE] rssm_fusion.py:135-329, 2240-2276` + `R4Det.py:2864-3057`

- `seq_len=3`（旧→新 [t-2, t-1, t]），`rssm_bptt_steps=2` → `history_steps=2`，`grad_steps=2`，`burn_in=0`。因此三个帧都在图中：历史两帧通过 `_FutureStateCheckpoint` 的 `detach_state=False` 分支执行；backbone/LACA 主干在 `torch.no_grad()` 中，只有 RSSM state 段的重算图保留，历史帧亦计算自己的 KL/forecast/posterior/prior 损失并做等权平均。
- `_FutureStateCheckpoint.forward` 在 `no_grad` 下计算历史帧状态，`backward` 在 `enable_grad` 下重算并回传 `h_state/z_state` 输入梯度及参数梯度；BN running stats 用克隆保护避免 double update (`rssm_fusion.py:135-329`)。
- **关键语义**：BPTT2 不是开环 multi-step rollout。它是 teacher-forced 3 帧窗口，历史帧也使用该帧真实观测 `e_t` 与 posterior；`forecast_occ` 的一步预测是 h_{t-1}→当前帧 occupancy 的预测缺口；`strict_prior_rollout`/`forecast_rollout_loss` 才是无观测的 prior-only 多步滚动，当前 StageA/StageB 正式配置中 `rollout_loss_weight=0.0`（`StageA` config 中 `rollout_horizons=(2,), rollout_loss_weight=0.0`；StageB 无 rollout horizon）。
- `R4Det.extract_feat` 历史帧返回 `None` output（`need_output=False`，除非 CBM/legacy recon）并在 `_hist_frame_*` 旁路返回每帧 loss/统计；R4Det 在 current frame 聚合后进入 `loss_rssm_*` (`R4Det.py:1858-1879, 3214-3256`）。

## 3. 配置差异（StageA / StageB 版本谱系）

> 以下为 resolved config 的核心字段；完整字段以配置文件为准。

| 配置（角色） | 2D/3D | IGDR | 时间模块关键配置 | 辅助损失/消费者 | 训练协议 |
|---|---|---|---|---|---|
| `TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_usez.py`（StageA balance8，2026-12-23） | 2D RPN/RoI/mask on；3D box off；freeze_images=True | False | `MotionAlignedRSSMFusion`; seq3/bptt2; KL .25/.025; `free_nats=0`; `align_offset_mode=state_only`; `action_dim=0`; `use_prev_z=True` | forecast 2.5, posterior_occ 1.85, prior_occ .65（RCS weight 4.5，global L1，use_logstd/prior_sample/separate_cont）；无 history/aligned consumer；无 H1 | bs2×GA6，lr2e-4 AdamW，3e，eval 禁用；init `pretrained_tj4d.pth` |
| `TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_rollout.py`（StageA-Max，2026-12-25） | 同上 | False | 同上 | 相对 balance8：forecast 2.5→1.5；prior RCS 4.5→2.0；prior_occ.checkpoint=True；新增 strict H1 raw .10 / feature .02 / checkpoint=True；`rollout_horizons=(2,), rollout_loss_weight=0.0` | 同上（3e，init pretrained_tj4d） |
| `TJ4D-R4Det_rssmpretrain_stageB_pathC_v5c_18e.py`（PathC v5c） | 3D box on/2D on；freeze_images=True | False | seq3/bptt2; KL .225/.0225; free_nats=0; forecast 1.8（无 use_prev_z）; post_occ .9; prior_occ .5（RCS 1.5，global L1，无 use_logstd） | `history_consumer`: enabled, channel_rms, tanh, gate_scale1, checkpoint; `aligned_prior_consumer`: enabled, sgcb_readout, channel_rms, consistency none, checkpoint; `prior_readout`: enabled, in_channels258, hidden64；SGCB keypoints decoded, gate weight .01, NLL .05 | bs2×GA6, lr2e-4, 18e；init StageA v5c ep3；GPU7 |
| `TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_max_v2_18e.py`（balance8-init Max v2） | 3D/2D on；freeze_images=True | False | 同 PathC + forecast `use_prev_z=True`; prior_occ `use_logstd=True`, `use_prior_sample=True`, `separate_continuous_head=True`, checkpoint; `prior_logstd_calib_weight=.02`, target .05, beta10; KL .225/.0225; forecast 1.8, post .9, prior .5 | history channel_rms, gate_scale .5, checkpoint; aligned sgcb_readout gate_scale1 (no explicit); prior_readout enabled; SGCB gate weight .01; no IGDR | bs2×GA6, lr2e-4, 18e；init balance8 ep3；GPU7 |
| `TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v6_18e.py`（StageA-Max Max v6） | 3D/2D on；IGDR False | False | forecast 1.8, use_prev_z=True; post .9; prior .5; prior `use_logstd/use_prior_sample/separate_continuous_head=True`; prior calib .04 target .05 beta10; KL .225/.0225 | history channel_rms, gate_scale .5, reliability_mode=prior_logstd; aligned sgcb_readout gate_scale .5; prior_readout caps cls1.0/bbox .25; SGCB gate_scale .01, logvar min -6/max4, logvar_reg .01 | bs2×GA6, lr2e-4, 18e；init StageA-Max ep3；GPU5；2026-12-27 15:30 UTC 被 TERM 停止 |
| `TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_fc120_prior035_18e.py`（当前 GPU6 Max v13，截至 16:40Z epoch6） | 3D/2D on；**IGDR True** | True | 相对 v6：forecast 1.8→1.2，prior_occ .5→.35；prior calib .04；SGCB gate weight 0.0、gate_init_bias0、logvar [-10,4]、logvar_reg .1；history cell_rms + reliability prior_logstd; aligned gate_scale .5; prior_readout cell_rms + caps; `use_prev_z=True` | 同上 + IGDR | 18e；init StageA-Max ep3；GPU6；仍在运行 |
| `TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_h1rel_18e.py`（未正式发射的候选） | 同 v13 | True | 相对 v13：forecast 增加 H1 raw .10/feature .02/checkpoint；history/aligned reliability center=`log(.9)`、temperature .25 | 同上；仅 5-iter smoke + 500-iter preflight，无 18e val | 18e（未发射）；`r20f05` 变体是另一候选 |

`[CONFIG]` 以上配置均可由 `mmcv.Config.fromfile` 解析；快照运行配置副本见 `/data/lurui/work_dirs/stageB_.../*.py` 与 `/data/lurui/work_dirs/predpretrain_stageA_.../*.py`。`[DOC]` §400/§404/§411/§412/§413 与对应 config 基本一致，但注意文档正文中旧 Peak3 与部分注释已过期（见 `experiments.md`、`PAPER_MATERIALS.md` §12）。

## 4. `R4Det` 训练/推理入口

### 4.1 `forward_train` 序列循环

`[CODE] mmdet3d/models/detectors/R4Det.py:2769-3480`

- 输入布局 `img [B,N,C,H,W]`、`points [B][N]`、`img_metas [B][N]`；每帧 `is_prev_frame_valid` 来自 dataset 的连续性检查。当前帧恒有效。
- 开始前 `temporal_fusion.reset_state()`；`N=3`，`rssm_bptt_steps=2` → `history_steps=2`、`grad_steps=2`、`burn_in=0`；对历史帧 `t=0,1` 依次 `extract_feat(..., feat_or_dict=0, is_valid_mask=valid_t)`；无效 frame 调用 `temporal_fusion.reset_for_samples(~valid_t)`。对于 StageA/StageB forecast 模式，历史帧走 `torch.no_grad()` + `rssm_detach_state=False` + `rssm_history_losses=history_rssm_losses` 分支（`R4Det.py:2997-3018`），backbone/LACA 无图、RSSM 状态链 live。
- 当前帧 `extract_feat(... feat_or_dict=1)` 生成 full output/loss；若历史帧最后一帧无效，当前输出与 RSSM loss 通过 valid mask 回退/屏蔽 (`R4Det.py:2183-2186`, `2006-2015`)。
- `forward_train` 按 `use_box3d_supervision` 决定是否运行 3D head (`R4Det.py:3415-3419`)；2D RPN/RoI/mask、depth、FRPN、rangeview 仍由各自的 `use_*` 开关控制。
- `R4Det` 在 `forward_train` 结束时把 `stat_arch_*`（history/aligned prior/prior readout/SGCB/IGDR）作为 `stat_*` 键注入 losses，但不算进总 loss（因为键名不含 `loss` 子串；总 loss 由 `Base3DDetector._parse_losses_fused` 对 `'loss' in _key` 求和，`base.py:156-214`）。

### 4.2 `simple_test`

`[CODE] R4Det.py:2484-2766, 3537-3597`

- 读取 `N=3` 帧，`reset_state()` 后对 `t=0,1` 历史帧在 `torch.no_grad()` 中运行 `extract_feat(..., feat_or_dict=0, curr_frame_supervision=False)`，无效帧 `reset_for_samples`；当前帧 `extract_feat(... feat_or_dict=1)`。
- `rssm_deterministic = not self.training`；eval 时为 `True` → `z_t=mu_q`；`_aux_enabled=False`（除非 `not deterministic` 且 `use_prior_sample`），因此 eval 不走 forecast/posterior/prior 辅助头，也不计算 KL；`prior_occ`/`H1` 仅训练期。
- SGCB context 在 eval 中仍由 `extract_feat` 注入（`_sgcb_aligned` 来自当前帧 forward；`_last_aligned_prior_evidence` 来自当前帧的 aligned prior consumer，其 `mu_p` 由 state_only 对齐的 prior 给出）；`history_consumer` residual 也仍加入当前 BEV 输出。因此推理确实消费历史/prior 分支（若配置启用），只是不计算辅助训练 loss。
- 2D 分支可选：`with_rpn/with_roi_head/with_mask/igdr` 时运行 RPN/RoI mask 并构造 `S_BEV`，IGDR 修正 `pts_feats`；`simple_test_pts` 调用 `pts_bbox_head` 预测 3D 框。
- `simple_test` 支持 B>1（batch=1/2 数值一致由代码设计；当前验证常用 bs=1 训练日志口径；`test_vod` 另有 bs2 单卡/4卡历史协议记录，见 `[DOC]` §309/§406）。

### 4.3 数据与序列

`[CODE] mmdet3d/datasets/TJ4D_dataset.py:335-450, 500-560`

- `TJ4DDataset` 读取 `TJ4D_infos_train.pkl`（5706 条）和 `TJ4D_infos_val.pkl`（2040 条）；类别顺序 `('Pedestrian','Cyclist','Car','Truck')` (`TJ4D_dataset.py:58-59`)。
- `__getitem__` 构造 `old→new` 的 `seq_len` 帧；当前帧 `idx` 总是有效；历史帧 `idx-1, idx-2` 仅在 `image_idx` 连续时有效，否则用 `_create_empty_frame_data` 占位并将 `frame_valid[:t+1]` 全部置 False。历史帧的随机增强种子与当前帧相同（同 seed 重放）以减少帧间几何抖动不对称 (`TJ4D_dataset.py:405-450`)。
- `CustomCollect3D2` 按帧堆叠图像/depth 为 `[N,...]`，`points`/GT 以 list 保留；`img_metas` 每帧带 `is_prev_frame_valid`。
- 样例数：`data_infos_train.pkl` 5706、`val.pkl` 2040（`[LOG]/[CONFIG]` 读取 pkl 实测）。`RepeatDataset(times=2)` 使每 epoch 迭代数约为 `2 * 5706 / bs2 = 5706`（GA6 时 optimizer step 数约 951/epoch；日志 `iter` 到 5706 是 dataloader iter 计数，不是 optimizer step）。

## 5. SGCB 头部与状态消费

`[CODE] me_rssm/sgcb/sgcb_head.py:83-700, 703-1160, 1166-1330`

- `SGCBRefiner`（`sgcb_head.py:83-699`）：对每个 anchor 取 9 个 BEV keypoint（`decoded_4corners_4mids`：中心、4 角点、4 边中点，按 decode 后框几何）；在 `no_grad` 下从 `level_feat`、发布的对齐 `h/z`、`radar_occ`（可选 canvas/CBM）采样上下文；chunk=`sample_chunk_anchors`（4096 或 8192）经共享 MLP（2×Linear+GELU）预测 bounded `delta`、`logvar`、`gate`；`delta` 经 `max_delta_trans/size/yaw` 的 tanh cap 后加在 decoded box 上，再 encode 回 head 的 bbox_pred。主 head 梯度只经过 `decode→+gate*delta→encode`；上下文采样不反传到位置/源图；refiner 参数梯度通过上下文池化后的 MLP。
- `SGCBAnchor3DHead`（`sgcb_head.py:703-888`）：先由父 `Anchor3DHead.forward_single` 输出 `cls_score,bbox_pred,dir_cls_preds`；若 `prior_readout` 启用且 `sgcb_ctx` 中有 `prior_evidence`，先做可选 `channel_rms`/`cell_rms` 归一化，经 `Conv3x3→LeakyReLU→Conv1x1` 预测 cls/bbox residual，经 `cls_residual_cap=1.0`/`bbox_residual_cap=0.25` 的 soft cap 后加到 logits/bbox；`prior_readout` 最后一层零初始化，故 step0 恒等。
- `SGCB` 损失（`sgcb_head.py:1221-1328`）：对正 anchor 的物理残差 `res7=gt_real-decode(anchors, refined_bbox_pred)` 按 `scale=[max_delta...]` 归一化；固定 sigma 的 `reg_loss=0.5*mean(sum(res_scaled^2))`；`logvar` 由 detached target `log(res_scaled^2+1e-4)` clamp 后做 SmoothL1 calibration；`loss_sgcb_nll=loss_nll_weight*(reg_loss + logvar_reg*logvar_calib)`；`gate_mean` 仅当 `loss_gate_weight>0` 时计入（v13 配置为 0.0）。注意 `loss_sgcb_nll` 不含 logvar NLL 主项，logvar 是纯校准头；日志中负值来自 `loss_sgcb_nll` 在 v13 之前的版本或 `loss_sgcb_gate`/历史 mixed key，需按 config 版本解读（见 `experiments.md` 关于 v2 负 NLL 的警告）。
- 当前 v13 使用 `decoded_4corners_4mids`、`logvar_min=-10/logvar_max=4`、`loss_gate_weight=0`、`gate_init_bias=0`；v6 及 PathC 使用 `loss_gate_weight=.01`、旧默认 logvar [-6,4]；`SGCBRefiner` docstring 的 `gate_init_bias=-4` 描述是历史版本，不是当前代码默认（默认 0，v8+ 修复），不能按注释引用。

## 6. IGDR / LACA / SRP / PDF 的位置与论文表述注意点

1. **PDF**：`README.md` 只列 PDF、DGTF、IGDR 三个组件；代码中 PDF 涉及 `GeometryDepth_Net`（KLD+abs+SAM2+relative depth）、`ViewTransformerLSS`、radar-depth GDC、range-view foreground/SRP。论文中应把“PDF/几何深度”与“SRP/LACA/SGCB”分开写，避免把 local 扩展都归为原始 R4Det。
2. **LACA**：`BackwardProjection` 位于时间融合之后；`extract_feat` 当前将 `proposal` 设为全 1，并使用 `rangeview_logit_sigmoid` 调制的 image feature 做 BEV cross-attention；不是简单的额外 3D head，也不是 prior 模块。`use_backward_projection=True` 在 official 9418d1、trunk、StageA/B 都在位；工作区 `det3d_2x4_12e.py` 关闭。
3. **IGDR**：`IGDRModule` (`R4Det.py:323-410`) 用 `S_BEV` 支持图对 `E_features` 做 softmax（T=0.01）聚合到 BEV，计算 `E_norm`、`rc_rms`，并输出 `RC_BEV + G_bg * (gamma_delta*RC_BEV + beta_delta*rc_rms)`；`gamma/beta` 用 0.25*tanh 有界，`G_bg=support*sigmoid(gate_conv(S_norm))`。`use_igdr=True` 需要 `img_rpn_head` 与 `img_roi_head` 且 mask；trunk/PathC/balance8-v2 为 False，v13 为 True。IGDR 不进 prior 分支（只在当前帧检测路径），与 `docs/rssm_stageA_stageB_next_directions` 的约束一致。
4. **因果性边界**：
   - `history_consumer`：严格只读当前帧之前的 `h_prev,z_prev`，无当前帧 feat；输出 `gate(s_norm)*s_evidence`，`gate` 零初始化；StageB 配置 `reliability_mode='prior_logstd'` 时，`s_evidence = s_norm * channel_reliability`，gate 输入仍是 `s_norm`，`reliability` 只乘 evidence。
   - `aligned_prior_consumer`：读取正常 forward 的 `mu_p,logstd_p,mu_q`；在 `state_only` 对齐下 `mu_p` 不读当前 feat；`sgcb_readout` 返回 `[channel-RMS prior readout * channel_reliability, reliability, consistency]`（consistency 当前 `none` → 全 1）。`mu_q` 只用于可选的 `consistency` 计算；当前配置 `consistency_mode='none'`，因此 prior evidence 本身不读当前 posterior。注意 `history_consumer` 的 `reliability` 由 `prior_logstd(h_next)` 计算，其中 `h_next` 来自历史 `h_prev,z_prev` 的 identity transition；不读当前 feat。
   - `prior_occ` 的 `strict_history_h1_total_loss` 只用 `strict_prior_rollout(h_prev,z_prev,1)`，且 feature teacher 使用 `z_post.detach()`；`H1` 检查已证明 encoder/posterior/alignment 梯度为 0（见 `experiments.md` §机制证据）。
   - **不要声称“prior 完全因果”而不加条件**：`align_offset_mode='state_only'` 是当前 StageA/StageB 配置保证；若回到 `current_and_state`（旧配置/某些 A1/A2 对照）则 offset/mask 读取当前 feat，prior 会泄漏当前帧（旧审计 `docs/evidence/alignment_leak_audit_20261219`）。论文/消融必须固定 `state_only` 并在配置中写明。

## 7. 已知代码/注释不一致（写作时必须核对）

- `BEVRSSMTemporalFusion` 类 docstring 称“both training and validation use posterior mean deterministic”，实际 R4Det 传 `deterministic=not self.training`，训练采样 `z_t`；`MotionAlignedRSSMFusion.forward` 的 `deterministic` 默认 True，但 detector 覆盖。
- `prior_logstd_calib_loss` docstring 说 caller 传 `prior_logstd(h_t.detach())`，实际 StageB v6+ `forward` 里 `_prior_recon_logstd_calib = logstd_p` 与共享 `h_t` 图，注释/文档（§403）说明这是 v6 根因版本；不要按 docstring 误写为 detached。
- `R4Det.forward_train` 注释“which no baseline config does”显然过时：official_9418d1 有 `img_rpn_head`/`img_roi_head`。
- `SGCBRefiner` 注释中的 `gate_bias=-4` 与旧 logvar clamp 是历史版本；当前默认 `gate_init_bias=0`，v13 logvar min -10，v8+ 有 `_sgcb_repair_v8` 标记。
- `test_TJ4D.sh` 引用 `TJ4D-R4Det_baseline_temporal_det3d_2x4_12e.py`，与当前 trunk/StageB 配置不一致，不能作为当前实验的复现脚本。
- `README.md` 将 `TJ4D-R4Det_det3d_2x4_12e.py` 指向 R4Det 权重，但该配置缺 2D/IGDR/LACA/SRP/props/msk2d；论文基线定义必须重新冻结并在配置 allowlist 中写明。

## 8. 架构图建议（论文版）

- 主图：`PDF/LSS + radar pillar → SRP → Cross_Modal_Fusion → MotionAlignedRSSM (h,z, prior/posterior, forecast) → LACA → SGCB/Igdr head`；用实线标当前帧，虚线标历史状态，标注 `state_only` 对齐与“history/aligned-prior consumers”。
- 右侧小图：StageA vs StageB 协议（StageA 关 3D box，StageB 开 3D box + SGCB/IGDR；共享 RSSM 初始化）。
- 机制图：`h_{t-1}, z_{t-1} → state-only deform align → ConvGRU → prior μ_p/logσ_p → prior_occ/forecast` 与 `f_t → encoder → posterior μ_q/logσ_q` 两条路径，标出 KL、posterior_occ、H1、history residual、prior evidence 的读出位置。
- 图注必须明确：`SGCB`/`LACA`/`SRP`/`IGDR` 是本地 officialized 扩展，哪些属于原始 R4Det 论文、哪些是本工作新增；未核验的官方论文配置应标“local officialized implementation”而非“official R4Det exact”。

## 9. 参数规模实测（2026-12-27T16:58Z，只读 CPU 构建）

方法：用 `mmcv.Config.fromfile` 读取当前配置，重定向 `mask_save_dir`/`meta_info.figures_path` 到临时目录，通过 `mmdet3d.models.build_model` 构建模型（不加载预训练权重、不运行前向），统计 `sum(p.numel())`。`[CODE]/[CONFIG]`

| 配置 | 总参数 | 关键模块参数 |
|---|---:|---|
| `official_9418d1` | **103.077M** | DGTF `temporal_fusion` 1.699M；`pts_bbox_head` 0.027M；`img_roi_head` 16.541M（mask 2.624M）；`img_rpn_head` 0.594M；`backward_projection` 16.409M；`depth_net` 12.119M；`rangeview_foreground` 9.091M；`PaintBEVFusion` 9.293M；`img_backbone` 23.508M；`img_neck` 3.346M；`pts_backbone` 4.208M；`adaptive_collapse_conv` 3.443M；`cross_attention` 1.475M |
| `trunk`（RSSM cold） | **112.153M** | RSSM `temporal_fusion` 10.640M；SGCB `pts_bbox_head` 0.293M；no IGDR |
| `v13`（StageB Max v13） | **114.430M** | RSSM `temporal_fusion` 12.631M；`pts_bbox_head` 0.448M（SGCB refiner 0.267M + prior_readout 0.154M + base 0.027M）；IGDR on |

v13 RSSM 内部实测：encoder 0.591M；transition 3.540M；prior_mu/prior_logstd 各 0.590M；posterior_mu/posterior_logstd 各 1.180M；decoder 0.886M；output_proj 0.590M；occ/forecast heads 合计约 1.335M；align_h/z offset_mask 各 0.124M、deform_conv 各 0.590M；history_gate 0.066M；aligned_prior_readout 0.590M；aligned_prior_gate 0.066M。

- 官方模型 `use_igdr` 未在配置中显式设置，但构建结果 `has_igdr=True`、`has_img_rpn=True`、`has_img_roi=True`（2D 分支在场）；`trunk` 为 `use_igdr=False`；v13 为 `use_igdr=True`。
- **FLOPs、推理 latency 未测**：上表仅参数量；训练 iter time/显存不能当作推理 FLOPs/部署延迟。需在 §17 P1/P2 补测。
