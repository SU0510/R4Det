# 源码与证据索引

> 快照：分支 `codex/q-quality-screen`，HEAD `42b33409b3c5116243344f16ccba0ffe59a18eac`，抓取时间 2026-12-28T03:46Z（UTC+8 2026-12-28 11:46；raw 审计 03:29–03:45Z）。全量训练文件审计见 [`training_audit.md`](training_audit.md)。
> 本文件只列本次读过的源码、配置和原始日志；不改动仓库。证据标签：`[CODE]`/`[CONFIG]`/`[LOG]`/`[DOC]`/`[UNKNOWN]`。

## 1. 模型与检测器

| 内容 | 路径与符号 | 关键行 / 说明 |
|---|---|---|
| 检测器主类、初始化 | `mmdet3d/models/detectors/R4Det.py:469-762` | `R4Det.__init__`；默认 `seq_len=2`, `rssm_bptt_steps=1`, `use_igdr=True`；`seq_len` 校验 `>=2` (`:685-688`) |
| 构建 IGDR / head_downsampler | `R4Det.py:751-756` | `build_igdr = use_igdr and with_rpn and with_roi_head`；没有 2D RPN/RoI 时不构建 |
| 2D RPN/RoI 属性 | `R4Det.py:763-771` | `with_rpn`, `with_roi_head` |
| `IGDRModule` | `R4Det.py:323-410` | 有界残差 `RC_BEV + G_bg * delta`，support mask，stats |
| `_build_bev_instance_map` | `R4Det.py:796-911` | 2D mask→depth 采样→BEV `S_BEV`；10 samples/ray，depth sigma 1.0 m |
| 点云特征 | `R4Det.py:1259-1275` | `voxelize`→`pts_voxel_encoder`→`PointPillarsScatter`→`SECOND`→`SECONDFPN`；保留 native levels 给 GP-MSF |
| BEV occupancy target | `R4Det.py:1277-1301` | `_build_bev_occupancy`，x→row, y→col；无 GT box |
| 4 通道 raw radar target | `R4Det.py:1303-1357` | `_build_radar_bev_targets`：occ / Doppler vel(col3)/vel_scale / z(col2) 归一化 / SNR-RCS(col4)/rcs_scale，cell 内 mean |
| 图像特征 | `R4Det.py:1398-1420` | `extract_img_feat` |
| `extract_feat` | `R4Det.py:1489-2346` | 完整前向；关键分段：cache/history `:1540-1562`；图像/深度/LSS `:1575-1600`；rangeview/SRP `:1605-1694`；Cross_Modal_Fusion `:1696-1728`；FRPN former `:1735-1739`；RSSM `:1750-2186`；SGCB ctx `:2215-2249`；LACA `:2250-2285`；FRPN latter `:2287-2297`；返回值 `:2328-2346` |
| 历史帧 RSSM 分支 | `R4Det.py:1774-1915` | `feat_or_dict==0`，`rssm_history_losses`，forecast checkpoint 分支 `:1820-1879`，legacy recon/KL `:1880-1915` |
| 当前帧 RSSM 分支 | `R4Det.py:1916-2186` | 保存 `_h_prev_consumer/_z_prev_consumer` (`:1923-1926`)；history consumer 注入 (`:1933-1976`)；aligned prior (`:1977-1995`)；forecast (`:2030-2047`)；posterior occ (`:2053-2085`)；prior occ/calib/H1 (`:2088-2182`)；无效历史回退 (`:2183-2186`) |
| `forward_train` | `R4Det.py:2769-3480` | 序列切片 `:2788-2828`；reset/BPTT 计划 `:2839-2926`；burn-in 历史帧 `:2927-2968`；folded history `:2970-3057`；当前帧 `:3059-3097`；RSSM loss 聚合 `:3174-3291`；2D RPN/RoI/mask `:3300-3359`；IGDR `:3366-3413`；3D head `:3415-3419`；dense loss `:3420-3449`；stat_* 注入 `:3450-3480` |
| 3D head train/test | `R4Det.py:3483-3535`, `3537-3597` | `forward_pts_train`；`simple_test_pts`；dual Ped-CenterHead 分支不用于当前主配置 |
| `simple_test` | `R4Det.py:2484-2766` | reset `:2579-2583`；历史帧 no_grad `:2585-2603`；当前帧 `:2616`；2D→IGDR `:2632-2690`；3D head `:2695-2698`；2D output `:2700-2710` |
| 预处理/GT | `R4Det.py:3632-3838` | `preprocessing_information`；GT depth、radar depth、bbox mask、segmentation、gt_bev_mask |
| `generate_bev_mask` | `R4Det.py:3866-3934` | 由 GT 3D Box 栅格化 BEV mask（`rasterize_boxes_torch`）；历史帧跳过 |
| 2D/3D `img_meta` 与 mono 类型 | `R4Det.py:776-796` | `_save_mask_img` 等 |

## 2. RSSM 时间模块

| 内容 | 路径 / 行 | 说明 |
|---|---|---|
| RNG/BN 工具 | `mmdet3d/models/fusion_layers/rssm_fusion.py:1-134` | `_bound_logstd_upper_soft`（`:19-28`）、`_snapshot_rng/_snapshot_bn/_swap_bn_to_clones` 等 |
| `_FutureStateCheckpoint` | `rssm_fusion.py:135-329` | BPTT 历史帧状态段重算；返回 `h,z,h_al,z_al,kl,forecast,post,prior` |
| `_HistoryResidualCheckpoint` | `rssm_fusion.py:331-363` | strict history residual 的 checkpoint |
| `_PriorOccLogitsCheckpoint` | `rssm_fusion.py:365-414` | prior occ head 重算，RNG/BN 保护 |
| `_StrictHistoryH1Checkpoint` | `rssm_fusion.py:416-484` | H1 raw/feature 合并 checkpoint |
| `ConvGRUCell` | `rssm_fusion.py:487-536` | reset/update/candidate，$h_{new}=(1-u)h+u\tilde h$ |
| `BEVRSSMTemporalFusion` | `rssm_fusion.py:539-1155` | encoder/transition/prior/posterior/decoder/output_proj；`_constrained_logstd` `:809-815`；`_prior_logstd_reliability` `:833-855`；`kl_loss` `:899-1015`；`forward` `:1019-1155` |
| `_ReliabilityGate` | `rssm_fusion.py:1157-1175` | 仅 `bev_residual` 模式使用；`sgcb_readout` 绕过 |
| `MotionAlignedRSSMFusion.__init__` | `rssm_fusion.py:1179-1763` | forecast/posterior/prior/history/aligned/future_write 配置；`_init_alignment_weights` `:1764-1790` |
| `strict_history_residual` | `rssm_fusion.py:1818-1931` | strict history 分支（identity transition + prior_mu + output_proj + norm + reliability + gate） |
| aligned prior consumers | `rssm_fusion.py:1933-2129` | `_ensure_aligned_prior_readout` `:1941-1971`；`_aligned_prior_bev_residual_impl` `:1973-2023`；`_aligned_prior_sgcb_evidence_impl` `:2025-2092`；`aligned_prior_output` `:2094-2129` |
| `_deform_align` | `rssm_fusion.py:2131-2155` | `state_only` 时 `align_feat=zeros_like(feat)` |
| `MotionAlignedRSSMFusion.forward` | `rssm_fusion.py:2158-2415` | forecast `:2226-2237`；BPTT history 分支 `:2239-2276`；alignment `:2278-2297`；transition/prior `:2299-2318`；encoder/posterior `:2320-2343`；z selection `:2345-2349`；KL `:2351-2379`；recon/posterior head `:2381-2396`；output/state store `:2398-2415` |
| forecast / rollout / H1 | `rssm_fusion.py:2417-2618` | `forecast_loss` `:2429-2444`；`strict_prior_rollout` `:2446-2471`；`forecast_rollout_loss` `:2473-2533`；H1 `:2535-2618` |
| reconstruction / calibration | `rssm_fusion.py:2620-2712` | `posterior_occ_loss`, `prior_occ_loss`, `prior_logstd_calib_loss` |
| 其他注册 fusion | `rssm_fusion.py:3099+` | `BufferedPredictiveRSSMFusion`(3099), `CanvasDynamicsRSSMFusion`(3443), `DeterministicMotionAlignedLatentFusion`(4087), `MotionAlignedInnovationRSSMFusion`(5231), `BalancedPredictiveRSSMFusion`(5417)；当前 StageA/B 主配置未使用这些类 |
| 旧基线时间融合 | `mmdet3d/models/fusion_layers/temporal_r4det_fusion.py:9-178` | `TemporalDeformableFusion` 与 `TemporalDeformableFusionBaseline` |

## 3. SGCB / 融合 / 几何模块

| 内容 | 路径 / 行 | 说明 |
|---|---|---|
| `SGCBRefiner` | `me_rssm/sgcb/sgcb_head.py:83-699` | 参数量构造 `:128-234`；anchor mode/keypoint `:265-326`；采样/MLP chunk `:331-504`；forward `:509-699` |
| `SGCBAnchor3DHead` | `me_rssm/sgcb/sgcb_head.py:703-1160` | `prior_readout` 初始化 `:726-790`；SGCB/存在性头构造 `:791-884`；context `:889-903`；forward_single `:1026-1160` |
| SGCB loss | `me_rssm/sgcb/sgcb_head.py:1166-1328` | `loss`, `loss_single`, `_sgcb_aux_losses`；当前工作区 fixed-sigma + calibration |
| `Cross_Modal_Fusion` | `mmdet3d/models/necks/BEVCross_modal_attention.py:12-50` | image/radar channel mean/max attention；concat 3×3 conv |
| 点云体素/散射 | `mmdet3d/models/backbones/second.py`；`mmdet3d/models/necks/second_fpn.py`；`mmdet3d/models/detectors/R4Det.py:1259-1275` | `SECOND` 多尺度 + `SECONDFPN` 384ch |
| `GeometryDepth_Net` | `mmdet3d/models/img2bev/forward_projection/GeometryDepth_Net.py:17-398` | `DepthVolumeEncoder` `:17-30`；构造 `:34-96`；KLD/abs/SAM2 depth loss `:111-248`；downsample GT `:250-285`；`forward` `:338-398` |
| DepthNet2 | `mmdet3d/models/img2bev/forward_projection/modules/Mono_DepthNet_modules.py` | 本次未逐行展开；论文若画 depth backbone 细节需补读 |
| `ViewTransformerLSS` | `mmdet3d/models/img2bev/forward_projection/ViewTransformerLSS.py:130-167` | depth feat volume + voxel pooling |
| `BackwardProjection` (LACA) | `mmdet3d/models/img2bev/backward_projection/backward_projection.py:11-205` | gradient checkpointing `:27-55, 85-125`；forward `:127-205`；当前 R4Det 传 `proposal=ones`、`backward_bev_mask_logit=zeros` |
| `MRF3Net`/rangeview | config `rangeview_foreground` + `R4Det.py:1610-1630, 3446-3449` | 本次未逐行读 MRF3Net 源码；只记录调用/loss 权重 |
| 数据管线 | `mmdet3d/datasets/TJ4D_dataset.py:58-59, 335-450` | 类别顺序、`__getitem__`、frame_valid、`_create_empty_frame_data`、`_pack_final_data` |
| 训练入口 | `tools/train_vod.py:128-236`；`tools/train_vod_runtime.py` | deterministic/CUDNN、seed、config/runtime receipt；实际训练由 systemd + `tools/run_arm_systemd_nondist.sh` 包装 |
| 损失聚合 | `mmdet3d/models/detectors/base.py:156-240` | `_parse_losses_fused`；`'loss' in _key` 求和；`train_step`/`val_step` |
| NaN guard | `me_rssm/nan_guard.py:1-260` | `NaNGuardCumulativeOptimizerHook`；non-finite loss/grad 跳过；`RSSM_EMPTY_CACHE_EVERY` 诊断 |
| KL scheduler | `mmdet3d/kl_hook.py` | 当前正式配置 `start=end=1.0`（恒等），仅接口保留 |
| 评估 | `mmdet3d/core/evaluation/kitti_utils/eval.py:701-808` | `lap1=.5`, `lap2=.25`；class order `Pedestrian,Cyclist,Car,Truck`；`Overall` 拼接 `mAP3d[:2,:,1]` + `mAP3d[2:4,:,0]` |

## 4. 配置与快照

| 角色 | 主仓配置 / 快照配置 | 关键 resolved 字段 |
|---|---|---|
| 原始 R4Det 全量 | `configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py` | `DGTF`, `Anchor3DHead`, `use_bp/sa/props/msk2d=True`, `freeze_images=True`, `img_rpn_head`/`img_roi_head` present, `use_igdr` default True; bs4; 18e; `load_from=work_dirs/.../epoch_2.pth` |
| 工作区精简 3D | `configs/r4det/TJ4D-R4Det_det3d_2x4_12e.py` | `DGTF`, `ConcatConvFusion`, no 2D heads, no bp/sa/props/msk2d, freeze_images False, bs4, 18e |
| mainline trunk | `/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py` | `MotionAlignedRSSMFusion`, `SGCBAnchor3DHead` decodedkp, `free_nats=1.0`, `bptt=0`, `future_write` on, `use_igdr=False`, seq3, init `pretrained_tj4d.pth` |
| StageA balance8 | `/data/lurui/work_dirs/predpretrain_stageA_v5d_AB_split_balance8_seed0_gpu5_20261223/TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_usez.py` | 3D box off; forecast 2.5, post 1.85, prior .65/RCS4.5; use_prev_z; no H1; 3e |
| StageA-Max | `/data/lurui/work_dirs/predpretrain_stageA_v5d_balance8_max_h1feat_ckpt_seed0_gpu5_20261225/TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_rollout.py`（主仓同名 `configs/r4det/..._balance8_rollout.py`） | forecast 1.5, prior .65/RCS2.0, H1 raw .10/feat .02/ckpt, rollout weight 0, prior checkpoint; 3e |
| StageB PathC v5c | `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_pathC_v5c_18e.py` | forecast 1.8; post .9; prior .5; history channel_rms gate1; aligned sgcb_readout; prior_readout; init StageA v5c ep3 |
| StageB PathC+IGDR | `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_pathC_v5c_igdr_18e.py` | PathC + `use_igdr=True` |
| StageB balance8 Max v2 | `/data/lurui/work_dirs/stageB_v6_readout_balance8init_max_v2_seed0_gpu7_20261225/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_max_v2_18e.py` | balance8 ep3 init; prior_logstd calib .02; use_prev_z/use_logstd/use_prior_sample/separate_cont; history channel_rms gate .5; aligned sgcb_readout; prior_readout; no IGDR |
| StageB Max v6 | `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v6_18e.py`（workdir copy） | StageA-Max init; calib .04; history reliability prior_logstd; aligned gate .5; caps; SGCB gate .01; no IGDR |
| StageB Max v13 | `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_fc120_prior035_18e.py`（workdir copy） | v13: forecast 1.2, prior .35, calib .04, history cell_rms/reliability, aligned gate .5, SGCB gate 0.0/logvar[-10,4]/reg .1, prior_readout cell_rms/caps, IGDR True; load StageA-Max ep3 |
| StageB Max v13-h1rel r20f05 | `/data/lurui/source/r4det_stageB_v6_stageAmax_max_v13_h1rel_r20f05_20261227/configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_18e.py` | v13 + H1 raw .20/feat .05/ckpt + centered reliability (`center=ln .9`, T=.25) on history/aligned；正式 18e active GPU5，03:39Z 2 val；500-iter preflight 为单独目录且已完成 |

- 主仓配置与快照配置可能因运行期复制/同步而有 minor diff；核对运行证据时应以 workdir 的配置副本和 `runtime_receipts/*.json` 的 `config_sha256`/argv 为准。`[CONFIG]`
- 快照目录：现存 `/data/lurui/source/r4det_stageB_v6_stageAmax_max_v13_20261226`、`..._balance8_max_v2_20261225`、`..._stageAmax_max_v6_20261225`、`..._v13_h1rel_r20f05_20261227`；旧 receipt 引用的 `r4det_n3v4_20261206`、`r4det_stageB_v5paths_20261220`、`r4det_stageA_v5d_balance8_max_20261224` 当前不存在（`ls` 证实，属复现风险）。`[CONFIG]/[LOG]`
- 训练 runtime receipt 目录：各 workdir 下 `runtime_receipts/rank_0_pid_*.json`。v13 快照 base/ commit 与 config SHA 见 `docs/training_runs_full.md` §412；PathC/IGDR 见 §406。

## 5. 原始日志与验收证据

| 证据 | 路径 |
|---|---|
| trunk 训练日志 | `/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/20261209_054908.log.json`、`20261210_044734.log.json` |
| PathC v5c | `/data/lurui/work_dirs/stageB_pathC_v5c_seed0_gpu7_20261220/20261220_070151.log.json` |
| PathC+IGDR | `/data/lurui/work_dirs/stageB_pathC_v5c_igdr_seed0_gpu6_20261222/`（多段日志；18 val rows，含重复 train 行） |
| B1 final | `/data/lurui/work_dirs/stageB_final_B1_seed0_gpu5_20261219/` |
| balance8 Max v2 | `/data/lurui/work_dirs/stageB_v6_readout_balance8init_max_v2_seed0_gpu7_20261225/20261225_115853.log.json` |
| StageA-Max Max v6 | `/data/lurui/work_dirs/stageB_v6_readout_stageAmax_max_v6_seed0_gpu5_20261225/20261225_171103.log.json` |
| StageA-Max Max v13 | `/data/lurui/work_dirs/stageB_v6_readout_stageAmax_max_v13_seed0_gpu6_20261226/20261226_165533.log.json` |
| StageA balance8 acceptance | `/data/lurui/work_dirs/stageA_v5d_AB_split_balance8_acceptance_20261223/`（`balance8_ep3_val3.json` 等） |
| StageA-Max acceptance | `/data/lurui/work_dirs/stageA_v5d_balance8_max_h1feat_acceptance_20261225/`（`stageAmax_ep3_acceptance_summary.json`, `REPORT.md`, `driver_run_probe_fix.log`） |
| PathC vs IGDR 终态诊断 | `/data/lurui/work_dirs/stageB_diag_pathC_igdr_ep18_20261226/`；`docs/evidence/pathC_igdr_diagnosis_20261226/REPORT.md` |
| StageB Max v13-h1rel 预检 | `/data/lurui/work_dirs/stageB_v13_h1rel_preflight500_20261227/`、`stageB_v13_h1rel_r20f05_preflight500_20261227/`；`docs/training_runs_full.md` §413 |
| 旧对齐泄漏审计 | `docs/evidence/alignment_leak_audit_20261219/REPORT.md`、`leak_audit.json`；适用于旧 `current_and_state` 配置，不适用于当前 `state_only` |
| 文档总账 | `docs/training_runs_full.md`（尤其 §309, §368, §381, §384, §391, §399-§413）；`docs/todo.md`；`docs/rssm_predictive_pretrain_spec.md`；`docs/rssm_pretrain_arm_spec.md`；`docs/rssm_v1_audit_and_revival_20261211.md`；`docs/rssm_stageA_stageB_next_directions_20261222.md`；`docs/evidence/balance8_handoff_20261224.md` |

## 6. 可复现的只读核查命令

```bash
# 配置解析（重点字段）
/home/lurui/envs/miniforge3/envs/r4det/bin/python - <<'PY'
from mmcv import Config
c = Config.fromfile('configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_fc120_prior035_18e.py')
print(c.model.temporal_fusion)
print(c.model.pts_bbox_head)
PY

# 从原始 log.json 重算 Peak-3
/home/lurui/envs/miniforge3/envs/r4det/bin/python - <<'PY'
import json, glob
key='pts_bbox/KITTI/Overall_3D_moderate'
for d in ['/data/lurui/work_dirs/stageB_pathC_v5c_seed0_gpu7_20261220']:
    rows={}
    for f in glob.glob(d+'/*.log.json'):
        for line in open(f, errors='ignore'):
            try: r=json.loads(line)
            except Exception: continue
            if r.get('mode')=='val' and key in r:
                rows[int(r['epoch'])]=r[key]
    eps=sorted(rows)
    top=sorted(eps, key=lambda e:(rows[e], e), reverse=True)[:3]
    print('Best', max(eps,key=lambda e:(rows[e],e)), rows[max(eps,key=lambda e:(rows[e],e))])
    print('Peak-3', sum(rows[e] for e in top)/3, top)
PY
```

## 6.1 参数规模只读审计（2026-12-27T16:58Z）

```bash
cd /home/lurui/workspace/R4Det
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 python - <<'PY'
import os, tempfile
from mmcv import Config
from mmcv.utils import import_modules_from_strings
from mmdet3d.models import build_model
paths = [
    'configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py',
    '/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py',
    '/data/lurui/work_dirs/stageB_v6_readout_stageAmax_max_v13_seed0_gpu6_20261226/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_fc120_prior035_18e.py',
]
for p in paths:
    tmp = tempfile.mkdtemp(prefix='r4det_param_')
    cfg = Config.fromfile(p)
    if cfg.get('custom_imports'):
        import_modules_from_strings(**cfg.custom_imports)
    cfg.model.mask_save_dir = os.path.join(tmp, 'mask')
    cfg.model.meta_info = dict(figures_path=os.path.join(tmp, 'fig'), project_name='param_audit')
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    print(p, sum(x.numel() for x in model.parameters()))
PY
```

> 仅构建模型、不加载权重/不运行前向；通过临时目录重定向 `mask_save_dir`/`meta_info.figures_path`，不在仓库写文件。结果：official 103.077M、trunk 112.153M、v13 114.430M（分解见 `architecture.md` §9 与主文档 §4.3/§6.2）。

## 7. 当前工作区状态备注（2026-12-28 03:46Z）

- 本次材料工作只创建/更新 `PAPER_MATERIALS.md` 与 `paper_materials/*.md`，未修改任何源码/配置/日志/结果。
- 当前 `HEAD=42b33409b3c5116243344f16ccba0ffe59a18eac`；tracked 工作区 clean；untracked 为材料文档与 `docs/evidence/cleanup_manifest_20261227_*`（其他会话产物，未触碰）。此前记录的 `M mmdet3d/models/fusion_layers/rssm_fusion.py` 已提交/不再存在。
- 2026-12-28 全量 raw audit：695 个 `*.log.json`、418 个 log 目录、372 run 含 train/val、216 含 val、73 个 val≥18、138 ckpt、324 receipt 目录；active 3 run（GPU5 h1rel / GPU6 v13 / GPU7 v2）与 StageA-Max 验收 JSON、数据 pkl、checkpoint 依赖和源码快照均已直接核对，详见 `training_audit.md`。
- `docs/training_runs_full.md` 与 `docs/todo.md` 仅作次级参考；论文引用的最新代码/结果以 raw log/config/receipt 与最终 freeze 的 commit/快照为准。
