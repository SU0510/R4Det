# 论文创新点 ↔ 代码映射表（写作查证用）

> 生成：2026-11-18，分支 `codex/q-quality-screen`，纯静态阅读。
> 证据等级：**[verified-code]** / **[inferred]** / **[uncertain]**。
> "论文叙事名称"列全部为**从 config 类名与训练记录措辞归纳（非论文原文）**。
> 行号约定：`R4Det.py` = mmdet3d/models/detectors/R4Det.py；`rssm_fusion.py` = mmdet3d/models/fusion_layers/rssm_fusion.py；`anchor3d_head.py` = mmdet3d/models/dense_heads/anchor3d_head.py。

---

## 表 1：论文候选创新点/机制 → 代码位置

| 论文叙事名称（归纳） | 代码位置（文件:行） | 关键形状/超参 | 引用它的 config | 状态 | 证据等级 |
|---|---|---|---|---|---|
| Motion-Aligned RSSM（主线时序模块） | rssm_fusion.py:516-917（类）；ConvGRUCell :13-61；对齐 init :699-727；forward :789-917 | h/z 均 (B,256,216,248)；latent_dim=256；hidden(encoder)=128；free_nats=1.0（逐元素）；kl_scale ramp 0→1；align_kernel=3；deform_groups=1；align_z_state=True | `MotionAlignedRSSMFusion`：configs/r4det 27 处 + 两条主线（mask_v2 dump:261-277、m24e dump:211-227） | **现役主线** | [verified-code] |
| RSSM 状态复位/有效性语义 | rssm_fusion.py:294-312；R4Det.py:2018-2019,2038-2039,1786-1796；TJ4D_dataset.py:322-385 | reset_state 每 step/每测试序列；reset_for_samples 置零无效样本；is_prev_frame_valid 由 image_idx 连续性决定 | 全部 RSSM config | 现役 | [verified-code] |
| BPTT0 梯度截断（bounded burn-in） | R4Det.py:2021-2067（划分）；rssm_fusion.py:907-912（detach 写回） | rssm_bptt_steps=0 → burn_in=2，历史 no_grad+detach；BPTT1 时 grad 段 detach_state=False 且 history loss 平均 :2140-2160 | 两条主线均为 0；bptt1 变体 config 多个 | 现役（BPTT0） | [verified-code] |
| reparameterization 采样（训练）/均值（推理） | rssm_fusion.py:320-325,884；R4Det.py:1389-1390 | 训练 deterministic=False → 采样；验证 z=μ_q。**类 docstring（:79-82）与此不符** | 两条主线 | 现役 | [verified-code] |
| 自由比特 KL（free-bits） | rssm_fusion.py:353-357 | **逐元素 clamp min=1.0 nat**；stat_clamped_ratio :363 | 两条主线 free_nats=1.0 | 现役 | [verified-code] |
| KL ramp（KLScaleSchedulerHook） | mmdet3d/core/hook/kl_scale_scheduler.py:13-61；mask_v2 用 mmdet3d/kl_hook.py（**仅存在于分支 codex/official-parity-20261105**，commit b7037d6）。**2026-11-19 补充：实验快照树内该文件存在（在跑实验均不受影响）；实验代码已定版 tag `paper-mainline/laca-sgcb-20261119`，见 repro_anchors.md** | ep0→8（mask_v2）/ ep0→10（matched）线性 0→1 | 两条主线 custom_hooks | 现役；本分支缺 kl_hook.py | [verified-code] |
| recon（自重建）辅助损失 | rssm_fusion.py:900（decoder :207-224）；R4Det.py:1454-1455,2169 | MSE(decoder([h,z]), RSSM 前融合 BEV)，权重 1 | 两条主线 | 现役 | [verified-code] |
| KL balancing（Dreamer 式 dyn/rep）+ per-cell free-bits + next-frame predictor | rssm_fusion.py:2251-2585（kl_loss :2343-2424；pred :2520-2548） | β_dyn=1.0, β_rep=0.1, free_nats_per_cell=1.0, pred_weight；**BPTT0 下 pred 支路死梯度**（§208.8） | configs/r4det/…balanced_pred*.py（BalanceV1 臂） | 历史实验臂（判负） | [verified-code] |
| Innovation posterior（obs_prior 残差条件化） | rssm_fusion.py:2065-2247（μ_q=μ_p+posterior_mu([h,e−sg(e_hat)]) :2204-2211） | obs_pred_loss_weight=0.05 默认 | configs/r4det/…_mai.py（MAI 臂） | 历史实验臂 | [verified-code] |
| 低维 latent 世界模型（LowDim） | rssm_fusion.py:1204-2061；latent_loss_is_primary=True :1388 | latent 16×16×32（latent_size=(16,16), latent_dim=32 默认）；future_loss_weight/recon_loss_weight | configs/r4det/…lowdim_z*.py 6 个变体 | 历史实验臂 | [verified-code] |
| 确定性/固定噪声/仅后验消融 | rssm_fusion.py:921-1042 / 1046-1058 / 1062-1200 | z≡μ_q（可加 posterior_noise_std=0.1） | configs/r4det 各 1 处（deterministic/bptt_learnable_std 系） | 历史实验臂 | [verified-code] |
| Doppler 运动证据链（velocity_bev 画布） | me_rssm/radar_motion_chain.py:66,127（pillar/scatter 子类）；通道注释 :86-95（7 通道：vx,vy,v_mean,|v_mean|,v_std,snr,occupancy） | 7 通道画布，avg-pool+transpose 到特征网格（rssm_fusion.py:754-786） | me_rssm/configs 2 处（RadarPillarFeatureNetMotion+PointPillarsScatterMotion） | 历史实验臂（被 ME/MCI/DC/EID 复用） | [verified-code] |
| Doppler action 注入 GRU | rssm_fusion.py:630-643（doppler_encoder）、:803-841（注入）；modality_bus.py:44 | action_dim>0 且 use_doppler_action=True 才建；末层零初始化 | 仅 me_rssm 实验臂 config | 历史实验臂 | [verified-code] |
| 观测有效性条件增益（C1） | me_rssm/validity_gain_rssm.py:121-268+ | g_t 重标定 posterior 校正 | 仅 me_rssm/configs/…c1valid.py | 历史实验臂 | [verified-code] |
| PPR（Predictive Prior Readout） | me_rssm/prior_readout_rssm.py:47-；残差读 h_t/μ_p | residual_scale 固定 RMS | configs/r4det/…prior_readout.py | 历史实验臂 | [verified-code] |
| 严格因果 prior（WM-1） | me_rssm/strict_prior_readout_rssm.py:34-48；**物理删除对齐模块** | align_* 置 None；tests/test_strict_prior_readout_rssm.py:35-50 断言 | configs/r4det/…strict_prior_readout_20261101.py | 历史实验臂（判负） | [verified-code] |
| KL-balanced PPR / Balance+PPR / posterior-δ 读出 | me_rssm/balanced_prior_readout_rssm.py:32；balanced_predictive_prior_readout_rssm.py:36；posterior_delta_readout_rssm.py:44 | 继承链见各文件 | configs/r4det 各 1 处 | 历史实验臂（判负） | [verified-code] |
| 观测缺失/丢弃预测（DP/MP） | me_rssm/drop_pred_rssm.py:66；missing_obs_rssm.py:67 | obs_drop_prob 训练期丢弃；missing_base∈{prev,zeros,off} | configs/r4det/…drop_pred.py、…missing_obs.py | 历史实验臂 | [verified-code] |
| WM-2 紧凑世界模型（lagged action） | me_rssm/compact_action_rssm.py:148+；latent_loss_is_primary :152 | 16×16 latent；action_scale=5.0 | configs/r4det/…wm2_compact_action_20261102.py | 历史实验臂 | [verified-code] |
| DC-RSSM-1/2（物理证据场 / ego-warp） | me_rssm/evidence_field_rssm.py:95；ego_warp_rssm.py:108 | 零参数证据场 + 解析 ego 求解（静置阈值 tau_s 等） | 仅 me_rssm/configs/…dcrssm1.py、…dcrssm2.py | 历史实验臂 | [verified-code] |
| MCI（Doppler 条件 predict + 门控 correct） | me_rssm/mci_rssm.py:104 | 继承 MAI；_z_intervention 探针钩子 :106-110 | 仅 me_rssm/configs/…mci*.py（+7 个 abl config） | 历史实验臂 | [verified-code] |
| 语义读出 Candidate A（z→cls 残差） | me_rssm/semantic_readout_rssm.py:90+；接线 R4Det.py:1187-1208,1513-1523 | cls_readout_mode∈{per_class_slot,anchor_slot}；layout [anchor*num_classes+class]（anchor3d_head.py:302-321） | 仅 me_rssm/configs/…semreadout.py 等 | 历史实验臂 | [verified-code] |
| ME-RSSM（第一代运动证据） | me_rssm/motion_evidence_rssm.py:71 | Doppler 进 transition + 可靠性门控观测模型 | 仅 me_rssm/configs/TJ4D-R4Det_me_rssm_N4_24e_*.py | 历史实验臂 | [verified-code] |
| GP-MSF（几何配对多尺度融合） | mmdet3d/models/fusion_layers/geometry_multiscale_fusion.py:121,167,941；接线 R4Det.py:1324-1341 | accepts_geometry_sources=True；radar 三级 0.32/0.64/1.28 + 图像 P2/P3/P4；**步进 0 步与 ConcatConv bitwise 等价**（模块 docstring） | 仅 me_rssm/configs/…gpmsf*.py | 历史实验臂 | [verified-code] |
| 可靠性门控前端融合 | me_rssm/reliability_fusion_rssm.py:45；接线 R4Det.py:1342-1349 | accepts_obs_valid=True | 仅 me_rssm/configs/…relfusion.py | 历史实验臂 | [verified-code] |
| EID（Echo-Identity Disentanglement，现役 prereg 臂） | me_rssm/eid/__init__.py:56,266,296；manager.py:40；config configs/r4det/…writeback_eid.py:14-28 | tau_static=1.0, lam=0.8, s0=0.1, w_ident=0.1, delta_t=0.0945；field (B,3,H,W)=[S,D,C] | writeback_eid.py（未跟踪） | **实验臂（prereg）；依赖外部快照树 /data/lurui/source/r4det_e271dbe_writeback_20261113，本分支 R4Det.py 无 eid 接线** | [verified-code（缺口本身）] |
| Writeback concat 读出（§222 P1） | 快照树 rssm_fusion.py:1066-1105（MotionAlignedWritebackConcatRSSMFusion） | conv1x1(concat[z_proj,feat]) [I|I] 恒等初始化 | 快照树 configs/r4det/…writeback_concat.py | 实验臂（快照树内） | [verified-code] |
| Object-Query RSSM / Object-BEV RSSM | me_rssm/object_query/{state,aggregation,detector,head}.py；me_rssm/object_bev/{state,bank,geometry,detector}.py | object 级 RSSM 状态（query 生命周期由 caller 管） | me_rssm/configs/TJ4D-R4Det_object_query_rssm.py 等 | 历史实验臂 | [verified-code] |
| Box-Query 筛查协议（非 RSSM 机制） | mmdet3d/models/detectors/box_query_r4det.py:19-103；me_rssm/box_query/*.py | 冻结基线 + GT-free 几何假设读出 | me_rssm/configs/TJ4D-box_query_v1.py 等 | 筛查工具/历史 | [verified-code] |
| GRU 时序基线（matched-GRU 对照） | mmdet3d/models/fusion_layers/temporal_r4det_fusion.py:10,123,170 | TemporalDeformableFusionBaseline：deform 对齐 + 门控卷积，无随机状态无 KL | configs/r4det 7 处（…_temporal_baseline.py） | 现役对照线 | [verified-code] |
| IoU 质量分支（matched 24e 头） | anchor3d_head.py:122,126-134,457,724-729；iou3d_quality.py:42,59；分数融合 get_bboxes_single:1494-1502 | use_iou_branch=True（matched dump）；legacy_centerness 目标 | matched 24e 链 | 历史基线配方 | [verified-code] |
| 三 seed 基线统计（§194 RSSM−GRU） | tests/test_rssm_paper_evidence.py:13-19 | mean −0.12978, std 1.947008923657, t95 [−4.9664,4.7069] | —— | 已冻结 | [verified-code] |

---

## 表 2：config → model 组件解析（两条主线各一张）

### 表 2-A：official_parity mask_v2（§208 现役）

权威 config：`/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py`（merged dump；源文件在分支 codex/official-parity-20261105）。`type`→类→行号均为 [verified-code]（本分支文件）；dump 行号为 mask_v2 dump。

| model 键 | type | 类→文件:行 | 关键参数 |
|---|---|---|---|
| —（顶层） | R4Det | R4Det.py:395 | seq_len=3, rssm_bptt_steps=0, use_backward_projection=False, freeze_images=True, use_sa_radarnet=True, use_msk2d_supervision=True（dump:72-522）；`use_igdr=False` 是无效键（无对应参数，见下行与 factbook §6-5；**2026-11-19 范围修正：仅 workspace 分支如此，实验树中该参数真实存在且显式 False ⇒ IGDR 不构建，见 factbook §6 顶部**） |
| img_backbone | ResNet | mmdet/mmcv 内置 | depth50 caffe, frozen_stages=1, BN 冻（dump:153-161） |
| img_neck | FPN | mmdet 内置 | [256,512,1024,2048]→256, num_outs=5（dump:162-167） |
| depth_net | GeometryDepth_Net | mmdet3d/models/img2bev/forward_projection/GeometryDepth_Net.py | input_channels=1280, numC_Trans=256, cam_channels=33, use_radar_depth=True（dump:184-211） |
| img_view_transformer | ViewTransformerLSS | mmdet3d/models/img2bev/forward_projection/ViewTransformerLSS.py:19 | downsample=8, dbound 72 bins（dump:168-183） |
| rangeview_foreground | MRF3Net | mmdet3d/models/necks/MRF3Net.py | 256→1, thre 0.95/0.7（dump:212-220） |
| pts_voxel_layer | — | mmcv VoxelGenerator | 0.16³? 平面 0.16×0.16×6.0, max 10 点/柱, (16000,40000) 柱（dump:221-225） |
| pts_voxel_encoder | RadarPillarFeatureNet | mmdet3d/models/voxel_encoders/pillar_encoder.py:447 | in 6（+3+2+2=13 装饰后）→64, with_velocity_snr_center=True（dump:226-234） |
| pts_middle_encoder | PointPillarsScatter | mmdet3d 内置 | 64→[496,432]（dump:235-236） |
| pts_backbone | SECOND | mmdet3d 内置 | [3,5,5]/[2,2,2]/[64,128,256]（dump:237-242） |
| pts_neck | SECONDFPN | mmdet3d 内置 | upsample [1,2,4]→out [128,128,128] concat 384（dump:243-247） |
| RCFusion | Cross_Modal_Fusion | mmdet3d/models/necks/BEVCross_modal_attention.py | 256+384→256 k3（dump:248-253） |
| proposal_layer | FRPN | mmdet3d/models/img2bev/forward_projection/BEV_FRPN.py | 256, mask_thre 0.4, loss 0.1（dump:254-260） |
| temporal_fusion | MotionAlignedRSSMFusion | rssm_fusion.py:516 | 全参见表 1 第一行（dump:261-277） |
| backward_projection | BackwardProjection | mmdet3d/models/img2bev/backward_projection/backward_projection.py | **配置存在但 use_backward_projection=False 不构建**（dump:84,278-384；R4Det.py:590-591） |
| img_rpn_head | RPNHead | mmdet 内置 | 256, strides [4,8,16,32,64]（dump:102-117） |
| img_roi_head | StandardRoIHead(+FCNMaskHead) | mmdet 内置 | bbox 4 类 + mask 4 类（dump:118-151） |
| pts_bbox_head | Anchor3DHead | anchor3d_head.py:18 | 4 类, 4 sizes×2 rot=8 anchors, cls_out=32, Focal α.25 γ2, SmoothL1 β=1/9 ×2, dir CE ×0.2（dump:385-416） |
| custom_hooks | KLScaleSchedulerHook | core/hook/kl_scale_scheduler.py:13（本分支）或 mmdet3d/kl_hook.py（分支） | ep0→8 0→1（dump:1134-1141） |
| optimizer | AdamW | mmcv | lr 2e-4, wd 0.01, GA2×bs2×3GPU=12（dump:1022-1038）；paramwise ifgd_* 为死键（factbook §6-6） |
| (隐含) igdr_fusion | IGDRModule | R4Det.py:290,655-658；前向 R4Det.py:2275-2291 | mask_v2 因 with_rpn/with_roi_head 为真而**被构建**；`use_igdr=False` 键无对应参数、被吞掉；实际是否注入取决于 2D instance features 是否非空（factbook §6-5） [verified-code（链路）]/[uncertain（运行时频率）]。**2026-11-19 关闭 [uncertain]：实验树 R4Det.py:651 `build_igdr = use_igdr and with_rpn and with_roi_head`，config `use_igdr=False` ⇒ 模块不构建、确定不注入（mask_v2 基线与 2×2 四臂一致）** |

### 表 2-B：matched 24e 三 seed 基线（§174）

权威 config：`/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py`（merged dump，SHA256 0c6b1799…）。repo 源链：`TJ4D-R4Det_fgfull_N3_…_bptt0.py` → `_no2d_igdr_bptt0.py` → `_no2d_igdr.py`（img_rpn_head=None, img_roi_head=None）→ `TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head.py`（其 `_base_` 指 me_rssm/configs，见下注）。

| model 键 | type | 类→文件:行 | 关键参数（与 mask_v2 的差异加粗） |
|---|---|---|---|
| —（顶层） | R4Det | R4Det.py:395 | seq_len=3, rssm_bptt_steps=0, use_igdr（无此键）, **use_sa_radarnet=False, use_radar_depth=False, freeze_images=False**（m24e dump:19-42） |
| img_backbone / img_neck | 同上 | 同上 | 同上，但参与训练 |
| depth_net | GeometryDepth_Net | 同上 | **use_radar_depth=False；depth 三项 loss 全 0**（m24e dump:136,152-161） |
| rangeview_foreground | MRF3Net | 同上 | 同左（input 256→1） |
| pts_voxel_encoder | RadarPillarFeatureNet | pillar_encoder.py:447 | **in_channels=5**（m24e dump:178） |
| RCFusion | **ConcatConvFusion** | mmdet3d/models/fusion_layers/concat_conv_fusion.py | 256+384→256 k3（m24e dump:197-203） |
| proposal_layer | FRPN | BEV_FRPN.py | **loss_weight=1.0**（m24e dump:210） |
| temporal_fusion | MotionAlignedRSSMFusion | rssm_fusion.py:516 | 与 mask_v2 **逐参数相同**（m24e dump:211-227） |
| backward_projection | 无 | —— | 顶层 False 且配置块缺失 |
| img_rpn_head / img_roi_head | **None** | —— | 2D 分支与 IGDR 不建（m24e dump:383-385；igdr 条件 R4Det.py:655-658） |
| pts_bbox_head | Anchor3DHead | anchor3d_head.py:18 | **6 sizes×2 rot=12 anchors, cls_out=48；use_iou_branch=True（conv_iou :457）；anchor_class_mapping=[0,0,0,1,2,3]；ignore_dir_classes=[0]；norm GN(32)**（m24e dump:229-260） |
| custom_hooks | KLScaleSchedulerHook | mmdet3d/core/hook/kl_scale_scheduler.py:13 | ep0→10 0→1（m24e dump:836-843） |
| optimizer | AdamW | mmcv | **lr 1.5e-4**, 24e, 无 paramwise（m24e dump:819-828） |

注：`TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head.py` 的 `_base_` 为 `['../../me_rssm/configs/…']` 形式的跨目录引用（grep 结果），具体文件已存在（me_rssm/configs/ 下），config 链可解析 [verified-code（存在性）]；其完整展开以 merged dump 为准。

---

## 表 3：张量形状关键断点

| 断点 | 形状 | 依据 | 等级 |
|---|---|---|---|
| radar 点输入 | 每帧点数不定，5/6 维/点（use_dim=[0,1,2,3,5]，load_dim=8） | dump:526-528；pillar_encoder.py:534-563 | [verified-code] |
| pillar 化 | voxel 0.16×0.16×6.0，max 10 点/柱；PFN 输入 13 维（+3 cluster,+2 center,+2 vel/snr） | dump:221-234；pillar_encoder.py:491-498 | [verified-code] |
| radar scatter canvas | [B,64,496,432]（0.16 m；x 432 列 × y 496 行） | dump:236；geometry_multiscale_fusion.py:47 DEFAULT_RADAR_BASE_SHAPE=(496,432) | [verified-code] |
| radar BEV（SECONDFPN 后） | [B,384,248,216]（=rad_channels 384） | dump:57,243-247；Cross_Modal_Fusion rad_channels=384 | [inferred]（拼接行为由 mmdet3d SECONDFPN 决定） |
| 深度分布 | 72 bins @ 60×80（dbound [1,73,1]，downsample 8） | dump:174,196 | [verified-code]（bin 数）/ [inferred]（60×80） |
| camera BEV（LSS 后） | [B,256,216,248,1] → fold → [B,256,216,248] → permute [B,256,248,216] | R4Det.py:1256-1258；height_fold.py:4-19 | [inferred]（permute 顺序无断言） |
| 融合 BEV（RSSM 输入） | **[B,256,216,248]**（assert bev_h_=216, bev_w_=248） | R4Det.py:1353-1355 | [verified-code] |
| RSSM h_t / z_t | [B,256,216,248]（out_channels=latent_dim=256） | rssm_fusion.py:848-851 | [verified-code] |
| RSSM recon / 输出 | [B,256,216,248]（decoder 512→128→256；output_proj 256→256） | rssm_fusion.py:207-224,233-238,900-904 | [verified-code] |
| 头输入 pts_feats | [B,256,248,216]（末次 permute） | R4Det.py:1506 | [verified-code] |
| anchor/cls 通道 | mask_v2：8 anchors/格 → conv_cls 32、conv_reg 64（8×8 code）、conv_dir 16；matched：12 anchors/格 → 48/96/24（+conv_iou 12 或 48） | anchor3d_head.py:434,449-456；dump anchor sizes | [verified-code]（通道公式）/ [inferred]（具体 out 通道由 conv 构造行推出） |
| KL 尺度 | 逐元素 KL，free_nats=1.0；per-cell 版（Balanced）单 cell 256 通道和≈13 nats/元素 | rssm_fusion.py:347-357,2383-2388 | [verified-code] |
| EID 场 | [B,3,H,W]=[S,D,C]，与 BEV 同网格；画布 7 通道 | me_rssm/eid/__init__.py:56-260 | [verified-code] |
| 低维 latent（LowDim/WM-2） | (16,16)×32 | rssm_fusion.py:1214-1219；compact_action_rssm.py:148-170 | [verified-code]（默认参数） |
| 显式形状断言的测试 | tests/test_dataflow_contracts.py:119（对齐恒等）；tests/test_rssm_quality_readout.py:245（context (2,16,4,5)）；me_rssm/sanity/test_grad_paths.py:129-135（detach 语义）；me_rssm/eid/test_eid_invariants.py:74-222（10 条不变量） | —— | [verified-code] |

---

## 表 4：测试佐证清单（只读）

| 测试文件 | 断言要点 |
|---|---|
| tests/test_dataflow_contracts.py | :119 对齐层初始为恒等形变（offset 全零）；:52 BDA 增强下点/框/投影共享同一变换；:372-419 2D mask 裁剪与标签；:441 bev_semantic_mask (20,20) |
| tests/test_rssm_quality_readout.py | :52/:67 零初始化残差下 RSSM context 不改变 qonly 输出；:93 fusion→head 转置规范且 context detach；:117/:221 RSSM context detach 但投影层有梯度；:221-245 MotionAligned 发布 detach 的 h/z context，形状 (2,16,4,5) |
| tests/test_strict_prior_readout_rssm.py | :35 对齐模块物理缺席；:43/:50 helper 与 recurrent prior/PPR 输出不看当前帧特征（严格因果） |
| tests/test_rssm_paper_evidence.py | :13-19 三 seed 区间统计冻结（RSSM−GRU −0.12978±1.9470，t95 [−4.9664,4.7069]，正/负 1/2）；:28 无效 seed fail-closed；:40 NaN 诊断不静默丢弃；:47 原始 log 篡改拒绝 |
| me_rssm/sanity/test_grad_paths.py | G1 参数梯度存活；G2 Doppler canvas/相机特征 detach（:124-125）；G3 detach_state=True/False 的 h/z requires_grad 语义（:129-135）；G4 anchor-slot 散射图（§208.8 相关死梯度防线） |
| me_rssm/sanity/test_state_init.py | （script 式断言）状态初始化/复位语义 |
| me_rssm/eid/test_eid_invariants.py | T-eid-1 零残差 bitwise 恒等；T-eid-2 首次 backward 解锁；T-eid-3 ego shift 方向；T-eid-4 ego 求解精度；T-eid-5 目标划分；T-eid-6 shuffle 边缘分布；T-eid-7 fail-closed；T-eid-8 辅助头 CE；T-eid-9 三帧场景；T-eid-10 reset/burn-in |
| me_rssm/eid/test_eid_wiring.py | T-wire-1..7：源码契约钉在外部快照 `SNAP='/data/lurui/source/r4det_e271dbe_writeback_20261113'`（:31）——**本分支跑不了该测试的源码契约项** |
| me_rssm/sanity/test_doppler_action_injection.py | Doppler action 注入路径（零初始化末层 → 初始等价零 action） |
| me_rssm/sanity/test_validity_gain_rssm.py | C1 有效性增益臂的梯度/数值语义 |
| me_rssm/sanity/test_semantic_readout_rssm.py | Candidate A 的 cls 残差布局与监督 |
| me_rssm/sanity/test_mci_rssm.py、test_posterior_delta_readout_rssm.py、test_balanced_*_readout_rssm.py 等 | 各实验臂 smoke/契约（每臂一个，结构同型） |
| me_rssm/sanity/test_equivalence.py、test_config_build.py、test_fgfull_config.py、test_mci_config_build.py | script 式断言：config 构建/臂等价性（无 pytest 函数） |
| tests/test_height_fold.py | fold_height 'mean'/'channel' 在 Z=1 时等价（height_fold.py:19 注释引用） |
| tests/test_probe_dense_head_contract.py、tests/test_pre_nms_*.py | 头契约/Pre-NMS 排序与召回分析（probe4/5/6 线） |

---

## 审计局限（静态阅读边界）

- 未执行任何模型代码；所有"运行时会怎样"（BN 在混合 batch 的行为、DDP 下 find_unused_parameters 的实际效果、mask_v2 test_mode=False 的数值影响）标为 [inferred]/[uncertain]。
- mmdet/mmcv 内置模块（ResNet/FPN/SECOND/SECONDFPN/PointPillarsScatter/RPN/StandardRoIHead/NMS）未逐行审读，行为按 mmdet3d 通用实现推断。
- 外部路径（/data/lurui/work_dirs/、/data/lurui/source/）的文件只读用于锚定 config；这些文件不属于本仓库版本控制。
- **2026-11-19 补充（重要）**：本表所有行号基于 workspace 分支 `codex/q-quality-screen` 的静态阅读；实测实验代码运行于快照树 `/data/lurui/source/r4det_laca_sgcb_20261105` 等（HEAD `7e2aeec` + 未提交改动），与 workspace 存在漂移（如 `use_igdr` 参数、`kl_hook.py`、`me_rssm/sgcb` 包仅实验树/其 tag 中有）。**论文方法事实以定版 tag `paper-mainline/laca-sgcb-20261119` / `paper-mainline/writeback-eid-20261119` 为权威锚点**，见 `docs/paper_audit/repro_anchors.md`。
