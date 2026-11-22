# R4Det + RSSM 研究事实底稿（代码侧审计）

> 生成：2026-11-18，审计分支 `codex/q-quality-screen`，纯静态代码阅读（未执行任何模型/训练代码）。
> 证据等级：**[verified-code]** = 直接从代码/config 读出；**[inferred]** = 代码+config 推断；**[uncertain]** = 无法确认。
> 所有行号基于本分支工作区文件；引用外部 work_dir 快照与 git 分支的地方单独注明路径。

---

## 0. 两条主线 config 的身份认定

| 线 | 训练记录 | 来源 config | 权威证据文件 |
|---|---|---|---|
| **matched 24e 基线（§174）** | 三 seed 论文基准，ep12–16 Overall_3D_moderate 37.8594±0.8128 | `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py`（本仓库，源码链完整） | work_dir 内 merged dump：`/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py`（1143 行，自包含；SHA256 `0c6b1799…e9330` 由 §174 证据 JSON `docs/evidence/n3_three_seed_baseline_20261029.json` 记录） |
| **official_parity mask_v2 现役线（§208）** | 18e 工作线，ep12–16 44.2573、峰值 45.0920@ep13 | `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py` —— **本仓库不存在**，只在 git 分支 `codex/official-parity-20261105`（提交 b7037d6 引入） | work_dir 内 merged dump：`/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py`（1143 行自包含）+ launch 快照 `launch_config.py`（114 行，含 `_base_ = './TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py'`） |

[verified-code] 两个 merged dump 都已全文读取；两者差异逐行 diff 见 §3。
[uncertain] "mask_v2" 这个名字在 config 文件/字段中并不出现（config 内无该字符串）；它出现在训练记录的工作目录名 `official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105` 与 §208 文字中。它对应哪一组 config 字段的"v2"（推测为 2D mask 监督协议 VLSAM/detectron2 segmentation 版本）没有代码级定义。**归因（推断，非论文原文）**。

---

## 1. 架构总览

一句话：R4Det 是 camera+4D radar 双流 BEV 检测器——camera 流经 ResNet50-FPN → 几何深度网（GeometryDepth_Net，radar 辅助深度）→ LSS lift-splat 得到 216×248 的图像 BEV；radar 流经 0.16 m pillar 化 → PointPillarsScatter → SECOND/SECONDFPN 得到 384 通道 radar BEV；两路 BEV 由 Cross_Modal_Fusion（mask_v2 线）或 ConcatConvFusion（matched 线）融合成 256 通道 BEV，再逐帧送入 **MotionAlignedRSSMFusion**（deformable 对齐 + ConvGRU + 先验/后验的 RSSM 时序模块），输出 `output_proj(z_t)+feat` 残差回写到 BEV，最后 Anchor3DHead 出 3D 框 + 旋转 NMS。RSSM 的介入点在"跨模态融合之后、检测头之前"，对每一帧 BEV 特征做一次 recurrent 更新（filtering 模式）。

组件表（以 mask_v2 merged dump 为准；括号内为 dump 行号）：

| 组件 | config type | 类定义位置 | 关键超参 |
|---|---|---|---|
| detector | `R4Det` (dump:73) | mmdet3d/models/detectors/R4Det.py:395 | seq_len=3, rssm_bptt_steps=0, use_backward_projection=False (dump:84,515-517)；`use_igdr=False` 为无效键（见 §6-5，IGDR 静态链路存在；**2026-11-19 范围修正：仅 workspace 分支如此，实验树中该参数真实存在且显式 False ⇒ IGDR 不构建，见 §6 顶部**） |
| img_backbone | `ResNet` depth 50 (dump:153-161) | mmdet 模块 | caffe style, frozen_stages=1, BN frozen；freeze_images=True → 整个图像 backbone+neck+depth 冻结（R4Det.py:855-866, dump:87） |
| img_neck | `FPN` (dump:162-167) | mmdet 模块 | in [256,512,1024,2048]→256, num_outs=5 |
| depth_net | `GeometryDepth_Net` (dump:184-211) | mmdet3d/models/img2bev/forward_projection/GeometryDepth_Net.py | input_channels=1280（5×256 拼接），numC_Trans=256，cam_channels=33，use_radar_depth=True，dbound=[1,73,1]→72 depth bins [verified-code]（dump:184-211） |
| img_view_transformer | `ViewTransformerLSS` (dump:168-183) | mmdet3d/models/img2bev/forward_projection/ViewTransformerLSS.py:19 | downsample=8 → 深度图 60×80 |
| rangeview_foreground | `MRF3Net` (dump:212-220) | mmdet3d/models/necks/MRF3Net.py | input 256→1 通道 logit，mask_thre_train=0.95/test=0.7 |
| pts_voxel_layer | — (dump:221-225) | — | voxel 0.16×0.16×6.0，max_num_points=10，max_voxels (16000,40000) |
| pts_voxel_encoder | `RadarPillarFeatureNet` (dump:226-234) | mmdet3d/models/voxel_encoders/pillar_encoder.py:447 | in_channels=6（matched 线为 5），with_velocity_snr_center=True；实际 PFN 输入 = 6+3(cluster)+2(voxel center)+2(vel/snr center)=13 [verified-code]（pillar_encoder.py:491-498） |
| pts_middle_encoder | `PointPillarsScatter` (dump:235-236) | mmdet3d 内置 | in 64 → output_shape [496,432]（0.16 m 网格） |
| pts_backbone | `SECOND` (dump:237-242) | mmdet3d 内置 | layer_nums [3,5,5]，strides [2,2,2]，out [64,128,256] → 三级 0.32/0.64/1.28 m [inferred]（GP-MSF 文档同口径，geometry_multiscale_fusion.py:44-47） |
| pts_neck | `SECONDFPN` (dump:243-247) | mmdet3d 内置 | in [64,128,256]，upsample [1,2,4]，out [128,128,128] → concat 384 = rad_channels [inferred]（mmdet3d SECONDFPN 拼接行为） |
| RCFusion | `Cross_Modal_Fusion` (dump:248-253) | mmdet3d/models/necks/BEVCross_modal_attention.py | img 256 + rad 384 → 256，kernel 3（matched 线为 `ConcatConvFusion`，mmdet3d/models/fusion_layers/concat_conv_fusion.py） |
| proposal_layer | `FRPN` (dump:254-260) | mmdet3d/models/img2bev/forward_projection/BEV_FRPN.py | in 256，mask_thre 0.4，loss_weight 0.1（matched 线 1.0） |
| temporal_fusion | `MotionAlignedRSSMFusion` (dump:261-277) | mmdet3d/models/fusion_layers/rssm_fusion.py:516 | 见 §4，两条线完全一致 [verified-code]（m24e dump:211-227 与 mask_v2 dump:261-277 逐参数相同） |
| backward_projection | `BackwardProjection` (dump:278-384) | mmdet3d/models/img2bev/backward_projection/backward_projection.py | 配置存在但 `use_backward_projection=False` → 不构建（R4Det.py:590-591）。两条线都关闭 [verified-code]（mask_v2 dump:84；m24e dump:19） |
| pts_bbox_head | `Anchor3DHead` (dump:385-416) | mmdet3d/models/dense_heads/anchor3d_head.py:18 | mask_v2：4 sizes×2 rot=8 anchors/格；matched：6 sizes×2 rot=12 anchors/格 + use_iou_branch=True |
| (mask_v2 only) img_rpn_head / img_roi_head | `RPNHead` / `StandardRoIHead`+`FCNMaskHead` (dump:102-151) | mmdet 模块 | 2D RPN+RoI+mask 分支，为 VLSAM mask 监督服务；matched 线 = None（m24e dump:383-385） |
| (mask_v2 only) SRP painting | — | R4Det.py:812-822（构建）、1283-1316（前向） | use_sa_radarnet=True：图像上下文按深度反投影"画"回 radar pillar 网格，经 adaptive_collapse_conv(8×256→384) 与 PaintBEVFusion(768→384→384) 融入 radar BEV [verified-code]。matched 线 use_sa_radarnet=False（m24e dump:42） |

---

## 2. 端到端数据流（编号步骤，形状尽量标注）

约定：B=batch（训练 bs2×GA2 有效 batch 12，dump:743,1035-1038）；H_bev=216（x 方向格数）、W_bev=248（y 方向格数）——**注意代码里 `bev_h_=216, bev_w_=248` 分别对应 xbound 216 格与 ybound 248 格** [verified-code]（dump:54-55,71 与 dump:12-15 换算一致）。

序列输入构造（训练/测试同构）：
1. **数据集** `TJ4DDataset.__getitem__`（mmdet3d/datasets/TJ4D_dataset.py:322-385）：按 `image_idx` 连续性构造 old→new 的 seq_len=3 帧序列，`is_prev_frame_valid` 逐帧写入 meta（:340-350）；断档帧填空占位并把更早帧全部置 invalid（:373-379）。radar 点 load_dim=8、use_dim=[0,1,2,3,5]（5 维，dump:526-528）→ 每帧点数不定（TJ4D 4D radar）。
2. **forward_train**（R4Det.py:1957-2019）：img=[B,3,C,480,640]（:1972）；每步开始 `temporal_fusion.reset_state()`（:2018-2019）。
3. **BPTT 划分**（:2021-2040）：history_steps=2；`grad_steps=min(rssm_bptt_steps,2)`，BPTT0→0，burn_in=2；两帧历史在 `torch.no_grad()` 下跑 `extract_feat(feat_or_dict=0)`（:2032-2037），无效样本 `reset_for_samples`（:2038-2039）。**BPTT0 的全部历史帧既无梯度、状态也 detach 存储。**

单帧 `extract_feat`（R4Det.py:1210-1552，历史帧 feat_or_dict=0 提前 return :1461-1462）：
4. **图像流**：ResNet50+FPN → 5 级各 256 通道（:1239，extract_img_feat:1161-1183）。
5. **深度网**：5 级特征双线性对齐到 1/8 分辨率拼成 1280 通道（:1249-1252），`GeometryDepth_Net([align_feats]+geo, radar_depth, depth_comple, metas)` → `context, depth`；depth 为 72-bin 深度分布（dbound [1,73,1]），图上 60×80 [inferred]（:1254；downsample=8×(480,640)）。
6. **LSS lift-splat**：`ViewTransformerLSS(context, depth, cam_params)` → [B,C,X,Y,Z]=[B,256,216,248,1] → `fold_height('mean')`（Z=1 no-op，mmdet3d/models/utils/height_fold.py:4-19）→ permute → img_bev_feats=[B,256,248,216]（:1256-1258）[inferred（permute 后行列互换，无显式断言）]。
7. **Range-view mask**（仅当前帧+监督开启）：`MRF3Net(context.squeeze(1))` → 1 通道 logit（:1268-1281）。
8. **Radar 流**：`extract_pts_feat`（:1143-1159）→ voxelize(0.16 m) → RadarPillarFeatureNet（13 维装饰 → 64）→ PointPillarsScatter → [B,64,496,432]（dump:236；GP-MSF 常量 DEFAULT_RADAR_BASE_SHAPE=(496,432) 为代码级旁证 geometry_multiscale_fusion.py:47）→ SECOND 三级（[64,248,216]/[128,124,108]/[256,62,54] [inferred]）→ SECONDFPN → [B,384,248,216]。
   - mask_v2 线叠加 **SRP painting**（:1283-1316）：图像 context+depth 把"像素证据"投影回 pillar 参考点（`voxelpainting_depth_aware`:1554），collapse 成 paint_bev [B,384,248,216]，`PaintBEVFusion(cat[paint_bev, radar_bev])` → [B,384,248,216]（:1315）。matched 线走纯 radar 路径（:1317-1320）。
9. **跨模态融合**：`Cross_Modal_Fusion(img_bev, pts_bev)`（mask_v2）/ `ConcatConvFusion`（matched）→ [B,256,248,216] → permute → **[B,256,216,248]**，显式 assert（:1353-1355）。此即 RSSM 的输入网格：行=x（216），列=y（248）。
10. **FRPN BEV proposal**（mask_v2 only）：`proposal_layer_former(bev_feats)` → BEV mask logit（props 监督，:1358-1362）。
11. **RSSM 时序**（当前帧 feat_or_dict=1 路径 :1441-1459；历史帧 :1391-1439）：调 `temporal_fusion(bev_feats, use_posterior=True, deterministic=(非 self.training), detach_state=...)`（:1445-1447；`rssm_deterministic = not self.training` :1389-1390）→ 输出 6 元组 `(output, recon, kl, h_t, z_t, stats)`（rssm_fusion.py:917）。**训练时 deterministic=False → z 由 reparameterization 采样；验证/测试 deterministic=True → z=μ_q**（详见 §4-g，与类 docstring 声明冲突，见 §6-3）。输出 `output = output_proj(z_t) + feat`（残差，:903-904）。若本样本最近历史帧无效 → 输出回退为融合前特征（:1456-1459）。
12. **recon loss**：`rssm_recon_loss = F.mse_loss(rssm_recon, bev_feats_cache)`（:1454-1455），bev_feats_cache 是 RSSM 前的融合 BEV。
13. **返回 pts_feats=[B,256,248,216]**（再次 permute :1506），进入 3D 检测头。
14. **检测头**：Anchor3DHead 前向（forward_pts_train:2332-2348）→ conv_cls / conv_reg / conv_dir（+ matched 线 conv_iou，anchor3d_head.py:457）；NMS `get_bboxes`（:1365-1424）：use_rotate_nms，nms_pre=1000 → nms_post=300 → max_num=300，nms_thr=0.5（dump:506-514）；matched 线的 IoU 分支分数融合在 get_bboxes_single:1494-1502（`fuse_iou3d_scores[_per_class]`，mmdet3d/models/dense_heads/iou3d_quality.py:42-75）。
15. **评估**：`format_results` → KITTI 风格逐类 AP（TJ4D_dataset.py:433+）；项目口径 Overall_3D_moderate=(Car_strict+Truck_strict+Ped_loose+Cyc_loose)/4（训练记录统一口径）。

**推理路径** `simple_test`（:1690-1954）：与训练同构——reset_state（:1786）→ 历史帧全部 no_grad burn-in（:1787-1796）→ 当前帧全量前向（deterministic=True → z=μ_q）→ 头 → NMS。跨样本状态通过模块属性 `h_state/z_state` 携带，每个 batch/sample 序列开头 reset [verified-code]。

---

## 3. 两条主线 config 差异表

（除下列差异外，其余 model 字段一致；含 temporal_fusion 全部参数、Anchor3DHead 公共项、损失函数形式、BEV 网格、优化器家族。）

| 维度 | matched 24e（§174） | official_parity mask_v2（§208） | 证据 |
|---|---|---|---|
| 训练长度/学习率 | 24e，lr 1.5e-4 | 18e，lr 2e-4 | m24e dump:819-821 vs mask_v2 dump:1022-1027 |
| KL ramp | KLScaleSchedulerHook ep0→10（0→1） | ep0→8（0→1） | m24e dump:836-843 vs mask_v2 dump:1134-1141 |
| custom_imports | `mmdet3d.core.hook.kl_scale_scheduler` | `mmdet3d.kl_hook`（**该文件本分支不存在**，见 §6-1） | m24e dump:1-3 vs mask_v2 dump:1 |
| 2D 分支 | img_rpn_head=None、img_roi_head=None | 完整 RPNHead+StandardRoIHead(FCNMaskHead)，2D 损失参与训练 | m24e dump:383-385 vs mask_v2 dump:102-151 |
| 2D/mask 数据监督 | use_msk2d_supervision=False（顶层）；pipeline 无 loadSegmentation/gen2DMask | True；pipeline 含 loadSegmentation(detectron2)+LoadVLSAMAnnotations+gen2DMask | m24e dump:13,595-603 vs mask_v2 dump:24,530-544,584 |
| SRP radar painting | use_sa_radarnet=False | True | m24e dump:42 vs mask_v2 dump:85 |
| radar 辅助深度 GDC | use_radar_depth=False（深度监督全关：use_depth_supervision=False、loss_prob/abs/sam2=0） | True（use_depth_supervision=True，loss_prob 0.1/abs 0.01/sam2 0.02/relative 0.04） | m24e dump:102,152-161 vs mask_v2 dump:186,206-211 |
| 跨模态融合 | ConcatConvFusion | Cross_Modal_Fusion | m24e dump:197-203 vs mask_v2 dump:248-253 |
| FRPN 损失权重 | 1.0 | 0.1 | m24e dump:210 vs mask_v2 dump:260 |
| 检测头 anchor | 6 sizes（Pedestrian 0.5/0.6/1.6、0.6/0.8/1.69、0.75/0.9/1.8；Cyc 0.78/1.77/1.6；Car 1.84/4.56/1.7；Truck 2.66/10.76/3.47）×2 rot=12；anchor_class_mapping=[0,0,0,1,2,3]；use_iou_branch=True（conv_iou 质量分支，legacy_centerness 目标）；norm_cfg GN(32)；ignore_dir_classes=[0] | 4 sizes×2 rot=8；无 iou 分支、无 anchor_class_mapping；norm 默认 | m24e dump:229-260 vs mask_v2 dump:385-416 |
| assigner | 6 组 MaxIoUAssigner（前 3 组 0.35/0.2 对应 3 个 Ped size 槽） | 4 组（Ped/Cyc 0.35/0.2，Car/Truck 0.5/0.35） | m24e dump:264-307 vs mask_v2 dump:460-489 |
| radar 点输入维度 | 5（pillar in_channels=5） | 6（in_channels=6；pipeline 带 CreateDepthFromRaDAR + radar_depth meta） | m24e dump:178,451 vs mask_v2 dump:228,583,601-602 |
| freeze_images | False（图像 backbone 参与训练） | True | m24e dump:15 vs mask_v2 dump:87 |
| loss_depth_prob / loss_bev_seg | 0.0 / 1.0 | 0.1 / 0.1 | m24e dump:26-27 vs mask_v2 dump:33-34 |
| BDA 增强 translation_std | (1.0, 0.0, 0.0) | (1.0, 1.0, 0.0)（多一个 y 向平移抖动） | m24e dump:51 vs mask_v2 dump:50 |
| val/test 数据集协议 | test_mode=True，test samples_per_gpu=4 | test_mode=False（val/test 都走训练式 dataset 构造） | m24e dump:748-751 vs mask_v2 dump:1019-1021 |
| optimizer paramwise | 无 | ifgd_fusion.{conv_gamma,conv_beta,ebev_bn} lr_mult=0.1（**前缀拼写与实际模块 igdr_fusion 对不上，永远匹配不到参数，死配置**，见 §6-6） | mask_v2 dump:1029-1034 |
| eval_pipeline/collect keys | ['points','img','gt_bboxes_3d','gt_labels_3d'] | +gt_bboxes/gt_labels/segmentation/depth_comple/bbox_Mask/radar_depth | m24e dump:613,670 vs mask_v2 dump:588-602 |

> 结论性事实：两条线的 **RSSM 模块与全部 RSSM 超参完全相同**；性能差异（37.86 → 44.26）来自上述"official 化"改动（2D mask 监督、SRP、GDC、anchor/head 换配方、LR/ramp 等），不是 RSSM 配方变化 [verified-code]。

---

## 4. RSSM 机制专节（MotionAlignedRSSMFusion）

本节每个方程的每个符号都指到 `mmdet3d/models/fusion_layers/rssm_fusion.py` 行号。主线（两条线）实例化参数：in=out=latent=256，kernel 3，hidden_dim=128（**encoder/decoder 隐宽，不是 GRU 状态宽**），action_dim=0，kl_scale=1.0（被 hook 逐 epoch 改写），free_nats=1.0，min_std=0.1，init_std=0.2，align_kernel 3，deform_groups 1，align_z_state=True，BN+ReLU [verified-code]（mask_v2 dump:261-277）。

### 4-a 状态变量

- `h_state`：形状 (B, out_channels=256, H=216, W=248)，`z_state`：(B, latent_dim=256, H, W) [verified-code]（初始化 :848-851；auto-reinit 条件 shape/device/dtype 不匹配 :844-847）。
- **初始化 = 零张量**，"NOT derived from any observation"（:843-851；基类 :425-436）。**代码中未找到** h_0 由首帧观测编码的机制。
- `reset_state()` → 置 None（:294-297）；检测器在**每个训练 step 和每个测试样本序列开始**调用（R4Det.py:2018-2019、1786）。没有跨样本/跨序列持久缓存；batch 维度上同一状态张量被整批携带，`reset_for_samples(mask)`（:299-312）把无效样本的 h/z 置零（检测器在无效历史帧处调用，R4Det.py:2038-2039）。
- 状态存取位置：`self.h_state/z_state`（模块属性，非 buffer），forward 末尾写回（:906-912）。

### 4-b Prior p(z_t | h_t)

- `prior_mu = nn.Conv2d(256→256, k3)`（:175-180），`prior_logstd = nn.Conv2d(256→256, k3)`（:181-186）。
- `mu_p = prior_mu(h_t)`（:872）、`logstd_p = prior_logstd(h_t)`（:873）→ **对角高斯**，无分类分布、无 Dreamer 的 StochasticStateModel 双层 GRU。logstd 经 `_constrained_logstd`（:314-318）：`logstd = ln(0.1) + softplus(raw − ln(0.1))` 再 clamp ≤0（std ∈ [0.1, 1.0]）。
- 初始 std≈init_std=0.2 由 logstd 层 bias 反解（`_logstd_bias_value`:246-260，bias=ln(0.1)+ln(2)≈−2.303，:289-292）。
- **代码中未找到**：prior 的多步 rollout、free-nats 之外的 KL annealing 之外项、SSE/分类先验。

### 4-c Posterior q(z_t | h_t, e_t)

- 观测编码 `e_t = encoder(feat)`：两个 3×3 ConvModule 256→128→256（第二个无 BN/激活），feat 是**当前帧融合后 BEV**（:876；模块 :137-154）。
- `mu_q = posterior_mu([h_t, e_t])`、`logstd_q = posterior_logstd([h_t, e_t])`，输入 512 通道 conv 3×3（:879-880；模块 :191-202）→ 对角高斯，同 logstd 约束。
- **代码中未找到** posterior 对 radar/图像原始数据的直接依赖——posterior 只看融合后 BEV 特征。

### 4-d 时序更新方程（真实计算图）

```python
# MotionAlignedRSSMFusion.forward  (rssm_fusion.py:843-917)
h_al  = ModulatedDeformConv(h_{t-1}; off,mask = conv_h([feat, h_{t-1}]))     # :854-856 (_deform_align :734-752)
z_al  = ModulatedDeformConv(z_{t-1}; off,mask = conv_z([feat, z_{t-1}]))     # :857-862 (align_z_state=True)
# ConvGRUCell (:44-61)，x = z_al（action_dim=0 → 无 action 通道，:865-868）
r = σ(W_r [z_al, h_al]);  u = σ(W_u [z_al, h_al])
h̃ = tanh(W_h [z_al, r⊙h_al])
h_t = (1−u)⊙h_al + u⊙h̃                                                     # :869（transition）
mu_p, logstd_p = prior_mu(h_t), prior_logstd(h_t)                            # :872-873
e_t = encoder(feat)                                                          # :876
mu_q, logstd_q = posterior_mu([h_t,e_t]), posterior_logstd([h_t,e_t])        # :879-880
z_t = sample(mu_q, logstd_q)  若训练   # :884（reparameterization :320-325）
    = mu_q                     若推理（deterministic=True）
output = output_proj(z_t) + feat                                             # :903-904（残差写回）
recon  = decoder([h_t, z_t])                                                 # :900（512→128→256）
self.h_state, self.z_state = h_t.detach(), z_t.detach()   # detach_state=True  # :907-912
```

- 对齐层初始化为**恒等形变**：offset/mask conv 全零、deform conv 中心 tap=2.0 × sigmoid(0)=0.5 → 恒等（`_init_alignment_weights`:699-724；测试 `test_dataflow_contracts.py:119 test_motion_aligned_rssm_initializes_as_identity_alignment` 断言 offset 全零 [verified-code]）。
- action 分支：`action_dim=0` → `use_action=False`，velocity 通道完全不进图（:160, :840-841）；Doppler action（`_prepare_doppler_action`:754-786 + `me_rssm/modality_bus.py`）只在 `use_doppler_action=True` 的实验臂启用 [verified-code]。

### 4-e 训练目标（主线 loss 清单）

| loss | 定义位置 | 系数与来源 |
|---|---|---|
| `loss_rssm_kl` | kl_loss :327-374（逐元素高斯 KL，**free_nats=1.0 逐元素下限** :353-357），检测器取 index 2 入 loss dict（R4Det.py:2160-2168） | ×kl_scale：由 KLScaleSchedulerHook 在 ep0→8 线性 0→1（mmdet3d/core/hook/kl_scale_scheduler.py:37-61；mask_v2 dump:1134-1141）。matched 线 ep0→10 |
| `loss_rssm_recon` | F.mse_loss(decoder 输出, RSSM 前融合 BEV)，R4Det.py:1454-1455、:2169 | 权重 1.0（无系数） |
| 主线 **没有** Dreamer 式 KL balancing / per-cell free-bits / next-frame predictor | —— | 这些在 BalancedPredictiveRSSMFusion（:2251-2585，β_dyn=1.0/β_rep=0.1、per-cell clamp、pred_weight）等实验臂 |
| 其余非 RSSM 损失 | depth（kld+0.1/0.01/0.02+relative 0.04）、FRPN 0.1、MRF3Net seg/box 0.1、anchor focal/SmoothL1(β=1/9,×2)/dir(×0.2)、mask_v2 的 2D RPN/RoI/mask | dump:206-211,260,385-416 |

[verified-code] free_nats 的语义是 **per-element clamp(min=1.0)**（不是 nats 累计、不是 per-cell）；BalancedPredictive 的 per-cell 版本注释也明确对照这一点（:2378-2388，"per-cell sum (~3328 nats) -> per-element average (~13)"）。

### 4-f BPTT0 与 BPTT1 的确切语义

- 配置入口：`rssm_bptt_steps`（R4Det.py:443,527；mask_v2 dump:516 = 0）。
- 划分逻辑：history_steps=N−1=2；`grad_steps=min(rssm_bptt_steps,2)`；`burn_in=2−grad_steps`（:2021-2028）。
- **BPTT0**：burn_in=2 → 两帧历史在 `torch.no_grad()` 下前向（:2033）且 `extract_feat` 默认 `rssm_detach_state=True`（:1211 默认值）→ 状态写入前 detach（rssm_fusion.py:907-908）。梯度截断的**实现位置**就是这两处：no_grad 包裹（R4Det.py:2033）+ `.detach()`（rssm_fusion.py:908-911）。历史帧的 recon/KL loss 不进目标（history_rssm_losses 仅在 grad 段收集，:2041-2067）。
- **BPTT1**：burn_in=1；最近一帧历史带梯度跑 `detach_state=False`（:2049-2052），其 per-frame loss（recon 或 latent）与当前帧平均（:2140-2160）；更早帧仍 no_grad+detach。
- **已知结论级事实（代码级可复核）**：BPTT0 下 BalancedPredictive 的 next-frame predictor 是死梯度——`_pred_buffer` 在历史帧的 no_grad 前向中产生，当前帧对它算 smooth_l1 得到零梯度（rssm_fusion.py:2523-2545；§208.8 修正）。同理，任何依赖"历史帧带图"的子类损失在 BPTT0 下均失活。
- [verified-code] BPTT>1 时 BN 行为：`_batch_norm_eval_if_mixed` 在混合有效性 batch 上把 BN 切 eval（:2032,2048）。

### 4-g 采样 vs 均值：训练/推理行为差异（重要，且与类 docstring 冲突）

- `sample()`（:320-325）：`z = mu + eps·exp(logstd_constrained)`，eps~N(0,I) → **reparameterization**（梯度经 μ、logstd 可导）。
- 检测器接线：`rssm_deterministic = not self.training`（R4Det.py:1389-1390）→ **训练 deterministic=False → z_t = sample(mu_q, logstd_q)（:884）；验证/测试 deterministic=True → z_t = mu_q**。`use_posterior=True` 恒定（R4Det.py:1395,1446），prior 只当 KL 正则。
- **冲突记录**：BEVRSSMTemporalFusion 类 docstring 声称"By default, both training and validation use the posterior mean deterministically"（rssm_fusion.py:79-82）——这是对**方法签名默认值**（deterministic=True，:378,790）的描述；检测器覆盖了它。论文表述必须以检测器行为为准：训练采样、推理取均值。
- [inferred] 训练采样带来噪声注入，但 KL 逐元素 free-bits=1.0 → 大量元素 KL 被钳在 1.0 nat（训练记录"99.8% 钳死"的机制对应 kl_loss:353-357 与 stat_clamped_ratio:363）。

### 4-h 代码中未找到的 Dreamer 常见组件（明确清单）

以下项在 `rssm_fusion.py` 与检测器中**不存在**，论文不得声称：分层/多步 prior rollout、posterior 采样调度（KL annealing 由 kl_scale ramp 承担）、重放缓冲、reward/世界模型重建头（decoder 仅 MSE 重建当前融合 BEV）、kl balancing（主线）、per-cell free-bits（主线）、分类/直方图随机状态、action 输入（action_dim=0 关闭，代码保留分支）、RSSM 对图像/radar 原始输入的直接编码。

### 4-i 主线之外的 RSSM 家族（rssm_fusion.py 内）

| 类 | 行号 | 相对主线的差异（forward 层面） |
|---|---|---|
| BEVRSSMTemporalFusion | 65-513 | 无 motion 对齐的基线 RSSM（1 个 config 引用） |
| MotionAlignedRSSMFusion | 516-917 | **主线** |
| DeterministicMotionAlignedLatentFusion | 921-1042 | 删 prior/logstd/KL，z≡μ_q（可选训练期固定噪声 posterior_noise_std） |
| FixedNoisePosteriorLatentFusion | 1046-1058 | 上者 + 训练期 N(0,0.1²) 噪声 |
| PosteriorOnlyLearnableStdLatentFusion | 1062-1200 | 删 prior，保留可学习 posterior logstd，训练采样、推理均值 |
| LowDimFutureConsistentLatentFusion | 1204-2061 | 低维 latent（默认 16×16×32）+FiLM 门控 + 独占式下一帧预测任务；`latent_loss_is_primary=True`（index 2 = 组合目标） |
| MotionAlignedInnovationRSSMFusion | 2065-2247 | innovation 后验：μ_q = μ_p + posterior_mu([h_t, e_t − sg(obs_prior(h_t))])，+obs_pred smooth L1 |
| BalancedPredictiveRSSMFusion | 2251-2585 | KL balancing（L_dyn/L_rep，β 1.0/0.1）+ per-cell free-bits + next-frame predictor（BPTT0 死梯度） |

---

## 5. me_rssm/ 变体模块盘点

引用判定方法：`grep -rl <类名> configs/`（主线 config 目录）与 `me_rssm/configs/`（实验臂自带 config 目录）。"历史实验臂"= 只被自己的实验 config 引用或训练记录已判负；"dead"= 全仓库无 config 引用。

| 模块文件 | 类 | 作用（读自 docstring/forward） | 引用 | 状态 |
|---|---|---|---|---|
| motion_evidence_rssm.py:71 | MotionEvidenceRSSMFusion | Doppler 运动证据进 transition + 可靠性门控观测模型（ME-RSSM 原型） | 仅 me_rssm/configs/TJ4D-R4Det_me_rssm_N4_24e_pretrained_v2_head.py 等 | 历史实验臂（ME-RSSM 第一代） |
| radar_motion_chain.py:66,127 | RadarPillarFeatureNetMotion / PointPillarsScatterMotion | pillar 统计增强 + scatter 子类，产出 7 通道 velocity_bev 画布 | me_rssm/configs 2 处 | 历史实验臂（ME/DC/MCI/EID 系列的 Doppler 画布生产者） |
| modality_bus.py:44 | ModalityContext | 每帧模态侧信道总线（velocity_bev、camera_bev、eid_field 等） | 被 rssm_fusion.py:809,889 运行时 import；无 config 直接引用 | 支撑设施（活跃代码，被 doppler/eid 臂使用） |
| ego_warp_rssm.py:108 | EgoWarpEvidenceFieldRSSMFusion | DC-RSSM-2：解析式无位姿 ego 求解并 warp 载入状态 | 仅 me_rssm/configs/…dcrssm2.py | 历史实验臂（判负线，docs/13） |
| reliability_fusion_rssm.py:45 | ReliabilityGatedConcatFusion | 可靠性门控的前端融合（单变量 vs ConcatConv） | 仅 me_rssm/configs/…relfusion.py | 历史实验臂（§ 判负线） |
| missing_obs_rssm.py:67 | MissingObsPredictiveRSSMFusion | 缺观测预测 RSSM（DP-0 的 residual base 消融） | configs/r4det/…missing_obs.py 1 处 | 历史实验臂 |
| drop_pred_rssm.py:66 | ObsDropPredictiveRSSMFusion | 训练期丢观测 + balanced KL + innovation 预测 | configs/r4det/…drop_pred.py 1 处 | 历史实验臂 |
| prior_readout_rssm.py:47 | PredictivePriorReadoutRSSMFusion | PPR：检测残差读 h_t 与 μ_p（固定 RMS 归一残差） | configs/r4det/…prior_readout.py 1 处 | 历史实验臂 |
| strict_prior_readout_rssm.py:34 | StrictPriorReadoutRSSMFusion | KL-balanced PPR 且**删除对齐模块**，严格因果（当前帧特征不进 prior 转移） | configs/r4det/…strict_prior_readout_20261101.py 1 处 | 历史实验臂（§211/§212 判负线；tests/test_strict_prior_readout_rssm.py 断言无对齐模块、prior 不看当前特征 [verified-code]） |
| balanced_prior_readout_rssm.py:32 | KLBalancedPriorReadoutRSSMFusion | PPR 读出 + BalanceV1 KL（无 predictor） | configs/r4det/…balanced_prior_readout.py 1 处 | 历史实验臂 |
| balanced_predictive_prior_readout_rssm.py:36 | BalancedPredictivePriorReadoutRSSMFusion | BalanceV1 全套 + PPR 读出 | configs/r4det/…balanced_pred.py 系 1 处 | 历史实验臂（§208 归因对象） |
| posterior_delta_readout_rssm.py:44 | PosteriorDeltaReadoutRSSMFusion | 预测下一后验 δ 并把有界预测送读出 | configs/r4det/…posterior_delta_readout_20261031.py 1 处 | 历史实验臂 |
| compact_action_rssm.py:148 | CompactActionConditionedRSSMFusion | WM-2：16×16 紧凑世界模型 + 滞后 ego-action 条件（latent_loss_is_primary） | configs/r4det/…wm2_compact_action_20261102.py 1 处 | 历史实验臂 |
| evidence_field_rssm.py:95 | EvidenceFieldInnovationRSSMFusion | DC-RSSM-1：物理 evidence field 替换 learned gate 输入 | 仅 me_rssm/configs/…dcrssm1.py | 历史实验臂 |
| semantic_readout_rssm.py:90 | SemanticReadoutRSSMFusion | Candidate A：z 语义监督 + cls logit 残差读出（anchor_slot/per_class_slot） | 仅 me_rssm/configs/…semreadout.py | 历史实验臂 |
| validity_gain_rssm.py:172,269 | ValidityGatedRSSMFusion / ValidityGatedDeterministicRSSMFusion | C1 臂：观测有效性条件增益（有效性 gain 重标定 posterior 校正） | 仅 me_rssm/configs/…c1valid.py | 历史实验臂 |
| mci_rssm.py:104 | MeasurementConditionedInnovationRSSMFusion | MAI + Doppler 条件 predict + 可靠性门控 correct（MCI） | 仅 me_rssm/configs/…mci.py | 历史实验臂 |
| stash_fusion.py:27 | ConcatConvFusionStash | ConcatConvFusion 子类，把输入暂存到 ModalityContext | 仅 me_rssm/configs 2 处 | 支撑设施（ME 系列的画布生产入口） |
| gpmsf_stats_hook.py:17 | GPMSFWiringStatsHook | GP-MSF 的 rank0 原子写诊断 hook | 无 config 引用（gpmsf config 用自定义启动脚本挂） | [uncertain]（未找到挂载点） |
| geometry_multiscale_fusion.py（在 mmdet3d/models/fusion_layers/）:121 | GeometryPairedMultiScaleFusion（GP-MSF） | 几何配对多尺度证据融合，单变量 vs ConcatConv；accepts_geometry_sources=True | 仅 me_rssm/configs/…gpmsf*.py | 历史实验臂（§91-92 线） |
| eid/__init__.py:56,266,296 + eid/manager.py:40 | IdentityField / IdentityAuxHead / ContrastiveClsReadout / EIDManager | EID 臂：Doppler 静/动/空证据场 + z→identity 辅助头 + cls logit 有界残差读出 | configs/r4det/…writeback_eid.py（**本分支未跟踪新文件**） | 实验臂（prereg 阶段；**依赖外部快照树**，见 §6-2） |
| object_query/（state.py, aggregation.py, detector.py, head.py） | ObjectQuery 系列 | 显式 3D object-query 的 RSSM 状态与检测头 | me_rssm/configs/TJ4D-R4Det_object_query_rssm.py 等 | 历史实验臂 |
| object_bev/（bank.py, state.py, geometry.py, detector.py, short_run_hooks.py） | ObjectBEV 系列 | 历史条件 object-query bank 写回 dense BEV 的辅助分支 | me_rssm/configs/TJ4D-R4Det_object_bev_rssm.py 等 | 历史实验臂 |
| box_query/（reader.py, hypothesis.py, protocol.py, hooks.py, dataset.py, screen.py, observable_readout.py, truck_size.py） | BoxQueryR4Det 系（detector 侧 mmdet3d/models/detectors/box_query_r4det.py:19） | 冻结基线之上的 box 级几何假设读出/筛查协议（fail-closed 溯源） | me_rssm/configs/TJ4D-box_query_v1.py 等 | 历史实验臂/筛查工具 |

顶层模块覆盖核对：me_rssm/*.py 共 18 个非 __init__ 文件，全部列入（gpmsf_stats_hook、modality_bus、radar_motion_chain、stash_fusion 也含）；子包 object_query/object_bev/box_query/eid 逐目录列入 [verified-code]。

---

## 6. 不一致与疑点清单（供 missing_evidence.md 复用）

> **范围修正（2026-11-19 运行时复核，主线程审计）**：第 1、5 条（及引用它们的表 2-A 注）描述的是 **workspace 当前分支**的代码状态，**不影响任何实际实验**。实测：①全部在跑训练进程（§223 sgcbv1_repro GPU5、§224 laca GPU4、§225 base/sgcb GPU6/7，PID 374878/415407/2348215/4129483 等）的 cwd 均为快照树 `/data/lurui/source/r4det_laca_sgcb_20261105`，该树 **`mmdet3d/kl_hook.py` 存在**（第 1 条的 ImportError 只在 workspace 启动时发生）；②该树 R4Det.py 中 `use_igdr` 是**真实参数**（:420 默认 True、:526 `self.use_igdr=bool(…)`、:651 `build_igdr = self.use_igdr and with_rpn and with_roi_head`、:655 条件构建）——mask_v2 基线（§208 work_dir config :517）与在跑 4 臂 config 均显式 `use_igdr=False` ⇒ **IGDR 模块根本不构建，第 5 条的 [uncertain: 实际注入频率] 就实验树而言已关闭（确定为不注入）**，"IGDR disabled" 注释对实验为真。真正的发现是 **workspace 代码与实验快照树漂移**：论文方法事实应以快照树（或合并后分支）为锚，method_code_mapping 表 2 中引用 workspace 行号处需按此理解。

1. **[verified-code] `mmdet3d/kl_hook.py` 在本分支缺失**：mask_v2 merged config `custom_imports=…'mmdet3d.kl_hook'`（work_dir dump:1）。该文件只在 git 分支 `codex/official-parity-20261105`（commit b7037d6 "fix: register parity KL hook without circular import"）。在当前分支用该 config 启动训练会 ImportError。`mmdet3d/core/hook/kl_scale_scheduler.py:13` 的同名 hook 本分支存在且 core/hook/__init__.py **不**默认 import 它（无双重注册冲突，已核实 hook/__init__.py 全文）。
2. **[verified-code] EID 臂在当前分支不可运行**：`configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_writeback_eid.py`（未跟踪）要求 `model.eid=dict(enable=True,…)`，但本分支 R4Det.py 全文无 "eid"/"EIDManager" 字样；其 `_base_` `…writeback_concat.py` 与类 `MotionAlignedWritebackConcatRSSMFusion` 只存在于外部快照树 `/data/lurui/source/r4det_e271dbe_writeback_20261113`（该树的 rssm_fusion.py:1066 有该类）；`me_rssm/eid/test_eid_wiring.py:31` 把源码契约钉在 `SNAP='/data/lurui/source/r4det_e271dbe_writeback_20261113'`。当前分支既无 writeback_concat config 也无该类。
3. **[verified-code] RSSM 类 docstring 与检测器实际行为不一致（采样 vs 均值）**：rssm_fusion.py:79-82 声称训练与验证都用 posterior mean；检测器 R4Det.py:1389-1390 置 `deterministic = not self.training` → **训练用 reparameterization 采样**（:884）。论文如写"训练也用均值"将是错误事实。修复方向：以代码为准改文档。
4. **[verified-code] matched 24e merged dump 顶层与 model 字典的双定义**：顶层 `use_msk2d_supervision=False`（dump:13）而 model 字典 `use_msk2d_supervision=True`（dump:383 附近）+ img 头为 None；mask_v2 顶层 `use_backward_projection=True`（dump:25）而 model 字典 False（dump:84）。实际生效的是 model 字典值（mmcv 合并后 R4Det 只读 model 传入值，R4Det.py:409-410,585-591）。阅读 config 时容易误判。
5. **[verified-code] `use_igdr=False` 是无效开关（config 键被吞掉），mask_v2 的 IGDR 路径静态上是活的**：R4Det.__init__ 签名（R4Det.py:397-452）没有 `use_igdr` 参数，全文无 `self.use_igdr` 引用——该键被 **kwargs 静默吞掉，不参与任何构建/前向判断。IGDR 的真实控制链是：(a) `igdr_fusion` 在 `with_rpn and with_roi_head` 时构建（R4Det.py:655-658）——mask_v2 有 RPNHead+StandardRoIHead → **模块被构建**；(b) 训练时 2D 分支产出 instance features（R4Det.py:2247-2272，`img_roi_head.simple_test_with_intermediate`，mmdet3d/models/roi_heads/standard_roi_head.py:299）；(c) `instance_features_for_fusion` 非空且 `self.igdr_fusion` 存在即执行 IGDR 融合（R4Det.py:2275-2291）。因此 launch_config 注释"PDF/IGDR are disabled"与代码不一致——静态阅读下 IGDR 是否实际注入只取决于运行时 instance features 是否非空（RPN 无检出时为空）。**运行时是否真的走了 IGDR 需要一次运行时探针确认**（本审计静态归 [verified-code：开关无效/链路存在] + [uncertain：实际注入频率]）。matched 24e 线因 img_rpn_head/img_roi_head=None，IGDR 确定不建不跑 [verified-code]。
6. **[verified-code] mask_v2 的 optimizer paramwise_cfg 引用拼写对不上的参数**：`ifgd_fusion.conv_gamma/conv_beta/ebev_bn` lr_mult=0.1（mask_v2 dump:1029-1034），而实际模块参数前缀是 `igdr_fusion`（R4Det.py:655）——custom_keys 永远匹配不到任何参数（死配置，不影响数值，但说明该 config 从 IGDR 带参版本复制而来）。
7. **[verified-code] matched 24e 的 runtime config 并非直接由 repo 源文件链合并**：其 merged dump 尾部留有 `_cfg_dir='/tmp/tmp7w15lhck'` 与 `_base='…/TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py'`（dump 尾部），说明运行时 config 由程序化合并生成；repo 的 `_base_` 链（N3→N4_bptt0→no2d_igdr→fgfull_N4_head）与 dump 内容一致但合并路径不同。证据 JSON 的 SHA 锚定的是 dump，不是 repo 文件。
8. **[verified-code] `hidden_dim` 语义易误读**：MotionAlignedRSSMFusion 的 `hidden_dim=128` 只是 encoder/decoder 隐宽（:137-154,207-224）；ConvGRU 状态宽是 out_channels=256（:166-170）。任何把"GRU hidden=128"写进论文的说法都是错的。
9. **[verified-code] `BEVRSSMTemporalFusion.__init__` 强制 in==out**：:118-119 `if in_channels != out_channels: out_channels = in_channels`——config 写 out_channels 无意义（两线均为 256，无实际影响）。
10. **[inferred] mask_v2 的 val/test dataset `test_mode=False`**（dump:1019,1021,936）：val 期间 dataset 走训练式 prepare（含 GT 加载与样本重试 `_rand_another`，TJ4D_dataset.py:337-358），与 matched 线 test_mode=True 协议不同。mmcv 评估走 `data.val`/`data.test` 时此差异会改变 dataloader 行为；对数值是否有影响未验证 → [uncertain]。
11. **[verified-code] matched 24e MRF3Net/config `in_channels=5` 是 radar pillar 输入维度而非 MRF3Net**（diff 位置为 pts_voxel_encoder）；两条线 MRF3Net 的 input_channel 均为 256。
12. **[verified-code] "add 写回是全局 1×1 残差"（writeback_concat config 注释 D11）与代码一致**：output_proj 是单个 3×3 conv，无空间选择性（rssm_fusion.py:903-904）；该注释的动机引用成立。
13. **[verified-code] me_rssm 顶层模块中 `MotionEvidenceRSSMFusion`、`SemanticReadoutRSSMFusion`、`ValidityGatedRSSMFusion`、`ReliabilityGatedConcatFusion`、`EvidenceFieldInnovationRSSMFusion`、`EgoWarpEvidenceFieldRSSMFusion`、`MeasurementConditionedInnovationRSSMFusion`、`GeometryPairedMultiScaleFusion`、`ConcatConvFusionStash`、`RadarPillarFeatureNetMotion/PointPillarsScatterMotion` 在 configs/r4det/ 中零引用**——若论文的 ablation 清单以 configs/r4det 为准，这些模块全部缺席；它们的实验只存在于 me_rssm/configs/。
14. **[verified-code] `TemporalDeformableFusion`/`TemporalDeformableFusionBaseline`（GRU 基线）在 temporal_r4det_fusion.py:10/123**，被 5+2 个 config 引用（含 §194 matched-GRU 线 `…_temporal_baseline.py`）——注意该"GRU 基线"是 deformable temporal fusion（无随机状态、无 KL），与 RSSM 的差异不只是"去掉随机性"。
15. **[uncertain] `GPMSFWiringStatsHook` 无任何 config/启动脚本引用**：grep configs/ 与 me_rssm/sanity/*.sh 未命中（hook 可能由 queue 脚本运行时注册，静态不可证）。
16. **[verified-code] 空间约定有两次转置**：融合输出 permute 到 (B,256,216,248) 供 RSSM/FRPN/头（R4Det.py:1353），进头前又 permute 回 (B,256,248,216)（:1506）；EID/Doppler 画布另有自己的 avg-pool+transpose 映射（rssm_fusion.py:754-786）。论文画数据流图时若漏掉任一次转置，形状叙述将与代码不符。
17. **[verified-code] anchor 数与 cls 通道**：mask_v2 主线 cls_out_channels = num_anchors(8)×num_classes(4)=32；matched = 12×4=48（anchor3d_head.py:434 `self.cls_out_channels = self.num_anchors * self.num_classes`；anchor 数 = sizes×rotations，mmdet3d Anchor3DRangeGenerator）。residual 读出臂（semantic/anchor_slot）依赖该布局（R4Det.py:1187-1208）。

---

## 7. 与性能口径的代码级锚点（供论文引用）

- matched 24e 三 seed 基线：§174，37.8594±0.8128（ep12-16），证据 JSON `docs/evidence/n3_three_seed_baseline_20261029.json`（config SHA256 锚定 merged dump）。
- mask_v2 主线：§208/§222，窗口 44.2573、峰值 45.0920@ep13；§222 standalone 复测窗口 44.5106（2 点）。ckpt 保留：mask_v2 ep12/18。
- matched-GRU 三 seed 结算 RSSM−GRU = −0.1298（UNRESOLVED，§194）；**tests/test_rssm_paper_evidence.py:13-19 把该区间钉进测试**（mean −0.12978、sample_std 1.947008923657、t95 [−4.9664, 4.7069]、正/负 1/2）[verified-code]。
- 结论提醒：截至审计时点，**没有任何 RSSM 配方在三 seed 口径上超过 GRU 基线或 matched 24e 基线**；mask_v2 的 44.26 与 matched 37.86 的差是配置栈（2D 监督/SRP/GDC/anchor/协议）而非 RSSM 变量。
