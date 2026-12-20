# 官方 R4Det 泛化手段与小 tricks 完整审计（2026-12-14）

背景：§313 定谳家族卡在 46 是泛化墙后，逐行核对官方主配置
`configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py`（635 行）+
关键模型代码（R4Det.py / MRF3Net.py / BEV_FRPN.py / dbsampler.py /
grid_mask 开关），并沿继承链（official → bptt0 → laca_sgcb →
decodedkp_18e → n3pkg → a1a4）逐环对账"官方的是否都在用"。
结论先行：**官方在泛化上没有做"额外努力"（无 EMA / GT-DB / CBGS /
丢点 / 光度增广 / stochastic depth），其全部手段 = 冻结图像侧 + 三件
0.1 辅助监督 + 常规几何增广 + RepeatDataset×2；官方的每一样我们都
在用，无静默丢失**。裸基线 84.6/45.6 的重过拟合与这份清单自洽。

## A. 官方的泛化手段（全部家底）

1. **最大的正则化是"少训练"**：图像主干 `frozen_stages=1` +
   BN `requires_grad=False` + `norm_eval=True`；img_neck 的 BN 同样
   冻结。图像侧只有 depth_net 可训练。
2. **辅助监督三件套、权重全部 0.1**：
   - 深度 KL（LiDAR 蒸馏；`loss_sam2_weight=0.02`、
     `foreground_loss_alpha=5.0`、`relative_loss_weight=0.04`）；
   - BEV proposal seg（FRPN，`loss_bev_seg=0.1`）；
   - range-view seg（MRF3Net）+ 2D mask（`use_msk2d_supervision`）。
3. **几何增广**：
   - 图像：`resize_lim=(0.40,0.50)`（压到 480×640）+ `top_pct_lim`
     (0,0.1) 顶部裁剪 + `rot_lim=(-2.7,2.7)`° + `rand_flip`；
   - BEV：rot ±0.3925 rad(±22.5°)、scale 0.95–1.05、平移 std 1.0、
     y-flip 0.5。
4. **`RepeatDataset times=2`**：18 epoch 实为 36 遍数据（cosine 仍
   按 18 轮走）。
5. **优化器细节**：AdamW `betas=(0.95,0.99)`（非默认）、wd 0.01、
   梯度裁剪 35、cosine `min_lr_ratio=1e-5`（≈退到 0）。
6. **唯一的 dropout**：LACA DFA3D transformer 的 FFN
   `ffn_drop=0.1`（trunk 里 LACA 开着，此项生效中）。

## B. 主配置里的小 tricks / 作者注释（含 train/test 不对称）

| # | 发现 | 性质 |
|---|---|---|
| 1 | **`mask_thre_train=0.95` vs `mask_thre_test=0.70`**（MRF3Net range-view 前景掩码） | 最典型的 train/test 不对称：训练只学最干净前景，测试放宽 |
| 2 | `bda flip_dx_ratio=0.0` 注释 *"no need for KITTI, which x > 0"* | 领域先验 hack：x 向不翻转 |
| 3 | `paramwise lr_mult=0.1`：`ifgd_fusion.conv_gamma/conv_beta/ebev_bn` | 缩放/BN 参数单独降 lr 防爆 |
| 4 | `code_weights=[2,2,1,1,1,1,1,1]` | SmoothL1 中 x/y 双倍权重 |
| 5 | img_neck BN 冻结注释 *"make the image features more stable numerically to avoid loss nan"* | 防 nan 稳定性 trick |
| 6 | `use_grid_mask=False` 注释 *"before pre-extract feats of raw-img"* | **GridMask 开关现成**（`R4Det.extract_img_feat` 里 `self.grid_mask(img)`），官方关、我们继承关；GridMask 单变量臂可直接用 |
| 7 | `freeze_depths=False` 注释 *"of course False because we are pretraining this module"* | 作者明说 depth_net 靠预训练先验（与 pretrained 权重 provenance 问题互证） |
| 8 | `max_voxels=(16000, 40000)` train/test 不对称 | 训练限体素 |
| 9 | `test_cfg pts: score_thr=0.0` + NMS 后留 300 框（`num_3d_proposals=300`） | 与 §313.2 轨迹平滑判负的口径事实（后 NMS 300 框/帧）直接相关 |
| 10 | assigner 逐类 IoU：Ped/Cyc `pos 0.35/neg 0.2`，Car/Truck `0.5/0.35`（`assigner_per_size + assign_per_class`） | 少样本类放宽匹配 |
| 11 | `use_inst_supervision=True` 在 R4Det.py 零消费 | **死配置项** |
| 12 | `post_center_range`、注释掉的 CenterPoint 段（L95–101） | 死代码残骸 |
| 13 | `mask_save_dir='./work_dirs/my_mask_outputs/'` 默认开 | 实测目录仅 4KB = 死路径，无磁盘风险 |
| 14 | `load_from='work_dirs/.../epoch_2.pth'` 本机路径 | provenance 问题（已入档：官方预训练起点训练历史不明） |

## C. 继承链逐环对账：官方的是否都在用

**完整继承（无覆盖）**：图像/BN 冻结、depth_net+深度监督、三件辅助
监督、全部几何增广（管线逐字拷贝，仅改 depth/标注路径）、
train/test 不对称阈值、optimizer 全套（betas/wd/paramwise/grad_clip/
cosine min_lr_ratio——链上无人覆盖）、RepeatDataset×2、
code_weights、逐类 assigner、max_voxels、ffn_drop=0.1、
use_grid_mask=False。

**有意改动（研究变量，非丢失）**：
1. `temporal_fusion`：官方 TemporalDeformableFusion（2 帧可变形融合）
   被 `_delete_` 换成 MotionAlignedRSSM——RSSM 研究主变量，官方时序
   融合整体不存在（论文消融点）；
2. 检测头 Anchor3DHead → SGCBAnchor3DHead（decoded keypoints）；
3. radar pillar 输入 5→6 通道（bptt0 起，配 `with_velocity_snr_center`）；
4. LACA：官方 True → bptt0 暂关 → laca_sgcb 复开 +
   `gradient_checkpointing=True`（显存 trick，激活重算，数学等价）。

**协议差异（已入档决策）**：

| 项 | 官方 | 我们 | 说明 |
|---|---|---|---|
| batch | bs4×DDP | bs2×GA6=有效 12 | 对齐官方有效 batch |
| workers | 6 | 4 | 无语义 |
| checkpoint interval | 1 | bptt0 设 2 → decodedkp 改回 1 | 已对齐 |
| evaluation | interval=1 | 继承 interval=1 | 每轮评，曲线完整 |
| load_from | 本机 epoch_2.pth | pretrained_tj4d.pth | provenance 已入档 |
| seed/deterministic | 无 | --deterministic --seed 0 | 我们更严 |
| hooks | 无 | + KLScaleScheduler + NaNGuardCumulativeOptimizerHook | 保护性添加（NaN 守卫防崩训） |

## D. 对当前发射的含义

- A1+A4 合并臂要加的东西（BG-Drop / GT-DB / CBGS / 丢点 / 抖动）
  **与官方遗留 tricks 无一冲突**：增广插在 `ObjectRangeFilter` 后；
  mask 阈值不对称、BN 冻结、逐类 assigner 在别的层面；
- 官方唯一的"泛化设置"就是冻结图像侧——A1+A4 是本 codebase
  **第一笔真正的泛化投入**；
- 记住 B#1/#8/#10：官方自己就在用 train/test 不对称，"val 高不代表
  训练/验证一致"在此 codebase 有先例常态。

## B2. 全量注释清单补遗（2026-12-14 二次扫描，含纯数字注释，40 条全覆盖）

首次扫描的正则漏掉了纯数字注释，二次全量扫描新增以下条目：

| 行 | 注释/内容 | 解读 |
|---|---|---|
| L14 | `voxel_size=[0.32,0.32,6.00] # [0.32,0.32,6.00] # [0.432,0.496,6.000]` | **BEV 体素尺寸的注释备选**：作者试过更粗的 0.432×0.496 网格；现用 0.32（216×248） |
| L56 | `'final_dim_test': (480,640), # 960 1280` | **测试分辨率备选（用户记的这条）**：代码里 `ViewTransformerLSS` / `GeometryDepth_Net` / `ImageAug3D` 测试路径读 `final_dim_test`——改成 960×1280 = 测试时 2× 分辨率（train/test 分辨率不对称的现成开关，当前 train=test=480×640） |
| L40 | `freeze_radars=False # radars must be pretrained, load_radar_from is not None, False for aug train here` | 引用的 `load_radar_from` **不在本 config**——只在 `TJ4D-R4Det_pretrain_N4_2x4_12e.py:613` 定义：**`checkpoints/vod-radarpillarnet_modified_4x1_80e/epoch_80.pth` = radar pillar 编码器用 VOD（另一数据集）80 epoch 权重初始化**——跨数据集迁移是官方预训练栈的一部分，检测 config 只留了注释引用 |
| L93 | `bev_grid_size=[bev_h_,bev_w_,1] # [216,248,1]` | **bev_h_/bev_w_ 命名是反的**：`bev_h_=(x_range)/voxel_x=216`（h 数的是 x！）、`bev_w_=248`（y）；特征张量 dim-2(H=248) 对应 `bev_w_`——§315 探针 assert `(H,W)==(bev_w_,bev_h_)` 就是这个命名地雷的物证。任何手推格点映射的代码都会踩 |
| L521 | `keys=[...],#,'bev_semantic_mask'` | BEV semantic mask 的 collect key 被注释掉——该监督分支在检测 config 里是死的（`use_props_supervision` 的另一支） |
| L42 | `freeze_images=True # ... dark img may need re-train` | **作者自己承认的泛化边界**：图像侧全冻结，夜间/暗光域移需重训——frozen image backbone 是已知 domain-shift 弱点 |
| L32 | `use_msk2d_supervision=True # default both 0.10 for pretrain, weak supervision from 2 GTs` | "弱监督来自两个 GT"——作者对 2D mask 监督的定位 |
| L38 | `assert use_box3d_supervision == True # det3d pretraining, not training` | 语义混乱的断言（det 阶段必须开 box 监督） |
| L632 | *"You may need to download the model first is the network is unstable"* | load_from 依赖本机/外链权重的提醒（provenance 呼应） |
| L1/L48/L501/L558 | `# initialization` / `# image augumentation` / `# pipline settings` / 重复的 `# dataset settings` | 拼写错误（augumentation/pipline）+ 重复节头，无信息 |

**B2 结论**：官方配置里的"备选值"注释共两处——体素尺寸（L14）与测试分辨率（L56）；它们与 `use_grid_mask`（B#6）一样是**现成未开的开关**。另外 `load_radar_from` 注释牵出的 **VOD 迁移初始化**是官方泛化家底里此前漏记的一项（radar 编码器跨数据集预训练）。

关联：docs/aug_prereg_20261212.md（R2）、docs/training_runs_full.md
§313/§315.5–315.7、memory official-recipe-overfits-pretrained-provenance。
