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

关联：docs/aug_prereg_20261212.md（R2）、docs/training_runs_full.md
§313/§315.5–315.7、memory official-recipe-overfits-pretrained-provenance。
