# 2026-09-22 → 2026-10-19 汇报图包

生成脚本：

- `tools/draw_progress_figures_20261019.py`：fig01–fig09
- `tools/draw_experiment_tables_20261019.py`：fig10–fig14
- `tools/draw_rssm_architecture_variants_20261019.py`：fig15–fig19

重新生成：

```bash
/home/lurui/envs/miniforge3/envs/r4det/bin/python tools/draw_progress_figures_20261019.py
/home/lurui/envs/miniforge3/envs/r4det/bin/python tools/draw_experiment_tables_20261019.py
/home/lurui/envs/miniforge3/envs/r4det/bin/python tools/draw_rssm_architecture_variants_20261019.py
```

每张图同时提供 PNG（汇报直接插入）、PDF（矢量）、SVG（可再编辑）。

## 统一口径

- 主指标：`pts_bbox/KITTI/Overall_3D_moderate`
  = `(Ped@0.25 + Cyc@0.25 + Car@0.5 + Truck@0.5) / 4`。
- 窗口均值：ep12–16 五轮均值；全轮峰值：所有 epoch 的最大值。
- 三 seed 基线：窗口均值 `40.4400 ± 1.3475`，峰值均值 `41.8296 ± 1.3843`。
- 单 seed 结果不能直接与三 seed 均值比“大幅提升”；模块效应必须放进
  seed 零假设的范围内解释。

## 图目录与讲法

| 图 | 内容 | 建议放在哪一页 | 数据来源 / 注意事项 |
|---|---|---|---|
| `fig01_pipeline` | 当前主线：R4Det + GP-MSF + RSSM，可选互补 readout | 方法总览 / 网络结构第一页 | 结构示意；GP-MSF 只取当前帧，不读 GT、未来帧；readout 是冻结后处理 |
| `fig02_gpmsf_module` | GP-MSF 内部：共享米制地址、原生多尺度证据、双向配对、masked softmax、null/fallback、零初始化残差 | 方法细节 | `docs/geometry_multiscale_fusion_design_20261013.md`；示意图，不是逐层代码图 |
| `fig03_main_results` | 窗口均值 vs 全轮峰值：三 seed 基线、GP-MSF BPTT0、arm A、MCI-v2、C1、readout | 主结果 | `work_dirs/*.log.json`；不同 run 的 seed/epoch 不同。readout 不是新检测器，且同一 val 已被查看 |
| `fig04_training_curves` | (a) 基线三 seed 与 GP-MSF 两臂逐 epoch 曲线；(b) MCI-v2、C1、BalancedPredictive v1/v2 | 训练动态 / 附录 | 曲线来自日志；MCI/C1 未跑满 24e，balanced 为单卡 12e，BN/有效 batch 不同，不能与三卡主线直接横比 |
| `fig05_gpmsf_decomposition` | GP-MSF 增益的类别拆解：Car 是主要来源，Ped 在 BPTT0 下反向抵消 | 机制分析 | `docs/training_runs_full.md` §108.2 表 2；分量口径 Ped/Cyc@0.25，Car/Truck@0.5 |
| `fig06_seed_noise` | 模块效应 vs 纯 seed 变化；Overall/Car 的 seed sd、range 与模块最大效应 | “为什么 +0.2/+0.8 不能写成有效” | 三 seed 基线与 GP-MSF 两臂日志；seed range 是已观测零假设，不是通用显著性阈值 |
| `fig07_pre_nms_funnel` | pre-NMS 候选漏斗：raw→topK→score→NMS→final 的 GT 覆盖率与逐阶段 GT loss | 瓶颈定位 / 负结果 | `docs/training_runs_full.md` §125–§129；覆盖率/loss 审计，不是 AP |
| `fig08_mechanism_z_prior` | (a) z 干预 zero_z / prior_only / shuffle_z；(b) prior 与 persistence 的 next-frame R² 对比 | RSSM 机制诊断 | §49（z 干预）、§107.8/§107.9（三视界预测探针）；balanced v2 为 ep8 初步读数，run 仍在进行 |
| `fig09_timeline` | 9/22→10/19 研究时间线：加模块 → 机制可证伪 → 找真瓶颈 | 开场或总结 | 各阶段代表数字来自对应 run；用于叙事，不替代明细表 |

## 网络架构图（fig15–fig19）

这组图与前面的结果图分开画：fig15 是六张卡片的总览，fig16–fig19 是当前几个
单变量的细节图。版式沿用 `assets/r4det_rssm_adapted.png`：绿色 `h`、棋盘格 `z`、
蓝色图像/编码器、紫色 prior/posterior/decoder、橙色“相对主线的结构变化”、
红色检测头。时间展开的 Dreamer 风格三帧图仍以 `assets/r4det_rssm_adapted.png`
为准；这里聚焦“每个变体改了哪一块”，不重复画 t−2/t−1/t 三帧。

| 图 | 内容 | 讲法 / 注意事项 |
|---|---|---|
| `fig15_arch_overview` | 六卡总览：主线、GP-MSF、MCI-v2、BalancedPred、MCI-Pred、互补 readout | 一页讲清“共同骨架 + 每个实验只改哪一处”；适合作为方法页开头 |
| `fig16_arch_gpmsf` | GP-MSF 前端细节：原生 P2–P4 / R0–R2 抽头、共享米制地址、双向采样、masked softmax、null/fallback、零初始化残差；RSSM/head 不变 | 强调 GP-MSF 只读当前帧原生层、预测深度与标定，不读 GT；BPTT0 与 arm A（BPTT1）只差时序反传深度 |
| `fig17_arch_mci_v2` | MCI-v2 时序单元：Doppler/模态 bus；C1 Doppler 条件化偏移；C2 `e_obs = e_t + obs_proj([c_cam·e_cam, c_mot·e_mot])`；C3 动态 GRU 门；innovation posterior；correct/readout 两个可靠性门 | MCI-Pred 在同一张图里用虚线框标出：只多一个 `g(h_t, μ_p) → ê_{t+1}` 预测头；所有新增路径零初始化，action_dim=0 |
| `fig18_arch_balanced_pred` | BalancedPredictive：KL balancing（`L_dyn` prior-only、`L_rep` posterior-only）、per-cell free-bits、下一帧预测；右侧列 v1/v2 的 schedule 差异 | 这是训练目标改动，不是新的时序结构；v1 用 `pred_weight=1.0` + KL ramp ep0–5，v2 用 `3.0` + KL 常数 1.0。两者都是单卡 12e screen，AP 不能与三卡主线直接排名 |
| `fig19_arch_readout` | 冻结的类互补后处理：Car 图像几何头、Truck source-only 质量头、Ped/Cyc 原样保留，按类 merge 后再做官方 KITTI eval | 不是新检测器，也不是 RSSM 学术贡献；不重跑 NMS/topK，部署不读 GT。窗口 43.268 vs arm A source 42.129（+1.139），未过 +2 效应门 |

注意：

- 这些是结构示意图，不是逐层张量图；通道数、帧数、采样点数是标注，不是按比例画的。
- `fig16` 的 GP-MSF 与 `fig17` 的 MCI-v2 都保留主线的 `output = x_t + output_proj(z_t)` 骨架；
  图中只把新增/被替换的路径画成橙色。
- `fig17` 的 `gate_in` 写作 `[c_cam, c_mot, |ν|]` 是简写：代码里 `|ν|` 先经过
  `innovation_mag_conv`（1×1）降维，再与两个 confidence map 拼接。
- `fig18` 的 `L_KL` 已经包含 `β_dyn/β_rep` 权重；per-cell free-bits 是
  `Σ_c KL_c` 后按 cell clamp 到 1.0 nat，再除以 `latent_dim`。
- `fig19` 的 `+1.139` 是对固定 arm A source 的窗口差，不是对主线的差；
  同一 val 已被查看，且是 post-hoc 类互补组合，不能写成独立验证。

## 汇报时建议的主线

1. **结构上**：GP-MSF 把融合从“BEV 上拼接”改成“在共享米制地址上重新取原生多尺度证据”，
   并保留 null/fallback 与零初始化残差；RSSM 继续做时序状态。
2. **结果上**：主指标尚未出现可证实的“大幅提升”。GP-MSF BPTT0 相对同 seed 基线
   `+0.17`，arm A 相对三 seed 均值 `+0.79`，都小于 seed 噪声（Overall seed range 4.44）。
3. **机制上**：GP-MSF 的增益高度集中在 Car 3D 紧框（BPTT0 的 Car 贡献 `+1.460`，
   是净增益的 110%），Ped 反向抵消；RSSM 的 z 有因果通道，但 shuffle 后信息几乎消失，
   prior 仍追不上 persistence（win < 0.5），说明当前随机 latent 更像 h_t 的有损副本。
4. **瓶颈上**：pre-NMS topK 已经造成约 `-17.4 pt` 的 GT 覆盖损失，后续 AP 瓶颈不能只在
   融合模块里找；互补 readout 能到 `+1.14/+1.17`，但属于同 val 后处理，未过 `+2` 效应门。

## 口径提醒

- 图中“strict”在仓库内指 IoU 0.5（Car/Truck 的 3D moderate），不是 KITTI 官方 0.7。
- 单 seed 的窗口均值与峰值来自同一条 run；不要把峰值当作成熟均值。
- 任何 +1 左右的提升，先对照 `fig06` 的 seed 零假设，再决定是否写成“有效”。

## 表格式对比图（fig10–fig14）

沿用 `assets/r4det_paper_table_three_way.png` 的版式：深蓝表头、3D/BEV 分组、
逐类列、橙色 Δ 行。每个实验单独一张，上半部分是窗口逐类表，下半部分是
Overall 3D 的窗口/峰值汇总。

| 图 | 对比对象 | 口径 | 一句话结论 |
|---|---|---|---|
| `fig10_table_gpmsf_bptt0_vs_main` | GP-MSF + BPTT0 vs 主线 seed0 | 窗口 ep12–16；峰值全轮 | 同 seed 窗口 +1.33、峰值 +1.44；对三 seed 均值只有 +0.17，仍在 seed 噪声内。Car 3D +5.84，Ped −1.29 |
| `fig11_table_gpmsf_armA_vs_main` | GP-MSF + BPTT1 arm A vs 主线 seed0 | 窗口 ep12–16；峰值全轮 | 同 seed 窗口 +1.95、峰值 +1.72；对三 seed 均值 +0.79。窗口四类均非负，Car/Ped 是主要来源 |
| `fig12_table_mci_v2_vs_main` | MCI-v2 vs 主线 seed0 | 窗口 ep12–16；峰值全轮 | 峰值 42.94 @ep7（+1.11 vs 三 seed 峰值均值），但窗口 39.38（−1.06 vs 三 seed 窗口均值）；Ped 窗口 23.10 是回落主因。峰值只作诊断 |
| `fig13_table_balanced_v1_vs_main` | BalancedPredictive v1 vs 主线 seed0 | 窗口 ep8–12（12e 单卡最后五轮）；峰值全轮 | 窗口 42.08（+2.18 vs 三 seed ep8–12）、峰值 42.93（+1.10 vs 三 seed 峰值均值）；单卡 BN/有效 batch 不同，不能直接排名 |
| `fig14_table_readout_vs_armA` | 互补 readout vs arm A source | 窗口 ep12–16；峰值各 reader R_ep | 两 seed 窗口 43.27（+1.14 vs source 42.13），峰值 43.51（+1.38）；Car/Truck 增益，Ped/Cyc 不变。冻结后处理、同一已查看 val，原 +2 门未过 |

注意：

- `fig10`–`fig13` 的“主线 seed0”是 `fgfull_N4_no2d_igdr_2x4_24e_seed0`；三 seed 参考是跨 seed 均值，不是配对差值。
- `fig13` 用 ep8–12 对齐 12e 单卡的训练阶段，但仍是单卡 vs 三卡，Δ 只作方向参考。
- `fig14` 的基线是固定 arm A source（D_ep16 batch1 = 42.1288），不是主线；readout 的 +1.14 不能写成“对主线的 +1.14”。
- 所有表里的 Overall 都是四类均值（Ped/Cyc@0.25，Car/Truck@0.5）；strict 在仓库内指 IoU 0.5。

重新生成：

```bash
/home/lurui/envs/miniforge3/envs/r4det/bin/python tools/draw_experiment_tables_20261019.py
```

