# 2026-09-22 → 2026-10-19 汇报图包

生成脚本：

- `tools/draw_progress_figures_20261019.py`：fig01–fig09
- `tools/draw_experiment_tables_20261019.py`：fig10–fig14、fig21
- `tools/draw_rssm_variants_adapted_20261020.py`：fig15–fig20、fig16b 与 fig18b（复用 `assets/r4det_rssm_adapted.png` 的版式）

重新生成：

```bash
/home/lurui/envs/miniforge3/envs/r4det/bin/python tools/draw_progress_figures_20261019.py
/home/lurui/envs/miniforge3/envs/r4det/bin/python tools/draw_experiment_tables_20261019.py
/home/lurui/envs/miniforge3/envs/r4det/bin/python tools/draw_rssm_variants_adapted_20261020.py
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

## 网络架构图（fig15–fig20, fig16b, fig18b）

这组图沿用主线世界模型的版式（1800×930）与配色：绿色 `h_t`、棋盘格 `z_t`、
蓝色 `enc`、紫色 `dec`、橙色“相对主线的结构改动”、右侧 loss 卡和底部 legend。
fig16–fig20 与 fig18b 全部保留三帧 `t−2 / t−1 / t` 骨架，便于逐图对照：
fig16 在三帧骨架上加一条 GP-MSF 前端单行网络流；fig18b 在三帧骨架上把右侧
预测器/目标卡换成 v1 版本；fig16b 是 GP-MSF 的局部放大图，单独讲这个前端时使用。
fig15 是六卡总览；fig16–fig20、fig16b 与 fig18b 是细节图。
所有图同时提供 PNG / PDF / SVG。

| 图 | 内容 | 讲法 / 注意事项 |
|---|---|---|
| `fig15_arch_overview` | 六卡总览：主线、GP-MSF、MCI-v2、MCI-Pred、BalancedPred、互补 readout | 一页讲清“共同骨架 + 每个实验只改哪一处”；适合作为方法页开头 |
| `fig16_arch_gpmsf` | GP-MSF：三帧 RSSM 骨架不变；顶部单行前端网络流 `C/R → Q + 4 米制地址 → 相机 P2–P4 / 雷达 R0–R2 采样 → level softmax → pair + null → M_R/M_I → 零初始化残差 → ConcatConv → x_t`；每个 `x_t` 标注 `via GP-MSF` | 强调这是逐帧前端，不是新的时序模块；`x_t` 仍进入同一套 RSSM；两条支路读同一米制地址但各自的 native pyramid；无回波只屏蔽雷达候选；BPTT0 与 arm A 只差时序反传深度 |
| `fig16b_arch_gpmsf_detail` | GP-MSF 局部放大：`C/R → Q + K=4 米制地址`；相机支路 `Project → Sample P2/P3/P4 → Level softmax → I_h`，雷达支路 `Echo support → Sample R0/R1/R2 → Level softmax → R_h`；右侧 `Pair + null → M_R/M_I → Zero-init residual → C_new/R_new → ConcatConv → x_t`，并画出 `C/R` skip | 单独讲 GP-MSF 时用这张，一眼看清“两条支路读同一地址、各自采样、只在消息层配对”；三帧 fig16 用来和 RSSM 对齐。`K=4`、`null`、零初始化残差和 `C/R` skip 都在图上；无 GT、无未来帧 |
| `fig17_arch_mci_v2` | MCI-v2：顶部 measurement bus；C1 Doppler 条件化偏移；C2 `e_obs = e_t + obs_proj([c_cam·e_cam, c_mot·e_mot])`；C3 动态 GRU 门；innovation posterior；右侧 C3/C4 gate 卡 | `velocity_bev=7ch`、`camera_bev=256ch`、`e_mot=32`、`e_cam=64`；所有新增路径零初始化，`action_dim=0`，step 0 与主线逐位一致 |
| `fig18_arch_balanced_pred` | BalancedPredictive：三帧骨架不变；右侧下一帧预测头 + KL balancing / per-cell free-bits 卡 | 这是训练目标改动，不是新的时序结构；v1 用 `pred_weight=1.0` + KL ramp ep0–5，v2 用 `3.0` + KL 常数 1.0。两者都是单卡 12e screen，AP 不能与三卡主线直接排名 |
| `fig18b_arch_balanced_pred_v1` | BalancedPredictive v1：三帧 RSSM 骨架不变；右侧预测器卡 `[h_t, μ_p] → Conv3×3 512→128 → Conv3×3 128→256 → ê_{t+1}`，目标 `sg(e_{t+1}) → SmoothL1 → L_pred ×1.0`；下方目标卡 `L_dyn/L_rep → per-cell free-bits → L_KL`；最后一个 `h_t` 上标 `g` | v1 与 v2 网络本体相同，只差 `pred_weight=1.0` 与 `kl_scale` 0→1（ep0–5）；`L_pred` 不被 `kl_scale` 门控，从 step 1 起生效。ep12 probe：cal_gap −0.0353、win 0.423、`PRIOR_BELOW_PERSISTENCE`；AP 峰值 42.93@ep8 仅作趋势，不能与三卡主线排名 |
| `fig19_arch_readout` | 冻结的类互补后处理：Car 图像几何细化但保留原分数、Truck 保留原框并用 `sqrt(s_src·σ(pred IoU))` 重打分、Ped/Cyc 原样保留，按类 merge 后做官方 KITTI eval | 不是新检测器，也不是 RSSM 学术贡献；不重跑 NMS/topK，部署不读 GT。窗口 43.268 vs arm A source 42.129（+1.139），未过 +2 效应门 |
| `fig20_arch_mci_pred` | MCI-Pred：MCI-v2 的 C1–C4 不变，新增 C5 `g(h_t, μ_p) → e_hat_{t+1}` 预测头与 `L_pred`（`pred_weight=3.0`、KL 常数 1.0、LR warmup 1000） | 单独成图，避免和 MCI-v2 混在一起；预测目标是 detach 的下一帧 encoded observation `e_{t+1}` |

注意：

- 这些是结构示意图，不是逐层张量图；通道数、帧数、采样点数是标注，不是按比例画的。
- `fig16`–`fig20`、`fig16b` 与 `fig18b` 全部保留主线的三帧骨架和
  `output = x_t + output_proj(z_t)`；fig16 的 GP-MSF 画在三帧 `x_t` 之前，
  是逐帧前端，输出仍接同一个 `fusion_conv`/RSSM；fig16b 只把这条前端单独放大，
  不重复 RSSM 骨架；fig18b 的差异只在右侧预测器/目标卡和调度，不改
  `h_t/z_t/enc/dec` 主路径。橙色/黄色/紫色带只标出该变体新增或被替换的路径。
- `fig17` / `fig20` 的 `gate_in` 写作 `[c_cam, c_mot, |ν|]` 是简写：代码里 `|ν|` 先经过
  `innovation_mag_conv`（1×1）降维，再与两个 confidence map 拼接。
- `fig17` 的 correct gate 用 deviation form `z_t = z_sel + dev_c·(z_sel − μ_p)`，
  等价于 `g_c = 1 + dev_c`；这样 `dev_c=0` 时 `z_t == z_sel` 是逐位相等。
- `fig18` 的 `L_KL` 已经包含 `β_dyn/β_rep` 权重；per-cell free-bits 是
  `Σ_c KL_c` 后按 cell clamp 到 1.0 nat，再除以 `latent_dim`。
- `fig18b` 里 `ê_{t+1}` 是当前 step 的预测，实现上缓存到下一 step 才与
  `sg(e_{t+1})` 比较（图注 "buffered one step"）；`kl_scale` 只门控 `L_KL`，
  `L_pred` 从 step 1 起始终生效。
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

## 表格式对比图（fig10–fig14、fig21）

沿用 `assets/r4det_paper_table_three_way.png` 的版式：深蓝表头、3D/BEV 分组、
逐类列、橙色 Δ 行。每个实验单独一张。`fig11` / `fig13` / `fig21` 用五行单表
（基线、实验窗口均值、均值 Δ、实验峰值、峰值 Δ，均值对与峰值对各自同色）；
`fig10` / `fig12` / `fig14` 保留上半部分窗口逐类表、下半部分 Overall 3D 汇总。

| 图 | 对比对象 | 口径 | 一句话结论 |
|---|---|---|---|
| `fig10_table_gpmsf_bptt0_vs_main` | GP-MSF + BPTT0 vs 主线 seed0 | 窗口 ep12–16；峰值全轮 | 同 seed 窗口 +1.33、峰值 +1.44；对三 seed 均值只有 +0.17，仍在 seed 噪声内。Car 3D +5.84，Ped −1.29 |
| `fig11_table_gpmsf_armA_vs_main` | GP-MSF + BPTT1 arm A vs 主线 seed0 | 窗口 ep12–16；峰值全轮 | 同 seed 窗口 +1.95、峰值 +1.72；对三 seed 均值 +0.79。窗口四类均非负，Car/Ped 是主要来源 |
| `fig12_table_mci_v2_vs_main` | MCI-v2 vs 主线 seed0 | 窗口 ep12–16；峰值全轮 | 峰值 42.94 @ep7（+1.11 vs 三 seed 峰值均值），但窗口 39.38（−1.06 vs 三 seed 窗口均值）；Ped 窗口 23.10 是回落主因。峰值只作诊断 |
| `fig13_table_balanced_v1_vs_main` | BalancedPredictive v1 vs 主线 seed0 | 窗口 ep8–12（12e 单卡最后五轮）；峰值全轮 | 窗口 42.08（+2.18 vs 三 seed ep8–12）、峰值 42.93（+1.10 vs 三 seed 峰值均值）；单卡 BN/有效 batch 不同，不能直接排名 |
| `fig14_table_readout_vs_armA` | 互补 readout vs arm A source | 窗口 ep12–16；峰值各 reader R_ep | 两 seed 窗口 43.27（+1.14 vs source 42.13），峰值 43.51（+1.38）；Car/Truck 增益，Ped/Cyc 不变。冻结后处理、同一已查看 val，原 +2 门未过 |
| `fig21_table_mci_pred_vs_main` | MCI-Pred（BalancedPredictive v2 + MCI）vs 主线 seed0 | 窗口 ep12–16；峰值全轮 | 同 seed 窗口 40.47（+1.19）、峰值 42.09 @ep15（+1.70）；相对 MCI-v2 窗口 +1.09（Ped loose +5.51、Car strict −2.53），峰值 −0.86；组合臂且 G2 探针未执行，机制 UNRESOLVED |

注意：

- `fig10`–`fig13`、`fig21` 的“主线 seed0”是 `fgfull_N4_no2d_igdr_2x4_24e_seed0`；三 seed 参考是跨 seed 均值，不是配对差值。
- `fig13` 用 ep8–12 对齐 12e 单卡的训练阶段，但仍是单卡 vs 三卡，Δ 只作方向参考。
- `fig21` 是结构 + KL 相位 + LR warmup 的组合臂，峰值 @ep15 为奇数 epoch、无落盘权重；G2 机制探针未执行，机制结论为 UNRESOLVED。
- `fig14` 的基线是固定 arm A source（D_ep16 batch1 = 42.1288），不是主线；readout 的 +1.14 不能写成“对主线的 +1.14”。
- 所有表里的 Overall 都是四类均值（Ped/Cyc@0.25，Car/Truck@0.5）；strict 在仓库内指 IoU 0.5。

重新生成：

```bash
/home/lurui/envs/miniforge3/envs/r4det/bin/python tools/draw_experiment_tables_20261019.py
```

