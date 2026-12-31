# StageB Max v9 根因修复 500-iter 预检与 step500 机制探针（2026-12-26）

- 时间：10:09–10:32 UTC / 18:09–18:32 UTC+8；GPU6 UUID `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`，只读/预检，未触碰 GPU5/GPU7 正式训练。
- 配置：`configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v9_18e.py`（继承 v8；StageA-Max ep3 初始化；`use_igdr=True`；SGCB/DKP + prior_readout + history consumer 根因修复）。
- 预检：`stageB_v6_stageAmax_max_v9_preflight500_20261226`，`EXIT=0`；50 条日志记录（iter10–490）全 finite；peak memory `21115 MiB`，`~2.65 s/iter`；`stat_clamped_ratio=0`；step500 checkpoint `1.1G`。
- 机制探针：`/data/lurui/work_dirs/stageB_v8_mechanism_probes_20261226/probe_v9_final_step500_4b.json`（4 batch，seed0，分支替换探针）。

## 修复内容

1. **SGCB logvar**：回归 NLL 固定 sigma，不再让 logvar 优化回归残差；logvar 仅由 detached-target calibration（`logvar_reg=0.1`）训练，保留校准语义，避免向 clamp 地板塌缩。
2. **SGCB/DKP keypoint**：采样实际 decoded box 几何，删除 anchor ±max_delta 的 center/size 隐式截断；无效框只记录 OOB/size-floor 诊断，不篡改被 refine 的框；修正 train/eval 几何不一致。
3. **prior_readout**：`input_norm='cell_rms'`，只归一化特征通道，保留 reliability/consistency 标量；消除 per-cell 范数离群点导致的 evidence→readout 漂移。
4. **history_consumer**：`norm='cell_rms'` + 有符号 `tanh` 零初始化门；删除未使用的 `nonneg_tanh` 死分支；残差幅度受控，gate 不饱和。

## 500-iter preflight 读数（iter490 vs v8 iter450 参考）

| 指标 | v9 iter490 | v8 参考 |
|---|---:|---:|
| SGCB logvar pos mean | -3.708 | -1.28 |
| logvar floor ratio | **0.0** | 0.57 |
| logvar target MAE | 1.750（从 3.35 下降） | 未测/较高 |
| DKP keypoint clip ratio | **0.0** | 0.084 |
| DKP OOB pos ratio | 0.00385 | — |
| DKP size-floor pos ratio | **0.0** | — |
| prior_readout cls_res_abs_mean | 0.0570 | 0.051 |
| history gate active ratio | **0.405** | 0.225 |
| history gate saturated ratio | **0.0** | 0.0007 |
| history residual norm | 341.7 | 1034 |
| prior_std / posterior_std | 0.9486 / 0.9143（margin 0.0343） | 0.949 / 0.921（margin 0.028） |
| KL raw / effective | 0.1769 / 0.0438 | 0.0411（raw==eff，不同口径） |
| IGDR support ratio | 0.0164 | 0.011–0.028 |

## step500 探针（4 batch）

- **history consumer**：gate abs mean `0.0972–0.0985`、active `0.410–0.416`、saturated `0`；residual/ref RMS `0.094–0.095`（v8 为 `0.21–0.28`）。branch-off Δdet_sum：`+0.00169, -0.00408, +0.00008, -0.00108`，mean `-0.00085`，2/4 负；效应幅度已较 v8 大幅缩小，但符号仍非一致为正。
- **prior_readout**：`evidence_input_rms_mean 0.9959–0.9962`、max `0.9985`（v8 max ~17×）；cls residual `0.0641–0.0648`；corr(cls_res, evidence_rms) `0.146, -0.300, 0.090, 0.112`，不再呈 v8 的 `.77–.85` 共变。
- **SGCB/DKP**：4 batch 探针 `logvar_floor=0.0`，target MAE `1.75–2.13`；正样本 `oob_pos=0.0`，size-floor `0.0`；说明正样本几何不再被隐式截断。
- **IGDR support**：与 GT 框单元对比，recall `0.19–0.68`，precision `0.15–0.35`；support ratio ~1.6%；该比例与物体 footprint 同阶，问题是 proposal/mask 投影的 precision/recall，不是简单的“支持太稀疏”，因此本轮不做盲目膨胀/阈值调参；后续若要改，应走 proposal confidence / soft mask support 的单变量实验。

## 结论与状态

- v9 的 SGCB logvar、DKP 采样几何、prior_readout cell-RMS、history cell-RMS 均已在 step500 预检和机制探针中验证，无 NaN、无 clamp、logvar floor=0、gate active 40%、residual/ref 9.4%。
- 未证明的内容：history branch-off 符号仍不一致；IGDR support 精度/召回未改；新 v9 还没有 val AP；尚未发射 18e 正式训练。
- 证据：本目录 REPORT；preflight `/data/lurui/work_dirs/stageB_v6_stageAmax_max_v9_preflight500_20261226/`；probe `/data/lurui/work_dirs/stageB_v8_mechanism_probes_20261226/probe_v9_final_step500_4b.json`。
