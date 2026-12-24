# Doppler action 6e → 24e continuation preregistration（2026-10-30，恢复前冻结）

## 1. 触发条件与问题

Doppler action 6e observation gate 已给出正向 early signal：

- ep4–6 Overall 3D moderate：`38.0206` vs matched seed0 `36.7421`，`Δ=+1.2784`（n=3）；
- 对三 seed baseline ep4–6 均值 `+1.5509`（baseline sample std `0.4374`）；
- action 六轮 `available=1.0`，mean `0.0102–0.0118`、max `2.25–3.44`；
- 但 ep5/ep6 Overall 为 `−0.5150/−1.4603`，ep1–6 峰值`39.3100@ep5`低于 baseline `40.2301@ep6`；
- Cyc loose ep4–6 `−6.5566`。

因此 6e 不是方法成功，也不能直接 retention；本续训只回答：

> 6e 的正向 Overall signal 能否在标准 ep12–16 与 ep12–18 窗口中稳定保留，
> 同时不把收益建立在不合格的 Cyc/Ped 损伤上？

## 2. 冻结配方与恢复边界

- **source snapshot**：`/data/lurui/source/r4det_doppler_cbf212e_20261030`
  - commit `cbf212ec86372a7c3b5adbd479215fdd413d50b2`
  - tree `65a62ef50537a04e75f133d3209e1bc866443394`
  - rssm_fusion SHA256 `d92522fc8fbf2f7e8d4b5fa148138dca1f19ee087bcccfae492703a7a823d1f6`
- **config**：`configs/r4det/TJ4D-R4Det_motion_doppler_action_N3_bptt0_6e_gate_20261028.py`
  - SHA256 `d2ba751d67b46ba415b557fed981a010936e847eb2a80e6f8cc57a6cf067ab85`
- **run dir**：`/data/lurui/work_dirs/motion_doppler_action_6e_gate_20261030`
- **恢复 checkpoint**：`epoch_6.pth`
  - SHA256 `af8d29407781f620bb84ea93771d29d5d39f4ad519e532ddec388932e9199f8f`
  - 已核验含 `meta.epoch=6`、optimizer 和 1136 项 state_dict。
- **恢复方式**：`--resume-from epoch_6.pth`，保持 DDP3 GPU5/6/7、seed0、24e cosine、
  bs2+GA2、deterministic、anomaly off；不重跑 ep1–6，不改 schedule、loss、数据或模型。
- 原 6e 日志保留；续训日志写入 `train_resume_ep6_to24.log`，不覆盖 `train.log`。

## 3. 统一读数口径

- 主窗口：ep12–16（n=5）与 ep12–18（n=7）Overall 3D moderate，按 epoch 等权。
- 逐类：Car/Truck strict、Pedestrian/Cyclist loose 的同窗口均值。
- 全轮峰值：ep1–24 最高 val 点 + epoch。
- best saved：实际保存 checkpoint 中的最高点，仅表示可用性。
- 对照：matched N3/BPTT0 seed0；三 seed mean/std 仅作上下文，不替代同 seed 配对。
- 必须同时报告 BEV/2D、81 项 AP、完整逐 epoch 曲线、Doppler action/KL/reconstruction/grad。

## 4. 续训门

### GO（只授权下一步三 seed/论文级确认）

同时满足：

1. Overall 3D moderate ep12–16 与 ep12–18 均 `>= +1.0`，且同号；
2. Cyclist loose 两窗口损失均 `<= 1.0`；
3. Pedestrian loose 两窗口损失均 `<= 1.0`；
4. Truck strict 两窗口损失均 `<= 1.0`；
5. Doppler 六轮后仍 `available >= 0.95`，action 非恒零，无数值崩溃。

### CONDITIONAL（不扩 seed，只做机制诊断）

- Overall 两窗口均 `>= +1.0`，但 Cyc/Ped 中至少一类损失落在 `(1.0, 2.0]`；或
  BEV/2D 与 3D 方向明显冲突。
- 只允许做逐 GT/候选/排序归因，不自动扩三 seed。

### FAIL

- Overall 任一主窗口 `< +1.0`；或
- Cyclist loose 任一主窗口损失 `> 2.0`；或
- Doppler unavailable / action 恒零 / NaN/OOM / 非受控训练崩溃。

## 5. early-stop 与后续

- 当 ep12–18 完整时，若命中 FAIL 条件，允许在 ep18 后受控停止；不继续消耗到 ep24。
- 若未命中 FAIL，继续到 ep24；最终按 §3 完整结算。
- 本续训未 GO 前不得扩展 Doppler seed1/2、不得接组合、不得改写为正式主方法。
- 若最终 FAIL，保留完整负结果与 Cyc/Ped 机制归因；若 GO，另行预注册三 seed 复现。
