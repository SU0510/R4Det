# WM-0：prior-use / frame-drop 零训练底数预注册（2026-11-01）

> 目标：在训练任何新载体之前，先测量现有 RSSM prior 在检测任务中的实际可用度。
> 本臂是只读诊断，不是方法训练，不改 checkpoint、不更新参数。

## 1. 问题

现有主线和 PPR/balanced-prior 系列在 full-observation 当前帧检测上使用 posterior，
或者把 `[h_t, mu_p]` 接到 readout。现有证据尚未直接回答：

> 当当前帧的 posterior/residual 被拿掉时，prior 路径还能保留多少检测能力？

本臂先测现有 checkpoint，而不是新建 predictor。它回答的是“prior 是否值得继续做消费者”，
并为 WM-1（严格 prior）和 WM-2（compact state）提供底数。

## 2. 三种模式

在完整 2040 帧 val 上逐条回放，固定 batch=1、deterministic、GPU4：

- `k=0`：正常 posterior 检测，作为 baseline。
- `k=1`：当前帧 posterior 替换为 prior mean，并从 RSSM 输出中移除当前 `feat` 的残差旁路。
- `k=2`：在 k=1 基础上，最近一帧历史 posterior 也替换为 prior。对于历史无效的早期序列，
  记录实际发生的 drop 次数。

实现使用 `me_rssm/sanity/eval_prior_frame_drop.py`，在 `tools/test_vod.py` 的 checkpoint
load 之后进行 process-local monkey patch；不写回 checkpoint，不修改 config。

## 3. 已知边界

当前 `MotionAlignedRSSMFusion` 在 ConvGRU transition 前仍使用当前 `feat_t` 做
deformable alignment。因此本臂的 k=1/k2 是“prior-readout / current-feature-alignment”
诊断，不是严格无当前观测泄漏的 Dreamer prior。严格去泄漏必须是 WM-1，不能把本臂
结果冒充为严格 prior 证明。

## 4. 运行对象

第一轮固定使用已有 `missing_obs` ep12 checkpoint：

- config：`/data/lurui/work_dirs/missing_obs_12e_screen_seed0_20261026/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_missing_obs.py`
- checkpoint：`/data/lurui/work_dirs/missing_obs_12e_screen_seed0_20261026/epoch_12.pth`
- work_dir：`/data/lurui/work_dirs/wm0_prior_use_20261101/missing_obs_ep12_k{0,1,2}`

选择该 checkpoint 的理由：它是唯一显式在训练中引入 observation-drop / missing-base
压力的现役 checkpoint，最适合先测 prior-use 上限。之后才扩到 mainline、PPR 和
balanced-predictive checkpoint；不同 config/ckpt 不混在同一张 AP 排名表里。

## 5. 读数与裁决

每个 k 必须报告：

- 完整 Overall 3D/BEV/2D moderate、四类 strict/loose、81 项 AP finite；
- `k1 / k0` 与 `k2 / k0` 的 Overall 3D moderate AP 保持率；
- hook 统计：current/history prior calls、fallback 数、state/checkpoint hash；
- 失败或 fallback 的样本数，不能只看一个总 AP。

诊断标签（不授权训练，只决定下一步）：

- `PRIOR_USE_PARTIAL`：k1 Overall 3D 保持率 ≥ 0.50，且没有 81 项中的灾难性非有限结果；
- `PRIOR_USE_STRONG`：k1 ≥ 0.75 且整体 2D/BEV 保护门不低于 baseline − 1.0；
- `PRIOR_USE_CLOSED`：k1 < 0.50，或 current-prior fallback 覆盖不可接受；
- k2 与 h=1/h=2 prior-vs-persistence 仅作机制归因，不单独给 AP PASS。

## 6. 停止与后续

- 若 `PRIOR_USE_CLOSED`：不进入 WM-2；先做 WM-1 去泄漏和 compact state 诊断。
- 若 `PRIOR_USE_PARTIAL/STRONG`：仍不训练消费者；先登记 WM-1，并要求严格 prior 也过
  h=1 persistence 门。
- 任何结果都不能用 full-observation posterior AP 替代；WM-0 的 k=1/k2 才是本臂主读数。

## 7. 产物

- 每个 k 的 `predictions.pkl`、`ap.json`、`report.json`；
- 执行日志、config/checkpoint SHA、GPU 和运行时间；
- 汇总后更新 `docs/training_runs_full.md` 和 `docs/todo.md`。
