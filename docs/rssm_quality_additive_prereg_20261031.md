# Additive bias-free RSSM quality residual on a frozen Q-only readout（2026-10-31，开跑前冻结）

## 1. 背景与问题

§181 的联合训练 arm 得到 `MECHANISM_GO / NOT METHOD_GO`：

- `real−zero` Overall 3D 三 producer 均值 `+0.5350`，3/3 正；
- 但 `real−qoff` 均值 `+0.5339`，低于 §179 Q-only control `+0.6630`；
- 联合训练时 `conv_iou.bias` 与 RSSM residual 的最终 bias 逐元素相等，使 zero 模式
  不再是训练后的严格 Q-only 函数。

本实验只回答：

> 在完全冻结 Q-only 质量读出的条件下，训练一个零初始化、无最终 bias 的 RSSM
> additive residual，能否在 Q-only 之上继续提高 candidate quality？

## 2. 唯一机制变量

- 起点固定为每个 producer seed 对应的 §179 Q-only `epoch_4.pth`；
- `pts_bbox_head.conv_iou` **完全冻结**，不再参与训练；
- `rssm_quality_proj: 512→64→48`，输入为
  `cat([h_t.detach(), z_t.detach()])`；
- 最终 1×1 conv **无 bias**，weight zero-init；
- 因此 `zero` context 在任意训练步都严格输出 0，模型退化为完全相同的 Q-only；
- 唯一可训练参数为：
  - `rssm_quality_proj.0.weight`：32,768；
  - `rssm_quality_proj.2.weight`：3,072；
  - 合计 **35,840**。

不启用 PPR、predictor、future oracle、JEPA、multi-step、foreground mask、Doppler action
或其他 RSSM 新损失。

## 3. 冻结配方与运行预算

- producer seeds：0/1/2；
- Q-only checkpoint：
  `qonly_ep24_threeproducer_seed{seed}_20261031/epoch_4.pth`；
- Q/RSSM residual 训练 seed：0；
- 4e cosine，AdamW `lr=5e-4`、betas `(0.95,0.99)`、weight decay `0.01`，
  cumulative iters=2；与 §179 Q-only 训练预算一致；
- GPU：seed0→5、seed1→6、seed2→7；DDP world size 1，deterministic，anomaly off；
- 除 `rssm_quality_proj` 外，全部参数 `requires_grad=False`，且所有冻结模块保持
  eval mode，防止 BatchNorm 漂移。

## 4. 同 checkpoint 部署读数

1. `qonly`：§179 已冻结的 Q-only ep4 result，作为外部加法基线；
2. `qoff`：本 checkpoint 关闭 `iou_score_fusion`；
3. `zero`：开启 Q fusion，RSSM context 全零；必须先严格复现 Q-only；
4. `shift`：开启 Q fusion，context 空间 roll 半张图；
5. `real`：开启 Q fusion，真实 detached `h/z`。

主机制比较：`real−zero`。空间控制：`real−shift`。总部署收益：`real−qoff`。
四路实验评估共用同一个 ep4 checkpoint、2,040 帧 val split 与 deterministic seed0。
该 split 已用于训练期 val，不是独立 test。

## 5. 门控

### S0 / harness

- zero-init 时 real 输出与 Q-only 逐位一致；
- 可训练参数恰为 35,840，`conv_iou`、producer、RSSM 全部冻结；
- `rssm_quality_context` 非零且 detach；
- `zero` 与 `qonly` 的 81 项 AP 最大绝对差 `<= 1e-4`；
- 四路 81 项 AP 全部 finite，非 residual tensor 与 Q-only checkpoint bit-identical。

### MECHANISM_GO

同时满足：

1. `real−zero` Overall 3D moderate 三 producer 均值 `>= +0.10`，至少 2/3 为正；
2. `real−shift` Overall 3D moderate 三 producer 均值 `>= +0.05`，至少 2/3 为正；
3. Ped/Cyc 3D strict 与 Overall 2D 单 seed 跌幅均不超过 `0.50`；
4. S0 / harness 全部 PASS。

### METHOD_GO

在 MECHANISM_GO 基础上：

- `real−zero` Overall 3D moderate 三 producer 均值 `>= +0.20`；
- 三个 producer 的 `real−zero` 均为正。

MECHANISM_GO 只说明 RSSM residual 有可测增量；METHOD_GO 才允许把该 additive
readout 作为正式候选方法。

### PARTIAL / FAIL

- 均值增量不足、混合方向或只过机制门：PARTIAL；
- `real−zero <= 0`、保护门击穿、zero 不复现 Q-only、tensor 漂移或数值失败：FAIL；
- 不根据结果改 hidden size、context 通道、学习率、epoch 或 quality 标签后再判。

## 6. 产物

- per-seed：`summary.json`、四路 `result.json/predictions.pkl/SHA256SUMS`、
  `checkpoint_equivalence.json`、runtime receipts；
- 汇总：
  `/data/lurui/work_dirs/rssm_quality_additive_ep24_threeproducer_verdict.{json,md}`；
- 正式结算时另写 evidence，并更新 `docs/training_runs_full.md` / `docs/todo.md`。

预计 4e 训练约 4.5 小时，三 seed 四路评估并行约 25 分钟。
