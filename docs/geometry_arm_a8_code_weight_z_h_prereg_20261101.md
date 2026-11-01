# Geometry A8：z/height 定向 code weight 24e 预注册（2026-11-01）

> 本文件在 24e 启动前冻结。父计划：
> `docs/geometry_improvement_plan_20261025.md` 的 A8；上游统一基线记录：
> `docs/training_runs_full.md` §172、§175。

## 1. 问题与唯一变量

A8 只检验一个 config-only 假设：提高 encoded-box SmoothL1 中深度 `z` 与高度 `h`
的权重，是否能比 matched N3/BPTT0 mainline 更有效地利用 oracle 指出的
depth `+1.33` 与 height `+1.53` Overall headroom。

活性配置字段必须是：

```python
model.train_cfg.pts.code_weight = [2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 1.0]
```

代码审计确认 `Anchor3DHead.loss` 实际读取单数
`self.train_cfg.get('code_weight', None)`，并乘到 positive-box SmoothL1 权重；
父配置顶层的无消费 `code_weights` 变量不是本臂的活性路径。`Anchor3DHead`
的 SmoothL1 回归张量是 7 码；朝向由独立的 direction-classification loss 监督。
`DeltaXYZWLHRBBoxCoder` 与 head 组装确认本臂活性顺序为：

```text
[x, y, z, w, l, h, yaw_residual]
```

首次 launch 曾把父配置的无消费 8 元向量误接到活性字段，并在第一个 iteration
以 `tensor a (7) vs tensor b (8)` 失败；该次没有权重/val 产物，失败目录保留为
`a8_code_weight_z_h_seed0_20261101_contract_fail_8code`。修复后 launcher 必须
实例化 coder 并断言 `code_size == 7`，同时保留 resolved-diff-only 检查。

除了该 `code_weight`，相对 matched N3/BPTT0 config 不允许任何 resolved-config
diff。不改变数据、模型结构、seed、优化器、24e cosine、bs2+GA2、assigner、
Q/RSSM、loss scale 或 evaluator。

## 2. 运行协议

- config：`configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_code_weight_z_h_20261101.py`；
- GPU5/6/7 DDP3、seed0、deterministic、anomaly off；
- 24e、checkpoint every 2e、runtime-fixed entrypoint、numba-jit evaluator；
- work_dir：`/data/lurui/work_dirs/a8_code_weight_z_h_seed0_20261101`；
- 训练启动前必须验证 resolved diff 恰好只有上述一个字段，source snapshot
  commit/tree 与 runtime source SHA 一致。

## 3. 对照与统一口径

matched mainline seed0：

- ep12–16 Overall 3D moderate 区间均值：`38.5453`（n=5）；
- ep12–18 Overall 3D moderate 区间均值：`39.2083`（n=7）；
- 全轮峰值：`42.1409 @ ep9`；
- best saved：`41.3900 @ ep18`。

A8 结算必须同时报告 ep12–16、ep12–18、全轮峰值、best saved、完整逐 epoch
曲线、四类 strict/loose 与 BEV/2D，不得只报 BEST。

## 4. 主门与保护门

### AP GO

1. ep12–16 Overall 3D moderate 相对 matched seed0 提升 `>= +1.0`；
2. ep12–18 提升 `>= +1.0`；
3. 两个窗口必须同向为正，且运行完整、81 项 AP finite。

### 保护门

以下相对下降在两个窗口均不得低于 `-1.0`：

- `Pedestrian_3D_moderate_loose`
- `Cyclist_3D_moderate_loose`
- `Overall_2D_moderate`

`Overall_BEV_moderate` 两窗口相对不得低于 `-1.0`。若 Overall 主门通过但
保护门失败，裁决为 `MIXED_OR_FAIL`，不得扩 seed 或包装为正式方法。

### 机制诊断（解释用，不单独给 AP PASS）

训练结束后在 ep16/ep18 checkpoint 上做同源近失带几何审计，至少报告：

- Car/Truck near-band `|Δz|`、`|Δh|` 与尺寸分量；
- GT-pred paired component oracle 与 TP/near/miss 计数；
- `loss_bbox` 的逐 epoch 稳定性。

预期方向是 Car/Truck 的 `z` 或 `h` 误差下降；若 AP 上涨但两个目标分量均不降，
必须明确写成“未识别到预期几何机制，收益可能来自训练轨迹重排”，不能声称 A8
机制已验证。

## 5. 中途停止与后续边界

- 前 200 iter 若出现 NaN/OOM、grad 非有限、config/source 漂移，立即停止并修复；
- ep18 若两个 AP 窗口均低于 matched baseline `-1.0`，且保护门同时击穿，可受控
  停止，不跑满 ep24；
- 本臂是单 seed screen；AP GO 才允许讨论正式复现/组合，不能直接扩 3 seed；
- AP 不足时按计划关闭 A8，不扫 `2.5/3.0` 权重、不只加 `z`/只加 `h` 拟合同一
  失败轨迹；
- 不将 A8 与 A1/A11 loss 或结构臂同时合并；组合臂必须另行预注册。

## 6. 产物

- config、runtime receipt、完整 log/log.json、逐 epoch checkpoint；
- source commit/tree、config/runtime SHA、`LAUNCHED`/`controller.log`；
- ep12–16/ep12–18、全轮峰值、best saved、四类和近失带诊断；
- 正式结算后写 evidence，并更新 `docs/training_runs_full.md` 与 `docs/todo.md`。
