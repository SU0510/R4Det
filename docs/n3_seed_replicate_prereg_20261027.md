# 预注册：N3/BPTT0 主线的 seed 复现（seed 1 vs seed 0）——噪声地板校准（2026-10-27，看结果前冻结）

## 1. 为什么要花一次 24e 预算做"没有新机制"的 run

A 簇（§163 N4、§164 Arm1、§165 A6a，以及 2026-10-27 结算的 C3 高度分箱）四个臂，
每一个都相对同一条 N3/BPTT0 基线（`fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022`）
报出「Car/Truck 升、Cyclist loose 降」的同一形状，而 Overall 双口径全部落在
`−1.72 ~ +0.70` 区间内。每一条结论都只对**一条基线 run**做比较，而这四条臂的全部
判读都依赖一个从未实测的量：**同一 config 换 seed 后，逐类区间均值能变多少**。

现有唯一可用的噪声参照是 2026-09 的 `fgfull_N4_no2d_igdr_2x4_24e_seed{0,1,2}`
三 seed 组（旧数据流、N4/seq_len=4），其 ep12–16 窗口给出：

| 指标 | seed0 | seed1 | seed2 | 极差 |
|---|---:|---:|---:|---:|
| Overall 3D moderate | 39.281 | 41.918 | 40.121 | 2.637 |
| Car strict | 47.840 | 53.950 | 50.930 | 6.110 |
| Truck strict | 29.725 | 31.362 | 32.582 | 2.857 |
| Cyclist loose | 48.631 | 53.253 | 49.401 | 4.622 |
| Pedestrian loose | 30.928 | 29.109 | 27.569 | 3.359 |

若这一量级对现役基线同样成立，则 A 簇四个臂的 Overall 差值（最大 `+0.6992`）全部
小于一个 seed 的波动，**"判负"与"正结果"都不可判定**；而 Cyclist loose 的 `−4.2 ~ −8.2`
相对 4.6 的极差也只有 1–2 个 seed 的份量。旧三 seed 组是不同数据流/不同 seq_len，
只能当上界参照，不能直接搬用，因此必须在本 config 上实测一次。

## 2. 唯一变量

`seed 1 vs seed 0`。config、源码快照、数据、协议、GPU、预算逐项相同：

- config：`configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py`
  （SHA256 `0c6b1799a6f4eebfcbc4a0585e92f458938e9399895177c1508406ad24ae9330`，与 seed0 run 的
  `run_manifest.json` 记录一致）；
- 源码：冻结快照 `/data/lurui/source/r4det_b403963_20261022`
  （`source_commit b403963099c1f092c95182bc72bbdde9c85e83f1`、`source_tree a6ae2f0bce276ddda119e01865105180d72e7d44`），
  从快照目录直接启动，PYTHONPATH 指向快照，避免 workspace 后续改动（如 IoU loss nanfix）混入；
- 起点：`checkpoints/pretrained_tj4d.pth`（`5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b`）；
- 协议：DDP3 GPU 5/6/7、每 rank bs 2 + GA 2、deterministic、anomaly off、24e cosine、lr 1.5e-4、
  val 每轮 2040 帧、`checkpoint_config.interval=2`、numba-jit TJ4D evaluator。

**不改任何超参、不加任何模块、不换 checkpoint 选择规则。** 这不是一个新臂，是基线的第二个样本。

## 3. 预先固定的读数与判据（看结果前写下，事后不改）

读数沿用 `docs/training_runs_full.md` 顶部统一口径：

- **区间均值**：`Overall_3D_moderate` 的 ep12–16（n=5）与 ep12–18（n=7）等权均值；
- **全轮峰值**：所有 val epoch 的最高单点，必须写「值 + epoch」；
- **best saved**：实际操作中在盘上的 checkpoint 里的 val 最高点，只用于 checkpoint 可用性；
- 逐类：Car/Truck strict、Pedestrian/Cyclist loose 的同窗口均值。

由此得到本 config 的 seed 噪声估计 `σ_seed(metric) = |seed1 − seed0|`（n=2，向上取保守）。
判定规则（**在 seed1 结果出来之前固定**）：

1. **Overall 判据**：若 `|Δ5(seed1−seed0)| ≥ 1.0`，则 A 簇中所有 `|Δ5| < |Δ5(seed1−seed0)|`
   的臂，其"负结果/正结果"一律降级为**不可判定**，不得写入"判负"结论，也不得据其开新结构性臂；
   只有在统一口径里补写噪声上界后，才允许继续讨论方向。
2. **Cyclist 归因判据**：若 `|Δ(seed1−seed0)|` 在 `Cyclist_3D_moderate_loose` 的 ep12–16 均值上
   `≥ 4.0`，则 §164/§165 的 Cyclist 机制叙事（H3"共享特征/锚位竞争、Cyclist 的 0.25 带被
   Car 的 0.5 压强推出"）判为**未确立**，必须改写为"与 seed 波动同量级"；此时禁止按该叙事
   实现 `cyc_bbox_branch`（路线 1）或 hinge 损失。
3. **若两条都低于阈值**（`< 1.0` / `< 4.0`），则维持现有 A 簇判读（Arm1 一正一负、A6a 与 C3 未过门槛），
   并把实测噪声作为"统一口径"的一部分记入 `docs/training_runs_full.md`。
4. **不许按结果选轮**：窗口与峰值定义不因 seed1 的曲线形状改变；不得因某个 epoch 高低而
   改动窗口，也不得把 seed1 的峰值与 seed0 的区间均值混用。
5. 本 run **只做校准**：不与任何臂合并、不取两 seed 平均当作新基线成绩；其用途是给出误差棒。

## 4. 与已完成的机制证据的关系（本节只复述，不再新增推断）

- A6a（Cyclist IoU 项权重置 0）只回收了 Cyclist 损伤的 8%/12%，说明"Cyclist 损伤由它自己的
  IoU 梯度造成"不成立；
- C3（高度分箱，完全没有 IoU loss）Cyclist loose 反而更低（`−8.1901`），同一形状再次出现；
- 2026-10-27 的 CPU 判别（`tools/cyclist_damage_decompose.py`，ep16 base/arm 对拍）显示损伤
  落在**几何/0.25 带候选池**而非置信度：base-TP 中 `geoOnly 148 / scoreOnly 2 / both 44 / neither 11`，
  paired `Δscore` 中位数仅 `−0.018`，top-1 框（k=1 预算）几乎不动（`−8 TP`），而 k=5 预算
  `−71 TP`。

这三条合起来只说明"损伤不在 Cyclist 自己的 IoU 梯度、也不在分类置信度"，**不足以**说明它是
某个可修复的机制；seed 校准正是为了判定它是否只是 seed 波动。

## 5. 预算与产物

- 预计 24e ≈ 14 h（与 seed0 同协议）；GPU 5/6/7 独占；
- work_dir：`/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027`；
- 产物：`run_manifest.json`、`runtime_receipts/`、`runtime_source.sha256`、逐 epoch val 日志、
  `epoch_{2,4,...,24}.pth`、`night_watch_20261027.md`（watchdog 台账）。
