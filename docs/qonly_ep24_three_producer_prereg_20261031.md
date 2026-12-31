# Q-only ep24 three-producer replication preregistration（2026-10-31，开跑前冻结）

## 1. 问题与边界

已完成的 Q-only 证据固定在同一 seed0 producer：
`fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_18.pth`。
seed0 4e 的 Q-off→Q-on Overall 3D moderate 为 `41.3900→41.8175`（`+0.4275`），
seed1 2e 为 `+0.4520`。这证明“训练 seed 改变时 Q 读出可复现”，但尚未回答：

> 当 producer 本身换成 baseline seed1/seed2 时，冻结主干的 Q-only 读出是否仍为正？

本实验把 Q-only 从单 producer 扩到三个 frozen producer，不训练 backbone、neck、RSSM 或
box/classification head，只训练 `pts_bbox_head.conv_iou.weight/bias`。

## 2. 冻结配方

- 源码：启动前从当前分支创建 detached worktree；实际 commit/tree 写入每个 run 的
  `launch_manifest.json`，训练期间不再改动。 
- producer：三 seed 各自固定 `epoch_24.pth`：
  - seed0 `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_24.pth`
  - seed1 `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027/epoch_24.pth`
  - seed2 `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028/epoch_24.pth`
- 选点理由：seed1/seed2 的 ep18 权重已被既定 checkpoint 清理删除；为保证三 producer
  严格同轮，三者统一使用仍在盘且已核验有限的 final `epoch_24.pth`，不混用 ep18/ep24。
- Q 训练 seed 固定为 `0`；4e cosine；其余继承
  `TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep18_4e_20261024.py`。
- 可训练参数仅 `pts_bbox_head.conv_iou.weight/bias`（12,336）；其余 1,125 个共同 tensor
  必须与 producer 逐 tensor bit-identical。
- GPU 分配：seed0→GPU5、seed1→GPU6、seed2→GPU7；各 run 单卡，DDP world size 1。
- 评估：同一 2,040 帧 val split，`samples_per_gpu=4`、workers 2、deterministic、seed0；
  Q-off 与 Q-on 串行，同 checkpoint。该 split 已用于训练期 val，不能冒充独立 test set。

## 3. 主端点与统一读数

- 每个 producer 的主端点：固定 ep4 Q-off→Q-on Overall 3D moderate 单点配对（n=1）。
- 三 producer 汇总：三个 Δ 的等权均值、最小值、最大值、同号数量。
- 同时报告 Overall BEV/2D、Car/Truck/Ped/Cyc moderate strict、81 项 AP 正负扩散。
- 不按 epoch 选点；4e endpoint 在开跑前固定。若训练中断，从最新 checkpoint 恢复后仍取 ep4。

## 4. 门控

### GO

1. 三个 producer 的 Overall 3D moderate Δ 均 `>= 0`；
2. 三 producer 等权均值 `>= +0.20`；
3. Pedestrian/Cyclist 3D moderate strict 任一跌幅不超过 `0.50`；
4. Overall 2D moderate 每个 producer 不低于 `-0.50`；
5. 三个 run 的冻结非 Q tensor 全部逐 tensor bit-identical，81 项有限。

GO 只授权另行预注册“RSSM latent + candidate quality，仅训练读出器”的机制升级；
不直接把 Q-only 写成完整 RSSM 方法。

### CONDITIONAL

- 均值为正但小于 `+0.20`，或仅一个 producer 落在 `[-0.20, 0)`；只做失败 producer 的
  数据/类别/候选排序归因，不扩 seed 搜索。

### FAIL

- 三 producer 均值 `<= 0`；或任一 producer `< -0.20`；或保护类/2D 门被击穿；或
  冻结参数不一致/81 项不有限/非受控崩溃。

## 5. 预期运行事实与下一步

- 4e 单卡训练约 4.5–5 小时；Q-off/Q-on 各约 6.5 分钟。三 run 在 GPU5/6/7 并行，
  训练结束后分别在同一 GPU 串行评估。
- watchdog 每 5 分钟检查；训练死亡时从 latest/最新 epoch checkpoint 续跑，最多 4 次；
  完成后自动评估并写 summary/DONE。
- 当前 Doppler/A 簇全模型结构训练已冻结；本实验未通过前，不再启动新的共享主干模块。
