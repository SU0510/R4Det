# Detached RSSM-context candidate-quality readout preregistration（2026-10-31，开跑前冻结）

## 1. 问题

Q-only 已在 seed0/1/2 三个 frozen producer 上通过：
Overall 3D moderate Δ 为 `+0.5933/+0.4698/+0.9258`，均值 `+0.6630`。
本实验只回答：

> 在 Q-only 同框重排之上，额外读取 RSSM 的当前帧 `h_t/z_t` 是否还能提高
> candidate quality，而不是重新训练 detector？

RSSM 上下文在此臂中 **强制 detach**，不向 backbone/neck/RSSM/分类/回归回传梯度。

## 2. 冻结配方

- producer：seed0/1/2 各自 `epoch_24.pth`，与 §179 Q-only control 完全相同。
- 源码：启动前从当前分支创建 detached worktree；commit/tree 写入 per-run manifest。
- Q 训练 seed：`0`；4e cosine；DDP world size 1。
- GPU：seed0→5、seed1→6、seed2→7。
- 原 Q-only 读出保持：
  - `pts_bbox_head.conv_iou: 256→48`
  - per-class aligned rotated-3D IoU supervision
  - `iou_score_fusion=True`，只融合 Car/Truck（class 2/3）
- 新增 RSSM 残差：
  - temporal fusion 发布 `concat([h_t.detach(), z_t.detach()])`，512 通道；
  - `rssm_quality_proj: 512→64→48`，最后 1×1 conv zero-init；
  - 加到 `conv_iou` logits 后统一 sigmoid；
  - 初始时 RSSM 残差严格为零，起点等价于 Q-only readout。
- 可训练参数总计 `48,224`：
  - `conv_iou.weight/bias`：12,336
  - `rssm_quality_proj.0.weight`：32,768
  - `rssm_quality_proj.2.weight/bias`：3,120
- 冻结约束：除以上参数外全部 `requires_grad=False`；producer 的 1,125 个共同非读出
  tensor 必须逐 tensor bit-identical。

## 3. 同 checkpoint 四种部署读数

1. `qoff`：`iou_score_fusion=False`；
2. `zero`：Q 融合开启，RSSM context 替换为全零；
3. `shift`：Q 融合开启，RSSM context 空间 roll 半张图，保留数值分布但破坏空间对应；
4. `real`：Q 融合开启，真实 detach RSSM `h/z`。

主机制比较为 **real−zero**；空间特异性控制为 **real−shift**；总收益为 **real−qoff**。
四次评估共用同一 ep4 checkpoint、同一 2,040 帧 split 与 deterministic seed0。
该 split 已用于训练期 val，不是独立 test set。

## 4. 门控

### MECHANISM_GO

同时满足：

1. `real−zero` Overall 3D moderate 三 producer 均值 `>= +0.10`，且至少 2/3 为正；
2. `real−shift` Overall 3D moderate 均值 `>= +0.05`，且至少 2/3 为正；
3. `real−qoff` 下 Ped/Cyc 3D strict 单 seed 跌幅均 `<=0.50`，Overall 2D 均 `>=-0.50`；
4. 冻结非 Q tensor 全部 bit-identical，81 项全部有限。

MECHANISM_GO 只说明 RSSM 上下文有增量，不自动升级主方法。

### METHOD_GO

在 MECHANISM_GO 基础上，同时满足：

- `real−qoff` Overall 3D 三 producer 均值 `>= Q-only control +0.6630`；
- `real−qoff` 三个 producer 均 `>= 0`。

METHOD_GO 才授权把 detached RSSM quality readout 作为正式候选主方法，并进入下一轮
独立确认；仍不得用一个 split 的 val 结果冒充 test。

### PARTIAL / FAIL

- 机制增量小于门槛或 producer 方向混合：PARTIAL，只做机制归因；
- `real−zero <= 0`、保护门击穿、冻结 tensor 漂移或数值失败：FAIL；
- 不根据结果改 hidden size、context 模式、学习率或 epoch 后再重判。

## 5. 运行与产物

- 4e 单卡训练预计约 5 小时；四路评估每 seed 约 26 分钟，三 seed 并行。
- watchdog 每 5 分钟：训练死亡续跑；NaN/OOM/Traceback 或 30 分钟无日志则终止重试；
  训练完成自动验证冻结 tensor，再串行跑 qoff/zero/shift/real。
- 产物：
  - per-seed `summary.json`（四比较 × 81 项）；
  - `/data/lurui/work_dirs/rssm_quality_ep24_threeproducer_verdict.{json,md}`；
  - 训练记录与 repo evidence 在正式结算时补写。
