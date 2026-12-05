# Candidate-local RSSM residual on frozen Q-only（2026-10-31，开跑前冻结）

## 1. 问题与单变量

上一臂在 frozen Q-only 上只训练全局 RSSM residual：`real−zero` Overall 3D
三 producer 均值 `+0.0918`，但低于 `+0.10` 机制门，且 Overall 2D 保护门失败，
裁决 FAIL。失败不来自接线：zero 严格复现 Q-only，冻结 tensor 逐位不变。

本实验按 `docs/next_step_potential_investigation_20261031.md` 的 F1 最小载体，
把消费位置从“仅 RSSM 全局 map”改为候选级局部特征：

```text
residual_anchor = g([detach(anchor_feat), detach(h_t), detach(z_t)])
quality_logits  = frozen Q-only logits + residual_anchor
```

dense anchor head 的每个空间 anchor cell 就是候选位置；因此
`anchor_feat` 是该候选的 detector feature，`h_t/z_t` 是同位置 RSSM state，
不做整图重新读出。相对上一臂只增加一个变量：residual 输入包含候选局部
detector feature，且 detector feature 同样 detach。

## 2. 冻结配方

- producer seeds：0/1/2；
- 起点：各自 §179 Q-only `epoch_4.pth`；
- `conv_iou`、producer、RSSM、box/class/direction/geometry 全部冻结并在 eval mode；
- 唯一可训练参数：`pts_bbox_head.rssm_quality_proj.*`；
  `4+512 -> 64 -> 48`，末层无 bias、weight zero-init；
- 4e cosine，AdamW `lr=5e-4`、betas `(0.95,0.99)`、weight decay `0.01`、GA=2；
- GPU5/6/7 各一个 producer，seed0 deterministic，anomaly off；
- 不启用 PPR、future predictor、oracle、Doppler、foreground mask、JEPA、
  multi-step、额外 reconstruction 或 loss sweep。

S0：

- zero-init 时输出与 Q-only 严格一致；
- 候选 detector feature 与 h/z 均不接收 residual 梯度；
- 冻结 tensor 逐位不变、`conv_iou` 逐位保留；
- 四路 81 项 AP finite；
- 不根据结果改 hidden size、lr、epoch、context 或 loss。

## 3. 同 checkpoint 四路部署

1. `qoff`：关闭 quality fusion；
2. `zero`：保留候选 detector feature residual，RSSM context 置零；
3. `shift`：RSSM context 空间 roll 半张图；
4. `real`：候选 detector feature + 真实 detached h/z。

外部 `qonly` 沿用 §179 同 checkpoint result。关键比较：

- `real−zero`：固定候选局部载体时，RSSM h/z 的净贡献；
- `real−shift`：空间对应性控制；
- `zero−qonly`：只靠候选 detector feature residual 的贡献；
- `real−qonly`：完整 candidate-local consumer 相对 Q-only 的总收益。

## 4. 门

### MECHANISM_GO

1. `real−zero` Overall 3D 三 producer 均值 `>= +0.10`，至少 2/3 为正；
2. `real−shift` Overall 3D 均值 `>= +0.05`，至少 2/3 为正；
3. `real−zero` 的 Ped/Cyc 3D strict、Overall 2D 单 seed 跌幅均不超过 `0.50`；
4. 冻结 tensor / Q-only `conv_iou` / 数值门全 PASS。

### METHOD_GO

在 MECHANISM_GO 基础上：

- `real−zero` 均值 `>= +0.20` 且 3/3 为正；
- `real−qonly` 均值 `>= +0.20` 且至少 2/3 为正。

### PARTIAL / FAIL

- 机制不足、方向混合或只有 RSSM 增量但总收益不超 Q-only：PARTIAL；
- `real−zero <= 0`、保护门击穿、冻结 tensor 漂移或数值失败：FAIL；
- 不允许根据结果调 hidden size、lr、epoch、context mode 或 target。

## 5. 解释边界与下一步

- 单 producer split 已参与训练期 val，不是独立 test；
- 4e consumer screen 只能裁决该冻结载体，不直接授权 24e 主表；
- METHOD_GO 后才允许另立正式 matched 训练/独立验证；
- 若 `real−zero` PASS 而 `real−qonly` 不增，保留“RSSM 有局部信息、但局部
  detector feature 已覆盖该收益”的机制结论，停止叠加；
- 若 `real−zero` FAIL，关闭 candidate-local RSSM state consumer 线，不再扫描
  pooling、通道数或 future target。

## 6. 产物

- per-seed：Q-off/zero/shift/real 四路 result/prediction/hash、summary、
  checkpoint equivalence、runtime receipts；
- 汇总：`/data/lurui/work_dirs/rssm_quality_candidate_local_ep24_threeproducer_verdict.{json,md}`；
- 正式结算后另写 evidence 并更新 `docs/training_runs_full.md` / `docs/todo.md`。
