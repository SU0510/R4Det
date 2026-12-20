# 预注册：完整 detector Q integration matched 24e（2026-10-28，开跑前冻结）

## 1. 问题与实验边界

Q-only 已在固定 N3/BPTT0 producer `epoch_18.pth` 上完成 matched Q-off/Q-on screen：
corrected-dataflow 2e seed0/seed1 的 Overall 3D moderate 分别为 `+0.4549/+0.4520`，
4e seed0 固定 ep4 为 `+0.4275`。100-iteration preflight 又证明完整 detector 中的
Q loss、梯度、checkpoint 与 pre-topK/NMS 融合可以正常启用，但没有 AP。

本 run 回答：**Q branch 从 pretrained 开始参与完整 N3/BPTT0 detector 训练 24e 后，
是否仍相对 matched baseline 提供可复现的 3D moderate 收益，并保留同 checkpoint 的
Q-on/Q-off 重排收益？**

边界：本实验是一个机制 bundle（Q 辅助监督 + Q 参数训练 + Car/Truck score fusion），
不是单独的 “同一框集重排”因果实验。固定 producer 上的 Q-only 结果仍由 §154–156
单独负责，二者不能混表。

## 2. 冻结配方与唯一变量

- 唯一计划内研究变量：相对 seed0 matched baseline，启用
  `aligned_iou3d` per-class quality branch，并启用 Car/Truck Q score fusion。
- 基线：`fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022`
  （ep12–16 Overall 3D moderate `38.5453`；全轮峰值 `42.1409@ep9`；
  best saved `41.3900@ep18`）。
- 源码快照：Q integration preflight 提交 `8269eb34597586b5543f83ca9c3d399ff100356c`
  加数值 guard 修复后的冻结提交 `78b678dfa5815b403ba8ccb57b236928f1c7af60`
  （tree `c60a9dbe3355572db0d438ab11de791a24b5606b`）；仍早于 Doppler action 代码，
  避免把本 run 与后续结构改动混合。启动时 snapshot/commit/tree/config SHA 全部另存
  run manifest。
- config：
  `configs/r4det/TJ4D-R4Det_q_integration_matched24e_n3_bptt0_seed0_20261028.py`
  - SHA256 `ee75794c024b572efd28294814f3acff5085bee6031afd3c22358d77ea9ebd65`；
  - 解析后保持 N3、BPTT0、ConcatConv、no2d/noIGDR；
  - bs2 + GA2，val bs4，24e cosine，lr `1.5e-4`；
  - Q：per-class 48-channel、`aligned_iou3d`、neg 32、geometry 2048、
    Car/Truck fusion；
  - Q 从头初始化（pretrained checkpoint 没有 48-channel Q tensor）。
- 起点：`checkpoints/pretrained_tj4d.pth`，不加载 Q-only checkpoint。
- 训练：DDP3 GPU5/6/7，seed0，deterministic，anomaly off，numba-jit evaluator，
  val 每轮 2040 帧，checkpoint interval 2，24e。
- work_dir（修正后正式 attempt 2）：
  `/data/lurui/work_dirs/q_integration_matched24e_n3_bptt0_seed0_20261029_r2`

## 3. 固定读数与对照

必须同时报告：

1. **整段训练效果**：Q-on 训练内 val 对 seed0 matched baseline；
   - 主端点：ep12–16 Overall 3D moderate，n=5；
   - 次端点：ep12–18，n=7；
   - 全轮峰值（值@epoch）与 best saved（仅 checkpoint 可用性）；
   - Car/Truck strict、Ped/Cyc loose 的逐类窗口。
2. **同 checkpoint 重排效果**：固定读取 `epoch_18.pth`（不按结果选轮），分别跑
   Q-off 与 Q-on 的 2040 帧独立评估；报告 Overall 3D/BEV/2D、逐类和 81 项 AP。
3. **三 seed 基线边界**：若 seed2 已完成，则同时给出 seed0/1/2 基线 mean±std；
   Q-on 的单 seed 结果不能替代三 seed 结论。

## 4. 预注册门与裁决

机器/证据门：

- 三 rank `completed / exit 0 / detect_anomaly_effective=false`；
- 24 个 val epoch × 81 AP 全部有限；
- 偶数 epoch 与 `epoch_24.pth` 在盘；
- 无 OOM、Traceback、NaN、Infinity。

进入 Q seed replication 的候选门（全部满足）：

- ep12–16 Overall 3D moderate 相对 seed0 matched baseline `>= +0.50`；
- 固定 `epoch_18.pth` 的 Q-on − Q-off Overall 3D moderate `>= +0.20`；
- Car 或 Truck 3D moderate strict `>= +0.20`；
- Ped/Cyc 3D moderate strict 损失均不超过 `0.50`；
- Overall 2D moderate 损失不超过 `0.50`。

裁决：

- **CANDIDATE PASS**：只授权另行预注册 Q seed1/2 复现，不直接写成最终论文结论。
- **MIXED / FAIL**：归档完整曲线和同 checkpoint Q-on/off，不调权重、不改类别、
  不换 checkpoint、不扩 seed 搜索。
- 若整段训练收益为正但同 checkpoint Q-on/off 不大于零，归因为训练期辅助监督效应，
  不能写成部署期 Q 重排收益；反之同理。

## 5. 队列与执行

seed2 baseline 完成并通过完整性检查后自动启动；Q 24e 运行期间不启动 Doppler
6e gate。Doppler gate 在本 run 结算后另行排队。若训练中断，只允许 watchdog 从最新
checkpoint 用 `--resume-from` 继续 optimizer/epoch，最多 4 次；不得重新从 pretrained
起跑后拼接曲线。启动脚本、queue watcher、runtime receipts 和 controller log 作为本预注册
的执行证据。

## 6. 启动前失败与数值 guard 修正（2026-10-29）

- attempt 1：`/data/lurui/work_dirs/q_integration_matched24e_n3_bptt0_seed0_20261028`，
  使用无 guard 的 source `8269eb3`。训练在 ep1 约 100–149 iterations 之间、
  尚未产生 checkpoint/val 时退出 1。rank0 报
  `ValueError: nonfinite decoded quality boxes`；rank1/2 随后表现为 DDP loss-key
  mismatch（同一根因的次生错误）。
- 根因：无监督早期回归头的部分 background anchor 解码为 nonfinite/degenerate box；
  Q target helper 对任何这样的行直接 raise，导致单个 rank 中断整个 DDP。
- 修正：source `78b678d` 只改 Q target guard——`max_bottom_iou3d` 将 nonfinite/
  非正尺寸的预测行视为无几何质量并返回 0；positive aligned-Q path 过滤无效行，
  全无效时返回可微零 loss。`aligned_bottom_iou3d` 对显式无效输入仍保持 fail-closed。
- 该修正发生在任何 checkpoint、validation 或 AP 出现之前，不依据性能结果选轮；
  attempt 1 的全部日志留在原 work_dir，不进入任何性能表。attempt 2 从 pretrained
  重新开始，不拼接 attempt 1 的 optimizer 或数据进度。

## 7. attempt 2 结果与截断裁决（2026-10-29）

- 用户在 ep21 `1400/1902` 时要求停止诊断；SIGTERM 后保留 ep1–20 完整 val 与
  `epoch_2…20.pth`，没有 ep21 val 或 `epoch_24.pth`。
- 固定 ep12–16 Overall 3D moderate：`38.1499`（n=5）；相对 seed0 `−0.3954`，
  相对三 seed 均值 `+0.2905`。预注册候选门 `>= +0.50` vs seed0 **FAIL**。
- 固定 ep18：Q-off `38.7656` → Q-on `39.2429`（`+0.4773`）；
  固定 ep20：Q-off `37.2241` → Q-on `37.5168`（`+0.2927`）。
- 同一 checkpoint 的 Q-off 相对 seed0 同 epoch：ep18 `−2.6244`、ep20 `−1.4064`。
  因此部署期 Q 重排为正，但完整训练中的 Q 辅助梯度损害共享表示，净结果不保留。
- 裁决：**NOT RETAINED**；不扩 Q seed1/2，不调权重/类别/checkpoint。后续 Q 若要继续，
  必须另写“只训练 Q / 共享特征停止 Q 梯度”的隔离预注册。
- 证据：`docs/evidence/q_integration_matched24e_stop_ep20_20261029.json`。
