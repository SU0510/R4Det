# §230 预登记：SGCB decoded-kp 隔离臂（ws6e，GPU7 单卡，2026-11-22）

**状态**：已冻结，发射前落笔。本文档在训练开始前写定全部判定门；发射后只追加
「运行事实」一节，不改任何门数值。

## 0. 隔离变量声明（单变量契约）

本臂对 v1 LACA+SGCB 快照（`/data/lurui/source/r4det_laca_sgcb_20261105`）的
**唯一**模型改动：

```
sgcb.keypoints: 'center_4corners_4mids' -> 'decoded_4corners_4mids'
```

- keypoint 位置 = decoded 中心（v1 已有）+ **decoded 尺寸/yaw 决定的 8 个
  非中心偏移**（w/l/yaw clamp 到 anchor ±max_delta_size / ±max_delta_yaw，
  早期垃圾 box 不会把 keypoint 撒出 anchor 足印）；v1 中这 8 个偏移来自
  anchor 常数模式表（decoded 尺寸/yaw 不参与）。
- 实现来源：v2 快照 `/data/lurui/source/r4det_sgcbv2_20261108/me_rssm/sgcb/
  sgcb_head.py` 的 `decoded_4corners_4mids` 机制，最小侵入移植进 v1 CBM/canvas
  版采样管线（`_anchor_sample_chunk` 新增 `kpt_params` 分支；默认分支逐字未动）。
- **不带入** v2 的其余任何改动：cand 通道、decoupled residual、distill_init、
  gate_bias −2.0 一概不带。v1 gate_bias −4.0、zero-init delta、恒等初始化全保持。
- 默认行为逐位不变的契约由测试保证：
  `me_rssm/sgcb/test_decoded_kp.py`（DKP1–DKP7）+ 既有
  `test_chunk_split.py` / `test_cbm.py` 全绿。
  关键位级证据：zero-code 时 decoded 模式与 anchor 模式**位级一致**
  （DKP6，grid 与 bbox 输出 torch.equal 全 0 diff）——移植数学精确退化回模式表。

## 1. 背景：判决语境与机制假设

- **共生框架**：§229.2 2×2 因子矩阵定量坐实 LACA×SGCB 交互项 **+1.6752**
  （两模块单独为负、叠加 +1.50）。本臂在共生框架内检验 keypoint 修复的增量，
  不是从头发明新臂。
- **部署期贡献**：§209-探针同 checkpoint on/off 配对 **SGCB +3.0724**
  （ep16 权重统一口径复读 on 46.7876 / off 43.7152）。
- **机制假设**：§209-探针 probe2b 已量化 keypoint 错位（keypoint 位置 =
  decoded 中心 + anchor 常数模式偏移，decoded 尺寸/yaw 不进 keypoint 几何）。
  decoded-kp 让采样足印跟随 box 的实际（w, l, yaw），预期改善读取的上下文
  对齐，尤其 Truck/Cyc 大尺寸与旋转目标。
- **配对基线（冻结）**：§209-探针 on 臂 epoch_16 统一口径复读
  **Overall_3D_moderate = 46.7876**（即 warm-start 起点权重自身的复读值；
  probe7 证明 trainer−standalone 窄带 −0.11~−0.43 方向一致，门数值按任务
  口令以 standalone 复读为锚）。

## 2. 三重负先验（已披露，本臂为何仍有存在价值）

三次 v2 前身失败**全部捆绑了** cand 通道 / decoupled residual / distill_init /
gate_bias 等改动，decoded keypoint 从未被隔离检验：

| 前身 | 形态 | 结局 |
|---|---|---|
| §211 | v2 从头训（全捆绑） | ep10 判负判停 |
| §212-ws | v2 warm-start + sgcb_only（全捆绑） | FAIL |
| §217 | decoded-footprint 联训 12e（全捆绑） | 判负关闭 |

本臂 = 三次失败中**唯一未被单独测过的成分**（keypoint 几何）× 共生框架 ×
warm-start。若本臂贴基线平移，keypoint 修复线终审关闭——因为届时 decoded-kp
在干净的单变量条件下也被证明无增量，不再有"被捆绑成分污染"的解释空间。

## 3. 冻结判定门

- **指标**：`pts_bbox/KITTI/Overall_3D_moderate`（trainer-val 逐 epoch val 行）。
- **读数**：6e 全程 6 个 val 点（eval interval=1，ep1–ep6）等权均值 + 全轮峰值。
- **PASS（过门）**：6 点等权均值 ≥ **47.0876**（= 配对基线 46.7876 + 0.30）。
- **NEGATIVE（判负）**：6 点等权均值 < **46.7876**，**或** 全轮峰值 − 46.7876
  < 0.30（即峰值 < 47.0876）。判负 ⇒ **终审关闭，不再追加任何形态**
  （三重负先验下无第五次机会）。
- **保护项**：Ped / Cyc 配对跌幅 > 0.50 违反。操作定义（冻结）：以母 run
  `sgcb_laca_sgcb_12e_gpu4_20261105` ep16 trainer-val 逐类值为参考
  （Pedestrian_3D_moderate_loose 29.1020 / Cyclist_3D_moderate_strict 29.7418 /
  Cyclist_3D_moderate_loose 60.7044；Pedestrian_3D_moderate_strict 0.2183
  退化值仅记录），本 run 决定门值的峰值 epoch 上 loose 口径跌幅 > 0.50
  即违反保护项；违反时即使 Overall 过门也不判 PASS，按「保护门红灯」处置
  （同 §207 先例）。
- 逐 epoch 曲线、逐类拆解、窗口逐项均值按训练记录规范全量落盘
  `docs/training_runs_full.md` §230，不以摘要代明细。

## 4. 运行事实（发射后补）

- 时间/端口/GPU/进程：见下方追加。
- 首验：iter100 有限 loss、`USING EVAL TOOLS OF TJ4D DATASET` 行、GPU7 起止。

---

## 运行事实（追加区）

**发射（2026-11-22，UTC，汇报口径 +8h）**

- watchdog 首次发射 03:47:12Z（11:47:12 UTC+8）；首发 attempt 曾因模板
  adopt 分支 `kill -0 0` 陷阱空转一次（03:46:29Z，未实际 launch、GPU 未动），
  修复后 03:47:12Z 正式 `LAUNCHED launcher_pid=2171182`（watchdog.log 首行）。
- 训练主进程 pid 2171260，runtime receipt
  `runtime_receipts/rank_0_pid_2171260.json`；port 27576；单卡
  `CUDA_VISIBLE_DEVICES=7`；PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python。
- GPU7 起量：03:46:29Z 复查 7 MiB（空闲）→ 03:48 UTC 后 23744 MiB /
  03:54:53Z 复点 23902 MiB、util 85%。起止起记录如上，止记录待收官。
- warm-start 加载确认：launch.log 03:47:34Z
  `load checkpoint from local path: .../sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth`。
- `USING EVAL TOOLS OF TJ4D DATASET` 行：launch.log 第 2 行，存在。
- 首验 iter100（launch.log 03:54:19Z = 11:54:19 UTC+8）：
  `Epoch [1][100/5706] loss: 0.3918`（全程有限；loss_sgcb_nll −0.4889、
  loss_sgcb_gate 0.0001 —— SGCB 头活着且同 v1 起步量级；grad_norm 19.45）。
- 生效配置三重证据：config 内联断言（parse 时）、CPU smoke S1/S3、
  work_dir merged dump 第 420/1053/1144 行
  （keypoints='decoded_4corners_4mids' / runner max_epochs=6 / load_from=epoch_16.pth）。
- GA6 生效：launch.log `GradientCumulativeOptimizerHook` 警告行 + 每 epoch
  5706 iters（bs2 × GA6，与母 12e run 同 effective batch 12）。
- ETA（训练自报）：~1d 14h（6 epochs 含 val）。

**发射前证据链**

- 单元测试：`me_rssm/sgcb/test_decoded_kp.py` DKP1–DKP7 **7 passed**
  （含 DKP6 zero-code 位级一致、DKP4 默认路径逐位回归）；既有回归
  `test_chunk_split.py` + `test_cbm.py` **13 passed**。
- CPU smoke：`me_rssm/sanity/smoke_dkp_ws6e_cpu_20261122.py` ALL PASS
  （全模型 CPU build + v1 不变量 + epoch_16.pth **strict load 1439 键零漂移**）。
