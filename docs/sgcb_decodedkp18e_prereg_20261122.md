# §230 预登记：SGCB decoded-kp 隔离臂（**fresh 18e**，GPU7 单卡，2026-11-22）

**状态**：v2（设计变更后重写），发射前冻结。本文档在训练开始前写定全部判定门；
发射后只追加「运行事实」一节，不改任何门数值。

> **版本记录**：v1（03:46Z）为 6e warm-start 筛查方案，已按 epoch_16.pth 发射
> （iter150 终止）；用户裁决放弃该设计（见 §0），本 v2 于 fresh 18e 发射前
> 重写。v1 文本由 git 历史（commit 0729e1a）保存。

## 0. 设计变更记录（用户裁决，2026-11-22）

- **原方案**：6e warm-start 筛查（load_from = 母 run epoch_16.pth，配对基线
  §209-探针复读 46.7876，过门 +0.30）。
- **否决理由**：warm-start 对**几何类改动有假阴性偏置**——头的 keypoint
  采样几何正是本臂唯一变量，warm-start 权重绑定在 anchor 常数几何输入上；
  6e 尾部 LR（18e cosine 的后 1/3 段）不足以重新适应新几何输入，§212-ws 的
  "平移"读数对几何改动不可靠。改为 **fresh 18e 全程训练**，协议对齐
  v1 锚版同协议家族。
- **保留不变**：移植 decoded_4corners_4mids + 单元测试（隔离变量，不带 v2
  cand/decoupled/distill/gate_bias）、默认行为逐位不变契约、GPU7、seed0、
  单卡 GA6（bs2×GA6=12）、PY 路径。
- **基建两项（已披露的零语义设施，本臂启用）**：
  optimizer hook `NaNGuardCumulativeOptimizerHook`（me_rssm/nan_guard，
  有限步与 GradientCumulativeOptimizerHook 位级一致，非有限步跳过并记账）；
  `checkpoint_config interval=1`（save-before-val，GPU7 有 val 期 SIGKILL 前科，
  interval=2 丢奇数 epoch 权重）。
- **旧 6e run 终止记录**：watchdog 2171177 先杀 → launcher 树 PGID 2171182
  按 §229.1 顺序终止；终止点 ep1[150/5706]，GPU7 复位 7 MiB
  （2026-11-22T04:01Z）。工作目录
  `official_parity_N3_18e_rssm_bptt0_laca_sgcb_dkp_ws6e_seed0_20261122`
  保留作中止证据，不再续跑。

## 1. 隔离变量声明（单变量契约）

本臂对 v1 LACA+SGCB 快照（`/data/lurui/source/r4det_laca_sgcb_20261105`）的
**唯一**模型改动：

```
sgcb.keypoints: 'center_4corners_4mids' -> 'decoded_4corners_4mids'
```

- keypoint 位置 = decoded 中心（v1 已有）+ **decoded 尺寸/yaw 决定的 8 个
  非中心偏移**（w/l/yaw clamp 到 anchor ±max_delta_size / ±max_delta_yaw）；
  v1 中这 8 个偏移来自 anchor 常数模式表（decoded 尺寸/yaw 不参与）。
- 实现来源：v2 快照 `/data/lurui/source/r4det_sgcbv2_20261108/me_rssm/sgcb/
  sgcb_head.py` 的 `decoded_4corners_4mids` 机制，最小侵入移植进 v1 CBM/canvas
  版采样管线（`_anchor_sample_chunk` 新增 `kpt_params` 分支；默认分支逐字未动）。
- **不带入** v2 的其余任何改动：cand 通道、decoupled residual、distill_init、
  gate_bias −2.0 一概不带。v1 gate_bias −4.0、zero-init delta、恒等初始化全保持。
- 默认行为逐位不变的契约由测试保证：
  `me_rssm/sgcb/test_decoded_kp.py`（DKP1–DKP7）+ 既有
  `test_chunk_split.py` / `test_cbm.py` 全绿。关键位级证据：zero-code 时
  decoded 模式与 anchor 模式**位级一致**（DKP6，grid 与 bbox 输出
  torch.equal 全 0 diff）——移植数学精确退化回模式表。

## 2. 背景：判决语境与机制假设

- **共生框架**：§229.2 2×2 因子矩阵定量坐实 LACA×SGCB 交互项 **+1.6752**
  （两模块单独为负、叠加 +1.50）。本臂在共生框架内检验 keypoint 修复的增量。
- **部署期贡献**：§209-探针同 checkpoint on/off 配对 **SGCB +3.0724**
  （on 46.7876 / off 43.7152）。
- **机制假设**：§209-探针 probe2b 已量化 keypoint 错位（v1 keypoint 位置 =
  decoded 中心 + anchor 常数模式偏移，decoded 尺寸/yaw 不进 keypoint 几何）。
  decoded-kp 让采样足印跟随 box 的实际 (w, l, yaw)，预期改善上下文对齐，
  尤其 Truck/Cyc 大尺寸与旋转目标。
- **对照（冻结）**：v1 锚版同协议家族（fresh 18e，seed0，单卡 GA6）两次 run
  的 window ep12-16：§207 = **46.3990**、§225.3 复现 = **45.1484**，
  即 **v1 锚带 45.15–46.40**（run 间散布 1.25 分已被 §225.3 实测披露）。

## 3. 三重负先验（已披露，本臂为何仍有存在价值）

三次 v2 前身失败**全部捆绑了** cand 通道 / decoupled residual / distill_init /
gate_bias 等改动，decoded keypoint 从未被隔离检验：

| 前身 | 形态 | 结局 |
|---|---|---|
| §211 | v2 从头训（全捆绑） | ep10 判负判停 |
| §212-ws | v2 warm-start + sgcb_only（全捆绑） | FAIL（且其"平移"读数因几何假阴性偏置对本臂无预言力） |
| §217 | decoded-footprint 联训 12e（全捆绑） | 判负关闭 |

本臂 = 三次失败中**唯一未被单独测过的成分**（keypoint 几何）× 共生框架 ×
fresh 全程。若本臂落在锚带下沿之下，keypoint 修复线终审关闭——届时 decoded-kp
在干净的单变量条件下也被证明无增量，不再有"被捆绑成分污染"或"warm-start
假阴性"的解释空间。

## 4. 冻结判定门（fresh 18e）

- **指标**：`pts_bbox/KITTI/Overall_3D_moderate`（trainer-val 逐 epoch val 行，
  eval interval=1，共 18 点）。
- **中期停跑门（ep8）**：ep8 val ≤ **41.6**（基线 43.65 − 2.0；43.65 =
  §229.2 base 无 LACA 无 SGCB 窗口）判停——decoded-kp 若把共生臂拖到
  单模块水平之下 2 分，无继续价值。
- **主判定（window ep12-16，5 点等权均值）**：
  - ≥ **46.40**：**强正**——超过锚带上沿（§207），decoded 改进坐实；
  - **45.15–46.40**：**平价**——落在锚带内，线保持开放，待多 seed 收窄
    （§229.2 已披露 run 间散布 1.25 分，单 seed 平价不判正也不判负）；
  - < **45.15**：**负**——低于锚带下沿（§225.3 复现），支持终审关闭
    （不再追加任何形态）。
- **保护门**：Ped / Cyc 配对跌幅 > 0.50 违反。操作定义（冻结）：参考 =
  两个 v1 锚 run（§207 gpu4 / §225.3 gpu5 复现）ep12-16 逐类均值
  **Pedestrian_3D_moderate_loose 27.2531 / Cyclist_3D_moderate_strict 30.2491 /
  Cyclist_3D_moderate_loose 59.1682**（两 run 等权平均）；本 run window
  ep12-16 逐类均值低于参考 > 0.50 即违反（loose 口径主判，strict 记录；
  Pedestrian_3D_moderate_strict 退化值 ~0.2 仅记录）。违反时即使 Overall
  达强正也不判 PASS，按「保护门红灯」处置（同 §207 先例）。
- 逐 epoch 曲线、逐类拆解、窗口逐项均值按训练记录规范全量落盘
  `docs/training_runs_full.md` §230，不以摘要代明细。

## 5. 运行事实（发射后补）

- 时间/端口/GPU/进程：见下方追加。
- 首验：iter100 有限 loss、`USING EVAL TOOLS OF TJ4D DATASET` 行、GPU7 起止。

---

## 运行事实（追加区）

（发射后填写）

**发射（2026-11-22，UTC，汇报口径 +8h）**

- watchdog 发射 04:07:27Z（12:07:27 UTC+8）`LAUNCHED launcher_pid=2188277`
  （watchdog.log）；训练主进程 pid 2188360（runtime receipt
  `runtime_receipts/rank_0_pid_2188360.json`）；port 27576；单卡
  `CUDA_VISIBLE_DEVICES=7`；PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python。
- GPU7 起量：04:07Z 前 7 MiB（空闲）→ 04:08 UTC 后 23724 MiB，
  04:16:13Z 复点 23428 MiB / util 93%。起记录如上，止记录待收官。
- **fresh 起步确认**：launch.log 04:07:48Z
  `load checkpoint from local path: .../checkpoints/pretrained_tj4d.pth`
  （base 链预训练初始化，无任何 epoch_16 warm start）。
- **基建生效**：`(ABOVE_NORMAL) NaNGuardCumulativeOptimizerHook` 注册行 +
  merged config type=NaNGuardCumulativeOptimizerHook；
  GA6（GradientCumulative 基类语义）+ 每 epoch 5706 iters；checkpoint
  interval=1（save-before-val）。
- `USING EVAL TOOLS OF TJ4D DATASET` 行：launch.log 第 2 行，存在。
- 首验 iter50（04:11Z）loss 4.7724 / iter100（04:14:30Z = 12:14:30 UTC+8）
  **loss 4.0896 有限**（fresh 起步量级：loss_cls 1.0443 / loss_bbox 1.4691 /
  loss_rssm_recon 0.5918 / loss_sgcb_nll 0.1374 / loss_sgcb_gate 0.0002——
  SGCB 头活且同为 fresh 初始化量级）。
- ETA 自报 ~4d18h（18 epochs 含 val；首 iter 计入 warmup 后会收敛，参考
  同协议 ws6e run ~2.9 天/18e 量级）。

**发射前证据链**

- 单元测试：`me_rssm/sgcb/test_decoded_kp.py` DKP1–DKP7 **7 passed**
  （DKP7 已改指 18e config 合同：唯一 sgcb 改动 + 全其余 v1 字段逐位继承 +
  fresh load_from + NaN guard + interval=1）；既有回归
  `test_chunk_split.py` + `test_cbm.py` **13 passed**。
- CPU smoke：`me_rssm/sanity/smoke_dkp18e_cpu_20261122.py` ALL PASS
  （S1 合同字段 / S2 全模型 CPU build + v1 不变量 + NaN-guard hook 注册 /
  S3 **键差与 v1 base 构建完全一致**：freshly-init 56 + ckpt-extra 38，
  strict=False 加载后 missing/unexpected 与预计算集合逐键相等）。
