# 执行规格：RSSM 原生稠密预训练臂（two-stage: dense pretrain → detection）

> 派发给执行 agent 的**自包含规格**，冷启动照做。完成后主智能体验收（§9）。
> **正式发射（Phase 2/3）需用户显式批准**——执行者备齐配置/快照/smoke 后，在发射门前停下等批准，不得自行占卡。
> Phase 0/1（CPU 核对 + 单 batch smoke）不需批准，可先行。

## 0. 一句话任务

给 RSSM 补上官方时序模块吃过的"稠密几何预训练"：复现官方两段式（稠密预训练→检测），把时序换成项目的 RSSM。
检验"先稠密预热再检测"相对"直接检测"（trunk）能否抬 AP，并把 RSSM vs 官方 GRU 的起点拉平（§194 公平性）。

## 1. 背景与前置闸门（已成立）

- 官方两段：第1层几何预训练（无时序）→ 第2层时序预训练（稠密几何监督、无框、图像冻结，产出 `pretrained_tj4d.pth`，里面可变形 GRU 训好、检测头冷）→ 第3层检测（开框，产出 `final_tj4d.pth`）。
- 项目现状：所有臂 load `pretrained_tj4d.pth` → 扔 GRU → RSSM 从零 → **直接进检测**。RSSM 没吃过官方 GRU 吃过的稠密预热 → 起点不公平。
- **前置探针已绿灯**（`docs/evidence/head_temporal_probe_20261216/`，commit f0cb90c）：head 强依赖时序输出（B Δ=−11.31，B′ 证内容依赖）。所以 RSSM 不是装饰，预训练值得投。
- **诚实保留（不因此消失）**：① 探针证明的是**依赖**，非"预训练必抬 AP"（共适配 caveat）；② §316.4 三轴平 → 墙在数据侧，监督形状轴（预训练属此轴）大概率单独抬不动天花板；③ 残差幅度比≈6.93（时序残差主导 BEV 特征）。**本臂是公平性 + 机制实验，不是保证的 AP 解药。**
- **特征流勘误（§327 勘误，2026-12-16 晚）**：四个稠密 aux 只有 **props_latter**（融合+LACA 后）梯度流回 RSSM；depth/msk2d/props_former 全在融合前训 backbone。"稠密监督暖 RSSM"的原始叙事夸大，AP 预期据此再下调；**公平性不受影响**（官方配置 B 同有 LACA→props_latter，官方 GRU 吃到的稠密梯度同款）。本臂定位按 **(a) 公平性对照优先** 执行。**Stage A 的 fw 已关**（用户裁决 bptt2 路线，见 §2），RSSM 预热信号 = recon + KL + props_latter 经 2 步 rollout。

## 2. 设计（已核可行性）

**关键事实**：trunk 的 base `configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py` 已构建全套稠密监督：
`use_props_supervision=True`（FRPN proposal_layer）、`use_msk2d_supervision=True`（img_roi_head.mask_head）、`use_depth_supervision=True`、`freeze_images=True`。
所以预训练配置 = **trunk 配置关掉框监督**，稠密脚手架原样继承，无需新搭模块。

- **Stage A（稠密预训练）**：trunk n3pkg 配置 + 三个改动（2026-12-16 用户裁决："bptt 才是 RSSM 厉害的地方，而不是用 fw 假装动力学监督"）：
  ① `use_box3d_supervision=False`（其余全继承：props/msk2d/depth 稠密监督、freeze_images=True、lr/schedule）；
  ② **`rssm_bptt_steps=2` + `future_write=None`（fw 关）**——机制核心：fw 关掉后折叠窗内历史帧无 write target → 全图 in-graph（R4Det.py:2291-2317 语义），recon/KL/props_latter 梯度真实穿过 2 步状态链，transition/prior 被稠密监督实际训练。**注意 bptt2+fw 同开是反效果**：same_target N=3 下每个历史帧都带 write target → no_grad + fw 内部 checkpoint → fw 扛全部跨帧梯度、稠密 aux 流不过 rollout（正是用户否定的形态）；
  ③ eval 禁用（§2 配置注意）。
  热启动 `pretrained_tj4d.pth`（扔 GRU、RSSM 从零，与 trunk 同）。训 **2 epoch**（官方第2层是 1 epoch@8×A800；单卡给 2 epoch 让从零 RSSM settles；epoch 数用户尚未终裁）。
  产物 = `pretrained_rssm.pth`（RSSM 原生预训练好；检测头仍冷，预训练不训头）。
  **已知风险**：无 fw checkpoint 保护、3 帧全在图 → 显存 Phase 1 smoke 实测；OOM 则 samples_per_gpu=1 + cumulative_iters×2（Stage A 协议自定，不碰对照协议）。
- **Stage B（检测）**：trunk n3pkg 配置原样（开框），热启动 **`pretrained_rssm.pth`**（RSSM 现在热），18e，协议与 trunk 逐项一致。
- **对照 = trunk n3pkg**（冷 RSSM 直接检测），GPU6，logged Peak-3 **45.9742**（ep13/9/14）。
- **唯一变量 = 预训练阶段**（Stage A 的稠密预热）。注意：这是"全模型稠密预热→检测"vs"直接检测"，delta 含 RSSM + BEV 生产者的预热（忠实官方两段式，非 RSSM-only 隔离）。

**配置注意**：base 第 38 行 `assert use_box3d_supervision==True` 在 base 加载时以 True 执行→通过；子配置覆盖为 False 在其后。**Phase 0 已核验**（2026-12-16，`docs/evidence/rssm_pretrain_phase0_20261216/`，ALL_PASS）：官方 meta 制度与设计一致；Stage A 配置已落盘 `configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_dense_2e.py`（合并 model dict 与 trunk 只差 box 一键）；加载账 = temporal_fusion 27 键 unexpected（官方 GRU 块）/rssm 0 键 fresh，与 trunk 一致。

**Phase 0 修正的两处口径**：① **Stage A val 禁用**（`simple_test` 的 pts 分支同被 box 开关门控 R4Det.py:2028 → 无框模式下 val 产空 pts_bbox 崩 KITTI eval）；收敛读数 = loss 曲线，§5 的"每 epoch val"作废。② **sgcb existence loss 在框门内（forward_pts_train）→ Stage A 无 RSSM 梯度贡献**，属预期偏离；RSSM 承载 = recon/KL + props_latter（**经 bptt2 rollout**，fw 已关）。

## 3. Phase 0 — 可行性核对（CPU/只读，不需批准）

1. 提取 meta 里官方第2层预训练 config 作参照：`torch.load('checkpoints/pretrained_tj4d.pth')['meta']['config']`，确认其监督制度（boxes off / props+msk2d+depth on / freeze_images=True）与本设计一致。
2. 落 Stage A 配置（trunk + `use_box3d_supervision=False`），`Config.fromfile` 加载断言：`use_box3d_supervision==False`、`use_props_supervision==True`、`use_msk2d_supervision==True`、`freeze_images==True`、temporal_fusion 是项目 RSSM 类。
3. **RSSM 在无框模式下能训**（关键风险，Phase 0 已核）：`forward_train` 照常收 `gt_bboxes_3d`（pipeline 加载），box HEAD 前向被跳过（R4Det.py:2028/2584）但 recon/KL/props_latter 独立。**fw 已按用户裁决关闭**（future_write=None），无 fw 崩溃面。
4. 热启动核对：load `pretrained_tj4d.pth`，断言 missing 键 = RSSM（+sgcb）fresh、unexpected = GRU(27)+trivial buffers，骨干/depth/fusion/LACA 逐位 warm（与 trunk 加载账一致）。

## 4. Phase 1 — 冒烟门（单 batch GPU，先过再发射）

- 单 batch（或 40 帧×2 epoch 小样）Stage A 前向+反向：loss 有限、无 NaN/Inf。
- **RSSM 真吃到梯度**：断言 RSSM 参数 grad_norm>0（recon/KL + props_latter 反传到位）；`loss_rssm_recon`/KL 非零。逐 loss 幅度入档（recon/KL/props_latter 各自非零值；fw 应缺席）。
- **rollout 梯度实证（bptt2 专属断言）**：验证折叠窗历史帧 in-graph——对 `loss` 反传后，历史帧步入链的 fusion 参数（transition/prior）grad_norm>0；同时确认 fw loss 键不存在（future_write=None 生效）。
- **无框损失**：断言 box cls/reg/dir loss 不出现在 losses（`use_box3d_supervision=False` 生效）。
- **稠密 aux 在场**：props/bev_seg、msk2d、depth loss 非零。
- fw loss 键应**缺席**（future_write=None 生效）；若出现即配置未生效，停。
- 实测 VRAM 入档（单卡 23.5G 余量核对）。smoke 不过不得发射。

## 5. Phase 2 — Stage A 预训练发射（需用户批准）

- **卡**：GPU6（UUID `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`，与 trunk 同卡=干净对照）。发射前查 GPU6 已空（EMA ep18 应已结束）+ grep 禁触/坏卡标注；GPU4 物理坏卡禁用。
- **保护性启动五件套**（AGENTS.md）：systemd user unit、`WorkingDirectory`=快照、CVD=GPU UUID、`TMPDIR=/tmp`（或 /data/lurui/tmp）、`--deterministic --seed 0`、`Restart=on-failure`/`RestartSec=30`+`StartLimitIntervalSec`/`Burst`、`ExecStartPre=require_snapshot_fresh.sh`。
- **快照流程**：主仓 commit Stage A/B 配置 → `cp -a`（排除 .git）到 `/data/lurui/source/r4det_rssmpretrain_<日期>/` → 写 `SNAPSHOT_BASE`=主仓 HEAD → 发射脚本调 `require_snapshot_fresh.sh`。执行盘 git 只读。
- 2 epoch，每 epoch 存 ckpt；**eval 已禁用**（见 §2 配置注意，val 会崩）——收敛读数 = recon/KL + 稠密 aux loss 曲线；产物 `pretrained_rssm.pth`（取末 epoch 或 recon/KL 收敛最佳）。**显存实测入档**（3 帧全在图，无 fw checkpoint 保护）。
- 发射验收：unit active/running、MainPID cgroup=`user@1001.service/app.slice/`、receipt running、GPU UUID 正确、首个有限迭代。保留 status/cgroup/receipt 证据。

## 6. Phase 3 — Stage B 检测发射（需用户批准）

- **两段闸门（§327 勘误后新增，先 pilot 后全量）**：Stage A 完成后**先跑 Stage B 2-epoch pilot**（协议与 Stage B 逐项一致，仅 runner.max_epochs=2）。判据 = pilot ep1–2 AP 对照 **trunk 同 GPU6 同期 ep1=25.2021 / ep2=30.6563**（trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209 日志实取）：pilot ep2 ≤ 29.66（trunk ep2 −1.0）且无升势 → 预热无早期收敛信号，**停在 pilot**，全量 Stage B 不发（损失上限 ~14h 而非 3 天）；pilot 达到或超过 trunk 同期 → 出具 pilot 证据，请用户批准全量 18e。
- pilot 停止本身 = 机制证据："bptt2 rollout 稠密预热（recon/KL/props_latter）无可测 AP 信号"→ (b) grounded 时序自监督（挂起未立项）的输入。

- 过 pilot 闸门后：trunk n3pkg 配置原样（开框），`load_from=pretrained_rssm.pth`（RSSM 热），18e，**协议与 trunk 逐项对齐**：seq_len=3、BPTT0、bs2×GA6=eff12、5706 iter/epoch、AdamW lr2e-4 cosine、deterministic seed0、eval 每 epoch。pilot 配置 = 同款仅 `runner.max_epochs=2`。

## 7. 判定门（预注册，发射前冻结，不得按结果改）

- **主判据 Peak-3 Mean**（全 val epoch top-3 等权均值，写均值+3 epoch 号），对照 trunk **45.9742**，**bs=1** 正式对数（R3.2）。
  | Peak-3 | 判定 |
  |---|---|
  | ≥ 47.97（+2.0） | 预训练成立，进主线 |
  | 43.97–47.97 | 无显著差异 |
  | ≤ 43.97（−2.0） | 预训练判负 |
- **中段止损**：ep8–10 均值 vs trunk 同三轮 44.92，≤42.92 且无升势 → 停机截断入档（标注非正式数）。
- **机制读数（判定后补，不参与判定）**：① 最佳 epoch 训练集 AP vs trunk 77.11（预训练若抗过拟合应更低）；② 逐类拆解；③ **残差幅度比**（预训练后是否改变 6.93 的主导格局）；④ RSSM recon/KL 收敛曲线。
- **公平性副产物**：本臂 RSSM 与官方 GRU 同吃稠密预热 → §194 RSSM-vs-GRU 比较起点拉平（论文目标1），无论 AP 判定如何都有此价值。

## 8. 算力与卡位

- Stage A ~2 epoch ≈ 7h；Stage B pilot 2e ≈ 7h；过闸后全量 18e ≈ 2.6 天。未过闸损失上限 ~14h，过闸全程 ~3 天，GPU6。
- GPU6 现 EMA ep18 已结束（待确认空）；GPU5 depthfreeze、GPU7 A1+A4 在训，不动。
- 与 A1+A4（数据侧）正交：本臂模型侧预热，A1+A4 数据侧增广，两者结论独立。

## 9. 验收标准（主智能体据此验收）

1. **Phase 0/1 证据**：配置断言通过、RSSM grad>0、无框 loss、稠密 aux 在场、热启动加载账与 trunk 一致、smoke 日志。
2. **发射合规**：两阶段保护性 unit 五件套验收、快照 SNAPSHOT_BASE+require_snapshot_fresh、deterministic seed0、GPU6 UUID、cgroup、receipt；执行盘 git 只读；OMP≤4。
3. **Stage A 产物**：`pretrained_rssm.pth` + recon/KL 收敛曲线 + 加载账（RSSM 键热）。
4. **Stage B 完整曲线**：逐 epoch Overall_3D_moderate、Peak-3（均值+3 epoch）、Best Val、ep8–10 窗口、逐类。
5. **判定一致**：按 §7 给判定，与 Peak-3 一致；机制读数齐全（train AP/逐类/残差比）。
6. **证据可追溯**：配置 SHA、ckpt SHA、GPU UUID+nvidia-smi 快照、完整日志保留；`docs/training_runs_full.md` 追加叙事节（**先查尾部最大 § 号**）+ `docs/todo.md` 标记。

## 10. 禁止 / 止损

- 未经用户批准不得发射 Phase 2/3。
- 不得按结果改 §7 判定门。
- 不得扰动 GPU5/7 在训 unit；GPU4 禁用。
- smoke 反复失败 / RSSM 无梯度 / 无框模式崩 → 停下报根因，不强行发射。
- 训练日志/launch/receipt/曲线一律保留；清理只许删 *.pth 且先写 manifest。
- 时间汇报 UTC+8。

## 11. 下游

- 成立 → 预训练 RSSM 进主线，后续臂从 `pretrained_rssm.pth` 热启动；与 A1+A4 叠加另议。
- 无差异/判负 → 记录"稠密预热对 RSSM 无 AP 增益"（§316.4 数据侧墙的又一证据），公平性副产物仍入论文；资源转数据侧。