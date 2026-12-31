# 执行方案：RSSM grounded 预测式预训练（option-b）→ 检测判定

> **冷启动自包含执行 spec。实现已完成并提交（commit `53fda42`），Phase 0/1 冒烟已全过。**
> 执行会话的任务 = **预发射补门（§3）→ Phase 2 Stage A 发射（§4）→ Phase 3 Stage B 发射（§5）→ 判定（§6）→ 机制读数（§7）→ 记录（§8）**。
> **不要重新实现模型代码**（已完成，§1）。**Phase 2/3 正式发射需用户显式批准**；§3 补门探针可先行。
> 主指标 `pts_bbox/KITTI/Overall_3D_moderate`；汇报时区 UTC+8；服务器日志原始时间 UTC。

## 0. 一句话任务与定位

把 RSSM 预训练目标从死 copy-recon 换成 **grounded 下一帧占据预测**（prior 通路、bptt2 rollout），训一个预热 RSSM（Stage A），再暖启动检测（Stage B），与 trunk（冷 RSSM）做**单变量对照**。

**诚实定位：这是论文机制/公平性研究（目标 1），不是 AP 天花板赌注（目标 2）。** §316.4 数据侧墙 + fwbptt2 判平 + 死 recon 三重证据 → AP 突破预期低。价值：① 把 RSSM 动力学监督做真（grounded 预测，非死 recon/fw 假装）；② 实证 RSSM vs GRU 机制差异（世界模型预测能力，GRU 架构做不到）；③ 结 §194 公平性。**AP 主赌注仍是数据侧 A1+A4。** 即便本臂 AP 判平，「grounded 动力学预热对 AP 无增益」也是数据侧墙的机制证据 + 创新点实证。

## 1. 实现状态（已完成，勿重做）

**主仓 commit `53fda42`**（分支 codex/q-quality-screen），9 文件 +887/-3。改动：
- `mmdet3d/models/fusion_layers/rssm_fusion.py` MotionAlignedRSSMFusion：
  - `forecast_occ` 配置 + `occ_pred_head`（ConvModule(h_dim→64)→Conv2d(64→1)）+ `forecast_loss`（前景加权 BCE，fg_alpha=5）。
  - forward 在 alignment **之前**从 `self.h_state`(=h_{t-1}) 出 `_pred_occ`（保证预测间隙，不含当前观测 e_t）；frame0 fresh→skip。
  - **fw-off bptt2 历史帧**（`forecast_cfg is not None and not detach_state`）走 `_FutureStateCheckpoint.apply(self, feat.detach(), self.h_state, self.z_state, velocity, use_posterior, deterministic, feat.new_zeros((),requires_grad=True))`，早返回 `(output,None,None,h_t,z_t,None)`，状态链 live。
  - forecast 模式**移除死 recon**（`reconstruction=None`，spec §2.3）；trunk/Stage B（forecast_cfg=None）recon 逐位未变。
- `mmdet3d/models/detectors/R4Det.py`：`_build_bev_occupancy`（原始雷达点 x→dim2/y→dim3 投影 BEV 格，GT-free）+ forecast loss 接线（extract_feat 当前帧 + forward_train `loss_rssm_forecast`）；折叠窗历史循环新增 `elif forecast_cfg` 分支（`torch.no_grad()` + `rssm_detach_state=False` + `rssm_history_losses=None`，镜像 fw 写目标分支显存纪律）；`loss_rssm_recon` 加 None 守卫。
- 配置 `configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py`（继承 dense_2e）。
- 双 smoke + 证据 `docs/evidence/rssm_predictive_phase05_20261216/`、`...phase1_20261216/`。

**与 fwbptt2 异同**：checkpoint 轮子（`_FutureStateCheckpoint`+`_future_state_path`+调用签名+bptt2 live 链+backbone detach）**逐字复用**；不同 5 处——入口（主线 forward 新分支 vs fw write 分支）、fw 关/开、3D 框关/开、活跃监督 forecast vs fw+检测、BN 包裹无 vs `_swap_stateful_to_clones`（历史帧是真实序列帧非额外 reentry，BN 更新合法；backward 重算仍用 `_swap_bn_to_clones` 防双更新）。

**冒烟已过**（证据 json）：Phase 0 CPU ALL_PASS；Phase 1 GPU（GPU6 bs2）**ALL_PASS**，8 iter/0 OOM/**峰值 20.40 GiB（余量 3.1）**，G2 `transition_grad_from_forecast=434.8>0`（forecast-only 反传穿 2 步状态链到 transition，动力学训练实证），forecast 0.90→0.57 递减，G3 fw+3D框缺席，G5 occ_frac=0.0024。

## 2. 设计要点（验收对照用）

- **预测目标**：当前帧原始雷达 BEV 占据格（point_cloud_range [0,-39.68,-4,69.12,39.68,2]，bev 216×248），有点=1/0，前景加权 BCE（fg_alpha=5），GT-free。
- **预测通路**：`occ_pred_head(h_{t-1})`，h_{t-1}=上一帧确定性状态（prior 通路，**不含 e_t**）→ 真 1 步预测间隙。posterior 通路仍供检测融合（不动）。
- **梯度拓扑**：bptt2 + fw None → 历史帧 checkpoint（backbone detach、状态段 backward 重算、状态链 live）；当前帧 forecast/KL/props_latter 梯度经 h_1→frame1 checkpoint→h_0→frame0 checkpoint→transition/prior，**真 2 步 rollout**。
- **Stage A 承载** = forecast + KL + props_latter（死 recon 已移除）。backbone 稠密 aux（depth/msk2d/props_former）照常训 backbone（freeze_images=True）。
- **不是 DreamerV1 recon**：DreamerV1 recon=posterior 随机采样重建当前原始观测；本方案=prior 通路 grounded 预测（预测≠重建），精神更接近 DreamerV1 prior imagination。

## 3. 预发射补门：static-copy 基线（★必做，尚未做；第二死任务防线）

冒烟 G1–G6 未含 static-copy 对照。**发射前/Stage A 早期必须实证 forecast 击败静态复制**，否则 RSSM 只学静态复制、没学动力学 → validity 失败，停，不得发射/继续。

方法（只读探针，先 smoke 单 batch 再全量；OMP≤4）：
1. 取若干帧（train/val 各几帧），构造当前帧占据目标 `occ_t` 与上一帧占据 `occ_{t-1}`（同 `_build_bev_occupancy`）。
2. **static-copy 基线损失** = 前景加权 BCE(`occ_{t-1}` 当 logit 或 sigmoid 前值, `occ_t`)，与 forecast_loss 同口径（fg_alpha=5）。
3. 加载 Stage A 产物（或训练早期 ckpt），算模型 forecast_loss。
4. **判据**：forecast_loss 必须**显著低于** static-copy 基线（建议相对降幅 ≥10%，或绝对差显著大于 0；雷达稀疏场景静态占比高，若 forecast≈static-copy 即判失败）。
5. 逐帧抽查占据目标与原始雷达投影逐格一致（grounded sanity）。
- 失败 → 停，报根因；按 §10 转 delta-占据（运动）目标或换 grounded 目标，另议（需用户裁决）。
- 证据落 `docs/evidence/rssm_predictive_staticcopy_<date>/`。

## 4. Phase 2 — Stage A 预训练发射（需用户批准）

**配置**：`configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py`
- 2 epoch（官方第 2 层 1epoch@8×A800，单卡给从零 RSSM 余量；看 forecast 收敛可微调，须用户同意）。
- box off / bptt2 / fw None / forecast on / eval 禁（interval=1000000）/ bs2×GA6(eff12) / free_nats=1.0 / lr2e-4 AdamW / `load_from=checkpoints/pretrained_tj4d.pth`（暖 backbone，RSSM fresh，官方 GRU unexpected 忽略）/ resume_from=None。

**卡位**：GPU6（UUID `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`，与 trunk 同卡）。发射前 `nvidia-smi` 查空 + **grep 训练记录禁触/坏卡标注**（nvidia-smi 空闲≠可用）；**GPU4=GPU-32761a59 物理坏卡禁用**；不得扰动 GPU5/7 在训。

**快照流程**（AGENTS.md 规则 11，禁用 git worktree）：
1. 主仓代码已 commit（`53fda42`，或发射时 HEAD）。
2. `cp -a`（**排除 .git**）→ `/data/lurui/source/r4det_predpretrain_<date>/` 纯目录快照。
3. **最后一步写 `git rev-parse HEAD > <快照>/SNAPSHOT_BASE`**。
4. 发射脚本/unit `ExecStartPre` 调 `tools/require_snapshot_fresh.sh <快照>`（快照基之后主线在 me_rssm/mmdet3d 有新 commit 即 abort；git 报错也 abort）。
5. 训练记录写明「快照 = 主仓 commit `<SHA>` 拷贝」。**执行盘 git 一律只读**。

**保护性 systemd user unit（五件套 + 本轮关键 env）**：
- 先 `loginctl show-user lurui -p Linger` 须 `yes`（否则 `loginctl enable-linger lurui`）。
- `WorkingDirectory=<快照绝对路径>`；配置/work-dir/日志绝对路径固化。
- `Environment=CUDA_VISIBLE_DEVICES=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`（物理 UUID）。
- `Environment=TMPDIR=/tmp`（或 /data/lurui/tmp；禁依赖 Qoder remote-worker 临时目录）。
- `Environment=PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6`（历史 §210.1 记录）——**已被 2026-12-24 §392 规则取代**：以后显存/OOM 修复速度优先默认用 activation checkpointing，禁止用 `garbage_collection_threshold` / `max_split_size_mb` / `RSSM_EMPTY_CACHE_EVERY` 三项作为修复手段；仅 checkpointing 已评估仍不可行时，先报告并取得用户明确同意，才可作为有记录的兜底（见 AGENTS.md 第15条）。
- `ExecStart=<r4det python> tools/train_vod_runtime.py --config <配置> --work-dir <fresh work_dir> --deterministic --seed 0 --detect-anomaly off`。
- `Restart=on-failure` / `RestartSec=30` / `StartLimitIntervalSec`+`StartLimitBurst`（有界，正常完成不得重复拉起）。
- python = `/home/lurui/envs/miniforge3/envs/r4det/bin/python`。
- work_dir fresh：`/data/lurui/work_dirs/predpretrain_stageA_2e_seed0_gpu6_<date>/`（不存在）。

**发射验收**（全过才报「保护性启动成功」）：unit ActiveState/SubState=active/running、MainPID `/proc/<pid>/cgroup` 在 `user@1001.service/app.slice/`（非 Qoder worker cgroup）、runtime receipt=running、GPU UUID 正确、日志首个有限训练迭代；保留 `systemctl --user status`、cgroup、receipt 证据。

**收敛读数与产物**：eval 禁 → 看 forecast/KL/props_latter loss 曲线；存每 epoch ckpt；**产物 `pretrained_rssm_pred.pth`**（forecast 收敛最佳/末 epoch，注明选择依据）。**显存看守**：峰值≈20.4 GiB（余量 3.1），盯 OOM 致命签名（参照 §210.1 看守）；真实训练每 iter backward 释放图，不泄漏。

## 5. Phase 3 — Stage B 检测发射（需用户批准）

**配置**：trunk n3pkg **原样**（bptt0 + fw，开框），唯一改动 `load_from=<Stage A 产物 pretrained_rssm_pred.pth>`（RSSM 动力学预热），18e。协议与 trunk **逐项对齐**：seq3 / BPTT0 / bs2×GA6=eff12 / 5706 iter / lr2e-4 cosine / seed0 / deterministic。
- Stage B 加载 Stage A 产物：RSSM 权重迁移、occ_pred_head unexpected 忽略、box head fresh（missing）→ 暖启动 RSSM。**vs trunk 单变量 = RSSM 初始化（冷 vs 预测式预热）**。
- GPU6 同卡、五件套（含 alloc conf）、快照同流程（SNAPSHOT_BASE+require_snapshot_fresh）、fresh work_dir `predpretrain_stageB_n3pkg_18e_seed0_gpu6_<date>/`。
- 逐 epoch val `Overall_3D_moderate`（bs=1 评价口径 R3.2）。

## 6. 判定门（预注册，发射前冻结，不得按结果改）

- **Peak-3 Mean**（全部 val epoch top-3 等权均值，同值取 epoch 靠后；写均值+3 epoch 号）vs trunk **45.9742**，bs=1（R3.2），±2.0：
  - ≥47.97 **成立**（进主线）；43.97–47.97 **无差异**；≤43.97 **判负**。
- **中段止损**：ep8–10 均值 vs 44.92，≤42.92 且无升势 → 停机。
- Best Val（论文数字）= 最大单点+epoch；ep12–16 均值/中位数只作稳定性体检（不参与排名）。
- 可比性：只有同物理卡集合+同协议 run 才成干净单变量结论；跨卡/跨协议只作混杂参照并就地标注（§239 格式）。

## 7. 机制读数（判定后补，论文核心）

① forecast 收敛曲线 + **static-copy gap**（动力学学到多少，§3）；② KL raw mean（bptt2+fn1.0+fw关 首个干净组合）；③ train AP vs trunk 77.11；④ 逐类别拆解；⑤ 残差幅度比（vs 6.93）；⑥ **动力学预测质量与 AP 的相关**（本方案核心机制问题）；⑦ RSSM vs GRU 机制差异实证（公平性，§194）。

## 8. 验收与记录

1. **validity**：§3 static-copy 击败 + 冒烟 G1–G6（已过）+ 预测间隙/rollout 梯度（G2 已实证）。
2. **发射合规**：两阶段五件套 + alloc conf + 快照 SNAPSHOT_BASE/require_snapshot_fresh + deterministic seed0 + GPU6 UUID + cgroup app.slice + receipt running + 执行盘 git 只读 + OMP≤4（探针）。
3. **Stage A 产物**：pretrained_rssm_pred.pth + forecast/KL 收敛曲线 + static-copy gap。
4. **Stage B 完整曲线**：逐 epoch Overall、Peak-3（均值+3epoch）、Best Val、ep8–10、逐类。
5. **判定一致 + 机制读数齐全**（§6/§7）。
6. **证据可追溯**：配置/ckpt SHA、GPU UUID+nvidia-smi、完整逐 epoch 日志、launch/receipt/runtime_receipts 全保留。
7. **记录**：`docs/training_runs_full.md` 追加节（**先查尾部最大 § 号**，当前 §329 已记实现+冒烟；发射/判定续 §330+）+ `docs/todo.md` 标记。清理只删 *.pth/*.ckpt 且先写 manifest；日志/曲线/证据一律保留。

## 9. 禁止 / 止损 / 坑（本轮实证）

- 未经批准不得发射 Phase 2/3；不得按结果改 §6 判定门；不得扰动 GPU5/7；GPU4 禁用。
- **static-copy 不击败 → validity 失败，停**（第二死任务防线，最重要）。
- forecast 近零 / rollout 无梯度 / 预测间隙破 → 停，报根因。
- **bs1 不可行**：深度网 BN1d 训练态 `(1,33)` 输入崩（`Expected more than 1 value per channel`），§210.1 已硬否决；**不要降 bs1**。
- **显存修复规则（2026-12-24 更新）**：旧 `max_split_size_mb:128,garbage_collection_threshold:0.6` 强制项仅保留为历史记录；以后速度优先的显存/OOM 修复先用 activation checkpointing，禁止用 `garbage_collection_threshold` / `max_split_size_mb` / `RSSM_EMPTY_CACHE_EVERY` 三项作为修复手段；仅 checkpointing 已评估仍不可行时，先报告并取得用户明确同意，才可作为有记录的兜底（见 AGENTS.md 第15条、`docs/training_runs_full.md` §392）。GPU 选择必须用物理 UUID 锁卡。
- **smoke/探针 loss 求和须 `'loss' in k`（子串）**，对齐 trainer `_parse_losses_fused`（base.py:167）；`startswith('loss')` 会漏 `depth_loss_*`/`bev_mask_*_loss_*`/`range_loss_*` 分支 → 图泄漏假 OOM。
- sequence-start 帧（forecast 缺席）若跳 backward 须做丢弃式 backward 释放图（fusion 每样本 KL 存模型属性持图）。
- 快照切割最后一步写 SNAPSHOT_BASE；发射调 require_snapshot_fresh；执行盘 git 只读；单一推送出口=workspace 主仓，push 前 fetch、只 merge、禁 force-push。
- 风险：① 雷达稀疏→前景加权+static-copy 防线；② 场景静态→forecast 退化为复制（static-copy 检测）；③ §316.4 数据侧墙+bptt2 判平前科→AP 预期低。

## 10. 下游

- 成立 → grounded 动力学预热进主线，RSSM 世界模型叙事立住。
- 判平/判负 → 记机制读数（forecast 学到动力学但 AP 不变 = 数据侧墙又一证据），创新点（GRU 做不到的预测能力）仍入论文。
- static-copy validity 失败 → 雷达占据预测退化为静态，转 delta-占据（运动）目标或换 grounded 目标，另议（用户裁决）。