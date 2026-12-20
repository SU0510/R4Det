# Stage B v1 / v4 ep3、读出设计与全窗口 BPTT 讨论记录（2026-12-19）

> 性质：讨论记录/待决策备忘，不是已执行变更，也不是正式训练结论。
> 本轮讨论期间未停止或修改 GPU6 Stage B v1，未修改读出代码/配置；GPU5 上的 architecture clean A0–A3 300-iter 选择试验继续运行。
> 记录时间：2026-12-19（UTC+8）。

## 1. GPU6 Stage B v1：建议止损，但暂未动

只读检查状态：

- service：`predpretrainB-gpu6.service`，active/running，GPU6；
- 当前快照/协议：旧 Stage B v1（`r4det_predpretrain_20261217`，bptt0/free_nats=1/no Stage A v4 aux/no strict history consumer）；
- 最新 checkpoint：`latest.pth -> epoch_9.pth`，已跑 9/18 epoch；
- val `pts_bbox/KITTI/Overall_3D_moderate` 曲线：

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall_3D_moderate | 29.7957 | 31.7022 | 40.4117 | 38.8560 | 39.6721 | **44.0722** | 41.1545 | 41.9503 | 43.6297 |

判断：

- ep3–9 基本停在 38.9–44.1 平台，最好 ep6 44.07，ep9 43.63，仍低于 trunk mainline 45.9742；
- 剩 9 个 epoch 约需 ~30h，当前趋势看不到追平基线的希望；
- 旧协议本身与当前 Stage B v4 设计不同：free-nats=1 约 99.75% clamp、bptt0、没有 Stage A v4 的 forecast/posterior aux、没有 strict history consumer；
- 结论：**v1 应停止，不再作为主线训练底座**。停止时需同时处理 cron 中 `watch_units_30min.sh predpretrainB-gpu6:6`，避免 watchdog 自动拉起；保留日志、receipts、旧 checkpoint（清理需另写 manifest）。

本次用户要求先不动 GPU6，故本轮**未执行停止操作**。

## 2. Stage B v4 + Stage A v4 ep3：方向正确，但正式 18e 前仍有 gate

已有候选配置：

- `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v4_final_ep3_18e.py`
- 初始化：Stage A v4 `epoch_3.pth`；
- KL4x：`kl_beta_dyn=0.5 / kl_beta_rep=0.05`，无 free-nats，`kl_scale=1.0`；
- aux：`forecast_occ=4.0 / posterior_occ=2.0`；
- `rssm_bptt_steps=2`、`future_write=None`、strict history consumer、`checkpoint=True`；
- 300-iter 对照与机制探针显示 KL4x 在 z/rcs/props/occ 控制及 detection/KL 比上为三臂最佳，300-iter finite、clamp=0、prior/posterior std 健康；strict consumer 的梯度通路、gate、当前特征 swap invariance（0）已验证。

但 §367 梯度衰减探针仍未关闭 gate：

- step200 的 `posterior_occ` 份额约 1.406（参考目标 .434），KL 份额约 .758，velocity 约 .282；
- detection 主梯度衰减到 step0 的约 .33–.39x；
- gate 的 detection 梯度从 step0 1.241 降到 step200 约 .08–.19；
- 该探针为单 seed、200 步、accum1、无 val AP，不能据此宣称 KL4x 是最终完美配置；
- 既有结论：**不要仅凭 300-iter/decay 结果直接发射正式 18e**，应先补一个短的单变量 control（例如 posterior_occ 降权/occ 通道权重，或 500-step/GA6 衰减探针）。

## 3. 读出设计：当前 strict-history 版是控制/证明版，不应锁死为最终版

### 3.1 当前 strict history consumer 的问题

当前 Stage B v4 的 `history_consumer` 路径：

- `pre-current h/z -> identity transition -> prior_mu -> output_proj -> channel RMS -> zero-init 1x1 gate residual`，不读当前帧；
- 优点：当前特征 swap 严格为 0，因果性干净；
- 局限：
  - Stage A v4 的 prior 是在 `deform_align(h, current_feat)` 条件下训练的；strict identity 是 OOD 输入。prior-only rollout 证据（§365）：
    - strict history-only：occ IoU `.0718 -> .0099 -> .0025`
    - aligned prior（oracle future feature 仅用于 align）：`.935 -> .930 -> .930`
  - detection 对 history gate 梯度随训练衰减明显（step0 1.241 -> step200 .08–.19）；
  - 它是“检测梯度能到达 prior/transition”的干净基线/证明，不足以作为最强读出。
- 结论：**同意“现在这版不必作为最终读出锁死”**；但先保留为对照。

### 3.2 A1/A2 aligned readout 的泄漏 caveat

主路径 `MotionAlignedRSSMFusion._deform_align`（`mmdet3d/models/fusion_layers/rssm_fusion.py:1542`）：

```python
concat = torch.cat([feat, state], dim=1)
```

- `feat` 是当前帧 BEV 特征，因此 offset/mask 预测依赖当前帧；
- A1/A2 的 aligned prior 使用该主路径，故 A1/A2 相对 A3 的差异可能混入当前帧泄漏；
- 没有 alignment 泄漏审计前，不能把 A1/A2 直接升级为最终读出，也不能声称“aligned prior 优于 strict history”是纯因果结论；
- 已完成的只读审计：`docs/evidence/alignment_leak_audit_20261219/REPORT.md`（探针 `/data/lurui/work_dirs/alignment_leak_audit_20261219/probe_alignment_leak.py`，JSON `docs/evidence/alignment_leak_audit_20261219/leak_audit.json`；GPU7，无 optimizer.step、无 checkpoint、未改主仓代码）。
  - 主路径当前帧泄漏已确认：固定 `h_prev/z_prev`，替换当前 `feat`（feat_zero / feat_other）时，`h_offset rel-L2=0.9746/0.1195`、`z_offset=0.9413/0.2036`、`h_aligned=3.631/0.8888`、`z_aligned=5.422/0.8707`、`mu_p=1.3385/0.6860`；泄漏沿 offset/mask → aligned state → transition → prior_mu 三层传递。
  - A1/A2 aligned-prior consumer 继承该依赖：A1/A2 的 `aligned_prior_mu` 同幅泄漏；A1 初始零 gate 遮住输出，但内部 `mu_p` 已泄漏；A2 evidence map `feat_zero rel-L2=0.9835`、`feat_other=0.6280`。
  - A3 strict history 控制：`current_feat_swap_max_abs_diff=0.0`；但 `history_gate` 为零初始化、`strict_residual_norm=0.0`，需在 gate 非零/训练后补一次非退化检查；代码路径本身不读取当前 feat。
  - 梯度（初始化态，`L_det_box`）：A1/A2 的 align 参数已有非零检测梯度（`align_h_offset_mask=0.3913`、`align_z_offset_mask=1.1265` 等）；A3 `prior_mu` 初始梯度为 0（零 gate 阻断），`history_gate` 梯度 `0.9079`。
  - 结论：A1/A2 vs A3 的 clean A0–A3 结果只能作当前前向路径下的读出对照，不能直接当作“aligned prior 优于 strict history”的因果证据；后续需做 state-only offset / identity / strict-history prior 消融，且 A3 需补非零 gate 检查。审计未启动任何消融训练。

### 3.3 需要先确定的因果契约

| 路径 | 允许看当前帧吗 | 用途 |
|---|---|---|
| 因果 prior / future prediction | 不允许 | 论文的预测未来机制；strict history 或只用历史/过去运动估计的 warp |
| 观测条件下的检测读出 | 可以 | 当前帧检测 AP；允许用当前观测对齐历史，但必须明确是 observation-conditioned readout，不是纯 causal prior |

候选路线：

1. **纯 causal 路线**：strict history / history-only offset / 无 ego pose 时用过去状态估计运动；
2. **观测条件 + 独立 strict prior 双路径**：检测读出允许当前帧对齐，同时保留 strict prior 分支做预测/机制监督，并在论文中明确区分；
3. **中间路线**：只用历史状态预测 offset，不用当前 feat；因果干净但运动能力较弱，需单独验证。

初步倾向（**未定案**）：最终方案可能是“观测条件下检测读出 + 独立 strict prior 通道”的双路径；需等 A0–A3 clean 300-iter 与 alignment 泄漏审计结果后再定。

## 4. 关于“不用 trunk，直接在满 BPTT 上改”

### 4.1 满 BPTT 的含义

- 当前 Stage B v4 使用 `seq_len=3`、`rssm_bptt_steps=2`；在 `history_steps = N-1 = 2` 下，**已经是当前 3 帧窗口内的满 BPTT**（不是 bptt0/1）。
- 若“满 BPTT”指更长窗口（N=4/8+）满 BPTT 或跨窗口状态携带（streaming TBPTT），那是另一项结构改动，当前 v4 不具备；需要单独做显存/速度/gradient/state smoke，不能与读出改造混在一起。

### 4.2 trunk 的角色

- 如果指旧 v1/trunk 18e 训练协议与初始化：**同意不再作为新实验底座**；新开发底座应为 Stage B v4 ep3 的 full-window BPTT lineage。
- 如果指 R4Det 的检测 backbone/neck/head 架构：**不能直接丢掉**；检测协议、AP 对比及归因链仍需要它。trunk 45.9742 仍是评估参考锚，而不是继续训练的模型。
- 若真要更换检测 trunk 架构，那是与 RSSM/读出不同层的大变量，应另立项，不与读出选择混合。

## 5. 后续顺序（讨论结论）

1. 先完成 GPU5 上正在运行的 architecture clean A0–A3 300-iter 读出选择试验并分析；
2. 并行/随后完成 alignment 泄漏只读审计（GPU7）；
3. 基于证据确定因果契约与读出候选；在 full-BPTT Stage B v4 ep3 底座上只改一个读出变量，先做短 300-iter + 梯度/衰减验证；
4. 等 gate/读出确定后，再考虑正式 18e；不在读出未定前先用当前 strict-history 版直接烧 18e；
5. GPU6 v1 暂时按用户要求不动，后续按止损流程停止并处理 watchdog。

## 6. 相关证据与路径

- `docs/training_runs_full.md` §361–§367（Stage B v4 strong、ep3 诊断、300-iter 控制、decay gate）
- `docs/evidence/stageB_v4_decay_probe_20261219/REPORT.md`
- `docs/evidence/stageB_v4_ep3_validation_20261219/REPORT.md`
- `docs/evidence/stageB_v4_consumer_20261219/`
- `docs/evidence/stageA_v4_ep3_prior_probe_20261219/REPORT.md`
- `docs/evidence/alignment_leak_audit_20261219/REPORT.md` / `leak_audit.json`
- `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v4_final_ep3_18e.py`
- `configs/r4det/TJ4D-R4Det_arch_A0_posterior_only_18e.py` / `A1` / `A2` / `A3`
- GPU6 v1 workdir：`/data/lurui/work_dirs/predpretrain_stageB_n3pkg_18e_seed0_gpu6_20261217/`
- GPU5 clean 试验：`/data/lurui/work_dirs/stageB_v4_arch_clean_*_smoke300_gpu5_20261219/`
