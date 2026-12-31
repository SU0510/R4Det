# balance8 交接包（2026-12-24，UTC+8 下午）

> 目的：把 Stage A v5d-AB-split balance8 的现有证据、尚未解决的问题和新会话下一步工作固定下来。
> 当前主线仍是 `pts_bbox/KITTI/Overall_3D_moderate`，但**不要再用 StageA 代理指标替代 StageB AP 结论**。

## 0. 先做状态核对（不要直接假设）

1. 看 `systemctl --user status` / `nvidia-smi`；当前时间点记录如下，新会话必须重新确认：
   - GPU6：`stageB-pathC-v5c-igdr-gpu6.service` 在跑，**不要碰**；UUID `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`。
   - GPU7：`stageB-v6-readout-gpu7.service` 在跑，**不要碰**；UUID `GPU-a29849fe-add2-351c-878e-b6b103bb091e`。
   - GPU5：之前空闲，UUID `GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745`；使用前用 `nvidia-smi` 和 `ps` 再确认。
   - GPU4 不可用；GPU0/1/2/3 当时有其他用户进程。GPU 一律用物理 UUID，禁止用 index。
2. `/data` 约 20G 可用（97%）；**不要**顺手删数据/日志/快照；清理必须按 AGENTS.md 写 manifest。
3. 训练期间不要改正在使用的快照或主仓 `mmdet3d/`、`me_rssm/`；正式新 run 必须遵守：
   主仓 commit → `cp -a` 纯快照（排除 `.git`）→ 写 `SNAPSHOT_BASE` → `tools/require_snapshot_fresh.sh` → systemd user unit（UUID 锁卡、`--deterministic --seed 0`）。
4. 当前工作树有本轮未提交改动（**rollout 可选实现**，见 §2）：
   - `mmdet3d/models/fusion_layers/rssm_fusion.py`
   - `mmdet3d/models/detectors/R4Det.py`
   - `configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_rollout.py`
   - 另有之前会话留下的 `AGENTS.md`、`docs/todo.md`、`docs/training_runs_full.md`、`docs/rssm_predictive_pretrain_spec.md` 修改；不要盲目覆盖/回滚。

## 1. 已定事实（不要重新考古）

### balance8 是什么
- Stage A v5d-AB-split balance8：
  - 快照：`/data/lurui/source/r4det_stageA_v5d_20261222`
  - 正式配置：`configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_usez.py`
  - 正式权重：`/data/lurui/work_dirs/predpretrain_stageA_v5d_AB_split_balance8_seed0_gpu5_20261223/epoch_3.pth`
  - 全量验收输出：`/data/lurui/work_dirs/stageA_v5d_AB_split_balance8_acceptance_20261223/`
    - `balance8_ep3_val3.json`
    - `balance8_ep3_prior_structure.json`
    - `balance8_ep3_grad_channels_8b_fixed.json`
    - `balance8_ep3_rollout.json`
    - `balance8_ep3_within_window_openloop.json`
- 训练记录：`docs/training_runs_full.md` §391；balance8 定稿与平衡曲线见 §375/§376。

### balance8 不是坏模型
- val3（2040 scanned / 2028 scored）：
  - `forecast_mean = .0421`，static-copy `.4283`，relative improvement **90.17%**
  - forecast occ IoU `.4542` / F1 `.6126`；posterior occ IoU `.9328` / F1 `.9650`
  - `hist_ok_fraction = .9951`
  - `stat_posterior_std / stat_prior_std = .9332 / .9706`
  - KL clamp `0`
- prior structure（200 batches / 4,079,616 cells）：
  - `dead_fraction = 0`，`corr_mu_q_mu_p = .8036`
  - `sample_corr.mean = .9198`，`98.8%` channels correlation > .3
  - `posterior_std_mean / prior_std_mean = .8988 / .9525`
  - KL raw p50 `.0066` / p95 `.551` / p99 `2.14`
- 8-batch 梯度（fixed/isolated）：
  - 顶层份额：`L_KL 3.19% / L_forecast 27.86% / L_post_recon 54.21% / L_prior_recon 8.68%`
  - `L_props_latter 5.36%`
  - `prior_logstd` 有直接 `prior_recon` 梯度（约为 KL 梯度的 5.21×），prior 没死
  - `L_KL:output_proj = 0` 是当前计算图的正常结果，不要误当 bug
- 结论：**KL/prior 结构基本健康；不要再为了“看起来更均衡”盲目改权重。**

## 2. 刚完成的 rollout 实现（可选，不是当前优先级）

为响应用户之前提出的“修 H2/H3 多步 occupancy 开环漂移”，已在主仓加入：
- `strict_prior_rollout()` / `forecast_rollout_loss()`：严格 prior 状态滚动（只使用 detached 历史 `h/z`、transition、prior_mu、zero action），不读当前帧特征；
- `R4Det` 在历史帧保存 anchor，当前帧计算 `loss_rssm_forecast_rollout`；
- 新配置 `TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_rollout.py`，`rollout_horizons=(2,3)`，`rollout_loss_weight=0.25`；
- CPU 构建和 GPU5 2-batch smoke 通过：loss 有限、非零，梯度到达 transition/prior_mu/occ_pred_head，峰值显存 `20.76 GiB`。

**但是用户明确质疑并推翻了“先修 H2/H3”的优先级：**
> 检测任务推理时不会直接开环 rollout；StageA 的 H2/H3 开环预测并不是检测路径的直接输入。

因此新会话必须遵守：
- **不要把 H2/H3 rollout 当作直接提升检测 AP 的必修项。**
- 当前 N=3 窗口只有 H2 有未来目标；H3 只有在 `seq_len>=4` 才会启用。
- 保留实现作机制诊断/可选正则即可；除非 StageB 明确消费 prior/forecast，否则不要为它重跑 balance8 3ep。
- 如果后续要做，先确认 StageB history/prior 分支的 branch-off/梯度确实依赖 prior 多步预测，再讨论权重。

## 3. balance8 真正剩下的问题（按对检测的相关性排序）

### P1：历史状态质量 / 跨 clip 泛化（最值得修）
证据 `balance8_ep3_val3.json` 的 latent probes：
- `post_hz` parity R² `.9665` / clip R² `.9492`
- `post_z` `.9557` / `.9317`
- `post_h` `.9374` / `.8964`
- `hist_h`（只用历史 h）**`.8661` / `.7499`**

解读：当前帧 posterior 很强，但**只用历史状态时明显变弱，换 clip 掉得更多**。若 StageB 的 history/prior readout 使用 `h_{t-1}`，会继承这个瓶颈；若 StageB 分支根本没被检测使用，则应先修 StageB readout/gate，而不是继续改 StageA。

待办：
1. 先确认 history 帧的监督是否真正进入状态：检查 `R4Det` 的 `history_rssm_losses`、`_hist_frame_*` 路径，以及 balance8 配置实际启用的 `forecast/posterior/prior` 历史项；不要只看代码注释。
2. 若 history 状态确实欠监督：设计**历史帧直接状态辅助监督**（不是当前帧 shortcut），并在 clip-disjoint split 上复验 `hist_h` R²。
3. 任何改动先用 500-iter 校准/短 smoke 验证；不要直接 3ep 全训。

### P2：forecast occupancy 的动态弱项（有证据，但不是检测直接输入）
`balance8_ep3_val3.json`：
- enter recall `.5894`
- exit FP rate `.4147`
- persist recall `.9547`
- bg FP rate `.00387`
- 速度 bin recall `[12,∞)` `.1905` vs static `.2540`；`[6,12)` `.1269`；`[2,6)` `.2943`
- H1 forecast head precision 约 `.50`

解读：模型对“新进入、退出、高速运动”偏弱，更像 persistence。  
但**检测推理不直接使用 forecast occupancy**；只有在 StageB history/prior 分支消费 forecast/prior 时才值得为检测 AP 修。否则记录为机制弱项即可。

### P3：prior 相对 posterior 的预测差距（条件性修）
- prior 本身没坏：dead=0，clamp=0，`corr_mu_q_mu_p .8036`，`sample_corr .9198`；
- 但 `mu_p_var .1706` vs `mu_q_var .2608`，prior 跨样本方差更低、更保守；
- H2 open-loop prior decoder occ IoU `.233` vs teacher-forced posterior `.928`；velocity R² `.716` vs `.903`；
- `L_forecast` 对 `prior_mu / prior_logstd` 的梯度为 0（当前结构设计），prior 主要靠 KL + prior_occ。

待办：**先核查 StageB 是否真的消费 prior**（见下），不要盲目提高 prior loss 或把 rollout 指标变好当作 AP 提升。若 StageB 确实用 prior，再考虑直接 prior 监督/读出路径修复；若没有，prior 差距不是当前检测 AP 的主要瓶颈。

### P4：小瑕疵
- `hist_ok_fraction .9951`，约 0.5% 无效历史帧仍可能进入部分历史 loss；真实但很小，排在后面处理。
- 不要把 `L_KL:output_proj=0` 当故障（当前 KL 图不经过 output_proj）。

## 4. 最重要的空白：balance8 还没经过 StageB 验证

**目前 StageB v6 的初始化不是 balance8**（文档记录初始化来自 StageA v5d-AB `epoch_3.pth`；新会话需再核对当前运行 unit/config）。因此：
- 现在讨论的 `hist_h`、prior 弱项、forecast 弱项都还是**代理证据**，不能直接推出 balance8 的 AP 排名；
- 下一步应先做**StageB 消费路径验证**，而不是继续堆 StageA 指标：
  1. 在空闲卡（优先 GPU5，先确认）用 balance8 ep3 初始化，跑当前 StageB v6/最新 readout 配置的 **500-iter 校准/短 smoke**，不要直接 18e；
  2. 记录并检查：
     - `history_gate` 是否活跃/饱和；
     - `prior_readout` / `aligned_prior_readout` / `history_residual` 是否收到检测梯度；
     - prior_mu / prior_logstd / transition / encoder 的检测与辅助梯度份额；
     - branch-off（关闭 history/prior consumer）对检测 loss / val 的影响；
  3. 只有当 branch-off/梯度证明 history/prior 分支确实被检测使用，且历史状态弱是根因，才回到 StageA 修 P1；
  4. 如果历史分支没有检测梯度，优先修 StageB 的 readout/gate，而不是重训 StageA。

## 5. 新会话建议工作顺序

1. 只读核对当前 unit、GPU、快照、balance8 checkpoint 与 evidence 文件；不要碰 GPU6/7 正在跑的 run。
2. 先做 **StageB balance8 init 的 500-iter 梯度/readout/branch-off 诊断**（GPU5 空闲时，UUID 锁卡，OMP≤4，先 smoke 后全量）。
3. 根据诊断结果判断：
   - 若 history/prior 分支没被检测使用 → 修 StageB readout/gate；
   - 若被使用且 `hist_h` 弱是瓶颈 → 修历史状态监督/泛化，先 500-iter，再决定正式；
   - 若 prior 仍弱且被消费 → 做 prior-posterior 耦合/直接 prior 监督；否则不动。
4. H2/H3 rollout 仅作为可选诊断；不要单独为它跑 3ep。
5. P2 的 enter/exit/high-speed forecast 只在确认下游消费后处理；H1 precision 优先考虑阈值/后校准，不要重训全模型。
6. 每个正式新 run：主仓 commit → clean snapshot → `SNAPSHOT_BASE`/freshness → systemd user unit → 验收首个有限 iter；结果归档 `docs/training_runs_full.md` 与 `docs/todo.md`。

## 6. 关键命令/路径速查

- 主仓：`/home/lurui/workspace/R4Det`
- 证据目录：`/data/lurui/work_dirs/stageA_v5d_AB_split_balance8_acceptance_20261223/`
- balance8 ckpt：`/data/lurui/work_dirs/predpretrain_stageA_v5d_AB_split_balance8_seed0_gpu5_20261223/epoch_3.pth`
- balance8 快照：`/data/lurui/source/r4det_stageA_v5d_20261222`
- StageB v6 当前快照（以实际 unit 为准）：`/data/lurui/source/r4det_stageB_v6_20261223`
- GPU5 UUID：`GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745`
- 运行 unit 状态：`systemctl --user status <unit> --no-pager`
- 快照新鲜度：`tools/require_snapshot_fresh.sh <snapshot>`
- GPU 诊断默认：`CUDA_VISIBLE_DEVICES=<UUID> OMP_NUM_THREADS=4`，先 smoke 再全量。

## 7. 本次会话中没有做的事（避免误解）
- 没有启动新的 balance8 StageA 3ep。
- 没有提交 rollout 代码/配置。
- 没有验证 StageB 是否消费 history/prior；这是新会话最优先要补的证据。
- 没有改 GPU6/GPU7 正在跑的实验。
