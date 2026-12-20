# 预注册：Inline Predictive RSSM（主线 KL + 活 predictor）× LACA 18e（2026-11-07）

> 本文档在启动前冻结。跑前不改动任何验收门。

## 1. 问题与假设

- **H1（机制）**：在 BPTT0 主线形态下，prior 的正确训练信号是「观测预测」而非
  「posterior 蒸馏」。将 predictor 以**当前帧内联**方式接入（`g(h_t, mu_p) → ê_t`，
  target `sg(e_t)`），prior 头与 transition 将首次收到有真实下游语义的梯度，
  §107 冻结探针 next_frame 轴应显著改善。
- **H2（负对照已存档）**：KL balancing + per-cell free-bits 在 18e 主线判负
  （−1.66，`docs/training_runs_full.md` §208）；cross-frame `_pred_buffer` 在
  BPTT0 下是死代码（§208.8，权重 18e 逐位零变化）。本 run 的 KL 直接退回主线
  原版，不重试 balancing。

## 2. 唯一变量边界（相对对照链）

| 变量 | klonly_laca_gc（在跑，GPU5/6/7） | 本 run |
|---|---|---|
| LACA（backward_projection，pv_logits+depth_prob，cross=3/self=2，可训练，gc 开） | 有 | **相同** |
| KL | balancing（dyn 1.0/rep 0.1）+ per-cell 1.0 nat/cell | **主线逐元素 free_nats=1.0，无 balancing** |
| predictor | 无（build_predictor=False） | **内联 g(h_t,mu_p)→ê_t，pred_weight=1.0** |
| 其余（N3/BPTT0/18e cosine/LR/batch/seed/init ckpt/KL hook ep0-8） | — | 相同 |

注：本 run 相对 klonly_laca_gc 是 **KL 与 predictor 两处同时变**；相对主线
mask_v2 是 **LACA + predictor 两处同时变**。归因声明：正/负结果均不能单独归因
LACA 或 predictor；拆分需要后续单变量臂（主线 KL + predictor 无 LACA，或 LACA +
主线 KL 无 predictor）。本 run 的定位是「修好后的完整候选」的第一次观测。

## 3. 实现与验证状态（2026-11-07，已完成）

- 新类 `InlinePredictiveRSSMFusion`（`mmdet3d/models/fusion_layers/rssm_fusion.py`
  L2440+，commit `38c6412`），继承 `MotionAlignedRSSMFusion`，覆写 forward：
  - KL 完全走父类主线 `kl_loss`（逐元素 free_nats）；
  - predictor 在当前帧 graph 内：`e_hat = g(cat(h_t, mu_p))`，
    `pred_loss = smooth_l1(e_hat, sg(e_t))`，`sample_valid` 掩码无效样本；
  - `latent_loss = kl*kl_scale + pred_weight*pred_loss`；无 buffer 状态。
- config：`configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_inline_pred_laca.py`
  （继承 klonly_laca_gc 全链）。
- **CPU 单测 7/7 通过**：① predictor 两层梯度非零；② pred 路径梯度到达
  prior_mu 与 transition；③ `kl_loss` 与主线逐位一致；④ eval 前向与主线
  **逐位一致**（predictor 完全惰性，部署路径零风险）；⑤ 主线 checkpoint
  加载仅缺 predictor 7 个键；⑥ sample_valid 掩码正常；⑦ 全无效 batch 有限。
  期间修复一处 shape bug（predictor 输出通道误写 in_channels，已改 latent_dim
  对齐 encoder 输出）。
- 完整模型经 config 链 build 成功（registry/meta_info 注入后）。

## 4. 启动前硬门（未完成项）

- [ ] **DDP 3 卡冒烟**（真实数据 ≥100 iter + 2-sample val）：显存峰值
      （预算：klonly_laca_gc 实测 21.1GB + predictor backward ~0.8GB ≈ 21.9GB，
      24GB 卡，余量 ~2GB；若 OOM 依次启用 predictor `torch.utils.checkpoint`
      → stride-2 下采样）；`loss_rssm_latent` 分解出非零 `stat_pred_loss`；
      无 NaN/DDP unused 报错；三 rank receipt `detect_anomaly_effective=false`。
- [ ] **冒烟梯度活跃实检**：冒烟 checkpoint 与 init 对比 predictor 权重
      非逐位变化（§208.8 规范）。
- [ ] GPU5/6/7 空闲（当前 klonly_laca_gc ep7+ 在跑）。

## 5. 运行验收门（跑前冻结）

1. **KL 稳态形态门**：`stat_kl_raw_mean` 维持 ~0.4–0.7 平台不趋零、
   `stat_clamped_ratio` ≥90%、`stat_posterior_std`/`stat_prior_std` 不饱和
   （≠1.0，对照 klonly_laca_gc 的 std 双饱和病）。
2. **梯度活跃门**：ep2 vs ep4 checkpoint predictor 权重必须非逐位变化。
3. **机制门（主判）**：ep8/ep12 §107 冻结探针 next_frame frame2
   `cal_gap > 0` 且 `win > 0.5`（prior 首次真正学会预测）。
4. **AP 保护门**：ep12 点 Overall 3D moderate ≥ 主线同期 −1.0
   （主线 mask_v2 ep12 = 44.5340，即 ≥43.53）；若击穿，STOP 并归因。
5. **pred 收敛形态**：`stat_pred_loss` 应单调下降；h_t→e_t 是 easier 目标，
   量级应快于 §116 的 0.001–0.01 带。

## 6. 统一口径

- 主窗口 ep12–16（n=5）区间均值 + 全轮峰值（+epoch）+ best saved，三者齐报；
- 对照：主线 mask_v2 18e（44.2573 / 45.0920@ep13）、klonly_laca_gc 18e（在跑，
  完成后取同口径）、§208 balv1 nolaca（42.5992 / 43.1052@ep9，负对照）；
- 单 seed 观测 run，不进正式 seed 统计。

## 7. 停止条件

- AP 保护门击穿（§5.4）→ STOP + 机制归因；
- 显存 OOM 超出 §4 组合拳可解范围 → STOP 重设计；
- std 饱和形态在主线 KL 下仍出现（说明是 LACA×RSSM 方差参数化冲突，
  与 KL 配方无关）→ 记录为独立机制发现，评估是否继续。

## 8. 补充：对「balance-v1 为何捆绑设计」复盘的核对与第三结构性风险（2026-11-07）

用户复盘了 balance-v1 三件套的设计动机（prior 缺学习信号 + free-bits 钳死 +
predictor 需要未来目标），与 §116/§135/§180 的记录一致。本节补两点核对结论与
一个此前未识别的结构性风险。

### 8.1 复核：§180（唯一 predictor 单变量臂）的 predictor 没有旁路 mu_p

对 `balanced_predictive_prior_readout_12e_screen_seed0_20261029` 的
`next_frame_predictor.0.conv.weight (128, 512, 3, 3)` 按输入块分解（0:256 = h_t，
256:512 = mu_p）：

| ep | ‖W_h_t‖ | ‖W_mu_p‖ | mu_p/h_t 比值 |
|---:|---:|---:|---:|
| 4 | 28.78 | 23.58 | 0.819 |
| 8 | 31.31 | 24.17 | 0.772 |
| 12 | 31.78 | 24.41 | 0.768 |

**predictor 两路输入都被实质使用**（mu_p 块范数是 h_t 块的 ~0.77，非旁路）。
这把 §180 的失败归因收窄为：`pred_loss→0.0033` 但探针 PRIOR_BELOW_PERSISTENCE
（win 0.31–0.36）不是「predictor 忽略 prior」，而是 **pred 目标（e_{t+1}）本身
可由 h_t+平滑先验拟合，prior 无需携带未来信息**——即监督目标的区分度不足，
而非接线失败。该结论支持本 run 换目标（e_t 当前帧、更难旁路）但仍留有风险
（见 8.2）。

### 8.2 第三结构性风险：deform-align 的当前帧泄漏通道（本 run 未修，已声明）

`_deform_align` 的 offset/mask 由 `cat([feat_cur, state])` 预测——**当前帧观测
直接参与决定 h_state/z_state 如何被扭曲**。因此本 run 的 h_t 严格说不是
「仅由历史决定」：alignment 这一步吃进了当前帧。predictor 的
`smooth_l1(g(h_t, mu_p), sg(e_t))` 目标因此存在一条泄漏通道：模型可以让
alignment 对齐到当前帧的显著结构上，predictor 部分恢复 e_t 而不需要 prior
学到动力学。

- **为何现在不修**：修 = alignment 输入改为 `cat([state, prev_feat])` 或 detach
  feat，会改变主线的 h 路径语义，使本 run 与主线失去可比性（第三个变量）。
- **为何风险可控**：§107 探针的 next_frame 轴以 persistence 为 rival，泄漏解
  （≈恢复当前帧）在该轴上不构成胜率；主判门（探针穿零）对泄漏解是保守的。
- **验收约束**：若本 run 探针 PASS 但 AP 门 FAIL，归因讨论必须显式考虑此通道；
  若两者都 PASS，需补一条 alignment-detach 消融臂才能写进论文（已在 §2 归因
  声明范围内）。

### 8.3 对复盘的采纳

用户复盘的结论「早期 balance-v1 的部分结论已被 BPTT0 梯度死亡和 free-bits
量纲污染，不能再直接用来评价 predictor」成立，且 §180（BPTT1、predictor 活、
无死梯度）的独立证据（8.1）把「predictor 无用」的适用范围进一步收窄为
「§180 目标形态下无用」。本 run（e_t 目标 + 主线 KL + LACA）是该假设的第三次
检验，前两次的污染源（死梯度、量纲）均已排除。
