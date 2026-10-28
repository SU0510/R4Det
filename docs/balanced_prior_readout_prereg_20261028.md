# BalancedPredictive-v1 + PPR 12e 机制预注册（2026-10-28）

> 本文件在 balance-v1 + PPR run 启动前冻结。上游：
> `docs/predictive_prior_readout_prereg_20261027.md`、
> `docs/training_runs_full.md` §116/§135/§169。

## 1. 问题与假设

当前 PPR 只替换检测读出：

\[
F_t^{det}=F_t+0.05\cdot \frac{g([h_t,\mu_{p,t}])}
{\mathrm{RMS}(g([h_t,\mu_{p,t}]))}.
\]

但它保持主线的单一 Gaussian `KL(q||p)`、逐元素 `free_nats=1.0` 和短
BPTT。历史 `BalancedPredictiveRSSMFusion v1` 已实现 Dreamer 式 KL
balancing、per-cell free-bits 和 next-frame prediction；该 bundle 没有与
PPR 读出组合过。

本轮假设：

> 若 PPR 的 prior readout 没有发挥作用是因为 prior 的训练信号不足，那么把
> 已冻结的 balance-v1 训练 bundle 与 PPR 读出组合，应改善 prior 的
> next-frame 预测，并至少不破坏检测主任务。

该假设是可证伪的；若 prior 仍不胜 persistence，则不能把失败归因于读出接线，
并为“prior 缺少可识别未来信息”提供更强证据。

## 2. 唯一实验臂与边界

新类：

`me_rssm/balanced_prior_readout_rssm.py`

`BalancedPredictivePriorReadoutRSSMFusion`

保留 PPR 读出：

```text
raw = Conv3x3(Conv1x1([h_t, mu_p]))
residual = 0.05 * raw / per-sample-RMS(raw)
output = feat + residual
```

同时启用冻结的 `BalancedPredictiveRSSMFusion v1` 训练配方：

```text
L_dyn = KL(sg(q) || p), beta_dyn = 1.0
L_rep = KL(q || sg(p)), beta_rep = 0.1
per-cell free-bits = 1.0 nat/cell
next-frame prediction: g(h_t, mu_p) -> e_{t+1}
pred_weight = 1.0
```

相对当前 PPR，这是 **KL balancing + per-cell free-bits + future prediction**
的三项 bundle，不是单变量 KL 消融。任何收益或退化都不能单独归因给
KL balancing。

不加入 observation dropping、JEPA、EMA target、额外 reconstruction
目标或新的检测头。多模态编码器、融合、检测头和现有辅助检测损失不变。

## 3. 为什么先做 12e

- 当前 PPR 已完成 12e screen，balance-v1 的历史实现可直接复用；
- 先确认该组合的机制和 AP guard，再决定是否值得进入三卡 matched 24e；
- 12e 单卡结果不与三卡 24e 主表横向排名。

## 4. 运行协议

- GPU4 单卡，seed 0，deterministic，anomaly off；
- bs2 × GA2（有效 batch 4），`data.workers_per_gpu=1`；
- 12e cosine，KL ramp ep0–5，checkpoint every epoch；
- work_dir：`/data/lurui/work_dirs/balanced_prior_readout_12e_screen_seed0_20261028`；
- config：`configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout.py`；
- 启动链：等待 PPR 12e 正常完成并且 GPU4 空闲 → 完成 PPR ep8/ep12
  冻结预测探针与尺度归因 → 100-iter smoke/S0 → 启动本 run。

## 5. 预登记门

### S0：接线与健康门

- 新类 CPU 单测全过；
- 100-iter smoke clean exit、runtime receipt `anomaly off`；
- loss / grad_norm / balanced KL / prediction / PPR readout stats 全为有限值；
- `stat_prior_readout_residual_rms ≈ 0.05`，`raw_rms > 1e-8`，
  `floor_frac < 0.5`，后半段 `stat_pred_loss > 0`。

### M1：机制门

在 ep8（主判）和 ep12（复核）运行冻结预注册探针：

```text
next_frame/frame2
ratio = RMSE(prior) / RMSE(posterior_now)
win   = P(prior closer than posterior_now)
```

同时运行 `probe_prior_scale_attribution.py`，检查 target variance、振幅和尺度
归因；不能只凭 `cal_r2` 或训练侧 `pred_loss` 判 PASS。

| 判据（ep8） | 裁决 |
|---|---|
| `ratio <= 1.00` 且 `win >= 0.55`，ep12 two-step 方向不反转 | **PASS** |
| `ratio <= 1.60` 或 `win >= 0.50`，但未满足 PASS | **PARTIAL** |
| 其它 | **FAIL** |

若 target variance 相对 N4 或 balance-v1 同协议参照出现 >2× 膨胀，主判改为
**UNRESOLVED**，先做尺度归因，禁止写 PASS。

### AP guard

- ep8/ep12 `Overall_3D_moderate` 必须有限；
- 全轮峰值必须 `>= 35.0`；
- 同时记录逐 epoch Overall、四类、BEV/3D moderate 与训练开销。

AP guard 不能单独授权 24e。只有 `M1 PASS + AP guard PASS + S0 clean` 才允许
另立匹配三卡 24e 预注册；若 FAIL，记录机制归因后停止扩展。

## 6. 解释边界

- 这是 bundle 实验；不能把它写成“KL balancing 单变量有效”。
- 当前 PPR 的 ep8 主判仍按原预注册执行；本 run 不替代原 PPR 裁决。
- 单卡 12e 的 AP 只用于本臂描述，不进入论文主表。
- 若 prior 仍低于 persistence，优先归因到 RSSM 可见的未来信息、动作/运动建模
  或 prior readout，而不是继续扫 `pred_weight`/`lambda` 网格。

## 7. Provenance

启动前由队列写入并校验文件 SHA256；运行开始后不修改以下实现与配置：

- `me_rssm/balanced_prior_readout_rssm.py` — `8934e9157317409d9295acb591d2ca4b95b52474f1fd2beff6d591930835ddfe`
- `configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout.py` — `dd3414ed5b738360533006bdd1728ae7744537cd34f45e708bf05482c9efac90`
- `me_rssm/sanity/balanced_prior_readout_smoke_100iter.py` — `bfe975f2dd22fbed8b90ee7e010ffd5f02c64d4fef2f9a04b4cade07b1c60e50`
- `me_rssm/sanity/test_balanced_prior_readout_rssm.py` — `16631a28f8d1a884f7fb81b6e51200cce75a88f6d7beb0b6b40fb1596a1879e9`
- 队列脚本 `me_rssm/sanity/queue_balanced_prior_readout_after_ppr.sh` — `d893d8577460582f13fccdb22b5d4761e13dc52339187fce4ff8599e18a70b3a`
- watchdog `me_rssm/sanity/watch_balanced_prior_readout_12e.sh` — `8856de2e259574f3a1f493f9e2905f90531e5c982b9deac60164e11377c22580`

冻结基点：`8a8d7fbb3c68df7db1adba4eabee8ba2f67cc2b9`。启动前若任一 hash 变化，
队列必须中止并要求重新预注册。

