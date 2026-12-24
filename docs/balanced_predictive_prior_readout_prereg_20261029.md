# KL-balanced PPR + next-frame predictor 12e 预注册（2026-10-29）

> 本文件在 predictive arm 启动前冻结。上游：
> `docs/balanced_prior_readout_prereg_20261028.md`、
> `docs/predictive_prior_readout_prereg_20261027.md`。

## 1. 问题与假设

当前 GPU4 臂已经保留 PPR 读出、`beta_dyn=1.0`、`beta_rep=0.1` 和
per-cell free-bits，但明确没有 future prediction。它回答：

> 只改 KL 训练口径，prior 是否能变成有用的当前状态读出？

本臂在完全相同的基础上只增加：

```text
e_hat_{t+1} = g([h_t, mu_p])
L_pred = smooth_l1(e_hat_{t+1}, sg(e_{t+1}))
pred_weight = 1.0
```

假设：

> 如果 KL-only 臂仍未让 prior 获得足够的未来信息，显式 next-frame
> prediction 可以提供一个更直接的未来监督，从而改善 prior 的 predictive
> readout，并至少不破坏检测主任务。

## 2. 单变量边界

相对当前 KL-balanced PPR，本臂**只增加 next-frame predictor**：

- PPR readout 不变；
- `beta_dyn=1.0`、`beta_rep=0.1` 不变；
- per-cell free-bits=1.0 不变；
- N4/BPTT1、检测头、编码器、融合和辅助检测损失不变；
- prediction loss 不受 `kl_scale` ramp 门控，从 step 1 起生效，与冻结的
  BalancedPredictive v1 行为一致。

不加 observation dropping、JEPA、EMA target 或额外 reconstruction 目标。

## 3. 运行协议

- GPU4 单卡，seed 0，deterministic，anomaly off；
- bs2 × GA2（有效 batch 4），`data.workers_per_gpu=1`；
- 12e cosine，KL ramp ep0–5，checkpoint every epoch；
- work_dir：`/data/lurui/work_dirs/balanced_predictive_prior_readout_12e_screen_seed0_20261029`；
- config：`configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout_nextpred.py`；
- 启动链：等待当前 KL-only 12e 正常完成并释放 GPU4 → 补当前臂 ep8/ep12
  prior-prediction 探针和尺度归因 → 100-iter smoke/S0 → 启动本臂。

## 4. 预登记门

### S0：接线与健康门

- predictor CPU 单测全过；
- 100-iter smoke clean exit、runtime receipt `anomaly off`；
- loss / grad_norm / balanced KL / prediction / PPR readout stats 全为有限值；
- `stat_prior_readout_residual_rms ≈ 0.05`，`raw_rms > 1e-8`，
  `floor_frac < 0.5`，后半段 `stat_pred_loss > 0`；
- predictor 参数收到有限、非零梯度。

### M1：机制门

在 ep8（主判）和 ep12（复核）运行冻结探针：

```text
next_frame/frame2
ratio = RMSE(prior) / RMSE(posterior_now)
win   = P(prior closer than posterior_now)
```

同时运行 `probe_prior_scale_attribution.py`，检查 target variance 和尺度
归因；不能只凭训练侧 prediction loss 判 PASS。

| 判据（ep8） | 裁决 |
|---|---|
| `ratio <= 1.00` 且 `win >= 0.55`，ep12 two-step 方向不反转 | **PASS** |
| `ratio <= 1.60` 或 `win >= 0.50`，但未满足 PASS | **PARTIAL** |
| 其它 | **FAIL** |

若 target variance 相对 N4 或 KL-only 同协议参照出现 >2× 膨胀，主判改为
**UNRESOLVED**，先做尺度归因，禁止写 PASS。

### AP guard

- ep8/ep12 `Overall_3D_moderate` 必须有限；
- 全轮峰值必须 `>= 35.0`；
- 记录逐 epoch Overall、四类、BEV/3D moderate 与训练开销。

AP guard 不能单独授权 24e。只有 `M1 PASS + AP guard PASS + S0 clean` 才允许
另立匹配三卡 24e 预注册。

## 5. 解释边界

- 相对当前 KL-only 臂，本臂是单变量增加 predictor；若需要拆分 predictor
  与 KL 的交互，必须另立消融。
- 单卡 12e AP 不与三卡 24e 主表横向排名。
- 当前 KL-only 臂的 ep8/ep12 探针必须先完成，不能把两条臂的机制结果混在
  一起裁决。
- 若 predictor 仍无法让 prior 超过 persistence，不能通过扫 `pred_weight`
  网格来掩盖机制失败。

## 6. Provenance

启动前冻结并校验以下文件 SHA256；运行开始后不再修改：

- `me_rssm/balanced_predictive_prior_readout_rssm.py` — `a617fd954e2b6e24791f59b5a7c219f91d4f862e0257fc392aaec6535121879a`
- `configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout_nextpred.py` — `17687a846423f77b4a99aa8bc0102da1050725530e6783ea218e239e878eaf0d`
- `me_rssm/sanity/balanced_predictive_prior_readout_smoke_100iter.py` — `ac6b4128fdaf562b4b9bf3f9455a54427eb2416fc9804eabb47c5136223c2fb3`
- `me_rssm/sanity/test_balanced_predictive_prior_readout_rssm.py` — `4fd98162a2fad2c34253ed3f599f26383c80c2d5abf7382a2fca05f75c5b8f87`
- `me_rssm/sanity/queue_balanced_predictive_prior_readout_after_kl.sh` — `85c66994aa1bafc3885aede2cd936984e520333b2680cf96b3dd212650f07e05`
- `me_rssm/sanity/watch_balanced_predictive_prior_readout_12e.sh` — `79a58fc3cc2c91c166dc2be13b1829b5114e193670f88a36e99c516312703395`

冻结基点：仓库 HEAD `4035bd4`。启动前若任一 hash 变化，队列必须中止并要求重新预注册。

