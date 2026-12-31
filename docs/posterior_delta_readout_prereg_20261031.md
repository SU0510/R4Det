# Posterior-delta residual readout 12e 预注册（2026-10-31）

> 本文件在正式 12e screen 启动前冻结。上游证据：
> `docs/evidence/a4_oracle_future_ep18_seed0_20261031.json` 与
> `docs/training_runs_full.md` §182。

## 1. 问题与假设

A-4 的不可部署 oracle 探针显示：直接把当前 posterior 替换成未来 posterior
会灾难性失败，但固定小步长的 posterior 增量为当前检测提供了弱正信息：

```text
z_oracle(t) = z_t + 0.25 * (z_{t+1} - z_t)
paired Overall 3D moderate delta = +0.7605
```

本实验只回答一个机制问题：

> 只用当前帧可见的 `h_t` 与 prior mean 预测下一帧 posterior 增量，并把固定
> `alpha=0.25` 的预测增量送入检测读出，是否能保留 A-4 的一小部分信息，又
> 不要求部署时获取未来帧？

正式公式：

```text
delta_hat_t   = g([h_t, mu_p_t])
z_future_hat_t = z_t + 0.25 * delta_hat_t
output_t       = feat_t + output_proj(z_future_hat_t)
L_delta        = SmoothL1(delta_hat_t, sg(z_{t+1} - z_t))
```

## 2. 单变量边界

相对 matched mainline RSSM recipe，本臂只增加一个 forward-only posterior
delta predictor 及其检测读出消费路径：

- `BalancedPredictiveRSSMFusion` 的 KL 目标保持 `beta_dyn=1.0`、
  `beta_rep=0.1`、per-cell free-bits `1.0`；
- 父类绝对 `e_{t+1}` predictor 被显式关闭，`pred_weight=0`；
- 标准 `output_proj(z)` 读出保留，不做 PPR；
- `delta_alpha=0.25`、`delta_weight=1.0` 固定，不扫描；
- 不加 observation dropping、JEPA、EMA target、multi-step rollout、
  flow warp、foreground mask 或额外 reconstruction；
- N4、BPTT1、检测头、编码器、融合和检测损失不变。

no-grad history burn-in 只缓存 detached `(h_t, mu_p_t, z_t)`。到下一个
grad-enabled frame 时，从缓存状态重新跑 predictor，对当前 detached
`z_t-z_{t-1}` 计算 loss；因此 predictor 能获得梯度，且不把 backbone 的
历史图保留下来。序列边界和 invalid sample 都必须清空缓存。

## 3. 运行协议

- GPU4 单卡，seed 0，deterministic，anomaly off；
- bs2 × GA2（有效 batch 4），`data.workers_per_gpu=1`；
- 12e cosine，KL ramp ep0–5，checkpoint every epoch；
- config：
  `configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_posterior_delta_readout_20261031.py`；
- work_dir：`/data/lurui/work_dirs/posterior_delta_readout_12e_screen_seed0_20261031`；
- 启动前必须先有 clean 100-iter real-data smoke；smoke work_dir：
  `/data/lurui/work_dirs/posterior_delta_readout_smoke_100it_seed0_20261031`。

## 4. S0：接线与健康门

- CPU/定向单测全过；
- 100-iter smoke `status=completed`、`exit_code=0`、
  `detect_anomaly_effective=false`；
- total loss、grad norm、KL、reconstruction、delta loss 全为有限值；
- 后半段 `stat_delta_target_rms > 0`、`stat_delta_pred_loss > 0`、
  `stat_delta_pred_rms > 0`、`stat_delta_readout_z_shift_rms > 0`；
- predictor 末层 checkpoint tensor 非零，证明不是只被初始化而未更新；
- 单卡 GPU 峰值低于 24 GiB；否则先做内存修复，不得带病长跑。

## 5. M1：ep8 主判、ep12 复核

在 ep8 和 ep12 运行只读 delta probe，逆序重放 val，按 `image_idx` 连续
条件缓存下一帧 posterior。每个可配对样本记录：

```text
target_delta = z_{t+1} - z_t
pred_delta   = g([h_t, mu_p_t])
ratio        = RMSE(pred_delta - target_delta) / RMSE(target_delta)
cosine       = cosine(pred_delta, target_delta)
future_win   = P(predicted blend closer to oracle blend than persistence)
```

其中 `ratio=1` 是 persistence（预测增量为零）基准，`future_win=0.5`
是随机/无信息基准。

| ep8 判据 | 裁决 |
|---|---|
| `ratio <= 0.90` 且 `future_win >= 0.55` | **PASS**，允许 ep12 复核对方向 |
| `ratio <= 1.00` 或 `future_win >= 0.50`，但未满足 PASS | **PARTIAL** |
| 其它 | **FAIL** |

ep12 若 ratio 或 future_win 明显反转，仍判 FAIL；不能只报训练侧
`stat_delta_pred_loss` 下降。target RMS 相对 smoke 或 matched 参照出现
>2× 膨胀时先做尺度归因，不得直接写 PASS。

## 6. AP guard 与解释边界

- ep8/ep12 Overall 3D moderate 必须有限；全轮峰值必须 `>= 35.0`；
- 记录逐 epoch Overall、BEV/3D moderate、四类、训练开销和 checkpoint 可用性；
- 单卡 12e AP 只作同协议 screen 自比，不与三卡 24e 主表横向排名；
- **M1 PASS + AP guard PASS + S0 clean** 只授权后续另立的机制验证，不自动授权 24e；
- 若 M1 PASS 但 AP 没有上升，按预登记转 next-frame foreground mask；
- 若 M1 FAIL，立即关闭全局 posterior-delta predictor 线，不再扫 `delta_weight`、
  `delta_alpha`、`pred_weight` 或改成绝对 future feature prediction。

## 7. Provenance

启动前冻结以下 SHA256；训练开始后这些文件不再修改：

- `me_rssm/posterior_delta_readout_rssm.py` —
  `92f55887e97f4ca7ce020103c4760a22070c5db4d470c98a7adefdd2ac268a46`
- `configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_posterior_delta_readout_20261031.py` —
  `518594c5b7767e7404dd6221b9aeccc21f2d541637c8d505f80eb2e4f4954110`
- `me_rssm/sanity/posterior_delta_readout_smoke_100iter.py` —
  `7541c0711fb1a06abde2e0bf6d80ed2f3b0340623356c63a844b2bddc97e27ad`
- `me_rssm/sanity/test_posterior_delta_readout_rssm.py` —
  `011320942a9c2734b7178fcd40309dd4147a5fef0d1cddf186d0298c10192f83`
- `me_rssm/sanity/probe_oracle_future.py` —
  `de22d19600f448268702fb335f131f6776db1e9a5101d2f0a62764f46437981e`
- `tests/test_probe_oracle_future.py` —
  `a2664e77c91492d9dac6d1211c471205c8c79a9f685f6dc1b4f451c70396d59e`
- `me_rssm/sanity/watch_posterior_delta_readout_12e_20261031.sh` —
  `eaa9c5803b5f5360ba0cd4f26a9e8f5800e580dcae26bddf055cccebe5f4a799`

冻结基点：仓库 HEAD `11430ced6464379e4b47bedba4f1101c075d5cc6`。
