# WM-1：严格因果 prior + PPR 12e 预注册（2026-11-01）

> 目标：把 WM-0 暴露的当前帧 deformable alignment 泄漏移除，保持 posterior / 检测
> 路径不变，只检验 prior 是否能从历史状态形成可预测的下一步状态。

## 1. 问题与单变量

现有 KL-balanced PPR 在 ConvGRU 前使用当前 `feat_t` 对历史 `h/z` 做 deformable
alignment，因此 `mu_p=prior(h_t)` 不是严格条件于历史的 prior。本臂只改变 transition
的输入因果边界：

```text
strict:
  h_t = ConvGRU(z_{t-1} [, a_{t-1}])
  mu_p = prior(h_t)
  q_t = posterior(h_t, encoder(feat_t))
  output = feat_t + PPR(h_t, mu_p)

leaky reference:
  h_t = ConvGRU(align(h_{t-1}, feat_t), align(z_{t-1}, feat_t))
```

- 当前帧 `feat_t` 只允许进入 posterior、reconstruction 和 KL target；
- transition 不读取 `feat_t`；alignment 参数被移除；
- PPR readout、balanced KL、`beta_dyn=1.0`、`beta_rep=0.1`、per-cell free-bits=1.0、
  N4、BPTT1、残差尺度、优化器、数据、12e cosine 与 KL ramp 均保持不变；
- 不加 next-frame predictor、JEPA、EMA、observation dropping 或 multi-step rollout。
- 该臂与历史 `balanced_prior_readout_12e_screen_seed0_20261028` 的单变量差异是
  “当前帧不再进入 transition/alignment”；历史 run 只作方向和 AP 参照，不冒充
  matched source control；若机制有正信号，再补同源码 matched leaky control。

## 2. 运行协议

- config：`configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_strict_prior_readout_20261101.py`；
- GPU4 单卡、seed0、deterministic、anomaly off、bs2 + GA2、workers=1；
- 12e cosine，KL ramp 继承 balanced-prior 配置，checkpoint every epoch；
- work_dir：`/data/lurui/work_dirs/wm1_strict_prior_readout_12e_seed0_20261101`；
- 先 100-iter real-data smoke；失败不得进入 12e。

## 3. S0：接线与健康门

- 定向单测：`h_t` 和 PPR prior residual 对两个不同 `feat` 完全相同；alignment
  模块不出现在 state dict；posterior reconstruction 可以不同；
- 100-iter smoke：runtime receipt completed/exit0，loss/grad/KL/recon/PPR stats 全 finite；
- 日志中不得出现 `stat_prior_readout_floor_frac=1`、全零 PPR residual 或 NaN；
- GPU4 峰值显存 < 24 GiB；否则先修内存。

## 4. M1：ep8 主判、ep12 复核

使用既有 `probe_prior_prediction.py`，128 sequences、64/64 calibration/evaluation、
spatial stride 8，主轴 h=1 next-frame，rival=`posterior_now`，same-frame 只作 sanity。

PASS：

- `r2_gap = r2_prior - r2_posterior_now > +0.02`；
- `win_rate_prior_vs_rival > 0.55`；
- h=2 不反转：`r2_gap(h=2) >= -0.02`。

PARTIAL：

- h=1 `r2_gap > 0` 或 win `>= 0.50`，但未达到 PASS；或 h=1 PASS 而 h=2 小幅负。

FAIL：h=1 仍 `PRIOR_BELOW_PERSISTENCE`，或 h=2 明显反转。

AP guard：ep8/ep12 `Overall_3D_moderate` finite，ep8 或 ep12 至少一个 ≥35.0；AP
只作 guard，不用 PPR AP 替代机制门。

### 4.1 M1-H：时序依赖与 state-transplant 门（ep12，无训练）

预测能力和“历史状态是否被检测路径使用”是两个正交问题。ep12 还必须用
`me_rssm/sanity/probe_history_necessity.py` 在固定全量 2040 帧 val、
`samples_per_gpu=4` 下跑以下臂：

- `reference`、`identity`；
- `current_only`（强干预参照）；
- `shuffle_history`（历史特征换成 batch 内其它有效样本）；
- `reverse_history`（历史内容不变，只反转顺序）；
- `transplant_h`、`transplant_z`、`transplant_hz`（当前帧 `F_t` 保持不变，只把
  当前 step 的 donor `h/z` 状态换成 batch 内其它有效历史；禁止 donor=自己）。

H0 接线门：

- `identity` 与 `reference` 的 prediction SHA 必须 bit-exact；
- 运行前后 model `state_sha` 不变，源码 SHA 不变；
- transplant 的非自身 donor 比例 ≥99%，null donor 行必须单独计数；
- 上述任一失败，M1-H 无效，不得解释 AP。

H1/H2 机制门（只看全 val AP，不拿 head-L2 阈值作准入；§104.37 已证明 head-L2
变化幅度会和 AP 方向脱钩）：

- H1 `ORDER_DEPENDENT`：`reverse_history` 或 `shuffle_history` 的
  `abs(ΔOverall_3D_moderate) >= 0.5`；
- H2 `STATE_DEPENDENT`：`transplant_h`、`transplant_z`、`transplant_hz` 中至少一个的
  `abs(ΔOverall_3D_moderate) >= 0.5`；
- 两个门都过为 `TEMPORAL_DEPENDENCE_PASS`，一个过为 `PARTIAL`，都不过为 `FAIL`；
- 同时报告 BEV/2D、逐类别、AP 变化符号和非自身 donor 比例；若 H1 为正增益，只能
  写 `dependent`，不能写 `history beneficial`。

`current_only` 只能作为“移除全部历史”的强参照，不能代替 H1/H2。最终 M1 组合口径：

- `M1_FULL_PASS`：prediction PASS + temporal dependence PASS + AP guard PASS；
- `M1_PRED_ONLY`：prediction PASS，但 temporal dependence PARTIAL/FAIL；
- `M1_DEPENDENCE_ONLY`：temporal dependence PASS，但 prediction FAIL/PARTIAL；
- `M1_FAIL`：两个机制门均失败。

固定运行命令（不得加 `--limit`）：

```bash
CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/probe_history_necessity.py \
  --config configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_strict_prior_readout_20261101.py \
  --checkpoint /data/lurui/work_dirs/wm1_strict_prior_readout_12e_seed0_20261101/epoch_12.pth \
  --out-dir /data/lurui/work_dirs/wm1_strict_prior_readout_12e_seed0_20261101/history_necessity_ep12_20261101 \
  --arms reference,identity,current_only,shuffle_history,reverse_history,transplant_h,transplant_z,transplant_hz \
  --samples-per-gpu 4 --workers 2
python me_rssm/sanity/summarize_wm1_history_probe.py \
  --report /data/lurui/work_dirs/wm1_strict_prior_readout_12e_seed0_20261101/history_necessity_ep12_20261101/report.json \
  --out /data/lurui/work_dirs/wm1_strict_prior_readout_12e_seed0_20261101/history_necessity_ep12_verdict_20261101.json
```

## 5. 对照口径

历史 leaky KL-balanced PPR：

- ep8 Overall 3D/BEV/2D：`38.9273/45.9293/45.5291`；
- ep12：`38.2876/44.7561/44.9301`；
- ep12 prior h=1 gap `−0.0784`，win `0.3635`；
- ep12 two-step gap `−0.1030`，win `0.4117`。

本臂结算必须同时报告：

- ep8/ep12 prior probe；
- ep12 全量 M1-H history/order/state-transplant 电池；
- PPR frame-drop k=0/1/2（复用 `eval_prior_frame_drop.py`，如果严格 prior 的 k=1 仍有
  当前 residual bypass，报告中必须注明这是 PPR residual 而非纯 prior feature）；
- AP 曲线、类别拆解、PPR residual RMS/ratio、训练 loss/grad；
- 固定全量 2040 帧 val，不使用随机抽样。

## 6. 停止与后续

- S0 失败：修复后重跑，不进入 12e；
- `M1_FAIL`：关闭 strict-transition 这条最小改动，不扫 predictor 权重；
- `M1_PRED_ONLY`：不能把 AP 或历史依赖误写成预测能力，不扩 24e；
- `M1_DEPENDENCE_ONLY`：说明 RSSM 被使用但没有形成可预测状态，不扩 future predictor；
- `M1_FULL_PASS`：才允许在 GPU4 规划 WM-2 compact state 或 WM-3 multi-step rollout；
- 任何结果都不能把 PPR readout 中保留的 `feat_t` 残差误写成严格 prior 输出；
  本臂的机制主判只认 prior-vs-persistence probe。

## 7. 产物

- config、model source SHA、smoke/训练日志、runtime receipt、逐 epoch ckpt；
- ep8/ep12 probe JSON、frame-drop report、AP 81 项 finite 检查；
- 正式结算更新 `docs/training_runs_full.md`、`docs/todo.md` 与 idea-bank 状态。
