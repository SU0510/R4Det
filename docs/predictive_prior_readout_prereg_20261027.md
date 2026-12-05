# Predictive Prior Readout 12e 机制预注册（2026-10-27）

> 本文件在看 PPR 结果前冻结。上游：`docs/prediction_line_plan_20261025.md`、
> `docs/missing_obs_prereg_20261026.md`、`docs/training_runs_full.md` §107/§160。
> 用户已批准在 GPU4 当前 MO-1 结束后继续；本轮先做 12e 单卡 screen，不直接开 24e。

## 1. 问题与假设

现有 MotionAligned RSSM 的检测路径是：

\[
F_t^{det}=F_t+\operatorname{output\_proj}(z_t).
\]

确定性和常规推理下 \(z_t=\mu_{q,t}\)，即检测残差主要来自看过当前观测的 posterior；
prior mean \(\mu_{p,t}\) 主要靠 KL 间接训练。历史探针反复显示 prior 不足以稳定胜过
persistence。PPR 检验的不是“再加一个预测损失”，而是：

> **把 deterministic prior mean 直接放进检测残差后，检测主任务能否把 prior 变成
> 有用的当前状态读出，同时保持 posterior 的 KL/重建/状态更新作用不变？**

## 2. 唯一结构改动

\[
r_t^{raw}=\operatorname{Conv3x3}_{256\to256}
\left(\operatorname{Conv1x1}_{512\to256}([h_t,\mu_{p,t}])\right)
\]

\[
r_t=0.05\cdot r_t^{raw} / \operatorname{RMS}_{CHW}(r_t^{raw})
\]

\[
F_t^{det}=F_t+r_t
\]

- RMS 按 sample 在全部 channel/spatial 元素上计算，并设正数 floor `1e-6`；因此每个
  sample 的检测残差 RMS 被固定为 `0.05`，读出层不能靠放大权重增加残差尺度。
- 先 1×1 压到 256，再 3×3 细化，避免直接对 512 通道做 3×3。
- 不采样 prior；检测只使用确定性 \(\mu_{p,t}\)。
- posterior \(\mu_{q,t}\) 继续用于 KL、decoder reconstruction、`z_state` 和时序递推。
- 不加入 observation drop、JEPA 目标、innovation/future prediction loss。
- KL、free-bits、reconstruction、BPTT 保持主线配方：`kl_scale=1.0`、
  `free_nats=1.0`、`rssm_bptt_steps=1`。24e 的 KL ramp 按时间轴比例缩短为 ep0–5。

实现：`me_rssm/prior_readout_rssm.py`。config：
`configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_prior_readout.py`。
仅替换 `temporal_fusion` 的读出结构；原多模态编码、融合、检测头和损失不变。

只记录、不改损失的诊断：`stat_prior_readout_raw_rms`、
`stat_prior_readout_residual_rms`、`stat_prior_readout_feature_rms`、
`stat_prior_readout_ratio`、`stat_prior_readout_floor_frac`。

## 3. 为什么不直接做 24e

这是高风险读出重接线：历史 `shuffle_z` 干预约损失 13.7 AP，且当前 RSSM 残差存在很强的
sample-independent common mode。若 12e 内出现 prior 退化、检测崩塌或梯度异常，直接烧
三卡 24e 只会放大成本。12e screen 只回答“是否值得进入 matched 24e”，不把单卡 AP 当论文
主表，也不与三卡 24e 主线横向排名。

## 4. 冻结协议与 provenance

- 单卡 GPU4，seed 0，deterministic；bs2 × GA2（有效 batch 4）；
  `data.workers_per_gpu=1`；12e cosine；checkpoint 每 epoch。
- work_dir：`/data/lurui/work_dirs/prior_readout_12e_screen_seed0_20261027`。
- 启动链：等 MO-1 `epoch_12.pth` 落盘且训练进程退出 → MO-1 ep4/ep8/ep12 只读探针
  → PPR 100-iter smoke（S0）→ 健康门 → 起 PPR watchdog。
- 探针固定参数：128 序列、64-64 互斥校准、`spatial-stride 8`；与 §107/§160 一致。
- 硬门：runtime `--detect-anomaly off` receipt；loss/grad_norm 有限；81 项 val AP 有限。
- 源码/配置 SHA256 在启动前追加到本节；开始写 checkpoint 后不再修改这些文件。
- HEAD `c670fbd57fe29466405bef4a5eee3a7a971d4278`。
- `me_rssm/prior_readout_rssm.py` SHA256
  `e7e10c3d7d6639c4a06d242e714894400c189102971d0906df4d0391d2cf0d9d`。
- config SHA256
  `1e67a5e001843f965de2e7c97f2297f71e0d8f685b76b9005f90e25a2935a3a7`。
- unit test SHA256
  `fcfd04bea029bcb36b98246f504ebcbeef3652b1b06c33459d47bed9f3cfd4d0`
  （8 passed）。
- smoke config SHA256
  `aa0e537e5984db82ca64f8e176e00c5d0b6e6fbfe92596ed5eefba069c4d460d`。
- queue/watchdog SHA256
  `cf7fb976aaa0f6eb56ddf9443d05fd1670c7808df9fcc203361498900aa5e721` /
  `a5d23ebd07d1c27d0697521011842e3f5c54f62dec11f2f3ff2f6fc59421793f`。
- 共享输入 `checkpoints/pretrained_tj4d.pth` SHA256
  `5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b`。

## 5. 预登记门（看结果前冻结）

### S0：接线与健康门

1. `test_prior_readout_rssm.py` 全过；公式、deterministic `mu_p`、posterior 的 KL/重建/
   state 作用、prior/readout 非零有限梯度、eval、reset、非法参数均有 CPU 断言。
2. 100-iter smoke clean exit、anomaly off、loss/grad_norm 有限。
3. smoke 最后一次 train log 中五个 readout 统计均存在且有限；
   `residual_rms ≈ 0.05`，`raw_rms > 1e-8`，`floor_frac < 0.5`。
4. 训练期 target/readout 诊断若出现 NaN、连续异常 grad_norm 或检测损失爆炸，先停手归因。

### M1：机制门（ep8 主判，ep12 复核）

在 PPR ep4/ep8/ep12 跑 `me_rssm/sanity/probe_prior_prediction.py`，主轴固定为
`next_frame/frame2`，主读数固定为尺度不变量：

\[
ratio = RMSE(prior)/RMSE(posterior\_now),\qquad win = P(prior\ closer)。
\]

| 判据（ep8） | 裁决 |
|---|---|
| `ratio ≤ 1.00` 且 `win ≥ 0.55`，且 ep12 的 two-step 方向不反转 | **PASS**：允许设计 matched 24e |
| `ratio ≤ 1.60` 或 `win ≥ 0.50`，但未满足 PASS | **PARTIAL**：只允许一次单变量机制修改，不直接 24e |
| 其它 | **FAIL**：停止加复杂度，做机制归因 |

若 target 方差相对最近同协议对照出现 >2× 膨胀，主判改判 **UNRESOLVED**，禁止用
R²/ratio 的表面改善写 PASS；先做尺度归因。

### AP guard（不是单卡对三卡排名）

单卡 12e AP 只描述本 run，不与三卡 24e 主线横向比较。为防止结构已崩：

- ep8/ep12 `pts_bbox/KITTI/Overall_3D_moderate` 必须有限；
- 全轮峰值必须 `≥ 35.0`；
- 同时记录 fixed window ep8–12 五轮等权均值（本 run 的实际可用跨度）、全轮峰值、
  逐 epoch Overall+四类曲线和训练开销。

AP guard 通过不能单独授权 24e；**M1 PASS + AP guard + S0 干净**三者同时满足才进入下一次
“matched 24e”预注册。24e 必须另列三卡基线、同源码基点和同数据协议，不能直接拿本轮单卡数
作主表对照。

## 6. 风险与预期

- 检测输出被固定 RMS 的 prior readout 控制一部分，早期可能压制当前观测特征；若 AP guard
  失败，优先检查 `feature_rms/ratio` 与逐类 AP，不扫 `residual_scale` 网格。
- prior 可能只学会当前帧静态状态，仍不胜 persistence；这是有价值的负结果，应定位是
  readout 可学习性、prior 动力学还是 KL 约束的问题。
- 若 S0/M1/AP 任一失败，不启动 24e，不把“训练 loss 下降”当机制证据。
