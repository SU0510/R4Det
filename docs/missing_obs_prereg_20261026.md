# Missing-Obs 12e 机制筛查预注册（2026-10-26）

> 本文件在看任何结果前冻结。上游：`docs/drop_pred_screen_prereg_20261025.md`（DP-0，
> FAIL）与 `docs/training_runs_full.md` §160（根因诊断）。

## 问题：DP-0 的 drop 落错了地方

DP-0 在 p=0.25 的 (sample, frame) 上把 **latent** 换成 prior，检测损失照常施加。ep4/ep8
预注册探针判 FAIL，且诊断把原因定位到结构而不是超参：

- 融合输出是 `output = feat + output_proj(z)`，**`feat`（当前帧融合 BEV）在丢弃时完整
  保留**（`mmdet3d/models/fusion_layers/rssm_fusion.py:493-494`）。所以"丢观测"实际只
  换掉了 RSSM 的修正项，当前帧雷达+图像仍然在喂检测头。
- 模型于是选了更便宜的应对：**把修正项做小/做平**。读数：`kl_raw` 0.389→0.218（跌到
  free-bits floor 以下）、`prior_std` 0.239→0.194、`mu_diff_sq` 0.208→0.015、
  `clamped_ratio` 0.876→0.923。
- 同时潜变量静态成分膨胀：epoch 匹配对照下 target 方差 0.0288→0.1388（4.8×），帧间绝对
  变化不变。R² 全体抬升、persistence 近乎无敌（`training_runs_full.md` §160.8）。
- 结论：**压力没有落在 prior 上**。要检验这个根因，必须让"当前观测不能承载被丢样本"。

## 唯一变量（相对 DP-0）

| 维度 | DP-0 | 本轮 |
|---|---|---|
| dropped 样本的残差底座 | 当前帧 `feat` | **上一帧 `feat`（detach）** |
| 其余（p=0.25、balanced KL dyn 1.0/rep 0.1、free bits 0.5、innovation 预测、12e cosine、`custom_hooks=[]`、bs2×GA2 单卡、seed 0、deterministic） | — | 完全一致 |

语义：被丢样本的检测输入是 `output_proj(z_p) + prev_feat`。底座仍带静态场景（尺度不变），
残差必须携带帧间变化；底座 detach ⇒ 该样本人损失到输出的唯一可训练通路是 prior。
首帧（无上一帧）回退到当前 `feat` 并计数，不假装黑屏。

实现：`me_rssm/missing_obs_rssm.py`（子类，父类 `drop_pred_rssm.py` 分毫未动，hash 不变；
只覆盖 forward 的输出段与两个 reset 钩子）。config
`configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_missing_obs.py`
以 DP-0 config 为 base，只覆盖 `temporal_fusion.type` 与 `missing_base='prev'`。

**额外日志（只记录，不改权重、不改损失）**：`stat_blackout_frac`、
`stat_blackout_fallback_frac`、`stat_innov_target_rms`、`stat_innov_r2`（后者补上 DP-0
`stat_pred_loss` 无法换算成解释方差的观测缺口，§160.9）。

## 冻结的 provenance

- HEAD `4b0028d8b6721fab3ac85b28336abb3ca1190aa5`（本 arm 文件在预注册时尚未提交，
  故以文件 hash 冻结；运行期不得再改这些文件）
- `me_rssm/missing_obs_rssm.py` SHA256 `7928472182d58382…e3584f93`
- config SHA256 `d1bff482003e7089…4016bcb4`
- 父类 `me_rssm/drop_pred_rssm.py` SHA256 `e92fe3f5deba88f7…6f390a12`（= DP-0 那版）
- 单元测试 `me_rssm/sanity/test_missing_obs_rssm.py`（15 passed）：黑屏路由、无 prev 回退、
  `'off'` 模式与 DP-0 逐位等价、底座 detach、reset 生命周期、innovation 统计恒等式、
  接口契约。
- 共享输入 `checkpoints/pretrained_tj4d.pth` SHA256 `5e158ff5…54a09b`。
- 硬门：runtime 入口 `--detect-anomaly off`（receipt 确认）+ numba-jit eval
  （`TJ4D-eval.py` SHA256 `af4079a3…`）。

## 协议

- GPU4 单卡，12e（`eta ≈ 26 h`），work_dir
  `/data/lurui/work_dirs/missing_obs_12e_screen_seed0_20261026`。
- 启动链 `me_rssm/sanity/queue_missing_obs_after_dp0.sh`：等 DP-0 的 `epoch_12.pth` 落盘
  且进程退出 → 跑 DP-0 ep12 探针 → 100-iter smoke（S0）→ 健康门 → 起 watchdog。
  smoke 失败或 GPU4 未真正空闲则**不启动**，全部写日志。
- 探针点 **ep4、ep8、ep12**（ep8 主判点），参数固定 128 序列 / 64-64 互斥校准 /
  spatial-stride 8（同 §107）。

## 预登记门（看结果前冻结）

### 主判据：尺度不变量（next_frame frame2）

DP-0 的教训是 cal_r2 会被潜变量振幅膨胀伪造（§160.8），所以主读数改成误差比：

`ratio = RMSE(prior) / RMSE(posterior_now)`，配逐元素 `win`。

| 判据（全部满足） | 裁决 |
|---|---|
| `ratio ≤ 1.00` 且 `win ≥ 0.55`，two_step `ratio ≤ 1.05` 且方向不反转 | **PASS**：授权拆消融、补 seed、设计三卡 24e matched（另立预注册） |
| `ratio ≤ 1.60`（相对 DP-0 ep8 的 2.13 改善 ≥25%）或 `win ≥ 0.50` | **PARTIAL**：先机制归因，只允许一次单项修改 |
| 其它 | **FAIL**：按机制归因记录，不扫超参 |

参照读数（不参与裁决，仅供事后对照）：§107 主线 ep16 ratio 1.03 / win 0.439；
N4 baseline ep8 ratio 1.62 / win 0.396；DP-0 ep8 ratio 2.13 / win 0.337。

### 振幅护栏（不可比就判 UNRESOLVED）

若 ep8 的 target 方差 > 2× DP-0 ep8（0.1388）或 > 2× N4 baseline ep8（0.0288），
判 **UNRESOLVED**：latent 振幅已不可比，禁止写 PASS，必须先做尺度归因。

### 健康门（每 epoch 抽查）

- `stat_obs_drop_frac ∈ [0.20, 0.30]`；
- `stat_blackout_frac ∈ [0.14, 0.23]`（理论 0.1875 = 3/4 帧有上一帧 × 0.25）；
- `stat_blackout_fallback_frac ∈ [0.03, 0.09]`（理论 0.0625 = 1/4 帧无上一帧 × 0.25）；
- loss / grad_norm 有限（clip 35 兜底），81 项 val AP 有限；
- `stat_innov_target_rms` 非零（否则 innovation 头空转）。
- 任何一项长期越界 ⇒ 训练事实异常，先停手排查，不得进入判读。

### AP 口径

单卡 12e 与三卡 24e 主线协议不同，**AP 不与主线横比**（§116）；逐 epoch Overall+四类
曲线照记，仅描述本 run。单 seed 单卡结论不进论文主表；机制门未过不得写"学会预测"。

## 与冻结梯子的偏离（先记，防事后合理化）

DP-0 预注册的保护条款写的是"FAIL 且 `kl_raw < 0.5` ⇒ 下一次修改只允许动 `free_nats`
单项"。本轮**偏离**该梯子，理由已冻结在此：该条款的前提是"FAIL 由 floor 封死蒸馏通道
导致"，而 ep8 归因显示直接机制是**压力落点错误**（观测仍在、修正项可被缩小）；只动
free_nats 不会检验这个根因，等于在未验证的结构上做超参搜索（AGENTS.md 明令避免）。
`free_nats 0.25` 保留为后续单项卡：若本轮 PARTIAL/FAIL 且黑屏机制确认生效（blackout_frac
在带内），再动 floor。

## 风险与边界（先记）

- 被丢样本的球头输入分布与保留样本不同（底座陈旧一帧），BN 在混合分布上更新——已知、
  接受；若 ep1-2 出现发散（loss NaN / grad_norm 连续 >100）则受控停止并记录，属配方失败。
- 首帧无 prev base 的回退占 1/4 帧，已单独计数，不混入 blackout_frac。
- 若 smoke 的 `stat_innov_target_rms` 长期为 0，说明 innovation 项未接通，先修管道再谈判读。
- 本 arm 与 GPU5/6/7 上并行作业完全独立；queue / watchdog 只碰 GPU4 与本 work_dir。
