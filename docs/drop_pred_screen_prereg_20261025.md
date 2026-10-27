# Drop-Pred 12e 机制筛查预注册（2026-10-25，GPU4）

## 问题与假设

§107 探针已量化：现役 RSSM 的 prior 不是预测器——next_frame 轴 prior
`calibrated_specific_r2 = 0.4917` 输给平凡 persistence（`posterior_now = 0.5553`，
win 0.44），arm P（辅助预测监督）判负（§107.8），BalancedPredictive v1/v2
（§116/§135）与 MCI-Pred（§136）均未穿机制门。共同根因：训练中从不出现
"无观测也要出 latent/出框"的时刻，prior 从不 load-bearing。

**本轮假设（H1）**：当训练同时具备 (a) 逐 (sample, frame) 概率 0.25 的观测丢弃
（dropped 帧走 prior、检测/重建损失照常施加）、(b) KL 平衡（dyn 1.0 / rep 0.1，
stop-grad）+ 逐元素 free bits 0.5 nat（激活 prior←posterior 蒸馏通道）、
(c) innovation 目标的下一帧预测（`g(h_t, mu_p) → e_{t+1} − sg(e_t)`，去 ~82%
公共模）时，prior 在 §107 next_frame 轴上的 calibrated_specific_r2 将超过
posterior_now（persistence）。

三项为 **bundle**，本轮只回答"该联合配方能否激活 prior 的真实预测"，不能把
效果归因到单项；拆消融（drop-only / +innovation / +balancedKL）须另行预注册。

## 冻结的 provenance

- 源码基点：commit `592170116596534f274e2341b4d520d65321672c`（本地 worktree），
  新增/修改文件：
  - `me_rssm/drop_pred_rssm.py`（新类，唯一 runtime 新代码）
    SHA256 `e92fe3f5deba88f720691128db6ff76390e895cbdfc8a7f96c14c5546f390a12`
  - `me_rssm/__init__.py`（+1 行注册）
    SHA256 `2794c8e9afcbbb8270b30944861e9cce45ef1f9dddfef1a4cdc05157f0aac318`
  - `mmdet3d/` 树**零改动**（R4Det.py / rssm_fusion.py 未触碰）
- config：`configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_drop_pred.py`
  SHA256 `badc2aa2aeb7799b3cdaa5186298b07f76108c8f1d9e23e85c769eb1c47fae63`
- 单元测试：`me_rssm/sanity/test_drop_pred_rssm.py`
  SHA256 `c4d7bbddd9e8e4cd189735c9cd41df0c08938b9e0dbcd3ccdfeace758c1c4ccc`
  （12 passed，2026-10-25）
- 共享输入：`checkpoints/pretrained_tj4d.pth` SHA256
  `5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b`
- 两条硬门：runtime 入口 anomaly off（单卡 `tools/train_vod_runtime.py
  --detect-anomaly off`，receipt 确认）+ numba-jit eval（`TJ4D-eval.py`
  SHA256 前缀 `af4079a3beeec967`，已核；启动日志含
  `USING EVAL TOOLS OF TJ4D DATASET`）。

## 协议

- GPU4 单进程（`CUDA_VISIBLE_DEVICES=4`），bs2 + GA2（有效 batch 4）；
  seed 0，deterministic；12 epoch，cosine（lr 1.5e-4 AdamW，峰沿 12e 退火）；
  **无 KLScaleSchedulerHook**（kl_scale 恒 1.0，§107.9 相位诊断）；
  `obs_drop_prob=0.25`、`beta_dyn=1.0 / beta_rep=0.1`、`free_nats=0.5`（逐元素）、
  `pred_weight=1.0`；`rssm_bptt_steps=1`；val 每轮 2040 帧；checkpoint 每轮；
  `data.workers_per_gpu=1`（§116 重启教训）。
- work_dir：`/data/lurui/work_dirs/drop_pred_12e_screen_seed0_20261025`
- watchdog：仿 `watch_balanced_pred_12e.sh`（只管本 work_dir/GPU4，≤8 次重启，
  `--resume-from` 最新 epoch）。
- AP 口径：单卡 12e 的 BN/有效 batch 与三卡 24e 主线不同，**AP 不与三卡
  mainline 窗口均值/峰值横比**（§116 口径）；逐 epoch Overall+四类曲线照记。

## 预登记门（看任何结果前冻结）

### 机制门（PRIMARY 判据，§107 探针）

探针命令（每个固定 ckpt 一次，参数对齐 §107：128 序列、64/64 互斥校准）：

```bash
CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/probe_prior_prediction.py \
  --config configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_drop_pred.py \
  --checkpoint /data/lurui/work_dirs/drop_pred_12e_screen_seed0_20261025/epoch_N.pth \
  --num-samples 128 --calibration-count 64 \
  --out docs/evidence/drop_pred_prior_prediction_epN.json
```

固定探针点：**ep4、ep8、ep12**（ep8 为主判点，对齐 §107.9/§135 惯例）。
**§135 教训：planned probe 缺失 ⇒ 判 UNRESOLVED，禁止以训练损失代替探针。**

| 判据（next_frame 轴 frame 2，全部满足） | 裁决 |
|---|---|
| prior `cal_r2` > `posterior_now` `cal_r2` + 0.02 **且** 逐元素 win > 0.55，two_step 方向一致不反转 | **PASS**：授权拆消融预注册（drop-only 等）、补 seed、并设计三卡 24e matched（另立预注册） |
| prior 抬升但未过线（gap 缩小 ≥50% 或 win ≥0.5） | **PARTIAL**：先归因（见下），可预注册一次修改（改单项，不扫网格） |
| gap 未缩小或反扩大 | **FAIL**：按机制归因记录，不扫超参 |

机制归因必查项（PARTIAL/FAIL 时）：`stat_clamped_ratio` 是否仍 >80%
（floor 没激活 ⇒ 蒸馏通道仍死）；`stat_obs_drop_frac` 是否 ≈0.25；
`stat_pred_loss` 是否随 epoch 下降；prior/posterior std 是否坍缩。

### 训练健康门（每 epoch 抽查）

- `stat_obs_drop_frac` ∈ [0.20, 0.30]；
- loss / grad_norm 无发散（grad_clip 35 兜底）；81 项 val AP 有限。

### 保护性判读

- 机制门未过不得写"学会预测"；AP 变化不参与本 screen 裁决；
- 单 seed、单卡结论不进论文主表；
- 若 12e 内 `kl_raw` 分布整体 < 0.5（clamped_ratio 反升），FAIL 的归因须引用
  该 stat，且下一次修改只允许动 free_nats 单项。

## 风险与边界（先记，防事后合理化）

- 早期 prior 弱 ⇒ dropped 帧检测损失噪声大：以 grad_clip 与 12e 曲线监督，
  不中途调 p；若 ep1-2 出现发散（loss NaN / grad_norm 连续 >100）则受控停止
  并记录，属于配方失败而非数据问题。
- BN running stats 在 dropped 路径上照常更新（已知、接受）。
- 本 screen 与 GPU5/6/7 的 N4 B1/B2 链完全独立；watchdog 只管本 work_dir。

## 执行记录（post-hoc，不改上面的门）

### 2026-10-26 探针 ep4 / ep8

- ep8（主判点）09:42 UTC、ep4 09:52 UTC，各 52 s；参数与冻结命令一致（128/64、
  spatial-stride 8）。**设备偏离留痕**：GPU4 被本训练占 23.7 GB，改在 GPU5 跑
  （§107 先例允许 3–7 的只读诊断，须留痕）。产物：
  `docs/evidence/drop_pred_prior_prediction_ep4.json`、`..._ep8.json`。
- next_frame frame2：ep4 prior cal_r2 0.8124 / rival 0.9519（gap_cal −0.1395，win 0.312）；
  ep8 0.8424 / 0.9527（gap_cal −0.1103，win 0.337）。
- **裁决：FAIL**（对 §107 冻结参考 gap_cal −0.0636、win 0.439：gap 扩大、win 下降）。
- 新增两条冻结时未预见的读法（不改门，仅记录，供下次预注册修正）：
  1. **参考漂移**：同家族 N4 baseline 的 next_frame gap 在 ep8 是 −0.2049、到 ep16 是
     −0.0636（4.8× 漂移），"gap 缩小 ≥50%" 对固定 ep16 参考不可识别。
  2. **分母膨胀**：DP-0 的 target 方差在 ep8 为 0.1388（N4 ep8 = 0.0288，4.8×），
     cal_r2 的普遍抬升来自潜变量均值振幅膨胀；尺度不变的 RMSE(prior)/RMSE(rival)
     从 1.62 退到 2.13。下次预注册的主读数须改为尺度不变量。

### 2026-10-26 epoch 匹配对照（post-hoc 诊断，非本预注册的门）

- `docs/evidence/n4_baseline_control_prior_prediction_ep8_20261026.json`（N4 bptt0
  matched24e ep8，同 N=4 / seed 0 / 三卡 24e）与
  `docs/evidence/n3_matched_control_prior_prediction_ep8_20261026.json`（N3 ep8，二阶参照；
  two_step 主判帧为 cold frame，读数不可用）。细节与表见 `training_runs_full.md` §160.8。

### 待补

- ep12 探针（本 run 跑完后）→ 最终判决写入 `prediction_line_plan_20261025.md` §12 D1 行。
