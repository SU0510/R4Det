# PathC v5c vs PathC v5c + IGDR 全套终态诊断（2026-12-26，UTC+8）

> 范围：只读诊断；未触碰 GPU5/GPU7 训练，未修改模型代码。主指标 `pts_bbox/KITTI/Overall_3D_moderate`。
> 证据目录：`/data/lurui/work_dirs/stageB_diag_pathC_igdr_ep18_20261226/`
> 关键探针：`igdr_ep18_smoke.json`、`sgcb_pathC_ep18.json`、`sgcb_igdr_ep18.json`（均单 batch 只读，仅诊断，不作 AP 因果证明）。

## 1. 运行事实与可比性

| 项 | PathC v5c | PathC v5c + IGDR |
|---|---|---|
| workdir | `stageB_pathC_v5c_seed0_gpu7_20261220` | `stageB_pathC_v5c_igdr_seed0_gpu6_20261222` |
| 物理卡 | GPU7 `a29849fe…` | GPU6 `31dee648…` |
| snapshot base | `05a2019c…` | `615be8ba…` + allow-stale `a54a636/f186b88/b3af3bc/a2c1a5e/55960dfd` |
| receipts | 1 completed | 1 completed, 7 failed (6 OOM + 1 CUBLAS), 5 stale running |
| log segments | 1 | 13（2394 train log rows / 2052 unique keys / 342 冗余行） |
| train/val rows | 2052 / 18（唯一） | 2394 / 18（val 唯一；ep1–7 来自不同重启段） |
| 中位 time | 2.455 s/iter | 2.534 s/iter（最终段 2.522） |
| 中位 memory | 22265 MiB | 20981 MiB（最终段 checkpointing 生效） |
| allocator/env | `garbage_collection_threshold:0.6` | 最终 unit 无 allocator/RSSM_EMPTY_CACHE；历史段配置多次变化 |

- 重复训练键按 epoch：ep1 71、ep2 43、ep5 16、ep6 2、ep7 55、ep8 109（共 296 个重复 key）。
- 最终 IGDR 段 `20261224_033007` 覆盖 ep8–18（1254 train rows、11 val）；ep1–7 val 来自之前重启段。checkpoint 不保存 RNG，重启改变 shuffle/增广轨迹。
- **结论：两 run 不是同卡同协议单变量对照**（GPU 不同、snapshot base/stale code 不同、IGDR 多次重启与 allocator/code 变更）。下文差值只能作条件参照，不能把差异归因给 IGDR。

## 2. 验证 AP

| 指标 | PathC v5c | PathC + IGDR | Δ |
|---|---:|---:|---:|
| Best Val | 48.8455 @ep12 | 48.6158 @ep15 | −0.2297 |
| Peak-3 Mean (epochs) | **48.4050** (12,16,15) | **47.7604** (15,14,17) | **−0.6446** |
| ep12–16 mean / median | 47.9795 / 48.0467 | 47.3470 / 47.1324 | −0.6325 / −0.9143 |
| ep18 | 47.0017 | 47.1080 | +0.1063 |

- 逐 epoch Δ(IGDR−PathC)：均值 +0.118，sd 2.049，10/18 胜——早期高方差，无稳定增益。
- 逐类 3D moderate loose Peak-3：Ped 30.927→31.037 (+0.110)、Cyc 62.535→61.002 (−1.533)、Car 78.631→78.942 (+0.311)、Truck 52.573→53.654 (+1.081)。
- BEV moderate Peak-3：53.503→53.409 (−0.094)；2D moderate Peak-3：61.794→62.144 (+0.350)。
- 两 run 都有 ep12/15 峰值后回落（PathC ep12→18 −1.84；IGDR ep15→18 −1.51），晚期平台/回落问题未解决。

## 3. 训练侧关键异常

### 3.1 IGDR 特有：`prior_readout` 残差大幅漂移

- `stat_arch_prior_readout_cls_res_abs_mean`（SGCB head 的 `prior_readout` 加到 cls 的残差均值）：
  - PathC：0.0706 (ep1) → 0.0556 (ep18)，0.79×；
  - IGDR：0.0684 (ep1) → 0.2994 (ep18)，**4.38×**（ep6 .192 → ep9 .269 → ep18 .299）。
- `prior_readout_bbox`：PathC .00605→.00263；IGDR .00577→.00457。
- 同期 `stat_arch_aligned_prior_s_raw_norm`：PathC 13,116→24,214（1.85×）；IGDR 12,756→29,398（2.30×）。逐 epoch 相关 PathC −0.169，IGDR +0.911。
- 该统计是 SGCB head 的 `prior_readout(prior_evidence)`，不是 `aligned_prior_readout` 本身。IGDR 融合图像实例 BEV 后，prior readout 的 cls 残差明显放大；机制因果尚未做受控消融，不能直接说 IGDR 导致，但属于必须处理的 IGDR 侧异常。旧 PathC/IGDR 无 residual cap；新 v6 的 caps（cls 1.0/bbox 0.25）只做硬截断，0.299 仍不会触发，不能替代根因修复。

### 3.2 SGCB / DKP 健康

| 检查 | PathC ep18 | IGDR ep18 | 近期 v2/v6 日志 |
|---|---:|---:|---|
| `loss_sgcb_gate` / all-anchor gate mean | .00012 / .0119 | .00013 / .0132 | v2 .024→.017 (ep1–5)；v6 .020→.019 (ep1–3) |
| positive-anchor gate mean / p95 / >0.1 | .096 / .117 / 58% | .100 / .154 / 45% | 同趋势衰减 |
| `logvar` pos mean / 触 -6 clamp 比例 | −4.76 / 15.1% | −4.73 / 13.2% | — |
| `loss_sgcb_nll` | −.282→−.664 | −.289→−.650 | 同期单调更负 |
| `keypoints` | `decoded_4corners_4mids` (DKP) | 同左 | v2/v6 同左 |
| 单 batch refine 相对编码残差 | 6.2% (max |Δ| .319) | 7.3% (max |Δ| .345) | — |

- SGCB 仍能用/有梯度，但不是“健康收敛”：all-anchor gate mean 降到 ~0.012，gate sparsity loss 持续奖励关门；positive gate 约 .10 且 logvar 已有一成以上压在 −6 下限，NLL 为负并单调下降（连续高斯 NLL 在残差小/logvar 小的时间可无下界，不能当作校准改善）。历史 §259.5 四臂 gate p95≈.016、开口率≈0、部署 IoU 增益 ≤.008；当前老 PathC/IGDR 及新 v2/v6 仍是同一 loss/初始化/衰减轨迹，问题没有解决。
- DKP：`decoded_4corners_4mids` 在上述所有 run 都开启；DKP 只改变 keypoint 采样位置，没有独立损失/统计，且残差受 gate 调制；当前没有证据说明 DKP 带来有效增益，反而有未单独监控的漂移风险。

### 3.3 aligned prior / history / KL

- `aligned_prior_reliability_mean` ~.58，但 `aligned_prior_s_raw_norm` 两 run 都持续增长（PathC 24.2k、IGDR 29.4k）；IGDR ep18 单 batch probe 中 `rssm_aligned_prior_readout` / `rssm_aligned_prior_gate` 梯度均为 **0.0**，`prior_logstd` 梯度仅 .0003（prior_mu .256、posterior_mu 1.832）。
- `history_gate_abs_mean` .18→.44（PathC）/.17→.46（IGDR），`abs_max=1`，`history_residual_norm` 1.6k→3.95k/3.9k；历史 branch-off 符号不稳（§384/§385），当前 v6 已另做 reliability/gate 修复，老 run 未含。
- prior/posterior std：PathC `.906/.861`、IGDR `.910/.865`（margin ~.045），`stat_clamped_ratio` 始终 0，KL raw .083/.084→KL effective .0205/.0208；无死 KL/clamp，但 prior_logstd 的检测梯度在老 run 中极弱，Prior 宽度主要靠 KL/aux 约束。
- forecast/prior_recon/post_recon 两 run 均单调/稳定，无 NaN/inf；unexpected checkpoint key 两 run 均为 `pts_bbox_head.sgcb_refiner._kpt_units`（良性）。

## 4. IGDR 单 batch 终态探针（`igdr_ep18_smoke.json`）

- load：missing=0，unexpected=1（上述 `_kpt_units`）；peak forward/backward 19.35/19.39 GiB；all finite。
- IGDR 事件：`RC [2,256,248,216]`、`E [12,256,14,14]`、`S [2,12,216,248]`；`S_nonzero=1201`（约 0.093% 网格），`S_max=.9756`，`rel_diff_norm=.0753`，`out_requires_grad=True`。
- 梯度范数：`igdr_all .954`、`conv_gamma .411`、`conv_beta .861`、`gate_conv .0031`（很小）、`project_layer 0`（Identity，无参数）；`pts_bbox_head 18.13`、`rssm_all 3.27`、`history_gate .506`、`prior_logstd .0003`、`aligned_prior_readout/gate 0.0`。
- 判读：IGDR 路径是活的、输出改变约 7.5% 相对范数；但 gate_conv 梯度远小于 gamma/beta，support 极稀疏，且未看到对应 AP 提升。IGDR 对 prior readout 的放大是更值得先查的副作用。

## 5. 结论与建议

1. **IGDR 没有证明净收益，且当前对照不干净**：Peak-3 −0.645；不能进入主配置。若要确认 IGDR，需同物理卡同快照同协议干净重跑，并先加 IGDR 专属 gate/support/readout 统计。
2. **优先查 `prior_readout` 异常**：IGDR cls 残差 0.299；建议做单变量诊断（关闭/限制 prior_readout 或对 prior_evidence 做 RMS/范数归一化），先 1-batch 梯度/残差探针，再决定；不要和 SGCB/权重一起改。
3. **SGCB/DKP 需要专门清账**：当前 gate/NLL 机制不健康，新 v6 仍继承同款配置。若目标是最强 StageB，优先做不带 SGCB/DKP 的对照或修 loss（positive-anchor gate、logvar 目标/下限、去掉持续关门奖励），避免无效模块和优化噪声；未验证前不要把它当有效创新。
4. **老 run 的历史问题仍存在**：aligned prior readout/gate 梯度弱、history 残差增长与饱和、SGCB gate 衰减、晚期 AP 回落；这些已在 v6 做部分修复，但不能用 PathC/IGDR 旧权重反推新 v6 健康。
5. **重启/记录问题**：IGDR 的 13 段/7 失败/342 重复行说明该 run 轨迹不可视为单条干净曲线；以后只按 completed final segment 取曲线，并记录 restarts。
