# 图、表与论文呈现草案

> 本文件给出可直接转为论文/附录的图表演化方案；所有数值来自 `experiments.md` 的原始日志独立核验。尚未生成 publication-ready 图片；如需向量图，按本文件结构用 TikZ/SVG/Mermaid 重绘，不要直接截取旧 `figures_path`（旧图协议/版本混杂）。

## 1. 图 1：系统总览（Method Figure）

**标题建议**：Predictive Motion-Aligned RSSM for 4D Radar-Camera 3D Detection。

**内容结构**（从左到右）：

1. 输入：4D radar point cloud + camera image; sequence `t-2,t-1,t` (3-frame window).
2. 几何前端：`ResNet50+FPN → GeometryDepth_Net (KLD/abs/SAM2/relative) → LSS`（相机）；`RadarPillarFeatureNet → SECOND/FPN`（雷达）；标注 `SRP`、`Cross_Modal_Fusion`。
3. 时间核心：`MotionAlignedRSSMFusion` 框内画
   - 历史状态 `h_{t-1}, z_{t-1}` → `state-only deform align` → `ConvGRU` → `h_t` → `prior (μ_p, logσ_p)`；
   - 当前 BEV `f_t` → `encoder` → `posterior (μ_q, logσ_q)`；
   - `z_t ~ q(z_t|h_t,e_t)` (train) / `μ_q` (eval)；
   - 四个监督/读出标签：`forecast_occ(h_{t-1})`、`posterior_occ(h_t,z_t)`、`prior_occ(h_t,μ_p)`、`KL(q||p)`；
   - 输出 `f_t + output_proj(z_t)`。
4. 检测前端：`LACA (3 cross + 2 self)` → `SGCB context (detached aligned h/z + radar occ + prior evidence)` → `SGCBAnchor3DHead` → 3D boxes；可选 `IGDR` 标注为检测侧扩展（不是 prior 分支）。
5. 下方小条：`Stage A: predictive RSSM pretraining (3D box off)` → `Stage B: 3D detection`。

**图注要点**：
- `h/z` 是 BEV dense state（216×248），不是向量；`ConvGRU` 为 3×3 conv；`state-only` 对齐意味着 prior 不读当前帧。
- `SGCB`、`LACA`、`SRP`、`IGDR` 中哪些是原始 R4Det 组件、哪些是本地 officialized 扩展，必须在正文/脚注讲清楚；不能把所有组件都画成“原始 R4Det”。
- 当前 v13 同时启用 IGDR；PathC/trunk 不启用，主图可画虚线“optional”并用 ablation 标注。

## 2. 图 2：RSSM 状态与监督/消费者图

**标题建议**：Causal State Path and Consumer Paths.

必须区分三条路径：

| 路径 | 输入 | 输出/用途 | 当前因果边界 |
|---|---|---|---|
| Causal prior path | `h_{t-1}, z_{t-1}` → strict transition → `prior_mu/prior_logstd` | `prior_occ`, `forecast_occ`, `H1`, `history_consumer`, `aligned_prior_consumer` | 当前配置 `state_only`，不读当前 feat；`history_consumer` 用 identity transition |
| Observation/posterior path | `f_t` → encoder + `(h_t)` → `posterior` | `z_t` 采样/均值 → detection residual + KL | 允许当前帧；eval 用 `mu_q` |
| Auxiliary/consumer path | prior/posterior states | KL、`posterior_occ`、`prior_occ`、SGCB context、prior readout、IGDR | `history_consumer`/`prior evidence` 不从当前 feat 泄漏；`IGDR` 只在检测路径 |

- 图中把 `strict_history_h1` 用虚线画（StageA-Max 开启；v13 正式 run 未开启；v13-h1rel 候选才在 StageB 开启）。
- 把 `aligned_prior_consumer` 的 `sgcb_readout` 画成“绕过 `_ReliabilityGate`，用 channel/cell-RMS + reliability-scaled evidence”，不要把旧 `_ReliabilityGate` 画在其上。
- 图注注明 `q` 训练采样、推理均值；并说明 `BPTT2` 是 3 帧 teacher-forced 窗口，不是开环 rollout。

## 3. 图 3：两级训练/评估协议

- 左：StageA：`pretrained_tj4d.pth`（RSSM 冷）→ 3 epoch；`use_box3d_supervision=False`，保留 2D RPN/RoI/mask + depth/FRPS/rangeview；`bptt2`；输出 `epoch_3.pth`。
- 右：StageB：StageA ckpt → 18 epoch；`use_box3d_supervision=True`，启用 3D head；检测期同时保留 predictive aux（forecast/post/prior）与 consumer，val 每 epoch。
- 下方注明：StageA 无 KITTI val（`evaluation.interval=1000000`），`val3` 是训练后代理探针；StageB v6/v13 与 PathC 的卡位/初始化不同，图中不要暗示“全部同一协议”。

## 4. 表 1：主结果表（论文主表；当前只能填已完成的数字）

| Method | Init / temporal | 3D box | Predictive aux | Consumers | IGDR | GPU / epochs | Peak-3 Mean (epochs) | Best Val@epoch |
|---|---|---|---|---:|---:|---:|---:|---:|
| R4Det-trunk (officialized cold RSSM, bptt0) | pretrained_tj4d / DGTF→RSSM cold | on | none | none | no | GPU6 / 18 | **45.9742** (13/9/14) | 46.7306@13 |
| StageB PathC v5c | StageA v5c / MotionAlignedRSSM | on | fc+post+prior | history + aligned prior + prior readout | no | GPU7 / 18 | **48.4050** (12/16/15) | 48.8455@12 |
| StageB PathC+IGDR | StageA v5c / same | on | same | same | **yes** | GPU6 / 18 | 47.7604 (15/14/17) | 48.6158@15 |
| StageB B1 (historical) | StageA v4 / early readout | on | early | early | no | GPU5 / 16 val | 45.8460 (9/8/16) | 47.1486@9 |

**脚注必须写**：
- trunk→PathC、PathC→IGDR 均非严格单变量/同卡同协议对照；IGDR run 含 7 次失败/重启；不要给出因果显著性结论。
- B1 只跑到 16 个 val epoch；不是当前主线配置。
- 未完成 run（balance8 Max v2, Max v6 partial, Max v13 partial）不得放入主表；可放附录“in-progress”。

## 5. 表 2：消融与版本谱系（方法/机制表）

建议列：
`Run / Init / forecast / posterior_occ / prior_occ / H1 / history consumer / aligned prior / prior readout / SGCB version / IGDR / val epochs / Peak-3 / Best`。

已知行（不要填未完成 run 的 Peak-3 作最终结果）：

| 臂 | 设计变量 | 证据等级 | 结论 |
|---|---|---|---|
| A0/A1/A2/A3 clean readout 300-iter（12-19） | strict history vs aligned prior vs bev residual | 短 300-iter 机制对照，无 AP | `docs/stageB_v1_v4_readout_discussion_20261219.md` 记录：aligned A1/A2 受旧 alignment 泄漏影响；A3 strict history current-feat swap max diff=0；未形成正式结论 |
| alignment leak audit | `current_and_state` vs `state_only` | 只读审计，无训练 | 旧主路径确认当前帧泄漏；随后配置改为 `state_only`；论文需以新配置重跑/记录审计 |
| v9 vs v10 vs v11 vs v12 vs v13 500-iter | forecast/prior loss 单变量 | 梯度/健康预检，无 val | v11 forecast1.2、v13 prior .35 胜出为预检选择；不可写成 AP 结论 |
| v8/v9 SGCB/DKP + IGDR + prior_readout repair | SGCB logvar/gate/DKP + IGDR bounded residual + readout normalization | 500-iter 预检/步梯度 | SGCB 旧负 NLL/floor collapse 被修正；v9/v13 配置继续使用 |
| v13-h1rel r20f05 | H1 raw .20/feat .05 + centered reliability (`ln .9, T .25`) | 正式 18e active（GPU5，03:39Z 2 val） | H1 梯度只到 strict transition/prior_mu/prior_logstd/output_proj；reliability 动态范围改善；无完整 18e AP（500-iter preflight 已完成） |

## 6. 表 3：StageA 代理诊断（附录/机制表）

用 `experiments.md` §4 的 balance8 vs StageA-Max 两列。建议把 `forecast mean / static copy / relative improvement / forecast IoU / posterior IoU / hist_h clip R² / corr(mu_q,mu_p) / dead fraction / sample corr / rollout h1-h3 / open-loop h1-h2` 放在 1 个表内；脚注说明这些是 val3/prior-structure/rollout 代理，不是 AP，且 probe 使用训练后固定 ckpt。

## 7. 表 4：训练健康与损失项对照

| 指标/损失 | StageA-Max (ep3 tail) | PathC v5c (18e tail) | Max v13 (ep6 iter3000) | 说明 |
|---|---:|---:|---:|---|
| loss | .9002 | — | 1.1309 | 当前日志值，不可跨协议直接比较绝对大小 |
| KL (`loss_rssm_kl`) | .0182 | .? | .0246 | PathC 需读最后行；主表未必需 |
| forecast | .0545 | .? | .0477 | v13 权重 1.2 |
| post_recon | .0100 | .? | .0063 | v13 权重 .9 |
| prior_recon | .0391 | .? | .0215 | v13 权重 .35 |
| prior_logstd_calib | — (StageA 无) | .? | .0004 | StageB v13 |
| prior_std / posterior_std | .9654 / .9298 | .? / .? | .9252 / .8900 | 健康度，不是 AP |
| SGCB NLL | — | .? | .047 | 旧 snapshot 为负；当前固定 sigma 公式 |
| memory / time | 20.35 GiB / ~2.2 s | 22.3 GiB / ~2.47 s | 20.9 GiB / ~2.57 s | 卡/配置/版本相关 |

> 为保持表格准确，论文版必须从最终选定 run 的日志重新抽取同一口径（最好选 ep3/last 10 点均值）；不要填 `?` 到正式论文。

## 8. 建议的正文图注/表述模板

- **方法主张**： “We replace the stateless deformable gating with a dense motion-aligned RSSM whose prior/posterior latent state is trained by sensor-grounded radar occupancy, Doppler/height/RCS reconstruction, and KL, then read out into the detection path via strict-history and aligned-prior consumers.”
- **避免过度声称**：
  - 不说 “RSSM improves AP by X over R4Det”直到有官方 R4Det 同卡复现 + 单变量臂；
  - 不说 “IGDR improves”因为当前 PathC 对比混杂且 −0.64；
  - 不说 “StageA-Max improves StageB AP”因为 v13/v6 未完成 18e，且 StageA 代理和 StageB 尚无同协议 clean 对照；
  - 不说 “prior is causal”而不注明 `state_only`。
- **可安全写的机制结论**：
  - 当前实现下 `state_only` 对齐使得 prior 路径在结构上不读取当前帧 feat；detached-state H1 探针给出 encoder/posterior/alignment 零梯度（仅说明实现无泄漏，不等于 AP 因果）。
  - 旧 DGTF 无显式 latent/概率/预测监督；当前 RSSM 提供可被 SGCB/history consumer 读取的状态、prior/posterior 分布与 grounded radar 辅助损失（代码事实）。
  - 当前 StageA-Max 在 rollout/open-loop 代理上优于 balance8（.437/.371/.319 vs .333/.235/.185），但这是代理证据，不能替代 AP。
  - PathC v5c 在完整 18e 中 Peak-3 48.4050，高于 trunk 45.9742；由于多变量+跨卡，只能写成系统级参照。

## 9. 需要补做的图/表

1. **parameter count / FLOPs 表**：参数量已实测（official 103.077M / trunk 112.153M / v13 114.430M，见主文档 §4.3；DGTF 1.699M vs RSSM 10.640M/12.631M）；仍需固定配置补 FLOPs 与推理延迟（latency 当前未测，`[UNKNOWN]`）。
2. **置信区间/多种子表**：当前主表均为 seed0 单次运行；尚无 3-seed 置信区间。`[UNKNOWN]`
3. **AP-vs-latency / AP-vs-memory 表**：需在最终部署配置上测 bs1/bs2 的 `ms/frame`、峰值显存；现有日志的 `time` 是训练 iter，不是推理延迟。
4. **clean ablation 表**：至少需补 (a) R4Det official DGTF；(b) officialized stack + RSSM bptt0/free_nats1；(c) + predictive aux；(d) + consumers；同卡同协议。
5. **失败/负结果表**：IGDR 混杂负差、old SGCB logvar collapse、v10/v12 被拒、free_nats 方向证伪等，放附录以增加可信度。
