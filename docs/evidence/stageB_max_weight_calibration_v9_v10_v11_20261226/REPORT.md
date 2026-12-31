# StageB Max v9 → v10/v11 梯度权重校准实验（2026-12-26）

## 实验设置

- 起点：v9 step500 preflight（StageA-Max ep3 初始化，18e 协议，seed0 deterministic，GPU6 UUID `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`）。
- 每个单变量臂都跑 500 iters，保存 step100/250/500 checkpoint；每个 checkpoint 跑 8-batch gradient probe（v9 probe 扩展 `det_head` / `sgcb_refiner` / `igdr_*` 组），全部 `scored=8, skipped=0, n_missing=0, finite`。
- 对比臂：
  - v9 baseline：`forecast_occ=1.8`, `prior_occ=0.5`（另补跑 step100/250 作为趋势基线）；
  - v10：`prior_occ 0.5 → 0.25`（只改 prior_occ）；
  - v11：`forecast_occ 1.8 → 1.2`（只改 forecast_occ）。
- `aux = KL + forecast + post_recon + prior_recon + props_latter`；`aux/det` 是同一模块各 aux 项梯度范数之和 / `L_det_box` 梯度范数；calib 另算。

## 趋势结果（aux/det 百分比，step100 → step250 → step500）

| 模块 | v9 baseline | v10 prior_occ=0.25 | v11 forecast=1.2 |
|---|---:|---:|---:|
| `rssm_all` | 54.4 → 64.5 → **53.6** | 56.4 → 53.1 → **72.3** | 44.1 → 62.8 → **42.5** |
| `prior_mu` | 69.6 → 59.4 → 50.8 | 57.0 → 46.1 → 42.1 | 71.2 → 61.7 → 51.4 |
| `prior_logstd` | 449.0 → 190.4 → 168.5 | 283.3 → 119.9 → 149.5 | 470.9 → 220.8 → 161.8 |
| `posterior_mu` | 46.8 → 40.8 → 30.8 | 53.8 → 34.8 → 44.5 | 38.9 → 39.7 → 26.0 |
| `posterior_logstd` | 26.5 → 25.7 → 20.8 | 29.3 → 24.3 → 19.2 | 21.2 → 21.9 → 18.5 |
| `transition` | 24.7 → 29.2 → 22.5 | 23.5 → 21.2 → 22.1 | 24.1 → 24.8 → 18.3 |
| `encoder` | 36.5 → 45.1 → 25.4 | 46.2 → 34.7 → 32.3 | 35.2 → 35.9 → 20.8 |
| `history_gate` | 3.6 → 7.1 → 2.7 | 4.2 → 5.3 → 3.3 | 3.4 → 7.2 → 2.5 |

> v9 baseline 本身的早期 `prior_logstd` 就高达 449%，说明这是 StageB 早期训练/校准的自然尖峰，不全是 v11 造成；v11 中后期仍回落，step500 为 161.8%。

## 关键检测梯度（`L_det_box` 中位数）

| 模块 | v9-100→500 | v10-100→500 | v11-100→500 |
|---|---:|---:|---:|
| `det_head` | 28.01 → 29.19 | 28.87 → 26.66 | 27.81 → **29.44** |
| `rssm_all` | 2.872 → 1.690 | 2.631 → 1.757 | 2.420 → **1.788** |
| `prior_readout` | 5.306 → 7.610 | 6.186 → 5.519 | 4.955 → 7.047 |
| `sgcb_refiner` | 1.054 → 5.921 | 1.021 → 6.192 | 1.081 → 5.424 |
| `igdr_fusion` | 1.074 → 0.793 | 1.094 → 0.753 | 1.118 → 0.837 |
| `igdr_gamma / beta` | 0.540 / 0.579 @500 | 0.520 / 0.544 | 0.571 / 0.611 |

- v10 的 `sgcb_refiner` 不是 500 步死亡：step100 1.02 → step250 2.65 → step500 6.19；但 v10 在 step500 的 `det_head` 降至 26.66、`rssm_all` aux/det 72.3%，整体检测份额明显变差。
- v11 的 `det_head` 和 `rssm_all` 检测梯度到 500 步仍强（29.44 / 1.788），`prior_readout`/`sgcb_refiner`/`IGDR` 都活着。

## step500 健康读数

| 项 | v9 | v10 | v11 |
|---|---:|---:|---:|
| prior_std / posterior_std | .9481 / .9133 | .9486 / .9199 | .9500 / .9172 |
| margin | .0347 | .0287 | .0327 |
| history gate active | .411 | .376 | .430 |
| prior_readout cls residual | .0642 | .0458 | .0574 |
| IGDR delta_rel_norm | .143 | .148 | .143 |
| SGCB logvar floor / keypoint clip | 0 / 0 | 0 / 0 | 0 / 0 |

## 结论

- **v10 `prior_occ=0.25` 不选**：它确实改善了 prior 侧（`prior_mu` 50.8→42.1、`prior_logstd` 168.5→149.5，早期也更低），但 step500 总 `rssm_all aux/det` 升到 72.3%，`det_head` 降到 26.66，趋势为 56→53→72，检测份额在后期变差。
- **v11 `forecast_occ=1.2` 是当前最佳单变量臂**：三个时间点总 aux/det 均不高于 baseline（44.1/62.8/42.5 vs 54.4/64.5/53.6），step500 检测梯度更强，机制/健康无退化；但 prior 侧（`prior_logstd 161.8%`、`prior_mu 51.4%`）仍未解决，它不受 forecast 权重影响。
- 本轮**没有同时改两个 loss weight**；v12 双变量组合未运行，因为前一轮要求单变量归因。下一步若继续追 prior 侧，需要以 v11 为基线单独测第二变量（如 prior_occ / KL 侧），并重新做 500-iter + 三时间点梯度审计。
- 学习率与 IGDR 学习率保持不变：`IGDR` 保持 1× `2e-4`，不降 0.1×；`history_gate`/`prior_readout` 均 alive，不靠加 lr 硬拉。
