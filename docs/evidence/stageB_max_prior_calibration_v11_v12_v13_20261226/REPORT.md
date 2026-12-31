# StageB Max v11 → v12/v13 prior 侧单变量校准（2026-12-26）

- 基于 v11（`forecast_occ.loss_weight=1.2`，`prior_occ.loss_weight=0.5`）只改 prior 侧一个变量：`prior_occ.loss_weight`。
- v12：`prior_occ 0.5 → 0.25`；v13：`prior_occ 0.5 → 0.35`。
- 每臂 500 iter、step100/250/500 三 checkpoint、8-batch gradient probe；全部 `EXIT=0`、`scored=8`、`skipped=0`、`n_missing=0`、finite。

## 趋势（aux/det，step100 → 250 → 500）

| 指标 | v11 prior_occ=0.5 | v12 prior_occ=0.25 | v13 prior_occ=0.35 |
|---|---:|---:|---:|
| `rssm_all` | 44.1 → 62.8 → 42.5% | 48.9 → 52.6 → 54.3% | **46.2 → 47.6 → 48.1%** |
| `prior_mu` | 71.2 → 61.7 → 51.4% | 54.5 → 47.8 → 41.8% | **53.5 → 45.4 → 39.3%** |
| `prior_logstd` | 470.9 → 220.8 → 161.8% | 302.7 → 127.9 → 126.7% | 339.3 → 151.1 → 159.4% |
| `posterior_mu` | 38.9 → 39.7 → 26.0% | 48.0 → 30.2 → 33.8% | 45.1 → 31.9 → 29.0% |
| `posterior_logstd` | 21.2 → 21.9 → 18.5% | 25.9 → 21.3 → 17.3% | 25.1 → 22.3 → 16.1% |
| `encoder` | 35.2 → 35.9 → 20.8% | 39.6 → 27.5 → 23.9% | 35.6 → 33.5 → 19.3% |
| `history_gate` | 3.4 → 7.2 → 2.5% | 4.5 → 5.2 → 3.6% | 4.5 → 6.3 → 3.3% |

`prior_logstd` 含 calib 口径（aux+`L_prior_logstd_calib`）/det：v11 `665→273→220%`；v12 `441→191→189%`；v13 `501→208→212%`。v12 的 prior_logstd 最低；v13 总 aux 更稳定。

## 检测梯度（step500，`L_det_box` 中位数）

| 模块 | v11 | v12 | v13 |
|---|---:|---:|---:|
| `det_head` | 29.44 | 27.37 | 26.20 |
| `rssm_all` | 1.788 | 1.847 | **2.062** |
| `prior_mu` | .01764 | .01696 | **.01853** |
| `prior_logstd` | .003576 | .003611 | **.003711** |
| `prior_readout` | 7.047 | 6.219 | 6.036 |
| `sgcb_refiner` | 5.424 | 6.438 | 5.536 |
| `igdr_fusion` | .837 | .746 | .715 |
| `history_gate` | .0336 | .0411 | .0411 |

step500 term shares（`rssm_all / L_det_box`）：

- v11：KL `3.7%`、forecast `12.0%`、post `19.5%`、prior_recon `4.1%`、props `2.8%`、SGCB `33.0%`；
- v12：KL `13.6%`、forecast `11.8%`、post `21.4%`、prior_recon `2.1%`、props `3.7%`、SGCB `33.3%`；
- v13：KL `14.3%`、forecast `8.8%`、post `21.2%`、prior_recon `2.6%`、props `3.7%`、SGCB `30.4%`。

## step500 健康

| 项 | v11 | v12 | v13 |
|---|---:|---:|---:|
| prior_std / posterior_std | .950 / .917 | .951 / .922 | .949 / .918 |
| margin | .0327 | .0283 | .0315 |
| history active | .430 | .375 | .382 |
| prior_readout residual | .0574 | .0444 | .0431 |
| SGCB logvar floor / keypoint clip | 0 / 0 | 0 / 0 | 0 / 0 |
| IGDR delta_rel | .143 | .145 | .144 |

## 结论：选 v13（`forecast=1.2`, `prior_occ=0.35`）

- **v11**：总 aux 最低（500 步 `42.5%`）且 `det_head` 最高（`29.44`），但 `prior_mu 51.4%`、`prior_logstd 161.8%` 仍高。
- **v12（prior_occ 0.25）**：prior 侧最好（`prior_mu 41.8%`, `prior_logstd 126.7%`），但总 aux 500 步升到 `54.3%`、`det_head 27.37`，且趋势 `48.9→52.6→54.3` 单调变差。
- **v13（prior_occ 0.35）**：总 aux `46.2→47.6→48.1%`，三个点都 <50、趋势最平稳；`prior_mu 39.3%`（三者最好）、`prior_logstd 159.4%`（比 v11 低、比 v12 高）；`det_head 26.20`、`rssm_all det 2.062`，健康 margin `.0315`、所有路径 alive。
- 因而在“基于 v11、只改 prior 侧一个变量”的臂中，**v13 是整体平衡最好的选择**；prior_logstd 仍 >100%（进一步降低需 v12 的 0.25 或改 KL/calib，同时要接受总 aux/det 上升）。LR 与 IGDR lr 不变（IGDR 1× `2e-4`）。
