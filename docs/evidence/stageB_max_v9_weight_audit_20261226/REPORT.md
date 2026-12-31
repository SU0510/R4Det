# StageB Max v9 step500 梯度审计（2026-12-26）

- 目标：`/data/lurui/work_dirs/stageB_v6_stageAmax_max_v9_preflight500_20261226/ckpts/step500.pth`
- 配置：`/data/lurui/work_dirs/stageB_v6_stageAmax_max_v9_preflight500_20261226/TJ4D-R4Det_stageB_max_v9_preflight500.py`
- 探针：`probe_stageB_v9_grad_20261226.py`（v8 probe 基础上新增 `det_head` / `sgcb_refiner` / `igdr_*` 组）
- GPU6 UUID `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`，8 batches，`scanned=16`、`skipped=0`、`n_missing=0`、unexpected 1（无害 `_kpt_units`）、所有梯度 finite、`elapsed=313.8s`、peak `19.71 GiB`。
- 产物：`gradprobe_step500.json/.log`、`gradprobe_step500_smoke.json/.log`。

## 模块梯度（`L_det_box` 中位数；aux = KL+forecast+post_recon+prior_recon+props_latter）

| 模块 | v9 det_box grad | v9 aux/det | v8 aux/det | 判断 |
|---|---:|---:|---:|---|
| rssm_all | 1.6905 | **53.57%** | 47.81% | 略高于 50%，比 v8 上升 |
| output_proj | 0.4665 | 2.33% | 4.62% | 正常 |
| transition | 0.2485 | 22.45% | 18.17% | 正常 |
| encoder | 1.1657 | 25.41% | 25.66% | 正常 |
| posterior_mu | 0.8798 | 30.76% | 30.15% | 正常 |
| posterior_logstd | 0.0412 | 20.83% | 18.06% | 正常 |
| prior_mu | 0.01648 | **50.81%** | 36.26% | 偏高 |
| prior_logstd | 0.00313 | **168.49%** | 113.13% | 最差；aux 约 1.7× det |
| history_gate | 0.03077 | 2.71% | 6.27% | 活着但比 v8 弱 |
| aligned_prior_readout | 0.01774 | det-only | det-only | 活着，弱 |
| prior_readout | 7.6105 | det-only | 7.5533 | 强 |
| sgcb_refiner | 5.9206 | det-only | — | 强 |
| igdr_fusion | 0.7925 | det-only | — | 有梯度；占 det_head 梯度 2.7% |
| `igdr_conv_gamma` | 0.5402 | det-only | — | 非零 |
| `igdr_conv_beta` | 0.5791 | det-only | — | 非零 |
| `igdr_gate_conv` | 0.01346 | det-only | — | 非零但小 |
| `igdr_project_layer` | 0 | det-only | — | 0 参数（Identity），不是死梯度 |
| `aligned_prior_gate` | 0 | — | 0 | 有意 bypass |

- `det_head` 的 `L_det_box` grad norm `29.19`（min 21.97 / max 33.32）。
- `prior_readout` `7.61`（26% of det_head）；`sgcb_refiner` `5.92`；`igdr` sub-groups 均 8/8 批次非零。
- `history_gate` det grad `.0308`（min `.0224` / max `.0675`），没有死。
- `aligned_prior_consistency=1.0`，gate=0；符合当前配置。

## 分项梯度（`rssm_all` / `L_det_box` 中位数）

| 项 | v9 | v8 |
|---|---:|---:|
| L_KL | 5.32% | 5.28% |
| L_forecast | **17.11%** | 10.49% |
| L_post_recon | **23.12%** | 17.75% |
| L_prior_recon | **4.74%** | 3.73% |
| L_props_latter | 2.30% | 4.99% |
| L_prior_logstd_calib | 1.14% | 0.98% |
| L_det_sgcb | **33.49%** | 18.01% |

- `prior_logstd`：det/KL `1.27x`、det/prior_recon `1.15x`、det/prior_logstd_calib `1.45x`；单看每个 aux 项与 det 接近，合起来 aux/det `168%`。即使把 calib 减半，KL+prior_recon 仍约 1.66× det，不能只靠降 calib 解决。
- `prior_mu`：det/KL `3.12x`、det/prior_recon `5.03x`，但 aux/det `50.8%`。
- `history_gate`：det grad 0.0308，aux/det 2.7%，没有死；但 branch-off AP 仍未证明。
- `IGDR`：gamma/beta gradient ~0.54/0.58，gate 0.0135；没有爆/没有死；当前 lr 1× `2e-4` 有梯度支撑。

## 结论

1. **梯度审计通过基本 health**：所有 finite、无 skip、无 IGDR/history 死梯度、`prior_readout`/`sgcb_refiner`/`IGDR` 均活着。
2. **权重不再是“完全无需关注”**：v9 `rssm_all aux/det` 53.6%（>50%），`prior_logstd 168%`、`prior_mu 50.8%`；v9 的 SGCB/forecast/post_recon 等相对份额比 v8 上升。若要最强检测，下一步应做**单变量 loss weight 校准**，先在 `prior_logstd`/`prior_mu` 与 `forecast/post_recon` 之间选一项试，不要全改。
3. **学习率暂不改**：没有发现因 lr 导致的爆炸/死亡；IGDR 不降 0.1×，先清理 `ifgd_fusion` ghost key，保持 1×；`history_gate`、`aligned_prior_readout` 虽弱但 alive，先不靠加 lr 硬拉。
4. 当前 v9 仍没有 val AP；本审计是梯度/机制证据，不是 AP 结论。
