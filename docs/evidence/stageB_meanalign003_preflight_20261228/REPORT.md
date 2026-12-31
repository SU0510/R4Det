# StageB fix4 + prior_mu mean alignment 0.03 preflight and GPU7 launch (2026-12-28)

## Implementation

- Added `prior_occ.prior_mu_align_weight` (default 0.0; single variable = 0.03).
- Loss: normalized MSE from `prior_mu` to detached posterior mean `mu_q`:
  `((mu_p - mu_q.detach())^2.mean()) / (mu_q.detach()^2.mean().clamp_min(1e-6))`.
- Posterior mean is detached; no logstd/variance term; committed as `da3a416a77`.
- Exposed as `loss_rssm_prior_mu_align`; regression tests `tests/test_rssm_reliability_range.py` passed (8 passed).

## Preflight / audit (GPU7)

- Smoke5: `stageB_v13_h1rel_r20f05_fix4_meanalign003_smoke5_20261228`, exit 0, step5 checkpoint saved.
- Preflight500: `stageB_v13_h1rel_r20f05_fix4_meanalign003_preflight500_20261228`, receipt completed/exit0; config identical to fix4 preflight plus `prior_mu_align_weight=0.03`; finite, `stat_clamped_ratio=0`.
- 8-batch gradient audit `stageB_v13_h1rel_r20f05_fix4_meanalign003_weight_audit_20261228` completed, `scanned=16`, `skipped=0`, `batches_scored=8`; probe extended to isolate `L_prior_mu_align`.

### Metrics vs fix4 base preflight step500

| metric | fix4 base | meanalign003 |
|---|---:|---:|
| log iter450 `kl_raw_mean` | .21023 | .19910 |
| log iter450 `mu_diff_sq` | .34327 | .32079 |
| log iter450 prior/post std | .94669 / .92075 | .94443 / .91791 |
| audit `kl_raw_mean` | .17960 | .17195 |
| audit `mu_diff_sq` | .27542 | .26203 |
| audit prior/post std | .94438 / .91581 | .94709 / .91605 |
| aux/det no-H1 median | 75.94% | 67.51% |
| aux/det with H1+L_align median | 76.81% | 73.36% |
| `stat_clamped_ratio` | 0 | 0 |

H1 isolation remains intact: H1 feature -> output_proj `0%`, H1 feature -> prior_mu `0.98%` of det_box, H1 raw/feature rssm_all shares `0.19%/0.39%`; det_head/history_gate/sgcb_refiner = 0. New `L_prior_mu_align` rssm_all share `3.67%` of det_box, prior_mu `20.36%` of det_box prior_mu, prior_logstd `0%`.

Residual: aux/det absolute share is still high (73.36% with H1+align, down from 76.81%), and `prior corr / mu_p_var` is not logged by the existing preflight; launch proceeds on the positive mean/KL/margin/H1-isolation preflight signature and must be monitored at ep1/ep2.

## Formal GPU7 18e launch

- Commit/snapshot: `da3a416a7780d3f81c7e6814d495893c5bf5dd47`; snapshot `/data/lurui/source/r4det_stageB_v6_stageAmax_max_v13_h1rel_r20f05_fix_meanalign003_20261228` fresh; `data/TJ4D` symlink present.
- Config: `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_fix_meanalign003_18e.py`
- Unit: `stageB-v6-readout-stageAmax-max-v13-h1rel-r20f05-fix-meanalign003-gpu7.service`; GPU7 UUID `GPU-a29849fe-add2-351c-878e-b6b103bb091e`; `--seed 0 --deterministic`; only checkpointing.
- Acceptance: active/running; MainPID `174936`; NRestarts `0`; cgroup in `user@1001.service/app.slice/...`; receipt running; GPU7 `23846 MiB / 100%`; first finite iter `Epoch [1][50/5706]` at 14:31:41 UTC / 22:31:41 UTC+8: time `2.831 s/iter`, memory `21162 MiB`, loss `4.0568`, KL `.0271`, forecast `.0476`, H1 raw `.0003`, mean-align loss `.0079`, prior_recon `.0231`; ETA `3 days 8:44:22`.
- Workdir: `/data/lurui/work_dirs/stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_fix_meanalign003_seed0_gpu7_20261228/`
