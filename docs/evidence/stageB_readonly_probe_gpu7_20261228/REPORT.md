# StageB read-only gradient probe on GPU7 (2026-12-28)

## Scope and setup

- GPU: GPU7 UUID `GPU-a29849fe-add2-351c-878e-b6b103bb091e` (read-only; no checkpoint written)
- Probe: `/data/lurui/work_dirs/stageB_v13_h1rel_r20f05_fix4_weight_audit_20261228/probe_stageB_v13_h1rel_grad_20261227.py`
- Threads: `OMP_NUM_THREADS=MKL_NUM_THREADS=TORCH_NUM_THREADS=4`, `TMPDIR=/tmp`
- Two 1-batch smoke runs + two 8-batch runs, all `EXIT=0`, `scanned=16`, `skipped=0`, `batches_scored=8`, `stat_clamped_ratio=0`; load `missing=0`, only expected `pts_bbox_head.sgcb_refiner._kpt_units` unexpected.
- Output dir: `/data/lurui/work_dirs/stageB_readonly_probe_gpu7_20261228/`

| arm | config / snapshot | checkpoint | elapsed | peak |
|---|---|---|---:|---:|
| GPU6 v13 ep10 | `r4det_stageB_v6_stageAmax_max_v13_20261226` config `...v13_fc120_prior035_18e.py` | `...v13_seed0_gpu6_20261226/epoch_10.pth` | 301.6 s | 19.49 GiB |
| GPU5 old r20f05 ep3 | `r4det_stageB_v6_stageAmax_max_v13_h1rel_r20f05_20261227` config `...r20f05_18e.py` | `...r20f05_seed0_gpu5_20261227/epoch_3.pth` | 338.8 s | 19.49 GiB |

Caveat: ep10 and ep3 are **not matched training progress**; these results compare mechanism signatures, not causal AP effects.

## Gradient summary (median over 8 batches; `L_det_box` frame)

| metric | GPU6 v13 ep10 | GPU5 old r20f05 ep3 |
|---|---:|---:|
| `L_det_box rssm_all` | 1.1631 | 1.6583 |
| `L_det_box prior_mu` | 0.013611 | 0.021471 |
| `L_det_box prior_logstd` | 0.004688 | 0.012849 |
| `L_det_box transition` | 0.28844 | 0.34132 |
| `L_det_box encoder` | 0.74672 | 1.14497 |
| `L_det_box output_proj` | 0.18687 | 0.24968 |
| `L_det_box history_gate` | 0.01414 | 0.03055 |
| `L_det_box prior_readout` | 1.2599 | 2.3663 |
| `L_det_box aligned_prior_readout` | 0.004794 | 0.008540 |
| `L_KL rssm_all` | 0.045922 | 0.076295 |
| aux rssm_all / det_box (no H1) median | 47.98% | 46.36% |
| aux rssm_all / det_box (with H1) median | 47.98% | 49.24% |
| `stat_kl_raw_mean` median | 0.08304 | 0.10921 |
| `stat_mu_diff_sq` median | 0.09146 | 0.12568 |
| `stat_prior_std / stat_posterior_std` | 0.92212 / 0.88585 | 0.90648 / 0.86923 |
| `stat_clamped_ratio` | 0.0 | 0.0 |

`L_KL:prior_mu_clamped/raw` and `L_KL:prior_logstd_clamped/raw` are `1.0` in both arms; no free-nats clamp is suppressing the prior gradient.

## H1 contamination in old r20f05 ep3

Relative to `L_det_box` gradients:

| H1 term | rssm_all | prior_mu | prior_logstd | transition | encoder | output_proj | det_head / sgcb / history |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L_strict_history_h1` | 0.52% | 2.25% | 5.12% | 0.73% | 0.29% | 0.00% | 0 |
| `L_strict_history_h1_feature` | 2.42% | 8.76% | 0.00% | 1.87% | 1.00% | 0.94% | 0 |

Old r20f05 has H1 feature gradients flowing into shared `output_proj` and a large share into `prior_mu`; H1 raw feeds `prior_logstd`. H1 raises median aux/det from 46.36% to 49.24% and individual batches reach 84.6% (noisy), confirming the prior contamination diagnosis that fix4 targets with detached projection/heads, prior-head grad scale 0.15, and rebalanced H1/forecast weights.

GPU6 v13 ep10 has no H1 terms and shows healthier KL/mu alignment (`kl_raw=0.0830`, `mu_diff_sq=0.0915`) than old r20f05 ep3 (`0.1092`, `0.1257`), with no clamp; its aux/det median is 47.98% but batch variance remains high (`16.7–102.5%`), so it is not a clean optimization target by itself.

## Artifacts

- `gpu6_v13_ep10_smoke.json` / `gpu6_v13_ep10_smoke.log`
- `gpu6_v13_ep10_8b.json` / `gpu6_v13_ep10_8b.log`
- `gpu5_r20f05_ep3_smoke.json` / `gpu5_r20f05_ep3_smoke.log`
- `gpu5_r20f05_ep3_8b.json` / `gpu5_r20f05_ep3_8b.log`
- all under `/data/lurui/work_dirs/stageB_readonly_probe_gpu7_20261228/`
