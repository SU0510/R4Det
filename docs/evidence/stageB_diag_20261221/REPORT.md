# StageB diagnostic probes 2026-12-21

Read-only probes on GPU0-3. Active training units on GPU5-7 were not stopped or modified. No optimizer.step or checkpoint save.

## Inputs

- B1 ep9: `/data/lurui/work_dirs/stageB_final_B1_seed0_gpu5_20261219/epoch_9.pth` vs StageA v4 ep3.
- PathB ep4: `/data/lurui/work_dirs/stageB_pathB_v5b_seed0_gpu6_20261220/epoch_4.pth` vs StageA v5b ep3.
- PathC ep4: `/data/lurui/work_dirs/stageB_pathC_v5c_seed0_gpu7_20261220/epoch_4.pth` vs StageA v5c ep3.
- StageA v5c ep3: `/data/lurui/work_dirs/predpretrain_stageA_v5c_seed0_gpu7_20261219/epoch_3.pth`.

## 1. Shared-weight drift (relative L2 vs init)

| module | B1 ep9 (vs v4) | PathB ep4 (vs v5b) | PathC ep4 (vs v5c) |
|---|---:|---:|---:|
| transition | 0.803 | 0.114 | 0.115 |
| prior_mu | 1.529 | 0.765 | 0.160 |
| prior_logstd | 0.470 | 0.206 | 0.222 |
| posterior_mu | 0.649 | 0.204 | 0.199 |
| posterior_logstd | 0.252 | 0.108 | 0.109 |
| encoder | 2.095 | 0.665 | 0.736 |
| output_proj | 1.498 | 1.001 | 0.996 |
| align_h/z_offset_mask | 2.590 / 1.913 | 0 / 0 | 0 / 0 |
| align_h/z_deform_conv | 0.258 / 0.331 | 0.023 / 0.029 | 0.025 / 0.029 |

B1 ran 9 epochs; PathB/C ran 4. `pts_bbox_head` aggregate drift is invalid because `prior_readout.*` is absent from StageA init (would report inf for new keys).

## 2. Gradient attribution (`L_det_box`, median over 4 batches)

| module | B1 ep9 | PathB ep4 | PathC ep4 |
|---|---:|---:|---:|
| transition | 0.1835 | 0.4122 | 0.3480 |
| posterior_mu | 0.3189 | 0.6422 | 0.5748 |
| posterior_logstd | 0.01258 | 0.02626 | 0.02609 |
| encoder | 0.5155 | 1.037 | 0.9736 |
| prior_mu | 2.6e-9 | 0 | 0.0913 |
| prior_logstd | 3.1e-12 | 0 | 1.5e-10 |
| history_gate | n/a | n/a | 0.1762 |
| aligned_prior_readout | 1.2e-9 | n/a | 9.4e-8 |
| aligned_prior_gate | 0 | n/a | 0 |
| head prior_readout | 0.8706 | 0 | 0.9263 |
| output_proj | 0.3244 | 0.2851 | 0.3445 |

KL state: raw/effective/clamp = B1 `0.0774/0.0426/0`, PathB `0.0898/0.0247/0`, PathC `0.1037/0.0257/0`.
KL gradient to prior_mu: B1 `0.00405`, PathB `0.00264`, PathC `0.00342`.
PathC detection/KL gradient ratio on prior_mu ≈ 26.7x. B1 detection gradient to prior_mu is effectively zero, while head `prior_readout` still gets `0.87`.

## 3. PathC branch-off / gate (ep4, 2 fixed batches)

- Detection total excluding SGCB/RSSM: full `0.192034` vs off `0.192269` (delta `-0.000236`, `-0.12%`); batch1 full `0.188783` vs off `0.188867` (delta `-0.000083`, `-0.04%`).
- KL unchanged (`0.02461` / `0.02599`).
- History gate: abs mean `0.384`, abs max `1.0`, active `|g|>0.1` = `0.839–0.840`, saturated `|g|>0.9` = `0.056–0.060`, residual norm `3601–3618` (non-zero).
- Aligned prior evidence: reliability `0.579–0.580`, consistency `1.000`, s_norm norm `5237.06`, raw norm `~2.1e4`.
- Head prior-readout residual: cls abs mean `0.0431`, bbox abs mean `0.00185` (non-zero).
- Counterfactual conclusion: history/prior branches are active in forward, but at ep4 their marginal effect on detection loss is tiny (~0.05–0.12%).

## 4. Alignment leak recheck

- PathC ep4: current-feat swap (zero / other history) gives `0.0` rel-L2 for h/z offset, h/z aligned, mu_p, aligned_prior_mu, aligned_prior_output; strict-history swap max abs diff `0.0`, strict residual norm `2633` (non-zero, non-degenerate).
- PathB ep4: all aligned/offset variants `0.0`; no prior/history consumer.
- B1 ep9: aligned h/z, mu_p, aligned_prior_mu, aligned_prior_output all `0.0`; strict history disabled. Raw manual offset helper differs because it bypasses `_deform_align`'s `state_only` zeroing; actual model `_deform_align` path is clean.

## 5. StageA v5c ep3 prior/logstd probe

- 32 batches, 638,976 sampled cells; `dead_fraction=0.0`; mean raw KL `0.1040`.
- `corr(mu_q, mu_p)=0.857`; sample-level channel corr mean `0.977` (99.6% channels >0.3); `mu_q_var=0.256`, `mu_p_var=0.190`, `mu_diff_rms=0.261`.
- prior std mean `0.973`, posterior std mean `0.928`.
- prior logstd raw mean `0.427`, std `0.391`; p5/50/95 = `-0.318 / 0.403 / 1.066`; effective clamped logstd mean `-0.036`.
- Analytic dKL/dlogstd_prior: mean `-0.0211`, mean abs `0.1102`, positive fraction `0.1254`; p5/95 `-0.186 / 0.373`.
- Analytic dKL/dlogstd_posterior: mean `-0.0727`, mean abs `0.0846`, positive fraction `0.0242`.
- Conclusion: prior mean is strongly sample-specific and not collapsed; prior logstd is not `min_logstd` collapsed and has non-negligible KL gradient, but still has no reconstruction/grounded supervision beyond KL.

## Files

All JSON readings are in `docs/evidence/stageB_diag_20261221/`:
`weight_drift.json`, `b1_grad_ep9.json`, `pathB_grad_ep4.json`, `pathC_grad_ep4.json`, `pathC_branchoff_gate_ep4.json`, `b1_alignment_leak_ep9.json`, `pathB_alignment_leak_ep4.json`, `pathC_alignment_leak_ep4.json`, `stageA_v5c_prior_logstd_ep3.json`.
