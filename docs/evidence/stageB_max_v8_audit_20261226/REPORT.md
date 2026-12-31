# StageB Max v8 500-iter preflight + weight audit (2026-12-26, GPU6)

## Scope / setup

- Target: StageB Max v8 (`configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v8_18e.py`),
  initialized from StageA-Max ep3
  `/data/lurui/work_dirs/predpretrain_stageA_v5d_balance8_max_h1feat_ckpt_seed0_gpu5_20261225/epoch_3.pth`.
- Preflight workdir: `/data/lurui/work_dirs/stageB_v6_stageAmax_max_v8_preflight500_20261226`
  (500 iters, completed `EXIT=0`, step500 checkpoint `1.1G`).
- Audit: 1-batch smoke + 8 scored batches with
  `probe_stageB_v8_grad_20261226.py` (copied from the v6 audit probe), GPU6 UUID
  `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`, `OMP/MKL_NUM_THREADS=4`,
  `TMPDIR=/tmp`, seed 0, deterministic, no allocator-three env vars.
- Audit facts: `n_missing=0`, `missing_disallowed=[]`; one harmless unexpected key
  `pts_bbox_head.sgcb_refiner._kpt_units`; `scanned=16`, `skipped=0`;
  `elapsed=313.8s`, peak `19.71 GiB`; all floats finite; `stat_clamped_ratio=0`.
- Artifacts:
  - `gradprobe_step500.json/.log`
  - `gradprobe_step500_smoke.json/.log`
  - preflight checkpoint `/data/lurui/work_dirs/stageB_v6_stageAmax_max_v8_preflight500_20261226/ckpts/step500.pth`.

## Preflight health (iter 50 → 450)

- Loss finite throughout, no NaNGuard skip; `stat_clamped_ratio=0`, KL clamp 0.
- Memory `~21.1 GiB`, time `~2.65 s/iter`; `grad_norm` 16–24.
- SGCB/DKP repair: `sgcb_gate_pos_mean 0.509 → 0.335`,
  `gate_pos_active_ratio=1.0`, `gate_saturated=0`, `logvar_pos_mean`
  `-0.04 → -1.28`, `logvar_floor_ratio 0 → 0.55`, `keypoint_clip_ratio
  0.137 → 0.084`.  Compared with old PathC/IGDR (`gate_all ~0.012`,
  `pos ~0.10`, `pos active 45–58%`, `logvar -4.7/-6 floor 13–15%`,
  `loss_sgcb_nll -0.66`), the v8 gate is open and the NLL is bounded
  (`loss_sgcb_nll -0.12`).
- `prior_readout`: normalized evidence stays `~5247` RMS; `cls_res_abs_mean`
  `.005 → .051` (old IGDR `.299`, old PathC `.055`), capped ratio ~0.
- History consumer: `history_gate_abs_mean .004 → .068`,
  `active_ratio .0003 → .225`, `saturated .0007`, `residual_norm` 1,034
  (reliability mean `.519`).
- aligned prior: `sgcb_readout` gate bypass is active by design; gate stats
  are zero, reliability mean `.523`, `s_norm_rms=1.0` (no scale drift;
  `s_raw_norm ~16.0k`).
- IGDR: support ratio `.014 → .026`, supported gate mean `.521`, gate std
  `.026–.032`, `delta_rel_norm .008 → .142`, gamma/beta deltas active.
- Prior uncertainty: raw logstd mean `.44 → .279`; `prior_std .949 >
  posterior_std .921` (margin `.028`), reliability mean `.52`.

## Effective weights under audit

Inherited from Max v6 (no v8 weight changes):

- `forecast_occ.loss_weight = 1.8`
- `posterior_occ.loss_weight = 0.9`
- `prior_occ.loss_weight = 0.5`
- `kl_beta_dyn = 0.225`, `kl_beta_rep = 0.0225`
- `prior_logstd_calib_weight = 0.04`, target `0.05`, beta `10`
- `history_consumer.gate_scale = 0.5`, `reliability_mode='prior_logstd'`
- `aligned_prior_consumer.mode='sgcb_readout'`, `gate_scale=0.5`
  (gate bypass in `sgcb_readout`; `aligned_prior_gate` is therefore unused)
- `sgcb.loss_gate_weight=0.0`, `loss_nll_weight=0.05`,
  `logvar_min=-2`, `logvar_max=2`, `logvar_reg=0.01`,
  `gate_init_bias=0.0`
- `prior_readout.input_norm='channel_rms'`
- `use_igdr=True`

## Gradient attribution (8-batch medians)

`aux = L_KL + L_forecast + L_post_recon + L_prior_recon + L_props_latter`;
`L_prior_logstd_calib` is separate. Ratios below are sum-of-term-norm /
`L_det_box` norm for the same module (same convention as §405).

| module | Max v8 det_box grad | Max v8 aux/det | Max v6 epoch2 aux/det |
|---|---:|---:|---:|
| output_proj | 0.5029 | 4.62% | 1.60% |
| transition | 0.3708 | 18.17% | 11.56% |
| posterior_mu | 0.9372 | 30.15% | 23.10% |
| posterior_logstd | 0.03842 | 18.06% | 19.31% |
| encoder | 1.2653 | 25.66% | 18.00% |
| prior_mu | 0.02386 | 36.26% | 20.40% |
| prior_logstd | 0.005197 | 113.13% | 27.33% (`0.01448` det) |
| history_gate | 0.09092 | 6.27% | 1.56% (`0.06523` det) |
| prior_readout | 7.5533 | 0% (det-only) | 1.452 |
| aligned_prior_readout | 0.02493 | 0% (det-only) | 0.004455 |
| aligned_prior_gate | 0 (bypass) | n/a | 0.009387 |
| rssm_all | 1.9677 | 47.81% | 30.78% |

- `L_det_box` rssm_all median `1.9677`; `L_det_sgcb` rssm_all `0.3544`.
- Per-term `rssm_all` / `L_det_box` ratios: KL `6.79%`, forecast `11.58%`,
  post_recon `19.25%`, prior_recon `3.85%`, props_latter `5.38%`,
  prior_logstd_calib `1.03%`; props_former `0%` (sanity, pre-fusion).
- `prior_mu`: det/KL `4.82x`, det/prior_recon `8.33x`.
- `prior_logstd`: det/KL `2.62x`, det/prior_recon `1.66x`; detection
  gradient is alive at `.00520`, vs step500 references `1.88e-3`
  (balance8 Max v2) and `7.56e-6` (v6 AB), though below v6 epoch2 `.01448`.
- `L_prior_logstd_calib` rssm_all gradient `0.01933`, reaching transition
  `0.00763`, encoder `0.00538`, posterior_mu `0.00901`, prior_logstd
  `0.00184`; shared h_t graph is active and not isolated to the head.
- `history_gate` det grad `.09092` (1.39x v6 epoch2; 0.78x v6 step500).
- `prior_readout` det grad `7.553` (5.2x v6 epoch2); `aligned_prior_readout`
  `.02493` (5.6x v6 epoch2); both detection consumers are alive.
- `aligned_prior_gate` is exactly 0 because v7 deliberately bypasses the
  saturated gate in `sgcb_readout`; this is intentional, not a dead path.

## Mechanism / uncertainty stats (audit medians)

- `stat_kl_raw_mean = 0.1661`, `stat_kl_effective_mean = 0.04111`,
  `stat_clamped_ratio = 0.0` (raw == effective because free_nats=0).
- `stat_prior_std = 0.9485`, `stat_posterior_std = 0.9193` (margin `.0292`);
  raw prior logstd mean `.2750`, raw>target `.539`, reliability mean `.523`.
- `stat_arch_history_gate_abs_mean .0732`, `active_ratio .2623`,
  `saturated_ratio .00068`, `residual_norm 975.5`, reliability mean `.5185`.
- `stat_arch_aligned_prior_reliability_mean .5230`, `std .0194`;
  `s_norm_rms 1.0`; `s_raw_norm 16,013`.
- `stat_arch_prior_readout_cls_res_abs_mean .0790`, `max .785`,
  `capped_ratio 6.4e-6`; bbox mean `.0105`, raw max `.752` vs capped max
  `.249` (caps active only at rare tail). Evidence normalized norm `~5248`.
- `stat_arch_sgcb_gate_pos_mean .3720`, `gate_pos_active_ratio 1.0`,
  `gate_all_mean .4183`, `logvar_pos_mean -1.383`, `logvar_pos_floor_ratio
  .571`, `keypoint_clip_ratio .0956`.
- `stat_arch_igdr_support_ratio .0192`, `gate_mean_supported .5263`,
  `gate_std_supported .0291`, `delta_rel_norm .148`.

## Verdict

**Keep all loss weights unchanged; no restart/hot edit is required.**

- All high-level RSSM paths remain detection-dominant or comfortably
  nonzero; `rssm_all` aux/det `47.81%` is below 50% and lower than the
  step500 references after accounting for the stronger `prior_readout`
  and alive `prior_logstd` path.
- SGCB/DKP, IGDR, `prior_readout` normalization and history-consumer
  repairs are all active in the audit; no dead gate/gradient path except
  the intentional `aligned_prior_gate` bypass.
- Residual watch items (not weight errors):
  1. `prior_logstd` aux/det is `113%` at step500 because detection
     gradient is still early; detection-gradient magnitude is already
     2.8x the balance8 Max v2 step500 reference.  Monitor ep1/ep2; if
     `prior_logstd` detection gradient drops or KL/recon dominates after
     training, revisit calibration weight, but do not change now.
  2. SGCB positive logvar sits at the new `-2` floor for ~57% of
     positives (down from old `-6` collapse 13–15% with `loss -0.66`);
     gate is open (`active=1.0`) and NLL is bounded (`loss ~ -0.126`).
     Keep as bounded heteroscedastic behavior; no extra weight change.
  3. `prior_readout` cls residual mean `.079` is within the PathC
     reference range (old IGDR `.299`); RMS normalization removed the
     scale drift.
