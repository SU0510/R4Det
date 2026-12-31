# balance8 StageB v6-readout Max v2 snapshot notes (2026-12-25)

Base: `r4det_stageB_v6_balance8_max_20261225` (same SNAPSHOT_BASE
`28bb5b32838a726ff97091e2808acf405210016e` and same freshness exemptions),
plus the prior_logstd calibration patch below.

## Prior_logstd calibration patch

- `mmdet3d/models/fusion_layers/rssm_fusion.py`
  - `prior_occ.prior_logstd_calib_weight` (default 0.0),
    `prior_logstd_calib_target` (default +0.05),
    `prior_logstd_calib_beta` (default 10.0) parsed in
    `MotionAlignedRSSMFusion.__init__`.
  - Added `MotionAlignedRSSMFusion.prior_logstd_calib_loss(logstd_p)`:
    one-sided raw logstd hinge `softplus(beta*(raw-target))/beta` mean.
    At raw=+0.05 the soft upper bound gives effective std ~0.954
    (StageA balance8 prior_std ~0.953; stays above posterior ~0.936).
  - Added raw diagnostic keys in `kl_loss` stats:
    `stat_arch_prior_logstd_raw_mean`,
    `stat_arch_prior_logstd_raw_gt0_ratio`,
    `stat_arch_prior_logstd_raw_gt_target_ratio`.
  - Added `reliability_std` / `reliability_max` to aligned-prior stats.
- `mmdet3d/models/detectors/R4Det.py`
  - Computes `loss_rssm_prior_logstd_calib` from raw
    `_prior_recon_logstd` with the same `_curr_valid` mask as prior recon.
  - Propagates it through feature dict and adds it to the training loss dict.
  - No new parameters/state_dict keys; balance8 StageA checkpoint loads
    unchanged (prior_occ head shapes 768 / 512 preserved).
- New config:
  `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_max_v2_18e.py`
  sets `prior_logstd_calib_weight=0.02`, target `0.05`, beta `10.0`.
  All other StageB losses / architecture flags unchanged from v1.
  (First 500-iter preflight at weight=0.003 showed raw mean .429->.407,
  raw >target 85%->84.4%, but prior_std .972->.980; gradient probe showed
  hinge gradient 0.00062 vs prior_recon 0.00263 / KL 0.00133 and L_det
  prior_logstd grad 0.00259 vs old 1.9e-6.  Weight raised to 0.02 for
  the second preflight so the hinge dominates the logstd gradient.)
