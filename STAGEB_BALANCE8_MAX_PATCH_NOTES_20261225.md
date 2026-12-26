# balance8 StageB v6-readout Max snapshot notes (2026-12-25)

Base snapshot: copied from `r4det_stageB_v6_balance8_20261224`
(`SNAPSHOT_BASE=28bb5b32838a726ff97091e2808acf405210016e`).
Old snapshot was verified byte-identical to commit `28bb5b3` for
`mmdet3d/models/detectors/R4Det.py`,
`mmdet3d/models/fusion_layers/rssm_fusion.py`, and
`me_rssm/sgcb/sgcb_head.py`.

This is a **balance8 StageA-initialized StageB** snapshot, not StageA-Max.
StageA-only changes are intentionally excluded. Selected StageB/shared
patches ported:

1. Commit `0caf41f` (StageB/current-frame hunks only):
   - R4Det current-frame RSSM aux losses masked by last-history validity;
   - RSSM current-frame KL masked by `sample_valid`;
   - SGCB aligned-prior evidence: per-channel `prior_logstd` reliability,
     `aligned_prior_gate` active in `sgcb_readout` (`s_evidence*(1+gate)`),
     gate diagnostic stats.
2. Commit `53e114f`:
   - invalid-history samples zero `history_consumer` residual and
     aligned-prior SGCB evidence, keeping current-observation fallback.
3. Shared smooth upper logstd bound (final softplus version from
   `a216d01`/`2693555`):
   - `_bound_logstd_upper_soft` applied in both RSSM classes'
     `_constrained_logstd`, base `kl_loss`, and `BalancedPredictiveRSSMFusion`
     KL path.
4. Commit `b1d77cc`:
   - aligned-prior `bev_residual` reliability routes raw logstd through
     `_constrained_logstd` before clamping.
5. New config:
   - `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_max_18e.py`
     (fresh 18e, `load_from=balance8 StageA epoch_3.pth`, `resume_from=None`,
     `history_consumer.gate_scale=0.5`, balance8 arch flags from
     `balance8init_3e.py`, StageB v6 loss weights unchanged).

Explicitly excluded StageA-Max changes: H1 strict-history supervision
(`b9bdd20`/`83023ff`/`23facf4` and `cdfab8e` checkpoint wrapper), StageA H2
rollout weights, and StageA-Max loss-weight changes (`2693555` config side:
forecast 1.5 / posterior 1.85 / prior 0.65 / prior RCS 2.0). The soft logstd
constraint is shared RSSM code required for the StageB prior_logstd /
reliability stage, not a StageA loss/architecture change.

Freshness guard: main commits after base touching `me_rssm/mmdet3d` are
exempted via `--allow-stale` in the new GPU7 unit; the exemption list must be
recorded in `docs/training_runs_full.md`.
