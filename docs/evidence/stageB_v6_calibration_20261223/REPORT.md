# Stage B v6 restored-semantics gradient calibration (2026-12-23, GPU7)

- **Config**: `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v6_readout_3e.py`
  (Stage A v5d-AB `epoch_3.pth`; `use_prior_sample=True`, `use_logstd=True`,
  `prior_occ.checkpoint=True`, `history_consumer.checkpoint=True`,
  `aligned_prior_consumer.mode='sgcb_readout'`).
- **Device**: GPU7 UUID `GPU-a29849fe-add2-351c-878e-b6b103bb091e`; seed 0;
  deterministic; no optimizer state persisted.
- **Method**: 500-iter real-optimizer decay probe (`accum=6`, config optimizer,
  peak `21.45 GiB`) + 8-batch step0/300/500 per-loss gradient attribution.
  Step0 attribution completed before the decay run; step300/step500 probes
  used the saved `step300.pth` / `step500.pth` checkpoints.

## Artifacts

- Raw step0 probe: `/data/lurui/work_dirs/stageB_v6_readout_seed0_gpu7_20261223_r3/gradprobe_step0.json`
- Raw decay JSON / log: `/data/lurui/work_dirs/stageB_v6_readout_calib_20261223/v6_decay500.json`, `v6_decay500.log`
- Raw step300/500 probes: `/data/lurui/work_dirs/stageB_v6_readout_calib_20261223/gradprobe_step{300,500}.json`
- Checkpoints: `/data/lurui/work_dirs/stageB_v6_readout_calib_20261223/ckpts/step{0,300,500}.pth`
- Prior PathC r2 reference: `/data/lurui/work_dirs/stageB_paths_calib_r2_20261220/`

## Loss-weight decision

Keep the existing weights unchanged:
`forecast_occ.loss_weight=1.8`, `posterior_occ.loss_weight=0.9`,
`prior_occ.loss_weight=0.5`, `kl_beta_dyn=0.225`, `kl_beta_rep=0.0225`.

Under restored AB semantics the step500 auxiliary/detection shares are in the
useful range and the new supervision paths are live. No unverified weight
change is applied before the formal 3-epoch run.

## Gradient-share evolution (`L_det_box` baseline, median over 8 batches)

| module | step0 aux/det | step300 aux/det | step500 aux/det |
|---|---:|---:|---:|
| transition | 12.53% | 22.87% | 16.72% |
| posterior_mu | 7.65% | 20.24% | 18.82% |
| posterior_logstd | 3.35% | 10.50% | 10.31% |
| encoder | 7.70% | 19.60% | 16.52% |
| history_gate | 0.88% | 5.38% | 4.13% |

`aux/det` is the sum of `L_forecast`, `L_post_recon`, `L_prior_recon`, `L_KL`,
and `L_props_latter` normalized by `L_det_box` for the same module.
`rssm_all` KL share of `L_det_box` is `0.86% -> 3.81% -> 2.05%`; the KL clamp
ratio is `0` throughout the 500-iter decay.

## Key mechanism checks at step500

- `prior_mu`: detection `0.07347`, KL `0.005835`, `prior_recon` `0.002475`;
  detection/KL = `12.6x` (nonzero detection consumer, KL still alive).
- `prior_logstd`: direct `prior_recon` gradient `0.002979`, KL `0.000908`
  (`3.3x` from reconstruction), detection `7.56e-6`; direct logstd supervision
  is active.
- `prior_readout`: detection gradient `11.79`; `aligned_prior_readout` detection
  gradient `0.06154` (nonzero).
- `history_gate`: detection gradient `0.3267`; gate abs-mean `0.128`,
  saturated ratio `1.1e-4`, active ratio `0.523`; no gate saturation.
- `aligned_prior_gate` has zero detection gradient in this arm by construction:
  `sgcb_readout` mode uses `aligned_prior_evidence` (readout + reliability +
  consistency), not `_ReliabilityGate` (bev_residual mode only).
- Decay window step400-499 medians: KL raw `0.1313`, posterior std `0.946`,
  prior std `0.987`; all losses finite.

## Comparison to prior PathC r2 calibration (same weights)

At step500, old PathC had auxiliary/detection shares transition `41.37%`,
posterior_mu `30.61%`, encoder `25.36%`, logstd `13.82%`, and `prior_logstd`
had no direct `prior_recon` gradient. New v6 is more detection-dominant but
retains nonzero prior/logstd/readout gradients; the absolute `L_det_box`
gradient on `rssm_all` is `1.964` vs old PathC `1.412`. The remaining watch
item is `posterior_logstd` detection/KL (~79x at step500); it is no longer
KL-only because `L_post_recon` contributes directly.

## Next step

The restored-semantics config passes calibration; launch the formal Stage B
v6 3-epoch run from the calibrated configuration on GPU7 after recutting the
source snapshot to the current main commit.
