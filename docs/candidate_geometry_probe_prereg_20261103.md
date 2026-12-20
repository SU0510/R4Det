# Candidate-level RSSM/GRU geometry probe preregistration (2026-11-03)

## Question

After the failed causal interpretation of same-checkpoint branch switching,
test whether candidate-local temporal state adds usable 3D geometry
information:

- P0: pre-temporal local BEV feature + candidate geometry descriptor.
- P1: P0 + RSSM deterministic and stochastic state `[h_i, z_i]`.
- P2: P0 + matched GRU recurrent feature `prev_feat_i`.

The probe is fitted on training frames only and evaluated on held-out
validation frames. No detector parameter is updated.

## Fixed protocol

- Producer: corrected N3/BPTT0/no2d/noIGDR seed0 ep24 checkpoints.
- Architectures: RSSM and matched temporal GRU.
- Fit frames: 1000 current frames selected by deterministic uniform stride
  over `TJ4D_infos_train.pkl`; training pipeline replaced by the validation
  pipeline so probe fitting sees no random augmentation.
- Validation: all 2040 TJ4D validation frames.
- Candidate mapping: anchor flat index `i` maps to BEV cell
  `(i // num_anchors) // W, (i // num_anchors) % W`; local state is sampled
  at that cell.
- Candidate pool per GT: class-compatible anchors within 12 m BEV distance and
  4 m z distance; select the top 16 by decoded raw 3D IoU against that GT.
  Selection does not read RSSM/GRU state.
- Fit rows require raw IoU in `[0.02, threshold + 0.10]`, where threshold is
  0.25 for Ped/Cyc and 0.50 for Car/Truck.
- Target: 8-D residual `[dx, dy, dz, log(w_gt/w), log(l_gt/l),
  log(h_gt/h), sin(dyaw), cos(dyaw)]`.
- Probe: `StandardScaler` plus multi-output `RidgeCV` over
  `alpha=[0.1, 1, 10, 100]`, 3-fold CV on fit frames only.
- Controls: P0; P1 with spatially shifted RSSM state; P2 with matched GRU
  recurrent feature. State vectors are detached and never train the detector.

## Metrics

- Residual RMSE and MAE per geometry component.
- Decoded 3D IoU before and after correction.
- Mean IoU delta and candidate-improved fraction.
- Crossing: `IoU < tau -> corrected IoU >= tau`, reported separately from
  regressions above the threshold.
- Overall, Pedestrian, Cyclist, Car, Truck, near/mid/far, and candidates that
  are just below threshold.

## Gate

The RSSM state probe advances only if all hold on held-out validation:

1. P1 beats P0 on mean decoded IoU by at least `+0.010` absolute.
2. P1 beats the spatially shifted RSSM-state control.
3. Car and Truck decoded-IoU deltas over P0 are each non-negative.
4. P1 produces positive net threshold crossings for the overall pool.
5. P1's incremental decoded-IoU uplift is not worse than P2's GRU-state uplift.

Latent MSE alone, residual MSE alone, a single class, or `IoU >= tau`
crossings without reporting regressions above threshold are insufficient.

## Stop and escalation

- If P1 fails, do not implement a geometry carrier. First decide whether to
  improve state content/alignment or close the RSSM-geometry line.
- If P1 passes, run the same probe on producer seeds 1 and 2 before any network
  change. A geometry carrier remains a separate preregistered experiment with
  zero initialization, bbox-regression-only routing, and matched RSSM/GRU arms.
- No KL, sampling, prior, NMS, top-k, hidden-size, or epoch sweep is allowed in
  this stage.

Source baseline before implementation: `c61c02d`.
