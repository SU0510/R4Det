# Regression-only RSSM counterfactual preregistration (2026-11-03)

## Question

Does the deployed RSSM-fused BEV help or hurt the bbox/direction readout?

This experiment separates two paths at inference:

- **A, reference:** RSSM-fused BEV drives classification, IoU quality, bbox
  regression, and direction classification.
- **B, counterfactual:** RSSM-fused BEV drives classification and IoU quality;
  pre-RSSM BEV drives bbox regression and direction classification.

The hypothesis under test is: *the global RSSM residual is polluting an
otherwise cleaner geometry readout.*

## Fixed protocol

- Checkpoint: corrected N3/BPTT0/no2d/noIGDR RSSM producer seed0 ep24.
- Data: complete TJ4D validation split, 2040 frames.
- GPUs: physical 5/6/7 only.
- Learned weights, anchors, scores, `nms_pre`, NMS, and `max_num` are unchanged.
- No new parameters or modules. The routing switch is eval-only and defaults
  off.
- Classification must be bit-identical to the fused reference. Bbox and
  direction outputs must reduce exactly to their pre-RSSM-only readout when the
  switch is enabled.
- Deployment-output parity, finite outputs, and identical model-state digests
  before/after are required.

## Measurements

1. Safe candidate coverage at raw, top-k, after-NMS, and final stages.
2. Official-style one-to-one TP at pre-NMS, after-NMS, and final stages.
3. Official AP, using a same-protocol baseline replay from the current source.
4. Best-candidate component errors: xy, x, y, bottom-z, width, length, height,
   yaw modulo pi, and maximum IoU.

## Decision rule

- **Pollution supported:** raw Car/Truck/mid-range coverage, TP, and AP recover
  when regression is routed pre-RSSM.
- **Pollution rejected:** geometry does not recover. In particular, a decisive
  collapse shows that the deployed geometry path depends on the RSSM-fused
  representation.
- **Ranking-only effect:** raw geometry is stable but final metrics move.

This is a mechanism audit, not a deployable model comparison. The deployed
`conv_reg` and `conv_dir_cls` weights were trained on fused BEV, so the
pre-RSSM route is off-distribution. A no-recovery result therefore must not be
written as proof that the RSSM latent contains no geometry information.

## Stop condition

If pollution is rejected, do not implement a geometry carrier yet. Move to the
candidate-level geometry probe: local candidate feature, local feature plus
RSSM `h/z`, and local feature plus matched GRU state. A carrier is justified
only if the state-conditioned probe improves decoded IoU and threshold crossing.

Implementation source: `a2a9b637a2233bbfff8c0a557e772575c38bd23e`.

## Post-execution amendment (2026-11-03)

The original decision rule above is retained for auditability, but its causal
claim is invalid as written. The deployed `conv_reg` and `conv_dir_cls` were
trained only on RSSM-fused BEV. Routing pre-RSSM BEV at inference is a
train/inference distribution shift, so a no-recovery result cannot reject the
pollution hypothesis. The valid conclusion is:

> **DEPENDENCE_CONFIRMED / POLLUTION_UNRESOLVED**

This experiment can establish that deployed geometry depends on the fused
representation. It cannot establish whether training geometry directly on the
pre-RSSM representation would be better or worse. The next step remains the
candidate-level geometry probe; no geometry carrier follows from this result
alone.
