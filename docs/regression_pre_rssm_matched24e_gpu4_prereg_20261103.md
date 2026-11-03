# Matched pre-RSSM geometry retraining screen (GPU4, 2026-11-03)

Status: **FROZEN BEFORE TRAINING**

## Question

The eval-only counterfactual in §198 established that deployed bbox/direction
weights strongly depend on the RSSM-fused BEV, but that inference-time routing
to pre-RSSM BEV is off-distribution. This run asks the causal follow-up:

> If bbox regression and direction classification are trained on pre-RSSM BEV
> from the beginning, while classification and quality remain on RSSM-fused
> BEV, does raw Car/Truck geometry and AP recover?

## Fixed recipe

- Base: corrected N3/BPTT0/no2d/noIGDR RSSM, seed0, 24-epoch cosine schedule.
- Pretrained initialization: `checkpoints/pretrained_tj4d.pth`, identical to
  the matched N3/BPTT0 baseline seed0 run.
- Data: unchanged TJ4D train/val, sequence length 3, BPTT0, same augmentations.
- Model delta: `train_regression_from_pre_rssm=True` and
  `pts_bbox_head.allow_train_reg_feats=True`.
  - classification: RSSM-fused BEV;
  - IoU quality: RSSM-fused BEV;
  - bbox regression: pre-RSSM BEV;
  - direction classification: pre-RSSM BEV.
- No new parameters, losses, KL changes, NMS changes, or output-budget changes.
- GPU: physical GPU4 only, one process. Samples per GPU remain 2 and gradient
  accumulation is 6, matching the reference effective batch
  `3 GPUs × 2 samples × 2 accumulation = 12`.
- Seed 0, deterministic, anomaly detection off.

The single-GPU accumulation path is a matched-batch proxy, not byte-identical
DDP replay. The comparison is therefore paired at the same data/recipe/epoch,
with this implementation difference reported explicitly.

## Early screen and reference

The early gate is evaluated at ep14 because the matched reference checkpoint
exists at ep14. Reference seed0 ep14 values are:

| metric | reference ep14 |
|---|---:|
| Overall 3D moderate | 37.8114 |
| Overall BEV moderate | 45.5156 |
| Overall 2D moderate | 46.9757 |
| Car 3D moderate strict | 51.2101 |
| Truck 3D moderate strict | 23.3499 |
| Pedestrian 3D moderate loose | 28.5431 |
| Cyclist 3D moderate loose | 48.1425 |

Training continues through ep14 without checkpoint selection. No intermediate
epoch is chosen by AP.

## Mechanism gates at ep14

Using the same fixed-val candidate audit protocol as §198:

1. Raw Car and raw Truck moderate coverage are each non-negative versus the
   reference ep14 checkpoint; at least one improves by **+1.0 pp**.
2. Official-style final Car+Truck matched TP is non-negative; at least one of
   Car/Truck improves by **+10 TP**.
3. The same audit must pass deployment-output parity and finite-output checks.

## AP gates at ep14

1. Overall 3D moderate is at least **+0.20** over reference ep14.
2. Car and Truck 3D moderate strict are both non-negative; their sum is at
   least **+0.50** over reference ep14.
3. Pedestrian and Cyclist 3D moderate loose each fall by no more than **0.50**.
4. Overall 2D moderate falls by no more than **0.50**.

## Decision mapping

- `PASS`: continue the same run to ep24 and evaluate the final 24-epoch gates
  against the matched reference ep24. Do not add new modules.
- `MECHANISM_ONLY`: stop. Geometry routing works but AP does not; investigate
  NMS/top-k mediation using the same checkpoint only.
- `AP_ONLY`: stop. Treat as unstable and require a separately preregistered
  matched replication.
- `FAIL`: stop and close the train-time pre-RSSM geometry route.

Final ep24 continuation gate, if reached:

- Overall 3D moderate at least **+0.30** over the matched reference ep24;
- Car and Truck strict both non-negative, at least one at **+0.30**;
- no Ped/Cyc loose or Overall 2D drop greater than **0.50**;
- mechanism gates repeated on the ep24 checkpoint.

## Stop conditions

- No hyperparameter sweep, alpha sweep, KL/sampling change, extra head, or
  seed1/2 before an ep24 PASS.
- If ep14 fails, stop at ep14 and record the negative result.
- This run cannot claim deployability unless both ep14 and ep24 gates pass.
