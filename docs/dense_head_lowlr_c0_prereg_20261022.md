# Dense-head C0 low-learning-rate calibration preregistration

- Date: 2026-10-22 UTC
- Source commit: `a502959a6b1169b0428ec7c4a7e20e139d49bd5c`
- Source tree: `817ce3d3351aacc5dd7a73531ea174bdacf9dd63`
- Source checkpoint: `/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth`
- Source checkpoint SHA256: `45722f38fb19f6d49a39eafb7c384862ef1435b902c43219a007a9c4a1113fe1`
- Config: `configs/r4det/TJ4D-R4Det_dense_head_c0_lowlr_calibration_20261022.py`
- GPU: 4 (single card; GPUs 5/6/7 were occupied by the N3 BPTT1 run)
- Seed: 0, deterministic, anomaly off

## Question

Does a lower learning rate and shorter cosine horizon update only the existing
dense head without moving the mature source solution outside a small,
predeclared retention band?

## Fixed contract

- Only `max_epochs` and learning rate change relative to the prior C0 protocol:
  `1.5e-4 x 4e` becomes `2e-5 x 2e`.
- Keep `GradientCumulativeOptimizerHook cumulative_iters=6` to preserve the
  effective batch and optimizer-step count semantics of the prior C0/G pair.
- Keep the same source checkpoint, `dense_head_only=True` producer freeze,
  anchor generator, assignment, encoded SmoothL1, seed, deterministic mode,
  validation data, and metric definitions.
- Do not start G in parallel. G remains blocked until this C0 arm passes.

## Source reference

A fresh source `epoch_16` evaluation must be run under the same current source
commit and single-GPU test protocol before training starts. Historical
reference values are context only: Overall 3D moderate `42.1124`, Car strict
`52.1764`, Truck strict `32.1398`, Cyc strict `26.5527`, Ped loose `32.2541`.
The fresh measured source value is the denominator for this calibration; the
historical and fresh values must both be recorded and must not be mixed.

## Pass gate

C0 passes only if all conditions hold for the best saved epoch over the actual
two-epoch span:

1. Overall 3D moderate is no more than `0.30` points below the fresh source
   reference.
2. None of Car 3D moderate strict, Truck 3D moderate strict, Cyclist 3D
   moderate strict, or Pedestrian 3D moderate loose is more than `1.00` point
   below its fresh source reference.
3. Both epoch validations complete on 2040 frames and the runtime receipts
   report `completed`, `exit_code=0`, `detect_anomaly_effective=false`.
4. No missing trainable head weight, non-finite loss, CUDA error, OOM, or
   traceback occurs.
5. The best checkpoint is present on disk and loadable by the recorded config.

Failure stops the chain. Do not run G, try another learning rate in the same
work directory, or reinterpret the gate post hoc.

## Reporting

After completion, record the full per-epoch curve, actual horizon and sample
count, interval mean, all-validation peak with epoch, best saved with epoch,
per-class metrics, source-minus-C0 deltas, runtime facts, and checkpoint SHA256.
