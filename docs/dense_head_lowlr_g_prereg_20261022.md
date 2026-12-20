# Dense-head low-learning-rate matched G preregistration

- Date: 2026-10-22 UTC
- Predecessor: completed low-lr C0 calibration, `docs/training_runs_full.md` §144
- C0 reference: `/data/lurui/work_dirs/dense_head_lowlr_c0_2e_20261022/epoch_2.pth`
- Source commit: the same `0035b4bc956cc5619ce008f11a4c48dcf00ba0f5` tree used by C0
- Experiment code base: `a502959a6b1169b0428ec7c4a7e20e139d49bd5c`
- Source checkpoint: `/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth`
- Source checkpoint SHA256: `45722f38fb19f6d49a39eafb7c384862ef1435b902c43219a007a9c4a1113fe1`
- Config: `configs/r4det/TJ4D-R4Det_dense_head_g_legacy_geomfix_lowlr_matched_20261022.py`
- GPU: 4, single card; seed 0, deterministic, anomaly off

## Question

Under the C0 schedule that retained the fresh source solution, does geometry
package G improve the fixed dense-head geometry enough to remain a candidate
for a longer matched run, without paying a material Overall or per-class AP
regression?

This is a two-epoch calibration, not a convergence result. It does not by
itself justify Q fitting or a paper-level AP claim.

## Fixed contract

Relative to low-lr C0, only the G research variables change:

1. the anchor generator samples the real `[C,y,x]` 216 x 248 feature grid;
2. differentiable decoded rotated-3D IoU is added while encoded SmoothL1 stays;
3. bottom-z remains explicit and converted to center-z only inside the loss.

Keep unchanged: source checkpoint, dense-head-only producer freeze, data,
augmentation, assignment, anchor sizes/slots/rotations/class mapping, seed,
deterministic mode, validation data, metric definitions, `lr=2e-5`,
`max_epochs=2`, and `cumulative_iters=6`.

## Predeclared C0 reference

Use the completed C0 run, actual span ep1-2 (`n=2`):

- interval mean: Overall `37.0969`; Car strict `40.9726`; Truck strict
  `29.7155`; Cyclist strict `22.2813`; Pedestrian loose `31.0193`;
- all-validation peaks: Overall `37.3278 @ ep2`; Car `41.0655 @ ep2`;
  Truck `29.8076 @ ep2`; Cyclist `22.5697 @ ep2`;
  Pedestrian loose `31.4718 @ ep2`;
- best saved: `epoch_2.pth`, evaluated at ep2.

The primary G-C0 comparison is the equally weighted ep1-2 interval mean.
Peak and best-saved values are reported separately and cannot replace it.

## Runtime gate

Both epochs must satisfy all of the following:

1. validation completes on 2040 frames per epoch;
2. runtime receipt reports `completed`, `exit_code=0`, and
   `detect_anomaly_effective=false`;
3. no missing trainable head weight, non-finite loss, CUDA error, OOM, or
   traceback;
4. the best checkpoint exists and loads under the recorded config.

Failure at this level stops the chain. Do not hot-change the loss weight,
anchor grid, or learning rate in the same work directory.

## Geometry candidate gate

All comparisons below use `G - C0` on the ep1-2 interval mean.

Pass requires all three:

1. Overall 3D moderate is no more than `0.30` points below C0.
2. None of Car strict, Truck strict, Cyclist strict, or Pedestrian loose is
   more than `1.00` point below C0.
3. At least one efficacy signal is present:
   - Overall is at least `+0.30` above C0; or
   - at least one of Car/Truck/Cyclist strict is at least `+0.50` above C0;
     or
   - Pedestrian loose is at least `+1.00` above C0.

Outcomes are interpreted as follows:

- gate fail: reject this short G configuration and do not start Q;
- safety-only pass without efficacy signal: treat G as neutral, do not start Q,
  and diagnose which geometry term failed to act;
- full pass: retain G as the geometry candidate and preregister a longer
  matched G run before making any AP or Q claim.

## Reporting

Record the full per-epoch curve, actual span and sample count, interval means,
all-validation peak with epoch, best saved with epoch, per-class AP, exact
G-C0 deltas, runtime receipt, config/source/checkpoint SHA256, and a mechanism
discussion of anchor assignment, decoded geometry loss, and failure modes.
