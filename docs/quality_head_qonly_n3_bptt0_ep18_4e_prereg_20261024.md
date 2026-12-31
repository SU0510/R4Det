# Q-only matched corrected-dataflow 4e stability preregistration (2026-10-24)

## Question

After the 2e Q-only screen reproduced on seed0 (`+0.4549`) and seed1
(`+0.4520`), does the same Q-only ranking mechanism retain its gain when the
training recipe is extended from two to four epochs?

This is a **4e-recipe stability screen**, not a lossless continuation of the
saved 2e checkpoint. The cosine schedule spans four epochs, so the trajectory
before epoch 4 is not expected to reproduce the two-epoch run exactly.

## Fixed provenance

- Producer work_dir:
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022`
- Producer source commit: `b403963099c1f092c95182bc72bbdde9c85e83f1`
- Required dataflow-repair ancestor: `a502959`
- Producer checkpoint: `epoch_18.pth`
- Checkpoint SHA256:
  `dcbbd876afbd826fcb8c924640aff6b5283eb66f2b0eef3df4ffd854c1888129`
- 2e config:
  `configs/r4det/TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep18_2e_20261024.py`
- 2e config SHA256:
  `d4a5feeaefd05204058eeb8e7cfd52fa1db8f6ff19a2efa7347085af8ecb5ed3`
- 4e config:
  `configs/r4det/TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep18_4e_20261024.py`
- 4e config is a byte-for-byte copy of the 2e config except
  `max_epochs = 2 -> 4`.
- 2e seed evidence:
  `docs/evidence/quality_head_qonly_n3_bptt0_ep18_20261024.json` and
  `docs/evidence/quality_head_qonly_n3_bptt0_ep18_seed1_20261024.json`

`epoch_18` remains the fixed best-saved producer point. No checkpoint may be
changed after seeing 4e results.

## Unique variable and training protocol

- **Unique variable:** training budget/recipe changes from 2 to 4 epochs. The
  cosine schedule therefore decays across four epochs instead of two.
- Seed remains 0. Producer, data, code path, Q architecture, target, sampling,
  frozen modules, optimizer, learning rate, deterministic mode and evaluation
  parameters remain fixed.
- GPU4 only; single process; anomaly detection off.
- Only `pts_bbox_head.conv_iou.weight` and `.bias` are trainable (12,336
  parameters); all other modules are frozen and eval.
- New work_dir:
  `/data/lurui/work_dirs/quality_head_qonly_n3_bptt0_ep18_4e_seed0_20261024`
- Checkpoint interval remains one epoch.

## Required preflight

1. Commit the 4e config and this preregistration before launch.
2. Confirm GPU4 is free; do not touch GPU5/6/7.
3. Confirm the 4e/2e config diff is exactly the `max_epochs` assignment.
4. Confirm the producer checkpoint hash and dataflow provenance above.
5. Reuse the passed Q-only freeze/contract preflight.
6. Q loss/gradient must be finite; Q-off/Q-on outputs must be finite and Q-on
   must change ranking through the declared pre-topK/NMS path.
7. No gate, weight, checkpoint or epoch may be changed after launch.

## Evaluation protocol

- Same 2040 validation frames, deterministic, `samples_per_gpu=4`,
  `workers_per_gpu=2`.
- Training-validation Q-on curve is reported for epochs 1--4.
- Independent evaluation is fixed to **epoch 4**: Q-off and Q-on.
- Epoch 4 Q-off must reproduce the producer ep18 Q-off result exactly across all
  81 metrics before Q-on is interpreted. The fixed producer Q-off result SHA256
  is `508a42af9c144b6da35104e8a551f3cbaaed0c03b041c3fcf9c46a1aa2a7b19c`.
- Report all 81 metrics; no best-epoch or checkpoint selection.
- The seed0/seed1 2e endpoints are descriptive references only because the 4e
  cosine schedule differs.

## Primary stability gate (fixed before results)

Epoch 4 independently passes only if all conditions hold:

1. Overall 3D moderate gain `>= +0.20` AP over producer Q-off.
2. Car or Truck 3D moderate strict gain `>= +0.20` AP.
3. Pedestrian and Cyclist 3D moderate strict each lose at most `0.50` AP.
4. Overall 2D moderate loses at most `0.50` AP.
5. Car 2D moderate strict is reported and any loss is not hidden by Truck.
6. All 81 metrics finite; Q-off reproduces producer exactly; no non-Q parameter
   changed.
7. Training-validation epochs 3 and 4 both have Overall 3D moderate above the
   fixed producer Q-off `41.3900` (`> 41.3900`).

Condition 7 is a persistence check, not a second checkpoint-selection rule.

## Decision

- **PASS**: archive the 4e curve and gain. Only then may a separately
  preregistered method-integration ablation or long-run comparison be started.
  Do not directly replace the mainline run with this checkpoint.
- **MIXED / FAIL**: keep the exact 4e result, stop extending the Q-only budget
  under this preregistration, and do not tune weights, thresholds, classes or
  seeds post hoc. The 2e two-seed result remains a short-screen result, not a
  long-run claim.
