# Q-only matched corrected-dataflow seed1 confirmation preregistration (2026-10-24)

## Question

Does the matched Q-only screen from seed0 reproduce when **only the training
seed changes**? This is the independent-seed confirmation authorized by §154;
it is not a new loss, weight, checkpoint, class, or budget search.

## Fixed provenance

- Producer work_dir:
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022`
- Producer source commit: `b403963099c1f092c95182bc72bbdde9c85e83f1`
- Required dataflow-repair ancestor: `a502959`
- Producer checkpoint: `epoch_18.pth`
- Checkpoint SHA256:
  `dcbbd876afbd826fcb8c924640aff6b5283eb66f2b0eef3df4ffd854c1888129`
- Q config:
  `configs/r4det/TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep18_2e_20261024.py`
- Config SHA256:
  `d4a5feeaefd05204058eeb8e7cfd52fa1db8f6ff19a2efa7347085af8ecb5ed3`
- Seed0 evidence:
  `docs/evidence/quality_head_qonly_n3_bptt0_ep18_20261024.json`

`epoch_18` remains the fixed best-saved producer point. The producer checkpoint,
config, code path, data, optimizer, two-epoch budget, trainable parameters and
evaluation protocol must remain identical to seed0.

## Unique variable and training protocol

- **Unique intended variable:** `--seed 1` instead of `--seed 0`.
- The seed changes Q initialization and deterministic data-order/RNG streams
  only. All 1,125 non-Q state tensors must still load bit-identically from the
  same producer checkpoint.
- GPU4 only; single process; deterministic; anomaly detection off.
- Only `pts_bbox_head.conv_iou.weight` and `.bias` are trainable (12,336
  parameters); every other module is frozen and eval.
- Q target/fusion/sampling and optimizer recipe are unchanged: per-class
  aligned rotated-3D IoU, 32 assigned-background samples plus 2,048 geometry
  samples, Car/Truck `sqrt(p_class * p_quality)` before topK/NMS, AdamW
  `lr=5e-4`, weight decay `0.01`, gradient clip 10, accumulation 2, cosine
  schedule, two epochs, checkpoint interval one.
- New work_dir:
  `/data/lurui/work_dirs/quality_head_qonly_n3_bptt0_ep18_seed1_2e_20261024`

## Required preflight

1. Record the pre-registration commit and hashes before launch.
2. Confirm GPU4 is free; do not touch GPU5/6/7.
3. Confirm the config hash and producer checkpoint hash above.
4. Reuse the passed Q-only freeze/contract preflight; additionally verify in the
   completed checkpoint that every non-Q tensor is bit-identical to the
   producer and that the only trainable parameters are the two `conv_iou`
   tensors.
5. Q loss and gradients must be finite. Q-off/Q-on deployment outputs must be
   finite and Q-on must change ranking through the declared pre-topK/NMS path.
6. No preflight edit or gate relaxation is permitted after launch.

## Evaluation protocol

- Same 2040 validation frames, deterministic, `samples_per_gpu=4`,
  `workers_per_gpu=2`.
- Primary endpoint is fixed at **epoch 2**; no checkpoint or epoch may be chosen
  after seeing results.
- Evaluate seed1 ep2 Q-off and Q-on. The seed1 Q-off must reproduce the existing
  producer ep18 Q-off result exactly for all 81 metrics before Q-on is
  interpreted.
- Training-time ep1/ep2 Q-on validation is reported as the full curve but does
  not replace the independent ep2 evaluation.
- Report all 81 metrics and all Car/Truck/Pedestrian/Cyclist 3D/BEV/2D
  easy/moderate/hard strict/loose deltas.
- Reuse the producer ep18 Q-off `result.json` (SHA256
  `508a42af9c144b6da35104e8a551f3cbaaed0c03b041c3fcf9c46a1aa2a7b19c`)
  as the fixed absolute reference after seed1 Q-off parity is established.

## Confirmation gate (fixed before seed1 results)

Seed1 independently passes only if all conditions hold:

1. Overall 3D moderate gain `>= +0.20` AP.
2. Car or Truck 3D moderate strict gain `>= +0.20` AP.
3. Pedestrian and Cyclist 3D moderate strict each lose at most `0.50` AP.
4. Overall 2D moderate loses at most `0.50` AP.
5. Car 2D moderate strict is reported; a large loss cannot be hidden by Truck.
6. All 81 metrics are finite; Q-off reproduces producer exactly; no non-Q
   parameter changed.

Replication consistency additionally requires:

7. Seed0 and seed1 Overall 3D deltas are both positive.
8. The equal-weight seed0/seed1 mean Overall 3D delta is `>= +0.20` AP.
9. At least one of Car/Truck 3D moderate strict is positive in each seed.

## Decision

- **PASS**: seed1 passes the independent gate and all three replication checks.
  Only then may a 4-epoch stability run or method-integration ablation be
  separately preregistered. Do not launch long training directly.
- **FAIL / MIXED**: archive the exact result, do not tune weights, classes,
  thresholds, budget or checkpoint. No post-hoc Q variant expansion under this
  preregistration.
