# N3 BPTT1 post-fix 1e gate preregistration (2026-10-22)

## Purpose and boundary

The pre-fix 24e run `fgfull_N3_no2d_igdr_bptt1_2x4_24e_seed0` was launched from
`507aa96`, before the finalized dataflow fixes `459f3f2` and `a502959`. It is a
**pre-fix exploratory** run only and cannot enter the final matched ablation.

Before spending another 24e budget, run a one-epoch post-fix gate from the same
source checkpoint, seed, N3 BPTT1 model/data recipe, DDP3 layout and optimizer.
This gate checks that the repaired training/evaluation path is live. Its AP is
not a performance conclusion.

## Fixed source and recipe

- Final experiment source: `a502959` plus only later docs/config/test commits;
  actual source commit and tree SHA must be written into the run manifest.
- Pre-fix comparison source: `507aa96a51cf1a447b5d780826dc5a592cc98fea`.
- Source checkpoint: `checkpoints/pretrained_tj4d.pth`, SHA256
  `5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b`.
- Seed: `0`; GPUs: `5,6,7`; DDP ranks: `3`; deterministic: on; anomaly
  detection: off; numba-jit KITTI eval: required.
- Model: N3, no 2D instance branch, no IGDR, BPTT1; input
  `samples_per_gpu=2`, gradient accumulation `2`.
- Gate config:
  `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_postfix_bptt1_1e_gate_20261022.py`.
  Relative to the paired 24e BPTT1 config, only `max_epochs=1` and
  `checkpoint_config.interval=1` change.
- Work dir:
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt1_postfix_1e_seed0_20261022`.

## Pass criteria

1. All three rank receipts exist and reach `running` with
   `detect_anomaly_effective=false`; none reports OOM, Traceback or a failed
   exit.
2. At step 100-200, all logged losses and `grad_norm` are finite, the step is
   advancing, and no rank has crashed.
3. The finalized RSSM current-frame sample-validity path is active; the targeted
   contract tests pass and the real run undergoes at least one full update.
4. The run finishes one epoch and saves `epoch_1.pth`; its parameters differ
   from the source checkpoint.
5. Validation covers all `2040` frames and emits complete 3D/BEV and per-class
   KITTI AP keys.
6. Record the ep1 AP against the pre-fix ep1 context: Overall `21.5326`, Car
   strict `29.5182`, Truck strict `17.3079`, Cyc strict `3.8246`
   (Cyc loose `20.5221`), Ped loose `18.7822`. Differences are linkage diagnostics, not a performance claim.

If all criteria pass, start the final-source matched 24e BPTT0/BPTT1 pair with
the same source, seed, data and budget. The only experimental variable in that
pair must be BPTT0 vs BPTT1. Replaying old checkpoints with the final evaluator
is a useful auxiliary check of evaluator-side effects only; it cannot replace
this training-dataflow/RSSM-mask gate.
