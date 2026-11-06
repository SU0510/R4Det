# Official-parity control -> BalancedPredictiveRSSM v1 without LACA, 18e (2026-11-06)

Status: **armed after the user stopped the source-control-initialized attempt.
This is a fresh 18e run from the official pretrained checkpoint, with LACA off.**

## Question

Does the first balanced predictive RSSM variant improve the official-parity
control when LACA is fully disabled when all other detection, dataflow, mask
supervision and optimization choices are held fixed?

## Initialization and comparison

- Source control:
  `/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105`
- Initialization: direct `load_from` of the official pretrained
  `checkpoints/pretrained_tj4d.pth`; no completed-control checkpoint is used.
- This is a fresh 18e run, not continuation or in-place `--resume-from`: the
  RSSM, balance-v1 and next-frame predictor start new, and the optimizer is fresh.
- The source and target use the same official-parity dataflow, evaluator, NMS,
  initial eight-anchor head, GDC/SRP/2D/depth/FRPN/VLSAM-mask stack, N3 input,
  BPTT0, batch 2 x GA2 x DDP3, workers 2 and official AdamW/cosine schedule.

## Model changes

`use_backward_projection` stays `False`; the LACA branch is not constructed and
has no forward, backward, parameters or optimizer state in this run.

`MotionAlignedRSSMFusion` -> `BalancedPredictiveRSSMFusion`:

- KL balancing: `KL(sg(q)||p) + 0.1 * KL(q||sg(p))`;
- per-cell free-bits: `1.0` nat per spatial cell;
- one-step next-frame prediction: `pred_weight=1.0`;
- unchanged latent/hidden dimensions, alignment modules and N3 state contract.

No PPR/prior-readout branch, Doppler action, new detector head, new loss outside
the RSSM, or additional data manipulation is included in this run.

## Frozen evaluation

Primary AP comparison is against the completed official-parity control using the
full per-epoch curve and the repository's two reporting quantities:

- fixed-window ep12-16 Overall 3D moderate mean;
- full-run peak with epoch;
- separate best-saved checkpoint.

Mechanism diagnostics:

- `stat_kl_raw_mean`, `stat_kl_effective_mean`, per-cell clamped ratio;
- `stat_kl_dyn_mean`, `stat_kl_rep_mean`;
- `stat_pred_loss` and `stat_pred_weighted_mean`;
- prior-vs-persistence probe on ep8/12/16 if the checkpoint and probe contract
  remain compatible.

AP and mechanism are reported separately. A lower KL or prediction loss alone is
not counted as success.

## Runtime

- Config:
  `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_nolaca.py`
- Queue:
  `me_rssm/sanity/queue_balancev1_nolaca_after_official_parity_20261106.sh`
- Target work dir:
  `/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_nolaca_official_pretrain_18e_seed0_20261106`
- GPUs: 5/6/7 only.
- Preflight: config/contract checks pass; a real-data smoke must load the official pretrained
  checkpoint, run two train iterations and two validation samples, and print
  `SMOKE: ALL OK` before the 3-rank launch.
