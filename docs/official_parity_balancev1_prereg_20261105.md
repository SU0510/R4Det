# Official-parity control -> BalancedPredictiveRSSM v1 + LACA, 18e (2026-11-05)

Status: **armed after the active mask-v2 official-parity run; starts only after
its `epoch_18.pth` exists and the source process exits cleanly.**

## Question

Does enabling LACA together with the first balanced predictive RSSM variant
improve the official-parity control when all other detection, dataflow, mask
supervision and optimization choices are held fixed?

## Initialization and comparison

- Source control:
  `/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105`
- Initialization: source `epoch_18.pth` plus the official pretrained
  `backward_projection.*` and `proposal_layer_latter.*` LACA weights, merged
  into one `load_from` checkpoint in a new work dir.
- This is a new 18e run, not an in-place `--resume-from`: the next-frame
  predictor is new, has no source weights, and starts with a fresh optimizer.
- The source and target use the same official-parity dataflow, evaluator, NMS,
  initial eight-anchor head, GDC/SRP/2D/depth/FRPN/VLSAM-mask stack, N3 input,
  BPTT0, batch 2 x GA2 x DDP3, workers 2 and official AdamW/cosine schedule.

## Model changes

`use_backward_projection=False -> True`, enabling LACA and its latter FRPN
branch. The official checkpoint supplies the 97 backward-projection tensors and
10 proposal-layer tensors; the control checkpoint supplies every shared weight.
To fit the unchanged micro-batch 2 on 24 GiB GPUs, the official LACA
cross/self transforms are frozen as pretrained feature extractors; their forwards
run without a backward graph. The latter FRPN stays trainable.

`MotionAlignedRSSMFusion` -> `BalancedPredictiveRSSMFusion`:

- KL balancing: `KL(sg(q)||p) + 0.1 * KL(q||sg(p))`;
- per-cell free-bits: `1.0` nat per spatial cell;
- one-step next-frame prediction: `pred_weight=1.0`;
- unchanged latent/hidden dimensions, alignment modules and N3 state contract.

No PPR/prior-readout branch, Doppler action, new detector head, new loss outside
the RSSM, or additional data manipulation is included in this run.

## Frozen evaluation

Primary AP comparison is against the completed source control using the full
per-epoch curve and the repository's two reporting quantities:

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
  `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_laca.py`
- Queue:
  `me_rssm/sanity/queue_balancev1_after_official_parity_20261105.sh`
- Target work dir:
  `/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_laca_from_maskv2_ep18_seed0_20261105`
- GPUs: 5/6/7 only.
- Preflight: config/contract checks pass; a real-data smoke must load the merged
  control+LACA checkpoint, run two train iterations and two validation samples, and print
  `SMOKE: ALL OK` before the 3-rank launch.
