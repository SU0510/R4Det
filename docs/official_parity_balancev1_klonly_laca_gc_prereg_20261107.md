# KL-only Balance-v1 + full LACA with activation checkpointing, 18e (2026-11-07)

Status: **ready to launch from the completed no-LACA 18e control. The queue
merges the official LACA weights, runs one DP smoke and one real 3-rank
2-iteration DDP smoke, and starts the formal 18e run only after both pass.**

## Question

With official parity, N3/BPTT0 and full trainable LACA held fixed, does the RSSM
auxiliary objective remain harmful when it contains **only balanced KL with
per-cell free-bits** and the next-frame predictor is absent?

The predictor is explicitly not built. This is not `pred_weight=0` masking an
existing module: `BalancedPredictiveRSSMFusion(build_predictor=False)` creates no
`next_frame_predictor` submodule, no predictor parameters and no prediction
graph. The source checkpoint may still contain old predictor keys; `strict=False`
loading must ignore them.

Because this arm also enables LACA relative to the completed no-LACA control,
it is one requested recovery arm rather than a complete factorial attribution
of every historical negative result. Predictor attribution requires a matched
LACA+predictor arm or a matched no-LACA/no-predictor arm.

## Initialization

- Source: completed no-LACA 18e checkpoint
  `/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_nolaca_official_pretrain_18e_seed0_20261106/epoch_18.pth`
- Official LACA weights: `checkpoints/pretrained_tj4d.pth`, prefixes
  `backward_projection.*` and `proposal_layer_latter.*`.
- The queue merges those LACA tensors into the source checkpoint. Shared
  detection and RSSM weights come from the completed control.
- Fresh optimizer and a new 18e cosine schedule; this is `load_from`, not
  `--resume-from`.

## Experimental configuration

- `use_backward_projection=True`
- `gradient_checkpointing=True`
- `with_cp=False`
- `freeze_cross=False`
- `freeze_self=False`
- `N=3`, `rssm_bptt_steps=0`
- `beta_dyn=1.0`, `beta_rep=0.1`
- `free_nats=0.0`, `free_nats_per_cell=1.0`
- `pred_weight=0.0`, `build_predictor=False`
- micro-batch 2, GA2, DDP3, workers 2, eight-anchor head, AdamW and the
  existing KL ramp unchanged

The checkpoint implementation passes every per-sample proposal mask explicitly
during recomputation, avoiding the previous closure capture of the final loop
index. The BEV scatter remains out-of-place.

## Gates

1. CPU tests: predictor-removal contract and LACA checkpoint recomputation.
2. Single-GPU real-data smoke: two train iterations and two validation samples;
   assert `next_frame_predictor is None`, finite losses and no OOM.
3. Real 3-rank DDP smoke: exactly two iterations; no OOM, `CopySlices`,
   parameter-ready failure or NaN/Inf.
4. Only then start the formal 18e run on GPU 5/6/7.

AP is reported against the completed source with the standard evidence:
fixed-window ep12-16 mean, full-run peak, complete per-epoch curve and class
breakdown.

## Runtime

- Config:
  `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc.py`
- DDP smoke:
  `me_rssm/sanity/TJ4D-R4Det_balancev1_klonly_laca_gc_ddp_smoke_2iter.py`
- Queue:
  `me_rssm/sanity/queue_balancev1_klonly_laca_gc_after_nolaca_20261107.sh`
- Target work dir:
  `/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_from_nolaca_ep18_seed0_20261107`
- GPUs: 5/6/7 only.
