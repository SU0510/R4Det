# Balance-v1 + full LACA with activation checkpointing, 18e (2026-11-07)

Status: **armed behind the current no-LACA 18e run. It waits for
`epoch_18.pth`, then runs a DP smoke and a real 2-iteration DDP smoke before
launching the formal 18e run.**

## Question

Can the fully trainable official LACA branch be used together with Balance-v1
and the one-step next-frame predictor at the unchanged micro-batch 2, if the
LACA cross/self forward activations are recomputed in backward?

This is an engineering-feasibility run first and a performance run second.
Activation checkpointing is not a model or loss variable: it preserves the
same parameters, forward values, gradients and dropout RNG while trading
compute for peak activation memory.

## Initialization

- Source: completed no-LACA 18e checkpoint
  `/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_nolaca_official_pretrain_18e_seed0_20261106/epoch_18.pth`
- Official LACA weights: `checkpoints/pretrained_tj4d.pth`, prefixes
  `backward_projection.*` and `proposal_layer_latter.*`.
- The queue merges those LACA tensors into the source checkpoint; all shared
  detection, RSSM and predictor weights come from the completed no-LACA run.
- Fresh optimizer and a new 18e cosine schedule; this is `load_from`, not
  `--resume-from`.

## Single experimental variable

`use_backward_projection=False -> True`, with the complete official LACA
cross/self transformers **fully trainable**:

- `gradient_checkpointing=True`
- `with_cp=False`
- `freeze_cross=False`
- `freeze_self=False`

Balance-v1, N3/BPTT0, micro-batch 2, GA2, DDP3, workers 2, mask/depth/range-view
supervision, eight-anchor head, AdamW and KL ramp stay unchanged.

The checkpoint implementation differs from the failed closure-based attempt in
two ways:

1. every per-sample cross-transformer call receives its own proposal mask as an
   explicit argument, so backward recomputation cannot capture the final loop
   index;
2. the two DFA3D transformer entry points are checkpointed through methods,
   while the BEV scatter remains out-of-place.

## Gates

1. CPU checkpoint plumbing test: `tests/test_backward_projection_ckpt.py`.
2. Single-GPU real-data smoke: two train iterations and two validation samples.
3. Real 3-rank DDP smoke: exactly two train iterations, checking `Iter [2/2]`,
   finite losses, no OOM and no `CopySlices`/parameter-ready error.
4. Only then start the formal 18e run on GPU 5/6/7.

AP is compared against the completed no-LACA 18e source on the full per-epoch
curve, fixed-window ep12-16 mean and full-run peak. The mechanism question is
whether adding fully trainable LACA helps or hurts while Balance-v1 and JEPA are
held fixed.

## Runtime

- Config:
  `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_laca_gc.py`
- DDP smoke config:
  `me_rssm/sanity/balancev1_laca_gc_ddp_smoke_2iter.py`
- Queue:
  `me_rssm/sanity/queue_balancev1_laca_gc_after_nolaca_20261107.sh`
- Target work dir:
  `/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_laca_gc_from_nolaca_ep18_seed0_20261107`
- GPUs: 5/6/7 only.
