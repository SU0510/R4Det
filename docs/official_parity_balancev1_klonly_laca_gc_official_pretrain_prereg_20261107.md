# Official-pretrain KL-only Balance-v1 + official LACA with checkpointing, 18e (2026-11-07)

Status: **ready to launch directly from the official TJ4D pretrained
checkpoint. No completed run is resumed, merged or used as initialization.**

## Question

Starting from the official pretrained weights, can trainable official LACA be
used with N3/BPTT0 and an RSSM auxiliary objective containing only balanced KL
with per-cell free-bits, without the next-frame predictor?

## Initialization

- Official checkpoint: `checkpoints/pretrained_tj4d.pth`
- Loaded through `load_from`; no `resume_from` and no checkpoint merge.
- Fresh optimizer and a new 18e cosine schedule.
- The checkpoint supplies the official LACA
  `backward_projection.*` and `proposal_layer_latter.*` weights directly.

## Experimental configuration

- `use_backward_projection=True`
- Official LACA trainability: `with_cp=False`, `freeze_cross=False`,
  `freeze_self=False`
- Required memory override: `gradient_checkpointing=True`
- `N=3`, `rssm_bptt_steps=0`
- `beta_dyn=1.0`, `beta_rep=0.1`
- `free_nats=0.0`, `free_nats_per_cell=1.0`
- `pred_weight=0.0`, `build_predictor=False`
- micro-batch 2, GA2, DDP3, workers 2, official eight-anchor head, AdamW
  `lr=2e-4`, cosine schedule, KL ramp ending at epoch 8
- 18 epochs, checkpoint interval 2

The predictor is explicitly absent: no submodule, parameters, buffer or
prediction graph. The model config and queue both assert this.

## Gates

1. Config contract verifies official-pretrain `load_from`, no resume, official
   LACA flags plus checkpointing, KL-only RSSM and BPTT0.
2. CPU predictor/LACA checkpointing tests.
3. Single-GPU real-data smoke on the official checkpoint.
4. Real 3-rank two-iteration DDP smoke: no OOM, `CopySlices`,
   parameter-ready failure or NaN/Inf.
5. Only then start the formal 18e run on GPU 5/6/7.

AP will use the standard fixed-window ep12-16 mean, full-run peak, complete
per-epoch curve and class breakdown.

## Runtime

- Config:
  `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_official_pretrain.py`
- DDP smoke:
  `me_rssm/sanity/TJ4D-R4Det_balancev1_klonly_laca_gc_official_pretrain_ddp_smoke_2iter.py`
- Queue:
  `me_rssm/sanity/queue_balancev1_klonly_laca_gc_official_pretrain_20261107.sh`
- Target work dir:
  `/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_official_pretrain_seed0_20261107`
- GPUs: 5/6/7 only.
