# Official-parity R4Det + RSSM control (2026-11-05)

Reference: SU0510/R4Det at 9418d11949f41e802b583d99e69c825387082094.
Detection dataflow, augmentation, evaluator definition, NMS and the initial
four-size/eight-anchor Anchor3DHead come from that commit. Existing git history
is preserved; no reset, whole-tree checkout, revert, or history rewrite is used.

Explicit research deltas:
- MotionAlignedRSSMFusion, seq_len=3, rssm_bptt_steps=0.
- PDF/backward projection and IGDR disabled.
- VLSAM instance-mask loading/head and MRF3Net bbox_Mask supervision are enabled.
- Runtime depth path points to the local hardlink of the same official maps.
- Effective batch 12: 2 samples/GPU x GA2 x DDP3.

Official recipe: AdamW lr 2e-4, betas 0.95/0.99, weight decay 0.01; cosine 18e,
no warmup, min_lr_ratio 1e-5, grad clip 35. Eight anchors: four official size
templates x two rotations. Official 3D NMS: score_thr 0.0, nms_pre 1000,
max_num 300, nms_thr 0.5. KL ramp 0 to 1 over epochs 0-8.

Preflight: config contract and pretty_text compile passed; empty-GT visualization
regression passed; real-data smoke passed 2 train iterations + 2 validation
samples at 17.75 GiB peak; loss_mask is active and range_loss_box uses
non-empty bbox_Mask targets.

Run directory:
/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105
