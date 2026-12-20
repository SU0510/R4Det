# n3-v3-fix: bilateral future-write on the GPU6 official_parity clean base,
# with the label package replaced (2026-12-04, prereg
# docs/n3v3_prereg_20261204.md -- frozen before launch).
#
# This is the n3 REPAIR arm, not a new mechanism.  Structure / weights /
# protocol inherit n3 unchanged (bilateral re-open old t-2->t-1 + recent
# t-1->t, w1:w2 = 1:2 normalized); the ONLY variable vs n3 is the label side:
#   1. v1 existence semantics replace the median-split residual (candidates =
#      ALL valid source GT with label != -1, 2 m same-class greedy one-to-one
#      matching, class-balanced BCE with pos_weight clamp 0.1..10);
#   2. v2a negative denoise (neg_filter=True): negatives whose source GT is
#      occluded>=2 OR truncated>=0.8 OR within 3 m of a BEV boundary are
#      dropped; neg_raw / neg_filtered counts logged per batch;
#   3. direction / residual regression deleted entirely (no disp head, no
#      median split -- the code paths no longer exist).
# radar_zero_only=False: the v1 existence semantics (the objective validated
# learnable, head AUC 0.854) keep ALL in-range valid GT as candidates.
# Inference-side readout stays dead (twice-killed, prereg section 2): the
# write head is train-only.
#
# Base: gpu6base_det clean control (Peak-3 45.9064 / Best 46.0454@ep14),
# same physical GPU6, same protocol: world=1, spg=2 x GA6=12 (eff. batch 12),
# N3/BPTT0, 18e cosine, seed 0, --deterministic, non-distributed launch,
# workers 4.  The write head is randomly initialised (no pretrained write
# head); load_from equals the base.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py'

model = dict(
    temporal_fusion=dict(
        future_write=dict(
            head_hidden_dim=128,
            loss_weight=0.1,
            match_dist=2.0,
            radar_zero_only=False,
            context_radius=1,
            z_tolerance=0.3,
            neg_filter=True,
            boundary_margin=3.0,
        ),
    ),
)
