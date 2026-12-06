# fwv1-h2: horizon bilateral future-write on the LACA+SGCB base (2026-12-06).
#
# Prereg docs/fw_h2_prereg_20261206.md (frozen before launch).  This is an
# IMPROVEMENT arm, not a repair arm: base/protocol/init/eval inherit fwv1
# unchanged; the ONLY variable vs fwv1 is the future_write package upgrade.
#
# Edge layout 'same_target' (NOT the n3v3 consecutive layout): BOTH edges
# point at the current frame t --
#   E1 = t-1 GT -> t, weight 2.0: the fwv1 h=1 existence edge kept verbatim
#        (v1 semantics + v2a denoise);
#   E2 = t-2 GT -> t, weight 1.0: the NEW h=2 horizon edge (2-frame matching
#        interval, 2 m gate; true-negative supply 0.651/frame = 5.7x of h=1,
#        section 277 GO) with E2-only per-class negative balancing (h2
#        negatives are ~67% Car, section 277).
# Joint loss = (2*L_E1 + 1*L_E2) / 3 when both edges are available
# (normalized over AVAILABLE edges: full weight when only one fires).
# w1:w2 = 2:1 follows section 277 (h1 >= h2).
#
# neg_filter=True: v2a denoise on BOTH edges (section 283: v2a denoise is
# innocent; Truck negative contamination 34.7% requires it, section 277).
# radar_zero_only=False: the v1 existence semantics keep ALL in-range valid
# GT as candidates (the objective validated learnable, head AUC 0.854).
# Inference-side readout stays dead: the write head is train-only.
#
# Base: fwv1 config (LACA+SGCB, the base where the write mechanism's AP
# gain is proven, section 284), same physical GPU5, same protocol:
# world=1, bs2 x GA6 = 12 (eff. batch 12), N3/BPTT0, 18e cosine, seed 0,
# --deterministic, non-distributed launch, workers 4.  load_from =
# pretrained_tj4d.pth inherited from the base; the write head is randomly
# initialised (no pretrained write head).
#
# Explicitly removed (never added here): displacement/direction regression
# (v2c, killed section 283), read-side consumption (sections 274/275),
# median split (section 269).  No disp_regression / disp head keys exist.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py'

model = dict(
    temporal_fusion=dict(
        future_write=dict(
            neg_filter=True,
            boundary_margin=3.0,
            edge_layout='same_target',
            e1_weight=2.0,
            e2_weight=1.0,
            e2_neg_class_balance=True,
        ),
    ),
)
