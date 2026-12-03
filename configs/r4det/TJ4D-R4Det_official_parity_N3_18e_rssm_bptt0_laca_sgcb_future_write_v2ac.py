# v2a+c packaged arm on the v1 future-write base (2026-12-03).
#
# Base: the v1 future-write config (persist existence objective, LACA+SGCB
# foundation) — the arm whose GPU5 Peak-3 = 46.6240 (ep15/14/16) is the
# preregistered control (docs/v2ac_prereg_20261203.md).
#
# The ONLY model deltas vs the v1 config (both must stay single-variable
# against that control):
# 1. v2a negative denoise (future_write.neg_filter=True): write-loss
#    negatives (label==0, i.e. sources not persisting within match_dist)
#    whose SOURCE GT is occluded>=2 OR truncated>=0.8 OR within 3 m of a BEV
#    boundary of point_cloud_range are dropped entirely (not down-weighted);
#    the dropped count is logged as stat_future_write_neg_filtered.
#    Requires the dataset pipeline to plumb gt_occluded/gt_truncated
#    (TJ4D get_ann_info -> LoadAnnotations3D -> ImageAug3D2/ObjectRangeFilter
#    sync -> CustomCollect3D2 -> forward_train).
# 2. v2c displacement regression (future_write.disp_regression=True): a new
#    2-dim linear head sharing the write trunk (hidden 128); target =
#    disp - per-sample median disp over matched pairs (samples with < 2
#    matched pairs carry no displacement loss); SmoothL1, weight 0.1;
#    displacement loss curve logged as stat_future_write_disp.
#
# Everything else is bit-identical to the v1 config: 18e, bs2 x GA6 (eff. 12),
# lr 2e-4 cosine, KL, N3, BPTT0, seed 0, --deterministic, workers 4.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py'

model = dict(
    temporal_fusion=dict(
        future_write=dict(
            neg_filter=True,
            boundary_margin=3.0,
            disp_regression=True,
            disp_loss_weight=0.1,
        ),
    ),
)
