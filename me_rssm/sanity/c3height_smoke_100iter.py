# 100-iter DDP smoke for C3 height binning (real data, NO val, no AP claim).
#
# Preregistration: docs/c3_height_binning_prereg_20261026.md (§3 budget gate,
# §5 item 5).  The arm's only variables are zbound's 2 m bin (Z=3 instead of 1)
# and height_fold='channel'; everything else inherits the N3 BPTT0 postfix line.
#
# Gates to read off the log afterwards, against the baseline's ~1.0 s/iter and
# ~10 GB/card:
#   - clean exit at iter 100, all losses finite
#   - loss_bbox3d / loss_iou of the same order as the baseline at the same iter
#   - grad_norm < 50
#   - s/iter <= 1.25 (i.e. <= +25%), per-card memory <= 20 GB
# A budget breach means "drop to 2 bins or fall back to C4", not "tune lr".
_base_ = ('../../configs/r4det/'
          'TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_c3height_20261026.py')

runner = dict(_delete_=True, type='IterBasedRunner', max_iters=100)
lr_config = dict(
    _delete_=True,
    policy='CosineAnnealing',
    warmup=None,
    warmup_iters=0,
    warmup_ratio=0.1,
    min_lr_ratio=1e-5,
    by_epoch=False)
evaluation = dict(interval=100000)
checkpoint_config = dict(interval=100000)
