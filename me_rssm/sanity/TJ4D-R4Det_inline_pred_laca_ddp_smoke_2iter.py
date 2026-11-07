# Two-iteration DDP smoke for LACA + InlinePredictiveRSSMFusion.
# Verifies: build, DDP find_unused compatibility, finite losses, and a
# nonzero stat_pred_loss in the log (predictor on a live gradient path).
_base_ = ['../../configs/r4det/'
          'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_inline_pred_laca.py']

runner = dict(_delete_=True, type='IterBasedRunner', max_iters=2)
lr_config = dict(
    _delete_=True,
    policy='CosineAnnealing',
    warmup=None,
    warmup_iters=0,
    warmup_ratio=0.1,
    min_lr_ratio=1e-5,
    by_epoch=False)
evaluation = dict(interval=100)
checkpoint_config = dict(interval=100)
log_config = dict(interval=1)
