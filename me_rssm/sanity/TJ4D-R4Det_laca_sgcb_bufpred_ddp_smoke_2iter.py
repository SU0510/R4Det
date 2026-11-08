# Two-iteration DDP smoke for SGCB + LACA + BufferedPredictiveRSSMFusion.
# Verifies: build, DDP find_unused compatibility, finite losses, nonzero
# stat_pred_loss (live predictor on the cross-frame path), and the
# keep_pred_grad no_grad boundary does not break under DDP.
_base_ = ['../../configs/r4det/'
          'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_bufpred.py']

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
