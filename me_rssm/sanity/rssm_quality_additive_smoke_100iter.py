# 100-iteration real-data smoke for the frozen-Q-only additive RSSM residual.
# No validation or AP claim. S0 requires finite loss/grad, a non-zero residual
# weight update from zero-init, and the frozen prefix contract.
_base_ = (
    "../../configs/r4det/"
    "TJ4D-R4Det_rssm_quality_additive_n3_bptt0_ep24_producer_seed0_4e_20261031.py")

runner = dict(_delete_=True, type="IterBasedRunner", max_iters=100)
lr_config = dict(
    _delete_=True,
    policy="CosineAnnealing",
    warmup=None,
    warmup_iters=0,
    warmup_ratio=0.1,
    min_lr_ratio=1e-5,
    by_epoch=False)
evaluation = dict(interval=100000)
checkpoint_config = dict(interval=100)
