# Two-iteration DDP smoke for SGCB v1 + LACA + CBM (candidate belief memory).
# Verifies: build, DDP compatibility with find_unused_parameters=False
# (T7 says every CBM param is in-graph every iter; the smoke is the GPU
# proof), finite losses, non-empty memory at the scoring frame, cbm-on
# numerical liveness, and the memory envelope (<= 22100 MiB, regression
# gate per canvas/bufpred precedent).
_base_ = ['../../configs/r4det/'
          'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbm.py']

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
# speed package outcome (2026-11-09): find_unused_parameters=False was
# smoke-tested and is NOT viable on this stack — the 2D branch's
# img_roi_head.bbox_head.shared_fcs.{0,1} receive no grad on iters without
# 2D supervision (historical base behaviour; the flag has been True since
# 9418d1). Root cause is NOT CBM (CBM params are in-graph every iter, T7).
# Reverted to True per the prereg fallback clause; the DDP-tax reduction
# experiment is closed with this evidence, the chunk-split speedup stands.
find_unused_parameters = True
