# 50-iter grad-presence audit overlay (GPU4 single, 2026-11-10).
# Question: does img_roi_head receive grads on ANY iter? If never ->
# freezing it is a zero-semantics change and unlocks
# find_unused_parameters=False for future runs.
_base_ = ['../../configs/r4det/'
          'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbm.py']

custom_imports = dict(
    imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb', 'me_rssm.cbm',
             'me_rssm.audit_hook'])

runner = dict(_delete_=True, type='IterBasedRunner', max_iters=50)
lr_config = dict(
    _delete_=True,
    policy='CosineAnnealing',
    warmup=None,
    warmup_iters=0,
    warmup_ratio=0.1,
    min_lr_ratio=1e-5,
    by_epoch=False)
evaluation = dict(interval=1000)
checkpoint_config = dict(interval=1000)
log_config = dict(interval=10)
find_unused_parameters = True
custom_hooks = [
    dict(type='GradPresenceAuditHook', iters=50,
         out_path='/data/lurui/work_dirs/grad_audit_gpu4.json'),
]
