# FW v2 method arm (2026-12-10 night review; docs/fw_v2_design_20261210.md).
#
# Temporal State Programming v2 = (i) object-addressed future-existence
# write (fwv1/n3pkg skeleton, verbatim keys) + (ii) component A: horizon
# curriculum -- E2 weight ramps 0 -> full over epochs [4, 10] via
# FWE2CurriculumHook + (iii) component B: class-gradient guard -- per-class
# no-harm cap on the MEASURED write-gradient shares of the shared write
# graph (me_rssm/fw_guard.ClassGradientGuard).  B REPLACES loss-level
# neg_class_balance (section 296 #6: loss share != damage; section 1.4b:
# loss-level balancing amplifies rare-class negative gradients -- the
# section-299 ledger pins the exact per-class shares).
#
# Evidence anchors (all probed, night of 2026-12-09/10, docs/fw_v2_design_
# 20261210.md section 2): mid-run plateau = high-lr E2 interference
# (matched-epoch +0.64, per-class Car -2.65 / Cyc -3.44); late E2 AUC
# erosion 0.847@ep12 -> 0.772@ep18 (E1 0.868 still rising -> 24e); D1
# motion channel NO-GO (0.519 ~ chance).  BN closure (+0.63) is native to
# this code tree (n3v4 lineage).
#
# Protocol: same spine as the trunk arm (..._decodedkp_fw_n3pkg.py) at 24e;
# fw family launcher = NON-distributed (DDP x reentrant checkpoint is
# structurally incompatible, section 297); --deterministic --seed 0;
# GPU5 (fwv1's card -> the fwv1 46.6240 anchor is the same-card control).
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py'

custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb',
                               'me_rssm.nan_guard',
                               'mmdet3d.core.hook.fw_curriculum_hook'])

model = dict(
    temporal_fusion=dict(
        future_write=dict(
            # --- n3pkg package (fwv1 five keys + v2a denoise), verbatim ---
            head_hidden_dim=128,
            loss_weight=0.1,
            match_dist=2.0,
            radar_zero_only=False,
            context_radius=1,
            z_tolerance=0.3,
            neg_filter=True,
            boundary_margin=3.0,
            # --- fwv1-h2 same-target horizon edges (E1 2 : E2 1) ---
            edge_layout='same_target',
            e1_weight=2.0,
            e2_weight=1.0,
            # --- component B: the guard REPLACES loss-level balancing ---
            e2_neg_class_balance=False,
            class_grad_guard=dict(
                enabled=True,
                num_classes=4,
                mode='share_cap',       # final mode/tau per section-299 ledger
                share_max=0.4,
                w_min=0.05,
                ema_gamma=0.9,
                measure_every=1500,
                warmup_iters=500,
            ),
            # --- component D2: miss-weighted existence rows (probe GO #12:
            # hard-positive existence AUC 0.590 vs easy 0.888).  Difficulty
            # = the det head's own conv_cls on the source-frame feature,
            # object-addressed at GT centers; positive rows tilted
            # mean-preserving, negatives/invalid rows weight 1.
            miss_weight=dict(
                enabled=True,
                num_classes=4,
                tilt=0.5,
                w_lo=0.5,
                w_hi=2.0,
            ),
        ),
    ),
)

# ---- 24e horizon (E2 needs the low-lr learning phase; E1 AUC unsaturated,
#      h2/n3v4 both still rising at ep18) ---------------------------------
runner = dict(max_epochs=24)

# ---- component A: horizon curriculum hook --------------------------------
custom_hooks = [
    dict(type='FWE2CurriculumHook', start_epoch=4, end_epoch=10,
         max_scale=1.0),
]

# ---- single-GPU effective batch (explicit restatement, same as trunk) ----
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
)
optimizer_config = dict(
    type='NaNGuardCumulativeOptimizerHook',
    cumulative_iters=6,
)

checkpoint_config = dict(interval=1)

# ---- contract assertions (fail fast at config parse time) ----------------
_fw = model['temporal_fusion']['future_write']
assert _fw['edge_layout'] == 'same_target'
assert _fw['e1_weight'] == 2.0 and _fw['e2_weight'] == 1.0
assert _fw['e2_neg_class_balance'] is False, (
    'v2 contract: the class-gradient guard REPLACES loss-level balancing')
assert _fw['class_grad_guard']['enabled'] is True
_mw = _fw['miss_weight']
assert _mw['enabled'] is True and _mw['tilt'] == 0.5
assert 0 < _mw['w_lo'] <= 1 <= _mw['w_hi']
assert runner['max_epochs'] == 24
assert data['samples_per_gpu'] == 2 and data['workers_per_gpu'] == 4
assert optimizer_config['cumulative_iters'] == 6
assert checkpoint_config['interval'] == 1
