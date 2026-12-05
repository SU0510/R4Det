# Doppler-action gate candidate on the matched N3/BPTT0 RSSM baseline.
#
# Single intended modeling change versus
# TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0:
#   * RadarPillarFeatureNetMotion publishes the parameter-free 7-channel
#     velocity_bev canvas;
#   * MotionAlignedRSSMFusion consumes it through a zero-initialized
#     Doppler encoder and injects the resulting 2-channel action map into the
#     ConvGRU transition.
# Everything else (frames, augmentations, loss, optimizer, batch, seeds and
# schedule) stays inherited.
#
# IMPORTANT: this is a 6-epoch observation window, not a 6-epoch training
# schedule. Keep runner.max_epochs=24 and stop after epoch 6, matching the
# established gate protocol. Shortening max_epochs would change the
# CosineAnnealing LR trajectory and make ep4-6 incomparable.
#
# Preconditions before launch:
#   1. me_rssm/sanity/test_doppler_action_injection.py passes;
#   2. the real-data velocity_bev probe passes and is recorded;
#   3. the active seed2 baseline run is finished and the queue gate is open.
#
# Expected run name:
#   motion_doppler_action_6e_gate_20261028

import os
import sys

try:
    _cfg_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:  # pragma: no cover - mmcv config execution
    _cfg_dir = os.path.join(os.getcwd(), 'configs', 'r4det')
_repo_root = os.path.abspath(os.path.join(_cfg_dir, '..', '..'))
if not os.path.isdir(os.path.join(_repo_root, 'me_rssm')):
    _p = os.getcwd()
    for _ in range(5):
        if os.path.isdir(os.path.join(_p, 'me_rssm')):
            _repo_root = _p
            break
        _p = os.path.dirname(_p)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import me_rssm  # noqa: E402,F401  (registers the motion-chain modules)

_base_ = (
    './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'
)

custom_imports = dict(imports=[
    'mmdet3d',
    'mmdet3d.core.hook.kl_scale_scheduler',
    'me_rssm',
])

model = dict(
    pts_voxel_encoder=dict(
        type='RadarPillarFeatureNetMotion',
    ),
    pts_middle_encoder=dict(
        type='PointPillarsScatterMotion',
    ),
    temporal_fusion=dict(
        type='MotionAlignedRSSMFusion',
        action_dim=2,
        use_doppler_action=True,
        doppler_channels=7,
    ),
)

# Checkpoint cadence does not affect optimization; saving every epoch keeps
# the complete ep1-6 gate trace available for mechanism diagnostics.
checkpoint_config = dict(interval=1)
