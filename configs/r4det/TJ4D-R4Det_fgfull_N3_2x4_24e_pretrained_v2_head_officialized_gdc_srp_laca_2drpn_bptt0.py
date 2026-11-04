# Officialized feature-path bundle on the corrected N3/BPTT0 mainline.
#
# Purpose: test GDC + SRP + LACA/BackwardProjection + explicit 2D RPN/RoI
# bbox supervision on top of the current ConcatConvFusion + RSSM mainline.
#
# Exclusions kept explicit:
#   - PDF/depth losses: off
#   - FRPN/BEV proposal losses: off (current LACA path uses an all-cell mask)
#   - IGDR: inactive because the RoI head intentionally has no mask branch
#
# Required dependencies for the requested modules:
#   - SRP needs current-frame range-view supervision on every frame; the
#     detector computes MRF3Net for history frames without adding losses.
#   - GDC needs radar_depth in the forward path.
#   - pts_voxel_encoder.in_channels=6 is the raw radar-point contract used by
#     SRP/voxel painting (the PFN weight layout itself is fixed and unchanged).
#
# Single-variable baseline counterpart:
#   TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_workers4.py
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head.py'

from mmcv import Config as _Config

_backward_cfg_path = (
    '/home/lurui/source/r4det_officialized_bundle_20261104/'
    'configs/r4det/TJ4D-R4Det_pretrain_2x4_12e.py')
_backward_projection = _Config.fromfile(
    _backward_cfg_path).model.backward_projection

load_from = '/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth'
find_unused_parameters = True

model = dict(
    seq_len=3,
    rssm_bptt_steps=0,
    use_backward_projection=True,
    backward_projection=_backward_projection,
    use_sa_radarnet=True,
    use_depth_supervision=False,
    use_props_supervision=False,
    use_msk2d_supervision=True,
    pts_voxel_encoder=dict(
        in_channels=6,
    ),
    depth_net=dict(
        use_radar_depth=True,
        loss_prob_weight=0.0,
        loss_abs_weight=0.0,
        loss_sam2_weight=0.0,
        relative_loss_weight=0.0,
    ),
    img_roi_head=dict(
        mask_roi_extractor=None,
        mask_head=None,
    ),
)

data = dict(
    workers_per_gpu=4,
    train=dict(dataset=dict(seq_len=3)),
    val=dict(seq_len=3),
    test=dict(seq_len=3),
)

checkpoint_config = dict(interval=2)
