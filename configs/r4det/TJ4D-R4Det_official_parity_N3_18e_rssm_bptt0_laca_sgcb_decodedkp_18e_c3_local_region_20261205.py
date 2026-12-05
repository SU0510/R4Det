# C3 arm: radar point-local-region hierarchical early encoding (direction 6).
#
# Base: TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py
# (DKP-det, GPU7 seed-0 18e anchor, Peak-3 45.0699). Protocol identical
# (GPU7 UUID lock, det seed 0, 18e, bs2 x GA6 NaNGuard, interval=1).
#
# SINGLE VARIABLE (prereg docs/evidence/c3_prereg_20261205.json):
# pts_voxel_encoder.type -> RadarPillarWithLocalRegion with the zero-initialised
# RadarLocalRegionEncoder delta (point -> 0.16 m cell stats -> multi-radius
# dw-conv interaction -> gather back -> zero-init Linear -> additive delta).
# All base voxel-encoder keys are inherited verbatim; the zero-init head makes
# the init forward bit-identical to the DKP-det base. Grid geometry is read
# from the official 9418d1 config (no hand-copy drift) and asserted.
custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb',
                               'me_rssm.nan_guard',
                               'me_rssm.radar_local_region'])
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py'

import os


def _official_config():
    from mmcv import Config
    return Config.fromfile(os.path.join(
        os.getcwd(), 'configs', 'r4det',
        'TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py'))


_official = _official_config()
_point_cloud_range = list(_official.point_cloud_range)
_voxel_size = list(_official.voxel_size)
del _official
del _official_config

# ---- the ONE model change ---------------------------------------------------
# mmcv merges this fragment recursively into the base pts_voxel_encoder dict;
# every base key (in_channels, feat_channels, voxel_size, point_cloud_range,
# legacy, with_velocity_snr_center) is inherited verbatim. The fragment must
# carry EXACTLY {type, local_region} (asserted below, dkp-style isolation).
model = dict(
    pts_voxel_encoder=dict(
        type='RadarPillarWithLocalRegion',
        local_region=dict(
            point_cloud_range=_point_cloud_range,
            # radar voxel/pillar grid = official voxel_size / 2 (0.16 m),
            # matching pts_voxel_layer and the PointPillarsScatter canvas.
            voxel_size=[_voxel_size[0] / 2, _voxel_size[1] / 2],
            out_channels=64,
            hidden_channels=64,
            dilations=[1, 4, 8],
            num_interaction_blocks=2,
            use_checkpoint=True,
        ),
    ),
)

# ---- contract assertions (fail fast at config parse time) --------------------
_frag = model['pts_voxel_encoder']
assert set(_frag.keys()) == {'type', 'local_region'}, (
    'isolation violation: the pts_voxel_encoder fragment must override ONLY '
    f'type + local_region, got {sorted(_frag.keys())}')
assert _frag['type'] == 'RadarPillarWithLocalRegion'
assert _frag['local_region']['point_cloud_range'] == [0, -39.68, -4, 69.12, 39.68, 2]
assert _frag['local_region']['voxel_size'] == [0.16, 0.16]
assert 'load_from' not in globals() and 'resume_from' not in globals(), (
    'C3 arm must not override load_from/resume_from (fresh 18e, base chain '
    'pretrained_tj4d.pth applies)')
