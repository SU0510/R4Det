# TRUNK config (2026-12-09, user-defined spine): LACA + SGCB(decoded-kp) + DKP + fw v1.
# = ..._decodedkp_18e.py + the future_write block from ..._future_write.py
# (fwv1's exact package, same snapshot both arms ran from).
# First run of the 4-component composition. Prereg: docs/trunk_fwpkg_prereg_20261209.md
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py'

model = dict(
    pts_bbox_head=dict(
        sgcb=dict(
            keypoints='decoded_4corners_4mids'),
    ),
    temporal_fusion=dict(
        future_write=dict(
            head_hidden_dim=128,
            loss_weight=0.1,
            match_dist=2.0,
            radar_zero_only=False,
            context_radius=1,
            z_tolerance=0.3,
        ),
    ),
)
