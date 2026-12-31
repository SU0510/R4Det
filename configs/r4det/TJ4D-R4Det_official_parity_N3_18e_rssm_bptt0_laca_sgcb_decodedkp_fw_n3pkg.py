# TRUNK config (2026-12-09, user-defined spine), n3v4-package edition.
# = ..._decodedkp_18e.py + sgcb decoded keypoints + the n3v3/n3v4 fw package
# (fwv1's five keys + neg_filter=True + boundary_margin=3.0).
# Code tree = r4det_n3v4_20261206 (= main repo @ 8d00793 copy): native BN
# closure (audited for n3v4), native neg_filter/boundary_margin support
# (R4Det.py fw_cfg plumbing), no .git.  Chosen over the older
# r4det_laca_sgcb_20261105 tree per user ruling "带BN修复的最新版" —
# porting the n3 fw package into the 11-05 tree would have been a chimera.
# Protocol caveats vs anchors (recorded): dkpdet anchor (45.0699) and fwv1
# (46.6240) ran the 11-05 tree; this arm runs the 8d00793 tree (fw machinery
# evolved: n3 target building + BN closure).  Launcher = non-distributed
# (fw family protocol; DDP x reentrant checkpoint is structurally
# incompatible, see §297 / crash evidence trunk_fwpkg_ddp_crash3x).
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
            neg_filter=True,
            boundary_margin=3.0,
        ),
    ),
)
