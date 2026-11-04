# Officialized feature/supervision stack on the corrected N3/BPTT0 mainline.
#
# Goal: keep the shared SGDet3D/R4Det components that the current mainline
# previously omitted, while explicitly excluding R4Det's own PDF and IGDR
# modules.
#
# Enabled relative to the current no2d_igdr mainline:
#   - GDC: depth_net.use_radar_depth=True.
#   - SRP: use_sa_radarnet=True and the six-channel radar-point contract.
#   - explicit 2D RPN.
#   - explicit 2D RoI bbox + VLSAM instance-mask supervision.
#   - full inherited depth family: probability, absolute, dense/SAM2 and
#     foreground-relative objectives.
#   - inherited FRPN/BEV proposal and range-view foreground supervision.
#
# Explicitly excluded:
#   - PDF / LACA / BackwardProjection: use_backward_projection=False.
#   - IGDR: use_igdr=False; the 2D mask head remains active for its own
#     supervision but cannot feed instance features into the BEV detector.
#
# The temporal model, head-v2, optimizer, schedule and data protocol remain
# those of the current N3/BPTT0 mainline.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head.py'

load_from = '/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth'
find_unused_parameters = True

model = dict(
    seq_len=3,
    rssm_bptt_steps=0,
    use_backward_projection=False,
    use_igdr=False,
    use_sa_radarnet=True,
    use_depth_supervision=True,
    use_props_supervision=True,
    use_msk2d_supervision=True,
    pts_voxel_encoder=dict(
        in_channels=6,
    ),
    depth_net=dict(
        use_radar_depth=True,
        # Match the repository's official 3D detection-stage depth recipe.
        loss_prob_weight=0.1,
        loss_abs_weight=0.01,
        loss_sam2_weight=0.02,
        # relative_loss_weight=0.04 is inherited from the current mainline.
    ),
)

data = dict(
    workers_per_gpu=4,
    train=dict(dataset=dict(seq_len=3)),
    val=dict(seq_len=3),
    test=dict(seq_len=3),
)

checkpoint_config = dict(interval=2)
