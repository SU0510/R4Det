# N3 BPTT0 baseline + C3 height preservation (height bins folded into channels).
#
# Single intended variable versus TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0:
# the LSS splat keeps 3 height bins over z in [-4, 2] (2 m each) instead of 1,
# and the detector folds those bins into the channel axis instead of averaging
# them away.  Rationale, gates and failure readings:
# docs/c3_height_binning_prereg_20261026.md.
#
# Two facts worth knowing before reading results:
#   * the baseline's zbound bin is 6.00, so its splat yields Z=1 and the
#     `mean(-1)` it applies is a no-op -- C3 has to raise Z first;
#   * anchors and the point/radar voxel layers keep voxel_size unchanged, so the
#     only tensors that change shape are the image BEV map and the fusion input
#     (256 -> 256*3);
#   * widening the fusion input is *not* an init confound: pretrained_tj4d.pth
#     carries the old `cross_attention.reduce_mixBEV.*` fusion and the baseline's
#     load report lists `cross_attention.fusion_conv.*` (conv + BN) under missing
#     keys, so both arms train the fusion conv from scratch.  No derived
#     checkpoint is needed and load_from stays the stock one.

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

# 3 bins over [-4, 2]; x/y resolution untouched so anchors stay identical.
c3_grid_config = {
    'xbound': [0, 69.12, 0.32],
    'ybound': [-39.68, 39.68, 0.32],
    'zbound': [-4, 2, 2.0],
    'dbound': [1.0, 73, 1.0]}

model = dict(
    height_fold='channel',
    grid_config=c3_grid_config,
    img_view_transformer=dict(grid_config=c3_grid_config),
    depth_net=dict(grid_config=c3_grid_config),
    # image BEV is [B, 256*3, H, W] after the fold
    RCFusion=dict(img_channels=256 * 3),
)
