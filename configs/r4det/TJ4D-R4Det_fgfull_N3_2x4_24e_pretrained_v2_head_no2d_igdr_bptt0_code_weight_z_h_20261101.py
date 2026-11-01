_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

# Geometry arm A8: keep the matched N3/BPTT0 recipe and reweight only the
# decoded-box SmoothL1 code dimensions. The legacy box code order is
# [x, y, z, w, l, h, sin(yaw), cos(yaw)].
model = dict(
    train_cfg=dict(
        pts=dict(
            # Anchor3DHead applies this mask to the positive-box SmoothL1
            # weights in encoded [x, y, z, w, l, h, sin, cos] order.
            code_weight=[2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0])))
