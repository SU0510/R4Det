_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

# Geometry arm A8: keep the matched N3/BPTT0 recipe and reweight only the
# head-level encoded-box SmoothL1 code dimensions. Anchor3DHead applies
# SmoothL1 to the 7-D regression code [x, y, z, w, l, h, yaw_residual];
# direction is supervised by its separate direction-classification loss.
model = dict(
    train_cfg=dict(
        pts=dict(
            # Anchor3DHead applies this mask to the positive-box SmoothL1
            # weights in encoded [x, y, z, w, l, h, sin, cos] order.
            code_weight=[2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 1.0])))
