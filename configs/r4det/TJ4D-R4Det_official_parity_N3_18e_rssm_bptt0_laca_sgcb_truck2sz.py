# Truck dual-size anchor slots (short medium-duty + ~19 m trailer mode).
#
# Base: TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py (LACA+SGCB
# v1, the code baseline of the 207 v1 run). EVERYTHING except the anchor
# generator group is inherited verbatim (LACA, SGCB v1, KL schedule, BPTT0,
# 18e cosine, bs2 x GA6, pretrained_tj4d.pth load).
#
# Evidence (probe 6, diagnostics_20261108/probe6_pos_coverage/ + the
# train-set Truck length bimodality check):
# - The single Truck anchor slot [2.66, 10.76, 3.47] undershoots the ~19 m
#   trailer mode: 13.8% of moderate Truck GTs have no IoU>=0.5 anchor and
#   2.7% get zero supervision; non-hq group length median 19.06 m, 82.6% >14m.
# - Train-set Truck length is bimodal: 6.9-12 m short trucks (~75%) plus a
#   14-20 m trailer mode (23.6%, peak 18-20 m). A single enlarged slot is a
#   bad trade (14.5 m pushes 28.8% of 7-8 m short trucks below the hq line,
#   centre-simulation hq 97.2% -> 79.6%), so the slot must be dual-size.
#
# Unique variable of this run (single change group = anchor generator):
# 1. sizes: 4 -> 5 slots = [Ped, Cyc, Car, Truck short (10.76 m), Truck long
#    (19.0 m)]; rotations stay [0, 1.57]; the long-Truck range reuses the
#    Truck range verbatim (size_per_range=True requires len(ranges)==5).
# 2. anchor_class_mapping = [0, 1, 2, 3, 3]: slot 4 maps to Truck (class 3)
#    in the per-slot per-class assignment (train_mixins.py
#    anchor_target_3d_single, assign_per_class=True), so both Truck slots
#    compete for Truck GTs while Ped/Cyc/Car slots keep their behaviour.
# 3. train_cfg.pts.assigner extended 4 -> 5 entries: the Truck assigner dict
#    is duplicated verbatim for the long-Truck slot (per-size assigner list
#    must have one entry per size slot).
#
# Channel derivation: cls_out_channels / conv_reg / conv_dir are all derived
# from anchor_generator.num_base_anchors in Anchor3DHead._init_layers
# (num_anchors = num_sizes * num_rot = 5 * 2 = 10), so cls_out_channels goes
# 8*4=32 -> 10*4=40 with no hardcoded slot count anywhere in the head.
# The pretrained head convs (32/56/16 channels) therefore keep their
# backbone/LACA/SGCB-agnostic parts and re-initialise the head convs (normal
# init, std 0.01 / bias 0.01) -- the expected cost of any anchor-geometry
# change; the 4-slot baseline behaviour is untouched.
custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb'])
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

model = dict(
    pts_bbox_head=dict(
        # slot -> class index for per-slot per-class assignment
        # (slots: 0 Ped, 1 Cyc, 2 Car, 3 Truck short, 4 Truck long)
        anchor_class_mapping=[0, 1, 2, 3, 3],
        anchor_generator=dict(
            _delete_=True,
            type='Anchor3DRangeGenerator',
            ranges=[
                [0, -40.0, -1.163, 70.4, 40.0, -1.163],  # Ped
                [0, -40.0, -1.353, 70.4, 40.0, -1.353],  # Cyc
                [0, -40.0, -1.363, 70.4, 40.0, -1.363],  # Car
                [0, -40.0, -1.403, 70.4, 40.0, -1.403],  # Truck short
                [0, -40.0, -1.403, 70.4, 40.0, -1.403],  # Truck long (same
                                                         # range, verbatim)
            ],
            sizes=[
                [0.6, 0.8, 1.69],    # Ped
                [0.78, 1.77, 1.60],  # Cyc
                [1.84, 4.56, 1.70],  # Car
                [2.66, 10.76, 3.47],  # Truck short (original slot)
                [2.66, 19.0, 3.47],   # Truck long (~19 m trailer mode)
            ],
            rotations=[0, 1.57],
            reshape_out=False),
    ),
    # NOTE: in this config chain train_cfg/test_cfg live INSIDE model (the
    # official 9418d1 config defines model.train_cfg), not as top-level keys.
    # Per-size assigner list: one entry per size slot. Slots 0-2 are inherited
    # verbatim from the official 9418d1 config; the Truck assigner dict is
    # duplicated verbatim for the long-Truck slot (slots 3 and 4).
    train_cfg=dict(
        pts=dict(
            assigner=[
                dict(  # slot 0: Pedestrian
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.35,
                    neg_iou_thr=0.2,
                    min_pos_iou=0.2,
                    ignore_iof_thr=-1),
                dict(  # slot 1: Cyclist
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.35,
                    neg_iou_thr=0.2,
                    min_pos_iou=0.2,
                    ignore_iof_thr=-1),
                dict(  # slot 2: Car
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.5,
                    neg_iou_thr=0.35,
                    min_pos_iou=0.35,
                    ignore_iof_thr=-1),
                dict(  # slot 3: Truck short (original Truck assigner, verbatim)
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.5,
                    neg_iou_thr=0.35,
                    min_pos_iou=0.35,
                    ignore_iof_thr=-1),
                dict(  # slot 4: Truck long (Truck assigner duplicated verbatim)
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.5,
                    neg_iou_thr=0.35,
                    min_pos_iou=0.35,
                    ignore_iof_thr=-1),
            ],
            allowed_border=0,
            pos_weight=-1,
            debug=False),
    ),
)
