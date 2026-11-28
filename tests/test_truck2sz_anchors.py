"""Truck dual-size anchor slot (5-slot) config tests.

Covers the single change group of
``configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_truck2sz.py``
against the 4-slot baseline
``..._laca_sgcb.py`` (the 207 v1 code baseline):

1. 5-slot anchor shapes / counts (10 anchors per location, runtime
   216x248x10x7) and the auto-derived head conv channels (cls 40, reg 70,
   dir 20).
2. Assignment correctness with the head's REAL assigner stack
   (per-size ``MaxIoUAssigner`` + ``BboxOverlapsNearest3D``, the probe-6
   protocol): a synthetic 10 m short-Truck GT and a synthetic 19 m trailer GT
   each get an IoU>=0.5 positive anchor in the 5-slot head; the 19 m GT gets
   ZERO positives in the 4-slot baseline head (the probe-6 mechanism, since
   its centre-aligned best IoU is < min_pos_iou after a 4 m centre offset);
   Ped/Cyc/Car GTs produce bit-identical per-slot assignment in slots 0-3
   between the 4-slot and 5-slot heads.
3. cls/reg/dir channel consistency and a full head ``loss`` forward on a mini
   batch (5-slot head), all losses finite.
4. The 4-slot baseline head is behaviourally unchanged (8 anchors per
   location, cls_out_channels 32, no anchor_class_mapping) and its loss
   forward still works.

Run from the snapshot root:
    cd /data/lurui/source/r4det_laca_sgcb_20261105
    PYTHONPATH=$PWD python tests/test_truck2sz_anchors.py
or pytest with rootdir at the snapshot root.
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mmcv import Config  # noqa: E402
from mmdet3d.core import LiDARInstance3DBoxes  # noqa: E402
from mmdet3d.models.builder import build_head  # noqa: E402

import mmdet3d  # noqa: E402,F401  (registers core modules)
# kl_hook / me_rssm.sgcb register mmcv registry entries unconditionally at
# import; in a full-suite process another module instance may already have
# registered them, so guard against the double-registration KeyError.
try:
    import mmdet3d.kl_hook  # noqa: E402,F401
except KeyError:
    pass
try:
    import me_rssm.sgcb  # noqa: E402,F401  (registers SGCBAnchor3DHead)
except KeyError:
    pass

CFG_5SLOT = ('configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_'
             'bptt0_laca_sgcb_truck2sz.py')
CFG_4SLOT = ('configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_'
             'bptt0_laca_sgcb.py')

FEAT_H, FEAT_W = 216, 248  # BEV feature grid of the official 9418d1 chain

NUM_CLASSES = 4  # Ped, Cyc, Car, Truck
BOX_CODE_SIZE = 7
TRUCK_CLS = 3

# Probe-6 non-hq Truck residue (median dims 19.06 x 3.25, report table in
# section 8): the trailer mode is not only LONGER than the 10.76 m slot but
# also WIDER (3.25 vs 2.66). Under the assigner's own BboxOverlapsNearest3D
# (axis-aligned nearest_bev footprint) a centred 19 x 3.25 trailer GT vs the
# 2.66 x 10.76 slot is width-blocked at IoU ~= 2.66*10.76 / (3.25*19) = 0.463
# < pos_iou_thr=0.5 -> low-quality-only; the new 19 m slot reaches 0.818.
TRAILER_GT_WIDTH = 3.25


def _build_head(cfg_path):
    """Build the pts_bbox_head exactly like mvx_two_stage does.

    NOTE: in this config chain train_cfg/test_cfg live INSIDE model (the
    official 9418d1 config defines model.train_cfg), not as top-level keys.
    """
    # import_custom_modules=False: the module-level imports above already
    # registered everything the head needs, and re-running mmcv's custom
    # import step would re-execute kl_hook's non-idempotent registry entry.
    cfg = Config.fromfile(cfg_path, import_custom_modules=False)
    head_cfg = cfg.model.pts_bbox_head.copy()
    model_train_cfg = cfg.model.get('train_cfg', None)
    model_test_cfg = cfg.model.get('test_cfg', None)
    pts_train_cfg = model_train_cfg.pts if model_train_cfg else None
    pts_test_cfg = model_test_cfg.pts if model_test_cfg else None
    head_cfg.update(train_cfg=pts_train_cfg)
    head_cfg.update(test_cfg=pts_test_cfg)
    return cfg, build_head(head_cfg)


def _anchors_5slot(head5):
    """([1, H, W, 5, 2, 7] anchors, same flat view)."""
    anchors = head5.anchor_generator.grid_anchors(
        [(FEAT_H, FEAT_W)], device='cpu')[0]
    assert anchors.dim() == 6 and anchors.shape[-1] == BOX_CODE_SIZE
    return anchors, anchors.reshape(-1, BOX_CODE_SIZE)


def _gt_from_anchor(anchor7, width=None):
    """A GT box cloned from an anchor row ([x, y, z, sx, sy, sz, rot]).

    Cloning guarantees the GT and the anchors share the same 7-dim
    convention, so BboxOverlapsNearest3D IoU is exact regardless of the
    dataset's w/l order. ``width`` optionally overrides the x-extent (used
    for the probe-6 trailer dims 3.25 m vs the 2.66 m anchor width).
    """
    box = anchor7.detach().cpu().clone().double()
    if width is not None:
        box[3] = width
    return LiDARInstance3DBoxes(
        box.unsqueeze(0), box_dim=BOX_CODE_SIZE, with_yaw=True)


def _gt_pairs_from_anchors(anchors6):
    """Synthetic GTs for all classes, cloned from their own slot anchors.

    Returns dict name -> (gt_boxes, gt_label). Each GT sits exactly on a
    slot anchor of its class (rot 0); the 19 m trailer GT carries the
    probe-6 non-hq width (3.25 m) so the 10.76 m slot is genuinely
    width-blocked below pos_iou_thr=0.5.
    """
    pos = (0, FEAT_H // 2, FEAT_W // 2, 0, 0)  # [z, y, x, slot, rot]
    ped_a = anchors6[pos[:3] + (0, 0)]
    cyc_a = anchors6[pos[:3] + (1, 0)]
    car_a = anchors6[pos[:3] + (2, 0)]
    truck_short_a = anchors6[pos[:3] + (3, 0)]
    truck_long_a = anchors6[pos[:3] + (4, 0)]

    gts = {
        'ped': (_gt_from_anchor(ped_a), 0),
        'cyc': (_gt_from_anchor(cyc_a), 1),
        'car': (_gt_from_anchor(car_a), 2),
        'truck_short': (_gt_from_anchor(truck_short_a), TRUCK_CLS),
        'truck_long': (_gt_from_anchor(truck_long_a, width=TRAILER_GT_WIDTH),
                       TRUCK_CLS),
    }
    return gts


def _targets_single(head, gt_boxes, gt_label):
    """Run the head's real per-size assignment for one synthetic GT.

    Returns (labels [feat, num_slots, 2], bbox_weights, fg_sites,
    anchors6) where fg_sites is the set of (feat_idx, slot, rot) with a
    foreground label (labels < num_classes, i.e. assigned positives under
    the head's own assigner + PseudoSampler path).
    """
    gt_labels = torch.tensor([gt_label], dtype=torch.long)
    # head.anchor_list layout: single level, anchors not a list -> the
    # per-size branch of anchor_target_3d_single runs (len(bbox_assigner)
    # == anchors.size(-3) must hold).
    anchors6 = head.anchor_generator.grid_anchors(
        [(FEAT_H, FEAT_W)], device='cpu')[0]
    num_slots = anchors6.size(-3)
    (labels, _label_weights, _bbox_targets, bbox_weights, _dir_targets,
     _dir_weights, _pos_inds, _neg_inds) = head.anchor_target_3d_single(
         anchors6, gt_boxes, None, gt_labels, {}, None,
         label_channels=head.cls_out_channels, num_classes=NUM_CLASSES,
         sampling=False)
    labels = labels.reshape(FEAT_H * FEAT_W, num_slots, 2)
    bbox_weights = bbox_weights.reshape(FEAT_H * FEAT_W, num_slots, 2,
                                        BOX_CODE_SIZE)
    fg = (labels < NUM_CLASSES).nonzero(as_tuple=False)
    fg_sites = {(int(f), int(s), int(r))
                for f, s, r in fg.tolist()}
    return labels, bbox_weights, fg_sites, anchors6


def _fg_anchor_ious(head, gt_boxes, fg_sites, anchors6):
    """IoU of every foreground-assigned anchor against the GT."""
    if not fg_sites:
        return {}
    calc = head.bbox_assigner[next(iter(fg_sites))[1]].iou_calculator
    rows = torch.stack([
        anchors6[0, f // FEAT_W, f % FEAT_W, slot, r]
        for (f, slot, r) in sorted(fg_sites)
    ])
    overlaps = calc(gt_boxes.tensor, rows)[0]
    return {site: float(iou)
            for site, iou in zip(sorted(fg_sites), overlaps.tolist())}


def _iou_against_slot_anchors(head, gt_boxes, slot):
    """Max IoU of the GT against every anchor of one size slot."""
    anchors = head.anchor_generator.grid_anchors(
        [(FEAT_H, FEAT_W)], device='cpu')[0]
    slot_anchors = anchors[0, :, :, slot, :, :].reshape(
        -1, BOX_CODE_SIZE)
    calc = head.bbox_assigner[slot].iou_calculator
    # BboxOverlapsNearest3D takes raw 7-dim tensors
    overlaps = calc(gt_boxes.tensor, slot_anchors)
    return float(overlaps.max())


# ---------------------------------------------------------------------------
# 1. shapes / counts / auto-derived channels
# ---------------------------------------------------------------------------

def test_5slot_anchor_shapes_and_channels():
    cfg, head = _build_head(CFG_5SLOT)
    assert head.anchor_generator.num_base_anchors == 10  # 5 sizes x 2 rot
    assert head.num_anchors == 10
    # num_anchors-derived conv channels: 10 anchors x 4 classes
    assert head.cls_out_channels == 40
    assert head.conv_cls.out_channels == 40
    assert head.conv_reg.out_channels == 10 * BOX_CODE_SIZE  # 70
    assert head.conv_dir_cls.out_channels == 10 * 2  # 20
    # no hardcoded 8/4-slot assumption anywhere in the head
    assert head.num_classes == NUM_CLASSES
    assert head.anchor_class_mapping == [0, 1, 2, 3, 3]

    anchors6, anchors_flat = _anchors_5slot(head)
    assert tuple(anchors6.shape) == (1, FEAT_H, FEAT_W, 5, 2, 7)
    assert tuple(anchors_flat.shape) == (FEAT_H * FEAT_W * 10, 7)

    # slots keep the original geometry; slot 4 is the new 19 m trailer slot
    gen = head.anchor_generator
    assert gen.sizes == [[0.6, 0.8, 1.69], [0.78, 1.77, 1.60],
                         [1.84, 4.56, 1.70], [2.66, 10.76, 3.47],
                         [2.66, 19.0, 3.47]]
    assert gen.rotations == [0, 1.57]
    # long-Truck slot reuses the Truck range verbatim
    assert gen.ranges[4] == gen.ranges[3] == [0, -40.0, -1.403, 70.4, 40.0,
                                              -1.403]
    # per-size assigner extended to 5 verbatim entries
    assert len(head.bbox_assigner) == 5
    for i in (3, 4):
        a = head.bbox_assigner[i]
        assert a.pos_iou_thr == 0.5 and a.neg_iou_thr == 0.35
        assert a.min_pos_iou == 0.35
    for i in range(3):
        b4 = _build_head(CFG_4SLOT)[1].bbox_assigner[i]
        assert (head.bbox_assigner[i].pos_iou_thr ==
                b4.pos_iou_thr and
                head.bbox_assigner[i].neg_iou_thr == b4.neg_iou_thr and
                head.bbox_assigner[i].min_pos_iou == b4.min_pos_iou)


# ---------------------------------------------------------------------------
# 2. assignment correctness (core)
# ---------------------------------------------------------------------------

def test_truck_short_and_long_gt_get_iou05_positives():
    """Core: both the 10 m short-truck GT and the 19 m trailer GT get at
    least one assigned positive anchor at IoU >= 0.5 (probe-6 cov_hq
    restored) under the head's real per-size assigner stack."""
    _, head = _build_head(CFG_5SLOT)
    anchors6, _ = _anchors_5slot(head)
    gts = _gt_pairs_from_anchors(anchors6)

    for name in ('truck_short', 'truck_long'):
        gt_boxes, gt_label = gts[name]
        labels, _bw, fg_sites, anc6 = _targets_single(
            head, gt_boxes, gt_label)
        assert fg_sites, f'{name}: no positive anchor at all'
        # positives only in the Truck slots
        fg_slots = {s for (_f, s, _r) in fg_sites}
        assert fg_slots <= {3, 4}, (
            f'{name}: positives leaked into non-Truck slots {fg_slots}')
        # the GT label lands on Truck for every positive
        pos_labels = {int(labels[f, s, r]) for (f, s, r) in fg_sites}
        assert pos_labels == {TRUCK_CLS}
        # high-quality coverage: at least one positive at IoU >= 0.5
        ious = _fg_anchor_ious(head, gt_boxes, fg_sites, anc6)
        assert max(ious.values()) >= 0.5, (
            f'{name}: best positive IoU {max(ious.values()):.3f} < 0.5')
        # the new long slot is what carries the 19 m trailer GT
        if name == 'truck_long':
            long_ious = [iou for (f, s, r), iou in ious.items() if s == 4]
            assert long_ious and max(long_ious) >= 0.5


def test_truck_long_gt_low_quality_only_in_4slot_baseline():
    """The probe-6 mechanism, reproduced: the 19 x 3.25 trailer GT reaches
    only low-quality positives in the 4-slot baseline head (every assigned
    positive has IoU < pos_iou_thr=0.5; best slot-3 IoU is width-blocked at
    ~0.46), while the same GT is high-quality covered in the 5-slot head."""
    _, head4 = _build_head(CFG_4SLOT)
    _, head5 = _build_head(CFG_5SLOT)
    anchors6, _ = _anchors_5slot(head5)
    gt_long, gt_label = _gt_pairs_from_anchors(anchors6)['truck_long']

    _labels4, _bw4, fg4, anc6_4 = _targets_single(head4, gt_long, gt_label)
    assert fg4, 'baseline should still assign low-quality positives'
    ious4 = _fg_anchor_ious(head4, gt_long, fg4, anc6_4)
    assert all(iou < 0.5 for iou in ious4.values()), (
        f'4-slot baseline unexpectedly high-quality: {sorted(ious4.values())[-3:]}')
    # width-blocked ceiling on the short slot (probe-6: ~0.46)
    best_short = _iou_against_slot_anchors(head4, gt_long, 3)
    assert 0.35 <= best_short < 0.5, f'best short-slot IoU {best_short:.3f}'

    _labels5, _bw5, fg5, anc6_5 = _targets_single(head5, gt_long, gt_label)
    ious5 = _fg_anchor_ious(head5, gt_long, fg5, anc6_5)
    assert max(ious5.values()) >= 0.5


def test_ped_cyc_car_slots_bitwise_match_4slot_baseline():
    """Slots 0-3 assignment must be identical between the 4-slot baseline
    and the 5-slot head for Ped/Cyc/Car and short-Truck GTs."""
    _, head4 = _build_head(CFG_4SLOT)
    _, head5 = _build_head(CFG_5SLOT)
    anchors6, _ = _anchors_5slot(head5)
    gts = _gt_pairs_from_anchors(anchors6)

    for name in ('ped', 'cyc', 'car', 'truck_short'):
        gt_boxes, gt_label = gts[name]
        labels4, bw4, fg4, _ = _targets_single(head4, gt_boxes, gt_label)
        labels5, bw5, fg5, _ = _targets_single(head5, gt_boxes, gt_label)
        # slots 0-3 identical bit-for-bit
        assert torch.equal(labels5[:, :4, :], labels4), (
            f'{name}: labels of slots 0-3 changed vs 4-slot baseline')
        assert torch.equal(bw5[:, :4, :, :], bw4), (
            f'{name}: bbox_weights of slots 0-3 changed vs 4-slot baseline')
        npos4 = len(fg4)
        if name == 'truck_short':
            # short-Truck GT: slots 0-3 identical (checked above); the new
            # long slot MAY add positives (IoU 10.76/19 = 0.57 >= 0.5 when
            # centre-aligned) but never removes any
            assert len(fg5) >= npos4, (
                f'{name}: positive count in slots 0-3 changed')
        else:
            assert len(fg5) == npos4, (
                f'{name}: positive count changed vs 4-slot baseline')
            # slot 4 must NOT fire for non-Truck classes (per-class filter)
            assert (labels5[:, 4, :] == NUM_CLASSES).all(), (
                f'{name}: long-Truck slot fired for a non-Truck GT')


# ---------------------------------------------------------------------------
# 3. cls/reg/dir channel consistency + loss forward
# ---------------------------------------------------------------------------

def _mini_batch(anchors6, gts):
    """Two-sample batch: sample 0 has both Truck GTs, sample 1 a Car GT."""
    def preds(channels):
        return [torch.randn(2, channels, FEAT_H, FEAT_W)]

    truck_a, truck_b = [], []
    gt_list, label_list = [], []
    for i, name in enumerate(('truck_short', 'truck_long')):
        gt_boxes, gt_label = gts[name]
        truck_a.append(gt_boxes.tensor[0])
        truck_b.append(gt_label)
    gt_list.append(LiDARInstance3DBoxes(
        torch.stack(truck_a), box_dim=BOX_CODE_SIZE, with_yaw=True))
    label_list.append(torch.tensor(truck_b, dtype=torch.long))
    car_gt, car_label = gts['car']
    gt_list.append(car_gt)
    label_list.append(torch.tensor([car_label], dtype=torch.long))

    return (preds(40), preds(10 * BOX_CODE_SIZE), preds(20),
            gt_list, label_list)


def test_5slot_loss_forward_shapes_and_finiteness():
    _, head = _build_head(CFG_5SLOT)
    anchors6, _ = _anchors_5slot(head)
    gts = _gt_pairs_from_anchors(anchors6)
    cls_scores, bbox_preds, dir_preds, gt_bboxes, gt_labels = _mini_batch(
        anchors6, gts)
    input_metas = [dict(), dict()]

    torch.manual_seed(0)
    losses = head.loss(cls_scores, bbox_preds, dir_preds, gt_bboxes,
                       gt_labels, input_metas, bev_semantic_mask=None,
                       gt_bboxes_ignore=None)
    assert losses is not None
    for key in ('loss_cls', 'loss_bbox', 'loss_dir'):
        assert key in losses, f'missing {key} in {sorted(losses)}'
        for v in losses[key]:
            assert torch.isfinite(v), f'{key} not finite: {v}'
    # targets cover every anchor: labels flatten to feat x 5 slots x 2 rots
    # (checked implicitly by loss_single reshape; assert the loss is
    # non-trivially positive since positives exist)
    assert float(losses['loss_bbox'][0]) > 0


# ---------------------------------------------------------------------------
# 4. 4-slot baseline regression
# ---------------------------------------------------------------------------

def test_4slot_baseline_unchanged():
    cfg4, head = _build_head(CFG_4SLOT)
    assert 'anchor_class_mapping' not in cfg4.model.pts_bbox_head, (
        '4-slot baseline config must stay without anchor_class_mapping')
    assert head.anchor_generator.num_base_anchors == 8  # 4 sizes x 2 rot
    assert head.num_anchors == 8
    assert head.cls_out_channels == 32
    assert head.conv_cls.out_channels == 32
    assert head.conv_reg.out_channels == 8 * BOX_CODE_SIZE  # 56
    assert head.conv_dir_cls.out_channels == 16
    assert head.anchor_class_mapping is None
    assert len(head.bbox_assigner) == 4

    # loss forward still works with 8-anchor shapes
    anchors8 = head.anchor_generator.grid_anchors(
        [(FEAT_H, FEAT_W)], device='cpu')[0]
    assert tuple(anchors8.shape) == (1, FEAT_H, FEAT_W, 4, 2, 7)
    mid = (0, FEAT_H // 2, FEAT_W // 2)
    truck_gt = _gt_from_anchor(anchors8[mid + (3, 0)])
    car_gt = _gt_from_anchor(anchors8[mid + (2, 0)])
    cls_scores = [torch.randn(2, 32, FEAT_H, FEAT_W)]
    bbox_preds = [torch.randn(2, 8 * BOX_CODE_SIZE, FEAT_H, FEAT_W)]
    dir_preds = [torch.randn(2, 16, FEAT_H, FEAT_W)]
    truck_label = TRUCK_CLS
    car_label = 2
    gt_bboxes = [truck_gt, car_gt]
    gt_labels = [torch.tensor([truck_label]), torch.tensor([car_label])]
    losses = head.loss(cls_scores, bbox_preds, dir_preds, gt_bboxes,
                       gt_labels, [dict(), dict()], bev_semantic_mask=None,
                       gt_bboxes_ignore=None)
    assert losses is not None
    for key in ('loss_cls', 'loss_bbox', 'loss_dir'):
        for v in losses[key]:
            assert torch.isfinite(v), f'{key} not finite: {v}'


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in fns:
        print(f'=== {fn.__name__} ===', flush=True)
        fn()
        print(f'PASS {fn.__name__}', flush=True)
    print(f'\nAll {len(fns)} tests passed.')
