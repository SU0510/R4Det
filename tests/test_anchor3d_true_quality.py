"""Actual Anchor3DHead target/gradient/ranking contracts; no AP claim."""
import importlib.util
from pathlib import Path
import sys
import math
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import training_old_version
training_old_version.use_old_version()
from mmcv import ConfigDict
from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead
import mmdet3d.models.dense_heads.anchor3d_head as head_module
from mmdet3d.models.dense_heads.iou3d_quality import (
    aligned_bottom_iou3d, fuse_iou3d_scores, fuse_iou3d_scores_per_class)
from mmdet3d.core.bbox import LiDARInstance3DBoxes


def make_head(**extra):
    kwargs = dict(num_classes=2, in_channels=4, feat_channels=4,
        anchor_generator=dict(type='Anchor3DRangeGenerator',
            ranges=[[0.,0.,0.,1.,1.,0.]], sizes=[[2.,4.,2.]], rotations=[0.,1.57]),
        train_cfg=ConfigDict(assigner=dict(type='MaxIoUAssigner',
            iou_calculator=dict(type='BboxOverlapsNearest3D'),
            pos_iou_thr=.5,neg_iou_thr=.3,min_pos_iou=.3),pos_weight=-1),
        test_cfg=ConfigDict(nms_pre=1,score_thr=0.,max_num=10,
            use_rotate_nms=True,nms_thr=.1),
        loss_cls=dict(type='FocalLoss',use_sigmoid=True),
        use_iou_branch=True)
    kwargs.update(extra)
    return Anchor3DHead(**kwargs)


def loss_inputs(head, batch=1, empty=False, quality=None, yaw=0.):
    # H1,W2,A2 -> four anchors/frame; non-contiguous positives test flatten order.
    anchors=torch.tensor([[0.,0.,0.,2.,4.,2.,0.],
                          [0.,0.,0.,2.,4.,2.,1.57],
                          [5.,0.,0.,2.,4.,2.,0.],
                          [5.,0.,0.,2.,4.,2.,1.57]])
    labels=torch.full((batch,4),2,dtype=torch.long)
    if not empty:labels[:,[0,3]]=0
    pred=torch.zeros(batch,14,1,2,requires_grad=True)
    # True yaw changes overlap even though xy centre stays fixed.
    with torch.no_grad():pred[:,6,:,:]=yaw;pred[:,13,:,:]=yaw
    gt=torch.zeros(batch,4,7)
    weights=torch.zeros_like(gt);weights[labels<2]=1
    q=(torch.full((batch,2,1,2),.5,requires_grad=True) if quality is None else quality)
    return dict(cls_score=torch.zeros(batch,4,1,2,requires_grad=True),bbox_pred=pred,
        dir_cls_preds=torch.zeros(batch,4,1,2,requires_grad=True),labels=labels,
        label_weights=torch.ones(batch,4),bbox_targets=gt,bbox_weights=weights,
        dir_targets=torch.zeros(batch,4,dtype=torch.long),dir_weights=(labels<2).float(),
        iou_pred=q,anchors=anchors,num_total_samples=max(1,int((labels<2).sum())))


def test_real_batch_loss_handles_empty_partial_and_all_ignored_gt():
    from mmdet.models.detectors.base import BaseDetector

    def parse(losses):
        total, log_vars = BaseDetector._parse_losses(None, losses)
        assert torch.isfinite(total)
        assert all(math.isfinite(value) for value in log_vars.values())

    empty_box = LiDARInstance3DBoxes(torch.empty((0, 7)))
    empty_label = torch.empty((0,), dtype=torch.long)
    head = make_head()
    cls_scores, bbox_preds, dir_preds = head(
        [torch.randn(2, 4, 1, 2)])
    metas = [dict(box_type_3d=LiDARInstance3DBoxes)
             for _ in range(2)]
    losses = head.loss(
        cls_scores, bbox_preds, dir_preds,
        [empty_box, empty_box], [empty_label, empty_label], metas)
    parse(losses)
    assert 'loss_iou' in losses
    assert len(losses['loss_iou']) == 1
    assert float(losses['loss_iou'][0]) == 0.0

    one_box = LiDARInstance3DBoxes(torch.tensor([
        [0.0, 0.0, 0.0, 2.0, 4.0, 2.0, 0.0],
    ]), box_dim=7)
    losses = head.loss(
        cls_scores, bbox_preds, dir_preds,
        [one_box, empty_box], [torch.tensor([0]), empty_label], metas)
    parse(losses)
    assert 'loss_iou' in losses

    ignored_head = make_head(train_cfg=ConfigDict(
        assigner=dict(
            type='MaxIoUAssigner',
            iou_calculator=dict(type='BboxOverlapsNearest3D'),
            pos_iou_thr=.5, neg_iou_thr=.3, min_pos_iou=.3,
            ignore_iof_thr=0.1),
        pos_weight=-1))
    cls_scores, bbox_preds, dir_preds = ignored_head(
        [torch.randn(2, 4, 1, 2)])
    ignored_box = LiDARInstance3DBoxes(torch.tensor([
        [0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 0.0],
    ]), box_dim=7)
    losses = ignored_head.loss(
        cls_scores, bbox_preds, dir_preds,
        [empty_box, empty_box], [empty_label, empty_label], metas,
        gt_bboxes_ignore=[ignored_box, ignored_box])
    parse(losses)


def test_real_loss_without_direction_is_parseable_with_no_positives(monkeypatch):
    from mmdet.models.detectors.base import BaseDetector

    head = make_head(use_direction_classifier=False, use_iou_branch=False)
    feats = [torch.randn(1, 4, 1, 2)]
    cls_score, bbox_pred, dir_pred = head(feats)
    assert dir_pred == [None]

    monkeypatch.setattr(
        head, 'anchor_target_3d',
        lambda *args, **kwargs: (
            [torch.full((4,), 2, dtype=torch.long)],
            [torch.ones((4,))],
            [torch.zeros((4, 7))],
            [torch.zeros((4, 7))],
            [torch.zeros((4,), dtype=torch.long)],
            [torch.zeros((4,))],
            0, 0))
    boxes = LiDARInstance3DBoxes(torch.empty((0, 7)))
    losses = head.loss(
        cls_score, bbox_pred, dir_pred, [boxes],
        [torch.empty((0,), dtype=torch.long)],
        [dict(box_type_3d=LiDARInstance3DBoxes)])

    assert 'loss_dir' not in losses
    assert 'loss_iou' not in losses
    total, log_vars = BaseDetector._parse_losses(None, losses)
    assert torch.isfinite(total)
    assert {'loss_cls', 'loss_bbox', 'loss'} <= set(log_vars)


def test_legacy_centerness_no_positive_keeps_differentiable_iou_loss():
    head = make_head(iou_target_type='legacy_centerness')
    inputs = loss_inputs(head, empty=True)
    _, _, _, loss_iou, _ = head.loss_single(**inputs)

    assert loss_iou is not None
    assert float(loss_iou) == 0.0
    loss_iou.backward()
    assert inputs['iou_pred'].grad is not None
    assert torch.count_nonzero(inputs['iou_pred'].grad) == 0


def test_true_target_sees_height_size_and_yaw():
    a=torch.tensor([[0.,0.,0.,2.,4.,2.,0.]]).repeat(4,1)
    b=a.clone();b[1,2]=1.;b[2,5]=1.;b[3,6]=math.pi/2
    q=aligned_bottom_iou3d(a,b)
    assert torch.allclose(q,torch.tensor([1.,1/3,.5,1/3]),atol=2e-5)
    a.requires_grad_();assert not aligned_bottom_iou3d(a,b).requires_grad


def test_max_quality_isolates_nonfinite_prediction_rows():
    from mmdet3d.models.dense_heads.iou3d_quality import max_bottom_iou3d
    target=torch.tensor([[0.,0.,0.,2.,4.,2.,0.]])
    pred=target.repeat(3,1)
    pred[1,0]=float('nan')
    pred[2,3]=0.
    quality=max_bottom_iou3d(pred,target,chunk_size=1)
    assert quality.tolist()==pytest.approx([1.,0.,0.])


def test_aligned_matches_verified_pairwise_iou():
    spec=importlib.util.spec_from_file_location('_quality_reader_ref',ROOT/'me_rssm/box_query/reader.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    torch.manual_seed(5)
    a=torch.randn(19,7);b=torch.randn(19,7)
    a[:,3:6]=a[:,3:6].abs()+.5;b[:,3:6]=b[:,3:6].abs()+.5
    assert torch.allclose(aligned_bottom_iou3d(a,b),reader.overlaps(a,b).diag(),atol=2e-5)
    assert aligned_bottom_iou3d(a[:0],b[:0]).shape==(0,)
    with pytest.raises(ValueError):aligned_bottom_iou3d(a,b[:3])
    b[0,3]=0
    with pytest.raises(ValueError):aligned_bottom_iou3d(a,b)


def test_raw_yaw_not_sine_residual_is_quality_target():
    head=make_head(iou_target_type='aligned_iou3d')
    inputs=loss_inputs(head,yaw=math.pi)
    inputs['iou_pred']=torch.ones(1,2,1,2,requires_grad=True)
    result=head.loss_single(**inputs)
    # A 180-degree yaw describes exactly the same geometric box.
    assert float(result[3])==pytest.approx(0.,abs=2e-5)
    assert head._iou3d_supervised_batches.item()==1


def test_new_target_changes_with_z_legacy_does_not():
    new=make_head(iou_target_type='aligned_iou3d');old=make_head()
    inputs=loss_inputs(new)
    with torch.no_grad():inputs['bbox_pred'][:,2,:,:]=.5;inputs['bbox_pred'][:,9,:,:]=.5
    inputs['iou_pred']=torch.ones(1,2,1,2,requires_grad=True)
    assert float(old.loss_single(**inputs)[3])==pytest.approx(0.)
    assert float(new.loss_single(**inputs)[3])==pytest.approx(2/3,abs=2e-5)


def test_batch_anchor_order_and_detached_quality_gradient():
    head=make_head(iou_target_type='aligned_iou3d')
    q=torch.tensor([.1,.2,.3,.4,.5,.6,.7,.8]).reshape(2,2,1,2).requires_grad_()
    inputs=loss_inputs(head,batch=2,quality=q)
    result=head.loss_single(**inputs)
    # BHWA flatten = [.1,.3,.2,.4, .5,.7,.6,.8]; positives0,3 each image.
    assert float(result[3])==pytest.approx((.9+.6+.5+.2)/4)
    result[3].backward()
    assert inputs['bbox_pred'].grad is None
    assert inputs['cls_score'].grad is None
    assert q.grad[0,0,0,0]!=0 and q.grad[0,1,0,1]!=0
    assert q.grad[0,1,0,0]==0


def test_empty_positive_loss_finite_and_no_provenance():
    head=make_head(iou_target_type='aligned_iou3d')
    inputs=loss_inputs(head,empty=True)
    q=head.loss_single(**inputs)[3]
    assert float(q)==0 and q.requires_grad
    q.backward();assert torch.equal(inputs['iou_pred'].grad,torch.zeros_like(inputs['iou_pred']))
    assert head._iou3d_supervised_batches.item()==0


def test_eval_loss_does_not_mark_weights_as_trained():
    head=make_head(iou_target_type='aligned_iou3d').eval()
    head.loss_single(**loss_inputs(head))
    assert head._iou3d_supervised_batches.item()==0


def test_legacy_state_and_losses_unchanged_and_migration_guard():
    old=make_head();new=make_head(iou_target_type='aligned_iou3d',iou_score_fusion=True)
    assert '_iou3d_supervised_batches' not in old.state_dict()
    missing,unexpected=new.load_state_dict(old.state_dict(),strict=False)
    assert missing==['_iou3d_supervised_batches'] and not unexpected
    features=[torch.randn(1,4,1,2)]
    outs=new(features)
    with pytest.raises(RuntimeError,match='retrained'):
        new.get_bboxes(*outs,[dict(box_type_3d=LiDARInstance3DBoxes)])
    new.loss_single(**loss_inputs(new))
    assert new._iou3d_supervised_batches.item()>0
    saved=new.state_dict();again=make_head(iou_target_type='aligned_iou3d')
    again.load_state_dict(saved)
    assert again._iou3d_supervised_batches.item()>0
    new.load_state_dict(old.state_dict(),strict=False)
    assert new._iou3d_supervised_batches.item()==0


def test_invalid_scoring_modes():
    with pytest.raises(ValueError):make_head(iou_score_fusion=True)
    with pytest.raises(ValueError):make_head(iou_target_type='bad')
    with pytest.raises(ValueError):make_head(iou_score_classes=[0,0])
    with pytest.raises(ValueError):make_head(iou_score_classes=[2])


def test_selected_class_and_softmax_background_preserved():
    scores=torch.tensor([[.9,.8,.1],[.7,.6,.2]])
    result=fuse_iou3d_scores(scores,torch.tensor([.25,1.]),2,[1])
    assert torch.equal(result[:,[0,2]],scores[:,[0,2]])
    assert torch.allclose(result[:,1],torch.sqrt(scores[:,1]*torch.tensor([.25,1.])))
    assert torch.equal(scores,torch.tensor([[.9,.8,.1],[.7,.6,.2]]))
    with pytest.raises(ValueError):fuse_iou3d_scores(scores,torch.tensor([float('nan'),.5]),2)


def test_fusion_precedes_topk_and_nms(monkeypatch):
    head=make_head(iou_target_type='aligned_iou3d',iou_score_fusion=True,iou_score_classes=[0])
    head._iou3d_supervised_batches.fill_(1)
    captured={}
    def nms(boxes,bev,scores,thr,maxnum,cfg,direction):
        captured.update(boxes=boxes.clone(),scores=scores.clone())
        return boxes,scores[:,0],torch.zeros(len(boxes),dtype=torch.long),direction
    monkeypatch.setattr(head_module,'box3d_multiclass_nms',nms)
    # Two anchors in one location; original .95 beats .85 but quality reverses it.
    p=torch.tensor([.95,.01,.85,.01]).logit().reshape(4,1,1)
    boxes=torch.zeros(14,1,1)
    direction=torch.zeros(4,1,1)
    anchors=torch.tensor([[0.,0.,0.,2.,4.,2.,0.],[9.,0.,0.,2.,4.,2.,0.]])
    quality=torch.tensor([.01,1.]).reshape(2,1,1)
    out=head.get_bboxes_single([p],[boxes],[direction],[anchors],
            dict(box_type_3d=LiDARInstance3DBoxes),iou_scores=[quality])
    assert float(captured['boxes'][0,0])==9.
    assert float(captured['scores'][0,0])==pytest.approx(.85**.5)
    assert float(captured['scores'][0,1])==pytest.approx(.01)
    assert float(out[1][0])==pytest.approx(.85**.5)


def test_stale_side_channel_rejected():
    head=make_head(iou_target_type='aligned_iou3d',iou_score_fusion=True)
    head._iou3d_supervised_batches.fill_(1)
    first=head([torch.randn(1,4,1,2)])
    head([torch.randn(1,4,1,2)])
    with pytest.raises(RuntimeError,match='side-channel'):
        head.get_bboxes(*first,[dict(box_type_3d=LiDARInstance3DBoxes)])


def test_per_class_quality_shape_target_and_fusion():
    head = make_head(
        iou_target_type='aligned_iou3d', iou_per_class=True,
        iou_negative_samples=0, iou_geometry_samples=0)
    assert head.conv_iou.out_channels == head.num_anchors * head.num_classes

    inputs = loss_inputs(
        head,
        quality=torch.full((1, 4, 1, 2), .5, requires_grad=True))
    qloss = head.loss_single(**inputs)[3]
    qloss.backward()
    grad = inputs['iou_pred'].grad
    # Only class 0 is assigned at the two positive anchors.
    assert grad[0, 0, 0, 0] != 0 and grad[0, 2, 0, 1] != 0
    assert grad[0, 1, 0, 0] == 0 and grad[0, 3, 0, 1] == 0

    scores = torch.tensor([[.81, .04], [.25, .64]])
    quality = torch.tensor([[1., .25], [.25, 1.]])
    fused = fuse_iou3d_scores_per_class(scores, quality, [0])
    assert torch.allclose(fused[:, 0], torch.tensor([.9, .25]))
    assert torch.equal(fused[:, 1], scores[:, 1])


def test_default_quality_extension_preserves_legacy_iou_shape():
    head = make_head()
    assert head.iou_per_class is False
    assert head.iou_geometry_samples == 0
    assert head.conv_iou.out_channels == head.num_anchors


def test_real_background_quality_and_ignored_anchors():
    head=make_head(iou_target_type='aligned_iou3d',iou_negative_samples=2)
    inputs=loss_inputs(head,empty=True)
    inputs['label_weights'][0,1:]=0
    inputs['quality_gt_bboxes']=[inputs['anchors'][0:1].clone()]
    inputs['quality_gt_labels']=[torch.tensor([0])]
    inputs['iou_pred']=torch.full((1,2,1,2),.2,requires_grad=True)
    # Assigned background but decoded0 overlaps GT: target1, not0.
    qloss=head.loss_single(**inputs)[3]
    assert float(qloss)==pytest.approx(.8)
    qloss.backward()
    assert inputs['iou_pred'].grad[0,0,0,0]==pytest.approx(-1.)
    assert inputs['iou_pred'].grad.count_nonzero()==1
    assert head._iou3d_supervised_batches.item()==1


def test_empty_gt_background_quality_and_group_balance():
    head=make_head(iou_target_type='aligned_iou3d',iou_negative_samples=2)
    inputs=loss_inputs(head)
    inputs['quality_gt_bboxes']=[torch.empty(0,7)]
    inputs['quality_gt_labels']=[torch.empty(0,dtype=torch.long)]
    inputs['iou_pred']=torch.full((1,2,1,2),.2,requires_grad=True)
    qloss=head.loss_single(**inputs)[3]
    # pos target1=.8; real background target0=.2; balanced=.5
    assert float(qloss)==pytest.approx(.5)
    qloss.backward()
    assert inputs['bbox_pred'].grad is None
    assert inputs['cls_score'].grad is None
    with pytest.raises(ValueError,match='per-image'):
        head.loss_single(**dict(inputs,quality_gt_bboxes=None))


def test_negative_selection_is_per_image_high_score():
    head=make_head(iou_target_type='aligned_iou3d',iou_negative_samples=1)
    inputs=loss_inputs(head,batch=2,empty=True)
    inputs['quality_gt_bboxes']=[torch.empty(0,7),torch.empty(0,7)]
    inputs['quality_gt_labels']=[torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long)]
    with torch.no_grad():
        inputs['cls_score'][0,2,0,1]=8.
        inputs['cls_score'][1,0,0,0]=9.
    qloss=head.loss_single(**inputs)[3];qloss.backward()
    grad=inputs['iou_pred'].grad
    assert grad.count_nonzero()==2
    assert grad[0,1,0,1]>0 and grad[1,0,0,0]>0


def test_max_quality_matches_pairwise_reference():
    from mmdet3d.models.dense_heads.iou3d_quality import max_bottom_iou3d
    a=torch.tensor([[0.,0.,0.,2.,4.,2.,0.],[5.,0.,0.,2.,4.,2.,1.]])
    b=a.clone();b[1,2]+=1.
    assert torch.allclose(max_bottom_iou3d(a,b,1),torch.tensor([1.,1/3]),atol=2e-5)
    assert torch.equal(max_bottom_iou3d(a,b[:0]),torch.zeros(2))
    assert max_bottom_iou3d(a[:0],b).shape==(0,)


@pytest.mark.parametrize('yaw,direction_bin',[
    (0.2,0),(-0.2,1),(math.pi/2,0),(3*math.pi/2,1),
    (-math.pi,1),(math.pi,1),
])
def test_direction_decode_round_trips_yaw_and_bin(monkeypatch,yaw,direction_bin):
    head=make_head()

    def nms(boxes,bev,scores,thr,maxnum,cfg,direction):
        return boxes,scores[:,0],torch.zeros(len(boxes),dtype=torch.long),direction

    monkeypatch.setattr(head_module,'box3d_multiclass_nms',nms)
    anchor=torch.tensor([[0.,0.,0.,2.,4.,2.,yaw]])
    cls_score=torch.zeros(2,1,1)
    bbox_pred=torch.zeros(7,1,1)
    dir_pred=torch.zeros(2,1,1)
    dir_pred[direction_bin,0,0]=10.
    boxes,_,_=head.get_bboxes_single(
        [cls_score],[bbox_pred],[dir_pred],[anchor],
        dict(box_type_3d=LiDARInstance3DBoxes))
    actual=float(boxes.tensor[0,6])
    # The direction bin selects the half-period representation; decoding the
    # consistent training bin must recover the original full heading.
    expected=yaw
    assert math.cos(actual)==pytest.approx(math.cos(expected),abs=2e-5)
    assert math.sin(actual)==pytest.approx(math.sin(expected),abs=2e-5)


def test_anchor3d_without_direction_classifier_preserves_full_yaw(monkeypatch):
    head = make_head(
        use_direction_classifier=False, use_iou_branch=False)

    def nms(boxes, bev, scores, thr, maxnum, cfg, direction):
        return (boxes, scores[:, 0],
                torch.zeros(len(boxes), dtype=torch.long), direction)

    monkeypatch.setattr(head_module, 'box3d_multiclass_nms', nms)
    yaw = 2.5
    anchor = torch.tensor([[0., 0., 0., 2., 4., 2., yaw]])
    cls_score = torch.zeros(2, 1, 1)
    bbox_pred = torch.zeros(7, 1, 1)
    boxes, _, _ = head.get_bboxes_single(
        [cls_score], [bbox_pred], [None], [anchor],
        dict(box_type_3d=LiDARInstance3DBoxes))
    actual = float(boxes.tensor[0, 6])
    assert math.cos(actual) == pytest.approx(math.cos(yaw), abs=2e-5)
    assert math.sin(actual) == pytest.approx(math.sin(yaw), abs=2e-5)


def test_iou_loss_rejects_side_channel_from_another_forward():
    head=make_head(iou_target_type='aligned_iou3d')
    outputs=head([torch.randn(1,4,1,2)])
    stale_cls_score=[outputs[0][0].detach().clone()]
    with pytest.raises(RuntimeError,match='IoU loss side-channel'):
        head.loss(
            stale_cls_score,outputs[1],outputs[2],
            [torch.empty((0,7))],[torch.empty((0,),dtype=torch.long)],
            [dict(box_type_3d=LiDARInstance3DBoxes)])


def test_shape_aware_direction_decode_uses_training_offset(monkeypatch):
    from mmdet3d.models.dense_heads import shape_aware_head as shape_module
    from mmdet3d.models.dense_heads.shape_aware_head import ShapeAwareHead
    from mmdet3d.core.bbox.coders import DeltaXYZWLHRBBoxCoder

    head = ShapeAwareHead.__new__(ShapeAwareHead)
    torch.nn.Module.__init__(head)
    head.test_cfg = ConfigDict(
        nms_pre=-1, score_thr=0., max_num=10,
        use_rotate_nms=True, nms_thr=.1)
    head.use_sigmoid_cls = True
    head.use_direction_classifier = True
    head.num_classes = 1
    head.box_code_size = 7
    head.dir_offset = 0.
    head.dir_limit_offset = 1.
    head.bbox_coder = DeltaXYZWLHRBBoxCoder()

    def nms(boxes, bev, scores, score_thr, max_num, cfg, direction):
        return (boxes, scores[:, 0],
                torch.zeros(len(boxes), dtype=torch.long), direction)

    monkeypatch.setattr(shape_module, 'box3d_multiclass_nms', nms)
    yaw = 0.7
    anchor = torch.tensor([[0., 0., 0., 2., 4., 2., yaw]])
    cls_score = torch.zeros(1, 1)
    bbox_pred = torch.zeros(1, 7)
    dir_pred = torch.tensor([[10., 0.]])
    boxes, _, _ = head.get_bboxes_single(
        [cls_score], [bbox_pred], [dir_pred], [anchor],
        dict(box_type_3d=LiDARInstance3DBoxes))
    actual = float(boxes.tensor[0, 6])
    assert math.cos(actual) == pytest.approx(math.cos(yaw), abs=2e-5)
    assert math.sin(actual) == pytest.approx(math.sin(yaw), abs=2e-5)


def test_shape_aware_no_direction_classifier_preserves_full_yaw(monkeypatch):
    from mmdet3d.models.dense_heads import shape_aware_head as shape_module
    from mmdet3d.models.dense_heads.shape_aware_head import ShapeAwareHead
    from mmdet3d.core.bbox.coders import DeltaXYZWLHRBBoxCoder

    head = ShapeAwareHead.__new__(ShapeAwareHead)
    torch.nn.Module.__init__(head)
    head.test_cfg = ConfigDict(
        nms_pre=-1, score_thr=0., max_num=10,
        use_rotate_nms=True, nms_thr=.1)
    head.use_sigmoid_cls = True
    head.use_direction_classifier = False
    head.num_classes = 1
    head.box_code_size = 7
    head.dir_offset = 0.
    head.dir_limit_offset = 1.
    head.bbox_coder = DeltaXYZWLHRBBoxCoder()

    def nms(boxes, bev, scores, score_thr, max_num, cfg, direction):
        return (boxes, scores[:, 0],
                torch.zeros(len(boxes), dtype=torch.long), direction)

    monkeypatch.setattr(shape_module, 'box3d_multiclass_nms', nms)
    yaw = 2.5
    anchor = torch.tensor([[0., 0., 0., 2., 4., 2., yaw]])
    authored = torch.zeros(1, 7)
    cls_score = torch.zeros(1, 1)
    boxes, _, _ = head.get_bboxes_single(
        [cls_score], [authored], [None], [anchor],
        dict(box_type_3d=LiDARInstance3DBoxes))
    actual = float(boxes.tensor[0, 6])
    assert math.cos(actual) == pytest.approx(math.cos(yaw), abs=2e-5)
    assert math.sin(actual) == pytest.approx(math.sin(yaw), abs=2e-5)


def test_loss_passes_full_per_level_anchor_tensor_to_iou_branch(monkeypatch):
    head = make_head(iou_target_type='aligned_iou3d')
    outputs = head([torch.randn(1, 4, 1, 2)])
    seen_anchor_shapes = []
    original_loss_single = head.loss_single

    def capture_anchors(*args, **kwargs):
        # loss_single's anchors argument follows iou_pred.
        seen_anchor_shapes.append(tuple(args[10].shape))
        return original_loss_single(*args, **kwargs)

    monkeypatch.setattr(head, 'loss_single', capture_anchors)
    result = head.loss(
        outputs[0], outputs[1], outputs[2],
        [torch.empty((0, 7))],
        [torch.empty((0, ), dtype=torch.long)],
        [dict(box_type_3d=LiDARInstance3DBoxes)])

    assert result is not None
    # 1x2 spatial grid, one size and two rotations: four anchors per level.
    # The target assigner mutates anchor_list in place, so the old ordering
    # exposed only one [1, 7] row to the IoU branch after that call.
    assert seen_anchor_shapes == [(4, 7)]


