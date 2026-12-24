"""CPU plumbing with fake source feature producer; NOT a real CUDA smoke.

The legacy registry needs allowed CUDA visibility for import. All tensors and
all computation in these tests remain CPU; the source feature path is explicit.
"""
import copy
from types import MethodType
import pytest
import torch
from torch import nn


@pytest.fixture(autouse=True)
def isolate_cpu_runtime():
    threads, state = torch.get_num_threads(), torch.get_rng_state()
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(state)


def adapter():
    from mmdet3d.models.detectors.box_query_r4det import BoxQueryR4Det
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    from me_rssm.box_query.reader import BoxQueryReader
    model=BoxQueryR4Det.__new__(BoxQueryR4Det)
    nn.Module.__init__(model)
    model.seq_len=4;model.ped_center_head=None;model.img_rpn_head=None;model.img_roi_head=None
    model.temporal_fusion=None;model.use_box3d_supervision=True
    model.pts_bbox_head=nn.Linear(8,8)
    model.frozen_backbone=nn.Sequential(nn.Conv2d(3,8,1),nn.BatchNorm2d(8))
    model.box_query_reader=BoxQueryReader(bev_channels=8,image_channels=8,dim=16,num_layers=2,heads=2,image_levels=(0,),pc_range=(0,0,-4,10,12,10))
    model.box_query_mode='geometry';model.box_query_quality_margin=0.
    model.flags=[]
    def extract(self,points,img=None,img_metas=None,**kwargs):
        self.flags.append((self.training,torch.is_grad_enabled(),self.frozen_backbone.training))
        feats=self.frozen_backbone(img)
        return dict(img_feats=[feats],pts_feats=[feats],rssm_cls_logit_residual=None,
                    reader_lidar2img=torch.eye(4).repeat(len(points),1,1))
    def predict(self,features,metas,rescale=False,reg_feats=None):
        assert reg_feats is None
        boxes=torch.tensor([[3.,2.,4.,2.,4.,2.,.3],[4.,3.,3.,3.,6.,3.,-.7],
                            [2.,3.,2.,1.,1.,1.,0.],[5.,2.,3.,1.,1.,1.,0.]])
        result=[dict(boxes_3d=LiDARInstance3DBoxes(boxes.clone()),scores_3d=torch.tensor([.8,.6,.9,.7]),labels_3d=torch.tensor([2,3,0,1])) for _ in metas]
        return result,None
    model.extract_feat=MethodType(extract,model);model.simple_test_pts=MethodType(predict,model)
    for n,p in model.named_parameters():p.requires_grad_(n.startswith('box_query_reader.'))
    model.train(False)
    return model


def inputs(batch=2):
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    points=[[torch.tensor([[3.,2.,5.,1.,-2.]]) for _ in range(4)] for _ in range(batch)]
    metas=[[dict(is_prev_frame_valid=t>0) for t in range(4)] for _ in range(batch)]
    gt=LiDARInstance3DBoxes(torch.tensor([[3.,2.,4.3,2.,4.,2.,.3],[4.,3.,3.3,3.,6.,3.,-.7]]))
    return dict(points=points,img_metas=metas,img=torch.randn(batch,4,3,12,16),
                gt_bboxes_3d=[[gt.clone() for _ in range(4)] for _ in range(batch)],
                gt_labels_3d=[[torch.tensor([2,3]) for _ in range(4)] for _ in range(batch)])


def test_real_adapter_temporal_batch_plumbing_and_freeze():
    torch.set_num_threads(2);torch.manual_seed(7)
    model=adapter();data=inputs();metas=copy.deepcopy(data['img_metas'])
    baseline,_=model.observe(data['points'],data['img_metas'],data['img'])
    model.train(True)
    bn=model.frozen_backbone[1].running_mean.clone()
    optimizer=torch.optim.AdamW(model.box_query_reader.parameters(),lr=.002)
    for _ in range(2):
        optimizer.zero_grad();loss=sum(model.forward_train(**data).values());loss.backward();optimizer.step()
    assert torch.isfinite(loss)
    assert model.training
    assert all(flags==(False,False,False) for flags in model.flags)
    assert torch.equal(bn,model.frozen_backbone[1].running_mean)
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('box_query_reader.'))
    assert data['img_metas']==metas
    assert any(p.grad is not None and p.grad.norm()>0 for p in model.box_query_reader.parameters())
    model.eval()
    updated=model.simple_test(data['points'],data['img_metas'],data['img'])
    for old,new in zip(baseline,updated):
        mask=old['pts_bbox']['labels_3d']<2
        assert torch.equal(old['pts_bbox']['boxes_3d'].tensor[mask],new['pts_bbox']['boxes_3d'].tensor[mask])
        assert torch.equal(old['pts_bbox']['scores_3d'],new['pts_bbox']['scores_3d'])


@pytest.mark.parametrize("change",[None,"lr","batch","mode","source","child_train","source_grad","arm","seed","bad_resume"])
def test_formal_hook_checks_resolved_recipe_and_resumed_source(tmp_path,monkeypatch,change):
    import json
    from types import SimpleNamespace
    from mmcv import Config
    from me_rssm.box_query import hooks
    from me_rssm.box_query.protocol import read_json,DEFAULT_PLAN,source_tensor_digest,sha256
    # Gate evidence is tested separately; this fixture exercises the recipe half.
    monkeypatch.setattr(hooks,"validate_gate",lambda *a,**k:None)
    plan=read_json(DEFAULT_PLAN)
    model=adapter();model.box_query_spec=plan["reader"];model.box_query_arm="both"
    model.train(True)
    plan["expected_source_parameter_sha256"]=source_tensor_digest(model)
    plan_file=tmp_path/"plan.json";plan_file.write_text(json.dumps(plan))
    cfg=Config.fromfile("me_rssm/configs/TJ4D-box_query_v1.py")
    resume=tmp_path/"reader_resume.pth"
    torch.save(dict(state_dict=model.state_dict(),meta=dict(box_query_plan_sha256=sha256(plan_file))),resume)
    cfg.resume_from=str(resume)  # valid source + exact reader + protocol metadata
    if change=="lr":cfg.optimizer.lr*=2
    if change=="batch":cfg.data.samples_per_gpu=2
    if change=="mode":model.box_query_mode="quality"
    if change=="source":
        with torch.no_grad():model.frozen_backbone[0].weight.add_(1.)
    if change=="child_train":model.frozen_backbone.train()
    if change=="source_grad":model.frozen_backbone[0].weight.requires_grad_(True)
    if change=="arm":model.box_query_arm="bev"
    if change=="bad_resume":
        torch.save(dict(state_dict=model.state_dict(),meta={}),resume)
    runner=SimpleNamespace(model=model,meta=dict(config=cfg.pretty_text,seed=0 if change=="seed" else plan["seed"]))
    hook=hooks.BoxQueryPreflightHook(receipt="fixture_only",plan=str(plan_file))
    if change is None:hook.before_run(runner)
    else:
        with pytest.raises(RuntimeError):hook.before_run(runner)


def test_history_gt_never_drives_current_reader_loss():
    torch.set_num_threads(2);torch.manual_seed(9)
    model=adapter();model.train(True);data=inputs(batch=1)
    reference=model.forward_train(**data)
    for t in range(3):
        data["gt_bboxes_3d"][0][t].tensor[:,2] += 100.
        data["gt_labels_3d"][0][t].fill_(0)
    changed=model.forward_train(**data)
    assert all(torch.equal(reference[k],changed[k]) for k in reference)
    assert float(reference["loss_bq_geometry"]) > 0
