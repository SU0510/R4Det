import importlib.util
from pathlib import Path
import sys
import torch

path=Path(__file__).resolve().parents[1]/'tools/screen_tj4d_hypothesis_verifier.py'
spec=importlib.util.spec_from_file_location('verifier_screen',path)
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
hp=runner.module()
TEMPLATES={c:[[4.,2.,2.],[6.,3.,2.],[8.,4.,3.]] for c in ('Car','Truck')}

def example():
    return torch.tensor([[10.,0.,-1.,2.,4.,2.,0.],[20.,2.,-1.,2.4,7.,3.,.1]]),torch.tensor([2,3])

def test_candidates_identity_bounds_and_centre_codec():
    boxes,labels=example();out=hp.make_hypotheses(boxes,labels,TEMPLATES)
    assert out.shape==(2,21,7)
    assert torch.equal(out[:,0],boxes)
    assert torch.equal(out[:,:,[0,1,6]],boxes[:,None,[0,1,6]].expand(2,21,3))
    assert (abs((out[:,:,3:6]/boxes[:,None,3:6]).log())<=.700001).all()
    centre=out[:,:,2]+out[:,:,5]*.5
    expected=boxes[:,2:3]+boxes[:,5:6]*.5+boxes[:,5:6]*torch.tensor(hp.OFFSETS).repeat(4)[None]
    assert torch.allclose(centre[:,1:],expected,atol=1.e-6)

def test_teacher_preserves_tp_and_ignores_futile_repairs(monkeypatch):
    boxes,labels=example();c=hp.make_hypotheses(boxes,labels,TEMPLATES)
    # Already correct original remains identity, despite an even better candidate.
    iou=torch.zeros(2,21,2);iou[0,0,0]=.6;iou[0,1,0]=.9;iou[1,0,1]=.2;iou[1,3,1]=.7
    monkeypatch.setattr(hp,'overlaps',lambda *_:iou.reshape(-1,2))
    values,teacher=hp.targets(c,labels,boxes,labels)
    assert teacher.tolist()==[0,3]
    # Nearby other-class GT may not turn a negative into a positive.
    iou[1,:,1]=.3;iou[1,4,0]=.95
    _,teacher=hp.targets(c,labels,boxes,labels)
    assert teacher.tolist()==[0,0]

def test_empty_gt_and_model_backward():
    boxes,labels=example();c=hp.make_hypotheses(boxes,labels,TEMPLATES)
    iou,teacher=hp.targets(c,labels,boxes[:0],labels[:0])
    assert iou.shape==(2,21) and iou.sum()==0 and teacher.tolist()==[0,0]
    batch=dict(image=torch.randn(2,21,24),geometry=torch.randn(2,21,19),bev=torch.randn(2,4),labels=labels,
        scores=torch.tensor([.8,.6]),candidates=c)
    model=hp.HypothesisVerifier(image_dim=24,bev_dim=4,dim=16)
    a,b=model(batch);loss=hp.verifier_loss(a,b,iou,teacher);loss.backward()
    assert torch.isfinite(loss) and model.image[1].weight.grad.abs().sum()>0
    output,score,index=hp.deploy(batch,a,b,'score')
    assert torch.equal(output,boxes) and torch.isfinite(score).all() and index.tolist()==[0,0]
    output,score,_=hp.deploy(batch,a,b,'geometry')
    assert torch.equal(score,batch['scores'])
    a2,b2=model(batch,geometry_only=True)
    assert torch.isfinite(a2).all() and torch.isfinite(b2).all()

def test_evidence_retains_height_bands_and_is_gt_free():
    boxes,labels=example();boxes=boxes[:1];labels=labels[:1]
    image=torch.arange(32.).view(1,32,1).expand(4,32,32).clone()
    obs=dict(bev=torch.ones(4,8,8),img_feats=[image]*3,
        lidar2img=torch.tensor([[16.,8.,0.,0.],[16.,0.,-8.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]]),image_hw=(32,32))
    out=hp.extract_evidence(boxes,torch.tensor([.8]),labels,obs,TEMPLATES)
    assert out['image'].shape==(1,21,24) and out['geometry'].shape==(1,21,19)
    assert torch.isfinite(out['image']).all() and torch.isfinite(out['geometry']).all()
    # Inner band0 and band2 sample distinct vertical image evidence.
    assert not torch.allclose(out['image'][0,0,:4],out['image'][0,0,8:12])
    assert 'gt_boxes' not in out and 'iou' not in out


def test_empty_target_class_frame():
    boxes,labels=example();boxes=boxes[:0];labels=labels[:0]
    obs=dict(bev=torch.ones(4,8,8),img_feats=[torch.ones(4,8,8)]*3)
    out=hp.extract_evidence(boxes,torch.zeros(0),labels,obs,TEMPLATES)
    assert out['image'].shape==(0,21,24) and out['geometry'].shape==(0,21,19)
    values,teacher=hp.targets(out['candidates'],labels,torch.ones(1,7),torch.tensor([2]))
    assert values.shape==(0,21) and teacher.shape==(0,)
