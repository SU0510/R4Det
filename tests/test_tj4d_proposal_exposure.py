import importlib.util
from pathlib import Path
import torch
spec=importlib.util.spec_from_file_location('exposure',Path(__file__).resolve().parents[1]/'tools/screen_tj4d_proposal_exposure.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_corruption_is_gt_free_deterministic_bounded_and_preserves_scores():
    boxes=torch.tensor([[10.,0.,-1.,2.,4.,2.,.1],[20.,2.,-1.,2.4,8.,3.,-.2]])
    scores=torch.tensor([.8,.01]);labels=torch.tensor([2,3])
    b,s,l=m.corrupt(boxes,scores,labels,123)
    assert b.shape==(4,7) and s.tolist()==[scores[0]]*4 and l.tolist()==[2]*4
    assert torch.equal(b[:,:2],boxes[:1,:2].expand(4,2)) and torch.equal(b[:,6],boxes[:1,6].expand(4))
    assert torch.max(abs((b[:,3:6]/boxes[:1,3:6]).log()))<=.350001
    assert torch.max(abs(b[:,2]+b[:,5]*.5-boxes[0,2]-boxes[0,5]*.5))<=boxes[0,5]*.5
    assert torch.equal(b,m.corrupt(boxes,scores,labels,123)[0])
    assert not torch.equal(b,m.corrupt(boxes,scores,labels,124)[0])
    assert boxes[0,2]==-1

def test_no_eligible_proposals():
    b,s,l=m.corrupt(torch.zeros(2,7),torch.tensor([.01,.02]),torch.tensor([2,3]),1)
    assert b.shape==(0,7) and s.shape==(0,) and l.shape==(0,)
