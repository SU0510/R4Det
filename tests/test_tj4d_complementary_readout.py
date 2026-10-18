import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import evaluate_tj4d_complementary_readout as merge_api
spec=importlib.util.spec_from_file_location('_observable_test',ROOT/'me_rssm/box_query/observable_readout.py',submodule_search_locations=[str(ROOT/'me_rssm/box_query')])
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

class Boxes:
    def __init__(self,x):self.tensor=x
    def clone(self):return Boxes(self.tensor.clone())

class Image(nn.Module):
    use_image=True
    use_radar=False
    def forward(self,boxes,*_):
        out=boxes.clone();out[:,2]+=.3;out[:,3]*=1.1
        return {'boxes':out}

class Quality(nn.Module):
    def forward(self,b):
        n=len(b['scores']);return torch.zeros(n,21),torch.zeros(n,21)

def test_runtime_routes_only_car_geometry_and_truck_score(monkeypatch):
    boxes=torch.tensor([[10.,0.,-1.,2.,4.,2.,0.]]).repeat(4,1)
    source=dict(boxes_3d=Boxes(boxes.clone()),scores_3d=torch.tensor([.8,.7,.6,.5]),labels_3d=torch.tensor([0,1,2,3]))
    def features(b,s,l,*_):
        # Quality reads ORIGINAL Car, never the already corrected Car geometry.
        assert torch.equal(b,boxes[2:]);return {'scores':s}
    monkeypatch.setattr(m,'extract_evidence',features)
    out=m.complementary_readout(Image().eval(),Quality().eval(),source,{'bev':torch.zeros(1)}, {})
    assert torch.equal(out['boxes_3d'].tensor[[0,1,3]],boxes[[0,1,3]])
    assert out['boxes_3d'].tensor[2,2]!=boxes[2,2]
    assert torch.equal(out['scores_3d'][:3],source['scores_3d'][:3])
    assert torch.allclose(out['scores_3d'][3],torch.sqrt(source['scores_3d'][3]*.5))
    assert torch.equal(source['boxes_3d'].tensor,boxes)
    assert torch.equal(out['labels_3d'],source['labels_3d'])

def test_saved_merge_preserves_per_class_rows_and_order():
    a=dict(name=np.array(['Truck','Car','Car']),score=np.array([.1,.9,.7]),location=np.arange(9).reshape(3,3))
    b=dict(name=np.array(['Car','Truck','Pedestrian']),score=np.array([.6,.8,.5]),location=np.arange(9,18).reshape(3,3))
    out=merge_api.merge(a,b)
    assert out['name'].tolist()==['Car','Car','Truck','Pedestrian']
    np.testing.assert_array_equal(out['score'],[.9,.7,.8,.5])
    np.testing.assert_array_equal(out['location'][:2],a['location'][1:])
    np.testing.assert_array_equal(out['location'][2:],b['location'][1:])
