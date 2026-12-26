import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('audit',Path(__file__).resolve().parents[1]/'tools/audit_box_query_screen.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def anno(x,z,h,score=None):
    n=len(x)
    return dict(name=np.array(['Truck']*n),score=np.array(score or [.5]*n),rotation_y=np.zeros(n),
        location=np.array(list(zip(x,[0]*n,z)),dtype=float),dimensions=np.array([[4,hh,2] for hh in h],dtype=float),
        alpha=np.zeros(n),bbox=np.zeros((n,4)))


INFO=dict(calib=dict(R0_rect=np.eye(4),Tr_velo_to_cam=np.eye(4)))


def test_tied_scores_use_preserved_xy_and_added_removed_slots():
    old=anno([1,2,3],[0,0,0],[2,2,2]);new=anno([1,3,4],[.2,.3,.4],[2,2,2])
    mapping=m.slot_map(old,new,INFO)
    assert mapping.tolist()==[0,2,-1]
    fixed=m.fixed_membership(old,new,mapping,INFO)
    assert len(fixed['name'])==3
    assert fixed['location'][:,2].tolist()==[.2,0,.3]
    assert old['location'][:,2].tolist()==[0,0,0]


def test_centre_z_dimensions_decomposition_preserves_centre():
    old=anno([1],[0],[2]);new=anno([1],[-1],[4]);mapping=np.array([0])
    z=m.fixed_membership(old,new,mapping,INFO,'z')
    dims=m.fixed_membership(old,new,mapping,INFO,'dims')
    assert np.allclose(z['location'],old['location'])
    assert np.allclose(dims['location'],new['location'])
    assert dims['dimensions'][0,1]==4


def test_reject_ambiguous_identity():
    with pytest.raises(RuntimeError,match='ambiguous'):
        m.slot_map(anno([1,1],[0,0],[2,2]),anno([1],[0],[2]),INFO)


@pytest.mark.parametrize('labels,scores,expected',[
    ([0,1],[0,1],1),([0,1],[1,0],0),([0,1],[1,1],.5),([1,1],[0,1],None)])
def test_auc_ties_and_degenerate(labels,scores,expected):
    assert m.auc(labels,scores)==expected


def test_existing_attribute_ignore_and_highest_overlap_rule():
    fn=m.load_attribute();overlap=np.array([[.7,.1],[.6,.8],[.9,.9]])
    gt=np.zeros((2,5));dt=np.zeros((3,6));dt[:,-1]=[.3,.4,.9]
    result=fn(overlap,gt,dt,np.array([0,0]),np.array([0,0,-1]),.5,.25)
    assert (result['tp'],result['fp'],result['fn'])==(2,0,0)
    assert [f['dt'] for f in result['flags']]==[0,1]
