"""CPU contracts for diagnostic oracles; no dataset/CUDA required."""
import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('direction',Path(__file__).resolve().parents[1]/'tools/audit_tj4d_direction_space.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def example():
    return dict(name=np.array(['Car','Pedestrian']),score=np.array([.8,.4]),
        location=np.array([[10.,0.,0.],[5.,0.,0.]]),dimensions=np.array([[4.,2.,2.],[.6,1.7,.5]]),rotation_y=np.array([0.,0.]))

def test_templates_deterministic_positive():
    dims=np.array([[4.,1.5,1.8],[5.,2.,2.],[10.,4.,3.],[6.,3.,2.5]])
    np.testing.assert_array_equal(m.dimension_templates(dims),m.dimension_templates(dims))
    assert (m.dimension_templates(dims)>0).all()

def test_hypotheses_exact_identity_bounds_and_fixed_yaw():
    a=example();info={'calib':{'R0_rect':np.eye(4),'Tr_velo_to_cam':np.eye(4)}}
    templates={c:np.array([[2.,1.,1.],[8.,4.,4.],[20.,8.,8.]]) for c in ['Car','Truck']}
    out=m.hypotheses(a,info,templates)
    assert out.shape==(2,21,7)
    np.testing.assert_array_equal(out[:,0],m.camera_boxes(a))
    np.testing.assert_array_equal(out[:,:,6],np.repeat(a['rotation_y'][:,None],21,axis=1))
    assert np.max(abs(np.log(out[:,:,3:6]/a['dimensions'][:,None])))<.700001
    # centre-z uses dimension HEIGHT, not camera length/width
    centre=out[0,:,2]+out[0,:,4]*.5
    assert np.max(abs(centre-centre[0]))<=a['dimensions'][0,1]*.5+1.e-8

def test_score_oracle_does_not_change_protected_class_or_geometry():
    a=example();truth={'name':np.array(['Car','Pedestrian'])}
    out=m.score_oracle(a,np.array([[.7,.99],[.9,.8]]),truth)
    np.testing.assert_array_equal(out['score'],[.7,.4])
    np.testing.assert_array_equal(out['location'],a['location'])
    np.testing.assert_array_equal(a['score'],[.8,.4])
