import importlib.util
from pathlib import Path
import torch
spec=importlib.util.spec_from_file_location('guarded',Path(__file__).resolve().parents[1]/'tools/audit_guarded_hypothesis_readout.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_requires_original_failure_and_selected_success():
    choice=torch.tensor([1,1,1,0])
    quality=torch.tensor([[.4,.7],[.6,.8],[.4,.3],[.4,.9]])
    assert m.guard(choice,quality).tolist()==[1,0,0,0]
    assert choice.tolist()==[1,1,1,0]

def test_strict_eval_threshold_and_empty():
    choice=torch.tensor([1,1]);quality=torch.tensor([[.5,.6],[.4,.5]])
    assert m.guard(choice,quality).tolist()==[1,0]
    assert m.guard(torch.zeros(0,dtype=torch.long),torch.zeros(0,21)).shape==(0,)
