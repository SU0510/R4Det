"""CPU-only screen helpers/provenance; no claimed real-data GPU/AP execution."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

ROOT = Path(__file__).parents[1]

@pytest.fixture(autouse=True)
def isolate_cpu_runtime():
    threads, state = torch.get_num_threads(), torch.get_rng_state()
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(state)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

screen = module("screen", "me_rssm/box_query/screen.py")
cli = module("cli", "tools/box_query.py")
core = cli.standalone("reader")
p = cli.protocol


def test_exact_screen_manifest_and_wrong_role():
    plan = p.read_json(p.DEFAULT_PLAN)
    split = p.read_json(ROOT/plan["split_file"])
    indices = sorted(split["screen_fit"]+split["screen_calibration"])
    manifest = dict(split="train", full_dataset=False, screen_subset=True, indices=indices,
                    files=[dict(index=i,sample_id=split["frame_ids"][i]) for i in indices])
    screen.screen_manifest(manifest,split,plan)
    manifest["files"][0]["sample_id"] += 1
    with pytest.raises(RuntimeError,match="provenance"):screen.screen_manifest(manifest,split,plan)
    manifest["split"] = "val"
    with pytest.raises(RuntimeError,match="exact pre-registered"):screen.screen_manifest(manifest,split,plan)


def test_four_arms_share_inputs_not_gradients_or_protected_outputs():
    torch.set_num_threads(2);torch.manual_seed(11)
    initial = core.BoxQueryReader(bev_channels=8,image_channels=8,dim=16,num_layers=2,heads=2,
                                  image_levels=(0,),pc_range=(0,0,-4,10,12,10))
    readers = {a:copy.deepcopy(initial) for a in ("bev","image","radar","both")}
    boxes = torch.tensor([[3.,2.,4.,2.,4.,2.,.3],[4.,3.,3.,3.,6.,3.,-.7],
                          [2.,2.,3.,1.,1.,1.,0.]])
    gt = boxes.clone();gt[:,2] += .4
    record = dict(boxes=boxes,scores=torch.tensor([.9,.8,.7]),labels=torch.tensor([2,3,0]),
                  gt_boxes=gt,gt_labels=torch.tensor([2,3,0]))
    obs = dict(bev=torch.randn(8,12,10),img_feats=[torch.randn(8,12,16)],
               points=torch.tensor([[3.,2.,5.,1.,-2.],[4.,3.,3.,3.,4.]]),
               lidar2img=torch.eye(4),image_hw=(12,16))
    unchanged = obs["bev"].clone()
    inputs = screen.record_inputs(record,obs,"cpu")
    for arm, reader in readers.items():
        reader.use_image = arm in ("image","both")
        reader.use_radar = arm in ("radar","both")
        optimizer = torch.optim.AdamW(reader.parameters(),lr=.002)
        losses = screen.train_step(reader,optimizer,inputs,10.)
        assert all(torch.isfinite(torch.tensor(x)) for x in losses.values())
        result = reader(*inputs[:4])
        output = screen.selected_outputs(result,record,0.)
        assert torch.equal(output["geometry"][-1], boxes[-1])
        assert torch.equal(output["geometry"][:,[0,1,6]],boxes[:,[0,1,6]])
        assert not torch.equal(output["geometry"][:2],boxes[:2])
    assert torch.equal(unchanged,obs["bev"])
    assert obs["bev"].grad is None
    assert readers["bev"].layers[0].delta.weight.data_ptr() != readers["both"].layers[0].delta.weight.data_ptr()


def test_summary_uses_only_measured_epochs_and_all_val_peak():
    def row(epoch,value):
        metrics = None if value is None else {"both":{m:{"pts_bbox/KITTI/Overall_3D_moderate":value,"class":value+1.}
                                                       for m in screen.MODES}}
        return dict(screen_epoch=epoch,metrics=metrics)
    curves = [row(1,None),row(6,45.),row(12,42.),row(13,44.)]
    summary = screen.summarize(curves,["both"],[12,16],cli)["both"]["geometry"]
    assert summary["window"] == [12,13] and summary["n"] == 2
    assert summary["window_metrics"]["pts_bbox/KITTI/Overall_3D_moderate"] == 43.
    assert summary["all_recorded_val_peak"] == dict(value=45.,screen_epoch=6)


def test_cpu_oracle_enforces_attainable_bounds_not_gt_replacement(tmp_path):
    plan_file = tmp_path/"plan.json"
    plan = dict(expected_source_parameter_sha256="source",reader=dict(assign_bev_iou=.15,bounds=[1.,.7,.7,.7]))
    p.write_json(plan_file,plan)
    dump = tmp_path/"dump";dump.mkdir()
    boxes = torch.tensor([[4.,2.,0.,2.,4.,2.,0.]])
    truth = torch.tensor([[4.,2.,2.,4.,8.,4.,0.]])
    record = dict(index=0,sample_id=7,boxes=boxes,gt_boxes=truth,labels=torch.tensor([2]),
                  gt_labels=torch.tensor([2]),scores=torch.tensor([.8]))
    torch.save([record],dump/"predictions.pt")
    p.write_json(dump/"manifest.json",dict(plan_sha256=p.sha256(plan_file),split="val",kind="predictions",
        source_parameter_sha256="source",legacy_box3d=True,pipeline_gt_coordinates_verified=True,
        full_dataset=False,indices=[0],count=1,dataset_count=2040,
        files=[dict(path="predictions.pt",sha256=p.sha256(dump/"predictions.pt"))]))
    args = SimpleNamespace(cpu_only=True,dump=dump,plan=plan_file,out=tmp_path/"oracle.json")
    cli.oracle(args,plan)
    report = p.read_json(args.out)
    assert not report["reference_ap_verified"] and report["bounded_oracle_gain"] is None
    outputs = torch.load(args.out.with_suffix(".pt"))
    bounded = outputs["bounded_z_h_dims"][0]
    delta = torch.cat(((core.box_centres(bounded)[:,2:3]-core.box_centres(boxes)[:,2:3])/boxes[:,5:6],
                       (bounded[:,3:6]/boxes[:,3:6]).log()),-1)
    assert (delta.abs() <= delta.new_tensor(plan["reader"]["bounds"])+1.e-6).all()
    assert torch.equal(outputs["z_h_dims"][0],truth)
    assert not torch.equal(bounded,truth)


def test_online_validation_shares_one_source_call_per_frame(tmp_path):
    # Fake source + fake evaluator, real four readers and orchestration on CPU.
    # This proves dataflow/quantization, NOT actual AP or the CUDA observation path.
    torch.set_num_threads(2);torch.manual_seed(11)
    initial = core.BoxQueryReader(bev_channels=8,image_channels=8,dim=16,num_layers=1,heads=2,
                                  image_levels=(0,),pc_range=(0,0,-4,10,12,10))
    readers = {a:copy.deepcopy(initial).eval() for a in ("bev","image","radar","both")}
    boxes = torch.tensor([[3.,2.,4.,2.,4.,2.,.3],[2.,2.,3.,1.,1.,1.,0.]])
    base_record = dict(boxes=boxes,scores=torch.tensor([.9,.8]),labels=torch.tensor([2,0]),
                       gt_boxes=boxes.clone(),gt_labels=torch.tensor([2,0]))
    observed = dict(bev=torch.randn(1,8,12,10),img_feats=[torch.randn(1,8,12,16)],
        points=[torch.tensor([[3.,2.,5.,1.,-2.]])],lidar2img=torch.eye(4)[None],image_hw=(12,16))
    calls, samples, evaluated = [], [], []
    def observe(model,data):
        calls.append(data);return None,observed
    def record(dataset,index,baseline,data=None):
        return dict(base_record,index=index,sample_id=index)
    def predictions(records,boxes=None):
        return records,boxes
    def evaluate(dataset,preds,path):
        evaluated.append(path)
        records,changed = preds
        assert len(records)==len(dataset)
        if changed is not None:
            assert len(changed)==len(dataset)
            assert all(torch.equal(b[-1],boxes[-1]) for b in changed)
        return {"pts_bbox/KITTI/Overall_3D_moderate":42.1124}
    for arm,reader in readers.items():
        reader.use_image=arm in ("image","both");reader.use_radar=arm in ("radar","both")
        reader.register_forward_pre_hook(lambda m,inputs:samples.append(inputs[3]["bev"].clone()))
    api = SimpleNamespace(batch_for=lambda dataset,i:i,observe=observe,sample_record=record,
                          official_predictions=predictions,evaluate=evaluate,main_ap=cli.main_ap)
    plan=dict(expected_source_overall_3d=42.1124,source_ap_tolerance=.0002,quality_margin=0.)
    metrics,diagnostics,_,static = screen.validate_online(None,readers,[0,1],SimpleNamespace(out=tmp_path),
                                                       plan,api,core,12,None,device="cpu")
    assert calls==[0,1] and len(evaluated)==9  # one source + 4x2 modes, never 4x source passes
    assert set(metrics)==set(readers) and len(static)==2
    assert len(samples)==8
    assert all(torch.equal(x,observed["bev"][0].half().float()) for x in samples)
    assert diagnostics["both"]["geometry"]["Car|all"]["gt"]==2
