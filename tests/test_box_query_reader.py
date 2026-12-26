"""CPU contracts; load standalone source without me_rssm's CUDA registry imports."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from shapely.geometry import Polygon

SPEC = importlib.util.spec_from_file_location('bq_core', Path(__file__).parents[1] / 'me_rssm/box_query/reader.py')
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)


@pytest.fixture(autouse=True)
def isolate_cpu_runtime():
    threads, state = torch.get_num_threads(), torch.get_rng_state()
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(state)


class Boxes:
    def __init__(self, tensor):
        self.tensor = tensor
    def clone(self):
        return Boxes(self.tensor.clone())


@pytest.fixture
def scene():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    boxes = torch.tensor([[3., 2., 4., 2., 4., 2., .3],
                          [4., 3., 3., 3., 6., 3., -.7]])
    obs = dict(bev=torch.randn(8, 12, 10),
               img_feats=[torch.randn(8, 12, 16), torch.randn(8, 6, 8)],
               points=torch.tensor([[3., 2., 5., 1., -2.], [4., 3., 3., 3., 4.]]),
               lidar2img=torch.tensor([[8.,0,0,0],[0,8.,0,0],[0,0,1.,0],[0,0,0,1.]]),
               image_hw=(24, 32))
    reader = core.BoxQueryReader(bev_channels=8, image_channels=8, dim=16,
                                 num_layers=2, heads=2, image_levels=(0, 1),
                                 pc_range=(0, 0, -4, 10, 12, 10))
    return reader, boxes, torch.tensor([.8, .6]), torch.tensor([2, 3]), obs


def test_zero_identity_and_centre_height_codec(scene):
    reader, boxes, scores, labels, obs = scene
    result = reader(boxes, scores, labels, obs)
    assert torch.equal(result['boxes'], boxes)
    code = torch.zeros(2, 4)
    code[:, 3] = .7
    updated = core.update_boxes(boxes, code, reader.bounds)
    assert torch.allclose(core.box_centres(updated), core.box_centres(boxes), atol=1e-6)
    assert torch.equal(updated[:, [0, 1, 6]], boxes[:, [0, 1, 6]])
    assert (updated[:, 5] > boxes[:, 5]).all()


def test_image_pixel_centres_masks_and_depth():
    feature = torch.arange(12.).reshape(1, 3, 4)
    xyz = torch.tensor([[[0., 0., 1.], [3., 2., 1.], [0., 0., -1.], [9., 2., 1.]]])
    values, valid = core.sample_image(feature, xyz, torch.eye(4), (3, 4))
    assert torch.allclose(values[0, :2, 0], torch.tensor([0., 11.]), atol=1e-6)
    assert valid.tolist() == [[True, True, False, False]]
    assert torch.equal(values[0, 2:], torch.zeros(2, 1))


def test_bev_axis_and_cell_centres():
    yy, xx = torch.meshgrid(torch.arange(3.), torch.arange(4.), indexing='ij')
    feature = (xx + 10 * yy)[None]
    xyz = torch.tensor([[[.5, .5, 0.], [3.5, 2.5, 0.]]])
    values, _ = core.sample_bev(feature, xyz, (0, 0, -4, 4, 3, 2))
    assert torch.allclose(values[0, :, 0], torch.tensor([0., 23.]), atol=1e-6)


@pytest.mark.parametrize('use_image,use_radar', [(False,False),(True,False),(False,True),(True,True)])
def test_modality_arms_empty_points_and_invisible_camera(scene, use_image, use_radar):
    reader, boxes, scores, labels, obs = scene
    reader.use_image, reader.use_radar = use_image, use_radar
    obs['points'] = torch.empty(0, 5)
    obs['lidar2img'][2, 2] = -1
    output = reader(boxes, scores, labels, obs)
    losses = reader.loss(output, boxes, labels, boxes, labels)
    assert all(torch.isfinite(v) for v in losses.values())
    sum(losses.values()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in reader.parameters())


def test_target_classes_rejected(scene):
    reader, boxes, scores, labels, obs = scene
    with pytest.raises(ValueError, match='non-target'):
        reader(boxes, scores, torch.tensor([0, 3]), obs)


def test_empty_proposals_and_no_gt(scene):
    reader, boxes, scores, labels, obs = scene
    output = reader(boxes[:0], scores[:0], labels[:0], obs)
    losses = reader.loss(output, boxes[:0], labels[:0], boxes[:0], labels[:0])
    sum(losses.values()).backward()
    assert all(float(x) == 0. for x in losses.values())
    output = reader(boxes, scores, labels, obs)
    losses = reader.loss(output, boxes, labels, boxes[:0], labels[:0])
    assert float(losses['loss_bq_geometry']) == 0.
    assert float(losses['loss_bq_quality']) > 0.


def test_rotated_iou_matches_shapely_and_vertical_codec(scene):
    _, boxes, _, _, _ = scene
    torch.manual_seed(12)
    a = torch.cat((boxes.repeat(6,1), boxes[:1]), 0)
    b = a.clone()
    b[:, :2] += torch.randn(len(b), 2) * .7
    b[:, 2] += .4
    b[:, 6] += torch.randn(len(b)) * .4
    actual = core.overlaps(a, b).numpy()
    def polygon(box):
        local = np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]]) * box[3:5]
        c,s = np.cos(box[6]),np.sin(box[6])
        return Polygon(local @ np.array([[c,s],[-s,c]]) + box[:2])
    for i, x in enumerate(a.numpy()):
        for j, y in enumerate(b.numpy()):
            area = polygon(x).intersection(polygon(y)).area
            height = max(0, min(x[2]+x[5],y[2]+y[5])-max(x[2],y[2]))
            inter = area * height
            expected = inter / (np.prod(x[3:6])+np.prod(y[3:6])-inter)
            assert abs(actual[i,j]-expected) < 2e-5
    assert torch.allclose(core.overlaps(a,a).diagonal(), torch.ones(len(a)), atol=1e-5)


def test_geometry_has_image_radar_gradients_after_warmup(scene):
    reader, boxes, scores, labels, obs = scene
    gt = boxes.clone()
    gt[:, 2] += .3
    gt[:, 5] *= 1.2
    optimizer = torch.optim.AdamW(reader.parameters(), lr=.002)
    for _ in range(3):
        optimizer.zero_grad()
        result = reader(boxes, scores, labels, obs)
        losses = reader.loss(result, boxes, labels, gt, labels)
        sum(losses.values()).backward()
        optimizer.step()
    # Prove geometry itself reads these modalities, not only the quality loss.
    optimizer.zero_grad()
    result = reader(boxes, scores, labels, obs)
    reader.loss(result, boxes, labels, gt, labels)['loss_bq_geometry'].backward()
    for name in ['image_encoder.weight','radar_encoder.0.weight','bev_encoder.weight','offset.weight']:
        grad = dict(reader.named_parameters())[name].grad
        assert grad is not None and float(grad.norm()) > 0, name
    assert not torch.equal(result['boxes'], boxes)
    assert torch.equal(result['boxes'][:,[0,1,6]], boxes[:,[0,1,6]])


def test_protected_outputs_and_scores_never_change(scene):
    reader, boxes, scores, labels, obs = scene
    original = torch.cat((boxes[:1], boxes, boxes[:1]), 0)
    baseline = dict(boxes_3d=Boxes(original.clone()),
                    labels_3d=torch.tensor([0,2,3,1]),
                    scores_3d=torch.tensor([.99,.8,.6,.5]))
    for layer in reader.layers:
        torch.nn.init.constant_(layer.delta.bias, .3)
    for mode in ['identity','geometry','quality']:
        updated, _ = core.refine_result(reader, baseline, obs, mode)
        assert torch.equal(updated['boxes_3d'].tensor[[0,3]], original[[0,3]])
        assert torch.equal(updated['labels_3d'], baseline['labels_3d'])
        assert torch.equal(updated['scores_3d'], baseline['scores_3d'])
        assert len(updated['boxes_3d'].tensor) == len(original)
    assert torch.equal(baseline['boxes_3d'].tensor, original)


def test_quality_loss_does_not_push_geometry_updates(scene):
    reader, boxes, scores, labels, obs = scene
    out = reader(boxes, scores, labels, obs)
    reader.loss(out, boxes, labels, boxes, labels)['loss_bq_quality'].backward()
    for layer in reader.layers:
        assert layer.delta.weight.grad is None or layer.delta.weight.grad.abs().sum() == 0


def test_iterative_boxes_reach_next_sampling_and_total_bounds(scene, monkeypatch):
    reader, boxes, scores, labels, obs = scene
    seen = []
    tokens = reader._tokens
    def capture(current, query, observation):
        seen.append(current.detach().clone())
        return tokens(current, query, observation)
    monkeypatch.setattr(reader, "_tokens", capture)
    for layer in reader.layers:
        torch.nn.init.constant_(layer.delta.bias, 1.)
    out = reader(boxes, scores, labels, obs)
    assert torch.equal(seen[0], boxes)
    assert torch.equal(seen[1], out["stages"][0])
    assert not torch.equal(seen[0], seen[1])
    code = torch.cat(((core.box_centres(out["boxes"])[:, 2:3]-core.box_centres(boxes)[:, 2:3])/boxes[:, 5:6],
                      (out["boxes"][:, 3:6]/boxes[:, 3:6]).log()), -1)
    assert (code.abs() <= code.new_tensor(reader.bounds)+1.e-6).all()


def test_radar_does_not_drop_vertical_outliers(scene):
    reader, boxes, scores, labels, obs = scene
    query = reader._query(boxes, scores, labels)
    # Keep xy support but place z far outside the initial proposal height.
    obs["points"][:, 2] += 100.
    _, valid = reader._tokens(boxes, query, obs)
    radar_begin = 9 + 27*len(reader.image_levels)
    assert valid[:, radar_begin:-1].any()


def test_proxy_repair_damage_and_empty_predictions(scene):
    _, gt, _, labels, obs = scene
    old = gt.clone();old[0, 2] += 5.
    new = gt.clone();new[1, 2] += 5.
    report = core.geometry_diagnostics(old, new, labels, gt, labels, obs["points"])
    assert report["Car|all"]["proxy_repaired"] == 1
    assert report["Truck|all"]["proxy_damaged"] == 1
    report = core.geometry_diagnostics(old[:0], new[:0], labels[:0], gt, labels, obs["points"][:0])
    assert report["Car|pts0"]["gt"] == 1
    assert report["Car|all"]["near_fail"] == 0
