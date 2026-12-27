"""CPU contracts for the object-local BEV geometry module."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
_GEOMETRY_PATH = ROOT / "me_rssm" / "object_bev" / "geometry.py"
_SPEC = importlib.util.spec_from_file_location(
    "object_bev_geometry_under_test", _GEOMETRY_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
geometry = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(geometry)

ObjectLocalDecoder = geometry.ObjectLocalDecoder
ObjectBEVWriter = geometry.ObjectBEVWriter
occupancy_targets = geometry.occupancy_targets
balanced_occupancy_loss = geometry.balanced_occupancy_loss


def _anchor(x=0.0, y=0.0, z=0.0, dx=4.0, dy=2.0, dz=1.5, yaw=0.0):
    return torch.tensor(
        [
            x,
            y,
            z,
            math.log(dx),
            math.log(dy),
            math.log(dz),
            math.sin(yaw),
            math.cos(yaw),
        ],
        dtype=torch.float32,
    )


def _decoded(batch, queries, rank=3, resolution=5, occupancy=0.0, value=1.0, xy=0.0):
    return {
        "occupancy_logits": torch.full(
            (batch, queries, resolution, resolution), occupancy, dtype=torch.float32
        ),
        "value": torch.full((batch, queries, rank), value, dtype=torch.float32),
        "value_x": torch.full((batch, queries, rank), xy, dtype=torch.float32),
        "value_y": torch.full((batch, queries, rank), xy, dtype=torch.float32),
    }


def _bev_grid(batch, channels, height, width):
    coeff = torch.arange(channels, dtype=torch.float32).view(1, -1, 1, 1)
    yy = torch.linspace(-1.0, 1.0, height).view(1, 1, height, 1)
    xx = torch.linspace(-1.0, 1.0, width).view(1, 1, 1, width)
    return (coeff + yy + xx).expand(batch, -1, -1, -1)


def test_fixed_interfaces_and_decoder_shapes_gradients():
    decoder_parameters = inspect.signature(ObjectLocalDecoder.__init__).parameters
    assert list(decoder_parameters) == ["self", "feature_dim", "rank", "resolution"]
    assert decoder_parameters["feature_dim"].default == 128
    assert decoder_parameters["rank"].default == 16
    assert decoder_parameters["resolution"].default == 7

    writer_parameters = inspect.signature(ObjectBEVWriter.__init__).parameters
    assert list(writer_parameters) == [
        "self",
        "bev_channels",
        "rank",
        "pc_range",
        "support_scale",
        "chunk_size",
    ]
    assert writer_parameters["bev_channels"].default == 256
    assert writer_parameters["rank"].default == 16
    assert writer_parameters["support_scale"].default == 2.0
    assert writer_parameters["chunk_size"].default == 8
    forward_parameters = inspect.signature(ObjectBEVWriter.forward).parameters
    assert list(forward_parameters) == [
        "self",
        "bev",
        "anchors",
        "decoded",
        "confidence",
        "valid_mask",
    ]

    feature = torch.randn(2, 3, 128, requires_grad=True)
    decoder = ObjectLocalDecoder()
    output = decoder(feature)
    assert set(output) == {"occupancy_logits", "value", "value_x", "value_y"}
    assert output["occupancy_logits"].shape == (2, 3, 7, 7)
    assert output["value"].shape == (2, 3, 16)
    assert output["value_x"].shape == (2, 3, 16)
    assert output["value_y"].shape == (2, 3, 16)
    assert all(torch.isfinite(value).all() for value in output.values())
    sum(value.sum() for value in output.values()).backward()
    assert feature.grad is not None
    assert torch.isfinite(feature.grad).all()
    assert feature.grad.abs().sum() > 0


def test_zero_projection_is_strict_identity_and_diagnostics_are_detached():
    torch.manual_seed(3)
    writer = ObjectBEVWriter(bev_channels=4, rank=3, chunk_size=2)
    assert writer.projection.bias is None
    assert torch.equal(writer.projection.weight, torch.zeros_like(writer.projection.weight))

    bev = torch.randn(2, 4, 24, 20)
    anchors = torch.stack(
        (_anchor(x=10.0, y=-2.0, yaw=0.2), _anchor(x=40.0, y=8.0, yaw=-0.4)),
        dim=0,
    ).view(1, 2, 8).expand(2, -1, -1).clone()
    decoded = _decoded(2, 2, rank=3, resolution=5, occupancy=2.0, value=0.5, xy=0.1)
    corrected, diagnostics = writer(
        bev, anchors, decoded, torch.tensor([[0.8, 0.6], [0.7, 0.5]])
    )
    assert torch.equal(corrected, bev)
    assert set(diagnostics) == {"residual", "write_l1", "support_fraction"}
    assert torch.equal(diagnostics["residual"], torch.zeros_like(bev))
    assert diagnostics["write_l1"].item() == 0.0
    assert diagnostics["write_l1"].requires_grad is False
    assert diagnostics["support_fraction"].requires_grad is False
    assert diagnostics["support_fraction"].item() > 0.0


def test_nonzero_projection_changes_only_the_rotated_local_support():
    writer = ObjectBEVWriter(
        bev_channels=1,
        rank=1,
        pc_range=(0.0, -32.0, -4.0, 64.0, 32.0, 2.0),
    )
    with torch.no_grad():
        writer.projection.weight.fill_(1.0)
    bev = torch.zeros(1, 1, 64, 64)
    anchor = _anchor(x=32.0, y=0.0, dx=4.0, dy=2.0).view(1, 1, 8)
    decoded = _decoded(1, 1, rank=1, resolution=7, occupancy=20.0, value=1.0)
    corrected, _ = writer(bev, anchor, decoded, torch.ones(1, 1))
    delta = (corrected - bev)[0, 0]

    y = -32.0 + (torch.arange(64, dtype=torch.float32) + 0.5) * (64.0 / 64.0)
    x = 0.0 + (torch.arange(64, dtype=torch.float32) + 0.5) * (64.0 / 64.0)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    expected = (xx - 32.0).abs().le(4.0) & yy.abs().le(2.0)
    assert torch.count_nonzero(delta[~expected]) == 0
    assert delta[expected].abs().sum() > 0
    assert delta[31, 32].abs() > delta[31, 36].abs()


def test_x_y_centres_and_yaw_direction():
    pc_range = (0.0, -32.0, -4.0, 80.0, 32.0, 2.0)
    writer = ObjectBEVWriter(bev_channels=1, rank=1, pc_range=pc_range)
    with torch.no_grad():
        writer.projection.weight.fill_(1.0)
    bev = torch.zeros(6, 1, 64, 80)
    anchors = torch.stack(
        (
            _anchor(x=20.0, y=0.0, dx=6.0, dy=2.0, yaw=0.0),
            _anchor(x=60.0, y=0.0, dx=6.0, dy=2.0, yaw=0.0),
            _anchor(x=40.0, y=-15.0, dx=6.0, dy=2.0, yaw=0.0),
            _anchor(x=40.0, y=15.0, dx=6.0, dy=2.0, yaw=0.0),
            _anchor(x=40.0, y=0.0, dx=8.0, dy=2.0, yaw=0.0),
            _anchor(x=40.0, y=0.0, dx=8.0, dy=2.0, yaw=math.pi / 2.0),
        ),
        dim=0,
    ).view(6, 1, 8)
    decoded = _decoded(6, 1, rank=1, resolution=7, occupancy=20.0, value=1.0)
    corrected, _ = writer(bev, anchors, decoded, torch.ones(6, 1))
    delta = corrected[:, 0]

    y_centres = -32.0 + (torch.arange(64, dtype=torch.float32) + 0.5)
    x_centres = torch.arange(80, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(y_centres, x_centres, indexing="ij")
    for query_index, (expected_x, expected_y) in enumerate(
        ((20.0, 0.0), (60.0, 0.0), (40.0, -15.0), (40.0, 15.0))
    ):
        magnitude = delta[query_index].abs()
        total = magnitude.sum()
        centroid_x = (magnitude * xx).sum() / total
        centroid_y = (magnitude * yy).sum() / total
        assert abs(centroid_x.item() - expected_x) < 1.0
        assert abs(centroid_y.item() - expected_y) < 1.0

    flat_x = delta[4].abs().nonzero()
    flat_y = delta[5].abs().nonzero()
    span_x_0 = (flat_x[:, 1].max() - flat_x[:, 1].min()).item()
    span_y_0 = (flat_x[:, 0].max() - flat_x[:, 0].min()).item()
    span_x_90 = (flat_y[:, 1].max() - flat_y[:, 1].min()).item()
    span_y_90 = (flat_y[:, 0].max() - flat_y[:, 0].min()).item()
    assert span_x_0 > span_y_0
    assert span_y_90 > span_x_90


def test_empty_queries_all_invalid_and_invalid_nan_queries():
    writer = ObjectBEVWriter(bev_channels=3, rank=2)
    bev = torch.randn(2, 3, 12, 10)

    empty_anchors = torch.empty(2, 0, 8)
    empty_decoded = _decoded(2, 0, rank=2, resolution=5)
    corrected, diagnostics = writer(
        bev, empty_anchors, empty_decoded, torch.empty(2, 0)
    )
    assert torch.equal(corrected, bev)
    assert torch.isfinite(diagnostics["write_l1"])
    assert diagnostics["support_fraction"].item() == 0.0

    anchors = torch.stack(
        (_anchor(x=20.0, y=0.0), _anchor(x=40.0, y=0.0)), dim=0
    ).view(1, 2, 8).expand(2, -1, -1).clone()
    decoded = _decoded(2, 2, rank=2, resolution=5, occupancy=20.0, value=1.0)
    confidence = torch.ones(2, 2)
    valid = torch.zeros(2, 2, dtype=torch.bool)
    anchors[0, 1, 0] = float("nan")
    confidence[1, 1] = float("inf")
    decoded["occupancy_logits"][1, 1, 0, 0] = float("nan")
    corrected, diagnostics = writer(bev, anchors, decoded, confidence, valid_mask=valid)
    assert torch.equal(corrected, bev)
    assert torch.isfinite(diagnostics["write_l1"])
    assert diagnostics["support_fraction"].item() == 0.0

    loss = balanced_occupancy_loss(
        torch.zeros(2, 2, 5, 5, requires_grad=True),
        torch.zeros(2, 2, 5, 5),
        torch.tensor([[True, False], [False, True]]),
        valid_mask=torch.zeros(2, 2, dtype=torch.bool),
    )
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    assert loss.requires_grad


def test_valid_nan_inputs_and_projection_nan_fail_fast():
    writer = ObjectBEVWriter(bev_channels=2, rank=2)
    with torch.no_grad():
        writer.projection.weight.normal_(0.0, 0.01)
    bev = torch.zeros(1, 2, 16, 16)
    anchors = _anchor(x=8.0, y=0.0).view(1, 1, 8)
    decoded = _decoded(1, 1, rank=2, resolution=5, occupancy=1.0, value=1.0)
    confidence = torch.ones(1, 1)
    valid = torch.ones(1, 1, dtype=torch.bool)

    bad_bev = bev.clone()
    bad_bev[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="bev"):
        writer(bad_bev, anchors, decoded, confidence, valid)

    bad_anchors = anchors.clone()
    bad_anchors[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="anchors"):
        writer(bev, bad_anchors, decoded, confidence, valid)

    bad_confidence = confidence.clone()
    bad_confidence[0, 0] = float("inf")
    with pytest.raises(ValueError, match="confidence"):
        writer(bev, anchors, decoded, bad_confidence, valid)

    bad_decoded = copy.deepcopy(decoded)
    bad_decoded["occupancy_logits"][0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="decoded"):
        writer(bev, anchors, bad_decoded, confidence, valid)

    original_weight = writer.projection.weight.detach().clone()
    with torch.no_grad():
        writer.projection.weight[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="projection.weight"):
        writer(bev, anchors, decoded, confidence, valid)
    with torch.no_grad():
        writer.projection.weight.copy_(original_weight)

    with pytest.raises(TypeError, match="valid_mask"):
        writer(bev, anchors, decoded, confidence, torch.ones(1, 1))


def test_invalid_query_replacement_does_not_affect_valid_query():
    writer = ObjectBEVWriter(bev_channels=2, rank=2)
    with torch.no_grad():
        writer.projection.weight.normal_(0.0, 0.01)
    bev = _bev_grid(1, 2, 20, 24)
    anchors = torch.stack(
        (_anchor(x=18.0, y=-3.0, yaw=0.1), _anchor(x=48.0, y=4.0, yaw=-0.2)),
        dim=0,
    ).view(1, 2, 8)
    decoded = _decoded(1, 2, rank=2, resolution=5, occupancy=10.0, value=1.0, xy=0.1)
    confidence = torch.tensor([[0.9, 0.1]])
    valid = torch.tensor([[True, False]])

    anchors[0, 1, 0] = float("nan")
    decoded["value"][0, 1, 0] = float("inf")
    confidence[0, 1] = float("nan")
    corrected, _ = writer(bev, anchors, decoded, confidence, valid)

    isolated, _ = writer(
        bev,
        anchors[:, :1],
        {key: value[:, :1] for key, value in decoded.items()},
        confidence[:, :1],
        valid[:, :1],
    )
    assert torch.allclose(corrected, isolated, atol=1e-6, rtol=1e-5)


def test_no_cross_batch_leakage():
    writer = ObjectBEVWriter(bev_channels=2, rank=2, chunk_size=1)
    torch.manual_seed(11)
    with torch.no_grad():
        writer.projection.weight.copy_(torch.randn_like(writer.projection.weight))
    bev = _bev_grid(2, 2, 20, 24)
    anchors = torch.stack(
        (_anchor(x=18.0, y=-3.0, yaw=0.1), _anchor(x=48.0, y=4.0, yaw=-0.2)),
        dim=0,
    ).view(1, 2, 8).expand(2, -1, -1).clone()
    decoded = _decoded(2, 2, rank=2, resolution=5, occupancy=10.0, value=1.0, xy=0.1)
    confidence = torch.tensor([[0.9, 0.1], [0.3, 0.7]])
    full, _ = writer(bev, anchors, decoded, confidence)

    isolated, _ = writer(
        bev[1:2],
        anchors[1:2],
        {key: value[1:2] for key, value in decoded.items()},
        confidence[1:2],
    )
    assert torch.equal(full[1:2], isolated)


def test_chunk_size_does_not_change_output_or_support():
    torch.manual_seed(23)
    reference = ObjectBEVWriter(bev_channels=3, rank=4, chunk_size=1)
    with torch.no_grad():
        reference.projection.weight.normal_(0.0, 0.02)
    bev = _bev_grid(1, 3, 28, 32)
    anchors = torch.stack(
        [
            _anchor(x=6.0 + 7.0 * index, y=(-1.0) ** index * 3.0, yaw=0.07 * index)
            for index in range(5)
        ],
        dim=0,
    ).view(1, 5, 8)
    decoded = _decoded(1, 5, rank=4, resolution=7, occupancy=0.2, value=0.3, xy=0.15)
    confidence = torch.linspace(0.3, 0.9, 5).view(1, 5)
    valid = torch.tensor([[True, True, False, True, True]])

    corrected_1, diagnostics_1 = reference(bev, anchors, decoded, confidence, valid)
    for chunk_size in (2, 3, 8):
        writer = copy.deepcopy(reference)
        writer.chunk_size = chunk_size
        corrected, diagnostics = writer(bev, anchors, decoded, confidence, valid)
        assert torch.allclose(corrected, corrected_1, atol=1e-6, rtol=1e-5)
        assert torch.allclose(
            diagnostics["residual"], diagnostics_1["residual"], atol=1e-6, rtol=1e-5
        )
        assert torch.allclose(
            diagnostics["write_l1"], diagnostics_1["write_l1"], atol=1e-6, rtol=1e-5
        )
        assert torch.equal(
            diagnostics["support_fraction"], diagnostics_1["support_fraction"]
        )


def test_gradients_reach_decoder_feature_anchor_and_confidence_when_projection_nonzero():
    torch.manual_seed(17)
    feature = torch.randn(1, 1, 128, requires_grad=True)
    decoder = ObjectLocalDecoder()
    decoded = decoder(feature)
    writer = ObjectBEVWriter(bev_channels=2, rank=16, chunk_size=1)
    with torch.no_grad():
        writer.projection.weight.normal_(0.0, 0.02)
    bev = torch.zeros(1, 2, 32, 32)
    anchors = _anchor(x=32.0, y=0.0, yaw=0.17).view(1, 1, 8).requires_grad_(True)
    confidence = torch.tensor([[0.8]], requires_grad=True)
    corrected, _ = writer(bev, anchors, decoded, confidence)
    weights = (
        torch.linspace(-1.0, 1.0, 32)[None, None, :, None]
        * torch.linspace(1.0, -1.0, 32)[None, None, None, :]
    )
    (corrected * weights).sum().backward()

    assert feature.grad is not None and feature.grad.abs().sum() > 0
    assert anchors.grad is not None and torch.isfinite(anchors.grad).all()
    assert anchors.grad.abs().sum() > 0
    assert confidence.grad is not None and confidence.grad.abs().sum() > 0


def test_known_unrotated_gt_occupancy_targets_and_detachment():
    anchors = torch.stack(
        (_anchor(x=0.0, y=0.0), _anchor(x=8.0, y=0.0)), dim=0
    ).view(1, 2, 8)
    gt = torch.stack(
        (_anchor(x=0.0, y=0.0), _anchor(x=-8.0, y=0.0)), dim=0
    ).view(1, 2, 8)
    anchors.requires_grad_(True)
    gt.requires_grad_(True)
    positive = torch.tensor([[True, False]])
    targets = occupancy_targets(anchors, gt, positive)

    assert targets.shape == (1, 2, 7, 7)
    assert targets.dtype == torch.float32
    assert targets.requires_grad is False
    expected = torch.zeros(7, 7)
    expected[2:5, 2:5] = 1.0
    assert torch.equal(targets[0, 0], expected)
    assert torch.count_nonzero(targets[0, 1]) == 0


def test_rotated_and_translated_gt_occupancy_targets_use_physical_coordinates():
    query = _anchor(x=0.0, y=0.0, dx=4.0, dy=2.0, yaw=0.0).view(1, 1, 8)
    gt_rotated = _anchor(
        x=0.0, y=0.0, dx=4.0, dy=2.0, yaw=math.pi / 2.0
    ).view(1, 1, 8)
    target = occupancy_targets(
        query, gt_rotated, torch.ones(1, 1, dtype=torch.bool)
    )
    nonzero_columns = torch.unique(torch.nonzero(target[0, 0])[:, 1])
    assert torch.equal(nonzero_columns, torch.tensor([3]))
    assert target[0, 0, :, 3].sum() >= 5

    gt_translated = _anchor(x=2.0, y=0.0, dx=4.0, dy=2.0, yaw=0.0).view(1, 1, 8)
    target = occupancy_targets(
        query, gt_translated, torch.ones(1, 1, dtype=torch.bool)
    )
    nonzero_columns = torch.unique(torch.nonzero(target[0, 0])[:, 1])
    assert torch.equal(nonzero_columns, torch.tensor([3, 4, 5, 6]))


def test_balanced_occupancy_loss_balances_present_query_populations():
    logits = torch.zeros(1, 3, 3, 3)
    targets = torch.zeros_like(logits)
    targets[0, 0, 1, 1] = 1.0
    positive = torch.tensor([[True, False, False]])
    valid = torch.tensor([[True, True, False]])
    loss = balanced_occupancy_loss(logits, targets, positive, valid)
    element = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    positive_mean = element[0, 0].mean()
    negative_mean = element[0, 1].mean()
    expected = 0.5 * (positive_mean + negative_mean)
    assert torch.allclose(loss, expected)

    only_negative = balanced_occupancy_loss(
        logits, targets, torch.zeros_like(positive), valid
    )
    assert torch.allclose(only_negative, element[0, 1].mean())

    cell_valid = valid[..., None, None].expand_as(logits).clone()
    cell_valid[0, 0, 0, 0] = False
    cell_loss = balanced_occupancy_loss(logits, targets, positive, cell_valid)
    assert torch.isfinite(cell_loss)


def test_balanced_loss_rejects_valid_nan_and_invalid_mask_types():
    logits = torch.zeros(1, 1, 3, 3)
    targets = torch.zeros_like(logits)
    positive = torch.ones(1, 1, dtype=torch.bool)
    valid = torch.ones(1, 1, dtype=torch.bool)

    bad_logits = logits.clone()
    bad_logits[0, 0, 1, 1] = float("nan")
    with pytest.raises(ValueError, match="logits"):
        balanced_occupancy_loss(bad_logits, targets, positive, valid)

    bad_targets = targets.clone()
    bad_targets[0, 0, 1, 1] = float("nan")
    with pytest.raises(ValueError, match="targets"):
        balanced_occupancy_loss(logits, bad_targets, positive, valid)

    with pytest.raises(TypeError, match="valid_mask"):
        balanced_occupancy_loss(logits, targets, positive, torch.ones(1, 1))

    cell_valid = torch.ones_like(logits, dtype=torch.bool)
    cell_valid[0, 0, 1, 1] = False
    invalid_nan_logits = logits.clone()
    invalid_nan_logits[0, 0, 1, 1] = float("nan")
    loss = balanced_occupancy_loss(
        invalid_nan_logits, targets, positive, cell_valid
    )
    assert torch.isfinite(loss)


def test_different_sizes_chunking_and_cpu():
    writer = ObjectBEVWriter(
        bev_channels=6,
        rank=3,
        pc_range=(0.0, -16.0, -4.0, 40.0, 16.0, 2.0),
        chunk_size=2,
    )
    bev = torch.randn(2, 6, 17, 13)
    anchors = torch.tensor(
        [
            [
                _anchor(x=5.0, y=-4.0).tolist(),
                _anchor(x=20.0, y=0.0).tolist(),
                _anchor(x=35.0, y=4.0).tolist(),
            ],
            [
                _anchor(x=10.0, y=4.0).tolist(),
                _anchor(x=25.0, y=-4.0).tolist(),
                _anchor(x=39.0, y=0.0).tolist(),
            ],
        ],
        dtype=torch.float32,
    )
    decoded = _decoded(2, 3, rank=3, resolution=5, occupancy=1.0, value=0.2, xy=0.1)
    with torch.no_grad():
        writer.projection.weight.normal_(0.0, 0.01)
    confidence = torch.full((2, 3), 0.5)
    valid = torch.tensor([[True, True, False], [True, False, True]])
    assert next(writer.parameters()).device.type == "cpu"
    corrected, diagnostics = writer(bev, anchors, decoded, confidence, valid)
    assert corrected.device.type == "cpu"
    assert corrected.shape == bev.shape
    assert diagnostics["residual"].shape == bev.shape
    assert torch.isfinite(corrected).all()
    assert torch.isfinite(diagnostics["write_l1"])
    assert 0.0 <= diagnostics["support_fraction"].item() <= 1.0
