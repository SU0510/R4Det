import torch
import pytest

from me_rssm.object_query.aggregation import ObjectGeometryAggregation


def _model(
    *,
    feature_dim=1,
    img_channels=(1,),
    bev_channels=1,
    pc_range=(0.0, 0.0, -2.0, 2.0, 2.0, 2.0),
    depth_range=(1.0, 4.0, 1.0),
    bev_x_is_height=True,
    select="image",
):
    model = ObjectGeometryAggregation(
        feature_dim=feature_dim,
        img_channels=img_channels,
        bev_channels=bev_channels,
        pc_range=pc_range,
        depth_range=depth_range,
        num_learnable_points=6,
        bev_x_is_height=bev_x_is_height,
    )
    for projection in model.image_projections:
        projection.weight.data.fill_(1.0)
        projection.bias.data.zero_()
    model.bev_projection.weight.data.fill_(1.0)
    model.bev_projection.bias.data.zero_()
    model.learned_offsets.weight.data.zero_()
    model.learned_offsets.bias.data.zero_()
    model.output_projection.weight.data.fill_(1.0)
    model.output_projection.bias.data.zero_()
    model.keypoint_weights.weight.data.zero_()
    model.keypoint_weights.bias.data.zero_()
    model.keypoint_weights.bias.data[0] = 100.0
    model.level_weights.weight.data.zero_()
    model.level_weights.bias.data.zero_()
    model.modality_weights.weight.data.zero_()
    model.modality_weights.bias.data.zero_()
    image_bias = 100.0 if select == "image" else -100.0
    for point in range(model.num_keypoints):
        model.modality_weights.bias.data[2 * point] = image_bias
        model.modality_weights.bias.data[2 * point + 1] = -image_bias
    return model


def _anchors(centers):
    centers = torch.as_tensor(centers, dtype=torch.float32).reshape(-1, 3)
    anchors = torch.zeros(1, len(centers), 8)
    anchors[0, :, :3] = centers
    anchors[0, :, 3:6] = -4.0
    anchors[0, :, 7] = 1.0
    return anchors


def _observation(img_feat, depth_probs, *, bev=None, image_hw=(4, 6), valid_hw=None, lidar=None):
    batch = img_feat.shape[0]
    if bev is None:
        bev = torch.zeros(batch, 1, 2, 2)
    if lidar is None:
        lidar = torch.eye(4).repeat(batch, 1, 1)
    observation = {
        "img_feats": [img_feat],
        "bev": bev,
        "depth_probs": depth_probs,
        "lidar2img": lidar,
        "image_hw": torch.tensor([image_hw], dtype=torch.long).repeat(batch, 1),
    }
    if valid_hw is not None:
        observation["valid_image_hw"] = torch.tensor([valid_hw], dtype=torch.long).repeat(batch, 1)
    return observation


def test_known_projection_and_resize_padding_use_pixel_centers():
    model = _model(select="image")
    image_feat = torch.zeros(1, 1, 2, 3)
    image_feat[0, 0, 0, 0] = 5.0
    depth_probs = torch.ones(1, 3, 2, 3)
    observation = _observation(image_feat, depth_probs, image_hw=(4, 6), valid_hw=(3, 4))

    instance = torch.ones(1, 1, 1)
    anchors = _anchors([(1.0, 1.0, 2.0)])
    points = model._make_keypoints(instance, anchors)
    uv, camera_z = model._project_points(points, observation["lidar2img"])
    assert torch.allclose(uv[0, 0, 0], torch.tensor([0.5, 0.5]))
    assert torch.allclose(camera_z[0, 0, 0], torch.tensor(2.0))
    grid = model._image_grid(uv, observation["image_hw"])
    assert torch.allclose(grid[0, 0, 0], torch.tensor([-2.0 / 3.0, -0.5]))

    output = model(instance, anchors, observation)
    assert torch.allclose(output, torch.tensor([[[5.0]]]), atol=1e-5)


def test_depth_pdf_matches_lifting_linspace_on_lowres_non_square_plane():
    model = _model(select="image")
    image_hw = torch.tensor([[6, 10]])
    uv = torch.tensor([[[[3.0, 0.0]]]])
    camera_z = torch.tensor([[[2.0]]])
    image_valid = torch.ones(1, 1, 1, dtype=torch.bool)

    # R4Det lifting places four width cells at linspace(0, 9, 4), so x=3 is
    # exactly cell 1.  The depth grid is (2 * 3 / 9 - 1, -1).
    depth_grid = model._depth_grid(uv, image_hw)
    assert torch.allclose(depth_grid[0, 0, 0], torch.tensor([-1.0 / 3.0, -1.0]))

    depth_probs = torch.zeros(1, 3, 2, 4)
    depth_probs[0, 1, 0, 1] = 1.0
    probability, support = model._sample_depth_probability(
        uv, camera_z, image_valid, depth_probs, image_hw
    )
    assert torch.allclose(probability[0, 0, 0], torch.tensor(1.0))
    assert bool(support[0, 0, 0])

    # The image-FPN convention is intentionally separate.  Reusing it for the
    # low-resolution depth plane with align_corners=False would sample 0.6 here:
    # both non-square axes have endpoint shifts.
    image_grid = model._image_grid(uv, image_hw)
    assert not torch.allclose(image_grid[0, 0, 0], depth_grid[0, 0, 0])
    wrong_grid = image_grid.reshape(1, 1, 1, 2)
    wrong_probability = torch.nn.functional.grid_sample(
        depth_probs, wrong_grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    assert torch.allclose(wrong_probability[0, 1, 0, 0], torch.tensor(0.6))


def test_behind_camera_out_of_bounds_and_all_invalid_are_safe_zeros():
    model = _model(select="image")
    image_feat = torch.ones(1, 1, 2, 3)
    depth_probs = torch.ones(1, 3, 2, 3)
    observation = _observation(image_feat, depth_probs, image_hw=(4, 6), valid_hw=(3, 4))
    instance = torch.ones(1, 2, 1)
    anchors = _anchors([(1.0, 1.0, -2.0), (100.0, 1.0, 2.0)])

    output = model(instance, anchors, observation)
    assert torch.equal(output, torch.zeros_like(output))


def test_depth_centers_define_support_and_diffuse_depth_probability():
    model = _model(select="image")
    image_feat = torch.ones(1, 1, 2, 3)
    depth_probs = torch.zeros(1, 3, 2, 3)
    depth_probs[0, 1] = 0.25
    depth_probs[0, 2] = 0.75
    observation = _observation(image_feat, depth_probs, image_hw=(4, 6), valid_hw=(3, 4))
    instance = torch.ones(1, 2, 1)
    anchors = _anchors([(1.0, 1.0, 2.5), (0.2, 0.2, 10.0)])

    points = model._make_keypoints(instance, anchors)
    uv, camera_z = model._project_points(points, observation["lidar2img"])
    seeded = torch.tensor([[True, True, True]])
    probability, support = model._sample_depth_probability(
        uv[:, :, :1], camera_z[:, :, :1], seeded, depth_probs, observation["image_hw"]
    )
    assert torch.allclose(probability[0, 0, 0], torch.tensor(0.5))
    assert bool(support[0, 0, 0])
    assert torch.equal(probability[0, 1, 0], torch.tensor(0.0))
    assert not bool(support[0, 1, 0])

    output = model(instance, anchors, observation)
    assert output[0, 0, 0] > 0
    assert torch.equal(output[0, 1, 0], torch.tensor(0.0))


def test_non_square_bev_respects_x_is_height_axis_convention():
    image_feat = torch.zeros(1, 1, 2, 2)
    depth_probs = torch.ones(1, 3, 2, 2)
    instance = torch.ones(1, 2, 1)

    model_x_height = _model(
        pc_range=(0.0, 0.0, -2.0, 2.0, 4.0, 2.0), bev_x_is_height=True, select="bev"
    )
    bev_x_height = torch.zeros(1, 1, 2, 4)
    bev_x_height[0, 0, 0, 1] = 5.0
    bev_x_height[0, 0, 1, 3] = 9.0
    observation = _observation(image_feat, depth_probs, bev=bev_x_height)
    anchors = _anchors([(0.5, 1.5, -2.0), (1.5, 3.5, -2.0)])
    output = model_x_height(instance, anchors, observation)
    assert torch.allclose(output[0, :, 0], torch.tensor([5.0, 9.0]), atol=1e-5)

    model_y_height = _model(
        pc_range=(0.0, 0.0, -2.0, 2.0, 4.0, 2.0), bev_x_is_height=False, select="bev"
    )
    bev_y_height = torch.zeros(1, 1, 4, 2)
    bev_y_height[0, 0, 1, 0] = 7.0
    observation = _observation(image_feat, depth_probs, bev=bev_y_height)
    output = model_y_height(instance[:, :1], _anchors([(0.5, 1.5, -2.0)]), observation)
    assert torch.allclose(output, torch.tensor([[[7.0]]]), atol=1e-5)


def test_empty_queries_return_declared_shape():
    model = _model()
    observation = _observation(
        torch.ones(2, 1, 2, 3), torch.ones(2, 3, 2, 3), image_hw=(4, 6), valid_hw=(3, 4)
    )
    output = model(torch.empty(2, 0, 1), torch.empty(2, 0, 8), observation)
    assert output.shape == (2, 0, 1)
    assert torch.equal(output, torch.zeros_like(output))


def test_instance_features_and_anchor_geometry_have_finite_gradients():
    torch.manual_seed(3)
    model = _model()
    for projection in model.image_projections:
        projection.weight.data.fill_(1.0)
        projection.bias.data.zero_()
    model.bev_projection.weight.data.fill_(1.0)
    model.bev_projection.bias.data.zero_()
    model.output_projection.weight.data.copy_(torch.eye(1))
    model.output_projection.bias.data.zero_()
    model.keypoint_weights.weight.data.normal_(std=0.1)
    model.modality_weights.weight.data.normal_(std=0.1)
    model.keypoint_weights.bias.data.zero_()
    model.modality_weights.bias.data.zero_()
    image_feat = torch.linspace(0.2, 1.0, steps=24).reshape(1, 1, 4, 6)
    depth_probs = torch.ones(1, 3, 4, 6)
    bev = torch.linspace(0.1, 0.9, steps=24).reshape(1, 1, 4, 6)
    observation = _observation(image_feat, depth_probs, bev=bev, image_hw=(4, 6))
    instance = torch.ones(1, 1, 1, requires_grad=True)
    anchors = _anchors([(1.0, 1.0, 2.0)]).requires_grad_(True)

    output = model(instance, anchors, observation)
    loss = output.square().sum() + output.sum()
    loss.backward()
    assert instance.grad is not None and torch.isfinite(instance.grad).all()
    assert anchors.grad is not None and torch.isfinite(anchors.grad).all()
    assert instance.grad.norm() > 0
    assert anchors.grad[..., :3].norm() > 0


def test_multi_scale_fpn_shapes_and_empty_or_mismatched_depth_rejection():
    model = ObjectGeometryAggregation(
        feature_dim=4,
        img_channels=(1, 2, 3),
        bev_channels=2,
        pc_range=(0.0, 0.0, -2.0, 2.0, 2.0, 2.0),
        depth_range=(1.0, 4.0, 1.0),
    )
    observation = {
        "img_feats": [torch.ones(1, 1, 4, 6), torch.ones(1, 2, 2, 3), torch.ones(1, 3, 1, 2)],
        "bev": torch.ones(1, 2, 2, 3),
        "depth_probs": torch.ones(1, 3, 2, 3),
        "lidar2img": torch.eye(4).unsqueeze(0),
        "image_hw": torch.tensor([[4, 6]]),
        "valid_image_hw": torch.tensor([[3, 4]]),
    }
    anchors = _anchors([(1.0, 1.0, 2.0), (1.5, 1.5, 2.5)])
    output = model(torch.ones(1, 2, 4), anchors, observation)
    assert output.shape == (1, 2, 4)
    assert torch.isfinite(output).all()

    empty_depth = dict(observation)
    empty_depth["depth_probs"] = torch.empty(1, 0, 2, 3)
    with pytest.raises(ValueError, match="must not be empty"):
        model(torch.ones(1, 2, 4), anchors, empty_depth)

    wrong_depth = dict(observation)
    wrong_depth["depth_probs"] = torch.ones(1, 2, 2, 3)
    with pytest.raises(ValueError, match="channel count"):
        model(torch.ones(1, 2, 4), anchors, wrong_depth)
