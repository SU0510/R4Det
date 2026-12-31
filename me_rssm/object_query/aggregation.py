"""Geometry-aware observation sampling for explicit 3D object queries.

The observation input is deliberately self-contained: current-frame image FPN
features, the encoded cross-modal BEV produced by R4Det's frontend, and the
frontend depth distribution.  Sampling is implemented only with PyTorch so the
module has identical CPU and CUDA semantics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Softmax over valid entries; an all-invalid slice returns exact zeros."""
    mask = mask.bool()
    masked_logits = logits.masked_fill(~mask, -float("inf"))
    row_max = masked_logits.amax(dim=dim, keepdim=True)
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    numerator = torch.exp(masked_logits - row_max) * mask
    denominator = numerator.sum(dim=dim, keepdim=True)
    return numerator / denominator.clamp_min(torch.finfo(numerator.dtype).eps)


class ObjectGeometryAggregation(nn.Module):
    """Sample current-frame geometry for gravity-center 3D anchors.

    ``anchors`` are ``[x, y, z, log_dx, log_dy, log_dz, sin_yaw, cos_yaw]``.
    The sampled points are the anchor center, six face centers, and learned
    box-relative keypoints.  ``observation['lidar2img']`` must be the current
    augmented sensor-to-image matrix with standard pinhole semantics: its third
    transformed coordinate is camera-Z and its first two coordinates are divided
    by that Z.  No ground-truth data is accepted by this module.

    ``depth_range=(start, end, step)`` directly defines ascending depth-bin
    centers as ``arange(start, end, step)``.  Therefore the depth probability
    channel count must equal the number of those centers.  Image sampling uses
    padded image dimensions plus a half-pixel offset with ``align_corners=False``.
    The depth distribution follows R4Det's lifting grid instead: its feature
    cells are located by ``linspace(0, W - 1, W_depth)`` (and likewise for H),
    so it is sampled with ``align_corners=True``.  The valid region is checked
    separately using ``valid_image_hw``.

    ``bev_x_is_height=True`` means the encoded BEV tensor is indexed as
    ``[B, C, x, y]`` (height is LiDAR-x, width is LiDAR-y).  Setting it false
    means ``[B, C, y, x]``.
    """

    def __init__(
        self,
        feature_dim: int = 128,
        img_channels: Sequence[int] = (128,),
        bev_channels: int = 128,
        pc_range: Sequence[float] = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0),
        depth_range: Sequence[float] = (1.0, 60.0, 1.0),
        num_learnable_points: int = 6,
        bev_x_is_height: bool = True,
    ) -> None:
        super().__init__()
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if not isinstance(img_channels, Sequence) or isinstance(img_channels, str):
            raise TypeError("img_channels must be a sequence of per-level channels")
        if len(img_channels) == 0 or any(int(channel) <= 0 for channel in img_channels):
            raise ValueError("img_channels must contain at least one positive channel")
        if int(bev_channels) <= 0:
            raise ValueError("bev_channels must be positive")
        if len(pc_range) != 6:
            raise ValueError("pc_range must contain [x_min, y_min, z_min, x_max, y_max, z_max]")
        if len(depth_range) != 3:
            raise ValueError("depth_range must contain (start, end, step)")
        if num_learnable_points < 0:
            raise ValueError("num_learnable_points must be non-negative")

        pc_range_tensor = torch.as_tensor(pc_range, dtype=torch.float32)
        depth_values = torch.as_tensor(depth_range, dtype=torch.float32)
        depth_start, depth_end, depth_step = (float(value) for value in depth_values)
        if not depth_step > 0:
            raise ValueError("depth_range step must be positive")
        if not depth_end > depth_start:
            raise ValueError("depth_range end must be greater than start")
        depth_centers = torch.arange(depth_start, depth_end, depth_step, dtype=torch.float32)
        if depth_centers.numel() == 0:
            raise ValueError("depth_range must define at least one depth-bin center")

        self.feature_dim = int(feature_dim)
        self.img_channels = tuple(int(channel) for channel in img_channels)
        self.bev_channels = int(bev_channels)
        self.pc_range = tuple(float(value) for value in pc_range)
        self.depth_range = (depth_start, depth_end, depth_step)
        self.num_learnable_points = int(num_learnable_points)
        self.num_keypoints = 7 + self.num_learnable_points
        self.num_levels = len(self.img_channels)
        self.bev_x_is_height = bool(bev_x_is_height)

        self.register_buffer("_pc_range_tensor", pc_range_tensor, persistent=False)
        self.register_buffer("_depth_bin_centers", depth_centers, persistent=False)
        fixed_offsets = (
            (0.0, 0.0, 0.0),
            (-0.5, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            (0.0, -0.5, 0.0),
            (0.0, 0.5, 0.0),
            (0.0, 0.0, -0.5),
            (0.0, 0.0, 0.5),
        )
        self.register_buffer(
            "_fixed_offsets", torch.tensor(fixed_offsets, dtype=torch.float32), persistent=False
        )

        self.image_projections = nn.ModuleList(
            nn.Conv2d(channel, self.feature_dim, kernel_size=1)
            for channel in self.img_channels
        )
        self.bev_projection = nn.Conv2d(self.bev_channels, self.feature_dim, kernel_size=1)
        self.learned_offsets = nn.Linear(
            self.feature_dim, self.num_learnable_points * 3
        )
        self.keypoint_weights = nn.Linear(self.feature_dim, self.num_keypoints)
        self.level_weights = nn.Linear(
            self.feature_dim, self.num_keypoints * self.num_levels
        )
        self.modality_weights = nn.Linear(self.feature_dim, self.num_keypoints * 2)
        self.output_projection = nn.Linear(self.feature_dim, self.feature_dim)

    def _validate_observation(self, observation: dict, anchors: torch.Tensor) -> None:
        required = ("img_feats", "bev", "depth_probs", "lidar2img", "image_hw")
        missing = [key for key in required if key not in observation]
        if missing:
            raise KeyError(f"observation is missing required keys: {missing}")

        img_feats = observation["img_feats"]
        if not isinstance(img_feats, (list, tuple)) or len(img_feats) != self.num_levels:
            raise ValueError(
                f"observation['img_feats'] must contain {self.num_levels} FPN tensors"
            )
        batch = anchors.shape[0]
        for level, (feat, channels) in enumerate(zip(img_feats, self.img_channels)):
            if feat.ndim != 4 or feat.shape[0] != batch or feat.shape[1] != channels:
                raise ValueError(
                    f"img_feats[{level}] must have shape [B, {channels}, H, W] with B={batch}"
                )

        bev = observation["bev"]
        if bev.ndim != 4 or bev.shape[0] != batch or bev.shape[1] != self.bev_channels:
            raise ValueError(
                f"observation['bev'] must have shape [B, {self.bev_channels}, H, W]"
            )

        depth_probs = observation["depth_probs"]
        if depth_probs.ndim != 4 or depth_probs.shape[0] != batch:
            raise ValueError("observation['depth_probs'] must have shape [B, D, H, W]")
        if depth_probs.numel() == 0 or depth_probs.shape[1] == 0:
            raise ValueError("observation['depth_probs'] must not be empty")
        if depth_probs.shape[1] != self._depth_bin_centers.numel():
            raise ValueError(
                "depth_probs channel count must match depth_range bin centers "
                f"({self._depth_bin_centers.numel()})"
            )

        lidar2img = observation["lidar2img"]
        if lidar2img.shape != (batch, 4, 4):
            raise ValueError("observation['lidar2img'] must have shape [B, 4, 4]")
        image_hw = observation["image_hw"]
        if image_hw.shape != (batch, 2):
            raise ValueError("observation['image_hw'] must have shape [B, 2] as (H, W)")
        valid_image_hw = observation.get("valid_image_hw", image_hw)
        if valid_image_hw.shape != (batch, 2):
            raise ValueError(
                "observation['valid_image_hw'] must have shape [B, 2] as (H, W)"
            )
        if torch.any(image_hw <= 0) or torch.any(valid_image_hw <= 0):
            raise ValueError("image_hw and valid_image_hw entries must be positive")
        if torch.any(valid_image_hw > image_hw):
            raise ValueError("valid_image_hw must not exceed padded image_hw")

    def _make_keypoints(
        self, instance_features: torch.Tensor, anchors: torch.Tensor
    ) -> torch.Tensor:
        """Map center, face centers, and learned offsets to LiDAR coordinates."""
        batch, num_queries = anchors.shape[:2]
        center = anchors[..., :3]
        sizes = torch.exp(anchors[..., 3:6].clamp(-10.0, math.log(1.0e4)))
        sin_yaw, cos_yaw = anchors[..., 6], anchors[..., 7]
        zero = torch.zeros_like(sin_yaw)
        rotation = torch.stack(
            (
                torch.stack((cos_yaw, -sin_yaw, zero), dim=-1),
                torch.stack((sin_yaw, cos_yaw, zero), dim=-1),
                torch.stack((zero, zero, torch.ones_like(zero)), dim=-1),
            ),
            dim=-2,
        )

        fixed = self._fixed_offsets.to(dtype=anchors.dtype).view(1, 1, 7, 3)
        fixed = fixed.expand(batch, num_queries, -1, -1)
        learned = torch.tanh(
            self.learned_offsets(instance_features).view(
                batch, num_queries, self.num_learnable_points, 3
            )
        ) * 0.5
        local_offsets = torch.cat((fixed, learned), dim=2)
        scaled_offsets = local_offsets * sizes[:, :, None, :]
        global_offsets = torch.einsum("bkij,bkpj->bkpi", rotation, scaled_offsets)
        return center[:, :, None, :] + global_offsets

    @staticmethod
    def _project_points(
        points: torch.Tensor, lidar2img: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
        camera = torch.einsum("bij,bkpj->bkpi", lidar2img, homogeneous)
        camera_z = camera[..., 2]
        safe_z = torch.where(camera_z > 0, camera_z, torch.ones_like(camera_z))
        return camera[..., :2] / safe_z[..., None], camera_z

    @staticmethod
    def _image_grid(uv: torch.Tensor, image_hw: torch.Tensor) -> torch.Tensor:
        """Image-FPN grid: half-pixel cells and align_corners=False."""
        image_hw = image_hw.to(device=uv.device, dtype=uv.dtype)
        width = image_hw[:, 1].view(-1, 1, 1)
        height = image_hw[:, 0].view(-1, 1, 1)
        grid_x = 2.0 * (uv[..., 0] + 0.5) / width - 1.0
        grid_y = 2.0 * (uv[..., 1] + 0.5) / height - 1.0
        return torch.stack((grid_x, grid_y), dim=-1)

    @staticmethod
    def _depth_grid(uv: torch.Tensor, image_hw: torch.Tensor) -> torch.Tensor:
        """Depth-map grid: lifting cell centers and align_corners=True.

        R4Det's ``create_frustum`` uses ``linspace(0, W - 1, fW)`` and the
        analogous Y grid.  Matching that convention requires normalized
        endpoints 0 -> -1 and W-1 -> +1, with no half-pixel offset.
        """
        image_hw = image_hw.to(device=uv.device, dtype=uv.dtype)
        width = image_hw[:, 1].view(-1, 1, 1)
        height = image_hw[:, 0].view(-1, 1, 1)
        grid_x = torch.where(
            width > 1,
            2.0 * uv[..., 0] / (width - 1.0) - 1.0,
            torch.zeros_like(uv[..., 0]),
        )
        grid_y = torch.where(
            height > 1,
            2.0 * uv[..., 1] / (height - 1.0) - 1.0,
            torch.zeros_like(uv[..., 1]),
        )
        return torch.stack((grid_x, grid_y), dim=-1)

    def _sample_depth_probability(
        self,
        uv: torch.Tensor,
        camera_z: torch.Tensor,
        image_valid: torch.Tensor,
        depth_probs: torch.Tensor,
        image_hw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bilinearly read the full depth distribution and interpolate camera-Z."""
        batch, num_queries, num_points = camera_z.shape
        num_bins = depth_probs.shape[1]
        grid = self._depth_grid(uv, image_hw).reshape(
            batch, 1, num_queries * num_points, 2
        )
        depth_pdf = F.grid_sample(
            depth_probs,
            grid.clamp(-2.0, 2.0),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        depth_pdf = depth_pdf.reshape(batch, num_bins, num_queries, num_points)
        depth_pdf = depth_pdf.permute(0, 2, 3, 1)

        centers = self._depth_bin_centers.to(device=camera_z.device, dtype=camera_z.dtype)
        support = (camera_z >= centers[0]) & (camera_z <= centers[-1]) & image_valid
        position = ((camera_z - centers[0]) / self.depth_range[2]).clamp(
            0.0, float(num_bins - 1)
        )
        lower_position = torch.floor(position)
        fraction = position - lower_position
        lower = lower_position.long().clamp(0, num_bins - 1)
        upper = (lower + 1).clamp(0, num_bins - 1)
        lower_probability = depth_pdf.gather(-1, lower[..., None]).squeeze(-1)
        upper_probability = depth_pdf.gather(-1, upper[..., None]).squeeze(-1)
        probability = lower_probability * (1.0 - fraction) + upper_probability * fraction
        probability = torch.nan_to_num(
            probability, nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        support = support & torch.isfinite(probability)
        return probability * support.to(probability.dtype), support

    def _sample_image_levels(
        self,
        img_feats: Sequence[torch.Tensor],
        uv: torch.Tensor,
        image_valid: torch.Tensor,
        depth_probability: torch.Tensor,
        image_hw: torch.Tensor,
        instance_features: torch.Tensor,
    ) -> torch.Tensor:
        batch, num_queries, num_points = image_valid.shape
        grid = self._image_grid(uv, image_hw).reshape(batch, 1, num_queries * num_points, 2)
        grid = grid.clamp(-2.0, 2.0)
        sampled_levels = []
        for projection, feat in zip(self.image_projections, img_feats):
            sampled = F.grid_sample(
                projection(feat),
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            sampled = sampled.reshape(batch, self.feature_dim, num_queries, num_points)
            sampled = sampled.permute(0, 2, 3, 1)
            sampled_levels.append(sampled)
        sampled_levels = torch.stack(sampled_levels, dim=-2)
        sampled_levels = sampled_levels * (
            image_valid * depth_probability
        )[..., None, None]

        level_logits = self.level_weights(instance_features).view(
            batch, num_queries, num_points, self.num_levels
        )
        level_mask = image_valid[..., None].expand(-1, -1, -1, self.num_levels)
        level_weights = _masked_softmax(level_logits, level_mask, dim=-1)
        return (sampled_levels * level_weights[..., None]).sum(dim=-2)

    def _sample_bev(
        self, points: torch.Tensor, bev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, num_queries, num_points = points.shape[:3]
        pc_range = self._pc_range_tensor.to(device=points.device, dtype=points.dtype)
        x_min, y_min, _, x_max, y_max, _ = pc_range
        x, y = points[..., 0], points[..., 1]
        normalized_x = 2.0 * (x - x_min) / (x_max - x_min) - 1.0
        normalized_y = 2.0 * (y - y_min) / (y_max - y_min) - 1.0
        if self.bev_x_is_height:
            bev_grid = torch.stack((normalized_y, normalized_x), dim=-1)
        else:
            bev_grid = torch.stack((normalized_x, normalized_y), dim=-1)
        valid = (
            (x >= x_min)
            & (x <= x_max)
            & (y >= y_min)
            & (y <= y_max)
            & torch.isfinite(bev_grid).all(dim=-1)
        )
        grid = bev_grid.reshape(batch, 1, num_queries * num_points, 2).clamp(-2.0, 2.0)
        sampled = F.grid_sample(
            self.bev_projection(bev),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled = sampled.reshape(batch, self.feature_dim, num_queries, num_points)
        sampled = sampled.permute(0, 2, 3, 1)
        return sampled * valid[..., None].to(sampled.dtype), valid

    def forward(
        self,
        instance_features: torch.Tensor,
        anchors: torch.Tensor,
        observation: dict,
    ) -> torch.Tensor:
        if instance_features.ndim != 3 or instance_features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"instance_features must have shape [B, K, {self.feature_dim}]"
            )
        if anchors.ndim != 3 or anchors.shape[-1] != 8:
            raise ValueError("anchors must have shape [B, K, 8]")
        if anchors.shape[:2] != instance_features.shape[:2]:
            raise ValueError("instance_features and anchors must share [B, K]")
        self._validate_observation(observation, anchors)

        batch, num_queries, _ = instance_features.shape
        if batch == 0 or num_queries == 0:
            return instance_features.new_zeros((batch, num_queries, self.feature_dim))

        anchors = anchors.to(device=instance_features.device, dtype=instance_features.dtype)
        points = self._make_keypoints(instance_features, anchors)
        lidar2img = observation["lidar2img"].to(
            device=instance_features.device, dtype=instance_features.dtype
        )
        uv, camera_z = self._project_points(points, lidar2img)

        image_hw = observation["image_hw"].to(instance_features.device)
        valid_image_hw = observation.get("valid_image_hw", observation["image_hw"]).to(
            instance_features.device
        )
        valid_width = valid_image_hw[:, 1].to(instance_features.dtype).view(-1, 1, 1)
        valid_height = valid_image_hw[:, 0].to(instance_features.dtype).view(-1, 1, 1)
        image_valid = (
            (camera_z > 0)
            & torch.isfinite(uv).all(dim=-1)
            & (uv[..., 0] >= 0)
            & (uv[..., 0] < valid_width)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] < valid_height)
        )

        depth_probs = observation["depth_probs"].to(
            device=instance_features.device, dtype=instance_features.dtype
        )
        depth_probability, image_valid = self._sample_depth_probability(
            uv, camera_z, image_valid, depth_probs, image_hw
        )
        img_feats = [
            feat.to(device=instance_features.device, dtype=instance_features.dtype)
            for feat in observation["img_feats"]
        ]
        image_feature = self._sample_image_levels(
            img_feats, uv, image_valid, depth_probability, image_hw, instance_features
        )

        bev = observation["bev"].to(
            device=instance_features.device, dtype=instance_features.dtype
        )
        bev_feature, bev_valid = self._sample_bev(points, bev)

        modality_mask = torch.stack((image_valid, bev_valid), dim=-1)
        modality_logits = self.modality_weights(instance_features).view(
            batch, num_queries, self.num_keypoints, 2
        )
        modality_weights = _masked_softmax(modality_logits, modality_mask, dim=-1)
        point_features = (
            modality_weights[..., 0:1] * image_feature
            + modality_weights[..., 1:2] * bev_feature
        )

        point_valid = image_valid | bev_valid
        keypoint_logits = self.keypoint_weights(instance_features)
        keypoint_weights = _masked_softmax(keypoint_logits, point_valid, dim=-1)
        aggregated = (point_features * keypoint_weights[..., None]).sum(dim=2)
        output = self.output_projection(aggregated)
        has_any_valid = point_valid.any(dim=-1, keepdim=True).to(output.dtype)
        return output * has_any_valid
