"""Object-local BEV residual writer and occupancy supervision.

This module is intentionally self-contained (PyTorch only) so its geometry and
gradient contracts can be exercised on CPU without importing the detector or
MMDetection3D.  Anchors use the physical gravity-centre encoding

    [x, y, z, log(dx), log(dy), log(dz), sin(yaw), cos(yaw)]

and the BEV tensor is indexed as ``[B, C, H=y, W=x]``.  The writer never
accepts ground truth.  ``occupancy_targets`` is the loss-only bridge from
matched GT anchors to detached local occupancy labels.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "ObjectLocalDecoder",
    "ObjectBEVWriter",
    "occupancy_targets",
    "balanced_occupancy_loss",
]

_DEFAULT_PC_RANGE = (0.0, -39.68, -4.0, 69.12, 39.68, 2.0)
_DECODED_KEYS = ("occupancy_logits", "value", "value_x", "value_y")


def _validate_positive_int(name: str, value: int) -> int:
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_pc_range(pc_range: Sequence[float]) -> Tuple[float, ...]:
    values = tuple(float(value) for value in pc_range)
    if len(values) != 6:
        raise ValueError(
            "pc_range must contain [x_min, y_min, z_min, x_max, y_max, z_max]"
        )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("pc_range values must be finite")
    if not values[3] > values[0] or not values[4] > values[1]:
        raise ValueError("pc_range x/y maxima must be greater than their minima")
    return values


def _safe_rotation(
    sin_yaw: torch.Tensor, cos_yaw: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalise finite sin/cos pairs; a zero pair becomes yaw=0."""
    norm = torch.sqrt(sin_yaw.square() + cos_yaw.square())
    eps = torch.finfo(norm.dtype).eps
    fallback = norm <= eps
    sin_yaw = torch.where(
        fallback, torch.zeros_like(sin_yaw), sin_yaw / norm.clamp_min(eps)
    )
    cos_yaw = torch.where(
        fallback, torch.ones_like(cos_yaw), cos_yaw / norm.clamp_min(eps)
    )
    return sin_yaw, cos_yaw


def _anchor_sizes(anchors: torch.Tensor) -> torch.Tensor:
    # Keep the decoder usable for large, but finite, physical boxes.  The clamp
    # also prevents exp overflow from turning a finite anchor into an output NaN.
    return torch.exp(anchors[..., 3:6].clamp(min=-20.0, max=20.0))


def _validate_same_device(**tensors: torch.Tensor) -> None:
    devices = {tensor.device for tensor in tensors.values()}
    if len(devices) > 1:
        raise ValueError(f"all tensors must be on the same device, got {devices}")


def _validate_valid_mask(
    valid_mask: torch.Tensor,
    shape: Tuple[int, ...],
    name: str,
) -> None:
    if not isinstance(valid_mask, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if valid_mask.shape != shape:
        raise ValueError(f"{name} must have shape {list(shape)}")
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"{name} must have dtype torch.bool")


class ObjectLocalDecoder(nn.Module):
    """Decode a 128-D object feature into a local occupancy/rank field.

    Args:
        feature_dim: Input feature channels.
        rank: Number of local residual basis channels.
        resolution: Side length of the per-object occupancy map.

    The module has no access to GT or the current dense BEV.  Its output keys
    are fixed because the writer and the bank loss share this interface.
    """

    def __init__(
        self, feature_dim: int = 128, rank: int = 16, resolution: int = 7
    ) -> None:
        super().__init__()
        self.feature_dim = _validate_positive_int("feature_dim", feature_dim)
        self.rank = _validate_positive_int("rank", rank)
        self.resolution = _validate_positive_int("resolution", resolution)

        self.trunk = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.GELU(),
        )
        self.occupancy_head = nn.Linear(
            self.feature_dim, self.resolution * self.resolution
        )
        self.value_head = nn.Linear(self.feature_dim, self.rank)
        self.value_x_head = nn.Linear(self.feature_dim, self.rank)
        self.value_y_head = nn.Linear(self.feature_dim, self.rank)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Map ``feature[B,K,C]`` to the four fixed local-field tensors."""
        if not isinstance(feature, torch.Tensor):
            raise TypeError("feature must be a torch.Tensor")
        if feature.ndim != 3:
            raise ValueError("feature must have shape [B, K, C]")
        if feature.shape[-1] != self.feature_dim:
            raise ValueError(
                f"feature last dimension must be {self.feature_dim}, "
                f"got {feature.shape[-1]}"
            )
        if not feature.is_floating_point():
            raise TypeError("feature must be a floating-point tensor")
        if not torch.isfinite(feature).all():
            raise ValueError("feature must contain only finite values")

        hidden = self.trunk(feature)
        occupancy = self.occupancy_head(hidden).view(
            feature.shape[0],
            feature.shape[1],
            self.resolution,
            self.resolution,
        )
        return {
            "occupancy_logits": occupancy,
            "value": self.value_head(hidden),
            "value_x": self.value_x_head(hidden),
            "value_y": self.value_y_head(hidden),
        }


class ObjectBEVWriter(nn.Module):
    """Write object-local low-rank residual fields into a dense BEV.

    For each query, points on the dense BEV cell centres are transformed into
    the query's canonical support ``u, v in [-1, 1]``.  The support is an
    oriented rectangle whose dimensions are ``support_scale * box_dx/dy``.
    Occupancy is sampled from the query's sigmoid local map with
    ``grid_sample(..., align_corners=True)``.  A smooth compact window is zero
    outside the support, so no value can leak outside the object support.

    Queries are processed in chunks.  A chunk materialises only scalar
    ``[B, Kc, H, W]`` geometry/weight tensors; the low-rank field is accumulated
    directly as ``[B, R, H, W]``.  No ``[B, K, C, H, W]`` tensor and no
    per-query CPU-side dynamic crop size is used.

    The final 1x1 projection is zero-initialised and bias-free, making the
    initial writer exactly the identity.  ``confidence`` is deliberately kept
    differentiable: it is part of the dense residual path and must receive
    gradients from the bank loss.
    """

    def __init__(
        self,
        bev_channels: int = 256,
        rank: int = 16,
        pc_range: Sequence[float] = _DEFAULT_PC_RANGE,
        support_scale: float = 2.0,
        chunk_size: int = 8,
    ) -> None:
        super().__init__()
        self.bev_channels = _validate_positive_int("bev_channels", bev_channels)
        self.rank = _validate_positive_int("rank", rank)
        self.pc_range = _validate_pc_range(pc_range)
        self.support_scale = float(support_scale)
        if not math.isfinite(self.support_scale) or self.support_scale <= 0.0:
            raise ValueError("support_scale must be a finite positive scalar")
        self.chunk_size = _validate_positive_int("chunk_size", chunk_size)

        self.projection = nn.Conv2d(
            self.rank, self.bev_channels, kernel_size=1, bias=False
        )
        nn.init.zeros_(self.projection.weight)

    def _validate_inputs(
        self,
        bev: torch.Tensor,
        anchors: torch.Tensor,
        decoded: Dict[str, torch.Tensor],
        confidence: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> Tuple[int, int, int, int, torch.Tensor]:
        if not isinstance(bev, torch.Tensor):
            raise TypeError("bev must be a torch.Tensor")
        if bev.ndim != 4:
            raise ValueError("bev must have shape [B, C, H, W]")
        if bev.shape[1] != self.bev_channels:
            raise ValueError(
                f"bev channel dimension must be {self.bev_channels}, "
                f"got {bev.shape[1]}"
            )
        if not bev.is_floating_point():
            raise TypeError("bev must be a floating-point tensor")
        if not torch.isfinite(bev).all():
            raise ValueError("bev must contain only finite values")
        batch_size, _, height, width = bev.shape
        if height <= 0 or width <= 0:
            raise ValueError("bev spatial dimensions must be positive")

        if not isinstance(anchors, torch.Tensor):
            raise TypeError("anchors must be a torch.Tensor")
        if anchors.ndim != 3 or anchors.shape[-1] != 8:
            raise ValueError("anchors must have shape [B, K, 8]")
        if anchors.shape[0] != batch_size:
            raise ValueError(
                f"anchors batch dimension must be {batch_size}, "
                f"got {anchors.shape[0]}"
            )
        if not anchors.is_floating_point():
            raise TypeError("anchors must be a floating-point tensor")
        num_queries = anchors.shape[1]

        if not isinstance(decoded, dict):
            raise TypeError("decoded must be a dict")
        missing = [key for key in _DECODED_KEYS if key not in decoded]
        if missing:
            raise KeyError(f"decoded is missing required keys: {missing}")
        for key in _DECODED_KEYS:
            if not isinstance(decoded[key], torch.Tensor):
                raise TypeError(f"decoded[{key!r}] must be a torch.Tensor")
        occupancy = decoded["occupancy_logits"]
        if occupancy.ndim != 4 or occupancy.shape[:2] != (batch_size, num_queries):
            raise ValueError(
                "decoded['occupancy_logits'] must have shape [B, K, R, R]"
            )
        if occupancy.shape[-2] != occupancy.shape[-1]:
            raise ValueError(
                "decoded['occupancy_logits'] must have square spatial dimensions"
            )
        for key in ("value", "value_x", "value_y"):
            value = decoded[key]
            if value.ndim != 3 or value.shape != (
                batch_size,
                num_queries,
                self.rank,
            ):
                raise ValueError(
                    f"decoded[{key!r}] must have shape [B, K, {self.rank}]"
                )
            if not value.is_floating_point():
                raise TypeError(f"decoded[{key!r}] must be floating point")
        if not occupancy.is_floating_point():
            raise TypeError("decoded['occupancy_logits'] must be floating point")

        if not isinstance(confidence, torch.Tensor):
            raise TypeError("confidence must be a torch.Tensor")
        if confidence.ndim != 2 or confidence.shape != (batch_size, num_queries):
            raise ValueError("confidence must have shape [B, K]")
        if not confidence.is_floating_point():
            raise TypeError("confidence must be a floating-point tensor")

        tensors = {
            "bev": bev,
            "anchors": anchors,
            "occupancy_logits": occupancy,
            "value": decoded["value"],
            "value_x": decoded["value_x"],
            "value_y": decoded["value_y"],
            "confidence": confidence,
        }
        if valid_mask is not None:
            if not isinstance(valid_mask, torch.Tensor):
                raise TypeError("valid_mask must be a torch.Tensor")
            tensors["valid_mask"] = valid_mask
        _validate_same_device(**tensors)

        if valid_mask is None:
            valid_mask = torch.ones(
                (batch_size, num_queries), dtype=torch.bool, device=bev.device
            )
        else:
            _validate_valid_mask(valid_mask, (batch_size, num_queries), "valid_mask")

        if not torch.isfinite(self.projection.weight).all():
            raise ValueError("projection.weight must contain only finite values")

        anchors_finite = torch.isfinite(anchors).all(dim=-1)
        confidence_finite = torch.isfinite(confidence)
        decoded_finite = torch.ones_like(valid_mask, dtype=torch.bool)
        for key in _DECODED_KEYS:
            decoded_finite = decoded_finite & torch.isfinite(decoded[key]).flatten(
                2
            ).all(dim=-1)
        if torch.any(valid_mask & ~anchors_finite):
            raise ValueError("valid query anchors must contain only finite values")
        if torch.any(valid_mask & ~confidence_finite):
            raise ValueError("valid query confidence must contain only finite values")
        if torch.any(valid_mask & ~decoded_finite):
            raise ValueError("valid query decoded fields must contain only finite values")
        return batch_size, num_queries, height, width, valid_mask

    def _project(self, low_rank_residual: torch.Tensor) -> torch.Tensor:
        weight = self.projection.weight.to(
            device=low_rank_residual.device, dtype=low_rank_residual.dtype
        )
        return F.conv2d(low_rank_residual, weight, bias=None)

    def forward(
        self,
        bev: torch.Tensor,
        anchors: torch.Tensor,
        decoded: Dict[str, torch.Tensor],
        confidence: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return ``(corrected_bev, diagnostics)``.

        Diagnostics contain the differentiable projected ``residual`` plus
        detached ``write_l1`` and ``support_fraction`` scalars.  Non-finite
        values in *valid* inputs or projection weights are rejected; a non-finite
        invalid query is safely replaced and contributes exactly zero.
        """
        batch_size, num_queries, height, width, valid_mask = self._validate_inputs(
            bev, anchors, decoded, confidence, valid_mask
        )

        anchors_finite = torch.isfinite(anchors).all(dim=-1)
        confidence_finite = torch.isfinite(confidence)
        decoded_finite = torch.ones_like(valid_mask, dtype=torch.bool)
        for key in _DECODED_KEYS:
            decoded_finite = decoded_finite & torch.isfinite(decoded[key]).flatten(
                2
            ).all(dim=-1)

        # Replacing rows of invalid queries is intentional.  Valid rows were
        # checked above and are never repaired silently.
        safe_anchors = torch.where(
            anchors_finite[..., None],
            anchors.to(device=bev.device, dtype=bev.dtype),
            torch.zeros((), device=bev.device, dtype=bev.dtype),
        )
        safe_confidence = torch.where(
            confidence_finite,
            confidence.to(device=bev.device, dtype=bev.dtype),
            torch.zeros((), device=bev.device, dtype=bev.dtype),
        )
        safe_decoded: Dict[str, torch.Tensor] = {}
        for key in _DECODED_KEYS:
            value = decoded[key]
            finite = torch.isfinite(value).flatten(2).all(dim=-1)
            safe_decoded[key] = torch.where(
                finite[..., None, None] if value.ndim == 4 else finite[..., None],
                value.to(device=bev.device, dtype=bev.dtype),
                torch.zeros((), device=bev.device, dtype=bev.dtype),
            )

        x_cell = torch.arange(width, device=bev.device, dtype=bev.dtype)
        y_cell = torch.arange(height, device=bev.device, dtype=bev.dtype)
        x_cell = (
            self.pc_range[0]
            + (x_cell + 0.5)
            * (self.pc_range[3] - self.pc_range[0])
            / float(width)
        )
        y_cell = (
            self.pc_range[1]
            + (y_cell + 0.5)
            * (self.pc_range[4] - self.pc_range[1])
            / float(height)
        )
        x_grid = x_cell.view(1, 1, 1, width)
        y_grid = y_cell.view(1, 1, height, 1)

        numerator = bev.new_zeros((batch_size, self.rank, height, width))
        weight_sum = bev.new_zeros((batch_size, 1, height, width))
        support_any = torch.zeros(
            (batch_size, height, width), dtype=torch.bool, device=bev.device
        )
        occupancy_map = torch.sigmoid(safe_decoded["occupancy_logits"])

        for chunk_start in range(0, num_queries, self.chunk_size):
            chunk_end = min(chunk_start + self.chunk_size, num_queries)
            chunk_anchors = safe_anchors[:, chunk_start:chunk_end]
            chunk_valid = valid_mask[:, chunk_start:chunk_end]
            chunk_confidence = safe_confidence[:, chunk_start:chunk_end]
            chunk_values = safe_decoded["value"][:, chunk_start:chunk_end]
            chunk_value_x = safe_decoded["value_x"][:, chunk_start:chunk_end]
            chunk_value_y = safe_decoded["value_y"][:, chunk_start:chunk_end]
            chunk_occupancy_map = occupancy_map[:, chunk_start:chunk_end]
            chunk_size_actual = chunk_end - chunk_start

            center_x = chunk_anchors[..., 0].unsqueeze(-1).unsqueeze(-1)
            center_y = chunk_anchors[..., 1].unsqueeze(-1).unsqueeze(-1)
            sizes = _anchor_sizes(chunk_anchors)
            sin_yaw, cos_yaw = _safe_rotation(
                chunk_anchors[..., 6], chunk_anchors[..., 7]
            )
            half_length = (0.5 * self.support_scale * sizes[..., 0]).clamp_min(
                torch.finfo(bev.dtype).eps
            )
            half_width = (0.5 * self.support_scale * sizes[..., 1]).clamp_min(
                torch.finfo(bev.dtype).eps
            )

            delta_x = x_grid - center_x
            delta_y = y_grid - center_y
            u = (
                delta_x * cos_yaw[..., None, None]
                + delta_y * sin_yaw[..., None, None]
            ) / half_length[..., None, None]
            v = (
                -delta_x * sin_yaw[..., None, None]
                + delta_y * cos_yaw[..., None, None]
            ) / half_width[..., None, None]

            inside = (u.abs() <= 1.0) & (v.abs() <= 1.0)
            u_local = u.clamp(-1.0, 1.0)
            v_local = v.clamp(-1.0, 1.0)
            window_x = 0.5 * (1.0 + torch.cos(math.pi * u_local))
            window_y = 0.5 * (1.0 + torch.cos(math.pi * v_local))
            window = torch.where(
                inside,
                window_x * window_y,
                torch.zeros_like(window_x),
            )

            canonical_grid = torch.stack((u_local, v_local), dim=-1).reshape(
                batch_size * chunk_size_actual, height, width, 2
            )
            occupancy = F.grid_sample(
                chunk_occupancy_map.reshape(
                    batch_size * chunk_size_actual,
                    1,
                    chunk_occupancy_map.shape[-2],
                    chunk_occupancy_map.shape[-1],
                ),
                canonical_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).reshape(batch_size, chunk_size_actual, height, width)
            weight = (
                occupancy
                * chunk_confidence[..., None, None]
                * window
                * chunk_valid[..., None, None].to(dtype=bev.dtype)
            )

            # Only scalar-weight x rank contractions are retained for backward;
            # no [B, Kc, R, H, W] local field is constructed.
            weighted_value = torch.einsum(
                "bkhw,bkr->brhw", weight, chunk_values
            )
            weighted_value_x = torch.einsum(
                "bkhw,bkr->brhw", weight * u_local, chunk_value_x
            )
            weighted_value_y = torch.einsum(
                "bkhw,bkr->brhw", weight * v_local, chunk_value_y
            )
            numerator = numerator + weighted_value + weighted_value_x + weighted_value_y
            weight_sum = weight_sum + weight.sum(dim=1, keepdim=True)
            support_any = support_any | (
                inside & chunk_valid[..., None, None]
            ).any(dim=1)

        low_rank_residual = numerator / (1.0 + weight_sum)
        residual = self._project(low_rank_residual)
        corrected_bev = bev + residual

        if residual.numel() > 0:
            write_l1 = residual.detach().abs().mean()
        else:
            write_l1 = residual.detach().sum()
        if support_any.numel() > 0:
            support_fraction = support_any.to(dtype=bev.dtype).mean().detach()
        else:
            support_fraction = bev.detach().new_zeros(())
        diagnostics = {
            "residual": residual,
            "write_l1": write_l1,
            "support_fraction": support_fraction,
        }
        return corrected_bev, diagnostics


@torch.no_grad()
def occupancy_targets(
    anchors: torch.Tensor,
    matched_gt_anchors: torch.Tensor,
    positive_mask: torch.Tensor,
    resolution: int = 7,
    support_scale: float = 2.0,
) -> torch.Tensor:
    """Build detached GT occupancy labels on each query's canonical grid.

    The query anchor defines the local support coordinates.  For every canonical
    point, the physical point is tested against the *matched GT* rotated
    footprint.  This is analytically rotated/scaled physical geometry; no
    normalized-coordinate shortcut is used.  Negative queries produce zeros.

    This helper is for loss construction only.  ``ObjectBEVWriter.forward`` does
    not accept GT anchors or targets.
    """
    if not isinstance(anchors, torch.Tensor):
        raise TypeError("anchors must be a torch.Tensor")
    if not isinstance(matched_gt_anchors, torch.Tensor):
        raise TypeError("matched_gt_anchors must be a torch.Tensor")
    if not isinstance(positive_mask, torch.Tensor):
        raise TypeError("positive_mask must be a torch.Tensor")
    if anchors.ndim != 3 or anchors.shape[-1] != 8:
        raise ValueError("anchors must have shape [B, K, 8]")
    if matched_gt_anchors.shape != anchors.shape:
        raise ValueError("matched_gt_anchors must have the same shape as anchors")
    _validate_valid_mask(
        positive_mask, (anchors.shape[0], anchors.shape[1]), "positive_mask"
    )
    if not anchors.is_floating_point() or not matched_gt_anchors.is_floating_point():
        raise TypeError("anchors and matched_gt_anchors must be floating point")
    _validate_same_device(
        anchors=anchors,
        matched_gt_anchors=matched_gt_anchors,
        positive_mask=positive_mask,
    )
    resolution = _validate_positive_int("resolution", resolution)
    support_scale = float(support_scale)
    if not math.isfinite(support_scale) or support_scale <= 0.0:
        raise ValueError("support_scale must be a finite positive scalar")

    anchors_finite = torch.isfinite(anchors).all(dim=-1)
    gt_finite = torch.isfinite(matched_gt_anchors).all(dim=-1)
    if torch.any(positive_mask & (~anchors_finite | ~gt_finite)):
        raise ValueError("positive queries require finite query and GT anchors")

    safe_anchors = torch.where(
        anchors_finite[..., None],
        anchors,
        torch.zeros((), device=anchors.device, dtype=anchors.dtype),
    )
    safe_gt = torch.where(
        gt_finite[..., None],
        matched_gt_anchors,
        torch.zeros((), device=anchors.device, dtype=anchors.dtype),
    )
    dtype = anchors.dtype
    sizes = _anchor_sizes(safe_anchors)
    gt_sizes = _anchor_sizes(safe_gt)
    sin_q, cos_q = _safe_rotation(safe_anchors[..., 6], safe_anchors[..., 7])
    sin_g, cos_g = _safe_rotation(safe_gt[..., 6], safe_gt[..., 7])
    half_support_length = (0.5 * support_scale * sizes[..., 0]).clamp_min(
        torch.finfo(dtype).eps
    )
    half_support_width = (0.5 * support_scale * sizes[..., 1]).clamp_min(
        torch.finfo(dtype).eps
    )

    canonical = torch.linspace(
        -1.0, 1.0, resolution, device=anchors.device, dtype=dtype
    )
    v, u = torch.meshgrid(canonical, canonical, indexing="ij")
    local_x = u[None, None, :, :] * half_support_length[..., None, None]
    local_y = v[None, None, :, :] * half_support_width[..., None, None]
    point_x = (
        safe_anchors[..., 0, None, None]
        + local_x * cos_q[..., None, None]
        - local_y * sin_q[..., None, None]
    )
    point_y = (
        safe_anchors[..., 1, None, None]
        + local_x * sin_q[..., None, None]
        + local_y * cos_q[..., None, None]
    )

    relative_x = point_x - safe_gt[..., 0, None, None]
    relative_y = point_y - safe_gt[..., 1, None, None]
    gt_local_x = (
        relative_x * cos_g[..., None, None]
        + relative_y * sin_g[..., None, None]
    )
    gt_local_y = (
        -relative_x * sin_g[..., None, None]
        + relative_y * cos_g[..., None, None]
    )
    inside = (
        (gt_local_x.abs() <= 0.5 * gt_sizes[..., 0, None, None])
        & (gt_local_y.abs() <= 0.5 * gt_sizes[..., 1, None, None])
        & (positive_mask & anchors_finite & gt_finite)[..., None, None]
    )
    return inside.to(dtype=dtype).detach()


def balanced_occupancy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    positive_mask: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Balanced local BCE for positive and negative queries.

    ``valid_mask`` may be ``[B, K]`` (query validity) or the full
    ``[B, K, R, R]`` cell validity.  Each valid query is first averaged over its
    valid cells; positive and negative query populations are then averaged
    separately.  If one population is empty, only the existing population is
    used.  If both are empty, the result is a differentiable zero.

    Non-finite logits or targets in valid cells are a hard error.  Only invalid
    cells may carry arbitrary values because they are explicitly excluded.
    """
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("logits and targets must be torch.Tensors")
    if logits.ndim != 4:
        raise ValueError("logits must have shape [B, K, R, R]")
    if targets.shape != logits.shape:
        raise ValueError("targets must have the same shape as logits")
    _validate_valid_mask(
        positive_mask, (logits.shape[0], logits.shape[1]), "positive_mask"
    )
    if not logits.is_floating_point() or not targets.is_floating_point():
        raise TypeError("logits and targets must be floating point")
    _validate_same_device(logits=logits, targets=targets, positive_mask=positive_mask)

    batch_size, num_queries, _, _ = logits.shape
    if valid_mask is None:
        valid_cells = torch.ones_like(logits, dtype=torch.bool)
    else:
        if not isinstance(valid_mask, torch.Tensor):
            raise TypeError("valid_mask must be a torch.Tensor")
        _validate_same_device(logits=logits, valid_mask=valid_mask)
        if valid_mask.shape == (batch_size, num_queries):
            _validate_valid_mask(
                valid_mask, (batch_size, num_queries), "valid_mask"
            )
            valid_cells = valid_mask[..., None, None].expand_as(logits)
        elif valid_mask.shape == logits.shape:
            _validate_valid_mask(valid_mask, tuple(logits.shape), "valid_mask")
            valid_cells = valid_mask
        else:
            raise ValueError("valid_mask must have shape [B, K] or [B, K, R, R]")

    if not torch.isfinite(logits[valid_cells]).all():
        raise ValueError("valid-cell logits must contain only finite values")
    if not torch.isfinite(targets[valid_cells]).all():
        raise ValueError("valid-cell targets must contain only finite values")
    if torch.any((targets[valid_cells] < 0.0) | (targets[valid_cells] > 1.0)):
        raise ValueError("valid-cell targets must lie in [0, 1]")

    # Invalid cells are replaced before BCE so their arbitrary values cannot
    # turn a valid loss into NaN.  This is not a repair of valid inputs.
    safe_logits = torch.where(valid_cells, logits, torch.zeros_like(logits))
    safe_targets = torch.where(valid_cells, targets, torch.zeros_like(targets))
    element_loss = F.binary_cross_entropy_with_logits(
        safe_logits, safe_targets, reduction="none"
    )

    valid_cells_float = valid_cells.to(dtype=element_loss.dtype)
    valid_count = valid_cells_float.sum(dim=(-1, -2))
    query_loss = (element_loss * valid_cells_float).sum(dim=(-1, -2))
    query_loss = query_loss / valid_count.clamp_min(1.0)
    query_valid = valid_count > 0
    positive_queries = positive_mask & query_valid
    negative_queries = (~positive_mask) & query_valid

    def _population_mean(mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        count = mask.sum()
        total = (query_loss * mask.to(dtype=query_loss.dtype)).sum()
        return total / count.clamp_min(1), count

    positive_loss, positive_count = _population_mean(positive_queries)
    negative_loss, negative_count = _population_mean(negative_queries)
    present = (positive_count > 0).to(dtype=query_loss.dtype) + (
        negative_count > 0
    ).to(dtype=query_loss.dtype)
    return (
        positive_loss * (positive_count > 0).to(dtype=query_loss.dtype)
        + negative_loss * (negative_count > 0).to(dtype=query_loss.dtype)
    ) / present.clamp_min(1.0)
