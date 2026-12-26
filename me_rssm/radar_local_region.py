"""C3 arm: radar point-to-local-region hierarchical early encoding (todo
direction 6, prereg docs/evidence/c3_prereg_20261205.json).

Single-variable contract with the DKP-det base
(TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py):
the ONLY change is the pts_voxel_encoder type swap to
``RadarPillarWithLocalRegion``. All base weights keep their names and shapes
so ``pretrained_tj4d.pth`` loads verbatim; the new region-context branch adds
an additive delta to the pillar features through a ZERO-initialised linear
head, so the init forward is bit-identical (up to a possible -0.0/+0.0 sign
bit) to ``RadarPillarFeatureNet``. When the config does not opt in, the base
code path runs untouched.

Mechanism (lit 07 @fa78ecc, cards 7/8/9):
  S1 point -> region:  per-cell (0.16 m, same grid as PointPillarsScatter)
     echo statistics [count/10, mean_z, mean_vr, mean_snr];
  S2 region -> region: three depthwise 3x3 branches (dilation 1/4/8 =
     0.48/1.44/2.72 m spans) + 1x1 expansion, summed; then a small-kernel
     interaction stack (2 x [dw 3x3 + pw 1x1]);
  S3 region -> point:  gather back at each pillar, ZERO-init Linear(64->64)
     produces the additive delta.
No norm, no dropout (no RNG consumption, no running stats); no query-based
design (anchor-head pipeline). Single-point injection only (RadarNeXt Table
III discipline).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mmdet3d.models.builder import VOXEL_ENCODERS
from mmdet3d.models.voxel_encoders.pillar_encoder import RadarPillarFeatureNet

# Grid geometry is derived from the config-provided point_cloud_range and
# voxel size, never hard-coded (asserted against the scatter output shape in
# the unit test).
NUM_POINT_SLOTS = 10          # pts_voxel_layer max_num_points in this lineage
NUM_RAW_CHANNELS = 5          # [x, y, z, v_r, SNR] (LoadPointsFromFile use_dim)
NUM_STAT_CHANNELS = 4         # [count/10, mean_z, mean_vr, mean_snr]


class RadarLocalRegionEncoder(nn.Module):
    """Point -> local-region -> pillar additive context (see module docstring)."""

    def __init__(self,
                 point_cloud_range=(0, -39.68, -4, 69.12, 39.68, 2),
                 voxel_size=(0.16, 0.16),
                 out_channels=64,
                 hidden_channels=64,
                 dilations=(1, 4, 8),
                 num_interaction_blocks=2,
                 use_checkpoint=True):
        super().__init__()
        self.pc_min_x = float(point_cloud_range[0])
        self.pc_min_y = float(point_cloud_range[1])
        self.pc_max_x = float(point_cloud_range[3])
        self.pc_max_y = float(point_cloud_range[4])
        self.vx = float(voxel_size[0])
        self.vy = float(voxel_size[1])
        # Grid extent mirrors PointPillarsScatter output_shape in this lineage
        # (output_shape=[ny, nx] with ny from the y range, nx from x range).
        self.nx = int(round((self.pc_max_x - self.pc_min_x) / self.vx))
        self.ny = int(round((self.pc_max_y - self.pc_min_y) / self.vy))
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.use_checkpoint = use_checkpoint

        hidden = hidden_channels
        # S2a: multi-radius branches (dw 3x3 at several dilations + 1x1 lift).
        self.scale_dws = nn.ModuleList([
            nn.Conv2d(NUM_STAT_CHANNELS, NUM_STAT_CHANNELS, 3,
                      padding=d, dilation=d, groups=NUM_STAT_CHANNELS)
            for d in dilations
        ])
        self.scale_lifts = nn.ModuleList([
            nn.Conv2d(NUM_STAT_CHANNELS, hidden, 1) for _ in dilations
        ])
        # S2b: local interaction stack (small-kernel dw + pw).
        blocks = []
        for _ in range(num_interaction_blocks):
            blocks.extend([
                nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                nn.ReLU(inplace=False),
                nn.Conv2d(hidden, hidden, 1),
                nn.ReLU(inplace=False),
            ])
        self.interaction = nn.Sequential(*blocks)
        self.act_in = nn.ReLU(inplace=False)
        # S3: zero-initialised projection -> additive delta.
        self.head = nn.Linear(hidden, out_channels)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def build_stat_grid(self, raw, num_points, coors):
        """Per-cell echo statistics on the 0.16 m pillar grid.

        raw: (M, P, C>=5) float; num_points: (M,) long; coors: (M, 4) [b,z,y,x].
        Returns (B, 4, ny, nx) with zeros at empty cells.
        """
        device = raw.device
        dtype = raw.dtype
        B = int(coors[:, 0].max().item()) + 1 if raw.shape[0] > 0 else 1
        M, P = raw.shape[0], raw.shape[1]
        if M == 0:
            return raw.new_zeros((B, NUM_STAT_CHANNELS, self.ny, self.nx))

        slots = torch.arange(P, device=device).view(1, P)
        valid = slots < num_points.view(M, 1)          # (M, P) bool
        x = raw[:, :, 0]
        y = raw[:, :, 1]
        in_range = (x >= self.pc_min_x) & (x < self.pc_max_x) \
            & (y >= self.pc_min_y) & (y < self.pc_max_y)
        valid = valid & in_range

        b_idx = coors[:, 0].long().view(M, 1).expand(M, P)
        ix = torch.div(x - self.pc_min_x, self.vx,
                       rounding_mode='floor').clamp_(0, self.nx - 1).long()
        iy = torch.div(y - self.pc_min_y, self.vy,
                       rounding_mode='floor').clamp_(0, self.ny - 1).long()

        # Per-cell sums via index_add_ on a flat (B*ny*nx) buffer per channel;
        # N (=M*P valid entries) is only the few thousand real echoes.
        flat = raw.new_zeros(B * self.ny * self.nx)
        cell = (b_idx * self.ny + iy) * self.nx + ix          # (M, P)
        cell_f = cell.reshape(-1)
        valid_f = valid.reshape(-1)
        sel = valid_f.nonzero(as_tuple=True)[0]

        count = raw.new_zeros(B * self.ny * self.nx)
        sum_z = raw.new_zeros(B * self.ny * self.nx)
        sum_vr = raw.new_zeros(B * self.ny * self.nx)
        sum_snr = raw.new_zeros(B * self.ny * self.nx)
        cell_sel = cell_f[sel]
        count.index_add_(0, cell_sel, torch.ones_like(cell_sel, dtype=dtype))
        z = raw[:, :, 2].reshape(-1)[sel]
        vr = raw[:, :, 3].reshape(-1)[sel]
        snr = raw[:, :, 4].reshape(-1)[sel]
        sum_z.index_add_(0, cell_sel, z)
        sum_vr.index_add_(0, cell_sel, vr)
        sum_snr.index_add_(0, cell_sel, snr)

        count = count.view(B, 1, self.ny, self.nx)
        cnt_pos = count.clamp(min=1.0)
        stat0 = count / float(NUM_POINT_SLOTS)
        stat1 = (sum_z.view(B, 1, self.ny, self.nx) / cnt_pos) * (count > 0)
        stat2 = (sum_vr.view(B, 1, self.ny, self.nx) / cnt_pos) * (count > 0)
        stat3 = (sum_snr.view(B, 1, self.ny, self.nx) / cnt_pos) * (count > 0)
        return torch.cat([stat0, stat1, stat2, stat3], dim=1)

    def context_grids(self, stat_grid):
        """Multi-radius aggregation + local interaction (S2)."""
        ctx = None
        for dw, lift in zip(self.scale_dws, self.scale_lifts):
            branch = self.act_in(lift(dw(stat_grid)))
            ctx = branch if ctx is None else ctx + branch
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self.interaction, ctx, use_reentrant=False)
        return self.interaction(ctx)

    def forward(self, raw, num_points, coors):
        """Return the additive delta (M, out_channels); exact 0 at init."""
        stat_grid = self.build_stat_grid(raw, num_points, coors)
        ctx = self.context_grids(stat_grid)                 # (B, H, ny, nx)
        M = raw.shape[0]
        if M == 0:
            return raw.new_zeros((0, self.out_channels))
        b_idx = coors[:, 0].long()
        x = raw[:, 0, 0]
        y = raw[:, 0, 1]
        ix = torch.div(x - self.pc_min_x, self.vx,
                       rounding_mode='floor').clamp_(0, self.nx - 1).long()
        iy = torch.div(y - self.pc_min_y, self.vy,
                       rounding_mode='floor').clamp_(0, self.ny - 1).long()
        gathered = ctx[b_idx, :, iy, ix]                    # (M, H)
        return self.head(gathered)                          # (M, out)


@VOXEL_ENCODERS.register_module()
class RadarPillarWithLocalRegion(RadarPillarFeatureNet):
    """Drop-in RadarPillarFeatureNet with the C3 region-context delta.

    config usage (the ONLY model change of the C3 arm):
        pts_voxel_encoder=dict(
            type='RadarPillarWithLocalRegion',
            ... all keys inherited verbatim from the base ...,
            local_region=dict(
                point_cloud_range=point_cloud_range,
                voxel_size=[voxel_size[0]/2, voxel_size[1]/2],
                ...))
    With local_region=None the forward is bit-identical to the base class.
    """

    def __init__(self, *args, local_region=None, **kwargs):
        super().__init__(*args, **kwargs)
        if local_region is not None:
            self.local_region = RadarLocalRegionEncoder(**local_region)
        else:
            self.local_region = None

    def forward(self, features, num_points, coors):
        pillar_features = super().forward(features, num_points, coors)
        if self.local_region is None:
            return pillar_features
        raw = features[:, :, :NUM_RAW_CHANNELS]
        delta = self.local_region(raw, num_points, coors)
        return pillar_features + delta.reshape(pillar_features.shape)
