import torch
import torch.nn as nn
import torch.nn.functional as F


def _box_tensor(boxes):
    if boxes is None:
        return None
    return boxes.tensor if hasattr(boxes, 'tensor') else boxes


def _point_tensor(points):
    if points is None:
        return None
    return points.tensor if hasattr(points, 'tensor') else points


@torch.no_grad()
def build_future_write_target(prev_boxes, prev_labels, cur_boxes, cur_labels,
                              cur_points, point_cloud_range, match_dist=2.0,
                              radar_zero_only=True, z_tolerance=0.3,
                              device=None,
                              prev_occluded=None, prev_truncated=None,
                              neg_filter=False, boundary_margin=3.0):
    """v2a/v2c extensions (backward compatible, defaults off):

    - ``prev_occluded``/``prev_truncated``: per-source-GT KITTI flags aligned
      with ``prev_boxes`` rows (BEFORE the ``valid_label`` filter). Purely
      plumbing; they are only consumed when ``neg_filter`` is True.
    - ``neg_filter`` (v2a): negatives (label==0) whose source object is
      occluded>=2 OR truncated>=0.8 OR near a BEV boundary of
      ``point_cloud_range`` (within ``boundary_margin``) are dropped
      entirely (not down-weighted). The dropped count is returned as
      ``num_neg_filtered`` (float stat, fused-parse safe).
    - v2c: displacement targets for positives (matched pairs):
      ``disp_targets = disp - per-sample median(disp over matched pairs)``,
      valid only for matched entries, and only when the sample has >= 2
      matched pairs surviving the keep filter (otherwise the sample has no
      displacement loss). Always computed; consumers gate on
      ``disp_valid``.
    """
    prev = _box_tensor(prev_boxes)
    cur = _box_tensor(cur_boxes)
    if device is None:
        device = (prev.device if prev is not None else
                  cur.device if cur is not None else torch.device('cpu'))
    empty = dict(
        centers=torch.zeros((0, 2), device=device),
        labels=torch.zeros((0,), device=device),
        radar_counts=torch.zeros((0,), dtype=torch.long, device=device),
        valid=torch.zeros((0,), dtype=torch.bool, device=device),
        disp_targets=torch.zeros((0, 2), device=device),
        disp_valid=torch.zeros((0,), dtype=torch.bool, device=device),
        point_cloud_range=point_cloud_range,
        num_candidates=torch.zeros((), device=device),
        num_radar_zero=torch.zeros((), device=device),
        num_neg_filtered=torch.zeros((), device=device),
    )
    if prev is None or prev.numel() == 0:
        return empty

    if prev_occluded is not None:
        prev_occluded = torch.as_tensor(prev_occluded).detach() \
            .reshape(-1).to(device=device)
        if prev_occluded.numel() != _box_tensor(prev_boxes).shape[0]:
            raise ValueError(
                'prev_occluded length does not match prev_boxes')
    if prev_truncated is not None:
        prev_truncated = torch.as_tensor(prev_truncated).detach() \
            .reshape(-1).float().to(device=device)
        if prev_truncated.numel() != _box_tensor(prev_boxes).shape[0]:
            raise ValueError(
                'prev_truncated length does not match prev_boxes')

    prev = prev.detach().float().to(device)
    prev_labels = prev_labels.detach().to(device=device, dtype=torch.long)
    valid_label = prev_labels >= 0
    prev = prev[valid_label]
    prev_labels = prev_labels[valid_label]
    if prev_occluded is not None:
        prev_occluded = prev_occluded[valid_label.to(prev_occluded.device)]
    if prev_truncated is not None:
        prev_truncated = prev_truncated[valid_label.to(prev_truncated.device)]
    if prev.numel() == 0:
        return empty
    matched = torch.zeros((prev.shape[0],), dtype=torch.bool,
                          device=prev.device)
    disp_map = torch.zeros((prev.shape[0], 2), dtype=torch.float32,
                           device=prev.device)
    if cur is not None and cur.numel() > 0:
        cur = cur.detach().float().cpu()
        cur_labels = cur_labels.detach().to(device=cur.device,
                                            dtype=torch.long)
        valid_cur = cur_labels >= 0
        cur = cur[valid_cur]
        cur_labels = cur_labels[valid_cur]
        prev_cpu = prev.cpu()
        if cur.numel() > 0:
            dist = torch.cdist(prev_cpu[:, :2], cur[:, :2])
            same_class = prev_labels.cpu()[:, None] == cur_labels[None, :]
            candidates = torch.nonzero(same_class & (dist <= match_dist))
            if candidates.numel() > 0:
                order = torch.argsort(dist[candidates[:, 0], candidates[:, 1]])
                used_prev = set()
                used_cur = set()
                for idx in order.tolist():
                    i, j = candidates[idx].tolist()
                    if i in used_prev or j in used_cur:
                        continue
                    used_prev.add(i)
                    used_cur.add(j)
                    matched[i] = True
                    disp_map[i] = cur[j, :2] - prev_cpu[i, :2]

    points = _point_tensor(cur_points)
    if not radar_zero_only:
        radar_counts = torch.full(
            (prev.shape[0],), -1, dtype=torch.long, device=prev.device)
    elif points is None or points.numel() == 0:
        radar_counts = torch.zeros((prev.shape[0],), dtype=torch.long,
                                   device=prev.device)
    else:
        points = points.detach().float().to(prev.device)[:, :3]
        radar_counts = torch.zeros((prev.shape[0],), dtype=torch.long,
                                   device=prev.device)
        for start in range(0, prev.shape[0], 32):
            boxes = prev[start:start + 32]
            dx = points[None, :, 0] - boxes[:, 0, None]
            dy = points[None, :, 1] - boxes[:, 1, None]
            dz = points[None, :, 2] - (
                boxes[:, 2, None] + boxes[:, 5, None] / 2)
            cos = torch.cos(boxes[:, 6])[:, None]
            sin = torch.sin(boxes[:, 6])[:, None]
            local_x = dx * cos + dy * sin
            local_y = -dx * sin + dy * cos
            inside = (
                (local_x.abs() <= boxes[:, 3, None] / 2)
                & (local_y.abs() <= boxes[:, 4, None] / 2)
                & (dz.abs() <= boxes[:, 5, None] / 2 + z_tolerance)
            )
            radar_counts[start:start + 32] = inside.sum(dim=1)

    x_min, y_min, _, x_max, y_max, _ = point_cloud_range
    centers = prev[:, :2]
    in_range = (
        (centers[:, 0] >= x_min) & (centers[:, 0] <= x_max)
        & (centers[:, 1] >= y_min) & (centers[:, 1] <= y_max)
    )
    keep = in_range
    if radar_zero_only:
        keep = keep & (radar_counts == 0)

    # v2c: displacement targets for matched pairs. The per-sample flow is the
    # median displacement over the sample's matched pairs that survive the
    # keep filter; samples with < 2 such pairs carry no displacement loss.
    kept_matched = matched & keep
    n_kept_matched = int(kept_matched.sum().item())
    disp_targets = torch.zeros((prev.shape[0], 2), dtype=torch.float32,
                               device=prev.device)
    disp_valid = torch.zeros((prev.shape[0],), dtype=torch.bool,
                             device=prev.device)
    if n_kept_matched >= 2:
        flow = torch.median(disp_map[kept_matched], dim=0).values
        disp_targets[kept_matched] = disp_map[kept_matched] - flow
        disp_valid[kept_matched] = True

    # v2a: drop noisy negatives entirely (occluded / truncated / near
    # boundary). Positives are never dropped by this rule.
    num_neg_filtered = torch.zeros((), device=device)
    if neg_filter:
        if prev_occluded is None or prev_truncated is None:
            raise RuntimeError(
                'future_write neg_filter requires prev_occluded and '
                'prev_truncated from the dataset pipeline')
        neg = ~matched[keep]
        occ_flag = prev_occluded[keep] >= 2
        trunc_flag = prev_truncated[keep] >= 0.8
        bc = centers[keep]
        near_boundary = (
            (bc[:, 0] - x_min <= boundary_margin)
            | (x_max - bc[:, 0] <= boundary_margin)
            | (bc[:, 1] - y_min <= boundary_margin)
            | (y_max - bc[:, 1] <= boundary_margin)
        )
        drop_mask = neg & (occ_flag | trunc_flag | near_boundary)
        num_neg_filtered = drop_mask.sum().float().to(device)
        keep_final = keep.clone()
        keep_final[keep] = ~drop_mask
        keep = keep_final

    labels = matched[keep].to(device=device, dtype=torch.float32)
    return dict(
        centers=centers[keep].to(device),
        labels=labels,
        radar_counts=radar_counts[keep].to(device),
        valid=keep[keep].to(device),
        disp_targets=disp_targets[keep].to(device),
        disp_valid=disp_valid[keep].to(device),
        point_cloud_range=point_cloud_range,
        num_candidates=prev.new_tensor(float(prev.shape[0])).to(device),
        num_radar_zero=((radar_counts == 0).sum().float().to(device)
                        if radar_zero_only else torch.tensor(
                            -1.0, device=device)),
        num_neg_filtered=num_neg_filtered,
    )


def build_batch_future_write_target(prev_boxes, prev_labels, cur_boxes,
                                    cur_labels, cur_points, sample_valid,
                                    point_cloud_range, device, **kwargs):
    centers, labels, radar_counts, valid, sample_ids = [], [], [], [], []
    disp_targets, disp_valid = [], []
    num_candidates, num_radar_zero, num_neg_filtered = [], [], []
    radar_zero_only = kwargs.get('radar_zero_only', True)
    # per-sample KITTI flag lists (batch level); sliced per sample below
    prev_occluded_seq = kwargs.pop('prev_occluded', None)
    prev_truncated_seq = kwargs.pop('prev_truncated', None)
    for i in range(len(prev_boxes)):
        if not bool(sample_valid[i]):
            continue
        sample_kwargs = dict(kwargs)
        if prev_occluded_seq is not None:
            sample_kwargs['prev_occluded'] = prev_occluded_seq[i]
        if prev_truncated_seq is not None:
            sample_kwargs['prev_truncated'] = prev_truncated_seq[i]
        target = build_future_write_target(
            prev_boxes[i], prev_labels[i], cur_boxes[i], cur_labels[i],
            cur_points[i], point_cloud_range, device=device, **sample_kwargs)
        n = target['labels'].numel()
        num_candidates.append(target['num_candidates'])
        num_radar_zero.append(target['num_radar_zero'])
        num_neg_filtered.append(target['num_neg_filtered'])
        if n == 0:
            continue
        centers.append(target['centers'])
        labels.append(target['labels'])
        radar_counts.append(target['radar_counts'])
        valid.append(target['valid'])
        disp_targets.append(target['disp_targets'])
        disp_valid.append(target['disp_valid'])
        sample_ids.append(torch.full((n,), i, dtype=torch.long,
                                     device=device))
    if not centers:
        return dict(
            centers=torch.zeros((0, 2), device=device),
            labels=torch.zeros((0,), device=device),
            radar_counts=torch.zeros((0,), dtype=torch.long, device=device),
            valid=torch.zeros((0,), dtype=torch.bool, device=device),
            disp_targets=torch.zeros((0, 2), device=device),
            disp_valid=torch.zeros((0,), dtype=torch.bool, device=device),
            sample_ids=torch.zeros((0,), dtype=torch.long, device=device),
            point_cloud_range=point_cloud_range,
            num_candidates=(sum(num_candidates) if num_candidates else
                            torch.zeros((), device=device)),
            num_radar_zero=(sum(num_radar_zero)
                            if num_radar_zero and radar_zero_only else
                            torch.tensor(-1.0 if not radar_zero_only else 0.0,
                                         device=device)),
            num_neg_filtered=(sum(num_neg_filtered).float()
                              if num_neg_filtered else
                              torch.zeros((), device=device)),
        )
    return dict(
        centers=torch.cat(centers, dim=0),
        labels=torch.cat(labels, dim=0),
        radar_counts=torch.cat(radar_counts, dim=0),
        valid=torch.cat(valid, dim=0),
        disp_targets=torch.cat(disp_targets, dim=0),
        disp_valid=torch.cat(disp_valid, dim=0),
        sample_ids=torch.cat(sample_ids, dim=0),
        point_cloud_range=point_cloud_range,
        num_candidates=sum(num_candidates),
        num_radar_zero=(sum(num_radar_zero).float() if radar_zero_only else
                        torch.tensor(-1.0, device=device)),
        num_neg_filtered=sum(num_neg_filtered).float(),
    )


def sample_object_states(h, z, target, point_cloud_range,
                         context_radius=1):
    centers = target['centers']
    sample_ids = target['sample_ids']
    if centers.numel() == 0:
        return h.new_zeros((0, h.shape[1] + z.shape[1])), \
            target['valid']
    if context_radius > 1:
        kernel = 2 * context_radius + 1
        h = F.avg_pool2d(h, kernel, stride=1, padding=context_radius)
        z = F.avg_pool2d(z, kernel, stride=1, padding=context_radius)
    x_min, y_min, _, x_max, y_max, _ = point_cloud_range
    grid_x = (centers[:, 1] - y_min) / (y_max - y_min) * 2 - 1
    grid_y = (centers[:, 0] - x_min) / (x_max - x_min) * 2 - 1
    grid = torch.stack((grid_x, grid_y), dim=-1).clamp(-1, 1)
    h_rows, z_rows = [], []
    for b in range(h.shape[0]):
        idx = torch.nonzero(sample_ids == b, as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        sample_grid = grid[idx][None, :, None, :]
        h_row = F.grid_sample(h[b:b + 1], sample_grid,
                              align_corners=False)
        z_row = F.grid_sample(z[b:b + 1], sample_grid,
                              align_corners=False)
        h_rows.append(h_row[0].squeeze(-1).transpose(0, 1))
        z_rows.append(z_row[0].squeeze(-1).transpose(0, 1))
    if not h_rows:
        return h.new_zeros((0, h.shape[1] + z.shape[1])), \
            target['valid']
    return torch.cat((torch.cat(h_rows, dim=0),
                      torch.cat(z_rows, dim=0)), dim=1), target['valid']


class FutureWriteHead(nn.Module):
    def __init__(self, in_channels, hidden_dim=128, with_disp=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        # v2c: 2-dim displacement regression sharing the trunk (hidden 128).
        # Only created when disp_regression is enabled, so non-v2c configs
        # keep the exact v1 parameter set and checkpoint compatibility.
        self.with_disp = bool(with_disp)
        self.disp_out = None
        if self.with_disp:
            self.disp_out = nn.Linear(hidden_dim, 2)
        self.reset_parameters()

    def reset_parameters(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261127)
            for module in self.net:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)
            if self.disp_out is not None:
                # Initialized after the v1 trunk sequence inside the same
                # forked RNG, so the v1 parameter init is bit-unchanged.
                nn.init.xavier_uniform_(self.disp_out.weight)
                nn.init.zeros_(self.disp_out.bias)

    def forward(self, state_rows):
        return self.net(state_rows).squeeze(-1)

    def forward_with_disp(self, state_rows):
        """Return (existence logits, 2-dim displacement prediction)."""
        hidden = self.net[:3](state_rows)
        logits = self.net[3](hidden).squeeze(-1)
        disp = self.disp_out(hidden)
        return logits, disp


def future_write_loss(logits, labels, valid, loss_weight=0.1):
    if logits.numel() == 0:
        zero = logits.sum() * 0.0
        return zero, dict(
            stat_future_write_loss=zero.detach(),
            stat_future_write_pos=zero.detach(),
            stat_future_write_neg=zero.detach(),
            stat_future_write_valid=zero.detach(),
            stat_future_write_pos_weight=zero.detach(),
            stat_future_write_logit_std=zero.detach(),
        )
    logits = logits[valid]
    labels = labels[valid]
    pos = labels > 0.5
    neg = ~pos
    n_pos = pos.sum()
    n_neg = neg.sum()
    has_both = (n_pos > 0) & (n_neg > 0)
    pos_weight = (n_neg.float() / n_pos.float().clamp_min(1)).clamp(0.1, 10.0)
    raw = F.binary_cross_entropy_with_logits(
        logits, labels, pos_weight=pos_weight, reduction='none')
    balanced_loss = loss_weight * raw.mean()
    zero = logits.sum() * 0.0
    loss = torch.where(has_both, balanced_loss, zero)
    logit_std = (logits.std().detach() if logits.numel() > 1
                 else zero.detach())
    return loss, dict(
        stat_future_write_loss=loss.detach(),
        stat_future_write_pos=n_pos.float().detach(),
        stat_future_write_neg=n_neg.float().detach(),
        stat_future_write_valid=logits.new_tensor(float(logits.numel())),
        stat_future_write_pos_weight=torch.where(
            has_both, pos_weight, zero).detach(),
        stat_future_write_logit_std=logit_std,
    )


def future_disp_loss(disp_pred, disp_targets, disp_valid, loss_weight=0.1):
    """v2c: SmoothL1 displacement regression on positive matched pairs.

    ``disp_pred``/``disp_targets`` are (K, 2), ``disp_valid`` (K,) bool.
    Entries without a valid target (negatives, or samples with < 2 matched
    pairs) contribute nothing. The returned loss is already scaled by
    ``loss_weight``; all stats are float tensors (fused-parse safe).
    """
    if loss_weight < 0:
        raise ValueError('future-write disp loss_weight must be >= 0')
    disp_pred = disp_pred.reshape(-1, 2).float()
    disp_targets = disp_targets.reshape(-1, 2).float()
    disp_valid = disp_valid.reshape(-1).bool()
    if not (disp_pred.shape[0] == disp_targets.shape[0]
            == disp_valid.shape[0]):
        raise ValueError('future-write disp loss length mismatch')
    zero = disp_pred.sum() * 0.0
    n_valid = int(disp_valid.sum().item())
    if n_valid == 0:
        return zero, dict(
            stat_future_write_disp=zero.detach(),
            stat_future_write_disp_count=zero.detach(),
        )
    loss = loss_weight * F.smooth_l1_loss(
        disp_pred[disp_valid], disp_targets[disp_valid], reduction='mean')
    return loss, dict(
        stat_future_write_disp=loss.detach(),
        stat_future_write_disp_count=disp_pred.new_tensor(
            float(n_valid)),
    )
