"""n3-v3-fix future-write: bilateral edges + v1 existence labels + v2a denoise.

Composition (docs/n3v3_prereg_20261204.md section 2, frozen):
- Bilateral structure inherited from n3 unchanged: N=2 keeps the single
  'recent' edge (weight 1); N=3 reopens TWO edges, old t-2->t-1 (weight 1) and
  recent t-1->t (weight 2), combined with n3's normalized-weight rule.
- Label package replaced by the v1 existence semantics (the objective whose
  head reached AUC 0.854): candidates are ALL valid source GT (label != -1),
  greedy same-class one-to-one matching within ``match_dist`` (2 m), label =
  persisted; class-balanced BCE (pos_weight, clamped 0.1..10).
- v2a negative denoise: negatives whose source GT is occluded >= 2 OR
  truncated >= 0.8 OR within ``boundary_margin`` (3 m) of a BEV boundary are
  dropped entirely; raw/filtered counts are returned as float stats.
- The n3 median-split residual labels and the v2c displacement regression are
  DELETED: no median split, no disp targets, no disp head, no disp loss.

Loss contract (prereg section 3): each edge builds its target independently
(no shared matching); joint loss = normalized w1*L_old + w2*L_recent with
w1:w2 = 1:2; an edge without both classes contributes zero and logs counts;
every stat key is a float tensor (fused-parse safe).
"""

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
    """v1 existence target for one frame pair, with the v2a denoise.

    - ``prev_occluded``/``prev_truncated``: per-source-GT KITTI flags aligned
      with ``prev_boxes`` rows (BEFORE the ``valid_label`` filter). Purely
      plumbing; they are only consumed when ``neg_filter`` is True.
    - ``neg_filter`` (v2a): negatives (label==0) whose source object is
      occluded>=2 OR truncated>=0.8 OR near a BEV boundary of
      ``point_cloud_range`` (within ``boundary_margin``) are dropped
      entirely (not down-weighted).
    - ``num_neg_raw`` counts negatives AFTER the range/radar keep but BEFORE
      the denoise drop, so ``num_neg_raw == kept_neg + num_neg_filtered``.
    - No displacement fields: the v2c regression paths are removed in n3-v3.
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
        point_cloud_range=point_cloud_range,
        num_candidates=torch.zeros((), device=device),
        num_radar_zero=torch.zeros((), device=device),
        num_neg_raw=torch.zeros((), device=device),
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

    # Negatives surviving the keep rule BEFORE the denoise drop.
    num_neg_raw = (~matched[keep]).sum().float().to(device)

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
        point_cloud_range=point_cloud_range,
        num_candidates=prev.new_tensor(float(prev.shape[0])).to(device),
        num_radar_zero=((radar_counts == 0).sum().float().to(device)
                        if radar_zero_only else torch.tensor(
                            -1.0, device=device)),
        num_neg_raw=num_neg_raw,
        num_neg_filtered=num_neg_filtered,
    )


def build_batch_future_write_target(prev_boxes, prev_labels, cur_boxes,
                                    cur_labels, cur_points, sample_valid,
                                    point_cloud_range, device, **kwargs):
    centers, labels, radar_counts, valid, sample_ids = [], [], [], [], []
    num_candidates, num_radar_zero = [], []
    num_neg_raw, num_neg_filtered = [], []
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
        num_neg_raw.append(target['num_neg_raw'])
        num_neg_filtered.append(target['num_neg_filtered'])
        if n == 0:
            continue
        centers.append(target['centers'])
        labels.append(target['labels'])
        radar_counts.append(target['radar_counts'])
        valid.append(target['valid'])
        sample_ids.append(torch.full((n,), i, dtype=torch.long,
                                     device=device))
    if not centers:
        return dict(
            centers=torch.zeros((0, 2), device=device),
            labels=torch.zeros((0,), device=device),
            radar_counts=torch.zeros((0,), dtype=torch.long, device=device),
            valid=torch.zeros((0,), dtype=torch.bool, device=device),
            sample_ids=torch.zeros((0,), dtype=torch.long, device=device),
            point_cloud_range=point_cloud_range,
            num_candidates=(sum(num_candidates) if num_candidates else
                            torch.zeros((), device=device)),
            num_radar_zero=(sum(num_radar_zero)
                            if num_radar_zero and radar_zero_only else
                            torch.tensor(-1.0 if not radar_zero_only else 0.0,
                                         device=device)),
            num_neg_raw=(sum(num_neg_raw) if num_neg_raw else
                         torch.zeros((), device=device)),
            num_neg_filtered=(sum(num_neg_filtered)
                              if num_neg_filtered else
                              torch.zeros((), device=device)),
        )
    return dict(
        centers=torch.cat(centers, dim=0),
        labels=torch.cat(labels, dim=0),
        radar_counts=torch.cat(radar_counts, dim=0),
        valid=torch.cat(valid, dim=0),
        sample_ids=torch.cat(sample_ids, dim=0),
        point_cloud_range=point_cloud_range,
        num_candidates=sum(num_candidates),
        num_radar_zero=(sum(num_radar_zero).float() if radar_zero_only else
                        torch.tensor(-1.0, device=device)),
        num_neg_raw=sum(num_neg_raw),
        num_neg_filtered=sum(num_neg_filtered),
    )


def build_consecutive_future_write_edges(
        frame_boxes, frame_labels, frame_valid, frame_points,
        point_cloud_range, device, match_dist=2.0, radar_zero_only=True,
        z_tolerance=0.3, neg_filter=False, boundary_margin=3.0,
        frame_occluded=None, frame_truncated=None):
    """Build the N=2 single edge or N=3 old/recent double-edge targets.

    Frames are ordered old -> new.  N=3 uses t-2->t-1 (weight 1) and
    t-1->t (weight 2); the two-frame form preserves the single-edge
    objective with weight 1 after normalization.  Each edge carries an
    INDEPENDENT v1 existence target (no shared matching across edges).
    """
    num_frames = len(frame_boxes)
    if not (len(frame_labels) == len(frame_valid) == num_frames):
        raise ValueError('future-write frame lists must have equal length')
    if num_frames == 2:
        specs = (('recent', 0, 1, 1.0),)
    elif num_frames == 3:
        specs = (('old', 0, 1, 1.0), ('recent', 1, 2, 2.0))
    else:
        raise ValueError(
            'future-write supports N=2 single-edge or N=3 double-edge, '
            f'got N={num_frames}')

    edges = []
    for name, source_index, target_index, weight in specs:
        source_valid = torch.as_tensor(
            _tensor(frame_valid[source_index])).detach().bool()
        target_valid = torch.as_tensor(
            _tensor(frame_valid[target_index])).detach().bool()
        edge_valid = source_valid & target_valid
        kwargs = dict(
            match_dist=match_dist, radar_zero_only=radar_zero_only,
            z_tolerance=z_tolerance, neg_filter=neg_filter,
            boundary_margin=boundary_margin)
        if neg_filter:
            if frame_occluded is None or frame_truncated is None:
                raise RuntimeError(
                    'future_write neg_filter requires gt_occluded and '
                    'gt_truncated from the dataset pipeline')
            kwargs.update(
                prev_occluded=frame_occluded[source_index],
                prev_truncated=frame_truncated[source_index])
        target = build_batch_future_write_target(
            frame_boxes[source_index], frame_labels[source_index],
            frame_boxes[target_index], frame_labels[target_index],
            frame_points[target_index], edge_valid, point_cloud_range,
            device=device, **kwargs)
        target = dict(target)
        target['edge_name'] = name
        target['edge_weight'] = float(weight)
        target['source_index'] = int(source_index)
        target['target_index'] = int(target_index)
        edges.append(dict(
            name=name,
            source_index=source_index,
            target_index=target_index,
            weight=weight,
            source_valid=source_valid,
            target_valid=target_valid,
            valid=edge_valid,
            target=target))
    return edges


def _tensor(value):
    if value is None:
        return None
    if hasattr(value, 'tensor'):
        return value.tensor
    data = getattr(value, 'data', None)
    if torch.is_tensor(data):
        return data
    return value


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
    def __init__(self, in_channels, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self):
        # fork_rng keeps this opt-in head from shifting shared-model init.
        # Seed inherited from the n3 bilateral arm (structure side).
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261130)
            for module in self.net:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, state_rows):
        return self.net(state_rows).squeeze(-1)


def future_write_loss(logits, labels, valid, loss_weight=0.1):
    """Class-balanced BCE for one edge; single-class/empty edges are zero.

    Diagnostic keys intentionally use 'bce' (NOT 'loss'): mmdet's
    _parse_losses_fused sums every key containing 'loss', so only the joint
    'loss_rssm_future_write' key may carry that substring.
    """
    if logits.numel() == 0:
        zero = logits.sum() * 0.0
        return zero, dict(
            bce=zero.detach(),
            pos=zero.detach(),
            neg=zero.detach(),
            valid=zero.detach(),
            available=zero.detach(),
            pos_weight=zero.detach(),
            logit_std=zero.detach(),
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
        bce=loss.detach(),
        pos=n_pos.float().detach(),
        neg=n_neg.float().detach(),
        valid=logits.new_tensor(float(logits.numel())),
        available=torch.where(has_both, zero + 1.0, zero).detach(),
        pos_weight=torch.where(has_both, pos_weight, zero).detach(),
        logit_std=logit_std,
    )


def combine_future_write_edges(edge_losses, edge_weights, available=None):
    """Normalize available edge weights and combine their losses (n3 rule)."""
    if len(edge_losses) != len(edge_weights):
        raise ValueError('future-write edge loss/weight length mismatch')
    if available is None:
        available = [loss is not None for loss in edge_losses]
    if len(available) != len(edge_losses):
        raise ValueError('future-write edge availability length mismatch')
    active = [
        (loss, float(weight))
        for loss, weight, is_available in zip(
            edge_losses, edge_weights, available)
        if is_available and loss is not None and float(weight) > 0
    ]
    if not active:
        return None
    denom = sum(weight for _, weight in active)
    return sum(loss * (weight / denom) for loss, weight in active)
