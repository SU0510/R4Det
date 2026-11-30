"""GT-only utilities for the opt-in RSSM future-write objective.

The future-write branch scores, for each source-frame GT object, how far it
moved relative to its own clip's dominant flow.  It never consumes
target-frame observations: target GT is used only to build the binary
relative-motion label.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _tensor(value):
    if value is None:
        return None
    if hasattr(value, 'tensor'):
        return value.tensor
    data = getattr(value, 'data', None)
    if torch.is_tensor(data):
        return data
    return value


def _box_array(value, name):
    value = _tensor(value)
    if value is None:
        return None
    value = torch.as_tensor(value).detach().float()
    if value.numel() == 0:
        return value.reshape(0, 7)
    if value.dim() != 2 or value.shape[1] < 2:
        raise ValueError(
            f'{name} must be [N, >=2], got {tuple(value.shape)}')
    return value


def _label_array(value, name, count):
    value = _tensor(value)
    if value is None:
        value = torch.empty(0, dtype=torch.long)
    value = torch.as_tensor(value).detach().long().reshape(-1)
    if value.numel() != count:
        raise ValueError(
            f'{name} length {value.numel()} does not match boxes {count}')
    return value


def _median_split_labels(residual):
    """Split residuals into exactly balanced upper/lower halves.

    The highest ``ceil(n/2)`` residuals get label 1 and the rest label 0 using
    a stable argsort, so the result is deterministic and always has both
    classes when ``n >= 2``.  Degenerate residuals (all equal) carry no
    relative-motion signal and are returned all-zero so the consumer drops the
    edge instead of training on noise.
    """
    residual = residual.reshape(-1)
    labels = residual.new_zeros(residual.numel())
    if residual.numel() < 2:
        return labels
    if float(residual.max() - residual.min()) <= 1e-6:
        return labels
    order = torch.argsort(residual, stable=True)
    n_neg = residual.numel() // 2
    labels[order[n_neg:]] = 1.0
    return labels


@torch.no_grad()
def build_batch_future_write_target(
        source_boxes, source_labels, target_boxes, target_labels,
        sample_valid, point_cloud_range, device, match_dist=2.0,
        min_pairs_per_sample=2):
    """Build class-balanced relative-motion labels at source centres.

    Each valid sample greedily matches source GT to same-class target GT by
    nearest LiDAR BEV centre within ``match_dist`` (one-to-one).  Matched pairs
    get the displacement ``target_centre - source_centre``; the per-sample
    median displacement vector is treated as the dominant ego/scene flow and is
    subtracted.  The scalar residual ``||disp - flow||`` measures how far the
    object moved relative to its own clip.  Residuals are pooled across the
    batch and split at their median, so a usable edge is ~50/50.

    Why: the former "persisted within ``match_dist``" label was ~96% positive
    on TJ4D (near-static ego flow + 2 m gate), so most per-GPU batches held
    only positives, the class-balanced BCE was skipped, and the loss was
    exactly zero on 6/8 GPU smoke iterations.  A median split of the
    ego-removed residual keeps both classes present on ordinary batches
    without opening BCE on all-positive data.  Matching remains centre-distance
    only (no size/yaw/velocity/identity), so it is a relative-motion proxy, not
    a verified track association.

    Samples with fewer than ``min_pairs_per_sample`` matched pairs cannot
    estimate a flow and are skipped; missing/invalid frames are never treated
    as negatives.
    """
    if match_dist <= 0:
        raise ValueError('future-write match_dist must be positive')
    if min_pairs_per_sample < 2:
        raise ValueError(
            'future-write min_pairs_per_sample must be >= 2')
    sample_valid = _tensor(sample_valid)
    sample_valid = torch.as_tensor(sample_valid).detach().reshape(-1).bool()
    if sample_valid.numel() != len(source_boxes):
        raise ValueError(
            'sample_valid length does not match source batch size')

    centers, residuals, sample_ids = [], [], []
    x0, y0, _, x1, y1, _ = point_cloud_range
    for batch_id, (src_boxes, src_labels, dst_boxes, dst_labels) in enumerate(
            zip(source_boxes, source_labels, target_boxes, target_labels)):
        if not bool(sample_valid[batch_id]):
            continue
        src = _box_array(src_boxes, 'source_boxes')
        if src is None or src.numel() == 0:
            continue
        src_labels = _label_array(src_labels, 'source_labels', src.shape[0])
        src = src.to(device=device)
        src_labels = src_labels.to(device=device)

        valid_src = src_labels >= 0
        valid_src &= (src[:, 0] >= x0) & (src[:, 0] <= x1)
        valid_src &= (src[:, 1] >= y0) & (src[:, 1] <= y1)
        src, src_labels = src[valid_src], src_labels[valid_src]
        if src.numel() == 0:
            continue

        dst = _box_array(dst_boxes, 'target_boxes')
        if dst is None or dst.numel() == 0:
            continue
        dst_labels = _label_array(dst_labels, 'target_labels', dst.shape[0])
        dst = dst.to(device=device)
        dst_labels = dst_labels.to(device=device)
        keep_dst = dst_labels >= 0
        dst, dst_labels = dst[keep_dst], dst_labels[keep_dst]
        if dst.numel() == 0:
            continue

        distance = torch.cdist(src[:, :2], dst[:, :2])
        candidates = torch.nonzero(
            (distance <= match_dist)
            & (src_labels[:, None] == dst_labels[None, :]),
            as_tuple=False)
        if candidates.numel() == 0:
            continue
        # Deterministic greedy one-to-one matching: nearest first, then
        # source/target index as stable tie breakers.
        pairs = candidates.detach().cpu().tolist()
        distance_cpu = distance.detach().cpu()
        pairs.sort(key=lambda pair: (
            float(distance_cpu[pair[0], pair[1]]), pair[0], pair[1]))
        used_src, used_dst = set(), set()
        matched = []
        for i, j in pairs:
            if i in used_src or j in used_dst:
                continue
            used_src.add(i)
            used_dst.add(j)
            matched.append((i, j))
        if len(matched) < min_pairs_per_sample:
            continue

        src_index = torch.tensor(
            [pair[0] for pair in matched], dtype=torch.long, device=device)
        dst_index = torch.tensor(
            [pair[1] for pair in matched], dtype=torch.long, device=device)
        disp = dst[dst_index, :2] - src[src_index, :2]
        flow = torch.median(disp, dim=0).values
        residual = (disp - flow).norm(dim=1)

        centers.append(src[src_index, :2])
        residuals.append(residual)
        sample_ids.append(torch.full(
            (len(matched),), batch_id, dtype=torch.long, device=device))

    if not centers:
        return dict(
            centers=torch.zeros((0, 2), device=device),
            labels=torch.zeros((0,), device=device),
            valid=torch.zeros((0,), dtype=torch.bool, device=device),
            sample_ids=torch.zeros(
                (0,), dtype=torch.long, device=device),
            residual=torch.zeros((0,), device=device),
            point_cloud_range=point_cloud_range)

    centers = torch.cat(centers)
    residual = torch.cat(residuals)
    sample_ids = torch.cat(sample_ids)
    labels = _median_split_labels(residual)
    return dict(
        centers=centers,
        labels=labels,
        valid=torch.ones(
            labels.numel(), dtype=torch.bool, device=device),
        sample_ids=sample_ids,
        residual=residual,
        point_cloud_range=point_cloud_range)


def build_consecutive_future_write_edges(
        frame_boxes, frame_labels, frame_valid, point_cloud_range, device,
        match_dist=2.0):
    """Build the N=2 single edge or N=3 old/recent double-edge targets.

    Frames are ordered old -> new.  N=3 uses t-2->t-1 (weight 1) and
    t-1->t (weight 2).  The two-frame form preserves the earlier single-edge
    objective and uses weight 1 after normalization.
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
        target = build_batch_future_write_target(
            frame_boxes[source_index], frame_labels[source_index],
            frame_boxes[target_index], frame_labels[target_index],
            edge_valid, point_cloud_range, device, match_dist=match_dist)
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


def sample_object_states(h, z, target, point_cloud_range,
                         context_radius=1):
    """Sample RSSM state rows at source GT centres."""
    centers = target['centers']
    sample_ids = target['sample_ids']
    if centers.numel() == 0:
        return (h.new_zeros((0, h.shape[1] + z.shape[1])),
                target.get('valid', h.new_zeros((0,), dtype=torch.bool)))
    if context_radius > 0:
        kernel = context_radius * 2 + 1
        h = F.avg_pool2d(h, kernel, stride=1, padding=context_radius)
        z = F.avg_pool2d(z, kernel, stride=1, padding=context_radius)
    x0, y0, _, x1, y1, _ = point_cloud_range
    gx = (centers[:, 1] - y0) / (y1 - y0) * 2 - 1
    gy = (centers[:, 0] - x0) / (x1 - x0) * 2 - 1
    grid = torch.stack((gx, gy), dim=-1).clamp(-1, 1)
    rows, row_valid = [], []
    target_valid = target.get('valid')
    for batch_id in range(h.shape[0]):
        ix = torch.nonzero(sample_ids == batch_id,
                           as_tuple=False).flatten()
        if ix.numel():
            g = grid[ix][None, :, None, :]
            hs = F.grid_sample(h[batch_id:batch_id + 1], g,
                               align_corners=False)[0, :, :, 0].T
            zs = F.grid_sample(z[batch_id:batch_id + 1], g,
                               align_corners=False)[0, :, :, 0].T
            rows.append(torch.cat((hs, zs), dim=1))
            row_valid.append(
                target_valid[ix] if target_valid is not None
                else torch.ones(len(ix), dtype=torch.bool, device=h.device))
    if not rows:
        return (h.new_zeros((0, h.shape[1] + z.shape[1])),
                target.get('valid', h.new_zeros((0,), dtype=torch.bool)))
    return torch.cat(rows), torch.cat(row_valid)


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
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261130)
            for module in self.net:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, rows):
        return self.net(rows).squeeze(-1)


def future_write_loss(logits, labels, valid=None, loss_weight=0.1):
    """Class-balanced BCE for one edge; single-class/empty edges are zero."""
    if loss_weight < 0:
        raise ValueError('future-write loss_weight must be non-negative')
    logits = logits.reshape(-1)
    labels = labels.reshape(-1)
    if logits.numel() != labels.numel():
        raise ValueError('future-write logits/labels length mismatch')
    if valid is None:
        valid = torch.ones_like(labels, dtype=torch.bool)
    else:
        valid = valid.reshape(-1).bool()
        if valid.numel() != logits.numel():
            raise ValueError('future-write valid/logits length mismatch')
    logits, labels = logits[valid], labels[valid]

    zero = logits.sum() * 0.0
    pos, neg = labels > 0.5, labels <= 0.5
    n_pos, n_neg = pos.sum(), neg.sum()
    available = (n_pos > 0) & (n_neg > 0)
    if not bool(available):
        return zero, dict(
            loss=zero.detach(), pos=n_pos.float().detach(),
            neg=n_neg.float().detach(),
            valid=logits.new_tensor(float(logits.numel())),
            available=zero.detach(),
            logit_std=zero.detach())

    raw = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    loss = loss_weight * 0.5 * (raw[pos].mean() + raw[neg].mean())
    logit_std = logits.std().detach() if logits.numel() > 1 else zero.detach()
    return loss, dict(
        loss=loss.detach(), pos=n_pos.float().detach(),
        neg=n_neg.float().detach(),
        valid=logits.new_tensor(float(logits.numel())),
        available=loss.new_tensor(1.0), logit_std=logit_std)


def combine_future_write_edges(edge_losses, edge_weights, available=None):
    """Normalize available edge weights and combine their losses."""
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
