"""GT-only utilities for the opt-in RSSM future-write objective.

The future-write branch scores whether each source-frame GT object is present
in the next frame.  It never consumes target-frame observations: target GT is
used only to build the binary persistence label.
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


@torch.no_grad()
def build_batch_future_write_target(
        source_boxes, source_labels, target_boxes, target_labels,
        sample_valid, point_cloud_range, device, match_dist=2.0):
    """Build one-to-one class-matched persistence labels at source centres.

    Matching is greedy nearest-centre in the LiDAR BEV plane.  A source and
    target match only when their class labels are equal and their centre
    distance is <= ``match_dist``.  Unmatched source objects are valid
    negatives; missing/invalid frames must be excluded through
    ``sample_valid`` and are never treated as negatives.
    """
    if match_dist <= 0:
        raise ValueError('future-write match_dist must be positive')
    sample_valid = _tensor(sample_valid)
    sample_valid = torch.as_tensor(sample_valid).detach().reshape(-1).bool()
    if sample_valid.numel() != len(source_boxes):
        raise ValueError(
            'sample_valid length does not match source batch size')

    centers, labels, valid, sample_ids = [], [], [], []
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

        matched = torch.zeros(
            src.shape[0], dtype=torch.bool, device=device)
        dst = _box_array(dst_boxes, 'target_boxes')
        if dst is not None and dst.numel() > 0:
            dst_labels = _label_array(
                dst_labels, 'target_labels', dst.shape[0])
            dst = dst.to(device=device)
            dst_labels = dst_labels.to(device=device)
            keep_dst = dst_labels >= 0
            dst, dst_labels = dst[keep_dst], dst_labels[keep_dst]
            if dst.numel() > 0:
                distance = torch.cdist(src[:, :2], dst[:, :2])
                candidates = torch.nonzero(
                    (distance <= match_dist)
                    & (src_labels[:, None] == dst_labels[None, :]),
                    as_tuple=False)
                if candidates.numel():
                    # Deterministic greedy one-to-one matching: nearest first,
                    # then source/target index as stable tie breakers.
                    pairs = candidates.detach().cpu().tolist()
                    distance_cpu = distance.detach().cpu()
                    pairs.sort(key=lambda pair: (
                        float(distance_cpu[pair[0], pair[1]]), pair[0],
                        pair[1]))
                    used_src, used_dst = set(), set()
                    for i, j in pairs:
                        if i in used_src or j in used_dst:
                            continue
                        matched[i] = True
                        used_src.add(i)
                        used_dst.add(j)

        centers.append(src[:, :2])
        labels.append(matched.float())
        valid.append(torch.ones(
            src.shape[0], dtype=torch.bool, device=device))
        sample_ids.append(torch.full(
            (src.shape[0],), batch_id, dtype=torch.long, device=device))

    if not centers:
        return dict(
            centers=torch.zeros((0, 2), device=device),
            labels=torch.zeros((0,), device=device),
            valid=torch.zeros((0,), dtype=torch.bool, device=device),
            sample_ids=torch.zeros(
                (0,), dtype=torch.long, device=device),
            point_cloud_range=point_cloud_range)
    return dict(
        centers=torch.cat(centers),
        labels=torch.cat(labels),
        valid=torch.cat(valid),
        sample_ids=torch.cat(sample_ids),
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
