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

fwv1-h2 additions (docs/fw_h2_prereg_20261206.md section 2, frozen):
- ``build_same_target_future_write_edges``: BOTH edges point at the SAME
  target frame t.  E1 = t-1 GT -> t (weight ``e1_weight`` = 2.0, the fwv1
  recent edge kept verbatim); E2 = t-2 GT -> t (weight ``e2_weight`` = 1.0,
  the h=2 horizon edge, 2-frame matching interval).  This is NOT the n3
  consecutive bilateral (t-2->t-1 + t-1->t): only the label side changes,
  the reopen/denoise/stat machinery is shared.
- E2-only per-class negative balancing: within an E2 batch, negatives are
  reweighted so every GT class contributes an EQUAL share of the negative
  mass (h2 negatives are ~67% Car, section 277 census).  Implemented as
  per-element weights in ``future_write_loss`` (deterministic, no
  subsampling, no RNG); per-class kept-negative counts are logged for the
  online E2/E1 supply-ratio reading.

Loss contract (prereg section 3): each edge builds its target independently
(no shared matching); joint loss = normalized w1*L_E1 + w2*L_E2 with
w1:w2 = 2:1 (h1 >= h2, section 277); an edge without both classes
contributes zero and logs counts; every stat key is a float tensor
(fused-parse safe).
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
    - ``labels_cls``: source-GT class id per kept row (aligned with
      ``labels``/``centers``); consumed by the E2 per-class negative
      balancing and the per-class supply counters.
    - ``neg_cls_counts``: dict {class_id -> float count} of KEPT negatives
      (post-denoise) per class; the per-class supply reading for G5/G6.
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
        labels_cls=torch.zeros((0,), dtype=torch.long, device=device),
        radar_counts=torch.zeros((0,), dtype=torch.long, device=device),
        valid=torch.zeros((0,), dtype=torch.bool, device=device),
        point_cloud_range=point_cloud_range,
        num_candidates=torch.zeros((), device=device),
        num_radar_zero=torch.zeros((), device=device),
        num_neg_raw=torch.zeros((), device=device),
        num_neg_filtered=torch.zeros((), device=device),
        neg_cls_counts={},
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
    labels_cls = prev_labels[keep].to(device=device, dtype=torch.long)
    # Per-class counts of KEPT negatives (post-denoise): the supply reading
    # behind the E2/E1 ratio and the per-class balancing input.
    kept_neg_cls = labels_cls[labels <= 0.5]
    neg_cls_counts = {}
    if kept_neg_cls.numel() > 0:
        for cls_id in kept_neg_cls.unique().tolist():
            neg_cls_counts[int(cls_id)] = (
                (kept_neg_cls == int(cls_id)).sum().float())
    return dict(
        centers=centers[keep].to(device),
        labels=labels,
        labels_cls=labels_cls,
        radar_counts=radar_counts[keep].to(device),
        valid=keep[keep].to(device),
        point_cloud_range=point_cloud_range,
        num_candidates=prev.new_tensor(float(prev.shape[0])).to(device),
        num_radar_zero=((radar_counts == 0).sum().float().to(device)
                        if radar_zero_only else torch.tensor(
                            -1.0, device=device)),
        num_neg_raw=num_neg_raw,
        num_neg_filtered=num_neg_filtered,
        neg_cls_counts=neg_cls_counts,
    )


def build_batch_future_write_target(prev_boxes, prev_labels, cur_boxes,
                                    cur_labels, cur_points, sample_valid,
                                    point_cloud_range, device, **kwargs):
    centers, labels, labels_cls, radar_counts, valid, sample_ids = \
        [], [], [], [], [], []
    num_candidates, num_radar_zero = [], []
    num_neg_raw, num_neg_filtered = [], []
    neg_cls_counts = {}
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
        for cls_id, count in target['neg_cls_counts'].items():
            neg_cls_counts[cls_id] = (
                neg_cls_counts.get(cls_id, 0.0) + count)
        if n == 0:
            continue
        centers.append(target['centers'])
        labels.append(target['labels'])
        labels_cls.append(target['labels_cls'])
        radar_counts.append(target['radar_counts'])
        valid.append(target['valid'])
        sample_ids.append(torch.full((n,), i, dtype=torch.long,
                                     device=device))
    if not centers:
        return dict(
            centers=torch.zeros((0, 2), device=device),
            labels=torch.zeros((0,), device=device),
            labels_cls=torch.zeros((0,), dtype=torch.long, device=device),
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
            neg_cls_counts=neg_cls_counts,
        )
    return dict(
        centers=torch.cat(centers, dim=0),
        labels=torch.cat(labels, dim=0),
        labels_cls=torch.cat(labels_cls, dim=0),
        radar_counts=torch.cat(radar_counts, dim=0),
        valid=torch.cat(valid, dim=0),
        sample_ids=torch.cat(sample_ids, dim=0),
        point_cloud_range=point_cloud_range,
        num_candidates=sum(num_candidates),
        num_radar_zero=(sum(num_radar_zero).float() if radar_zero_only else
                        torch.tensor(-1.0, device=device)),
        num_neg_raw=sum(num_neg_raw),
        num_neg_filtered=sum(num_neg_filtered),
        neg_cls_counts=neg_cls_counts,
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
    return _build_future_write_edges(
        specs, frame_boxes, frame_labels, frame_valid, frame_points,
        point_cloud_range, device, match_dist=match_dist,
        radar_zero_only=radar_zero_only, z_tolerance=z_tolerance,
        neg_filter=neg_filter, boundary_margin=boundary_margin,
        frame_occluded=frame_occluded, frame_truncated=frame_truncated)


def _build_future_write_edges(specs, frame_boxes, frame_labels, frame_valid,
                              frame_points, point_cloud_range, device,
                              match_dist, radar_zero_only, z_tolerance,
                              neg_filter, boundary_margin,
                              frame_occluded, frame_truncated):
    """Shared edge assembly for the consecutive and same-target layouts.

    Every edge builds its target INDEPENDENTLY (candidates, matching,
    denoise and per-class counts are never shared across edges).
    """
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


def build_same_target_future_write_edges(
        frame_boxes, frame_labels, frame_valid, frame_points,
        point_cloud_range, device, match_dist=2.0, radar_zero_only=True,
        z_tolerance=0.3, neg_filter=False, boundary_margin=3.0,
        frame_occluded=None, frame_truncated=None,
        e1_weight=2.0, e2_weight=1.0):
    """fwv1-h2 layout: BOTH edges point at the SAME target frame t (N-1).

    - E1 = t-1 GT -> t with weight ``e1_weight`` (default 2.0): the fwv1
      h=1 existence edge, kept verbatim (v1 semantics + v2a denoise).
    - E2 = t-2 GT -> t with weight ``e2_weight`` (default 1.0): the NEW
      h=2 horizon edge -- the matching interval is 2 frames, so a
      persisted pair must still lie within ``match_dist`` (2 m) at t.
      E2 needs 3 valid-frame history; at clip boundaries E2 alone is
      unusable (per-sample edge_valid = valid[t-2] & valid[t]) while E1
      stays available -- the per-edge valid counters track this.

    N=2 clips keep the single E1 edge (no h=2 source exists).  The joint
    rule normalizes over AVAILABLE edges: w1:w2 = 2:1 when both fire,
    full weight when only one does.
    """
    num_frames = len(frame_boxes)
    if not (len(frame_labels) == len(frame_valid) == num_frames):
        raise ValueError('future-write frame lists must have equal length')
    # fw v2 component A: e2_weight may be exactly 0 (curriculum ramp start --
    # the edge is still built for stats/availability but combine_future_
    # write_edges drops zero-weight edges from the joint); e1 must stay > 0.
    if float(e1_weight) <= 0 or float(e2_weight) < 0:
        raise ValueError(
            'future-write edge weights invalid: e1 must be > 0 and e2 '
            f'>= 0 (curriculum ramp may set e2=0), got {e1_weight}/'
            f'{e2_weight}')
    if num_frames == 2:
        specs = (('e1', 0, 1, float(e1_weight)),)
    elif num_frames == 3:
        specs = (('e1', 1, 2, float(e1_weight)),
                 ('e2', 0, 2, float(e2_weight)))
    else:
        raise ValueError(
            'future-write supports N=2 single-edge or N=3 double-edge, '
            f'got N={num_frames}')
    return _build_future_write_edges(
        specs, frame_boxes, frame_labels, frame_valid, frame_points,
        point_cloud_range, device, match_dist=match_dist,
        radar_zero_only=radar_zero_only, z_tolerance=z_tolerance,
        neg_filter=neg_filter, boundary_margin=boundary_margin,
        frame_occluded=frame_occluded, frame_truncated=frame_truncated)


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


def future_write_loss(logits, labels, valid, loss_weight=0.1,
                      class_ids=None, neg_class_balance=False,
                      class_element_weights=None):
    """Class-balanced BCE for one edge; single-class/empty edges are zero.

    Diagnostic keys intentionally use 'bce' (NOT 'loss'): mmdet's
    _parse_losses_fused sums every key containing 'loss', so only the joint
    'loss_rssm_future_write' key may carry that substring.

    ``neg_class_balance`` (fwv1-h2, E2 only): reweight NEGATIVES per GT
    class so every class present among the negatives carries an EQUAL
    share of the negative WEIGHT mass -- with K negative classes and n_c
    negatives in class c, a negative of class c gets element weight
    ``n_neg / (K * n_c)`` (positives keep weight 1; the total negative
    weight mass stays n_neg, only its class distribution is equalized;
    per-class BCE magnitude still follows each class's own difficulty,
    the same semantics as the v1 pos_weight count balancing).  This is
    deterministic (no subsampling, no RNG).  Requires ``class_ids``
    (source-GT class id per row, aligned with ``labels`` BEFORE valid
    masking).

    ``class_element_weights`` (fw v2 component B, class-gradient guard):
    explicit per-row element weights aligned with ``labels`` BEFORE valid
    masking (the caller maps each row's class id through the guard's
    per-class weight vector).  Takes precedence over neg_class_balance
    (the guard REPLACES loss-level balancing -- docs/
    fw_v2_design_20261210.md section 3 component B: balancing belongs at
    the gradient layer; the two together would double-count).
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
            neg_bal_classes=zero.detach(),
        )
    logits = logits[valid]
    labels = labels[valid]
    if class_ids is not None:
        class_ids = _tensor(class_ids)
        class_ids = torch.as_tensor(class_ids).detach() \
            .reshape(-1).to(device=logits.device, dtype=torch.long)
        if class_ids.numel() != valid.reshape(-1).numel():
            raise ValueError(
                'future_write_loss class_ids length does not match labels')
        class_ids = class_ids[valid.reshape(-1).bool()]
    pos = labels > 0.5
    neg = ~pos
    n_pos = pos.sum()
    n_neg = neg.sum()
    has_both = (n_pos > 0) & (n_neg > 0)
    pos_weight = (n_neg.float() / n_pos.float().clamp_min(1)).clamp(0.1, 10.0)
    raw = F.binary_cross_entropy_with_logits(
        logits, labels, pos_weight=pos_weight, reduction='none')
    neg_bal_classes = torch.zeros_like(n_pos.float())
    if class_element_weights is not None:
        if neg_class_balance:
            raise ValueError(
                'future_write_loss: class_element_weights replaces '
                'neg_class_balance; pass exactly one')
        cew = _tensor(class_element_weights)
        cew = torch.as_tensor(cew).reshape(-1).to(
            device=logits.device, dtype=raw.dtype)
        if cew.numel() != valid.reshape(-1).numel():
            raise ValueError(
                'future_write_loss class_element_weights length does not '
                'match labels (pre-valid-mask alignment required)')
        element_weight = cew[valid.reshape(-1).bool()]
        balanced_loss = loss_weight * (raw * element_weight).mean()
    elif neg_class_balance:
        if class_ids is None:
            raise ValueError(
                'future_write_loss neg_class_balance requires class_ids')
        # counts per class among the (valid) negatives
        neg_ids = class_ids[neg]
        if neg_ids.numel() == 0:
            element_weight = torch.ones_like(raw)
        else:
            uniq, inverse, counts = torch.unique(
                neg_ids, return_inverse=True, return_counts=True)
            k = uniq.numel()
            # total negative mass preserved: sum_c n_c * (n_neg/(K*n_c))
            # = n_neg for every class split.
            per_element = n_neg.float() / (
                float(k) * counts.float().clamp_min(1))
            element_weight = torch.ones_like(raw)
            element_weight[neg] = per_element[inverse]
            neg_bal_classes = per_element.new_tensor(float(k))
        balanced_loss = loss_weight * (raw * element_weight).mean()
    else:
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
        neg_bal_classes=neg_bal_classes.detach(),
    )


def future_write_class_partials(logits, labels, valid, loss_weight=0.1,
                                class_ids=None, neg_class_balance=False,
                                class_element_weights=None,
                                num_classes=4):
    """Exact per-class partial losses of one edge's write loss.

    L_c = loss_weight * mean(raw * elw * 1[class_ids == c]) for each class
    c present among the valid rows; sum_c L_c == future_write_loss(...) EXACTLY
    (every valid row carries a class id), so d(sum_c L_c)/d(theta) is the
    exact per-class decomposition of the write gradient.  Used by the fw v2
    class-gradient guard (me_rssm/fw_guard.py measurement) and by the
    section-299 ledger probe (tools/probe_class_grad_ledger_20261209.py).

    Returns (dict class_id -> partial-loss tensor, joint loss tensor).
    """
    raw, elw, cid, has_both = _edge_raw_and_weights(
        logits, labels, valid, class_ids, neg_class_balance,
        class_element_weights)
    joint = loss_weight * raw.mean() if has_else_zero(has_both, logits) \
        else logits.sum() * 0.0
    if cid is None or not has_both:
        return {}, joint
    partials = {}
    for c in range(num_classes):
        m = (cid == c)
        if not bool(m.any()):
            continue
        partials[c] = loss_weight * (raw * elw * m.float()).mean()
    return partials, joint


def _edge_raw_and_weights(logits, labels, valid, class_ids,
                          neg_class_balance, class_element_weights):
    """(raw_bce, element_weight, class_ids_valid, has_both) with the exact
    training formula of future_write_loss (valid-row aligned)."""
    lg = logits[valid]
    lb = labels[valid]
    cid = None
    if class_ids is not None:
        cid = _tensor(class_ids)
        cid = torch.as_tensor(cid).detach().reshape(-1).to(
            device=lg.device, dtype=torch.long)
        cid = cid[valid.reshape(-1).bool()]
    pos = lb > 0.5
    neg = ~pos
    has_both = bool((pos.sum() > 0) and (neg.sum() > 0))
    pos_weight = (neg.sum().float() / pos.sum().float().clamp_min(1)) \
        .clamp(0.1, 10.0)
    raw = F.binary_cross_entropy_with_logits(
        lg, lb, pos_weight=pos_weight, reduction='none')
    if class_element_weights is not None:
        cew = _tensor(class_element_weights)
        cew = torch.as_tensor(cew).reshape(-1).to(
            device=lg.device, dtype=raw.dtype)
        elw = cew[valid.reshape(-1).bool()]
    elif neg_class_balance and cid is not None and bool(neg.any()):
        neg_ids = cid[neg]
        uniq, inverse, counts = torch.unique(
            neg_ids, return_inverse=True, return_counts=True)
        k = uniq.numel()
        per_element = neg.sum().float() / (
            float(k) * counts.float().clamp_min(1))
        elw = torch.ones_like(raw)
        elw[neg] = per_element[inverse]
    else:
        elw = torch.ones_like(raw)
    return raw, elw, cid, has_both


def has_else_zero(has_both, logits):
    return bool(has_both)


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
