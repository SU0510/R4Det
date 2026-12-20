"""Explicit bottom-box queries, local evidence and bounded geometry updates.

Independent of the detector registry, so geometry/gradient contracts run on CPU.
Boxes use LiDAR bottom-centre [x,y,z,w,l,h,yaw]; only z-centre/w/l/h change.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


def box_centres(boxes):
    centres = boxes[:, :3].clone()
    centres[:, 2] = boxes[:, 2] + boxes[:, 5] * 0.5
    return centres


def update_boxes(original, code, bounds):
    """Total (not per-layer) bounded update, with explicit centre/bottom codec."""
    delta = torch.tanh(code) * code.new_tensor(bounds)
    dims = original[:, 3:6] * delta[:, 1:].exp()
    # Algebraic form preserves exact identity at zero, including bottom-z.
    bottom = original[:, 2] + delta[:, 0] * original[:, 5]
    bottom = bottom - (dims[:, 2] - original[:, 5]) * 0.5
    return torch.cat((original[:, :2], bottom[:, None], dims,
                      original[:, 6:]), dim=-1)


def update_box_dimensions(original, code, bounds):
    """Bounded w/l/h-only update with bottom-centre z, xy and yaw unchanged."""
    if code.shape != (len(original), 3):
        raise ValueError('dimension code must have shape [N, 3]')
    bound = code.new_tensor(bounds)
    delta = code.clamp(min=-bound, max=bound)
    dims = original[:, 3:6] * delta.exp()
    return torch.cat((original[:, :3], dims, original[:, 6:]), dim=-1)


def local_points(boxes, relative):
    """Relative box coordinates -> physical CCW LiDAR coordinates."""
    local = relative * boxes[:, None, 3:6]
    c, s = boxes[:, 6].cos()[:, None], boxes[:, 6].sin()[:, None]
    xy = torch.stack((c * local[..., 0] - s * local[..., 1],
                      s * local[..., 0] + c * local[..., 1]), -1)
    return torch.cat((xy, local[..., 2:3]), -1) + box_centres(boxes)[:, None]


def sample_image(feature, xyz, projection, image_hw):
    """Pixel-centre / align_corners=False sampling; mask behind/outside camera."""
    h, w = image_hw
    homogeneous = torch.cat((xyz, torch.ones_like(xyz[..., :1])), -1)
    projected = homogeneous @ projection[:3, :].T
    depth = projected[..., 2]
    uv = projected[..., :2] / depth.clamp_min(1.e-5)[..., None]
    valid = (depth > 1.e-5) & torch.isfinite(uv).all(-1)
    valid &= (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1)
    valid &= (uv[..., 1] >= 0) & (uv[..., 1] <= h - 1)
    grid = (uv + 0.5) / uv.new_tensor([w, h]) * 2 - 1
    grid = torch.nan_to_num(grid, nan=2., posinf=2., neginf=-2.)
    values = F.grid_sample(feature[None].float(), grid[None],
                           align_corners=False, padding_mode='zeros')
    values = values[0].permute(1, 2, 0)
    return values * valid[..., None], valid


def sample_bev(feature, xyz, pc_range):
    # Anchor3DHead layout: feature H indexes y, W indexes x.
    lower = xyz.new_tensor(pc_range[:2])
    span = xyz.new_tensor(pc_range[3:5]) - lower
    grid = (xyz[..., :2] - lower) / span * 2 - 1
    valid = (grid.abs() <= 1).all(-1)
    values = F.grid_sample(feature[None].float(), grid[None],
                           align_corners=False, padding_mode='zeros')
    return values[0].permute(1, 2, 0) * valid[..., None], valid


@torch.no_grad()
def overlaps(boxes, gt, three_d=True):
    """Exact rotated BEV + vertical intersection, CPU or CUDA, float32."""
    from mmcv.ops import box_iou_rotated
    if len(boxes) == 0 or len(gt) == 0:
        return boxes.new_zeros((len(boxes), len(gt)))
    a, b = boxes.float().contiguous(), gt.float().contiguous()
    # The installed mmcv CPU kernel with clockwise=True matches CCW LiDAR
    # polygons numerically; never infer the physical frame from the flag name.
    bev = box_iou_rotated(a[:, [0, 1, 3, 4, 6]].contiguous(),
                          b[:, [0, 1, 3, 4, 6]].contiguous(), clockwise=True)
    if not three_d:
        return bev
    aa, ab = a[:, 3] * a[:, 4], b[:, 3] * b[:, 4]
    intersection = bev * (aa[:, None] + ab[None]) / (1 + bev).clamp_min(1.e-6)
    height = (torch.minimum((a[:, 2] + a[:, 5])[:, None],
                            (b[:, 2] + b[:, 5])[None]) -
              torch.maximum(a[:, 2, None], b[None, :, 2])).clamp_min(0)
    intersection = intersection * height
    union = (aa * a[:, 5])[:, None] + (ab * b[:, 5])[None] - intersection
    return (intersection / union.clamp_min(1.e-6)).clamp(0, 1)


class EvidenceLayer(nn.Module):
    def __init__(self, dim, heads, code_size=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                                 nn.Linear(dim * 2, dim))
        self.delta = nn.Linear(dim, code_size)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, query, tokens, valid):
        value, _ = self.attention(query[:, None], tokens, tokens,
                                  key_padding_mask=~valid, need_weights=False)
        query = self.norm1(query + value[:, 0])
        query = self.norm2(query + self.ffn(query))
        return query, self.delta(query)


class BoxQueryReader(nn.Module):
    """Post-NMS one-to-one observer; no class/xy/yaw/score/slot competition."""
    def __init__(self, bev_channels=256, image_channels=256, dim=128,
                 num_layers=3, heads=4, image_levels=(0, 1, 2),
                 pc_range=(0., -39.68, -4., 69.12, 39.68, 2.),
                 radar_channels=5, radar_points=32, radar_xy_expand=1.5,
                 target_classes=(2, 3), use_image=True, use_radar=True,
                 bounds=(1., .7, .7, .7), assign_bev_iou=.15,
                 quality_weight=.5, geometry_mode='full'):
        super().__init__()
        if not set(target_classes).issubset({2, 3}) or len(target_classes) != 2:
            raise ValueError('v1 requires the TJ4D Car=2 / Truck=3 isolation contract')
        if dim % heads or num_layers < 1 or radar_points < 1:
            raise ValueError('invalid decoder dimensions')
        if geometry_mode not in ('full', 'dims'):
            raise ValueError('geometry_mode must be full or dims')
        code_size = 4 if geometry_mode == 'full' else 3
        if radar_channels < 3 or len(bounds) != code_size or min(bounds) <= 0:
            raise ValueError('invalid radar/code dimensions')
        self.pc_range, self.bounds = tuple(pc_range), tuple(bounds)
        self.geometry_mode, self.code_size = geometry_mode, code_size
        self.target_classes = tuple(target_classes)
        self.image_levels = tuple(image_levels)
        self.radar_channels, self.radar_points = radar_channels, radar_points
        self.radar_xy_expand = radar_xy_expand
        self.use_image, self.use_radar = use_image, use_radar
        self.assign_bev_iou, self.quality_weight = assign_bev_iou, quality_weight
        self.bev_encoder = nn.Linear(bev_channels, dim)
        self.image_encoder = nn.Linear(image_channels, dim)
        self.radar_encoder = nn.Sequential(nn.Linear(radar_channels + 1, dim),
                                           nn.GELU(), nn.Linear(dim, dim))
        self.geometry_encoder = nn.Sequential(nn.Linear(10, dim), nn.GELU(),
                                              nn.Linear(dim, dim))
        self.position_encoder = nn.Linear(3, dim)
        self.class_embedding = nn.Embedding(4, dim)
        self.level_embedding = nn.Parameter(torch.zeros(len(image_levels), dim))
        self.null_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.availability = nn.Linear(2, dim)
        self.offset = nn.Linear(dim, 27 * 3)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.layers = nn.ModuleList([EvidenceLayer(dim, heads, code_size)
                                     for _ in range(num_layers)])
        self.quality_layer = EvidenceLayer(dim, heads, code_size)
        # quality_layer.delta is deliberately absent from the optimization graph.
        del self.quality_layer.delta
        self.quality_head = nn.Linear(dim, 1)
        coords = torch.tensor([-.6, 0., .6])
        self.register_buffer('grid3d', torch.cartesian_prod(coords, coords, coords))
        self.register_buffer('gridbev', torch.cat((torch.cartesian_prod(coords, coords),
                                                  torch.zeros(9, 1)), -1))

    def _query(self, boxes, scores, labels):
        centre = box_centres(boxes)
        lower = boxes.new_tensor(self.pc_range[:3])
        span = boxes.new_tensor(self.pc_range[3:]) - lower
        geometry = torch.cat(((centre - lower) / span,
                              boxes[:, 3:6].log(), boxes[:, 6:7].sin(),
                              boxes[:, 6:7].cos(), scores[:, None],
                              torch.ones_like(scores[:, None])), -1)
        return self.geometry_encoder(geometry) + self.class_embedding(labels)

    def _tokens(self, boxes, query, observation):
        count = len(boxes)
        relative = self.grid3d[None].expand(count, -1, -1)
        relative = relative + .15 * self.offset(query).view(count, 27, 3).tanh()
        xyz = local_points(boxes, relative)
        bev_xyz = local_points(boxes, self.gridbev[None].expand(count, -1, -1))
        bev, valid = sample_bev(observation['bev'], bev_xyz, self.pc_range)
        tokens = [self.bev_encoder(bev) + self.position_encoder(self.gridbev)[None]]
        masks = [valid]
        image_count = boxes.new_zeros(count)
        if self.use_image:
            for j, level in enumerate(self.image_levels):
                image, visible = sample_image(observation['img_feats'][level], xyz,
                                               observation['lidar2img'], observation['image_hw'])
                tokens.append(self.image_encoder(image) + self.position_encoder(relative)
                              + self.level_embedding[j])
                masks.append(visible)
                image_count += visible.float().mean(-1) / len(self.image_levels)
        support = boxes.new_zeros(count)
        if self.use_radar:
            points = observation['points']
            if points.ndim != 2 or points.shape[1] != self.radar_channels:
                raise ValueError('raw radar columns do not match the frozen pipeline')
            points = points[torch.isfinite(points).all(-1)]
            if len(points):
                delta = points[None, :, :3] - box_centres(boxes)[:, None]
                c, s = boxes[:, 6].cos()[:, None], boxes[:, 6].sin()[:, None]
                local = torch.stack((c * delta[..., 0] + s * delta[..., 1],
                                     -s * delta[..., 0] + c * delta[..., 1],
                                     delta[..., 2]), -1) / boxes[:, None, 3:6]
                inside = (local[..., :2].abs() <= .5 * self.radar_xy_expand).all(-1)
                distance = local[..., :2].square().sum(-1).masked_fill(~inside, float('inf'))
                k = min(self.radar_points, len(points))
                indices = distance.topk(k, largest=False, sorted=True).indices
                good = inside.gather(1, indices)
                loc = local.gather(1, indices[..., None].expand(-1, -1, 3))
                attrs = points[indices, 3:]
                attrs = attrs.sign() * torch.log1p(attrs.abs())
                support = inside.sum(-1).float()
                density = torch.log1p(support)[:, None, None].expand(-1, k, 1)
                radar = self.radar_encoder(torch.cat((loc, attrs, density), -1))
                tokens.append(radar)
                masks.append(good)
        available = torch.stack((image_count, torch.log1p(support)), -1)
        tokens.append(self.null_token.expand(count, -1, -1) + self.availability(available)[:, None])
        masks.append(torch.ones((count, 1), dtype=torch.bool, device=boxes.device))
        return torch.cat(tokens, 1), torch.cat(masks, 1)

    def forward(self, boxes, scores, labels, observation):
        if boxes.ndim != 2 or boxes.shape[-1] != 7:
            raise ValueError('reader expects decoded 7D bottom-centre boxes')
        if len(boxes) == 0:
            zero = sum(p.sum() * 0 for p in self.parameters())
            return dict(boxes=boxes, stages=[], original_quality=scores,
                        refined_quality=scores, zero=zero)
        if not torch.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any():
            raise ValueError('invalid decoded proposal geometry')
        if not all(int(c) in self.target_classes for c in labels.unique()):
            raise ValueError('non-target class entered geometry decoder')
        query = self._query(boxes, scores, labels)
        refined, code, stages = boxes, boxes.new_zeros((len(boxes), self.code_size)), []
        for layer in self.layers:
            tokens, valid = self._tokens(refined, query, observation)
            query, step = layer(query, tokens, valid)
            code = code + step
            refined = (update_boxes(boxes, code, self.bounds)
                       if self.geometry_mode == 'full'
                       else update_box_dimensions(boxes, code, self.bounds))
            stages.append(refined)
        # Score original/refined using the SAME observer and same depth, not
        # incomparable quality heads before/after different decoder layers.
        both = torch.cat((boxes, refined.detach()), 0)
        q = self._query(both, scores.repeat(2), labels.repeat(2))
        tokens, valid = self._tokens(both, q, observation)
        value, _ = self.quality_layer.attention(q[:, None], tokens, tokens,
                                               key_padding_mask=~valid, need_weights=False)
        q = self.quality_layer.norm1(q + value[:, 0])
        q = self.quality_layer.norm2(q + self.quality_layer.ffn(q))
        quality = self.quality_head(q).squeeze(-1).sigmoid()
        return dict(boxes=refined, stages=stages, original_quality=quality[:len(boxes)],
                    refined_quality=quality[len(boxes):], zero=quality.sum() * 0)

    def loss(self, result, proposals, labels, gt_boxes, gt_labels):
        zero = result['zero']
        if len(proposals) == 0:
            return dict(loss_bq_geometry=zero, loss_bq_quality=zero)
        with torch.no_grad():
            bev = overlaps(proposals, gt_boxes, three_d=False)
            same = labels[:, None] == gt_labels[None]
            bev = bev.masked_fill(~same, -1)
            if len(gt_boxes):
                value, assigned = bev.max(-1)
                positive = value >= self.assign_bev_iou
                targets = gt_boxes[assigned]
            else:
                positive = labels.new_zeros(len(labels), dtype=torch.bool)
                targets = proposals
        geometry = zero
        if positive.any():
            target_code = ((targets[:, 3:6] / proposals[:, 3:6]).log()
                           if self.geometry_mode == 'dims' else
                           torch.cat(((box_centres(targets)[:, 2:3] -
                                       box_centres(proposals)[:, 2:3]) / proposals[:, 5:6],
                                      (targets[:, 3:6] / proposals[:, 3:6]).log()), -1))
            for stage in result['stages']:
                predicted = ((stage[:, 3:6] / proposals[:, 3:6]).log()
                             if self.geometry_mode == 'dims' else
                             torch.cat(((box_centres(stage)[:, 2:3] -
                                         box_centres(proposals)[:, 2:3]) / proposals[:, 5:6],
                                        (stage[:, 3:6] / proposals[:, 3:6]).log()), -1))
                # Equal per-class averages avoid Car count swallowing Truck.
                active = []
                for cls in self.target_classes:
                    mask = positive & (labels == cls)
                    if mask.any():
                        active.append(F.smooth_l1_loss(predicted[mask], target_code[mask]))
                geometry = geometry + sum(active) / len(active) / len(result['stages'])
        qualities = []
        for boxes, prediction in [(proposals, result['original_quality']),
                                  (result['boxes'], result['refined_quality'])]:
            with torch.no_grad():
                iou = overlaps(boxes, gt_boxes).masked_fill(~same, 0)
                quality_target = iou.max(-1).values if len(gt_boxes) else prediction.new_zeros(len(prediction))
            qualities.append(F.binary_cross_entropy(prediction.clamp(1.e-6, 1-1.e-6), quality_target))
        return dict(loss_bq_geometry=geometry,
                    loss_bq_quality=sum(qualities) * (self.quality_weight / 2))


def refine_result(reader, baseline, observation, mode='geometry', quality_margin=0.):
    """Clone original slots; never repeat NMS/topK or touch protected classes."""
    if mode not in ('identity', 'geometry', 'quality'):
        raise ValueError('unknown deployment mode')
    if mode == 'identity':
        return baseline, None
    device = observation['bev'].device
    original = baseline['boxes_3d']
    tensor = original.tensor.to(device).float()
    labels = baseline['labels_3d'].to(device)
    scores = baseline['scores_3d'].to(device).float()
    select = (labels == 2) | (labels == 3)
    indices = select.nonzero(as_tuple=False).flatten()
    result = reader(tensor[indices], scores[indices], labels[indices], observation)
    chosen = result['boxes']
    if mode == 'quality':
        use = result['refined_quality'] > result['original_quality'] + quality_margin
        chosen = torch.where(use[:, None], chosen, tensor[indices])
    output = dict(baseline)
    output['boxes_3d'] = original.clone()
    output['boxes_3d'].tensor[indices.to(original.tensor.device)] = chosen.to(original.tensor.device)
    # Scores and labels remain bitwise identical, including target classes.
    return output, (result, tensor[indices], labels[indices])


@torch.no_grad()
def refine_truck_dimensions(reader, baseline, observation):
    """Apply a dims-only reader to Truck slots; all other slots stay bit-exact."""
    if reader.geometry_mode != 'dims':
        raise ValueError('Truck size repair requires a dims-only reader')
    original = baseline['boxes_3d']
    tensor = original.tensor.to(observation['bev'].device).float()
    labels = baseline['labels_3d'].to(observation['bev'].device)
    scores = baseline['scores_3d'].to(observation['bev'].device).float()
    indices = (labels == 3).nonzero(as_tuple=False).flatten()
    if not len(indices):
        return baseline, None
    result = reader(tensor[indices], scores[indices], labels[indices], observation)
    output = dict(baseline)
    output['boxes_3d'] = original.clone() if hasattr(original, 'clone') else copy.copy(original)
    if not hasattr(output['boxes_3d'], 'clone'):
        output['boxes_3d'].tensor = original.tensor.clone()
    output['boxes_3d'].tensor[indices.to(original.tensor.device)] = (
        result['boxes'].to(original.tensor.device))
    if not torch.equal(output['labels_3d'], baseline['labels_3d']):
        raise RuntimeError('size repair changed labels')
    if not torch.equal(output['scores_3d'], baseline['scores_3d']):
        raise RuntimeError('size repair changed scores')
    protected = labels != 3
    if not torch.equal(tensor[protected], output['boxes_3d'].tensor.to(tensor.device)[protected]):
        raise RuntimeError('size repair changed protected classes')
    return output, (result, tensor[indices], labels[indices])


@torch.no_grad()
def geometry_diagnostics(original, modified, labels, gt, gt_labels, points):
    """GT-best-IoU proxy transitions, not official score-ordered TP/FN/AP."""
    report = {}
    for cls, name in ((2, 'Car'), (3, 'Truck')):
        predictions = (labels == cls)
        truth = gt[gt_labels == cls]
        if not len(truth):
            continue
        old = overlaps(original[predictions], truth)
        new = overlaps(modified[predictions], truth)
        if len(old):
            before = old.max(0).values
            after = new.max(0).values
        else:
            before = truth.new_zeros(len(truth)); after = before
        centre = box_centres(truth)
        delta = points[None, :, :3] - centre[:, None]
        c,s = truth[:,6].cos()[:,None],truth[:,6].sin()[:,None]
        local = torch.stack((c*delta[...,0]+s*delta[...,1],
                             -s*delta[...,0]+c*delta[...,1],delta[...,2]),-1)
        counts = (local.abs() <= truth[:,None,3:6]*.5).all(-1).sum(-1)
        distance = truth[:,:2].norm(dim=-1)
        masks = dict(all=torch.ones(len(truth),dtype=torch.bool,device=truth.device),
                     pts0=counts==0,pts1_9=(counts>0)&(counts<10),pts10plus=counts>=10,
                     range_lt20=distance<20,range20_40=(distance>=20)&(distance<40),range40plus=distance>=40)
        for group, mask in masks.items():
            repair = (before<.5)&(after>=.5)&mask
            damage = (before>=.5)&(after<.5)&mask
            near = (before>=.25)&(before<.5)&mask
            report[name+'|'+group] = dict(gt=int(mask.sum()),proxy_repaired=int(repair.sum()),
                proxy_damaged=int(damage.sum()),proxy_net=int(repair.sum()-damage.sum()),
                near_fail=int(near.sum()),near_repaired=int((near&repair).sum()))
    return report
