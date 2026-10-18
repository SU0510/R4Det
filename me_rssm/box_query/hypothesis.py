"""Geometry-hypothesis evidence verification; no source/prior modification.

Inputs contain observations/predictions only. Labels enter targets(), never
candidate construction, evidence extraction or deployment. Camera templates
are converted explicitly to LiDAR [w,l,h]. This is a spatial screen, not RSSM.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .reader import box_centres, local_points, sample_image, sample_bev, overlaps

OFFSETS = (-.5, -.25, 0., .25, .5)
PC_RANGE = (0., -39.68, -4., 69.12, 39.68, 2.)


def make_hypotheses(boxes, labels, templates):
    if boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError('expected bottom-centre LiDAR boxes')
    if not torch.isin(labels, labels.new_tensor([2, 3])).all():
        raise ValueError('hypothesis prototype is Car/Truck only')
    n = len(boxes)
    dims = boxes[:, None, 3:6].expand(n, 4, 3).clone()
    for cls, name in ((2, 'Car'), (3, 'Truck')):
        mask = labels == cls
        template = torch.as_tensor(templates[name], device=boxes.device, dtype=boxes.dtype)[:, [2, 0, 1]]
        ratio = (template[None] / boxes[mask, None, 3:6]).log().clamp(-.7, .7)
        dims[mask, 1:] = boxes[mask, None, 3:6] * ratio.exp()
    dims = dims[:, :, None].expand(n, 4, 5, 3).reshape(n, 20, 3)
    result = boxes[:, None].expand(n, 20, 7).clone()
    result[:, :, 3:6] = dims
    delta = boxes.new_tensor(OFFSETS).repeat(4)[None] * boxes[:, 5:6]
    result[:, :, 2] = boxes[:, 2:3] + delta - (dims[:, :, 2] - boxes[:, 5:6]) * .5
    return torch.cat((boxes[:, None], result), dim=1)


@torch.no_grad()
def extract_evidence(boxes, scores, labels, observation, templates):
    """Preserve three height bands; sample inside/outside each competing box.

    Averages only over xy within a band, not over z. FPN levels are averaged
    before the trainable projection; BEV at the original proposal is shared.
    Cached summaries let both full/geometry-only controls reuse one extraction.
    """
    candidates = make_hypotheses(boxes, labels, templates)
    n, k, _ = candidates.shape
    if n == 0:
        return dict(image=boxes.new_zeros(0,k,observation['img_feats'][0].shape[0]*6),
                    geometry=boxes.new_zeros(0,k,19),bev=boxes.new_zeros(0,observation['bev'].shape[0]),
                    candidates=candidates,scores=scores,labels=labels)
    flat = candidates.reshape(-1, 7)
    xyz = boxes.new_tensor([-.6, 0., .6])
    grid = torch.cartesian_prod(xyz, xyz, xyz)[:, [2, 1, 0]]  # z-major bands
    summaries, visibility = [], []
    for scale in (1., 1.35):
        relative = grid.clone()
        relative[:, :2] *= scale
        points = local_points(flat, relative[None].expand(len(flat), -1, -1))
        pooled, valid_mean = [], []
        for level in (0, 1, 2):
            feature, valid = sample_image(observation['img_feats'][level], points,
                                          observation['lidar2img'], observation['image_hw'])
            feature = feature.reshape(len(flat), 3, 9, -1)
            valid = valid.reshape(len(flat), 3, 9)
            pooled.append(feature.sum(2) / valid.sum(2).clamp_min(1)[..., None])
            valid_mean.append(valid.float().mean(2))
        summaries.append(torch.stack(pooled).mean(0))
        visibility.append(torch.stack(valid_mean).mean(0))
    image = torch.cat((summaries[0].flatten(1), (summaries[1] - summaries[0]).flatten(1)), -1).reshape(n, k, -1)
    bev_points = local_points(boxes, grid[grid[:, 2] == 0][None].expand(n, -1, -1))
    bev, _ = sample_bev(observation['bev'], bev_points, PC_RANGE)
    centre = box_centres(flat)
    lower, span = boxes.new_tensor(PC_RANGE[:3]), boxes.new_tensor(PC_RANGE[3:]) - boxes.new_tensor(PC_RANGE[:3])
    code = torch.cat(((centre[:, 2] - box_centres(boxes)[:, None, 2].expand(n, k).reshape(-1))[:, None] / boxes[:, None, 5].expand(n, k).reshape(-1, 1),
                      (flat[:, 3:6] / boxes[:, None, 3:6].expand(n, k, 3).reshape(-1, 3)).log()), -1)
    geometry = torch.cat(((centre - lower) / span, flat[:, 3:6].log(), flat[:, 6:7].sin(), flat[:, 6:7].cos(),
                          scores[:, None, None].expand(n, k, 1).reshape(-1, 1), code,
                          torch.cat(visibility, -1)), -1).reshape(n, k, -1)
    return dict(image=image, geometry=geometry, bev=bev.mean(1), candidates=candidates,
                scores=scores, labels=labels)


@torch.no_grad()
def targets(candidates, labels, gt, gt_labels):
    n, k, _ = candidates.shape
    if n == 0 or not len(gt):
        return candidates.new_zeros(n, k), labels.new_zeros(n)
    iou = overlaps(candidates.reshape(-1, 7), gt).reshape(n, k, -1)
    same = labels[:, None] == gt_labels[None]
    iou = iou.masked_fill(~same[:, None], 0.).max(-1).values
    best, index = iou.max(-1)
    # Never teach changes to an already-correct box or a non-detection repair.
    repair = (iou[:, 0] <= .5) & (best > .5) & (best > iou[:, 0] + .05)
    teacher = torch.where(repair, index, torch.zeros_like(index))
    return iou, teacher


class HypothesisVerifier(nn.Module):
    def __init__(self, image_dim=1536, geometry_dim=19, bev_dim=256, dim=96):
        super().__init__()
        self.image = nn.Sequential(nn.LayerNorm(image_dim), nn.Linear(image_dim, dim), nn.GELU())
        self.geometry = nn.Sequential(nn.Linear(geometry_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.bev = nn.Linear(bev_dim, dim)
        self.cls = nn.Embedding(4, dim)
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 2, dropout=0., batch_first=True)
        self.compare = nn.TransformerEncoder(layer, 2)
        self.identity = nn.Parameter(torch.zeros(dim))
        self.select = nn.Linear(dim, 1)
        self.quality = nn.Linear(dim, 1)

    def forward(self, batch, geometry_only=False):
        query = self.geometry(batch['geometry']) + self.cls(batch['labels'])[:, None]
        if not geometry_only:
            query = query + self.image(batch['image']) + self.bev(batch['bev'])[:, None]
        query = query.clone()
        query[:, 0] = query[:, 0] + self.identity
        query = self.compare(query)
        return self.select(query).squeeze(-1), self.quality(query).squeeze(-1)


def verifier_loss(selection, quality, iou, teacher, weights=None):
    per_object = F.cross_entropy(selection, teacher, reduction='none')
    per_object = per_object + F.binary_cross_entropy_with_logits(quality, iou, reduction='none').mean(-1)
    return per_object.mean() if weights is None else (per_object * weights).sum() / weights.sum().clamp_min(1.e-8)


def deploy(batch, selection, quality, mode):
    if mode not in ('geometry', 'score', 'joint'):
        raise ValueError('unknown mode')
    index = selection.argmax(-1) if mode != 'score' else torch.zeros(len(selection), dtype=torch.long, device=selection.device)
    row = torch.arange(len(index), device=index.device)
    boxes = batch['candidates'][row, index]
    scores = batch['scores']
    if mode != 'geometry':
        # Registered geometric-mean fusion, not a validation-tuned exponent.
        scores = (scores.clamp_min(0.) * quality[row, index].sigmoid()).sqrt()
    return boxes, scores, index
