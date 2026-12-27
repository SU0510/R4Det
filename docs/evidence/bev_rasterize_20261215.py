"""Vectorized BEV GT-box rasterization (replaces the shapely per-cell loop
in R4Det.generate_bev_mask, 2026-12-15 speedup, user-approved).

Semantics (identical to the original shapely implementation):
  A cell (i, j) is marked True iff
    polygon.contains(cell center)                        (strict interior)
    OR (area(polygon ∩ cell) / cell_area) > occ_threshold.

Original: per box, per candidate cell, shapely `Polygon.contains` /
`intersection().area` in a Python loop — O(boxes × cells) Python/shapely
calls, scaling linearly with GT count (A1 copy-paste makes this the
dominant CPU stall, ~20% of main-thread samples on GPU7).

This implementation: fully batched torch. Sutherland–Hodgman clipping of the
convex box quad against the cell's 4 half-planes + shoelace area, run for
all (box, cell) pairs of a sample in one shot.

Discrete-output parity: the output is a binary mask, so the rewrite exposure
is limited to cells whose intersection-area ratio falls within float32-vs-
shapely-float64 rounding distance of occ_threshold (measure-zero for real
boxes; any flip is unbiased). Verified against the shapely reference on
randomized box sets before deployment.
"""

import torch


def _clip_plane(poly, axis, value, keep_lower):
    """One Sutherland–Hodgman clip stage against a single half-plane.

    poly: [P, V, 2] (padded slots hold a copy of vertex 0, so duplicate
    vertices are always harmless). Keeps vertices with
    ``value <= poly[..., axis]`` (keep_lower=False) or
    ``poly[..., axis] <= value`` (keep_lower=True).

    Returns new poly [P, V+1, 2] (pad = copy of vertex 0).
    """
    P, V, _ = poly.shape
    idx_b = ((torch.arange(V, device=poly.device) + 1) % V)
    a = poly                                  # edge start  [P, V, 2]
    b = poly.index_select(1, idx_b)           # edge end    [P, V, 2]

    a_al = a[..., axis]
    b_al = b[..., axis]
    if torch.is_tensor(value):
        value = value.view(-1, 1)          # per-pair plane value [P, 1]
    if keep_lower:
        a_in = a_al <= value
        b_in = b_al <= value
    else:
        a_in = a_al >= value
        b_in = b_al >= value

    # crossing point of edge (a, b) with the plane
    denom = b_al - a_al
    safe = torch.where(denom.abs() > 1e-12, denom, torch.ones_like(denom))
    t = ((value - a_al) / safe).unsqueeze(-1)
    xing = a + t * (b - a)

    crossing = a_in != b_in
    emit0 = a_in | b_in                                # first output point
    pt0 = torch.where(crossing.unsqueeze(-1), xing, b)
    emit1 = b_in & ~a_in                               # entering: emit b again

    cnt = emit0.to(torch.long) + emit1.to(torch.long)  # [P, V] per-edge count
    base = torch.cumsum(cnt, dim=1) - cnt              # exclusive cumsum [P, V]

    out = torch.zeros(P, V + 1, 2, dtype=poly.dtype, device=poly.device)
    written = torch.zeros(P, V + 1, dtype=torch.bool, device=poly.device)
    flat_out = out.view(-1, 2)
    flat_w = written.view(-1)
    pair_base = torch.arange(P, device=poly.device) * (V + 1)

    for slot in range(2):
        emit = emit0 if slot == 0 else emit1
        pt = pt0 if slot == 0 else b
        if emit.any():
            idx = (pair_base.view(P, 1) + base + slot)[emit]
            flat_out.index_copy_(0, idx.reshape(-1), pt[emit].reshape(-1, 2))
            flat_w.index_fill_(0, idx.reshape(-1), True)

    # Ring-closure semantics: the polygon closes from the LAST emitted vertex
    # back to the FIRST emitted vertex (slot 0). All unwritten slots must
    # therefore hold a copy of slot 0 (zero-area padding). Padding with the
    # input's vertex 0 instead creates a phantom wrap edge from a dead
    # (clipped-away) vertex — the bug that over-marked far cells.
    first = out[:, :1]
    out = torch.where(written.unsqueeze(-1), out, first)
    return out


def _polygon_area(poly):
    """Shoelace area per polygon; duplicated (padded) vertices contribute 0.

    poly: [P, V, 2] -> [P]
    """
    x = poly[..., 0]
    y = poly[..., 1]
    return 0.5 * (x * torch.roll(y, -1, 1) - torch.roll(x, -1, 1) * y).sum(-1).abs()


def rasterize_boxes_torch(bbox_corners, grid_min, grid_max, bev_grid_shape,
                          occ_threshold):
    """Rasterize rotated-box quads into the BEV mask (vectorized).

    Args mirror the original loop: ``bbox_corners`` [n,4,2] grid coords
    (u = dim0 index axis, v = dim1), ``grid_min``/``grid_max`` [n,2] int64
    AABB cell bounds (already clipped to the grid), ``bev_grid_shape`` (H, W).
    Cell (i, j) is marked iff center-in-quad (strict) or quad∩cell area
    ratio > ``occ_threshold``.

    Returns [H, W] bool on the same device as ``bbox_corners``.
    """
    H, W = bev_grid_shape
    device = bbox_corners.device
    n = bbox_corners.shape[0]
    mask = torch.zeros(H, W, dtype=torch.bool, device=device)
    if n == 0:
        return mask

    # corner cycle exactly as the original: (0, 1, 3, 2) of the 4 BEV corners
    verts = bbox_corners[:, (0, 1, 3, 2), :]              # [n, 4, 2]

    # per-box candidate cell blocks [h0-1 .. h1+1] x [w0-1 .. w1+1], clipped
    h0 = (grid_min[:, 0] - 1).clamp(0, H - 1)
    h1 = grid_max[:, 0].clamp(0, H - 1)          # arange stop is exclusive
    w0 = (grid_min[:, 1] - 1).clamp(0, W - 1)
    w1 = grid_max[:, 1].clamp(0, W - 1)          # so top cell = gmax
    hc = (h1 - h0 + 1).clamp(min=1)
    wc = (w1 - w0 + 1).clamp(min=1)

    counts = hc * wc
    tot = int(counts.sum().item())
    if tot == 0:
        return mask
    box_id = torch.repeat_interleave(
        torch.arange(n, device=device), counts)           # [tot]
    cum0 = torch.cat([torch.zeros(1, dtype=torch.long, device=device),
                      counts.cumsum(0)[:-1]])
    within = torch.arange(tot, device=device) - cum0[box_id]
    i = (h0[box_id] + within // wc[box_id]).clamp(0, H - 1)
    j = (w0[box_id] + within % wc[box_id]).clamp(0, W - 1)

    quad = verts[box_id]                                  # [tot, 4, 2]

    # ---- center-in-quad (strict interior; matches shapely `contains`) ----
    cx = i.to(quad.dtype) + 0.5
    cy = j.to(quad.dtype) + 0.5
    signs = []
    for k in range(4):
        ox = quad[:, k, 0]
        oy = quad[:, k, 1]
        px = quad[:, (k + 1) % 4, 0]
        py = quad[:, (k + 1) % 4, 1]
        signs.append((px - ox) * (cy - oy) - (py - oy) * (cx - ox))
    s = torch.stack(signs, dim=1)
    center_in = (s < 0).all(dim=1) | (s > 0).all(dim=1)

    # ---- Sutherland–Hodgman clip of the quad against the unit cell ------
    # NOTE: plane-based S-H clipping is orientation-agnostic (the inside test
    # is about the half-plane, not the polygon winding), so no CCW
    # normalization is needed. Cross-product center test is likewise
    # orientation-agnostic via the (all<0 | all>0) form.
    poly = quad.clone()
    i_f = i.to(poly.dtype)
    j_f = j.to(poly.dtype)
    for axis, lo, hi in ((0, i_f, i_f + 1), (1, j_f, j_f + 1)):
        poly = _clip_plane(poly, axis, lo, keep_lower=False)   # keep >= lo
        poly = _clip_plane(poly, axis, hi, keep_lower=True)    # keep <= hi
    area = _polygon_area(poly)                            # cell area = 1

    marked = center_in | (area > occ_threshold)

    flat = i * W + j
    acc = torch.zeros(H * W, dtype=torch.int32, device=device)
    acc.scatter_add_(0, flat, marked.to(torch.int32))
    mask = (acc > 0).view(H, W)
    return mask
