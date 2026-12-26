"""Equivalence test: vectorized BEV rasterization vs original shapely loop.

Reference implementation is a verbatim copy of the pre-rewrite
R4Det.generate_bev_mask inner algorithm (shapely contains + intersection
area). Inputs are real LiDARInstance3DBoxes -> identical corner transform
-> identical AABB/grid logic; only the cell rasterization differs.
"""
import sys
sys.path.insert(0, '/data/lurui/source/r4det_a1a4_20261215')
import numpy as np
import torch
from shapely.geometry import Point, Polygon, box

from mmdet3d.models.utils.bev_rasterize import rasterize_boxes_torch
from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes

# real grid (a1a4 config chain)
XB = (0.0, 69.12); YB = (-39.68, 39.68); CELL = 0.32
H = W = 216
bev_cell_size = ((XB[1] - XB[0]) / H, (YB[1] - YB[0]) / W)
OCC = 0.3
device = 'cuda:0'


def corners_in_grid(boxes):
    c = boxes.corners[:, [0, 2, 4, 6], :2].clone()   # [n,4,2] (x, y) lidar
    c[:, :, 0] = (c[:, :, 0] - XB[0]) / bev_cell_size[0]
    c[:, :, 1] = (c[:, :, 1] - YB[0]) / bev_cell_size[1]
    return c


def reference_mask(bbox_corners):
    """Verbatim original shapely algorithm."""
    bev_mask = torch.zeros((H, W), dtype=torch.bool)
    bbox_corners = bbox_corners.cpu()
    corner_min = bbox_corners.min(dim=1).values
    corner_max = bbox_corners.max(dim=1).values
    intersects = ((corner_max[:, 0] >= 0) & (corner_max[:, 1] >= 0)
                  & (corner_min[:, 0] < H) & (corner_min[:, 1] < W))
    bbox_corners = bbox_corners[intersects]
    if bbox_corners.shape[0] == 0:
        return bev_mask
    grid_min = torch.floor(torch.min(bbox_corners, axis=1).values).to(torch.int64)
    grid_min[:, 0] = torch.clip(grid_min[:, 0], 0, H - 1)
    grid_min[:, 1] = torch.clip(grid_min[:, 1], 0, W - 1)
    grid_max = torch.ceil(torch.max(bbox_corners, axis=1).values).to(torch.int64)
    grid_max[:, 0] = torch.clip(grid_max[:, 0], 0, H - 1)
    grid_max[:, 1] = torch.clip(grid_max[:, 1], 0, W - 1)
    pmh = torch.cat([grid_min[:, 0:1], grid_max[:, 0:1]], dim=1).tolist()
    pmw = torch.cat([grid_min[:, 1:2], grid_max[:, 1:2]], dim=1).tolist()
    for n in range(bbox_corners.shape[0]):
        clock_corners = bbox_corners[n].numpy()[(0, 1, 3, 2), :]
        poly = Polygon(clock_corners)
        h_list = np.clip(np.arange(pmh[n][0] - 1, pmh[n][1] + 1, 1), 0, H - 1)
        w_list = np.clip(np.arange(pmw[n][0] - 1, pmw[n][1] + 1, 1), 0, W - 1)
        for i in h_list:
            for j in w_list:
                cell_center = np.array([i + 0.5, j + 0.5])
                cell_poly = box(i, j, i + 1, j + 1)
                if poly.contains(Point(cell_center)):
                    bev_mask[i, j] = True
                else:
                    inter = cell_poly.intersection(poly)
                    if (inter.area / cell_poly.area) > OCC:
                        bev_mask[i, j] = True
    return bev_mask


def random_boxes(rng, n, scale):
    cx = rng.uniform(2, 67, n)
    cy = rng.uniform(-38, 38, n)
    w = rng.uniform(0.5, 4.5, n) * scale
    l = rng.uniform(0.5, 12.0, n) * scale
    yaw = rng.uniform(-np.pi, np.pi, n)
    t = np.zeros((n, 7), dtype=np.float32)
    t[:, 0] = cx; t[:, 1] = cy; t[:, 2] = 0.5
    t[:, 3] = w; t[:, 4] = l; t[:, 6] = yaw
    return LiDARInstance3DBoxes(torch.from_numpy(t).to(device))


rng = np.random.default_rng(0)
n_cases = 0; n_equal = 0; diff_cells_total = 0; worst = []
import time
t_ref = t_new = 0.0
for case in range(500):
    n = int(rng.integers(0, 41))
    scale = rng.choice([1.0, 1.0, 1.0, 3.0])  # occasional oversized boxes
    boxes = random_boxes(rng, n, scale) if n > 0 else None
    if boxes is None or len(boxes.tensor) == 0:
        bc = torch.zeros(0, 4, 2, device=device)
    else:
        bc = corners_in_grid(boxes)
    corner_min = bc.min(dim=1).values if n else bc.new_zeros(0, 2)
    corner_max = bc.max(dim=1).values if n else bc.new_zeros(0, 2)
    intersects = None
    if n:
        intersects = ((corner_max[:, 0] >= 0) & (corner_max[:, 1] >= 0)
                      & (corner_min[:, 0] < H) & (corner_min[:, 1] < W))
        gmin = torch.floor(torch.min(bc, axis=1).values).to(torch.int64)
        gmin[:, 0] = torch.clip(gmin[:, 0], 0, H - 1)
        gmin[:, 1] = torch.clip(gmin[:, 1], 0, W - 1)
        gmax = torch.ceil(torch.max(bc, axis=1).values).to(torch.int64)
        gmax[:, 0] = torch.clip(gmax[:, 0], 0, H - 1)
        gmax[:, 1] = torch.clip(gmax[:, 1], 0, W - 1)
        gmin, gmax = gmin[intersects], gmax[intersects]
        bc_f = bc[intersects]
    else:
        gmin = torch.zeros(0, 2, dtype=torch.long, device=device)
        gmax = torch.zeros(0, 2, dtype=torch.long, device=device)
        bc_f = bc
    m_new = rasterize_boxes_torch(bc_f, gmin, gmax, (H, W), OCC).cpu()
    t0 = time.time(); m_ref = reference_mask(bc); t_ref += time.time() - t0
    n_cases += 1
    if torch.equal(m_new, m_ref):
        n_equal += 1
    else:
        d = (m_new != m_ref).sum().item()
        diff_cells_total += d
        worst.append((case, n, d))
print(f"cases={n_cases} identical={n_equal} ({100*n_equal/n_cases:.2f}%)")
print(f"total differing cells across all cases: {diff_cells_total}")
if worst:
    print("worst cases (case, n_boxes, diff_cells):", worst[:10])
print(f"time: reference(shapely)={t_ref:.1f}s")
# quick perf read of new impl over the same 500 cases
t0 = time.time()
for case in range(50):
    n = int(rng.integers(1, 41))
    boxes = random_boxes(rng, n, 1.0)
    bc = corners_in_grid(boxes)
    gmin = torch.floor(torch.min(bc, axis=1).values).to(torch.int64)
    gmin[:, 0] = torch.clip(gmin[:, 0], 0, H - 1)
    gmin[:, 1] = torch.clip(gmin[:, 1], 0, W - 1)
    gmax = torch.ceil(torch.max(bc, axis=1).values).to(torch.int64)
    gmax[:, 0] = torch.clip(gmax[:, 0], 0, H - 1)
    gmax[:, 1] = torch.clip(gmax[:, 1], 0, W - 1)
    rasterize_boxes_torch(bc[bc.min(1).values.max(1).values >= -1e9], gmin, gmax, (H, W), OCC)
torch.cuda.synchronize()
print(f"new impl: {(time.time()-t0)/50*1000:.2f} ms/sample (incl python overhead)")
print("VERDICT:", "PASS" if n_equal == n_cases else "CHECK-FLIPS")
