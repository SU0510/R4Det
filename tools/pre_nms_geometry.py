"""Float64 rectangle clipping for read-only candidate audits; no CUDA IoU kernel.

Pairs are zeroed only when a rigorous upper bound on IoU is <= 1e-10.
No arbitrary dimension/score cutoff, no clipping invalid overlaps to one.
"""
import numpy as np

ABS_ERROR_BOUND = 1e-10


def _clip_area(corners, half_sizes):
    """Vectorized convex clipping in the target rectangle local frame."""
    k = len(corners)
    vertices = np.zeros((k, 12, 2), dtype=np.float64)
    vertices[:, :4] = corners
    counts = np.full(k, 4, dtype=np.int64)
    slots = np.arange(12)[None, :]
    row = np.arange(k)[:, None]
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        active = slots < counts[:, None]
        prev = (slots - 1) % np.maximum(counts[:, None], 1)
        start = vertices[row, prev]
        end = vertices
        boundary = half_sizes[:, axis, None]
        ds = sign * start[:, :, axis] - boundary
        de = sign * end[:, :, axis] - boundary
        crosses = active & ((ds <= 0) != (de <= 0))
        denominator = ds - de
        fraction = np.divide(ds, denominator, out=np.zeros_like(ds),
                             where=crosses & (denominator != 0))
        intersection = start + fraction[:, :, None] * (end - start)
        intersection[:, :, axis] = sign * boundary
        events = np.stack((intersection, end), axis=2).reshape(k, 24, 2)
        valid = np.stack((crosses, active & (de <= 0)), axis=2).reshape(k, 24)
        positions = np.cumsum(valid, axis=1) - 1
        counts = valid.sum(axis=1)
        if np.any(counts > 12):
            raise ArithmeticError('rectangle clipping exceeded vertex capacity')
        vertices = np.zeros_like(vertices)
        rr, cc = np.nonzero(valid)
        vertices[rr, positions[rr, cc]] = events[rr, cc]
    active = slots < counts[:, None]
    nxt = (slots + 1) % np.maximum(counts[:, None], 1)
    shifted = vertices - vertices[:, :1]
    following = shifted[row, nxt]
    cross = shifted[:, :, 0] * following[:, :, 1] - shifted[:, :, 1] * following[:, :, 0]
    return np.abs(np.where(active, cross, 0).sum(axis=1)) * .5


def pairwise_iou64(prediction, target, chunk_size=8192):
    """Finite float32 IoU and numerical receipts for bottom-centre boxes."""
    a, b = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] < 7 or b.shape[1] < 7:
        raise ValueError('expected [N,7+] bottom-centre boxes')
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    valid_a = np.isfinite(a[:, :7]).all(1) & (a[:, 3:6] > 0).all(1)
    valid_b = np.isfinite(b[:, :7]).all(1) & (b[:, 3:6] > 0).all(1)
    if not valid_b.all():
        raise ValueError('invalid diagnostic GT geometry')
    n, m = len(a), len(b)
    result = np.zeros((n, m), dtype=np.float32)
    receipt = dict(invalid_prediction_count=int((~valid_a).sum()),
                   pairs=n*m, clipped_pairs=0, bounded_negligible_pairs=0,
                   pruned_pair_iou_upper_bound=ABS_ERROR_BOUND, output_dtype="float32")
    if not n or not m:
        return result, receipt
    area_b, vol_b = b[:, 3]*b[:, 4], np.prod(b[:, 3:6], axis=1)
    diag_b = np.hypot(b[:, 3], b[:, 4])
    cos_b, sin_b = np.cos(b[:, 6]), np.sin(b[:, 6])
    envelope_b = np.stack((np.abs(cos_b)*b[:, 3]+np.abs(sin_b)*b[:, 4],
                           np.abs(sin_b)*b[:, 3]+np.abs(cos_b)*b[:, 4]), axis=1)*.5
    signs = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    for offset in range(0, n, chunk_size):
        block = a[offset:offset+chunk_size]
        va = valid_a[offset:offset+len(block)]
        block = np.where(va[:, None], block, np.array([0.,0.,0.,1.,1.,1.,0.]))
        area = block[:, 3]*block[:, 4]
        volume = np.prod(block[:, 3:6], axis=1)
        ca, sa = np.cos(block[:, 6]), np.sin(block[:, 6])
        envelope_a = np.stack((np.abs(ca)*block[:, 3]+np.abs(sa)*block[:, 4],
                                np.abs(sa)*block[:, 3]+np.abs(ca)*block[:, 4]), axis=1)*.5
        height = np.maximum(0., np.minimum(block[:, None, 2]+block[:, None, 5], b[None,:,2]+b[None,:,5])
                             - np.maximum(block[:,None,2], b[None,:,2]))
        # A strip of width s intersects a rectangle in area <= s * its diagonal.
        max_area = np.minimum(area[:,None], area_b[None,:])
        max_area = np.minimum(max_area, np.minimum(block[:,3],block[:,4])[:,None]*diag_b[None,:])
        max_area = np.minimum(max_area, np.hypot(block[:,3],block[:,4])[:,None]*np.minimum(b[:,3],b[:,4])[None,:])
        max_inter = max_area*height
        bound = max_inter/(volume[:,None]+vol_b[None,:]-max_inter)
        aabb = (np.abs(block[:,None,:2]-b[None,:,:2]) <= envelope_a[:,None,:]+envelope_b[None,:,:]).all(2)
        candidate = va[:,None] & aabb & (height > 0)
        receipt['bounded_negligible_pairs'] += int((candidate & (bound <= ABS_ERROR_BOUND)).sum())
        ii, jj = np.nonzero(candidate & (bound > ABS_ERROR_BOUND))
        if not len(ii):
            continue
        pa, pb = block[ii], b[jj]
        local = signs[None,:,:]*pa[:,None,3:5]*.5
        world_x = local[:,:,0]*ca[ii,None]-local[:,:,1]*sa[ii,None]+(pa[:,0]-pb[:,0])[:,None]
        world_y = local[:,:,0]*sa[ii,None]+local[:,:,1]*ca[ii,None]+(pa[:,1]-pb[:,1])[:,None]
        corners = np.stack((world_x*cos_b[jj,None]+world_y*sin_b[jj,None],
                             -world_x*sin_b[jj,None]+world_y*cos_b[jj,None]), axis=2)
        intersection_area = _clip_area(corners, pb[:,3:5]*.5)
        cap = np.minimum(area[ii], area_b[jj])
        tolerance = 2e-8 * cap + np.finfo(np.float64).tiny
        if not np.isfinite(intersection_area).all() or np.any(intersection_area > cap+tolerance):
            raise ArithmeticError('nonphysical polygon intersection area')
        intersection_area = np.minimum(intersection_area, cap)
        inter = intersection_area * height[ii,jj]
        iou = inter/(volume[ii]+vol_b[jj]-inter)
        if not np.isfinite(iou).all() or np.any(iou < 0) or np.any(iou > 1+1e-9):
            raise ArithmeticError('nonphysical 3D IoU')
        result[offset+ii, jj] = np.minimum(iou, 1.)
        receipt['clipped_pairs'] += len(ii)
    return result, receipt


def independent_iou64(a, b):
    """Independent GEOS polygon intersection for runtime audit cross-checks."""
    from shapely.geometry import Polygon
    def polygon(box):
        x,y,_,w,l,_,angle = map(float, box[:7])
        co,si = np.cos(angle), np.sin(angle)
        corners = np.array([[-w/2,-l/2],[w/2,-l/2],[w/2,l/2],[-w/2,l/2]])
        return Polygon(corners @ np.array([[co,si],[-si,co]]) + np.array([x,y]))
    a,b = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if not np.isfinite(a[:7]).all() or (a[3:6] <= 0).any():
        return 0.
    h=max(0.,min(a[2]+a[5],b[2]+b[5])-max(a[2],b[2]))
    if not h:
        return 0.
    max_area=min(a[3]*a[4],b[3]*b[4],min(a[3:5])*np.hypot(*b[3:5]),min(b[3:5])*np.hypot(*a[3:5]))
    vol_a,vol_b=np.prod(a[3:6]),np.prod(b[3:6])
    bound=max_area*h/(vol_a+vol_b-max_area*h)
    if bound <= ABS_ERROR_BOUND:
        return 0.
    inter=polygon(a).intersection(polygon(b)).area*h
    value=inter/(vol_a+vol_b-inter)
    if not np.isfinite(value) or value < 0 or value > 1+1e-9:
        raise ArithmeticError('nonphysical independent IoU')
    return min(float(value),1.)
