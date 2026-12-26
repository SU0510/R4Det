"""E1: evaluate the results pkl EXACTLY as loaded (both pts_bbox and img_bbox keys present), CPU port."""
import os, sys, pickle, json, contextlib, io
import numpy as np

# Official caliber: every repo entry point (tools/test_vod.py, tools/train_vod_runtime.py, the probe
# tools) enables the legacy box implementation BEFORE importing mmdet3d; the box modules read this flag
# at import time.  Without it the same detections evaluate to 45.04 instead of 46.82 (found 2026-12-12).
import training_old_version  # noqa: E402  (resolved from PYTHONPATH = snapshot root)
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True
S = sys.argv[1]; O = sys.argv[2]; mode = sys.argv[3]   # mode: raw | pts_only
import torch
real = torch.cuda.is_available
torch.cuda.is_available = lambda: True
try:
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    import mmdet3d.core.evaluation.kitti_utils.rotate_iou as rio
    results = pickle.load(open(os.path.join(O, 'res_trunk_ep13_val.pkl'), 'rb'))
finally:
    torch.cuda.is_available = real
import numba
fast = numba.njit(rio.rotate_iou_cpu_numba)
rio.rotate_iou_gpu_eval = lambda b, q, criterion=-1, device_id=0: fast(np.asarray(b, np.float32), np.asarray(q, np.float32), criterion)
cfg = Config.fromfile(os.path.join(S, 'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py'))
cfg.data.val.test_mode = True
ds = build_dataset(cfg.data.val)
if mode == 'raw':
    res = results
else:
    res = [dict(pts_bbox=dict(boxes_3d=r['pts_bbox']['boxes_3d'].__class__(r['pts_bbox']['boxes_3d'].tensor.clone()),
                              scores_3d=r['pts_bbox']['scores_3d'].clone(), labels_3d=r['pts_bbox']['labels_3d'].clone())) for r in results]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ap = ds.evaluate(res, metric=['bbox'])
print(mode, 'keys with pts_bbox:', len([k for k in ap if k.startswith('pts_bbox')]), 'img_bbox:', len([k for k in ap if k.startswith('img_bbox')]))
print(mode, 'Overall_3D_moderate', ap.get('pts_bbox/KITTI/Overall_3D_moderate'), {c: ap.get('pts_bbox/KITTI/%s_3D_moderate_%s' % (c, s)) for c, s in [('Pedestrian','loose'),('Cyclist','loose'),('Car','strict'),('Truck','strict')]})
