"""Compare the official CUDA rotated-IoU kernel with the CPU numba port on identical evaluator inputs.
Run with CUDA_VISIBLE_DEVICES=<one GPU UUID>, cwd = snapshot root, PYTHONPATH = snapshot root."""
import os, sys, json, pickle
import numpy as np

# Official caliber: every repo entry point (tools/test_vod.py, tools/train_vod_runtime.py, the probe
# tools) enables the legacy box implementation BEFORE importing mmdet3d; the box modules read this flag
# at import time.  Without it the same detections evaluate to 45.04 instead of 46.82 (found 2026-12-12).
import training_old_version  # noqa: E402  (resolved from PYTHONPATH = snapshot root)
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True
S = sys.argv[1]; O = sys.argv[2]; NF = int(sys.argv[3])
sys.path.insert(0, os.path.join(S, 'tools'))
import torch
from mmcv import Config
from mmdet3d.datasets import build_dataset
import mmdet3d.core.evaluation.kitti_utils.rotate_iou as rio
import mmdet3d.core.evaluation.kitti_utils.eval as ev
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
results = pickle.load(open(os.path.join(O, 'res_trunk_ep13_val.pkl'), 'rb'))
cfg = Config.fromfile(os.path.join(S, 'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py'))
cfg.data.val.test_mode = True
ds = build_dataset(cfg.data.val)
CL = list(ds.CLASSES); THR = (0.25, 0.25, 0.5, 0.5)
cuda_engine = rio.rotate_iou_gpu_eval
import numba
fast = numba.njit(rio.rotate_iou_cpu_numba)
def port(b, q, criterion=-1, device_id=0):
    return fast(np.asarray(b, np.float32), np.asarray(q, np.float32), criterion)
stats = {c: dict(pairs=0, big=0, flips=0, sum_abs=0.0, max_abs=0.0, ex=[]) for c in range(4)}
for fi in range(NF):
    g = ds.data_infos[fi]['annos']
    bd = ds.convert_valid_bboxes(results[fi]['pts_bbox'], ds.data_infos[fi])
    if not len(bd['label_preds']) or not len(g['name']):
        continue
    dc = np.concatenate([bd['box3d_camera'][:, :6], bd['box3d_camera'][:, 6:7]], 1).astype(np.float32)
    gc = np.concatenate([g['location'], g['dimensions'], g['rotation_y'][..., None]], 1).astype(np.float32)
    dl = np.asarray(bd['label_preds']); gl = np.array([CL.index(n) if n in CL else -1 for n in g['name']])
    for c in range(4):
        di = np.nonzero(dl == c)[0]; gi = np.nonzero(gl == c)[0]
        if not len(di) or not len(gi):
            continue
        rio.rotate_iou_gpu_eval = cuda_engine
        A = ev.d3_box_overlap(dc[di], gc[gi]).astype(np.float64)
        rio.rotate_iou_gpu_eval = port
        B = ev.d3_box_overlap(dc[di], gc[gi]).astype(np.float64)
        s = stats[c]; d = np.abs(A - B); s['pairs'] += d.size
        s['big'] += int((d > 1e-3).sum()); s['flips'] += int(((A >= THR[c]) != (B >= THR[c])).sum())
        s['sum_abs'] += float(d.sum()); s['max_abs'] = float(max(s['max_abs'], d.max()))
        if s['max_abs'] > 0 and len(s['ex']) < 3:
            i, j = np.unravel_index(d.argmax(), d.shape)
            s['ex'].append(dict(frame=fi, iou_cuda=float(A[i, j]), iou_cpu=float(B[i, j]), dt=dc[di][i].round(4).tolist(), gt=gc[gi][j].round(4).tolist()))
for c in range(4):
    s = stats[c]
    if s['pairs']:
        s['mean_abs'] = s['sum_abs'] / s['pairs']
print(json.dumps({CL[c]: stats[c] for c in range(4)}, indent=1))
