"""GT-as-detection round-trip test for the TJ4D export+eval chain.

Layer A (kernel): det_annos := gt_annos (+score=1) -> kitti_eval. Any AP below
100 means the eval kernel itself corrupts geometry.

Layer B (full export): GT camera boxes -> LiDARInstance3DBoxes (legacy branch)
-> TJ4DDataset.convert_valid_bboxes -> bbox2result_kitti -> kitti_eval.
Shortfall must be fully explained by the two legitimate filters (2D-bbox
off-image / center outside pcd_limit_range), not by geometry drift.
"""
import training_old_version
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

import pickle
import numpy as np
import torch

from mmdet3d.core.bbox.structures import CameraInstance3DBoxes, LiDARInstance3DBoxes, Box3DMode
from mmdet3d.datasets.TJ4D_dataset import TJ4DDataset
from mmdet3d.core.evaluation import kitti_eval

with open('data/TJ4D/TJ4D_infos_val.pkl', 'rb') as f:
    infos = pickle.load(f)

CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']

# minimal dataset shell: only attrs used by bbox2result_kitti/convert_valid_bboxes
ds = TJ4DDataset.__new__(TJ4DDataset)
ds.CLASSES = CLASSES
ds.pcd_limit_range = [0, -40, -3, 70.4, 40, 0.0]
ds.data_infos = infos

# ---------------- Layer A: eval kernel self-consistency ----------------
gt_annos = [info['annos'] for info in infos]
det_a = []
for a in gt_annos:
    d = dict(a)
    d['score'] = np.ones(len(a['name']), dtype=np.float32)
    det_a.append(d)
_, ap_a = kitti_eval(gt_annos, det_a, CLASSES)

# ---------------- Layer B: full export path ----------------
pred_dicts = []
n_total_gt = 0
n_dropped = 0
drop_reason_z = 0
drop_reason_2d = 0
for info in infos:
    annos = info['annos']
    n = len(annos['name'])
    n_total_gt += n
    if n == 0:
        pred_dicts.append(dict(boxes_3d=LiDARInstance3DBoxes(
            torch.zeros(0, 7)), scores_3d=torch.zeros(0), labels_3d=torch.zeros(0, dtype=torch.long)))
        continue
    rect = info['calib']['R0_rect'].astype(np.float32)
    Trv2c = info['calib']['Tr_velo_to_cam'].astype(np.float32)
    cam = np.concatenate([
        annos['location'], annos['dimensions'], annos['rotation_y'][..., None]],
        axis=1).astype(np.float32)
    cam_boxes = CameraInstance3DBoxes(torch.from_numpy(cam))
    lidar_boxes = cam_boxes.convert_to(Box3DMode.LIDAR, torch.from_numpy(np.linalg.inv(rect @ Trv2c).astype(np.float32)))
    labels = np.array([CLASSES.index(nm) if nm in CLASSES else -1 for nm in annos['name']])
    keep = labels >= 0
    lidar_keep = lidar_boxes.tensor[torch.from_numpy(keep)]
    n_dropped += int((~keep).sum())
    scores = torch.ones(int(keep.sum()))
    # replicate the two legitimate filters to attribute any FN
    ctr = lidar_keep[:, :3]
    z_out = ((ctr[:, 2] <= -3) | (ctr[:, 2] >= 0)).sum().item()
    drop_reason_z += int(z_out)
    pred_dicts.append(dict(
        boxes_3d=LiDARInstance3DBoxes(lidar_keep.clone()),
        scores_3d=scores,
        labels_3d=torch.from_numpy(labels[keep].astype(np.int64))))

det_b = ds.bbox2result_kitti(pred_dicts, CLASSES)
n_exported = sum(len(d['name']) for d in det_b)
_, ap_b = kitti_eval(gt_annos, det_b, CLASSES)


def summarize(tag, ap):
    keys = ['KITTI/Overall_3D_moderate', 'KITTI/Overall_BEV_moderate',
            'KITTI/Overall_2D_moderate',
            'KITTI/Car_3D_moderate_strict', 'KITTI/Truck_3D_moderate_strict',
            'KITTI/Pedestrian_3D_moderate_loose', 'KITTI/Cyclist_3D_moderate_loose']
    print(f'--- {tag} ---')
    for k in keys:
        if k in ap:
            print(f'  {k:42s} {ap[k]:8.4f}')
    worst = min((v, k) for k, v in ap.items())
    print(f'  worst metric: {worst[1]} = {worst[0]:.4f}')


print(f'GT boxes total: {n_total_gt}; non-CLASSES GT dropped before export: {n_dropped}')
print(f'GT with LiDAR center z outside [-3, 0] (eval filter will drop): {drop_reason_z}')
print(f'exported det boxes: {n_exported} (GT minus convert_valid_bboxes filters)')
summarize('Layer A: eval kernel (GT fed verbatim)', ap_a)
summarize('Layer B: full export chain (GT -> LiDAR -> convert_valid_bboxes)', ap_b)
