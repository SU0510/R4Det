"""Print paired train/val AP tables from the four metrics json files (Overall_3D moderate + per-class)."""
import json, os, sys
O = sys.argv[1]
K = 'pts_bbox/KITTI/'
CLS = [('Pedestrian', 'loose'), ('Cyclist', 'loose'), ('Car', 'strict'), ('Truck', 'strict')]
def load(n):
    p = os.path.join(O, f'metrics_{n}.json')
    return json.load(open(p)) if os.path.exists(p) and os.path.getsize(p) > 0 else None
for tag in ('trunk_ep13', 'base_ep18'):
    tr, va = load(f'{tag}_train'), load(f'{tag}_val')
    print(f'===== {tag}: train AP vs val AP (same 4-card pipeline, deterministic kernels, bs2)')
    print('  %-10s %8s | %8s %8s %8s %8s | gap(train-val)' % ('split', 'Overall', 'PedL', 'CycL', 'CarS', 'TruckS'))
    for name, m in (('train', tr), ('val', va)):
        if m is None:
            print(f'  {name:10s} (missing)'); continue
        print('  %-10s %8.3f | %8.2f %8.2f %8.2f %8.2f' % (name, m[K + 'Overall_3D_moderate'],
              *[m[K + c + '_3D_moderate_' + s] for c, s in CLS]))
    if tr and va:
        g = lambda k: tr[K + k] - va[K + k]
        print('  %-10s %+8.3f | %+8.2f %+8.2f %+8.2f %+8.2f' % ('gap', g('Overall_3D_moderate'),
              *[g(c + '_3D_moderate_' + s) for c, s in CLS]))
        print('  3D Overall easy/mod/hard  train: %.2f / %.2f / %.2f   val: %.2f / %.2f / %.2f' % (
              tr[K + 'Overall_3D_easy'], tr[K + 'Overall_3D_moderate'], tr[K + 'Overall_3D_hard'],
              va[K + 'Overall_3D_easy'], va[K + 'Overall_3D_moderate'], va[K + 'Overall_3D_hard']))
        print('  BEV Overall moderate  train %.2f  val %.2f   | 2D Overall moderate  train %.2f  val %.2f' % (
              tr[K + 'Overall_BEV_moderate'], va[K + 'Overall_BEV_moderate'],
              tr.get(K + 'Overall_2D_moderate', float('nan')), va.get(K + 'Overall_2D_moderate', float('nan'))))
