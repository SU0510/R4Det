import json, hashlib, pickle
import numpy as np
OUT = '/data/lurui/work_dirs/valbench_20261130'

def h_obj(o, h):
    if isinstance(o, dict):
        for k in sorted(o.keys(), key=str):
            h.update(str(k).encode()); h_obj(o[k], h)
    elif isinstance(o, (list, tuple)):
        h.update(b'[%d]' % len(o))
        for v in o: h_obj(v, h)
    elif isinstance(o, np.ndarray):
        h.update(str(o.dtype).encode()); h.update(str(o.shape).encode())
        h.update(np.ascontiguousarray(o).tobytes())
    else:
        h.update(str(type(o)).encode()); h.update(str(o).encode())
    return h

def hash_file(p):
    with open(p, 'rb') as f:
        res = pickle.load(f)
    return h_obj(res, hashlib.md5()).hexdigest(), len(res)

ap, hs = {}, {}
for g in ['A', 'B', 'C']:
    m = json.load(open(f'{OUT}/metrics_{g}.json'))
    hs[g] = hash_file(f'{OUT}/res_{g}.pkl')
    ap[g] = {k: m[k] for k in m if 'Overall_3D' in k or 'Overall_BEV' in k or 'Overall_2D' in k}
    print(f'[{g}] n={hs[g][1]} hash={hs[g][0][:16]}  3D_mod={m.get("pts_bbox/KITTI/Overall_3D_moderate")}')
print('AP全等: A==B:', ap['A'] == ap['B'], '| B==C:', ap['B'] == ap['C'], '| A==C:', ap['A'] == ap['C'])
print('检测逐位: A==B:', hs['A'][0] == hs['B'][0], '| B==C:', hs['B'][0] == hs['C'][0], '| A==C:', hs['A'][0] == hs['C'][0])
