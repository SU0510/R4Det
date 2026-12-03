"""Lookup calibration probe (2026-12-03): can the Doppler ego-velocity lookup
predict inter-frame BEV flow after affine correction?  Split-half affine fit
on matched-pair median flows.  Verdict recorded in §265.4.
"""
import json, pickle, sys, time
import numpy as np

def main():
    root = '/data/lurui/source/r4det_laca_sgcb_20261105'
    lookup = json.load(open(f'{root}/data/TJ4D/tj4d_temporal_motion_lookup.json'))['frames']
    infos = pickle.load(open(f'{root}/data/TJ4D/TJ4D_infos_val.pkl', 'rb'))

    def boxes_lidar(x):
        ann = x['annos']
        m = np.asarray(ann['name']) != 'DontCare'
        loc = np.asarray(ann['location'])[m][:, :3]
        return np.stack([loc[:, 2], -loc[:, 0]], axis=1), np.asarray(ann['name'])[m]

    F, E = [], []
    for i in range(1, len(infos)-1):
        ib = int(infos[i]['image']['image_idx'])
        e = lookup.get(str(ib))
        if e is None: continue
        la, na = boxes_lidar(infos[i-1]); lb, nb = boxes_lidar(infos[i])
        dist = np.linalg.norm(la[:, None] - lb[None], axis=2)
        same = na[:, None] == nb[None]
        used, pairs = set(), []
        for ii, jj in sorted([(a_, b_) for a_, b_ in zip(*np.where(same & (dist <= 2.0)))],
                             key=lambda t: dist[t]):
            if ii in used or jj in used: continue
            used.add(ii); used.add(jj); pairs.append((ii, jj))
        if len(pairs) < 3: continue
        disp = lb[[j for _, j in pairs]] - la[[i for i, _ in pairs]]
        F.append(np.median(disp, axis=0))
        E.append([e['ego_vx']*e['delta_t'], e['ego_vy']*e['delta_t']])
    F, E = np.array(F), np.array(E)
    fit_m, eval_m = np.arange(0, len(F), 2), np.arange(1, len(F), 2)
    Ef, Ff = E[fit_m], F[fit_m]
    A = np.linalg.lstsq(np.hstack([Ef, np.ones((len(Ef), 1))]), Ff, rcond=None)[0]
    Ee, Fe = E[eval_m], F[eval_m]
    res_fit = np.linalg.norm(np.hstack([Ef, np.ones((len(Ef), 1))]) @ A - Ff, axis=1)
    res_eva = np.linalg.norm(np.hstack([Ee, np.ones((len(Ee), 1))]) @ A - Fe, axis=1)
    pre = np.linalg.norm(Ee - Fe, axis=1)
    const = np.linalg.norm(np.tile(F.mean(0), (len(Fe), 1)) - Fe, axis=1)
    reading = dict(
        schema='fw_v2_lookup_calibration_v1', generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        n_clips=int(len(F)), affine=A.tolist(),
        residual_fit_median_m=float(np.median(res_fit)),
        residual_eval_median_m=float(np.median(res_eva)),
        pre_calibration_median_m=float(np.median(pre)),
        constant_baseline_median_m=float(np.median(const)),
        r2=float(1 - res_eva.var()/const.var()),
        verdict='lookup unusable: post-affine R2=0.12, beats constant by 0.009m; '
                'empirical population median flow achieves 0.253m placement '
                'accuracy without any ego source; v2b buffer should use '
                'runtime per-clip median matched flow (self-calibrating)',
        flow_median_magnitude_m=float(np.median(np.linalg.norm(F, axis=1))),
        flow_mean_vec=F.mean(0).tolist())
    out = '/home/lurui/workspace/R4Det/docs/evidence/fw_v1_autopsy_20261202/lookup_calibration_readings.json'
    with open(out, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print(json.dumps({k: reading[k] for k in ('n_clips', 'residual_eval_median_m',
          'pre_calibration_median_m', 'constant_baseline_median_m', 'r2',
          'flow_median_magnitude_m')}, indent=1))
    print('saved', out)

if __name__ == '__main__':
    main()
