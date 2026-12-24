#!/usr/bin/env python3
"""Exploratory class-complementary readout; saved KITTI boxes only.

Car = earlier image geometry, original scores. Truck = new source-only quality
scores, original boxes. Ped/Cyc = untouched source. Chosen after component val:
NOT independent confirmation, and NOT an interaction gain from joint training.
"""
import argparse
from pathlib import Path
import pickle
import sys
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import audit_box_query_screen as audit


def merge(car,rest):
    if set(car)!=set(rest):raise RuntimeError('annotation schemas differ')
    a=car['name']=='Car';b=rest['name']!='Car'
    return {key:np.concatenate((car[key][a],rest[key][b]),axis=0) for key in car}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--rank',type=int,choices=(0,1,2));args=parser.parse_args()
    api=audit.load_api()
    if args.rank is None:
        if args.out.exists():raise RuntimeError('refuse overwrite')
        args.out.mkdir(parents=True);jobs=[];handles=[]
        for rank in range(3):
            handle=(args.out/('rank%d.log'%rank)).open('w');handles.append(handle)
            jobs.append(subprocess.Popen(['rtk','proxy',sys.executable,str(Path(__file__).resolve()),'--out',str(args.out),'--rank',str(rank)],stdout=handle,stderr=subprocess.STDOUT))
        if any(p.wait() for p in jobs):raise RuntimeError('official composite evaluation failed')
        for handle in handles:handle.close()
        curve=[api.protocol.read_json(args.out/('epoch_%d.json'%e)) for e in range(12,17)]
        mean={k:sum(r['metrics'][k] for r in curve)/5 for k in curve[0]['metrics']}
        peak=max(curve,key=lambda r:api.main_ap(r['metrics']))
        baseline=api.protocol.read_json(Path('/data/lurui/work_dirs/tj4d_quality_fullval_20261018/source_ap.json'))
        api.protocol.write_json(args.out/'curve.json',curve)
        api.protocol.write_json(args.out/'summary.json',dict(window=[12,16],n=5,window_metrics=mean,
            overall_delta=api.main_ap(mean)-api.main_ap(baseline),all_recorded_peak=dict(epoch=peak['epoch'],value=api.main_ap(peak['metrics'])),
            best_saved=dict(epoch=peak['epoch'],value=api.main_ap(peak['metrics'])),source=baseline,
            caveat='Post-hoc complementary class routing, not independent validation or joint end-to-end training. +2 effect gate still applies.'))
        api.protocol.write_json(args.out/'FINISHED.json',dict(exit_ok=True,source_forward_calls=0,optimizer_steps=0))
        return
    api.gpu_guard(5+args.rank);api.seed_all(20261018)
    from mmdet3d.core.evaluation import kitti_eval
    gt=[i['annos'] for i in pickle.loads((ROOT/'data/TJ4D/TJ4D_infos_val.pkl').read_bytes())]
    original=Path('/data/lurui/work_dirs/box_query_v1_screen_paired_20261018')
    quality=Path('/data/lurui/work_dirs/tj4d_quality_fullval_20261018')
    oldcurve=api.protocol.read_json(original/'screen_parallel/curve.json')
    for epoch in list(range(12,17))[args.rank::3]:
        cp=original/('screen' if epoch==12 else 'screen_parallel')/('S_ep%d_image_geometrypts_bbox.pkl'%epoch)
        qp=quality/('source_only_%dpts_bbox.pkl'%epoch)
        cars=pickle.loads(cp.read_bytes());rest=pickle.loads(qp.read_bytes())
        if len(cars)!=len(gt) or len(rest)!=len(gt):raise RuntimeError('incomplete input coverage')
        combined=[merge(a,b) for a,b in zip(cars,rest)]
        (args.out/('epoch_%d.pkl'%epoch)).write_bytes(pickle.dumps(combined))
        _,raw=kitti_eval(gt,combined,['Pedestrian','Cyclist','Car','Truck'],eval_types=['bbox','bev','3d'])
        metrics={'pts_bbox/'+k:float('%.4f'%v) for k,v in raw.items()}
        car_metrics=oldcurve[epoch-1]['metrics']['image']['geometry'];rest_metrics=api.protocol.read_json(quality/('source_only_%d_ap.json'%epoch))
        for key,value in metrics.items():
            if '/Overall_' in key:continue
            expected=car_metrics[key] if '/Car_' in key else rest_metrics[key]
            if value!=expected:raise RuntimeError('per-class independence mismatch '+key)
        api.protocol.write_json(args.out/('epoch_%d.json'%epoch),dict(epoch=epoch,metrics=metrics,
            car_input_sha256=api.protocol.sha256(cp),truck_input_sha256=api.protocol.sha256(qp),per_class_identity_verified=True))
        print('AP',epoch,api.main_ap(metrics),flush=True)


if __name__=='__main__':main()
