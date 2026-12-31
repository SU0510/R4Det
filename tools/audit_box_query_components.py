#!/usr/bin/env python3
"""Extend the saved-prediction audit to all five centre-z/dimension diagnostics."""
import argparse
import copy
from pathlib import Path
import pickle
import time

import audit_box_query_screen as audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=6)
    args=parser.parse_args()
    if args.out.exists():raise RuntimeError('output exists; no overwrite')
    api=audit.load_api();api.gpu_guard(args.gpu)
    import mmdet3d.core.evaluation.kitti_utils.eval as ev
    prior=api.protocol.read_json(args.audit/'report.json')
    if not api.protocol.read_json(args.audit/'FINISHED.json')['exit_ok']:raise RuntimeError('parent audit incomplete')
    for path,digest in prior['input_sha256'].items():
        if api.protocol.sha256(path)!=digest:raise RuntimeError('parent audit input changed: '+path)
    infos=pickle.loads((audit.ROOT/'data/TJ4D/TJ4D_infos_val.pkl').read_bytes())
    gt=[copy.deepcopy(i['annos']) for i in infos]
    original=pickle.loads((audit.BASE/'screen_parallel/S_ep16_basepts_bbox.pkl').read_bytes())
    report=dict(parent_report_sha256=api.protocol.sha256(args.audit/'report.json'),
        script_sha256=api.protocol.sha256(Path(__file__)),source_forward_calls=0,optimizer_steps=0,cases={},
        caveat='Fixed source evaluation membership with source fallback; GT-free recombination of learned coordinates. Diagnostic only; not a trained model or strict component-causal ablation.')
    started=time.time()
    for epoch in range(12,17):
        directory=audit.BASE/('screen' if epoch==12 else 'screen_parallel')
        for arm in ('image','both'):
            path=directory/('S_ep%d_%s_geometrypts_bbox.pkl'%(epoch,arm))
            if api.protocol.sha256(path)!=prior['cases']['%d_%s'%(epoch,arm)]['sha256']:raise RuntimeError('parent prediction changed')
            modified=pickle.loads(path.read_bytes());maps=[audit.slot_map(a,b,i) for a,b,i in zip(original,modified,infos)]
            cases={}
            for mode in ('z','dims'):
                dt=[audit.fixed_membership(a,b,m,i,mode) for a,b,m,i in zip(original,modified,maps,infos)]
                overlaps=ev.calculate_iou_partly(dt,gt,2,num_parts=200)[0]
                cases[mode]={cls:audit.official_curve(ev,overlaps,audit.prepare(ev,gt,dt,cls)) for cls in audit.CLASSES}
                print(epoch,arm,mode,{cls:round(v['ap'],5) for cls,v in cases[mode].items()},flush=True)
            report['cases']['%d_%s'%(epoch,arm)]=cases
            api.protocol.write_json(args.out,report)
    report['seconds']=time.time()-started
    api.protocol.write_json(args.out,report)
    print('component audit complete',report['seconds'],flush=True)


if __name__=='__main__':main()
