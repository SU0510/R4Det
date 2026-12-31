#!/usr/bin/env python3
"""Read-only saved-prediction audit. No detector construction, source forward or training.

Official matcher/AP are reused verbatim. Counterfactuals are diagnostic only;
validation never selects a deployable gate/threshold or claims a new model AP.
"""
import argparse
import ast
import collections
import copy
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/data/lurui/work_dirs/box_query_v1_screen_paired_20261018')
CLASSES={'Car':0,'Truck':3}
POINTS=(0.10,0.25,0.50)


def load_api():
    import runpy
    from types import SimpleNamespace
    return SimpleNamespace(**runpy.run_path(str(ROOT/'tools/box_query.py')))


def load_attribute():
    path=ROOT/'me_rssm/sanity/probe_c_failure_enrichment.py'
    tree=ast.parse(path.read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='attribute_frame')
    scope={'NO_DETECTION':-10000000}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),scope)
    return scope['attribute_frame']


def lidar_locations(anno, info):
    transform=info['calib']['R0_rect']@info['calib']['Tr_velo_to_cam']
    return (np.c_[anno['location'],np.ones(len(anno['name']))]@np.linalg.inv(transform).T)[:,:3]


def slot_map(original, modified, info, tolerance=1.e-3):
    """Name/score/yaw are invariant; preserved LiDAR xy disambiguates score ties."""
    groups=collections.defaultdict(list)
    for j,key in enumerate(zip(original['name'],original['score'],original['rotation_y'])):
        groups[key].append(j)
    old_xyz,new_xyz=lidar_locations(original,info),lidar_locations(modified,info)
    result=np.full(len(modified['name']),-1,dtype=np.int64)
    for j,key in enumerate(zip(modified['name'],modified['score'],modified['rotation_y'])):
        candidates=groups.get(key,[])
        if not candidates:continue
        distances=np.linalg.norm(old_xyz[candidates,:2]-new_xyz[j,:2],axis=1)
        found=np.flatnonzero(distances<tolerance)
        if len(found)>1:raise RuntimeError('ambiguous preserved candidate identity')
        if len(found):result[j]=candidates[int(found[0])]
    matched=result[result>=0]
    if len(matched)!=len(set(matched.tolist())):raise RuntimeError('non-unique candidate identity')
    return result


def fixed_membership(original, modified, mapping, info, mode='full'):
    """Restore source evaluation slots; fallback source geometry for filtered slots.

    z/dims isolate physical LiDAR centre-z versus dimensions, not bottom-z.
    No DontCare/ignore/GT modification. This is not a deployable prediction set.
    """
    output=copy.deepcopy(original)
    new_indices=np.flatnonzero(mapping>=0)
    old_indices=mapping[new_indices]
    if mode=='full':
        for key in ('bbox','dimensions','location','alpha','rotation_y'):
            output[key][old_indices]=modified[key][new_indices]
    else:
        old_xyz=lidar_locations(original,info)
        new_xyz=lidar_locations(modified,info)
        old_h=original['dimensions'][old_indices,1]
        new_h=modified['dimensions'][new_indices,1]
        dz_centre=new_xyz[new_indices,2]+new_h/2-old_xyz[old_indices,2]-old_h/2
        xyz=old_xyz[old_indices].copy()
        if mode=='z':xyz[:,2]+=dz_centre
        elif mode=='dims':
            xyz[:,2]-=(new_h-old_h)/2
            output['dimensions'][old_indices]=modified['dimensions'][new_indices]
        else:raise ValueError(mode)
        transform=info['calib']['R0_rect']@info['calib']['Tr_velo_to_cam']
        output['location'][old_indices]=(np.c_[xyz,np.ones(len(xyz))]@transform.T)[:,:3]
    return output


def auc(labels,scores):
    labels=np.asarray(labels,dtype=bool);scores=np.asarray(scores,dtype=float)
    pos=int(labels.sum());neg=len(labels)-pos
    if not pos or not neg:return None
    order=np.argsort(scores,kind='stable');ranks=np.empty(len(scores),dtype=float)
    start=0
    while start<len(order):
        end=start+1
        while end<len(order) and scores[order[end]]==scores[order[start]]:end+=1
        ranks[order[start:end]]=(start+1+end)/2
        start=end
    return float((ranks[labels].sum()-pos*(pos+1)/2)/(pos*neg))


def prepare(ev,gt,dt,cls):
    return ev._prepare_data(gt,dt,CLASSES[cls],1)


def official_curve(ev,overlaps,data):
    gd,dd,ig,idt,dc,_,ngt=data
    threshold_scores=[]
    for i,overlap in enumerate(overlaps):
        result=ev.compute_statistics_jit(overlap,gd[i],dd[i],ig[i],idt[i],dc[i],2,.5,compute_fp=False)
        threshold_scores.extend(result[4].tolist())
    thresholds=np.asarray(ev.get_thresholds(np.asarray(threshold_scores),ngt))
    precision=np.zeros(41);recall=np.zeros(41);counts=[]
    for j,t in enumerate(thresholds):
        totals=np.zeros(3,dtype=np.int64)
        for i,overlap in enumerate(overlaps):
            totals+=np.asarray(ev.compute_statistics_jit(overlap,gd[i],dd[i],ig[i],idt[i],dc[i],2,.5,
                thresh=t,compute_fp=True)[:3],dtype=np.int64)
        tp,fp,fn=totals
        precision[j]=tp/(tp+fp) if tp+fp else 0
        recall[j]=tp/(tp+fn) if tp+fn else 0
        counts.append(dict(score=float(t),tp=int(tp),fp=int(fp),fn=int(fn)))
    for j in range(len(thresholds)):
        precision[j]=precision[j:len(thresholds)].max()
        recall[j]=recall[j:len(thresholds)].max()
    # Intentionally retain this repository's get_mAP (41 stored points / 40).
    return dict(ap=float(ev.get_mAP(precision)),precision=precision.tolist(),recall=recall.tolist(),counts=counts)


def attributes(ev,attribute,overlaps,data,score):
    gd,dd,ig,idt,dc,_,_=data
    result=[]
    for i,overlap in enumerate(overlaps):
        got=attribute(overlap,gd[i],dd[i],ig[i],idt[i],.5,score)
        official=ev.compute_statistics_jit(overlap,gd[i],dd[i],ig[i],idt[i],dc[i],2,.5,thresh=score,compute_fp=True)
        if tuple(got[k] for k in ('tp','fp','fn'))!=tuple(int(x) for x in official[:3]):
            raise RuntimeError('attribution mismatch at frame %d'%i)
        result.append(got)
    return result


def transitions(before,after,old_dt,new_dt,maps,gt,score):
    totals=collections.Counter();events=[]
    for i,(old,new) in enumerate(zip(before,after)):
        for key in ('tp','fp','fn'):
            totals['old_'+key]+=old[key];totals['new_'+key]+=new[key]
        inverse={int(a):b for b,a in enumerate(maps[i]) if a>=0}
        for a,b in zip(old['flags'],new['flags']):
            if a['status']=='tp' and b['status']=='fn':kind='damaged'
            elif a['status']=='fn' and b['status']=='tp':kind='repaired'
            else:continue
            totals[kind]+=1
            selected=a if kind=='damaged' else b
            original_slot=a.get('dt')
            retained=original_slot in inverse if original_slot is not None else None
            if kind=='damaged':totals['damage_retained' if retained else 'damage_filtered_out']+=1
            loc=gt[i]['location'][a['gt']]
            distance=float(np.linalg.norm(loc));bucket='le50' if distance<=50 else '50_70'
            totals[kind+'_'+bucket]+=1
            points=int(gt[i].get('num_points_in_gt',np.full(len(gt[i]['name']),-1))[a['gt']])
            totals[kind+('_pts0' if points==0 else '_pts1_9' if 0<points<10 else '_pts10plus' if points>=10 else '_pts_unknown')]+=1
            events.append(dict(frame=i,gt=a['gt'],kind=kind,score=selected['score'],range=distance,
                points=points,old_slot=original_slot,new_slot=b.get('dt'),original_slot_retained=retained))
    totals['net_tp']=totals['new_tp']-totals['old_tp']
    totals['net_fp']=totals['new_fp']-totals['old_fp']
    return dict(score=score,counts=dict(totals),events=events)


def calibration(api,plan,out):
    import torch
    core=api.standalone('reader');screen=api.standalone('screen')
    saved=torch.load(BASE/'screen_parallel/screen_epoch_16.pth',map_location='cpu')
    if saved['plan_sha256']!=api.protocol.sha256(ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json'):
        raise RuntimeError('calibration checkpoint plan mismatch')
    manifest=api.protocol.read_json(BASE/'screen_cache/manifest.json')
    if api.protocol.sha256(BASE/'screen_cache/manifest.json')!=saved['cache_sha256']:
        raise RuntimeError('calibration cache manifest changed')
    split=api.protocol.read_json(ROOT/plan['split_file']);by={x['index']:x for x in manifest['files']}
    readers={};records={a:{c:[] for c in (2,3)} for a in ('image','both')}
    for a in records:
        reader=core.BoxQueryReader(**plan['reader']).cuda();reader.load_state_dict(saved['readers'][a]);reader.eval()
        reader.use_image=True;reader.use_radar=a=='both';readers[a]=reader
    with torch.no_grad():
        for index in split['screen_calibration']:
            item=by[index];file=BASE/'screen_cache'/item['path']
            if api.protocol.sha256(file)!=item['sha256']:raise RuntimeError('calibration shard changed')
            record=api.load_record(BASE/'screen_cache',item)
            inputs=screen.record_inputs(record,api.to_device(record['observation'],'cuda'),'cuda')
            boxes,scores,labels,obs,gt,gtlabels=inputs
            if len(boxes)==0 or len(gt)==0:continue
            bev=core.overlaps(boxes,gt,three_d=False);same=labels[:,None]==gtlabels[None]
            old_iou=core.overlaps(boxes,gt).masked_fill(~same,0)
            assigned_bev=bev.masked_fill(~same,-1).argmax(-1)
            best_old=old_iou.max(-1).values
            for arm,reader in readers.items():
                result=reader(*inputs[:4]);new_iou=core.overlaps(result['boxes'],gt).masked_fill(~same,0)
                best_new=new_iou.max(-1).values
                qdelta=result['refined_quality']-result['original_quality']
                dz=(core.box_centres(result['boxes'])[:,2]-core.box_centres(boxes)[:,2])/boxes[:,5]
                dims=(result['boxes'][:,3:6]/boxes[:,3:6]).log().abs().max(-1).values
                for j in range(len(boxes)):
                    cls=int(labels[j]);old=float(best_old[j]);new=float(best_new[j]);bevid=int(assigned_bev[j])
                    records[arm][cls].append(dict(old=old,new=new,score=float(scores[j]),quality_delta=float(qdelta[j]),
                        abs_dz=abs(float(dz[j])),abs_dims=float(dims[j]),positive=bool(same[j,bevid] and bev[j,bevid]>=.15),
                        original_tp=old>.5,damage=old>.5 and new<=.5,repair=old<=.5 and new>.5,
                        assignment_disagrees_with_best3d=old>.5 and int(old_iou[j].argmax())!=bevid))
    summary={}
    for arm,classes in records.items():
        summary[arm]={}
        for cls,rows in classes.items():
            originals=[r for r in rows if r['original_tp']]
            eligible=[r for r in rows if r['damage'] or r['repair']]
            summary[arm][str(cls)]=dict(n=len(rows),original_tp=len(originals),damage=sum(r['damage'] for r in rows),
                repair=sum(r['repair'] for r in rows),positive=sum(r['positive'] for r in rows),
                original_tp_bev_assignment_disagreement=sum(r['assignment_disagrees_with_best3d'] for r in rows),
                quality_repair_vs_damage_auc=auc([r['repair'] for r in eligible],[r['quality_delta'] for r in eligible]),
                existing_quality_accepts_damage=sum(r['damage'] and r['quality_delta']>0 for r in rows),
                existing_quality_accepts_repair=sum(r['repair'] and r['quality_delta']>0 for r in rows),
                damage_auc_on_original_tp={field:auc([r['damage'] for r in originals],[r[field] for r in originals])
                    for field in ('score','quality_delta','abs_dz','abs_dims')})
    api.protocol.write_json(out/'calibration.json',dict(summary=summary,records=records,frames=len(split['screen_calibration']),
        caveat='Train-calibration candidate best-IoU proxy, NOT official matching/AP or held-out learned gate; no fitted classifier.'))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=6);args=parser.parse_args();os.chdir(ROOT)
    if args.out.exists():raise RuntimeError('output exists; no overwrite')
    api=load_api();api.gpu_guard(args.gpu);api.seed_all(20261018)
    import mmdet3d.core.evaluation.kitti_utils.eval as ev
    plan=api.protocol.read_json(ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json');api.protocol.verify_inputs(plan)
    args.out.mkdir(parents=True);started=time.time();attribute=load_attribute()
    infos=pickle.loads((ROOT/'data/TJ4D/TJ4D_infos_val.pkl').read_bytes());gt=[copy.deepcopy(i['annos']) for i in infos]
    original=pickle.loads((BASE/'screen_parallel/S_ep16_basepts_bbox.pkl').read_bytes())
    overlap0=ev.calculate_iou_partly(original,gt,2,num_parts=200)[0]
    source={};report=dict(purpose='read-only diagnostic; not new model performance or training',
        base_plan_sha256=api.protocol.sha256(ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json'),
        script_sha256=api.protocol.sha256(Path(__file__)),source_forward_calls=0,optimizer_steps=0,cases={})
    baseline=api.protocol.read_json(BASE/'screen_parallel/baseline_ap.json')
    for cls in CLASSES:
        data=prepare(ev,gt,original,cls);curve=official_curve(ev,overlap0,data)
        expected=baseline['pts_bbox/KITTI/'+cls+'_3D_moderate_strict']
        if abs(curve['ap']-expected)>0.00006:raise RuntimeError('source official AP mismatch %s %.8f != %.8f'%(cls,curve['ap'],expected))
        source[cls]=dict(curve=curve,data=data,attrs={t:attributes(ev,attribute,overlap0,data,t) for t in POINTS})
    report['source_ap']={c:v['curve'] for c,v in source.items()};api.protocol.write_json(args.out/'report.json',report)
    fullcurve=api.protocol.read_json(BASE/'screen_parallel/curve.json')
    for epoch in range(12,17):
        directory=BASE/('screen' if epoch==12 else 'screen_parallel')
        for arm in ('image','both'):
            path=directory/('S_ep%d_%s_geometrypts_bbox.pkl'%(epoch,arm));modified=pickle.loads(path.read_bytes())
            maps=[slot_map(a,b,info) for a,b,info in zip(original,modified,infos)]
            counters={c:dict(old=0,new=0,added=0,removed=0,added_ge025=0,removed_ge025=0) for c in CLASSES}
            for old,new,mapping in zip(original,modified,maps):
                retained=set(mapping[mapping>=0].tolist())
                for c in CLASSES:
                    oldmask=old['name']==c;newmask=new['name']==c
                    added=newmask&(mapping<0);removed=oldmask&~np.isin(np.arange(len(oldmask)),list(retained))
                    for key,val in dict(old=oldmask.sum(),new=newmask.sum(),added=added.sum(),removed=removed.sum(),
                        added_ge025=(added&(new['score']>=.25)).sum(),removed_ge025=(removed&(old['score']>=.25)).sum()).items():counters[c][key]+=int(val)
            cases={'actual':modified,'fixed_membership':[fixed_membership(a,b,m,i) for a,b,m,i in zip(original,modified,maps,infos)]}
            if epoch==16:
                for mode in ('z','dims'):cases['fixed_'+mode]=[fixed_membership(a,b,m,i,mode) for a,b,m,i in zip(original,modified,maps,infos)]
            arm_report=dict(path=str(path),sha256=api.protocol.sha256(path),selection=counters,variants={})
            for case,dt in cases.items():
                overlaps=ev.calculate_iou_partly(dt,gt,2,num_parts=200)[0];case_report={}
                for cls in CLASSES:
                    data=prepare(ev,gt,dt,cls);curve=official_curve(ev,overlaps,data);result=dict(curve=curve)
                    if case=='actual':
                        expected=fullcurve[epoch-1]['metrics'][arm]['geometry']['pts_bbox/KITTI/'+cls+'_3D_moderate_strict']
                        if abs(curve['ap']-expected)>0.00006:raise RuntimeError('reader official AP mismatch')
                        result['transitions']={str(t):transitions(source[cls]['attrs'][t],attributes(ev,attribute,overlaps,data,t),original,dt,maps,gt,t) for t in POINTS}
                    case_report[cls]=result
                arm_report['variants'][case]=case_report
                print('audit',epoch,arm,case,{c:round(r['curve']['ap'],5) for c,r in case_report.items()},flush=True)
            report['cases']['%d_%s'%(epoch,arm)]=arm_report;report['seconds']=time.time()-started
            api.protocol.write_json(args.out/'report.json',report)
    report['calibration']=calibration(api,plan,args.out);report['seconds']=time.time()-started
    report['input_sha256']={str(ROOT/'data/TJ4D/TJ4D_infos_val.pkl'):api.protocol.sha256(ROOT/'data/TJ4D/TJ4D_infos_val.pkl'),
        str(ROOT/'mmdet3d/core/evaluation/kitti_utils/eval.py'):api.protocol.sha256(ROOT/'mmdet3d/core/evaluation/kitti_utils/eval.py'),
        str(ROOT/'me_rssm/sanity/probe_c_failure_enrichment.py'):api.protocol.sha256(ROOT/'me_rssm/sanity/probe_c_failure_enrichment.py'),
        str(BASE/'screen_parallel/S_ep16_basepts_bbox.pkl'):api.protocol.sha256(BASE/'screen_parallel/S_ep16_basepts_bbox.pkl')}
    api.protocol.write_json(args.out/'report.json',report)
    api.protocol.write_json(args.out/'FINISHED.json',dict(exit_ok=True,seconds=report['seconds'],source_forward_calls=0,optimizer_steps=0))
    print('audit complete',report['seconds'],flush=True)


if __name__=='__main__':main()
