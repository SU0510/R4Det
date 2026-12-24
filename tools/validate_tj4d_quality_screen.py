#!/usr/bin/env python3
"""Frozen score-only full validation; 3 shards share source for all 10 heads.

Primary = augmented quality, geometric-mean scoring fixed before full-val.
No box/label/raw-slot changes; parent geometry gates remain failed. This is a
separate ranking experiment, never a promotion of the rejected geometry path.
"""
import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import screen_tj4d_hypothesis_verifier as base


def worker(args,plan):
    api=base.audit.load_api();api.gpu_guard(5+args.worker);api.seed_all(20261018);hp=base.module()
    source_plan=api.protocol.read_json(ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json')
    models={}
    for arm in ('augmented','source_only'):
        for epoch in range(12,17):
            checkpoint=torch.load(Path(plan[arm])/('epoch_%d.pth'%epoch),map_location='cpu')
            model=hp.HypothesisVerifier().cuda()
            model.load_state_dict(checkpoint['model'] if arm=='augmented' else checkpoint['models']['evidence'])
            models['%s_%d'%(arm,epoch)]=model.eval()
    source,_=api.source_model(source_plan,args.out/('source_rank%d'%args.worker),cuda=True);source.eval()
    dataset=api.dataset_for(source_plan,'val')
    reference=torch.load(Path(plan['reference']),map_location='cpu')
    result={key:[] for key in models};indices=list(range(args.worker,len(dataset),3));started=time.time()
    with torch.no_grad():
        for step,index in enumerate(indices):
            data=api.batch_for(dataset,index);prediction,observed=api.observe(source,data)
            record=api.sample_record(dataset,index,prediction,data=data)
            if not all(torch.equal(record[k],reference[index][k]) for k in ('boxes','scores','labels')):
                raise RuntimeError('source replay differs at frame %d'%index)
            obs=dict(bev=observed['bev'][0].detach().half().float(),
                img_feats=[f[0].detach().half().float() for f in observed['img_feats']],
                points=observed['points'][0].detach().float(),lidar2img=observed['lidar2img'][0].detach().float(),image_hw=observed['image_hw'])
            mask=(record['labels']==2)|(record['labels']==3)
            features=hp.extract_evidence(record['boxes'][mask].cuda(),record['scores'][mask].cuda(),record['labels'][mask].cuda(),obs,plan['templates_camera_lhw'])
            for key,model in models.items():
                scores=record['scores'].clone()
                if int(mask.sum()):
                    _,quality=model(features)
                    scores[mask]=(record['scores'][mask].cuda()*quality[:,0].sigmoid()).sqrt().cpu()
                if not torch.equal(scores[~mask],record['scores'][~mask]):raise RuntimeError('protected scores changed')
                result[key].append(scores)
            if step%100==0:print('rank',args.worker,'frame',step,'/',len(indices),'seconds',time.time()-started,flush=True)
    if api.tensor_digest(source)!=source_plan['expected_source_parameter_sha256']:raise RuntimeError('source modified')
    torch.save(dict(indices=indices,scores=result,seconds=time.time()-started),args.out/('rank%d.pt'%args.worker))


def evaluate_worker(args,plan):
    api=base.audit.load_api();api.gpu_guard(5+args.evaluate);api.seed_all(20261018)
    source_plan=api.protocol.read_json(ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json')
    dataset=api.dataset_for(source_plan,'val');reference=torch.load(plan['reference'],map_location='cpu')
    merged=torch.load(args.out/'scores.pt',map_location='cpu')
    keys=['source']+sorted(merged)
    for key in keys[args.evaluate::3]:
        records=reference if key=='source' else [dict(r,scores=s) for r,s in zip(reference,merged[key])]
        metrics=api.evaluate(dataset,api.official_predictions(records),args.out/key)
        api.protocol.write_json(args.out/(key+'_ap.json'),metrics)
        print('AP',key,api.main_ap(metrics),flush=True)


def launch(args,flag):
    handles=[];jobs=[]
    try:
        for rank in range(3):
            handle=(args.out/('%s%d.log'%(flag,rank))).open('w');handles.append(handle)
            jobs.append(subprocess.Popen(['rtk','proxy',sys.executable,str(Path(__file__).resolve()),'--plan',str(args.plan),
                '--out',str(args.out),'--'+flag,str(rank)],stdout=handle,stderr=subprocess.STDOUT))
        codes=[p.wait() for p in jobs]
        if any(codes):raise RuntimeError('%s worker failed: %r'%(flag,codes))
    finally:
        for p in jobs:
            if p.poll() is None:p.terminate();p.wait()
        for handle in handles:handle.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--worker',type=int,choices=(0,1,2))
    parser.add_argument('--evaluate',type=int,choices=(0,1,2));args=parser.parse_args();os.chdir(ROOT)
    api=base.audit.load_api();plan=api.protocol.read_json(args.plan)
    for path,digest in plan['sha256'].items():
        if api.protocol.sha256(Path(path))!=digest:raise RuntimeError('registered input changed: '+path)
    if args.worker is not None:return worker(args,plan)
    if args.evaluate is not None:return evaluate_worker(args,plan)
    if args.out.exists():raise RuntimeError('refuse overwrite')
    args.out.mkdir(parents=True);started=time.time();api.protocol.write_json(args.out/'plan.json',plan)
    launch(args,'worker');parts=[torch.load(args.out/('rank%d.pt'%r),map_location='cpu') for r in range(3)]
    count=len(torch.load(plan['reference'],map_location='cpu'));ordered={}
    for rank,part in enumerate(parts):
        if part['indices']!=list(range(rank,count,3)):raise RuntimeError('shard order/coverage mismatch')
        for n,index in enumerate(part['indices']):
            if index in ordered:raise RuntimeError('duplicate frame')
            ordered[index]=(rank,n)
    if sorted(ordered)!=list(range(count)):raise RuntimeError('incomplete frames')
    scores={key:[parts[ordered[i][0]]['scores'][key][ordered[i][1]] for i in range(count)] for key in parts[0]['scores']}
    torch.save(scores,args.out/'scores.pt');del parts,scores
    time.sleep(2)  # let completed forward workers release CUDA contexts/util samples
    launch(args,'evaluate')
    baseline=api.protocol.read_json(args.out/'source_ap.json')
    if abs(api.main_ap(baseline)-42.1288)>.0002:raise RuntimeError('source AP replay mismatch')
    curve=[]
    for epoch in range(12,17):
        curve.append(dict(epoch=epoch,metrics={arm:api.protocol.read_json(args.out/('%s_%d_ap.json'%(arm,epoch))) for arm in ('augmented','source_only')}))
    summary={}
    for arm in ('augmented','source_only'):
        mean={key:sum(r['metrics'][arm][key] for r in curve)/5 for key in baseline}
        peak=max(curve,key=lambda r:api.main_ap(r['metrics'][arm]))
        summary[arm]=dict(window=[12,16],n=5,window_metrics=mean,overall_delta=api.main_ap(mean)-api.main_ap(baseline),
            all_recorded_peak=dict(epoch=peak['epoch'],value=api.main_ap(peak['metrics'][arm])),best_saved=dict(epoch=peak['epoch'],value=api.main_ap(peak['metrics'][arm])))
    api.protocol.write_json(args.out/'curve.json',curve)
    api.protocol.write_json(args.out/'summary.json',dict(arms=summary,source=baseline,seconds=time.time()-started,
        caveat='Exploratory single-source frozen quality screen, not independent seed/full-detector training or RSSM contribution. All boxes/labels/protected scores fixed.'))
    api.protocol.write_json(args.out/'FINISHED.json',dict(exit_ok=True,seconds=time.time()-started))
    print('DONE', {a:(r['window_metrics']['pts_bbox/KITTI/Overall_3D_moderate'],r['overall_delta']) for a,r in summary.items()},flush=True)


if __name__=='__main__':main()
