#!/usr/bin/env python3
"""Bounded cached hypothesis screen. No source forward or full training.

Both arms use identical cached candidates/targets, model shape, seed, sampled
objects and optimizer steps. Geometry-only control omits BOTH image and BEV
input; this is an evidence-availability control, not a parameter-count match.
Calibration is proxy diagnosis, never official AP or a promotion guarantee.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import audit_box_query_screen as audit


def module():
    path = ROOT/'me_rssm/box_query/hypothesis.py'
    spec = importlib.util.spec_from_file_location('_box_hypothesis_screen', path, submodule_search_locations=[str(path.parent)])
    result = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = result
    spec.loader.exec_module(result)
    return result


def prepare(api, hp, plan, out):
    cache = Path(plan['source_cache'])
    manifest = api.protocol.read_json(cache/'manifest.json')
    by_index = {r['index']: r for r in manifest['files']}
    split = api.protocol.read_json(ROOT/plan['split_file'])
    templates = plan['templates_camera_lhw']
    files = []
    for index in sorted(split['screen_fit'] + split['screen_calibration']):
        destination=out/'cache'/('%06d.pt'%index)
        if destination.exists():
            saved=torch.load(destination,map_location='cpu')
            if saved['index']!=index or saved['original']['sample_id']!=by_index[index]['sample_id']:
                raise RuntimeError('reused cache identity mismatch')
            if saved['image'].shape[1:]!=(21,1536) or saved['geometry'].shape[1:]!=(21,19):
                raise RuntimeError('reused cache schema mismatch')
            files.append(dict(index=index,path=destination.name,role='fit' if index in split['screen_fit'] else 'calibration'))
            continue
        record = api.load_record(cache, by_index[index])
        mask = (record['labels']==2) | (record['labels']==3)
        boxes, scores, labels = [record[key][mask].cuda() for key in ('boxes','scores','labels')]
        obs = api.to_device(record['observation'],'cuda')
        features = hp.extract_evidence(boxes.float(), scores.float(), labels, obs, templates)
        iou, teacher = hp.targets(features['candidates'], labels, record['gt_boxes'].cuda(), record['gt_labels'].cuda())
        features.update(iou=iou, teacher=teacher, index=index, gt_boxes=record['gt_boxes'], gt_labels=record['gt_labels'],
                        original={key:record[key] for key in ('index','sample_id','boxes','scores','labels')})
        features = {k: (v.detach().cpu().half() if k in ('image','bev') else v.detach().cpu()) if torch.is_tensor(v) else v for k,v in features.items()}
        destination=out/'cache'/('%06d.pt'%index)
        torch.save(features,destination)
        files.append(dict(index=index,path=destination.name,role='fit' if index in split['screen_fit'] else 'calibration'))
        if len(files)%50==0:
            print('cache',len(files),'/',len(by_index),flush=True)
    api.protocol.write_json(out/'cache/manifest.json',dict(plan_sha256=api.protocol.sha256(ROOT/plan['plan_file']),files=files,
        input_manifest_sha256=api.protocol.sha256(cache/'manifest.json'), no_source_forward=True))
    return files


def concatenate(records):
    keys=('image','geometry','bev','candidates','scores','labels','iou','teacher')
    return {k:torch.cat([r[k] for r in records]) for k in keys}


def gather(data,index):
    return {k:v[index].cuda().float() if k in ('image','geometry','bev','candidates','scores','iou') else v[index].cuda() for k,v in data.items()}


def calibration(hp,model,data,geometry_only,batch_size):
    output={}
    pieces=[]
    with torch.no_grad():
        for start in range(0,len(data['labels']),batch_size):
            b=gather(data,slice(start,start+batch_size))
            selection,quality=model(b,geometry_only=geometry_only)
            chosen=selection.argmax(-1)
            row=torch.arange(len(chosen),device=chosen.device)
            pieces.append((chosen.cpu(),b['iou'][row,chosen].cpu(),quality.sigmoid().cpu()))
    chosen=torch.cat([p[0] for p in pieces]);after=torch.cat([p[1] for p in pieces]);before=data['iou'][:,0]
    for cls,name in ((2,'Car'),(3,'Truck')):
        output[name]={}
        for threshold in (0.,.1,.25,.5):
            mask=(data['labels']==cls)&(data['scores']>=threshold)
            repair=mask&(before<=.5)&(after>.5)
            damage=mask&(before>.5)&(after<=.5)
            output[name][str(threshold)]=dict(candidates=int(mask.sum()),original_tp=int((mask&(before>.5)).sum()),
                repair=int(repair.sum()),damage=int(damage.sum()),net=int(repair.sum()-damage.sum()),
                changed=int((mask&(chosen!=0)).sum()),teacher_repair=int((mask&(data['teacher']!=0)).sum()))
    return output, chosen, torch.cat([p[2] for p in pieces])


def official_calibration(api, hp, dataset, originals, data, chosen, probability, baseline=None):
    import copy
    import contextlib
    import io
    import mmdet3d.core.evaluation.kitti_utils.eval as ev
    truth=[copy.deepcopy(i['annos']) for i in dataset.data_infos]
    result={}
    for mode in ('source',) if baseline is None else ('geometry','score','joint'):
        predictions=[];offset=0
        for old in originals:
            new={k:v.clone() if torch.is_tensor(v) else v for k,v in old.items()}
            mask=(old['labels']==2)|(old['labels']==3);n=int(mask.sum())
            selected=chosen[offset:offset+n] if mode in ('geometry','joint') else torch.zeros(n,dtype=torch.long)
            row=torch.arange(n);candidate=data['candidates'][offset:offset+n]
            if mode in ('geometry','joint'):new['boxes'][mask]=candidate[row,selected]
            if mode in ('score','joint'):new['scores'][mask]=(old['scores'][mask]*probability[offset:offset+n][row,selected]).sqrt()
            predictions.append(new);offset+=n
        with contextlib.redirect_stdout(io.StringIO()):
            dt=dataset.bbox2result_kitti([r['pts_bbox'] for r in api.official_predictions(predictions)],dataset.CLASSES)
        overlap=ev.calculate_iou_partly(dt,truth,2,num_parts=40)[0]
        scores={cls:audit.official_curve(ev,overlap,audit.prepare(ev,truth,dt,cls))['ap'] for cls in ('Car','Truck')}
        result[mode]=scores
        if baseline is not None:
            scores['implied_overall_delta']=sum(scores[c]-baseline[c] for c in ('Car','Truck'))/4
    return result


def fit(api,hp,plan,out,files):
    fit_records=[torch.load(out/'cache'/f['path'],map_location='cpu') for f in files if f['role']=='fit']
    cal_records=[torch.load(out/'cache'/f['path'],map_location='cpu') for f in files if f['role']=='calibration']
    train=concatenate(fit_records);cal=concatenate(cal_records)
    originals=[r['original'] for r in cal_records]
    indices=[r['index'] for r in cal_records]
    del fit_records,cal_records
    source_plan=api.protocol.read_json(ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json')
    dataset=api.dataset_for(source_plan,'train')
    dataset.data_infos=[dataset.data_infos[i] for i in indices]
    baseline=official_calibration(api,hp,dataset,originals,cal,None,None)['source']
    api.protocol.write_json(out/'calibration_source_ap.json',baseline)
    api.seed_all(plan['seed'])
    common=hp.HypothesisVerifier()
    models={arm:hp.HypothesisVerifier().cuda() for arm in ('evidence','geometry_only')}
    for model in models.values():model.load_state_dict(common.state_dict())
    optimizers={arm:torch.optim.AdamW(m.parameters(),lr=plan['lr'],weight_decay=.01) for arm,m in models.items()}
    # Four score strata per class, with equal draw mass for every nonempty cell.
    bins=torch.bucketize(train['scores'],torch.tensor([.01,.1,.25]))
    group=train['labels']*4+bins
    _,inverse,counts=group.unique(return_inverse=True,return_counts=True)
    weights=1./counts[inverse].double()
    generator=torch.Generator().manual_seed(plan['seed'])
    curve=[];started=time.time()
    population={name:dict(objects=int((train['labels']==cls).sum()),teacher_repairs=int(((train['labels']==cls)&(train['teacher']!=0)).sum())) for cls,name in ((2,'Car'),(3,'Truck'))}
    api.protocol.write_json(out/'population.json',dict(train=population,fit_objects=len(train['labels']),calibration_objects=len(cal['labels']),
        score_stratum_counts={str(int(g)):int((group==g).sum()) for g in group.unique()}))
    for epoch in range(1,plan['epochs']+1):
        order=torch.multinomial(weights,len(weights),replacement=True,generator=generator)
        losses={arm:0. for arm in models};steps=0
        for model in models.values():model.train()
        for start in range(0,len(order),plan['batch_size']):
            b=gather(train,order[start:start+plan['batch_size']]);steps+=1
            for arm,model in models.items():
                optimizers[arm].zero_grad(set_to_none=True)
                selection,quality=model(b,geometry_only=arm=='geometry_only')
                loss=hp.verifier_loss(selection,quality,b['iou'],b['teacher'])
                if not torch.isfinite(loss):raise RuntimeError('nonfinite verifier loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                if not torch.isfinite(norm):raise RuntimeError('nonfinite verifier gradients')
                optimizers[arm].step();losses[arm]+=float(loss.detach())
        row=dict(epoch=epoch,steps=steps,fit_loss={a:v/steps for a,v in losses.items()},calibration={},calibration_official_ap={},seconds=time.time()-started)
        for arm,model in models.items():
            model.eval();proxy,chosen,probability=calibration(hp,model,cal,arm=='geometry_only',plan['batch_size'])
            row['calibration'][arm]=proxy
            if epoch>=12:
                row['calibration_official_ap'][arm]=official_calibration(api,hp,dataset,originals,cal,chosen,probability,baseline)
        curve.append(row);api.protocol.write_json(out/'curve.json',curve)
        print('epoch',epoch,'loss',row['fit_loss'],'cal025',{a:{c:d['0.25'] for c,d in r.items()} for a,r in row['calibration'].items()},flush=True)
        if epoch>=12:
            torch.save(dict(epoch=epoch,models={a:m.state_dict() for a,m in models.items()},plan=plan,
                plan_sha256=api.protocol.sha256(ROOT/plan['plan_file'])),out/('epoch_%d.pth'%epoch))
    window=curve[11:16]
    summary={arm:{cls:{k:sum(r['calibration'][arm][cls]['0.25'][k] for r in window)/len(window)
               for k in ('repair','damage','net','changed','teacher_repair')} for cls in ('Car','Truck')} for arm in models}
    official_summary={arm:{mode:{key:sum(r['calibration_official_ap'][arm][mode][key] for r in window)/len(window)
        for key in ('Car','Truck','implied_overall_delta')} for mode in ('geometry','score','joint')} for arm in models}
    # Gate spends validation time only; NEVER automatically promotes to long training.
    primary=official_summary['evidence']['joint'];control=official_summary['geometry_only']['joint']
    eligible=primary['Car']>=baseline['Car'] and primary['Truck']>=baseline['Truck'] and \
        primary['implied_overall_delta']>=.5 and primary['implied_overall_delta']>control['implied_overall_delta']+.1
    result=dict(window=[12,16],n=5,calibration_proxy_means=summary,calibration_official_means=official_summary,
        calibration_source=baseline,eligible_for_official_validation=eligible,
        official_validation_ap_window_mean=None,official_validation_ap_all_recorded_peak=None,best_saved_validation_ap=None,
        source_forward_calls=0,seconds=time.time()-started,reason='Train-calibration gate only; no full-val AP and no automatic long training.')
    api.protocol.write_json(out/'summary.json',result)
    api.protocol.write_json(out/'FINISHED.json',dict(exit_ok=True,eligible_for_official_validation=eligible))
    print('DONE',result,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=5);parser.add_argument('--resume-cache',action='store_true');args=parser.parse_args();os.chdir(ROOT)
    if args.out.exists() and (not args.resume_cache or (args.out/'curve.json').exists()):
        raise RuntimeError('refuse overwrite / training restart')
    api=audit.load_api();api.gpu_guard(args.gpu);api.seed_all(20261018)
    plan=api.protocol.read_json(args.plan)
    if plan['plan_file']!=str(args.plan):raise RuntimeError('plan identity mismatch')
    for path,sha in plan['input_sha256'].items():
        if api.protocol.sha256(Path(path))!=sha:raise RuntimeError('input changed after registration: '+path)
    for path,sha in plan['implementation_sha256'].items():
        if api.protocol.sha256(ROOT/path)!=sha:raise RuntimeError('implementation changed after registration: '+path)
    hp=module();args.out.mkdir(parents=True,exist_ok=args.resume_cache);(args.out/'cache').mkdir(exist_ok=args.resume_cache)
    if args.resume_cache and (args.out/'plan.json').exists():
        previous=api.protocol.read_json(args.out/'plan.json')
        if previous.get('registered_utc')!=plan.get('amendment',{}).get('parent_registered_utc'):
            raise RuntimeError('cache reuse requires explicitly registered parent plan')
        api.protocol.write_json(args.out/'plan_before_empty_fix.json',previous)
    api.protocol.write_json(args.out/'plan.json',plan)
    files=prepare(api,hp,plan,args.out);fit(api,hp,plan,args.out,files)


if __name__=='__main__':main()
