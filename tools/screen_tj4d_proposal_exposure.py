#!/usr/bin/env python3
"""Train-only proposal-error exposure: matched cached screen, no source forward.

The sole intervention vs the parent evidence model is the fit proposal
population. Same architecture, initialization, objective, LR, score-stratified
sampling, number of draws, batches, steps and epochs. Corrupt calibration is a
mechanism stress test, not natural AP or proof of actual validation efficacy.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import screen_tj4d_hypothesis_verifier as base


def corrupt(boxes,scores,labels,seed):
    mask=scores>=.1
    original=boxes[mask].repeat_interleave(4,0)
    generator=torch.Generator(device='cpu').manual_seed(seed)
    noise=torch.rand((len(original),4),generator=generator).to(boxes.device)*2-1
    result=original.clone()
    result[:,3:6]=original[:,3:6]*(noise[:,1:]*.35).exp()
    result[:,2]=original[:,2]+noise[:,0]*.5*original[:,5]-(result[:,5]-original[:,5])*.5
    return result,scores[mask].repeat_interleave(4),labels[mask].repeat_interleave(4)


def population(data):
    out={}
    for cls,name in ((2,'Car'),(3,'Truck')):
        out[name]={}
        for threshold in (0.,.1,.25,.5):
            mask=(data['labels']==cls)&(data['scores']>=threshold)
            out[name][str(threshold)]=dict(n=int(mask.sum()),original_correct=int((mask&(data['iou'][:,0]>.5)).sum()),
                repair_teacher=int((mask&(data['teacher']!=0)).sum()))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=5);args=parser.parse_args();os.chdir(ROOT)
    if args.out.exists():raise RuntimeError('refuse overwrite')
    api=base.audit.load_api();api.gpu_guard(args.gpu);api.seed_all(20261018)
    plan=api.protocol.read_json(args.plan)
    for path,digest in plan['sha256'].items():
        if api.protocol.sha256(Path(path))!=digest:raise RuntimeError('registered input/code changed: '+path)
    hp=base.module();parent=Path(plan['parent_run']);parent_manifest=api.protocol.read_json(parent/'cache/manifest.json')
    source=Path(plan['source_cache']);source_manifest=api.protocol.read_json(source/'manifest.json')
    source_by_index={f['index']:f for f in source_manifest['files']}
    args.out.mkdir(parents=True);(args.out/'augmentation').mkdir()
    api.protocol.write_json(args.out/'plan.json',plan)
    started=time.time();files=[]
    for f in parent_manifest['files']:
        index=f['index'];raw=api.load_record(source,source_by_index[index]);mask=(raw['labels']==2)|(raw['labels']==3)
        boxes,scores,labels=corrupt(raw['boxes'][mask].cuda(),raw['scores'][mask].cuda(),raw['labels'][mask].cuda(),
            plan['seed']+17*index+(1000003 if f['role']=='calibration' else 0))
        features=hp.extract_evidence(boxes,scores,labels,api.to_device(raw['observation'],'cuda'),plan['templates_camera_lhw'])
        iou,teacher=hp.targets(features['candidates'],labels,raw['gt_boxes'].cuda(),raw['gt_labels'].cuda())
        features.update(iou=iou,teacher=teacher,index=index)
        features={k:(v.detach().cpu().half() if k in ('image','bev') else v.detach().cpu()) if torch.is_tensor(v) else v for k,v in features.items()}
        torch.save(features,args.out/'augmentation'/f['path']);files.append(f)
        if len(files)%100==0:print('augmentation cache',len(files),flush=True)
    api.protocol.write_json(args.out/'augmentation/manifest.json',dict(files=files,plan_sha256=api.protocol.sha256(args.plan)))
    records=[torch.load(parent/'cache'/f['path'],map_location='cpu') for f in files]
    augment=[torch.load(args.out/'augmentation'/f['path'],map_location='cpu') for f in files]
    fit0=base.concatenate([r for r,f in zip(records,files) if f['role']=='fit'])
    cal=base.concatenate([r for r,f in zip(records,files) if f['role']=='calibration'])
    train_aug=base.concatenate([r for r,f in zip(augment,files) if f['role']=='fit'])
    stress=base.concatenate([r for r,f in zip(augment,files) if f['role']=='calibration'])
    originals=[r['original'] for r,f in zip(records,files) if f['role']=='calibration']
    indices=[f['index'] for f in files if f['role']=='calibration']
    pop=dict(natural_fit=population(fit0),augmented_fit=population(train_aug),natural_calibration=population(cal),
             corrupt_calibration=population(stress),cache_seconds=time.time()-started)
    api.protocol.write_json(args.out/'population.json',pop)
    train={k:torch.cat((fit0[k],train_aug[k])) for k in fit0};draws=len(fit0['labels'])
    del records,augment,fit0,train_aug
    src_plan=api.protocol.read_json(ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json')
    dataset=api.dataset_for(src_plan,'train');dataset.data_infos=[dataset.data_infos[i] for i in indices]
    baseline=api.protocol.read_json(parent/'calibration_source_ap.json')
    parent_curve=api.protocol.read_json(parent/'curve.json')
    api.seed_all(plan['seed']);model=hp.HypothesisVerifier().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    group=train['labels']*4+torch.bucketize(train['scores'],torch.tensor([.01,.1,.25]))
    _,inverse,counts=group.unique(return_inverse=True,return_counts=True);weights=1./counts[inverse].double()
    generator=torch.Generator().manual_seed(plan['seed']);curve=[]
    for epoch in range(1,17):
        order=torch.multinomial(weights,draws,replacement=True,generator=generator);losses=0.;steps=0;model.train()
        for start in range(0,draws,256):
            b=base.gather(train,order[start:start+256]);optimizer.zero_grad(set_to_none=True)
            selection,quality=model(b);loss=hp.verifier_loss(selection,quality,b['iou'],b['teacher'])
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            if not torch.isfinite(norm):raise RuntimeError('nonfinite gradient')
            optimizer.step();losses+=float(loss.detach());steps+=1
        model.eval();natural,chosen,probability=base.calibration(hp,model,cal,False,256)
        corrupted,_,_=base.calibration(hp,model,stress,False,256)
        row=dict(epoch=epoch,steps=steps,loss=losses/steps,natural_proxy=natural,corrupt_proxy=corrupted,
                 seconds=time.time()-started)
        if epoch>=12:
            row['natural_official_ap']=base.official_calibration(api,hp,dataset,originals,cal,chosen,probability,baseline)
            saved=torch.load(parent/('epoch_%d.pth'%epoch),map_location='cpu')
            control=hp.HypothesisVerifier().cuda();control.load_state_dict(saved['models']['evidence']);control.eval()
            row['source_only_control_corrupt_proxy']=base.calibration(hp,control,stress,False,256)[0]
            row['source_only_control_natural_official_ap']=parent_curve[epoch-1]['calibration_official_ap']['evidence']
            del control,saved
            torch.save(dict(epoch=epoch,model=model.state_dict(),plan=plan,plan_sha256=api.protocol.sha256(args.plan)),args.out/('epoch_%d.pth'%epoch))
        curve.append(row);api.protocol.write_json(args.out/'curve.json',curve)
        print('epoch',epoch,'loss',row['loss'],'stress025',{c:r['0.25'] for c,r in corrupted.items()},flush=True)
    window=curve[11:16]
    mechanism={name:{cls:{key:sum(r[name][cls]['0.25'][key] for r in window)/5 for key in ('original_tp','repair','damage','net','teacher_repair')}
        for cls in ('Car','Truck')} for name in ('corrupt_proxy','source_only_control_corrupt_proxy')}
    official={mode:{key:sum(r['natural_official_ap'][mode][key] for r in window)/5 for key in ('Car','Truck','implied_overall_delta')}
              for mode in ('geometry','score','joint')}
    eligible=all(mechanism['corrupt_proxy'][c]['net']>mechanism['source_only_control_corrupt_proxy'][c]['net'] and
                 mechanism['corrupt_proxy'][c]['repair']>=.2*mechanism['corrupt_proxy'][c]['teacher_repair'] and
                 mechanism['corrupt_proxy'][c]['damage']<=.05*mechanism['corrupt_proxy'][c]['original_tp'] for c in ('Car','Truck')) and                  all(official['geometry'][c]>=baseline[c]-.25 for c in ('Car','Truck'))
    result=dict(window=[12,16],n=5,mechanism_means=mechanism,natural_calibration_official_means=official,
                calibration_source=baseline,eligible_for_full_validation=eligible,source_forward_calls=0,
                full_val_window_mean=None,full_val_all_recorded_peak=None,best_saved_full_val=None,
                seconds=time.time()-started,caveat='Controlled synthetic stress is NOT natural val AP; raw cal AP is not full val.')
    api.protocol.write_json(args.out/'summary.json',result);api.protocol.write_json(args.out/'FINISHED.json',dict(exit_ok=True,eligible_for_full_validation=eligible))
    print('DONE',result,flush=True)


if __name__=='__main__':main()
