#!/usr/bin/env python3
"""One fixed success-check readout on train calibration, no training/val tuning."""
import argparse
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import screen_tj4d_hypothesis_verifier as base


def guard(chosen,quality):
    row=torch.arange(len(chosen),device=chosen.device)
    use=(quality[:,0]<=.5)&(quality[row,chosen]>.5)
    return torch.where(use,chosen,torch.zeros_like(chosen))


def counts(data,chosen):
    before=data['iou'][:,0];after=data['iou'][torch.arange(len(chosen)),chosen];result={}
    for cls,c in ((2,'Car'),(3,'Truck')):
        mask=(data['labels']==cls)&(data['scores']>=.25)
        rep=mask&(before<=.5)&(after>.5);dam=mask&(before>.5)&(after<=.5)
        result[c]=dict(original_tp=int((mask&(before>.5)).sum()),repair=int(rep.sum()),damage=int(dam.sum()),net=int(rep.sum()-dam.sum()),teacher_repair=int((mask&(data['teacher']!=0)).sum()))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--gpu',type=int,default=6);args=parser.parse_args()
    api=base.audit.load_api();api.gpu_guard(args.gpu);api.seed_all(20261018);hp=base.module()
    plan=api.protocol.read_json(ROOT/'me_rssm/box_query/experiment_guarded_readout_20261018.json')
    parent=Path(plan['control_run']);run=Path(plan['parent_run'])
    manifest=api.protocol.read_json(parent/'cache/manifest.json');files=[f for f in manifest['files'] if f['role']=='calibration']
    records=[torch.load(parent/'cache'/f['path'],map_location='cpu') for f in files]
    data=base.concatenate(records);stress=base.concatenate([torch.load(run/'augmentation'/f['path'],map_location='cpu') for f in files])
    originals=[r['original'] for r in records];indices=[f['index'] for f in files]
    source_plan=api.protocol.read_json(ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json')
    dataset=api.dataset_for(source_plan,'train');dataset.data_infos=[dataset.data_infos[i] for i in indices]
    baseline=api.protocol.read_json(parent/'calibration_source_ap.json');curve=[]
    for epoch in range(12,17):
        row=dict(epoch=epoch,arms={})
        for arm in ('augmented','source_only'):
            path=(run if arm=='augmented' else parent)/('epoch_%d.pth'%epoch)
            saved=torch.load(path,map_location='cpu');model=hp.HypothesisVerifier().cuda()
            model.load_state_dict(saved['model'] if arm=='augmented' else saved['models']['evidence']);model.eval()
            _,chosen,quality=base.calibration(hp,model,data,False,256);chosen=guard(chosen,quality)
            official=base.official_calibration(api,hp,dataset,originals,data,chosen,quality,baseline)
            _,chosen,quality=base.calibration(hp,model,stress,False,256);chosen=guard(chosen,quality)
            row['arms'][arm]=dict(official=official,corrupt=counts(stress,chosen))
            del saved,model
        curve.append(row);api.protocol.write_json(run/'guarded_curve.json',curve)
    means={a:dict(official={m:{k:sum(r['arms'][a]['official'][m][k] for r in curve)/5 for k in ('Car','Truck','implied_overall_delta')} for m in ('geometry','score','joint')},
                  corrupt={c:{k:sum(r['arms'][a]['corrupt'][c][k] for r in curve)/5 for k in ('original_tp','repair','damage','net','teacher_repair')} for c in ('Car','Truck')}) for a in ('augmented','source_only')}
    aug,control=means['augmented'],means['source_only']
    eligible=all(aug['corrupt'][c]['net']>control['corrupt'][c]['net'] and aug['corrupt'][c]['repair']>=.2*aug['corrupt'][c]['teacher_repair'] and aug['corrupt'][c]['damage']<=.05*aug['corrupt'][c]['original_tp'] and aug['official']['geometry'][c]>=baseline[c]-.25 for c in ('Car','Truck'))
    result=dict(means=means,calibration_source=baseline,window=[12,16],n=5,eligible_for_full_validation=eligible,plan=plan,
                caveat='Train-calibration-designed readout, NOT actual val performance. Original ungated experiment remains failed. No optimizer updates.')
    api.protocol.write_json(run/'guarded_summary.json',result);print(result,flush=True)


if __name__=='__main__':main()
