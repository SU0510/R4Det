#!/usr/bin/env python3
"""Check existing train-calibration regression targets against v1 bounds; no model."""
import argparse
from pathlib import Path
import time
import numpy as np
import audit_box_query_screen as audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=6)
    args=parser.parse_args()
    if args.out.exists():raise RuntimeError('output exists')
    api=audit.load_api();api.gpu_guard(args.gpu)
    import torch
    core=api.standalone('reader');screen=api.standalone('screen')
    plan=api.protocol.read_json(audit.ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json')
    api.protocol.verify_inputs(plan)
    split=api.protocol.read_json(audit.ROOT/plan['split_file'])
    manifest=api.protocol.read_json(audit.BASE/'screen_cache/manifest.json')
    if manifest['plan_sha256']!=api.protocol.sha256(audit.ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json'):
        raise RuntimeError('cache plan changed')
    by={x['index']:x for x in manifest['files']};rows=[];started=time.time()
    with torch.no_grad():
        for index in split['screen_calibration']:
            item=by[index];file=audit.BASE/'screen_cache'/item['path']
            if api.protocol.sha256(file)!=item['sha256']:raise RuntimeError('calibration input changed')
            record=api.load_record(audit.BASE/'screen_cache',item)
            select=(record['labels']==2)|(record['labels']==3)
            boxes=record['boxes'][select].cuda();labels=record['labels'][select].cuda()
            scores=record['scores'][select].cuda();gt=record['gt_boxes'].cuda();gl=record['gt_labels'].cuda()
            if len(boxes)==0 or len(gt)==0:continue
            same=labels[:,None]==gl[None]
            bev=core.overlaps(boxes,gt,three_d=False).masked_fill(~same,-1)
            quality,assigned=bev.max(-1);positive=quality>=plan['reader']['assign_bev_iou']
            target=gt[assigned]
            code=torch.cat(((core.box_centres(target)[:,2:3]-core.box_centres(boxes)[:,2:3])/boxes[:,5:6],
                (target[:,3:6]/boxes[:,3:6]).log()),-1)
            bounds=code.new_tensor(plan['reader']['bounds'])
            delta=code.clamp(-bounds,bounds)
            dims=boxes[:,3:6]*delta[:,1:].exp()
            bounded=boxes.clone();bounded[:,3:6]=dims
            bounded[:,2]=boxes[:,2]+delta[:,0]*boxes[:,5]-(dims[:,2]-boxes[:,5])*.5
            full=boxes.clone();full[:,3:6]=target[:,3:6]
            full[:,2]=core.box_centres(target)[:,2]-target[:,5]*.5
            old_iou=core.overlaps(boxes,gt).masked_fill(~same,0).max(-1).values
            bounded_iou=core.overlaps(bounded,gt).gather(1,assigned[:,None])[:,0]
            full_iou=core.overlaps(full,gt).gather(1,assigned[:,None])[:,0]
            for j in torch.nonzero(positive).flatten().tolist():
                rows.append(dict(frame=index,cls=int(labels[j]),score=float(scores[j]),bev=float(quality[j]),
                    source_iou=float(old_iou[j]),target_iou=float(full_iou[j]),bounded_target_iou=float(bounded_iou[j]),
                    code=code[j].cpu().tolist(),outside_bounds=(code[j].abs()>bounds).cpu().tolist()))
    summary={}
    for cls in (2,3):
        r=[x for x in rows if x['cls']==cls]
        frames=set(x['frame'] for x in r)
        count=lambda test:sum(bool(test(x)) for x in r)
        summary[str(cls)]=dict(positive=len(r),frames=len(frames),score_lt01=count(lambda x:x['score']<.1),
            outside_any_bound=count(lambda x:any(x['outside_bounds'])),
            outside_per_dimension=[sum(x['outside_bounds'][j] for x in r) for j in range(4)],
            perfect_unbounded_gt_attributes_below_threshold=count(lambda x:x['target_iou']<=.5),
            bounded_gt_attributes_below_threshold=count(lambda x:x['bounded_target_iou']<=.5),
            original_tp=count(lambda x:x['source_iou']>.5),
            original_tp_target_damaged=count(lambda x:x['source_iou']>.5 and x['target_iou']<=.5),
            frame_class_equal_weight_low_score_fraction=float(np.mean([
                np.mean([x['score']<.1 for x in r if x['frame']==f]) for f in frames])))
    api.protocol.write_json(args.out,dict(summary=summary,records=rows,seconds=time.time()-started,
        cache_manifest_sha256=api.protocol.sha256(audit.BASE/'screen_cache/manifest.json'),
        script_sha256=api.protocol.sha256(Path(__file__)),source_forward_calls=0,reader_forward_calls=0,optimizer_steps=0,
        caveat='Exact v1 BEV assignment/target/bounds on train-calibration only. GT-attribute failure is NOT proof of impossibility for every geometry correction.'))
    print(summary,flush=True)


if __name__=='__main__':main()
