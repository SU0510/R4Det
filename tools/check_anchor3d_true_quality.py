#!/usr/bin/env python3
"""One cached real-frame head regression/backward check, not a training/AP run."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))


def digest(module, omit=()):
    h=hashlib.sha256()
    for k,v in sorted(module.state_dict().items()):
        if any(k.startswith(p) for p in omit):continue
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=5)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--legacy-ref',required=True)
    args=parser.parse_args()
    import audit_box_query_screen as audit
    api=audit.load_api();gpu=api.gpu_guard(args.gpu);api.seed_all(20261018)
    import torch
    from mmcv import Config
    from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    if args.out.exists():raise RuntimeError('refuse overwrite')
    args.out.mkdir(parents=True);started=time.time()
    cfg=Config.fromfile(str(ROOT/'me_rssm/configs/TJ4D-head_iou3d.py'))
    parent=api.protocol.read_json(ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json')
    cache=Path('/data/lurui/work_dirs/box_query_v1_screen_paired_20261018/screen_cache')
    manifest=api.protocol.read_json(cache/'manifest.json')
    record=api.load_record(cache,manifest['files'][0])
    # Assert raw evidence rather than trusting historical prose conclusions.
    assert len(manifest['files']) == 544
    assert api.protocol.sha256(cache/'manifest.json') == api.protocol.read_json(ROOT/'me_rssm/box_query/experiment_hypothesis_screen_20261018.json')['input_sha256'][str(cache/'manifest.json')]
    raw=torch.load(parent['source_checkpoint'],map_location='cpu')['state_dict']
    normalized={k[7:] if k.startswith('module.') else k:v for k,v in raw.items()}
    source_state={k[len('pts_bbox_head.'):]:v for k,v in normalized.items() if k.startswith('pts_bbox_head.')}
    del normalized
    del raw
    kwargs=copy.deepcopy(dict(cfg.model.pts_bbox_head));kwargs.pop('type')
    kwargs.update(train_cfg=cfg.model.train_cfg.pts,test_cfg=cfg.model.test_cfg.pts)
    legacy_kwargs={k:v for k,v in kwargs.items() if not k.startswith('iou_')}
    before_text=subprocess.check_output(['git','show',args.legacy_ref+':mmdet3d/models/dense_heads/anchor3d_head.py'],cwd=ROOT,text=True)
    before_text=before_text.replace('@HEADS.register_module()\n','',1)
    before=types.ModuleType('mmdet3d.models.dense_heads._quality_before_check')
    exec(compile(before_text,'<'+args.legacy_ref+':anchor3d_head.py>','exec'),before.__dict__)
    legacy=before.Anchor3DHead(**legacy_kwargs).cuda().eval()
    patched=Anchor3DHead(**legacy_kwargs).cuda().eval()
    repaired=Anchor3DHead(**kwargs).cuda().eval()
    legacy.load_state_dict(source_state,strict=True)
    patched.load_state_dict(source_state,strict=True)
    missing,unexpected=repaired.load_state_dict(source_state,strict=False)
    assert missing==['_iou3d_supervised_batches'] and not unexpected
    features=[record['observation']['bev'].cuda().float()[None]]
    metadata=[dict(box_type_3d=LiDARInstance3DBoxes)]
    gt=[record['gt_boxes'].cuda()];labels=[record['gt_labels'].cuda()]
    outputs=[h(features) for h in (legacy,patched,repaired)]
    for j in (1,2):
        assert all(torch.equal(a,b) for level_a,level_b in zip(outputs[0],outputs[j]) for a,b in zip(level_a,level_b))
        assert torch.equal(legacy._iou_preds[0],(patched,repaired)[j-1]._iou_preds[0])
    predictions=[h.get_bboxes(*o,metadata)[0] for h,o in zip((legacy,patched,repaired),outputs)]
    for pred in predictions[1:]:
        assert torch.equal(pred[0].tensor,predictions[0][0].tensor)
        assert torch.equal(pred[1],predictions[0][1]) and torch.equal(pred[2],predictions[0][2])
    losses=[h.loss(*o,gt,labels,metadata) for h,o in zip((legacy,patched,repaired),outputs)]
    values=[{k:[float(x.detach()) for x in v] for k,v in loss.items()} for loss in losses]
    for name in ('loss_cls','loss_bbox','loss_dir'):
        assert values[0][name]==values[1][name]==values[2][name]
    assert values[0]['loss_iou']==values[1]['loss_iou']
    repaired.iou_score_fusion=True
    try:repaired.get_bboxes(*repaired(features),metadata)
    except RuntimeError as e:assert 'no aligned_iou3d supervision' in str(e)
    else:raise AssertionError('old checkpoint was allowed to score as IoU')
    nonquality_before=digest(repaired,('conv_iou.','_iou3d_'))
    quality_before=digest(repaired.conv_iou)
    optimizer=torch.optim.AdamW(repaired.conv_iou.parameters(),lr=.0003,weight_decay=.01)
    steps=[]
    for negatives in (0,128):
        repaired.iou_negative_samples=negatives
        repaired.train();optimizer.zero_grad(set_to_none=True)
        # Single head-only quality update on a cached fit frame, not full training.
        for p in repaired.parameters():p.requires_grad_(False)
        for p in repaired.conv_iou.parameters():p.requires_grad_(True)
        outs=repaired(features)
        loss=repaired.loss(*outs,gt,labels,metadata)
        qloss=sum(loss['loss_iou']);assert torch.isfinite(qloss)
        qloss.backward()
        norm=torch.nn.utils.clip_grad_norm_(repaired.conv_iou.parameters(),10.)
        assert torch.isfinite(norm) and norm>0
        optimizer.step()
        steps.append(dict(negative_samples=negatives,quality_loss=float(qloss.detach()),quality_grad_norm=float(norm)))
    assert digest(repaired,('conv_iou.','_iou3d_'))==nonquality_before
    assert digest(repaired.conv_iou)!=quality_before
    repaired.eval()
    scored=repaired.get_bboxes(*repaired(features),metadata)[0]
    assert torch.isfinite(scored[1]).all()
    torch.cuda.synchronize()
    result=dict(status='passed',physical_gpu=gpu,legacy_ref=args.legacy_ref,
        record_index=record['index'],sample_id=record['sample_id'],gt_count=len(record['gt_boxes']),
        source_checkpoint=parent['source_checkpoint'],source_forward_calls=0,
        legacy_predictions_exact=True,legacy_losses_exact=True,new_mode_unscored_predictions_exact=True,
        classification_regression_direction_losses_exact=True,
        old_weights_scoring_refused=True,missing_checkpoint_keys=missing,
        head_only_optimizer_steps=steps,nonquality_parameters_unchanged=True,
        trained_scoring_path_finite=True,scored_box_count=len(scored[1]),
        supervised_loss_calls=int(repaired._iou3d_supervised_batches),
        comparison_losses=dict(before=values[0],legacy_patched=values[1],aligned_iou3d=values[2]),
        full_val_window=dict(n=0,value=None),all_recorded_val_peak=None,best_saved=None,
        peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.time()-started,
        limitation='Two one-frame quality-only gradient smoke steps do not train/calibrate a deployable quality head or establish AP. No weights saved.')
    api.protocol.write_json(args.out/'checks.json',result)
    api.protocol.write_json(args.out/'FINISHED.json',dict(exit_ok=True,seconds=time.time()-started))
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
