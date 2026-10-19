#!/usr/bin/env python3
"""Merge only complete, mutually consistent, non-overlapping audit shards."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from tools.audit_pre_nms_recall import aggregate, select_indices, write_json


def merge_reports(reports, expected_size=2040):
    if not reports: raise ValueError('no shards')
    first=reports[0];n=first['num_shards']
    if len(reports)!=n or sorted(r['shard_index'] for r in reports)!=list(range(n)):
        raise ValueError('missing/duplicate shard')
    common=('schema_version','dataset_size','num_shards','sources','source_commit','config','checkpoint',
            'state_digest_before','state_digest_after','classes','thresholds','mixed_thresholds')
    frames=[]
    for report in reports:
        if report['status']!='complete' or report['schema_version']!=2:
            raise ValueError('incomplete or old-schema shard')
        if any(report[k]!=first[k] for k in common): raise ValueError('shard provenance mismatch')
        if report['dataset_size']!=expected_size: raise ValueError('unexpected dataset size')
        if report['state_digest_before']!=report['state_digest_after'] or report['parity_checks']<1:
            raise ValueError('model invariance gate missing/failed')
        expected=select_indices(expected_size,report['shard_index'],n)
        if report['dataset_indices']!=expected or report['n_frames']!=len(expected):
            raise ValueError('shard index coverage incomplete')
        if [f['dataset_index'] for f in report['frames']]!=expected:
            raise ValueError('frame/index identity mismatch')
        frames.extend(report['frames'])
    frames.sort(key=lambda f:f['dataset_index'])
    if [f['dataset_index'] for f in frames]!=list(range(expected_size)):
        raise ValueError('merged coverage gap/duplicate')
    if len({f['sample_idx'] for f in frames})!=expected_size:
        raise ValueError('duplicate sample IDs')
    result={k:first[k] for k in common}
    result.update(status='complete',n_frames=len(frames),ignored_gt_count=sum(r['ignored_gt_count'] for r in reports),scope=first.get('scope'),
                  aggregate=aggregate(frames),frames=frames,
                  shards=[{k:r[k] for k in ('shard_index','cuda_visible_devices','n_frames','parity_checks','elapsed_seconds')}
                          for r in sorted(reports,key=lambda r:r['shard_index'])])
    return result



def verify_reference_gt(result,reference):
    before={f['sample_idx']:[g for g in f['gt_rows'] if 0<=g['label']<4] for f in reference['frames']}
    if set(before)!={f['sample_idx'] for f in result['frames']}:
        raise ValueError('reference frame IDs differ')
    for frame in result['frames']:
        old=before[frame['sample_idx']];new=frame['gt_rows']
        if len(old)!=len(new) or any(a['label']!=b['label'] or abs(a['range_m']-b['range_m'])>1e-5
                                    for a,b in zip(old,new)):
            raise ValueError('GT identity changed relative to original audit')
    ignored=sum(not 0<=g['label']<4 for f in reference['frames'] for g in f['gt_rows'])
    if ignored!=result['ignored_gt_count']:
        raise ValueError('ignored GT accounting changed')
    result['reference_gt_identity_verified']=True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shards',nargs='+',required=True)
    p.add_argument('--out-dir',required=True)
    p.add_argument('--expected-size',type=int,default=2040)
    p.add_argument('--reference-report')
    args=p.parse_args()
    result=merge_reports([json.loads(Path(f).read_text()) for f in args.shards],args.expected_size)
    if args.reference_report:
        verify_reference_gt(result,json.loads(Path(args.reference_report).read_text()))
    out=Path(args.out_dir);out.mkdir(exist_ok=False)
    write_json(out/'report.json',result)
    lines=['# Safe pre-NMS audit v2','',result['scope'] or '',
           '',f"Frames: {result['n_frames']}; source: {result['source_commit']}",'',
           '|class|GT|raw geom|topK geom|score geom|NMS geom|final geom|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,summary in result['aggregate']['by_class'].items():
        values=[summary['stages'][s]['geometry_mixed'] for s in ('raw','pre_nms','score_eligible','after_nms','post_nms')]
        lines.append('|'+name+'|'+str(summary['count'])+'|'+'|'.join(f'{v*100:.4f}%' if v is not None else 'N/A' for v in values)+'|')
    lines+=['','No training epochs: window mean and all-epoch AP peak are N/A.',
            'Mixed thresholds: Ped/Cyc .25; Car/Truck .5. Not official moderate recall.',
            'Full per-frame/per-class/range/eligibility/numerical receipts: report.json.']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__': main()
