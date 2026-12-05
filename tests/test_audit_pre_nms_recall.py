import copy
import unittest
from pathlib import Path
import numpy as np
from tools.audit_pre_nms_recall import summarize_iou_matrix,select_indices,aggregate,STAGES
from tools.merge_pre_nms_audits import merge_reports,verify_reference_gt


class PreNMSRecallTest(unittest.TestCase):
    def test_geometry_argmax_and_multiclass_eligibility_differ(self):
        r=summarize_iou_matrix([[.6,.1],[.2,.55],[.15,.45]], [1,0,0],[.9,.8,.7],[0,1],
            pred_class_scores=[[.4,.9,0,0],[.8,.3,0,0],[.7,.1,0,0]],score_thr=.2)
        g=r['gt_rows'][0]
        self.assertAlmostEqual(g['max_iou'],.6)
        self.assertAlmostEqual(g['max_argmax_iou'],.2)
        self.assertAlmostEqual(g['max_class_eligible_iou'],.6)
        self.assertFalse(g['argmax_mixed']);self.assertTrue(g['eligible_mixed'])
        self.assertTrue(r['gt_rows'][1]['eligible_mixed'])

    def test_empty_candidates(self):
        r=summarize_iou_matrix([],[],[],[0,2])
        self.assertEqual(r['candidate_count'],0)
        self.assertEqual(r['gt_rows'][0]['max_iou'],0.)
        self.assertEqual(r['gt_rows'][1]['best_pred_label'],-1)

    def test_nonphysical_values_are_rejected(self):
        for x in [float('nan'),float('inf'),-1.,1.01]:
            with self.assertRaises(ValueError): summarize_iou_matrix([[x]],[0],[.5],[0])

    def test_score_threshold_strict_greater_than(self):
        r=summarize_iou_matrix([[.8]],[0],[.2],[0],score_thr=.2)
        self.assertTrue(r['gt_rows'][0]['geometry_mixed'])
        self.assertFalse(r['gt_rows'][0]['eligible_mixed'])

    def test_shards_are_disjoint_complete_and_dont_slice_history(self):
        splits=[select_indices(2040,i,3) for i in range(3)]
        self.assertEqual([len(x) for x in splits],[680]*3)
        self.assertEqual(sorted(sum(splits,[])),list(range(2040)))
        self.assertEqual(select_indices(2040,1,3,2),[1,4])
        source=(Path(__file__).resolve().parents[1]/'tools/audit_pre_nms_recall.py').read_text()
        self.assertIn('torch.utils.data.Subset(dataset,indices)',source)
        self.assertNotIn('dataset.data_infos =',source)

    def test_bad_shards(self):
        for args in [(5,3,3),(5,-1,3),(5,0,0),(5,0,1,-1)]:
            with self.assertRaises(ValueError):select_indices(*args)

    def test_old_launcher_directory_contract_preserved(self):
        source=(Path(__file__).resolve().parents[1]/'tools/run_pre_nms_after_idle.sh').read_text()
        self.assertNotIn('mkdir -p "$BASE/$stage"',source)
        self.assertIn('$BASE/${stage}_launch_receipt.txt',source)

    def test_capture_keeps_actual_result_and_restores_method(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        from tools.audit_pre_nms_recall import Capture,tensor_digest
        class Config(dict):
            def __getattr__(self,key):
                if key not in self: raise AttributeError(key)
                return self[key]
        class Head:
            num_classes=4
            test_cfg=Config(max_num=2,score_thr=.1)
            def get_bboxes_single(self,*args,**kwargs):
                cfg=args[5] if args[5] is not None else self.test_cfg
                n=min(3,cfg.max_num)
                return (SimpleNamespace(tensor=torch.arange(n*7).reshape(n,7).float()),
                        torch.ones(n),torch.zeros(n,dtype=torch.long))
        head=Head();original=head.get_bboxes_single
        args=(None,None,None,None,{'sample_idx':7},None,False)
        expected=tensor_digest(original(*args))
        sets={'pre_boxes':torch.ones(3,7)}
        with patch('tools.audit_pre_nms_recall._decode_candidate_sets',return_value=sets):
            with Capture(head) as capture:
                result=head.get_bboxes_single(*args)
                self.assertEqual(tensor_digest(result),expected)
                self.assertEqual(len(capture.record['post_boxes']),2)
                self.assertEqual(len(capture.record['unlimited_boxes']),3)
                capture.enabled=False
                self.assertEqual(tensor_digest(head.get_bboxes_single(*args)),expected)
                self.assertEqual(capture.calls,1)
        self.assertEqual(head.get_bboxes_single,original)

    def test_q_fusion_uses_deployed_sqrt_rule(self):
        import torch
        from types import SimpleNamespace
        from tools.audit_pre_nms_recall import _fuse_candidate_scores
        head=SimpleNamespace(iou_score_fusion=True,num_anchors=1,num_classes=2,
                             iou_per_class=False,iou_score_classes=None)
        scores=torch.tensor([[.25,.36]])
        fused=_fuse_candidate_scores(head,scores,torch.tensor([[[.25]]]))
        torch.testing.assert_close(fused,torch.tensor([[.25,.30]]))

    def reports(self):
        reports=[]
        for i in range(3):
            indices=select_indices(6,i,3)
            reports.append(dict(schema_version=2,status='complete',dataset_size=6,num_shards=3,shard_index=i,
                sources={'ckpt':'hash'},source_commit='commit',config='cfg',checkpoint='ckpt',
                state_digest_before='state',state_digest_after='state',classes=['a'],thresholds=[.25,.5],
                mixed_thresholds={0:.25},ignored_gt_count=0,parity_checks=1,elapsed_seconds=1.,cuda_visible_devices=str(5+i),
                dataset_indices=indices,n_frames=2,frames=[dict(dataset_index=j,sample_idx=str(j),gt_rows=[]) for j in indices]))
        return reports

    def test_merge_coverage_and_provenance(self):
        r=self.reports();merged=merge_reports(r,6)
        self.assertEqual(merged['n_frames'],6)
        self.assertEqual([f['dataset_index'] for f in merged['frames']],list(range(6)))
        for field,value in [('sources',{'ckpt':'other'}),('state_digest_after','changed'),('parity_checks',0),
                            ('n_frames',1),('dataset_indices',[0]),('shard_index',0)]:
            broken=copy.deepcopy(r);broken[1][field]=value
            with self.assertRaises(ValueError):merge_reports(broken,6)
        with self.assertRaises(ValueError):merge_reports(r[:2],6)
        broken=copy.deepcopy(r);broken[1]['frames'][0]['sample_idx']='0'
        with self.assertRaises(ValueError):merge_reports(broken,6)

    def test_reference_gt_excludes_other_but_preserves_accounting(self):
        result=merge_reports(self.reports(),6)
        reference=copy.deepcopy(result)
        reference['frames'][0]['gt_rows']=[{'label':-1,'range_m':1.}]
        result['ignored_gt_count']=1
        verify_reference_gt(result,reference)
        self.assertTrue(result['reference_gt_identity_verified'])
        result['ignored_gt_count']=0
        with self.assertRaises(ValueError):verify_reference_gt(result,reference)
        result['ignored_gt_count']=1
        reference['frames'][0]['gt_rows']=[{'label':2,'range_m':1.}]
        with self.assertRaises(ValueError):verify_reference_gt(result,reference)

    def test_loss_decomposition_is_not_pure_nms(self):
        rows=[]
        for last_stage in [0,1,2,3,4]:
            row=dict(label=2,range_m=10.)
            for i,stage in enumerate(STAGES):
                row[stage]=dict(geometry_mixed=i<=last_stage,argmax_mixed=i<=last_stage,
                    eligible_mixed=i<=last_stage,max_iou=.8 if i<=last_stage else .1,
                    max_class_eligible_iou=.8 if i<=last_stage else .1,
                    geometry_at={'0.25':i<=last_stage,'0.5':i<=last_stage},
                    eligible_at={'0.25':i<=last_stage,'0.5':i<=last_stage})
            rows.append(row)
        a=aggregate([dict(gt_rows=rows)])['all']
        self.assertEqual([x['geometry_mixed'] for x in a['losses'].values()],[1,1,1,1])


if __name__=='__main__':unittest.main()
