# Stage B of the RSSM predictive pretraining arm (docs/rssm_predictive_pretrain_spec.md §5).
# = trunk n3pkg VERBATIM (bptt0 + fw, boxes on, all protocol items identical);
# single change: load_from = Stage A predictive product (dynamics-warm RSSM).
# vs trunk 单变量 = RSSM 初始化（冷 vs grounded 预测式预热）。
# Product provenance: /data/lurui/work_dirs/predpretrain_stageA_2e_seed0_gpu6_20261217/
#   (Stage A = box off / bptt2 / fw None / forecast on / fn 1.0, 2 epochs,
#    snapshot r4det_predpretrain_20261217 = main repo d7b9c0f).
# occ_pred_head keys are unexpected on the Stage B model (ignored by the
# loader); RSSM weights transfer warm; box head enters with the same
# never-trained values it would get from pretrained_tj4d.pth (Stage A never
# trained it), so the box-head starting lineage is identical to trunk's.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py'

load_from = '/data/lurui/work_dirs/predpretrain_stageA_2e_seed0_gpu6_20261217/pretrained_rssm_pred.pth'
