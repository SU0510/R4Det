# Stage B v4 final ep3 candidate (2026-12-19, after GPU7/GPU5 controls).
#
# Derived from TJ4D-R4Det_rssmpretrain_stageB_v4_strong_18e.py:
#   1. load_from = final Stage A v4 epoch_3 product (not ep2);
#   2. KL balancing 4x Stage B strong default: kl_beta_dyn=0.5,
#      kl_beta_rep=0.05 (no free nats, kl_scale=1.0, unchanged ratio 10:1);
#   3. keep aux 4.0/2.0, strict history consumer, bptt2, no future_write,
#      detection box/SGCB/proposal protocol unchanged.
#
# Evidence: docs/evidence/stageB_v4_ep3_validation_20261219/REPORT.md
# (300-iter controls: base/KL2x/KL4x/postocc4; 8-seed ep3 gradient balance;
#  KL2x 300-step gate/gradient dynamics probe).  This is a candidate config;
#  no formal 18e training has been launched from it yet.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v4_strong_18e.py'

load_from = (
    '/data/lurui/work_dirs/'
    'predpretrain_stageA_v4_global_l1_weighted_seed0_gpu5_20261218/'
    'epoch_3.pth'
)

model = dict(
    temporal_fusion=dict(
        kl_beta_dyn=0.5,
        kl_beta_rep=0.05,
    ),
)
