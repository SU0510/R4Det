_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_q_18e.py'

model = dict(
    meta_info=dict(
        project_name='TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_basq',
        figures_path='/data/lurui/work_dirs/basq_v1_18e_20261126/figures_path'),
    pts_bbox_head=dict(
        quality=dict(
            enabled=True,
            candidate_mining='deployment',
            nms_pre=1000,
            boundary_lower_ratio=0.8,
            boundary_upper_ratio=1.2,
            tail_classes=[0, 3],
            tail_per_class=64,
            use_sgcb_uncertainty=True,
            rank_weight=0.20,
            rank_margin=1.0,
            rank_negatives_per_class=64,
            topk_weight=0.05,
            topk_ring_only=True,
            # 2026-11-28 audit fixes (SGCB-Q F1/F2/F4/F5, lit card 11):
            # GFL-faithful raw-IoU targets on one un-squashed scale for
            # positives AND negatives (replaces sigmoid((IoU-tau)/T), whose
            # slope-20 scale amplified IoU-prediction noise into the deployed
            # ranking and whose near-zero negative targets had ~no gradient);
            # bounded residual (explicit mid-band nudge design, not accident);
            # Pedestrian keeps the raw classification score at deployment per
            # the 27560/237 class-conditioning conclusions -- enforced as an
            # architecture-level mask in BOTH loss and inference.
            target_mode='real_iou',
            delta_clamp=2.0,
            class_mask=[False, True, True, True]),
        hierarchy=dict(
            enabled=True,
            groups=[[0, 1], [2, 3]],
            loss_weight=0.10,
            focal_alpha=0.25,
            focal_gamma=2.0),
        safe_band=dict(
            enabled=True,
            weight=0.10,
            class_ranges={
                0: [0.20, 0.25],
                1: [0.20, 0.25],
                2: [0.35, 0.50],
                3: [0.35, 0.50]},
            protect_best_match=True)))

work_dir = '/data/lurui/work_dirs/basq_v1_18e_20261128'
