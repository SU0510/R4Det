_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_q_18e.py'

model = dict(
    meta_info=dict(
        project_name='TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_scqr_e',
        figures_path='/data/lurui/work_dirs/scqr_e_v1_18e_20261127/figures_path'),
    pts_bbox_head=dict(
        quality_mode='real',
        quality=dict(
            enabled=True,
            state_free=True,
            candidate_mining='scqr_e',
            nms_pre=1000,
            boundary_lower_ratio=0.8,
            boundary_upper_ratio=1.2,
            per_class_quota=64,
            delta_clamp=4.0,
            use_sgcb_uncertainty=False,
            rank_weight=0.0,
            topk_weight=0.0),
        state_quality=dict(
            enabled=True,
            ctx_channels=512,
            hidden_dims=128,
            loss_weight=0.25,
            delta_clamp=4.0,
            train_rssm=False),
        hierarchy=dict(enabled=False),
        safe_band=dict(
            enabled=True,
            weight=0.10,
            class_ranges={
                0: [0.20, 0.25],
                1: [0.20, 0.25],
                2: [0.35, 0.50],
                3: [0.35, 0.50]},
            protect_best_match=True)))

work_dir = '/data/lurui/work_dirs/scqr_e_v1_18e_20261127'
