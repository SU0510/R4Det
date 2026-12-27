# EP1-ONLY isolation probe 3/3 (training record section 104.19, 2026-10-14).
#
# Known-good gpmsf_seed0 protocol (bs2 + cumulative_iters=2, dense GP-MSF)
# PLUS exactly one change: rssm_bptt_steps=0 (t0/t1/t2 no-grad burn-in, only
# the current frame t3 carries gradient; all four frames are still forwarded
# through extract_feat + GP-MSF, no frame is dropped).
#
# Purpose: test BPTT0 in isolation on the dense (active_cells_only=False) path.
#
# Probe-only run: stopped after its first epoch val; NOT a passed S0.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf.py'


# Evaluation-only: save every epoch so the ep1 checkpoint exists for audit.
checkpoint_config = dict(interval=1)

model = dict(
    rssm_bptt_steps=0,
    meta_info=dict(
        figures_path=
        '/data/lurui/work_dirs/gpmsf_ep1_probes/bs2_dense_bptt0/figures_path',
        project_name=
        'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_probe_ep1_bs2_dense_bptt0')
)
