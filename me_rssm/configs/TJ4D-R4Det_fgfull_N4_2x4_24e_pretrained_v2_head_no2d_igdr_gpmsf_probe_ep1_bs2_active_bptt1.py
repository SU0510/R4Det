# EP1-ONLY isolation probe 2/3 (training record section 104.19, 2026-10-14).
#
# Known-good gpmsf_seed0 protocol (bs2 + cumulative_iters=2, rssm_bptt_steps=1)
# PLUS exactly one change: RCFusion.active_cells_only=True.
#
# Purpose: test the active-cell compaction switch in isolation.  The switch is
# an exactly-equivalent reformulation of the dense candidate loop (CPU gate
# me_rssm/sanity/gpmsf_active_cells_checks.py A1-A10); this probe checks that
# equivalence on the real GPU training path.
#
# Probe-only run: stopped after its first epoch val; NOT a passed S0.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf.py'


# Evaluation-only: save every epoch so the ep1 checkpoint exists for audit.
checkpoint_config = dict(interval=1)

model = dict(
    RCFusion=dict(
        active_cells_only=True,
    ),
    meta_info=dict(
        figures_path=
        '/data/lurui/work_dirs/gpmsf_ep1_probes/bs2_active_bptt1/figures_path',
        project_name=
        'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_probe_ep1_bs2_active_bptt1')
)
