# EP1-ONLY isolation probe 1/3 (training record section 104.19, 2026-10-14).
#
# all-on (bs4 + no-GA, active_cells_only=True, rssm_bptt_steps=0) MINUS the
# batch/accumulation change: bs2 + cumulative_iters=2, i.e. exactly the
# known-good gpmsf_seed0 batch protocol.  Everything else (GP-MSF weights
# contract, active-cell compaction, BPTT0, KL schedule, 24e cosine, seed,
# pretrained init) is identical to the all-on arm.
#
# Purpose: test whether the batch protocol change alone (bs4/no-GA: half the
# optimizer steps per epoch at an unchanged lr, BN micro-batch 2 -> 4) causes
# the epoch-1 collapse recorded in sections 104.15 / 104.18.
#
# Probe-only run: stopped after its first epoch val; NOT a passed S0.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_activecells_bptt0.py'

# Evaluation-only: save every epoch so the ep1 checkpoint exists for audit.
checkpoint_config = dict(interval=1)

model = dict(
    RCFusion=dict(
        active_cells_only=True,
    ),
    rssm_bptt_steps=0,
    meta_info=dict(
        figures_path=
        '/data/lurui/work_dirs/gpmsf_ep1_probes/bs2_active_bptt0/figures_path',
        project_name=
        'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_probe_ep1_bs2_active_bptt0')
)
