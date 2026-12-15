# Formal 24-epoch restart candidate (training record section 104.19, 2026-10-14).
#
# Recipe: the known-good gpmsf_seed0 protocol (bs2 + cumulative_iters=2, dense
# GP-MSF, require_geo, pretrained init, 24e cosine + KL schedule, seed0) with
# exactly ONE optimization retained: ``rssm_bptt_steps=0`` (no truncated BPTT
# through the RSSM).  ``RCFusion.active_cells_only`` stays at its dense default
# because the ep1 isolation probes showed the active-cell compaction arm
# collapsing (probe 104.19.x).
#
# Evaluation-only: save every epoch so the full per-epoch curve is auditable.
# Launch with me_rssm/sanity/run_gpmsf_24e_restart.sh (contract-checked, gated).
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf.py'

checkpoint_config = dict(interval=1)

model = dict(
    rssm_bptt_steps=0,
)
