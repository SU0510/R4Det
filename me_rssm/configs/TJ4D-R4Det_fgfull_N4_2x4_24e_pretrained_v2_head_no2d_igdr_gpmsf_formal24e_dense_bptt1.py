# Formal 24-epoch restart fallback (training record section 104.19, 2026-10-14).
#
# Exactly the gpmsf_seed0 reference recipe on the current code: bs2 +
# cumulative_iters=2, dense GP-MSF, require_geo, pretrained init, BPTT1
# (default), 24e cosine + KL schedule, seed0.  Used only if the BPTT0-only
# probe (bs2_dense_bptt0) also fails its ep1 gate; in that case no optimization
# is retained and the restart must reproduce the last known-good recipe.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf.py'

checkpoint_config = dict(interval=1)

# Pinned explicitly (104.29): this value used to be inherited silently from the
# class-signature default in `R4Det.py:188`.  The 2026-08-19 Run 10 vs Run 14
# evidence said history-gradient is a net loss, yet every fgfull / no2d_igdr
# config afterwards (incl. the 43.1449 seed1 baseline) never set this key, so
# BPTT1 came back by default rather than by decision.  Arm A pins it on purpose:
# it is the BPTT1 cell of the same-stack BPTT0-vs-BPTT1 ablation.
model = dict(
    rssm_bptt_steps=1,
)
