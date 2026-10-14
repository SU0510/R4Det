# Formal 24-epoch restart fallback (training record section 104.19, 2026-10-14).
#
# Exactly the gpmsf_seed0 reference recipe on the current code: bs2 +
# cumulative_iters=2, dense GP-MSF, require_geo, pretrained init, BPTT1
# (default), 24e cosine + KL schedule, seed0.  Used only if the BPTT0-only
# probe (bs2_dense_bptt0) also fails its ep1 gate; in that case no optimization
# is retained and the restart must reproduce the last known-good recipe.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf.py'

checkpoint_config = dict(interval=1)
