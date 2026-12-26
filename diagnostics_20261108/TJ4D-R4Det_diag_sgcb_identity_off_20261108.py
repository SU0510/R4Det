# Probe-1 OFF arm (SGCB forced identity) -- read-only diagnostic config.
#
# Base: TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py (the ON arm).
#
# Identity mechanism (verified against me_rssm/sgcb/sgcb_head.py @2a90473):
#   delta = tanh(delta_head(hidden)) * bounds            (line 262)
#   refined = decoded + gate * delta                     (line 344)
#   new_flat = encode(anchors, refined)                  (line 351)
# There is NO additive term beyond the bound scaling, so setting all three
# bounds to 0.0 forces delta == 0 exactly (tanh finite * 0.0), hence
# refined == decoded and the head reduces to the decode->add(0)->encode
# roundtrip (float32 roundtrip error ~1e-7 in code space, orders below AP
# resolution). Gate value becomes irrelevant (gate * 0 = 0). The only
# non-strict-identity branch is the min_refined_size clamp (0.1 m), inactive
# for delta=0 unless a decoded size collapses below 0.1 m -- identical to the
# ON arm's own guard. No model-code change needed; refiner weights still load
# (shapes unchanged) so the checkpoint loads exactly as in the ON arm.
_base_ = '../configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

model = dict(
    pts_bbox_head=dict(
        sgcb=dict(
            max_delta_trans=0.0,
            max_delta_size=0.0,
            max_delta_yaw=0.0,
        ),
    ),
)
