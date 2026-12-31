# fw BPTT k=2 arm (2026-12-11, user directive "今晚ep6出来就掐掉上新的").
#
# Component: detection-side temporal pressure -- the ONLY variable vs the
# fwnats01 control is rssm_bptt_steps 0 -> 2.  Motivation (§306 + docs/
# rssm_v1_audit_and_revival_20261211.md): every RSSM consumer is bankrupt
# (recon converged 0.002, predictor pred_loss~0, detection bypasses z via
# the +feat residual, fw write is only 1/13 of det gradient, KL absorbed
# by the floor).  The missing ingredient is UPWARD task pressure on the
# temporal pathway from the one non-bankrupt consumer: detection.  Under
# BPTT0 detection gradients never reach theta_w (align/transition/encoder/
# posterior); k=2 with seq_len=3 is the FULL-history gradient window.
#
# Priors, honestly carried:
#   - October N3 BPTT1 judged -1.95 matched on the repaired dataflow
#     (§150-151): unguided det flood on the old spine, no fw write, no
#     guard, dead KL.  This arm = first test of checkpointed-grade k=2
#     + fw write in-graph + guard balance.
#   - pre-repair BPTT1 was worse (-2.16): the dataflow repair chain stays
#     (removal is NOT part of this arm).
#   - bundled BPTT1+KL-hook clue +0.59 (direction positive).
#   - free_nats stays 0.1 (the fwnats01 falsification showed the floor is
#     a stop point, not an activation switch; KL stays functionally dead
#     in both arms -- the single variable remains BPTT depth).
#
# Engineering (2026-12-11): the write path now honours detach_state=False
# (live-graph branch in MotionAlignedRSSMFusion._forward_future_write_impl:
# no checkpoint, state kept in-graph) and the R4Det folded loop consumes
# write targets when burn_in == 0, so the write gradient and the detection
# gradient share one k-depth temporal chain.  The former hard gate
# ("future_write requires rssm_bptt_steps=0") is lifted only for fusions
# declaring accepts_future_write_bptt.  Speed gate before launch:
# 50-iter smoke <= 3.2 s/iter at bs2 on the target card.
#
# Protocol = identical to fwnats01 (18e / lr 2e-4, GPU7): its ep1-6 curve
# is the matched same-card control for det-flush detection; AP harm line
# vs dkpdet 45.0699 (GPU7 det anchor).
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fwv2ab_freenats01_18e.py'

runner = dict(max_epochs=18)

model = dict(
    # the single variable: BPTT depth 0 -> 2 (= full history at N=3)
    rssm_bptt_steps=2,
)

# ---- contract assertions ----
assert model['rssm_bptt_steps'] == 2
assert runner['max_epochs'] == 18
