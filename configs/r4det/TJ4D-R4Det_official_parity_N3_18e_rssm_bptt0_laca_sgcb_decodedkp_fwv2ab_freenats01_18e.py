# fw free_nats activation arm (2026-12-10, user directive "先试试").
#
# Component: KL floor release -- the ONLY variable vs the fwv2abd2 spine is
# temporal_fusion.free_nats 1.0 -> 0.1.  Motivation (12-10 discussion,
# docs/fw_v2_design_20261210.md + §305 to come): kl_raw ~0.38 << floor 1.0
# => the KL term is a constant, zero gradient; the transition/prior pathway
# has never received a training signal in any arm (BalanceV1's pred branch
# was BPTT0-dead code §208.8, its KL was absorbed by the same floor, and
# BPTT1 was judged -1.95 matched on the repaired dataflow §150-151 -- so
# the KL channel is the one dynamics lever never cleanly tested; the
# bundled BPTT1+KL-hook clue was +0.59).
#
# Protocol = the 18e work-line standard (official_parity N3 18e, lr 2e-4):
# the dkpdet12e 12e screening format was JUDGED DEAD on 2026-12-11 (user,
# pre-completion kill at ~ep10) -- the 12e+3e-4 protocol never validated,
# so this arm runs the same 18e/2e-4 horizon as fwv1 46.6240 (GPU5,
# cross-card marked) and the dkpdet 45.0699 det anchor (GPU7, same card).
# Everything else inherits verbatim from the fwv2abd2 arm config.
# Mechanism gates are PRIMARY (within-run, no paired control needed):
#   M1  kl_raw climbs above the 0.1 floor by ep2-3 (stat_kl_raw_mean);
#   M2  posterior->prior collapse share (post_std==prior_std clamp fraction)
#       drops vs the chronic pattern (§-line 754: >99.9%);
#   M3  state temporal AUC trajectory (D1/D2-style probe at ep6/ep12) --
#       secondary, needs a probe pass.
# AP coarse screen vs the dkpdet12e det anchor: harm line = -1.0 (the
# v1 disaster prior: KL mis-tuned cost ~3 points at kl_scale=0.1+floor 0;
# a full-scale active KL with balancing has never run).
# Watch: std double-saturation (min_std and upper clamp both binding =
# recipe poison signal, §218 klonly lesson); bundle discipline: ONLY the
# floor moves, kl_scale stays 1.0, balancing stays as inherited.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fwv2ab_24e.py'

# 18e work-line horizon (explicit restatement; lr inherited 2e-4)
runner = dict(max_epochs=18)

model = dict(
    temporal_fusion=dict(
        # the single variable: KL floor release
        free_nats=0.1,
    ),
)

# ---- contract assertions ----
# (the child's local `model` dict only carries the override -- inherited
# blocks are asserted by the parent config itself, so no repeat here)
assert model['temporal_fusion']['free_nats'] == 0.1
assert runner['max_epochs'] == 18
