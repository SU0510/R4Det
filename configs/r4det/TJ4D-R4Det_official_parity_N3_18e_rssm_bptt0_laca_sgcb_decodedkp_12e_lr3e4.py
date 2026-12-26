# DKP-det 12e short-horizon replica (2026-12-09, user directive)
# Sole diffs vs the 18e anchor (same snapshot r4det_laca_sgcb_20261105,
# bit-identical code): horizon 18->12 and lr 2e-4->3e-4 (compensation).
# Everything else inherits verbatim incl. BN-leak-era code (parity with
# the anchor run is the point). Prereg: docs/dkpdet12e_prereg_20261209.md
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py'

lr = 0.0003
max_epochs = 12
optimizer = dict(lr=0.0003)
runner = dict(max_epochs=12)
