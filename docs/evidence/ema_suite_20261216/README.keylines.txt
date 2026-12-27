EMA/BNfix standing-policy acceptance suite (2026-12-16 19:40-21:21+8, GPU6 single-card bs=1)
ckpt: emabnfix ep18 (top-level EMA params); recal under EMA weights (E3-verified block)
  fixed0_300bs2 = 44.8707   (template default; vs logged random-recal 44.7584 -> +0.11, within jitter band)
  fixed0_150bs4 = 45.1838   SAME 600 frames, same order, only batch grouping differs
  fixed1_300bs2 = 45.5588
  fixed2_300bs2 = 45.5854
VERDICTS:
  1) bs4@150 equivalence FAIL: +0.31 >> 0.05 gate -> keep 300@bs2 (batch grouping alone
     moves BN stats ~0.3; speed gain measured only ~1.1min/epoch, not worth caliber shift)
  2) recal-window jitter measured: 3-window spread 0.71 (~+-0.35), larger than the
     +-0.3-0.5 prior's midpoint -> single-point absolute readings on hooked arms carry
     ~+-0.35 calibration noise; paired/Pek-3 reads immune (deterministic fixed window
     = per-arm constant offset)
  3) deterministic recal accepted: fixed0 within random-draw band (+0.11 vs logged)
  4) mem probe: bs4 peak 16.1GB (+2 < 24.5) -- safe, but moot after equivalence FAIL
incident: first run of 4 passes lost to dict-merge key collision (fix-one-grep-all lesson);
  rerun clean. stratified-window upgrade = candidate for next hooked arm (zero cost).
