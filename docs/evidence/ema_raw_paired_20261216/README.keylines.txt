Same-run EMA-vs-raw paired eval (2026-12-16 20:39+8, GPU0-3 four-card, one full bs=1 eval per point)
raw restored from ema_* buffers (876/1445 keys, verified) + BN recal under raw (fixed0 window, S322 rule)
ckpt: emabnfix_n3pkg_18e_seed0_gpu6_20261214/epoch_{13,14,16,18}.pth
  ep13: raw=45.1149  logged_EMA=45.6914  EMA-raw=+0.5765
  ep14: raw=45.4562  logged_EMA=46.3696  EMA-raw=+0.9134
  ep16: raw=45.1089  logged_EMA=45.1989  EMA-raw=+0.0900
  ep18: raw=45.4604  logged_EMA=44.7584  EMA-raw=-0.7020
same-run paired: 3/4 positive, mean +0.2195  (vs cross-run proxy +1.01 vs trunk)
raw band over 4 pts: 0.35 (45.11-45.46); EMA same-4 band: 1.61 (44.76-46.37)
=> no reliable same-run mean gain (mean within BN/eval jitter +-0.3-0.5);
   EMA produces both the peak (+0.91@ep14) and the deepest dip (-0.70@ep18);
   raw trajectory is the tighter one on matched epochs.
=> cross-run "+1.01 vs trunk" substantially run-noise; dual-eval best-pick
   (S322) validated: ep18 would pick raw (+0.70 over EMA-only).
jsons: /data/lurui/work_dirs/ema_suite_20261216/raw_ep{13,14,16,18}.json
