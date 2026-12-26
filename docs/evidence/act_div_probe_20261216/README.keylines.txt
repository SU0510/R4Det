Per-module train-vs-val activation divergence probe (2026-12-16, GPU0-3 four-card)
ckpt: trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/epoch_13.pth (sha d25470658ffd)
frames/split: 800 (rng(0) fixed subset, 2 shards x 400); eval pipeline BOTH sides
  (train = cfg.data.val + ann_file->TJ4D_infos_train.pkl, S313 precedent);
  model.eval() BN frozen; RSSM state reset per sample (R4Det.py:1913); hooks read-only
metric: d_c = |mean_train_c - mean_val_c| / sqrt(0.5(var_t+var_v)+1e-6); D = mean_c d_c
runtime: 4.1-4.2 min/card; dead hooks = 3 loss heads (eval-never-called, expected)
smoke chain: Stats unit test (2/3/4/5D) + 8-frame integration smoke all PASS before formal run
