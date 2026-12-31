# StageA-Max overnight changes + formal 3ep launch (2026-12-24 UTC / 2026-12-25 Beijing)

## Final StageA-Max configuration

Snapshot: `/data/lurui/source/r4det_stageA_v5d_balance8_max_20261224`
Snapshot base: `26935554eaf34dbdcba82630a8401af792e22e95`
Config: `configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance8_rollout.py`

Changes:
- H1 strict-history supervision on:
  - raw radar 4-channel prior_occ weight `0.10`
  - feature-space `output_proj(mu_p)` vs stop-grad current posterior residual, channel-RMS normalized, weight `0.02`
  - both share one strict t-1 transition graph
- H2 rollout off: `rollout_loss_weight=0.0` (code retained, auxiliary only)
- invalid-history mask: P4 + history residual / aligned-prior evidence masking retained
- prior_logstd sampling: active in H1 strict path
- logstd upper bound: replaced hard `clamp(max=0)` with smooth softplus upper bound (`_bound_logstd_upper_soft`, beta=10)
  - probe on balance8 ep3 showed raw logstd >0 for prior 88.9% / posterior 71.8%; hard clamp zeroed gradient for ~89%/72% channels
  - STE version was tested and diverged by iter 50 (KL 11.3 -> 14.1, prior_logstd grad 56 -> 204); rejected
  - soft upper bound 50-iter screen: finite, clamp=0, posterior_std=.192, prior_std=.290, H1 raw=.00974, H1 feature=.01271, peak=21.54 GiB
- weight audit changes:
  - `forecast_occ.loss_weight: 2.5 -> 1.5` (balance8 gradient audit: forecast gradient 0.259 mainly encoder/posterior, transition only ~0.014; occ_pred_head not consumed by detection)
  - `prior_occ.rcs_weight: 4.5 -> 2.0` (proxy-balance outlier)
  - posterior weights / KL / prior_occ loss weight / H2 remain unchanged
  - H1 feature is primary; raw H1 downweighted
- memory policy: no `PYTORCH_CUDA_ALLOC_CONF` allocator tricks, no `RSSM_EMPTY_CACHE_EVERY`; `prior_occ.checkpoint=True` activation checkpointing retained

## Explicitly not done (decided against or inactive)

- aligned-state direct supervision: not added; P1 history-frame direct aux failed (hist_h clip .5794 -> .4270, forecast .2949 -> .2190)
- semantic/object latent supervision: not added; not current bottleneck
- align warp direct loss: not added; indirect occupancy/KL/prior path retained
- future_write invalid mask: `future_write=None` inactive path; not patched
- prior_std calibration: remains 0; old v5d-C `.1` rejected
- P3 prior_mu alignment: rejected/reverted; not readded
- H2 remains parked off

## Formal StageA 3ep launch

Unit: `predpretrain-stageA-v5d-balance8-max-h1feat-gpu5.service`
Workdir: `/data/lurui/work_dirs/predpretrain_stageA_v5d_balance8_max_h1feat_seed0_gpu5_20261224`
GPU5 UUID: `GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745`
cgroup: `/user.slice/user-1001.slice/user@1001.service/app.slice/predpretrain-stageA-v5d-balance8-max-h1feat-gpu5.service`
Launch script: `tools/run_arm_systemd_nondist.sh` -> `--seed 0 --deterministic --detect-anomaly off`
Snapshot freshness: pass (base `26935554eaf34dbdcba82630a8401af792e22e95`)

Startup note: first start failed because `StandardOutput=append:<workdir>` opened before `ExecStartPre mkdir`; workdir was pre-created and unit restarted cleanly. Current state: active/running, `MainPID=2602378`, `NRestarts=1` (from the initial failed start only).

First finite iteration:
- `Epoch [1][50/5706]` at 2026-12-24 16:50:37 UTC
- `loss=4.6893`, `loss_rssm_forecast=0.8895`, `loss_rssm_kl=1.8166`,
  `loss_rssm_strict_history_h1=0.0216`, `loss_rssm_strict_history_h1_feature=0.0283`
- `memory=22220` MB; GPU5 observed ~23886 MiB used / 24564 MiB at iter50
- ETA printed by runner at iter50: `10:53:22` (~1h44m before Beijing 10:00 if all goes at current pace; monitor Epoch 3)

## Evidence paths

- 50-iter soft-bound screen: `/data/lurui/work_dirs/stageA_v5d_balance8_max_final_calib_20261224/soft50.json`
- log: `/data/lurui/work_dirs/predpretrain_stageA_v5d_balance8_max_h1feat_seed0_gpu5_20261224/20261224_164832.log`
- runtime receipt: `/data/lurui/work_dirs/predpretrain_stageA_v5d_balance8_max_h1feat_seed0_gpu5_20261224/runtime_receipts/rank_0_pid_2602378.json`
- H1/H2 2x2 matrix: `/data/lurui/work_dirs/stageA_v5d_balance8_h1h2_validation_20261224/`
- raw logstd clamp probe: earlier balance8 ep3 probe (raw>0 prior .889 / posterior .718; clamped eq0 .919 / .807)

## Acceptance checklist for morning

1. `systemctl --user status predpretrain-stageA-v5d-balance8-max-h1feat-gpu5.service`
2. Check `20261224_164832.log` / `.log.json` for epoch 1-3 val metrics and diagnostics:
   - `loss_rssm_kl`, `stat_clamped_ratio`, `stat_posterior_std`, `stat_prior_std`
   - `loss_rssm_strict_history_h1`, `loss_rssm_strict_history_h1_feature`
   - `stat_arch_prior_readout_*`, history/prior stats
3. Confirm no OOM / restarts; `NRestarts` should stay 1 (initial mkdir failure only)
4. Epoch checkpoints under workdir; latest.pth symlink
5. Do not compare to StageB AP until StageB is run separately with same protocol
