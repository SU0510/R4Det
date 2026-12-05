# WM-2 compact action-conditioned RSSM preregistration

Date frozen: 2026-11-02, before implementation, smoke, training, or probe.

## 1. Hypothesis

The full-BEV spatial RSSM failed as a predictive world model because its state is
large, ego-motion dominated, and its history alignment consumed the current
observation. WM-2 asks a narrower question:

> Can a compact, strictly causal, action-conditioned recurrent state learn
> next-frame latent dynamics that beat persistence, while the main detector is
> kept unchanged?

The expected mechanism is:

```text
e_t = compact_encoder(stopgrad(F_t))                  # 16 x 16 x 32
h_t = ConvGRU([z_{t-1}, a_{t-1}], h_{t-1})            # no current-feature align
mu_p(t) = prior(h_t)                                  # predictive prior
mu_q(t) = posterior(h_t, e_t)                         # observation correction
z_t = mu_q(t)                                         # deterministic eval
```

`a_{t-1}` is the previous frame's robust Doppler ego-velocity estimate. The
signal has already passed the §192 lag audit: its q90 change from t-1 to t is
`0.00329 m`, about 0.01 BEV cell. It is therefore a valid causal action input,
but it is not itself claimed as a new mechanism.

## 2. Single carrier change

Relative to the 12e no2d_igdr detection recipe:

1. add a parallel compact world-model branch;
2. pool the detector BEV feature to `16 x 16`, encode to 32 channels;
3. run a 64-channel ConvGRU deterministic state and 32-channel Gaussian latent;
4. condition every transition on the previous frame's 2-D ego velocity;
5. remove current-feature deformable alignment from the compact transition;
6. set the detection-facing output identically to `F_t`;
7. detach `F_t` before the compact encoder, so the auxiliary branch cannot
   change the detector backbone through its world-model loss.

The detector still trains from its ordinary detection loss. The compact branch
is auxiliary and is not yet a detection readout. A positive latent mechanism
result is required before any consumer is allowed.

## 3. World-model losses

Frozen first version:

```text
L_world = 0.10 * L_recon + 0.20 * L_future + 0.10 * L_KL

L_recon  = MSE(decoder([h_t,z_t]), stopgrad(e_t))
L_future = SmoothL1(prior(h_hat_{t+1}), stopgrad(mu_q(t+1)))
h_hat_{t+1} = ConvGRU([z_t,a_t], h_t)

L_KL = KL(sg(q)||p) + 0.1 * KL(q||sg(p))
```

KL uses per-element free bits `0.5`. The future loss is generated at frame `t`
and scored only when frame `t+1` arrives. No future-frame gradient enters the
target. Resets and empty frames invalidate the pending future pair.

The branch uses no JEPA projection, no absolute full-BEV target, no current
feature deformation, no auxiliary reward/actor/critic, and no future
multi-step rollout.

## 4. Compute and data

- one GPU: GPU4 only; do not disturb GPU0-3 or the active 5/6/7 jobs;
- real TJ4D N4 sequence pipeline, sequence length 4, BPTT1;
- seed 0, deterministic, anomaly off;
- 12 epochs, cosine LR inherited from the matched 12e recipe;
- checkpoint interval 4 (`ep4`, `ep8`, `ep12`) because `/data` free space is
  below 10 GiB;
- fixed validation set of 2040 frames, never random-resampled.

## 5. Gates

### S0: 100-iteration smoke

PASS requires all of:

- runtime receipt `completed`, exit code 0, anomaly off;
- finite total loss, gradient norm, KL, reconstruction, future target and
  prediction diagnostics;
- action solve rate at least 0.95 over the logged steps;
- non-degenerate reconstruction and future statistics (`pred_rms > 0`,
  `target_rms > 0`);
- compact action encoder receives a nonzero gradient;
- detection-facing output is bitwise equal to the input feature.

S0 failure stops the arm. No 12e launch and no hyperparameter rescue.

### M2-1: latent-only prediction gate

At ep4, ep8 and ep12, run a frozen probe on 128 evenly spaced val sequences,
64/64 disjoint calibration/evaluation, spatial stride 8:

- primary target: `mu_q(t+1)`;
- prior prediction: the cached one-step `prior(h_hat_{t+1})` generated at `t`;
- rival: persistence `mu_q(t)`;
- metrics: specific R2 gap, element win rate, raw RMSE ratio, calibrated ratio.

PASS: `R2_prior - R2_persist > 0.02` and `win_rate >= 0.55`.

PARTIAL: the above energy gap is within `[-0.02, 0.02]`, `win_rate >= 0.50`,
and RMSE ratio `<= 1.10`.

FAIL: otherwise. A PARTIAL does not authorize a detection consumer; it only
allows one diagnostic follow-up chosen in advance.

### AP guard

The compact branch is auxiliary, so AP is not a success metric. It is only a
protection gate:

- ep8 and ep12 Overall 3D moderate must remain `>= 35.0`;
- if the detection path falls below the guard, stop even if the latent gate is
  positive and audit optimization/RNG/state leakage.

## 6. Allowed follow-up after M2-1 PASS

Only one consumer is allowed next: a candidate-level motion prior or a
posterior/prior gated latent correction. The consumer must have a separate
preregistration and AP protection gate. No direct dense BEV mask gate, no
full-BEV warp, no predictor-weight sweep.

## 7. Evidence to record

- exact config and source hashes;
- per-epoch AP curve and full 2040-frame validation;
- action solve/availability and lag statistics;
- world-model loss curves and prior/posterior collapse diagnostics;
- latent probe at ep4/ep8/ep12 with state SHA proof;
- negative attribution if the gate fails.

