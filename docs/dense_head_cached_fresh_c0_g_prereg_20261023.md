# Dense-head cached fresh C0/G preregistration (2026-10-23)

## Purpose and relationship to prior runs

This experiment replaces, rather than extends, the earlier GPU4 C0/G diagnostic
that trained from the mature source `epoch_16.pth` head in an online producer
forward.  Those earlier arms answered a low-learning-rate source-head
continuation question.  They are not the matched fresh-head/cache experiment in
`docs/dense_head_repair_plan_20261020.md` and must not be interpreted as such.

The two corrected premises are:

1. the dense head trains from a persistent cache of the frozen producer's
   current-frame `[C,y,x] = [256,248,216]` BEV and post-pipeline current-frame
   GT, without a producer forward in the training loop;
2. C0 and G start from identical freshly re-initialised parameters and never
   load `pts_bbox_head.*` weights from the source checkpoint.  The source
   checkpoint is loaded only when merging the trained head into a full model
   for official evaluation.

## Audited dataflow base

- Audited repair base: `a502959a6b1169b0428ec7c4a7e20e139d49bd5c`.
- The training entry point hashes all 24 `mmdet3d/` files changed by the repair
  series `e6e2e13`, `2b34c98`, `ec2d07e`, `e95971c`, `459f3f2`, `a502959`.
- Export records those hashes in the cache manifest.  Training fails closed if
  any hash changes, if a file is missing, or if the audited base is not an
  ancestor of the current implementation commit.
- Formal export requires a clean git tree and records `source_git_dirty=false`;
  formal training rejects a cache whose manifest was exported from a dirty
  tree.  Partial-cache smoke runs must opt in explicitly.
- Current source tree at preregistration time is byte-identical to `a502959`
  under `mmdet3d/`; only configs, tests, docs and experiment tooling follow it.

## Cache contract

- Split: full train, 5706 unique frames; no validation frame enters fitting.
- Source: immutable GP-MSF armA dense-BPTT1 seed0 epoch16 model and config.
- Producer: frozen eval model; `simple_test(..., return_box_query_inputs=True)`
  exposes the same current-frame BEV consumed by `pts_bbox_head`.
- Target: current-frame post-pipeline augmented GT tensor and labels.
- Quantisation: per-channel affine unsigned 8-bit (`uint8`) over the
  0.1%--99.9% channel range, plus exact float32 sparse values outside that
  range.  Per-channel scale/lower and sparse int32-index/float32-value arrays
  are stored in every pickle-free `.npz`.
- The uint8 min/max option is rejected for the formal run: a 2-frame probe
  reached `0.185` maximum BEV replay error and `82.1%` minimum source-head
  top-1 agreement.  A uint16 option reached high fidelity but projected to
  about `119 GB`, above available disk.  On 128 real frames, the selected
  robust uint8 + sparse encoding averaged `10.4 MB/frame` (projected about
  `55.4 GiB`), BEV reconstruction maximum error was `1.98e-2`, and source-head
  top-1 agreement was `99.64%` mean / `99.45%` minimum over 16 replay probes.
- Full-cache disk use must be checked against `/data` before export; formal
  training refuses a partial cache.
- Explicit distribution deviation: the online `RepeatDataset(times=2)` drew
  11,412 augmentations per nominal epoch.  The persistent cache stores one
  reproducible augmentation view per unique frame (`seed + source_index`) and
  trains on 5,706 samples per epoch.  C0/G share this identical limitation.

## Matched arms

- C0: `configs/r4det/TJ4D-R4Det_dense_head_c0_control_20261020.py`.
- G: `configs/r4det/TJ4D-R4Det_dense_head_g_legacy_geomfix_20261021.py`.
- Source checkpoint: `/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth`,
  SHA256 `45722f38fb19f6d49a39eafb7c384862ef1435b902c43219a007a9c4a1113fe1`.
- Fresh initialisation: seed 0, both heads built from their configs, then
  `init_weights()` under the same reset RNG.  SHA256 state digests must match
  exactly before training.  Both digests must also differ from the source-head
  digest.
- Optimizer: AdamW, lr `1.5e-4`, betas `(0.95,0.99)`, weight decay `0.01`.
- Effective batch: one cached frame per forward, four accumulation steps.
- Schedule: cosine over the planned number of optimiser updates, minimum ratio
  `1e-5`, no warmup.
- Budget: four matched epochs, exactly the same sample order and updates for
  both arms in one process.  If a 100-step smoke changes the defensible budget,
  that decision and measurement are recorded before formal launch.

## 100-step implementation smoke

Run on physical GPU4 against the 128-frame pilot cache:

- C0/G fresh digests were identical:
  `36f32b6d2cce4493fc345f608b619614d10d77573afa57f41bf95c40819a664d`;
  source-head digest was
  `c671715b493dad6b583d540bc2e679c21ce2dcf8daa85542d72bc1d71fbd9216`,
  proving the training arms did not load source head weights.
- 100 cached steps, accumulation 4, completed in `6.68 s`; both arms had finite
  losses and gradients.  Mean gradient norms were C0 `13.96`, G `16.48`;
  pre-clip maxima were `42.22` and `43.46`.
- Peak allocated CUDA memory was `272 MiB`.  This is head-only cache training,
  not a producer-forward measurement.
- At `0.065 s/step`, a full 5706-frame epoch for both arms is approximately
  6.2 minutes before validation/checkpoint overhead.  Four epochs plus official
  evaluation fit comfortably inside the preregistered 6 GPU-hour screen; full
  cache export is the dominant cost (observed pilot rate `0.49 frame/s`,
  approximately 3.2 hours).

## Evaluation and reporting

- Merge only the trained `pts_bbox_head.*` into the immutable source full
  checkpoint; official evaluation uses `tools/test_vod.py --eval bbox` on the
  same 2040-frame validation split.
- Report Overall 3D moderate as the primary metric, all four class AP values,
  BEV/2D secondary metrics where available, complete per-epoch curves, actual
  four-epoch equal-weight mean (`ep1-4`, n=4), full-run peak value plus epoch,
  and best saved only as checkpoint availability.
- Raw diagnostics and AP are separate outcomes.  A raw-coverage gain is not an
  AP gain, and a single-seed screen is not a final causal claim.

## Screening rule and next step

G is eligible for longer matched work only if, relative to fresh C0:

- Overall 3D moderate four-epoch mean improves by at least `0.20 AP`;
- no primary class 3D moderate/strict metric used for protection loses more
  than `0.50 AP`;
- no finite/NaN, assignment, grid, or bottom-z contract failure occurs.

If G fails, stop before Q and preserve the negative result.  If G passes, Q is
fitted on frozen G boxes with quality off/on evaluated on the same boxes.  The
earlier source-head low-lr G result is explicitly excluded from this gate.

## Outcome (2026-10-23)

The formal cache and matched four-epoch screen completed on GPU4.  Both
corrected premises were satisfied: training read the persistent 5706-frame BEV
cache without a producer forward, and C0/G began from the same fresh head digest
without loading source-head parameters.

- C0 Overall 3D moderate ep1-4 mean (n=4): `36.2900`; full-run peak:
  `37.0195 @ ep4`; best saved: `37.0195 @ ep4`.
- G Overall 3D moderate ep1-4 mean (n=4): `34.5201`; full-run peak:
  `35.4333 @ ep4`; best saved: `35.4333 @ ep4`.
- Mean delta G-C0: `-1.7699 AP`.  Car strict changed by `-4.0134` and
  Pedestrian loose by `-4.6075`; Truck strict improved `+1.4909`.
- The screening rule failed: the main-gain condition and protected-class
  condition both failed.  All 8 x 81 AP values were finite and no runtime,
  assignment, grid, bottom-z, or dataflow-hash contract failed.

Per the preregistered stopping rule, no Q run is started from this G head.  The
complete curves, gate, and 81-metric evidence are recorded in
`docs/training_runs_full.md` section 149 and
`docs/evidence/dense_head_cached_fresh_c0_g_4e_20261023.json`.
