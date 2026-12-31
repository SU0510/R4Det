# A1+A4 combined arm "core anti-overfitting package" -- dkpdet-base edition
# (aug prereg R4 re-base, 2026-12-14).
# = dkpdet (base) + A1 BG-Drop (model side) + A4 standard package
# (pipeline side: ObjectSample + ObjectNoise + per-point drop 0.2 + point
# jitter) + CBGS equal-length resampling (dataset wrapper).
#
# RE-BASE (R4): the n3pkg-base edition (..._fw_n3pkg_a1a4_18e.py) had NO
# same-card same-protocol control on GPU7 (trunk n3pkg only ran on GPU6,
# Peak-3 45.9742).  dkpdet IS n3pkg's _base_: n3pkg = dkpdet +
# temporal_fusion.future_write (fw) ONLY (sgcb.keypoints is
# 'decoded_4corners_4mids' in BOTH).  Re-basing to dkpdet removes the single
# fw layer and buys a FREE same-card control -- the existing dkpdet GPU7 run
# (Peak-3 45.0699), protocol+lineage verified matched: 18e / 5706 iter (log
# Epoch[1][50/5706]) / lr 2e-4 / samples_per_gpu2 x cumulative6 = eff batch 12
# / deterministic seed0 / init pretrained_tj4d.pth (dkpdet config asserts no
# load_from override).  => A1+A4(dkpdet+aug) vs dkpdet(GPU7) is a clean
# same-card same-protocol SINGLE-VARIABLE comparison (delta = aug package).
#
# CLAIM SCOPE (downgraded, recorded): "aug package vs dkpdet base" = a clean
# same-card SCREENING gate, NOT "aug vs mainline n3pkg".  radar_depth pathway
# (CreateDepthFromRaDAR, use_radar_depth=True) lives in the official base
# pipeline -> survives re-base, so the §316.2 头号归因候选 (A4 point-aug ->
# radar_depth cross-modal) stays intact.  future_write is the ONLY model delta
# removed; BG-Drop targets the det-head main channel (present in dkpdet), the
# A4 pipeline + CBGS wrapper are sourced from the official config (base-
# independent).
#
# Prereg docs/aug_prereg_20261212.md R2/R4 guardrails: mechanism signature
# (train AP down + val up), per-segment + per-class accounts (watch Car under
# CBGS), ablation ladder (BG-Drop -> GT-DB -> CBGS -> drop) only after the
# package holds.  Gates RE-ANCHORED to dkpdet (R4): mid-run stop-loss ep8-10
# mean vs dkpdet ep8-10 mean, final Peak-3 vs dkpdet Peak-3 (+/-2.0), both at
# bs=1 (R3.2; dkpdet checkpoints to be re-evaled bs=1 pre-judgment -- the
# logged 45.0699 predates the bs=1 rule).  Excluded by prereg: EMA hook,
# highres ped branch, GridMask.
#
# Provisional magnitudes (marked P): sample_groups KEPT at 3 (the R2-resolved
# value that passed smoke).  dkpdet drops fw so VRAM headroom grows vs the
# knife-edge n3pkg spine (peak 22091MB) -- re-resolving 3->6 is a SEPARATE
# follow-up, deliberately NOT bundled into the re-base (keeps the only delta =
# base/fw).  ObjectNoise fixed by R1 (+-0.25 m / +-9 deg).  GT-db stats are
# written into the launch record (prereg §3 A2 smoke gate).
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py'

import os

data_root = 'data/TJ4D/'
point_cloud_range = [0, -39.68, -4, 69.12, 39.68, 2]
class_names = ['Pedestrian', 'Cyclist', 'Car', 'Truck']

# ---------------------------------------------------------------- A1 model side
model = dict(
    pts_background_drop=dict(
        enabled=True,
        prob=0.5,
        margin=1.0,
        num_classes=4,
        seed=0,
    ),
)

# ------------------------------------------------------------- A4 pipeline side
# GT database lives on the execution disk (data/TJ4D is read-only, owned by
# yanzexin); info paths inside the pkl are relative (TJ4D_gt_database/...),
# resolved against data_root.
GTDB_ROOT = '/data/lurui/work_dirs/a1a4_gtdb_20261214/'
db_sampler = dict(
    data_root=GTDB_ROOT,
    info_path=GTDB_ROOT + 'TJ4D_dbinfos_train.pkl',
    rate=1.0,
    prepare=dict(
        filter_by_difficulty=[-1],
        # db stats (2026-12-14, a1a4_gtdb_20261214/db_stats.json): zero-point
        # objects Ped 58.6% / Cyc 40.3% / Car 27.5% / Truck 14.0% -- drop
        # empty point clouds (phantom boxes) with a 1-point minimum.
        filter_by_min_points=dict(Pedestrian=1, Cyclist=1, Car=1, Truck=1)),
    classes=class_names,
    # db bins hold the training loader's channel subset (x,y,z,intensity,
    # radar ch5 -> 5 dims); the sampler's default KITTI loader is 4-dim
    points_loader=dict(
        type='LoadPointsFromFile', coord_type='LIDAR',
        load_dim=5, use_dim=[0, 1, 2, 3, 4]),
    # (P) per-scene paste targets.  Kept at 3/class (R2-resolved on the n3pkg
    # spine where 6/class OOM'd the 23.5 GB card at backward).  dkpdet drops
    # fw -> more headroom, but 3->6 is a separate follow-up, not bundled here.
    sample_groups=dict(Pedestrian=3, Cyclist=3, Car=3, Truck=3),
    # NOTE: this repo's DataBaseSampler (pipelines/dbsampler.py) is the old
    # API -- no pcd_limit_range kwarg. Out-of-range pastes are inert (no
    # anchors there) and the BG-Drop mask dilates GT as-is.
)


def _official_config():
    from mmcv import Config
    return Config.fromfile(os.path.join(
        os.getcwd(), 'configs', 'r4det',
        'TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py'))


_official = _official_config()

# TJ4D train dict copied from the official config so ann_file/split/
# pts_prefix/modality cannot drift. Pipeline is pointed at the A4 one and
# seq_len=3 re-applied after train_pipeline is built (before `del _official`
# would be too late for the copy, so only the copy happens here).
_tj4d_train = dict(_official['data']['train']['dataset'])


def _a4_pipeline(name):
    steps = []
    for original in _official[name]:
        step = dict(original)
        if step['type'] == 'LoadMyDepthFromFile':
            step['depth_base_path'] = '/data/TJ4D/training/depth_npy_predict'
        if step['type'] == 'LoadVLSAMAnnotations':
            step['ann_root_path'] = '/data/yanzexin/TJ4D/annotations/'
            step['mask_root_path'] = '/data/yanzexin/TJ4D/'
        steps.append(step)
    if name != 'train_pipeline':
        return steps
    # insert A4 steps after ObjectRangeFilter, before PointShuffle -- i.e.
    # pasted objects/noise act in the post-global-aug frame (standard
    # ObjectRangeFilter -> ObjectSample -> ObjectNoise order)
    idx = next(i for i, s in enumerate(steps) if s['type'] == 'ObjectRangeFilter')
    steps[idx + 1:idx + 1] = [
        dict(type='ObjectSample', db_sampler=db_sampler),
        dict(type='ObjectNoise',
             translation_std=[0.25, 0.25, 0.0],
             rot_range=[-0.157, 0.157]),
        # (P) per-point i.i.d. drop, prereg cap 0.2
        dict(type='RandomDropPoints', drop_ratio=0.2),
        # (P) per-point coordinate jitter (radar echo-fingerprint defence)
        dict(type='RandomJitterPoints',
             jitter_std=[0.05, 0.05, 0.05],
             clip_range=[-0.15, 0.15]),
    ]
    return steps


train_pipeline = _a4_pipeline('train_pipeline')
test_pipeline = _a4_pipeline('test_pipeline')
eval_pipeline = test_pipeline
del _a4_pipeline
del _official
del _official_config

# --------------------------------------------------- CBGS equal-length wrapper
# Length-preserving: each epoch keeps the original iteration count / lr
# schedule; rare-class frames are oversampled at the cost of Car-only frames.
#
# Nesting contract (P0 fix, 2026-12-14 user review): base epoch = TJ4D len
# 5706 x RepeatDataset(times=2) = 11412 samples = 5706 iters @ bs2 (dkpdet log
# confirms Epoch[.][50/5706]).  CBGS must sit INSIDE the RepeatDataset, not
# replace it (replacing the outer type halves the epoch and breaks the lr
# schedule vs the dkpdet control):
#   RepeatDataset(times=2) -> CBGSEqualLengthDataset -> TJ4DDataset
# _delete_ rebuilds the whole train subtree from _tj4d_train (copied from
# the official config) so ann_file/split/pts_prefix cannot drift.
# NOTE: the A4 train pipeline must be re-pointed explicitly -- redefining the
# `train_pipeline` variable does not update data.train...pipeline, which was
# bound in the base config's namespace.
_tj4d_train['pipeline'] = train_pipeline
_tj4d_train['seq_len'] = 3

data = dict(
    train=dict(
        _delete_=True,
        type='RepeatDataset',
        times=2,
        dataset=dict(
            type='CBGSEqualLengthDataset',
            seed=0,
            dataset=_tj4d_train,
        ),
    ),
)

load_from = '/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth'
