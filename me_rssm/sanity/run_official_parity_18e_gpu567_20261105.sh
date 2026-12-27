#!/usr/bin/env bash
set -euo pipefail
REPO=/home/lurui/source/r4det_officialized_bundle_20261104
CFG=$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py
RUN_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH=$REPO:${PYTHONPATH:-}
export PYTHONWARNINGS=ignore
cd $REPO
mkdir -p $RUN_WD
cp $CFG $RUN_WD/launch_config.py
git rev-parse HEAD > $RUN_WD/source_commit.txt
sha256sum $CFG $REPO/tools/train_vod.py $REPO/tools/train_vod_runtime.py \
  $REPO/tools/dist_train_runtime.sh $REPO/tools/eval_tools/TJ4D-eval.py \
  > $RUN_WD/runtime_source.sha256
SEED=0 PORT=27463 setsid bash tools/dist_train_runtime.sh $CFG 3 \
  --detect-anomaly off --deterministic --seed 0 --work-dir $RUN_WD \
  < /dev/null > $RUN_WD/train.log 2>&1
