#!/usr/bin/env bash
set -euo pipefail
REPO=/home/lurui/source/r4det_officialized_bundle_20261104
CFG=/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py
RUN_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_seed0_20261105
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:/home/lurui/.codex/packages/standalone/releases/0.163.0-x86_64-unknown-linux-musl/codex-path:/home/lurui/.codex/tmp/arg0-linux/codex-arg0JEf9uC:/home/lurui/.local/bin:/home/lurui/.local/bin:/home/lurui/.npm-global/bin:/home/lurui/.atuin/bin:/home/lurui/.local/bin:/home/lurui/.cargo/bin:/home/lurui/envs/miniforge3/condabin:/usr/share/pyenv/shims:/usr/share/pyenv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH=:
export PYTHONWARNINGS=ignore
cd 
mkdir -p 
cp  /launch_config.py
git rev-parse HEAD > /source_commit.txt
sha256sum  /tools/train_vod.py /tools/train_vod_runtime.py   /tools/dist_train_runtime.sh /tools/eval_tools/TJ4D-eval.py   > /runtime_source.sha256
SEED=0 PORT=27462 setsid bash tools/dist_train_runtime.sh  3   --detect-anomaly off --deterministic --seed 0 --work-dir    < /dev/null > /train.log 2>&1
