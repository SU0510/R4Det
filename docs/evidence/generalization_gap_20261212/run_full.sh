#!/bin/bash
# Full chain: paired val+train AP for trunk ep13 and plain base ep18 (4-card sharded, deterministic kernels, bs2).
set -eo pipefail
O=/data/lurui/work_dirs/generalization_gap_20261212; S=/data/lurui/source/r4det_n3v4_20261206; W=/data/lurui/work_dirs
R=$O/run_ggap.sh
echo "CHAIN START $(TZ=Asia/Shanghai date '+%m-%d %H:%M:%S')"
$R full trunk_ep13_val  $S/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py $W/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/epoch_13.pth $S/data/TJ4D/TJ4D_infos_val.pkl   4 27741
$R full trunk_ep13_train $S/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py $W/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/epoch_13.pth $S/data/TJ4D/TJ4D_infos_train.pkl 4 27742
$R full base_ep18_val    $S/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py $W/official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128/epoch_18.pth $S/data/TJ4D/TJ4D_infos_val.pkl   4 27743
$R full base_ep18_train  $S/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py $W/official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128/epoch_18.pth $S/data/TJ4D/TJ4D_infos_train.pkl 4 27744
echo "CHAIN DONE $(TZ=Asia/Shanghai date '+%m-%d %H:%M:%S')"
