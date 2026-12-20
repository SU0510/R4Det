# fw_triage_20261206 — v2ac 分诊 + n3v3 补账自动探针流水线

流水线脚本：`tools/fw_triage_pipeline_20261206.sh`（编排-only，零新探针逻辑，
全部复用已验证工具）。nohup detached 启动；等待 `v2ac-18e` inactive 且 GPU5
（UUID `GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745`）显存 <2GB 后自行动作。

## 探针清单（全量段，顺序执行）

| # | 探针 | 工具（现成，已验证） | 关键路径 | 读数输出 |
|---|------|----------------------|----------|----------|
| 1 | G5 disp 因果门 @ v2ac ep18（--batches 20 --max-scan 400） | `tools/probe_v2ac_disp_shuffle_20261203.py`（ep4 跑过 ratio 1.10） | ckpt `/data/lurui/work_dirs/v2ac_18e_seed0_20261203/epoch_18.pth`；从快照根 `/data/lurui/source/r4det_v2ac_20261203/` 运行 | canonical `docs/evidence/v2ac_g5_20261203/g5_readings_ep18.json`（副本在本目录；写 canonical 路径同时使 `fw_watch_20261203.sh` 的 GPU6 G5 触发按 per-epoch 旗跳过，避免重复跑） |
| 2 | 存在性头 AUC @ v2ac ep18（p1 全量 val capture→analyze） | `tools/probe_fw_v1_autopsy_20261202.py` --probe p1 --arm v1（v2ac 头 = v1 存在性语义 + disp 分支；capture 记录头自己的监督标签，语义无关） | 快照根 = v2ac 快照，arm-config = `TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write_v2ac.py` | 本目录 `p1_v2ac_ep18_readings.json` |
| 3 | n3v3 ep8 存在性 AUC（中期门补账，门=0.65；p1n3 双边 capture→analyze） | 同工具 --probe p1n3 --arm n3（analyze 用 capture 里的头监督标签算 AUC，对存在性语义同样成立） | 快照根 `/data/lurui/source/r4det_n3v3_20261204/`，config `TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py`，ckpt `/data/lurui/work_dirs/n3v3_fix_18e_seed0_20261204/epoch_8.pth` | 本目录 `p1n3_n3v3_ep8_readings.json`（内注 `label_semantics=existence(v3)`） |

smoke 段（规则 8）：G5 `--batches 1 --max-scan 8`；p1 / p1n3 各 `--batches 2`
capture + analyze + AUC 断言。smoke 失败的步骤跳过全量并记原因；逐步 status
JSON 在 `status/`，末尾汇总 `summary.json`，收尾写 `.done` 旗。

## 附：horizon（GO-1③）资料路径（只读收集）

- §277 horizon 标签普查原始读数：`docs/evidence/go1_horizon_census_20261205/census_readings.json`
  （同目录 `summary.md`；脚本 `tools/go1_horizon_census_20261205.py`；记录见
  `docs/training_runs_full.md` §277——h=2 负例供给过门 5.7×，h=3 触发运动学复读警告）
- horizon 臂设计/预登记草稿：**尚无独立草稿文件**（grep docs/ 确认）。目前仅
  §277 记录内的"臂设计建议"（主监督 horizon=2；h1+h2 双边树或 h2 单边对照；逐类
  配平；Truck 须配 v2a 去噪）与 `docs/todo.md` L2440"fw 线议题包待发:horizon
  GO(§277)"；符合 §278"设计未经探针验证不得进预登记"的现状。

## 三卡占用与排期（2026-12-06 记录时点）

| 卡 | UUID | 当前 | 排期 |
|----|------|------|------|
| GPU5 | `GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745` | v2ac-18e（17/18 vals，今日收尾） | v2ac → 本流水线三探针 → horizon 臂队列 |
| GPU6 | `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2` | n3v3-fix-18e（active） | 至 12-07 |
| GPU7 | `GPU-a29849fe-add2-351c-878e-b6b103bb091e` | C3（c3_seed0_gpu7_18e） | 至 ~12-08 |
