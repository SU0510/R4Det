# 预注册：N3/BPTT0 主线第三 seed（seed 2）——三 seed 论文基准（2026-10-28，看结果前冻结）

## 1. 目的与与前两 seed 的关系

seed0 是当前 matched 主线基准；seed1 已完成 24e 校准，ep12–16 Overall 3D
moderate 对 seed0 的配对差为 `−0.4741`，Cyclist loose 配对差为 `−2.6080`。
两项均低于 `docs/n3_seed_replicate_prereg_20261027.md` 冻结的
`1.0` / `4.0` 降级阈值，因此 A 簇既有判读维持，但 n=2 只能作为保守的
seed 差上界，不能支撑论文主表的均值±标准差。

本 run 的唯一目的，是在**完全相同的 config、源码快照、数据、起点和训练协议**
上补齐第三个独立 seed。它是论文基线样本，不是新机制臂，也不能用结果反向
选择窗口、epoch 或 checkpoint。

## 2. 唯一变量与固定 provenance

- **唯一变量**：随机种子 `seed 2`，相对 seed0/seed1 而已。
- 源码快照：`/data/lurui/source/r4det_b403963_20261022`
  - `source_commit=b403963099c1f092c95182bc72bbdde9c85e83f1`
  - `source_tree=a6ae2f0bce276ddda119e01865105180d72e7d44`
- config：
  `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py`
  - SHA256 `0c6b1799a6f4eebfcbc4a0585e92f458938e9399895177c1508406ad24ae9330`
- 起点：`checkpoints/pretrained_tj4d.pth`
  - SHA256 `5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b`
- 协议：DDP3 GPU 5/6/7，每 rank bs 2 + GA 2，deterministic，anomaly off，
  24e cosine，lr 1.5e-4，val 每轮 2040 帧，checkpoint interval 2，
  numba-jit TJ4D evaluator。
- work_dir：
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028`

## 3. 统一读数口径（结果出来前固定）

逐 seed 均报告：

- **区间均值**：Overall 3D moderate 的 ep12–16（n=5）与 ep12–18（n=7）；
- **全轮峰值**：ep1–24 所有 val 点的最高值 + epoch，与权重是否保存无关；
- **best saved**：只在盘上 checkpoint 中取最高 val 点，仅表示 checkpoint 可用性；
- 逐类：Car/Truck strict、Pedestrian/Cyclist loose 的同窗口均值；
- 完整 ep1–24 Overall 3D/BEV/2D 曲线、81 项 AP 有限性、逐 epoch 训练动力学。

三 seed 汇总（seed0/1/2）：

- ep12–16 与 ep12–18 的逐 seed 等权均值、sample std（n=3）和极差；
- 逐类别同窗口 mean±std；
- 峰值只做逐 seed 陈列，**不得**把不同 seed 的峰值混成同一训练曲线；
- 主文必须同时给出均值和 std，禁止只报最好的 seed 或最好的 epoch。

## 4. 运行合规门与异常处理

- 三 rank 均须 `completed / exit_code 0 / detect_anomaly_effective=false`；
- 24 个 val epoch × 81 个 AP key 全部有限；
- 偶数 epoch checkpoint 与 `epoch_24.pth` 必须全部落盘；
- 训练日志不得出现 OOM、Traceback、NaN 或 Infinity；
- 若出现崩溃，只允许用 `--resume-from` 保持 optimizer/epoch 连续续训，并在
  训练记录中登记重启次数、checkpoint 和日志路径；
- 若 seed2 出现不可恢复异常，则该 seed 作废并按同一协议重跑；不得以 seed0/1
  的均值替代，也不得在看到结果后修改窗口或 checkpoint 规则。

## 5. 裁决与用途

本 run 不新增 A 簇采纳/否决结论。完成后：

1. 按 §3 形成三 seed 论文基准表；
2. 用 seed2 实测差补全 seed 噪声分布；
3. 只有在三 seed 结果齐备后，才允许对“Car@0.5 是否值得进入 n=3 定向方案”
   做新的预注册；
4. 不得把 seed2 单点作为替换基线，不得与任何臂的峰值或窗口数字混用。
