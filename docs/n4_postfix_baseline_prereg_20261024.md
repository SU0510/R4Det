# N4 corrected-dataflow baseline preregistration（B1/B2，2026-10-24）

## 问题

1. **B1（基线裁决）**：当前 matched 基线是 N3+hidden_dim=128+ConcatConv+BPTT0（修复数据流，
   ep12–16 = 38.5453 / ep12–18 = 39.2077）。早期 §8 消融（legacy，18e）显示
   N3+hdim128 是容量-帧数错配组合（当时比 N3+hdim64 低 1.2–1.4）；同代 matched 的
   N2−N3（hdim128 固定，seq_len 3→2）= −1.6328。问：**seq_len 4 在同一源码、同 seed、
   同协议下能否回收约 1–2 个点，确立为新的主线基线？**
2. **B2（BPTT 配对复刻）**：§151 在 N3 上得到 BPTT1−BPTT0 = −0.3191（ep12–16）。
   在 N4 修复数据流上复刻该配对，为论文 BPTT 消融提供与 legacy 家族结构对齐的一对锚点。
   （legacy N4 家族当年 BPTT1 只是静默默认，本对显式化。）

## 冻结的 provenance

- 源码快照：`/data/lurui/source/r4det_b403963_20261022`，commit
  `b403963099c1f092c95182bc72bbdde9c85e83f1`，tree
  `a6ae2f0bce276ddda119e01865105180d72e7d44`（与 N3 postfix matched 家族完全同源，
  N4−N3 即 seq_len 单变量）。快照内**唯一新增文件**为本预登记的 B2 config
  （`?? configs/r4det/..._N4_..._bptt1.py`，见下），无任何代码改动。
- B1 config：`configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py`
  SHA256 `bbacdec6d577e09a21a172470637f11aa45dde9fdd3c4729a44caf3d593d80f9`（快照原有）。
- B2 config：`configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_bptt1.py`
  SHA256 `af96c19f3e3794102ead22cf29f074cbc7ffdf0bcad771b61ee0eb6979eaef83`
  （= B1 config + `rssm_bptt_steps=1` 单键，镜像 N3 配对模式）。
- 共享输入：`checkpoints/pretrained_tj4d.pth` SHA256
  `5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b`（与 N3 家族同一 source）。
- 两条硬门：runtime 入口 anomaly off（三 rank receipt 确认）+ numba-jit eval
  （TJ4D-eval.py SHA256 `af4079a3…`，日志含 `USING EVAL TOOLS OF TJ4D DATASET`）。

## 协议（两臂相同）

- GPU 5/6/7，DDP 3 rank，每 rank batch 2 + gradient accumulation 2；seed 0，
  deterministic；24 epoch，cosine（lr 1.5e-4 AdamW）；val 每轮 2040 帧；checkpoint
  interval 2；从 pretrained_tj4d.pth 起训（非 resume）。
- B1 work_dir：`/data/lurui/work_dirs/fgfull_N4_no2d_igdr_bptt0_postfix_matched24e_seed0_20261024`
- B2 work_dir：`/data/lurui/work_dirs/fgfull_N4_no2d_igdr_bptt1_postfix_matched24e_seed0_20261024`
- 排程：GPU 5/6/7 排空（audit459f3f2 完成后）自动启动 B1；B1 三 rank receipt 均
  completed/exit 0 且 24×81 val 全部有限后自动接 B2；B1 异常则停链不接 B2。
- 记录口径：**同时记录 ep12–16（n=5）与 ep12–18（n=7）两个窗口均值 + 全轮峰值 + best saved**
  （双口径为当前工作约定，最终取舍在 B 线结束后另定）。

## 预登记门（看任何结果前冻结）

### B1 基线裁决（对照 N3 BPTT0 postfix 同 seed）

主端点 = N4−N3 的 Overall 3D moderate 窗口均值差，**双口径同时判**：

| 判据 | 裁决 |
|---|---|
| ep12–16 Δ ≥ +0.8 且 ep12–18 Δ ≥ +0.8 | **采纳 N4 为新主线基线**，后续机制实验与补 seed 都在 N4 上做 |
| 两口径 Δ ∈ (−0.5, +0.5) | 错配假设被拒，**维持 N3**（省预算），N3/N4 差异按 seed 噪声记录 |
| 其它（含双口径分歧） | 悬置，等 seed1 再判；期间不基于 N4 做机制实验 |

次端点（预注册方向，不参与裁决）：Car@0.5 预期 N4 占优（§8：legacy N4 vs N3 Car strict
49.09 vs 46.22）；Truck@0.5、Ped@0.25、Cyc@0.25 如实记录。
先验预期（来自 N2−N3 = −1.63 与 §8 legacy 1.2–1.4）：N4−N3 ≈ +1.2 ~ +1.6。

### B2 BPTT 配对（N4 上的 BPTT1−BPTT0）

- 主读数：双口径 BPTT1−BPTT0。无采纳决策；若与 §151 的 N3 方向一致（≤0），写为
  "N4 修复数据流复刻确认"；若反号 ≥ +1.0（双口径同号），单列并要求 seed1 复核后才可引用。
- 附带验证：参数更新证明（source→ep2 至少 700/1067 同形 tensor 变化）与三 rank receipt。

### 保护性判读规则（沿 A 线结论）

- 同 seed 配对 |Δ| ≥ 1.0 且双口径同号才可写"有效"；逐类结论 ≥2 AP/类；
  任何 <1 σ 的差不写方向性结论。
- 全轮峰值与 best saved 必须随窗口均值一起报告（峰值落点不受窗口选择影响这一
  抽签问题，双口径下依旧存在）。

## 风险与边界（先记，防事后合理化）

- N4 比 N3 慢 ~15–25%（每样本多一帧前向），预计 B1 ≈ 16–18h、B2 ≈ 17–19h；
  两臂合计 ~1.5 天 GPU5/6/7。
- 若 audit459f3f2 中途失败释放 GPU，B1 照常启动（互相独立），但链日志必须记录
  audit 的最终 receipt 状态。
- 单 seed 结果不写入论文主表；本预登记只回答"N3 还是 N4 当基线 + BPTT 方向复刻"。
- 预期 +1.2~+1.6 若不兑现（Δ 落在 ±0.5），正确解读是"同代修复数据流下 seq_len 的
  敏感性远低于 legacy 时代的容量-帧数规律"，而不是"实验失败"。
