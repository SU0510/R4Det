# 外部论文方法与代码参考库 — 使用说明

> 原库建于 2026-11-10；2026-11-26 完成排序/质量、长尾 3D、主动采样、不确定性四个方向扩充，并建立机器索引、BibTeX、代码溯源与可运行参考。
> **加载纪律：仅当用户明确要求使用文献库或代码库时，才把本目录文件读入上下文；日常任务不主动加载。**

## 1. 先读哪里

| 任务 | 入口 |
| --- | --- |
| 全局设计规律、旧 66 篇语料横向比较 | `10_COMPARISON.md` |
| AP 排序、QFL/Varifocal/TOOD、candidate mining | `11_ranking_ap_quality.md` + `96_COMPARISON_ranking_longtail.md` |
| Pedestrian/Truck 长尾、层次、safe-band | `12_long_tail_3d.md` + `96_COMPARISON_ranking_longtail.md` |
| point/pillar active sampling | `13_active_sampling.md` |
| 不确定性、calibration、SGCB logvar/gate | `14_uncertainty_calibration.md` + `97_COMPARISON_uncertainty.md` |
| 官方代码 commit/许可证/关键文件 | `CODE_INDEX.md` + `code_index.json` |
| 可运行最小参考 | `code/README.md` + `code/*.py` |
| 机器检索与引用 | `index.json`、`index.csv`、`references.bib` |
| 检索覆盖与身份纠错 | `SEARCH_LOG.md` |

## 2. 原库文件地图

| 文件 | 方向 | 旧卡片数 | 何时读 |
| --- | --- | ---: | --- |
| `01_instance_query_propagation.md` | 实例/query 传播、时序记忆 | 7 | 状态载体、传播、记忆准入 |
| `02_radar_camera_temporal.md` | radar-camera 时序融合 | 10 | 融合栈、时序机制、同容量对照 |
| `03_wm_pretraining.md` | WM 预训练到感知 | 6+1 | 预训练、读出适配器 |
| `04_object_centric_wm.md` | object-centric/Dreamer | 6 | 概率状态、槽位、WM 上限 |
| `05_refinement_heads.md` | Deformable DETR、DINO | 2 | 迭代精修、DN、梯度拓扑 |
| `06_camera_only_temporal.md` | camera-only 时序 | 10 | camera 机制与迁移边界 |
| `07_radar_only.md` | radar-only 检测/感知 | 10 | Doppler、多径、radar 编码 |
| `08_multimodal_fusion.md` | BEV/query/candidate 融合 | 7 | 融合位置、软关联、候选结构 |
| `09_generative_driving_wm.md` | 生成式驾驶 WM | 8 | 生成先验与检测 AP 边界 |
| `10_COMPARISON.md` | 旧 66 篇跨方向综合 | — | 全局规律、失效条件 |
| `91_COMPARISON_instance_refinement.md` | 传播 × 精修 | — | 梯度、DN、准入 |
| `92_COMPARISON_radar_wm.md` | radar-camera × WM | — | 概率状态、DVC、路线互鉴 |
| `93_COMPARISON_camera_only.md` | camera-only 比较 | — | camera→radar 反号 |
| `94_COMPARISON_radar_only.md` | radar-only 比较 | — | Doppler、机制迁移 |
| `95_COMPARISON_fusion_wm.md` | 融合 × 生成 WM | — | 融合设计律、CBM 边界 |

原 66 篇的逐卡核验状态仍以各文件为准；本轮新增核心卡的机器索引见 `index.json`，不把旧卡片数与新卡数直接相加当作去重后的论文总数。

## 3. 证据分级

| 级别 | 含义 | 可写什么 |
| --- | --- | --- |
| A | 原论文与官方关键实现均已核验 | 可写机制与代码事实；外部数字仍需标原表 |
| B | 原论文/元数据已核验，但原表或代码未完整复核 | 可写机制；数字需回原文 |
| C | 二手、仅摘要或身份/venue 未完全确认 | 只能作为线索，不得作为确定事实 |

每个新卡都标了证据级。旧卡可能仍含“未核验/二手数字/仓库未确认”；这些标注优先于文件顶部的总体声明。

## 4. 三类结果必须分开

1. **原论文报告**：只属于原论文的数据集、backbone、训练协议。
2. **外部代码事实**：只说明公式/模块如何实现，不等于 R4Det 可复现收益。
3. **本项目结果**：必须能回查 `docs/training_runs_full.md`、日志、receipt 或 `docs/evidence/`。

禁止把外部 AP 增益、oracle 上界或早期 epoch 写成 R4Det 已实现结论。R4Det 排名只使用 Peak-3 Mean；Best Val 是论文数字；ep12–16 mean/median 只作稳定性体检。

## 5. 使用纪律

1. 引用数字前先看该卡的“核验状态”；标“未核验”的不得直接引用。
2. 代码先看 `CODE_INDEX.md` 的 commit 和许可证；临时 `/tmp/r4det_lit_refs` 不是持久依赖。
3. `docs/lit/code/` 是 clean-room 最小参考，不是官方实现；生产替换必须补数值一致性测试。
4. `detr2` 的原始 commit、许可证和 DDETRS `data/` 包尚未补齐，不能对外声明官方分支或分发许可。
5. SGCB/SGCB-Q/BASQ 生产代码在 `/data/lurui/source/r4det_sgcbq_20261125`，不在主仓库 import 路径。
6. 同物理卡集合、同训练协议才能做严格单变量结论；跨卡/跨协议只作混杂参照。
7. 不因文献库建议自行启动训练；正式训练必须使用保护性 systemd user service 启动并验收。

## 6. 已知边界

- 新库覆盖 AP 排序/质量、长尾 3D、主动点采样、不确定性/校准；旧库仍覆盖时序、WM、融合和生成式驾驶。
- SemLT3D、近期 MC Dropout 反证等新工作只做机制级收录，未运行复现。
- DisAlign、Temperature Scaling、Focal Calibration 已固定仓库/commit/许可证，但未跑完整训练。
- 本库是研究导航与证据台账，不是 PRISMA 系统综述；检索边界见 `SEARCH_LOG.md`。
