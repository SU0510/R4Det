# 主张-证据表（骨架，ICML 2027 提交用）

状态：骨架 / 2026-12-25 / 数字多为现有参考值，标 `<待填>` 的在最终主实验与多 seed 完成后回填。
用途：把论文里每条 claim 钉到唯一正文表/图、附录、配置与原始证据上，避免过度声明。

## 填写规则

1. 一条 claim = 一句可写进论文的话；不允许一条 claim 混两个独立结论。
2. 每条必须写：原始证据路径（log/JSON/§）、config、seed 数、epoch 数、Peak-3 的三个 epoch 号。
3. 证据等级：**A** = 日志/JSON 可复算；**B** = 单 seed / 单点 / doc-only；**C** = 无证据或冲突。
4. “不能说的话”必填：指明审稿人会怎么拆、哪些表述禁止使用。
5. 放置规则（ICML）：核心证据（主对照、核心消融）**必须在正文 8 页**；证明、扩展消融、多 seed 表、数据细节放同一 PDF 附录；代码/环境/命令放匿名 code/data ZIP；审稿人可以不看补充材料。
6. 主指标口径：`pts_bbox/KITTI/Overall_3D_moderate`；**Peak-3 Mean 为主判据**（写均值 + 3 个 epoch），Best Val 为论文单点数字；同物理卡集合且同协议才可作干净对照。

## 主张表

| ID | 主张（草稿一句话） | 角色 | 证据等级 | 正文位置 | 附录位置 | 结果/配置/原始证据 | seed / epoch 口径 | 不能说的话 | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 预测预训练 + 概率历史状态的时序融合把 TJ4D 3D moderate 提到 `<最终 Peak-3>`（Best `<最终 Best>@ep<N>`） | 主贡献 | B（现为单 seed） | Table 1 / Fig. 1 | 逐 epoch 曲线、多 seed 表 | `configs/r4det/<最终主线 config>`；现参考 PathC v5c Peak-3 `48.4050`（ep12/16/15）、Best `48.8455@ep12`（`docs/training_runs_full.md` §381/§384） | `<待填：3 seeds × 18e>`；Peak-3 三个 epoch = `<待填>` | 不能写“SOTA”；不能说超过 R4Det 原文 47.29；不能说单 seed 已稳定 | 等最终主线 + 对照 |
| C2 | 对照臂（同卡同协议 baseline）Peak-3 `<baseline>`，差值 `<Δ>` | 主对照（须同协议） | `<待填>` | Table 1 同行 | 逐 epoch 曲线 | 现参照：GPU7 dkpdet `45.0699`（旧树，混杂）；gpu6base_det `45.9064`（GPU6）；trunk n3pkg `45.9742`；均见 §257.1b/§264.6/§309 | `<待填：同卡同协议 3 seeds>` | 不能拿跨卡/旧树锚做干净归因（必须标注混杂） | 待跑 |
| C3 | 时序融合相对无时序对照有稳定增益（`<Δ>`） | 次要 / 机制支撑 | A（旧栈单 seed） | Table 2 | 协议与配置说明 | N4 栈 seed0：no-temporal `34.6496`（ep12–16）vs RSSM `38.3902`，+3.7404 / 峰值 +4.2897（`docs/paper_audit/conference_paper_outline.md` §0.1） | 最终栈需 `<待填>` 复现 | 不能和 matched N3 栈拼成同一张阶梯；不能说随机状态是原因 | 需在最终栈复验 |
| C4 | 随机状态相对匹配的确定性 GRU：三 seed Δ `<待填>`（现：−0.1298，UNRESOLVED） | 分析 / 负结果 | A（旧栈三 seed） | Table 3 | 完整 seed/CI 表 | `tests/test_rssm_paper_evidence.py:13-19`；`docs/rssm_paper_research_reset_20261104.md` §2.1（t95 [−4.97, 4.71]） | 旧栈 3 seeds；最终栈 `<待填>` | 不能写“等效”或“更优”；只能说“无法拒绝零假设” | 作为分析/负结果锁定 |
| C5 | 随机状态携带额外候选级几何信息，但现有读出头无法兑现成 AP | 分析（核心张力） | A（只读探针，旧栈） | Fig. 2 / Table 4 | 探针细节 | §200：P0→P1 IoU `+0.0300`、空间 roll 对照 `+0.0433`、GRU 增量 `+0.0155`；additive readout `+0.0918` 未过 `+0.10` 门且击穿 2D/BEV 保护门（`docs/paper_audit/conference_paper_outline.md` §0.1） | 探针（非训练 run） | 不能写成“状态信息可直接提升 AP”；探针≠部署收益 | 可写（旧栈探针，需标栈） |
| C6 | 预测预训练的代理指标（forecast rel gain `90.17%`、prior corr `.8036`、dead=0、clamp=0）支持 prior 结构健康 | 分析 / 附录支撑 | A（单 seed ep3） | 附录 | `docs/evidence/balance8_handoff_20261224.md` §1、§391 | StageA balance8 ep3：`docs/evidence/balance8_handoff_20261224.md`；`/data/lurui/work_dirs/stageA_v5d_AB_split_balance8_acceptance_20261223/` | 1 seed × 3e；最终 StageA `<待填>` | **不能当检测 AP 证据**；不能把代理指标写成主结果 | 只能作附录分析 |
| C7 | 部署期读出（writeback concat / Q-only）可带来 `<数字>` 部署收益 | 次要贡献（取决于最终叙事） | B（单 run / 两 seed） | Table 5 | 详情 | writeback concat `44.7836`（+0.5263，三卡 18e 单 run，§222.4）；Q-only `+0.4535` 两 seed / `+0.6630` 三 producer（§154/§179） | 单 run / 2 seed | 不能作训练级主张；不能混进 RSSM 主贡献 | 待定是否保留 |
| C8 | 机制臂的负结果：future-write 在 clean 基座不增益；冻结 RSSM 退化；BASQ 机制门 FAIL | 分析 / Limitations | A | Table 6 / Limitations | 完整数字 | fw-n3 `44.2000` vs gpu6base_det `45.9064`（§264.7）；n3v3 `43.8264`、n3v4 `44.46`（§295）；frozen RSSM `34.3098`（§379）；BASQ 机制门 3/3 FAIL（§265/§259.5） | 各臂原协议 | 不能隐藏或删除负结果；不能写“全部消融支持机制” | 锁定写入 |
| C9 | 数据与评测协议：TJ4D train 5706 / val 2040；Overall 聚合公式；eval bs 敏感 0.1–0.2 AP | 协议（支撑材料） | A（代码级） | Sec. 4 开头 | 数据细节 | `docs/paper_audit/experiment_factbook.md` §0–§1；`mmdet3d/core/evaluation/kitti_utils/eval.py`；§? eval bs 敏感 | — | 不能省略 split 构造/许可/访问限制 | 待补数据许可与访问说明 |

## 材料放置草案

| 位置 | 内容 |
|---|---|
| 正文 8 页 | 主对照表（C1/C2）、核心时序消融（C3）、信息-兑现鸿沟图（C5）、Limitations 要点（C4/C8）、impact statement（references 前） |
| 同 PDF 附录（不限页） | 完整逐 epoch 曲线、多 seed/CI 表（C1/C2/C4）、扩展消融（C6/C7）、StageA 代理指标、探针细节、负结果完整数字（C8） |
| Supplementary manuscript | 仅当有重叠作者的 concurrent submission 时放匿名 PDF |
| 匿名 code/data ZIP | 白名单代码 + configs + environment + README（最小命令、预期耗时、硬件假设、命令↔表号映射） |
| Camera-ready 公共产物 | 公开仓库/归档 + license + OpenReview code URL |

## 待补清单

- [ ] 最终主线 config、同卡同协议 baseline、seed0/1/2 数字（C1/C2）
- [ ] 最终栈上的时序 vs 无时序对照（C3）
- [ ] 数据许可/公开性/split 构造说明（C9）
- [ ] 计算资源表（GPU 型号、单 run 时长、显存、有效 batch）
- [ ] 匿名化代码包 + 预检（`tools/preflight.py --venue icml-skills`）
- [ ] 更新 `docs/paper_audit/` 旧底稿中 12 月之后的主线结果
