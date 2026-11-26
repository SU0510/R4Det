# 检索与核验日志

> 日期：2026-11-26（服务器 UTC；面向项目记录不转换为训练时间线）。
> 性质：定向研究库 overhaul，不是 PRISMA 系统综述。未做双人独立筛选，不虚构检索命中数、去重数或全文排除数。

## 1. 研究问题

面向 R4Det radar-camera 3D detection、SGCB、SGCB-Q、BASQ，补充：

- AP 排序、classification-localization quality、candidate mining、train/inference mismatch；
- long-tailed 3D detection、semantic hierarchy、Pedestrian/Truck hard negatives；
- pillar/point active sampling；
- uncertainty 与 confidence calibration；
- 官方代码、固定 commit、许可证、关键实现和本地迁移边界。

## 2. 检索入口

| 入口 | 用途 | 本轮覆盖 |
| --- | --- | --- |
| arXiv API | 标题、作者、摘要、comment/journal_ref、arXiv ID | 27 个初始记录 + Deep Ensembles/AS-Det 身份复核 |
| CVF Open Access | RankDetNet 正式页面 | 已核验标题/作者/venue |
| AAAI OJS | AS-Det 正式出版页 | 已核验标题、作者、DOI、卷期页码 |
| 官方 GitHub/raw | README、LICENSE、关键源码 | AP-Loss、LT3D、AS-Det、TOOD、VarifocalNet、Class-Balanced、DisAlign、Temperature Scaling、Focal Calibration、MMDetection |
| 本地仓库全文搜索 | 既有文献矛盾、Detectron2/DDETRS 溯源 | `docs/lit`、`detr2`、`docs/guidance` |
| 官方浅克隆 | 固定 commit 与关键实现 | 10 个仓库/版本，见 `CODE_INDEX.md` |

## 3. 查询与定位记录

### arXiv API

- `id_list=1904.06373,2207.12042,2006.04388,2008.13367,2108.07755,2007.08103,1909.02466,2004.04962,1904.04821`
- `id_list=1908.03195,1901.05555,2108.07507,2008.10032,2103.16370,2211.08691,2312.10986,2203.17020,2604.18476`
- `id_list=2301.09249,1812.05784,1703.04977,1506.02142,1806.01768,1706.04599,2002.09437,1701.06538,2512.14851`
- `id_list=1612.01474`：纠正 Deep Ensembles；`1701.06538` 是 MoE，不是 Deep Ensembles。
- `search_query=ti:"Active Sampling for Adaptive 3D Object Detection in Point Clouds"`：用于区分 AS-Det 与主动学习论文。

### Web/官方页面

- `RankDetNet CVPR 2021 Ji Liu Dong Li Rongzhang Zheng Lu Tian Yi Shan official code`
- `DDETRSVLUni official github DDETRS visual grounding`
- AAAI 页面：`https://ojs.aaai.org/index.php/AAAI/article/view/32281`

### 本地检索

- `所有卡号|已核验|未核验|首个公开|审稿已|2026 审稿`
- `class SeesawLoss|def seesaw_loss|mitigation_factor`
- `DDETRS|github.com|Copyright`
- `custom_dataset_mapper|ObjDescription`

## 4. 纳入标准

纳入同时满足以下至少一项：

1. 直接改变 dense detection 的 ranking、quality、assignment、NMS 或 candidate selection；
2. 直接处理 long-tail、semantic hierarchy 或 hard-negative supervision；
3. 直接处理 3D point/pillar sampling；
4. 直接处理 calibration/uncertainty，且能澄清 SGCB logvar/gate 的解释边界；
5. 是上述机制的可运行官方实现或重要非官方复现。

仅二手提及、无法确认身份、与 R4Det 当前机制无直接关系的论文不升格为确定事实卡。

## 5. 关键身份纠错

| 项目 | 错误/风险 | 本轮结论 |
| --- | --- | --- |
| AS-Det | 曾把 arXiv `2301.09249` 当成 AS-Det | 该 arXiv 是 Yadan Luo 等主动学习论文；AS-Det 是 AAAI 2025，DOI `10.1609/aaai.v39i3.32281`，官方仓库 `ZehuanYuan/AS-Det` |
| LT3D | 曾误写 CVPR 2024 或 CASIA 仓库 | CoRL 2022，arXiv `2211.08691`，官方 `neeharperi/LT3D` |
| PISA | 曾被误写成 Piecewise Sparse Attention | 正确为 *Prime Sample Attention in Object Detection*，arXiv `1904.04821` |
| GFL | 论文链接 `implus/GFocal` 不可达 | 不声称该仓库可用；以 MMDetection `v2.28.2` 固定实现为代码证据 |
| Seesaw | `megvii-research/SeesawLoss` 不可达 | 以 MMDetection `v2.28.2` 的 `seesaw_loss.py` 为实现证据 |
| Deep Ensembles | `1701.06538` 是 MoE | 正确 arXiv `1612.01474` |
| EQL | 只写缩写易混淆 | 正确标题 *Exploring Classification Equilibrium in Long-Tailed Object Detection* |
| Detectron2 | 本地树被描述为 customized branch | 只能称 vendored/modified tree；commit、LICENSE、DDETRS `data/` 未核验 |

## 6. 覆盖边界

- 未做全领域穷尽检索；“首个/唯一/全库空白”一律降级为“本轮语料内未发现”。
- 未复现外部训练结果；所有外部 AP 数字只保留原论文语境。
- SemLT3D（CVPR 2026）与 MC Dropout 反证（Northern Lights Deep Learning 2026）仅做机制级收录。
- `docs/lit/code/` 通过 15 个 CPU 聚焦测试；外部仓库未跑完整训练/评测。
- 训练、评估、GPU 作业不属于本次检索范围，本轮未启动任何训练。
