# 外部论文方法与代码参考库 — 使用说明（新对话加载入口）

> 建库日期：2026-11-10。构建方式：4 个子智能体按模态轴并行逐篇深读（arXiv 全文/PDF 逐节 +
> 消融表逐行抄录 + GitHub 代码实读），上轮全景调研报告
> `docs/agent_reports_20261109/B_external_survey.md` 为底稿。**所有卡片数字均经本轮亲验并注明
> 表号**；任务书/上轮报告的错误（9 个错误 arXiv ID、2 篇不存在论文、3 处事实错误）已在各文件
> "选篇说明/出入清单"中记录修正。覆盖 **66 篇**（约 400KB）。

## 文件地图

| 文件 | 方向 | 篇数 | 何时读 |
|---|---|---|---|
| `01_instance_query_propagation.md` | 实例/query 传播：StreamPETR、Sparse4D v2/v3、DORT、MOTR、MUTR3D、MOTRv2 | 7 | 时序状态载体/记忆队列/传播机制设计 |
| `05_refinement_heads.md` | 精修头族：Deformable DETR、DINO | 2 | 精修链梯度拓扑、去噪辅助、质量重排名 |
| `02_radar_camera_temporal.md` | radar-camera 时序：CRT-Fusion、RCBEVDet++、Horizon3D、Sparse4D-Radar、SGDet3D++、4DR360、R4Det 基座、Doracamom、K-Radar、OnlineBEV | 10 | 融合栈时序机制、证据准入、同容量对照 |
| `03_wm_pretraining.md` | WM 预训练→感知：ViDAR、UniWorld、UniPAD、DriveWorld、MIM4D、UnO(+LAW) | 6+1 | 预训练线可行性、读出适配器、收益锚定 |
| `04_object_centric_wm.md` | object-centric/Dreamer 谱系：DreamerV3/4、SAVi++、SGB、BSBW、Planning Limits | 6 | 槽位/概率状态的 WM 侧来源与上限 |
| `06_camera_only_temporal.md` | camera-only 时序：BEVDet4D、BEVFormer/v2、DfM、BEVStereo、SOLOFusion、PETRv2、StreamPETR、SparseBEV、TiG-BEV | 10 | radar 通道差异化论证、camera 结论迁移边界 |
| `07_radar_only.md` | radar-only：RODNet、RTN、K-Radar、TRL、RECORD、RadarFormer、SMURF、RadarNeXt、TransRAD、综述 | 10 | radar 机制来源、Doppler/多径/高度轴空白 |
| `08_multimodal_fusion.md` | 多模态融合：BEVFusion-MIT、TransFusion、CMT、UniTR、IS-Fusion、SparseFusion、HGSFusion（含设计律 D1-D7） | 7 | 融合位置/表示选择、候选级结构先例 |
| `09_generative_driving_wm.md` | 生成式驾驶 WM：GAIA-1/2、Vista、DriveDreamer-2、Copilot4D、GenAD、OccWorld、MagicDrive | 8 | 生成式 WM 与检测 AP 的证据边界 |
| **`10_COMPARISON.md`** | **跨方向合成（先读这个）** | — | 全局规律、共同忽略、失效条件、真空白清单 |
| `91_COMPARISON_instance_refinement.md` | 方向内比较：传播×精修 | — | 梯度拓扑三档、DN 设计、准入策略 |
| `92_COMPARISON_radar_wm.md` | 方向内比较：radar-camera×WM×object-centric | — | 失效条件 11 条、路线互鉴、DVC 对照 |
| `93_COMPARISON_camera_only.md` | 方向内比较：camera-only（含迁移边界节） | — | camera→radar 结论反号清单 |
| `94_COMPARISON_radar_only.md` | 方向内比较：radar-only（含迁移边界节） | — | Doppler 空白、机制迁移判据 |
| `95_COMPARISON_fusion_wm.md` | 方向内比较：融合×生成 WM（含迁移边界节） | — | 融合设计律与 CBM 的冲突/互补 |

## 按问题查库（速查）

- **"时序状态该装什么/怎么传播"** → 01（五元组/三元组）+ 91-三问
- **"跨帧梯度断还是通"** → 91-三问1（三档拓扑+DINO rm_detach 载体）、92-四问2、93-一问4
- **"记忆怎么准入/淘汰"** → 91-一问2、92-三问（FPS vs top-K）、93-四问1
- **"概率 belief 有没有先例"** → 10-§2（四方向互证空白）、95-§5.2（融合谱系冲突面）
- **"确定性对照怎么设"** → 92-三问（DVC 同容量 600-slot+机制统计量）、94-四问1
- **"对齐机制选型"** → 91/92-P4 谱系 + 93-五-1（camera 隐式/radar 显式反号）+ 94-问题3-3
- **"融合位置/表示"** → 08 D1-D7 + 95-§3
- **"预训练/生成线值不值得做"** → 03（三问：读出/状态/目标形态）+ 09（证据光谱）+ 95-§5.1
- **"分层评估协议"** → 92-三问（遮挡/天气/距离分箱先例）+ 95-§3（融合侧模板）
- **"某论文细节"** → 对应卡片"核验状态"节（含代码文件+行号）

## 使用纪律

1. 引用数字前先看该卡片"核验状态"：标注"未核验/未逐格核验"的不可直接引用。
2. 卡片数字全部注了表号；写论文引用时仍应回 PDF 复核一次（建库口径：HTML/PDF 逐表抄录，未做 PDF 排版双校）。
3. B 报告与本库不一致处**以本库为准**（出入已逐条记录在 91/92 的附录与 93/94/95 的口径说明）。
4. 方向内细节看 91-95，跨方向规律看 10；两者都注明了出处文件，可二次跳转。

## 已知边界与待扩展

- 未深读代码的论文在卡片内如实标注（Horizon3D/SGDet3D++/4DR360/Sparse4D-Radar/OnlineBEV 等无公开代码）。
- 待扩展候选：MambaDETR 等 2024-2026 camera-only 新作（06 尾部清单）、X3KD（95 SKIP）、QuebeRT/PLT（任务书名，全库检索不存在，见 B 报告 §0）。
- 中文期刊/非 arXiv 工作（TJ4DRadSet 相关）未覆盖。
- 全部为英文数据库检索（arXiv API + GitHub + 官方 HTML/PDF）。
