# 07 · radar-only 3D 检测/感知谱系（外部参考库）

- 建立日期：2026-11-10。
- 执行者：radar-only 分支调研代理（只读任务，输出仅本文件与 94_COMPARISON_radar_only.md）。
- 证据形态：8 篇 arXiv 全文逐节阅读（HTML 渲染版 + 表格数字逐行抄录；K-Radar 另用 v4 PDF 逐页抽取）+ 1 篇综述 + 7 个 GitHub 仓库存在性/活跃度/许可证核查 + 3 个仓库核心模块代码级阅读。
- 核验纪律：所有卡片数字均本次亲自从论文表格读出并注明表号；抓不到的一律标"未核验"，不编造。
- 比较段见 `94_COMPARISON_radar_only.md`；radar-camera 主线见 B 报告 `docs/agent_reports_20261109/B_external_survey.md`。
- 2026-11-26 补充：长尾 3D/层次与主动 pillar 采样分别见 `12_long_tail_3d.md`、`13_active_sampling.md`；本文件中“未核验/定位级”卡片仍按原标注使用。

---

## 选篇说明（含任务书 ID 勘误记录）

任务书给出的 4 个必选 arXiv ID 中 **3 个被证伪、1 个正确**，全部经 arXiv API 逐 id 回查：

| 任务书给的 ID | 回查结果 | 处理 |
|---|---|---|
| RODNet = 2011.06045 | **证伪**：2011.06045 是贝叶斯交通 OD 矩阵论文 | RODNet 实为 **2003.01816**（WACV 2021, MIT Han Lab）；其扩展版为 2102.05150（J-STSP），两版合并成一张卡 |
| Radar Transformer/RTN = 2111.09043 | **证伪**：2111.09043 是 ORSA（半导体集成系统）论文 | arXiv 全库（ti+all）含 "Radar Transformer" 仅 4 篇，均非该文；au:Yataka 仅室内雷达系列（RETR/SIRA/RAPTR/MMVR）。Yataka 团队 2022 前后的户外 radar transformer 论文无法唯一定位且不在 arXiv，IEEE 付费墙。**降级为定位级卡片（卡 2），全文未核验** |
| K-Radar = 2206.08171 | **正确**（NeurIPS 2022 D&B, v4 2023-11-07） | 照做。注意：任务书说"含 KVAN 基线信息"——**KVAN 在论文 v4 全文 24 页与官方仓库 677 文件中均不存在**（pypdf 全文检索 KVAN = 0 命中），论文基线是 RTN/RTNH，KVAN 判为任务书记忆偏差 |
| PF-RadarNet = 2303.04345 | **证伪**：2303.04345 是联邦学习论文 | "PF-RadarNet" 在 arXiv 全库检索 0 命中，awesome-radar-perception 等权威清单亦无此名。**判为记忆偏差，参照 B 报告对 QuebeRT/PLT 的先例：记录在案并替换**为机制更相关的两篇：RECORD（2212.11172，循环状态）与 Exploiting Temporal Relations（2204.01184，跨帧注意力） |

任务书候选的核实情况：

- **RadarFormer = 2307.10069 证伪**（该 id 是 MPC 论文）。
  - 真 RadarFormer 为 **2304.08447**（SCIA 2023, MBZUAI），已收录。
- **SMURF** = 2307.10784（IEEE T-IV），确认收录（任务书未给 id，检索确认）。
- **RadarDet**：arXiv ti 检索 0 命中，无法定位 arXiv 版 → 不做卡片。
- **RadarMFNet**：arXiv ti 检索 0 命中。
  - 仅在综述 2306.04242 Table II 里有 TJ4D mAP3D 42.61 的二手数字，原文献无法定位 → 不做卡片，其数字与口径问题在 94 文件讨论。
- **HGSFusion (2409.05983)**：radar-camera 融合向，按任务书规则归多模态分支库，不在此库。
- **Radatron**（ECCV 2022, UIUC Madani/Hassanieh 组，多分辨率级联 MIMO）：
  - 无 arXiv 版，Springer 付费墙只能摘要级。
  - 官方仓库 waleedillini/radatron 存在（16★，2022-10，README 已读：detectron2 实现，day1-4 自采数据，heatmap_HighRes/LowRes/NoFix/1chip 四种输入）。
  - 为保卡片深度纪律，不做全卡，仅在此记录。注意勿与 KAIST 同名工作混淆。
- 新增候选（替换 PF-RadarNet、补 2024-2026 新作）：**RECORD (2212.11172)**、**TransRAD (2501.17977)**、**RadarNeXt (2501.02314)**。
- 任务书模板提到 "AP/RRE/RRF" 口径：**RRE/RRF 在本分支全部已核验文献（RODNet 两版、RECORD、RadarFormer、K-Radar）中均不存在**。
  - radar-only 实际口径两类：(a) CRUW/ROD2021 系的 AP/AR over OLS 0.5–0.9（OLS=exp(−d²/(2(sκ_cls)²))）；(b) 4D 数据集系的 IoU 阈值 AP3D/APBEV。
  - RRE/RRF 判为任务书记忆偏差，检索（arXiv/GitHub/PapersWithCode）亦无 "radar region error/factor" 定义出处。

最终清单 10 张卡，覆盖四条路线：

- heatmap CNN：RODNet、RadarFormer、TransRAD。
- 跨帧注意力：TRL（Exploiting Temporal Relations）。
- 循环状态：RECORD。
- 点云/pillar + 密度/体素：SMURF、RadarNeXt、K-Radar（RTNH）。
- 定位级占位：Radar Transformer/RTN。
- 综述：2306.04242。

---

### 卡 1 · RODNet（WACV 2021 主版 + IEEE J-STSP 2021 扩展版）— arXiv 2003.01816 / 2102.05150

**一句话定位**：
radar-only 检测的开山之作——在 range-azimuth 热图（RAMap）上用 3D 卷积跨帧聚合出目标级检测，靠相机单目伪标签做跨模态监督；J-STSP 扩展版加 chirp 合并（M-Net）与时序可变形卷积（TDC）。

**研究问题**：
- 不用点云聚类链路、直接从原始雷达 RA 热图端到端出检测，精度能否远超 CFAR+分类器基线。
- 3D 框标注不可得时监督信号从哪来（答案：相机单目 3D 定位 + 雷达 CFAR 峰的概率图融合）。

**方法（机制细节）**：
- 输入 RAMap：BEV range-azimuth 热图 128×128。
  - 计算：range FFT（带低通）+ 沿接收天线维 FFT 测角。
  - 实部/虚部各算一个通道（C_RF=2）。
  - **全流程未使用 Doppler FFT**。
- 主干三个变体：
  - RODNet-CDC：3D conv-deconv。
  - RODNet-HG：3D stacked hourglass（2D conv 换成 3D）。
  - RODNet-HGwI：hourglass 内 3D conv 换成时序 inception 层，时间核 5/9/13 并联。
- J-STSP 版新增两模块：
  - M-Net：把每帧 8 个 chirp 合并成帧特征。代码级：Conv3d kernel (3,1,1) stride 2 沿 chirp 轴 + 沿 chirp 轴 MaxPool3d，forward 逐窗循环。
  - TDC（temporal deformable conv）：可学习 2D 空间偏移场，时间轴偏移恒置零——即"跨帧对齐只学空间 warp"。
- 输入组织：snippet 式，T 帧窗（J-STSP 消融最优 T=16，Fig.12(a)），每帧 8 chirps（Fig.12(b)）。
  - 推理时重叠 snippet 合并（速度/精度折中，Fig.7/10）。
- 监督（跨模态）两条流水线：
  - CO：相机单目 3D 定位系统出类别+3D 位置，标定投影到 range-azimuth。
  - CRF：在 CO 概率图上乘 CFAR 峰的高斯概率图（Eq.3：P^CRF = P^cam * P^radar，逐元素积）。
    - 协方差来自深度置信度/方位误差/雷达分辨率（Eq.1-2）。
    - 峰检后生成高斯 ConfMap 伪标签；损失为逐像素 BCE（Eq.4）。
- 推理：ConfMap 3×3 窗峰提取 + L-NMS（location-based NMS）。
  - 相似度 OLS = exp{−d²/(2(s·κ_cls)²)}：d 米制距离、s 目标距离、κ_cls 类内容忍常数——距离越远容忍越大（与通用 IoU-NMS 的本质区别）。

**实验设置**：
- 数据：CRUW（自采，77GHz FMCW TI 双天线阵列 + 双目相机，约 3 小时/40 万帧 30fps）。
- 场景划分（J-STSP Table II）：Parking Lot 124 seq/106K 帧、Campus Road 112/94K、City Street 216/175K、Highway 12/20K。
- ROD2021 = CRUW 的 50 序列子集（40 train/10 test；RECORD 论文交叉确认）；训练/测试约 92%/8%，测试序列在不同地点/时间采集。
- 类别：pedestrian / cyclist / car。
- 指标：AP/AR 对 OLS 阈值 0.5–0.9 步长 0.05 取平均；Easy/Medium/Hard 按标注可见性划分。

**主要结论（数字+表号）**：
- WACV Table 1（CRUW 总体 AP/AR）：
  - RODNet(HGwI, CRF) **83.76 / 85.62**（Easy 94.52/95.94、Medium 72.49/75.59、Hard 66.77/71.24）。
  - CFAR+VGG-16 40.73/72.88；CFAR+ResNet 40.49/60.56；Decision Tree 4.70/44.26。
- WACV Table 2（CO vs CRF，AP/AR）：
  - CDC 52.62/63.95 → 74.29/77.85。
  - HG 73.86/79.87 → 81.10/84.26。
  - HGwI 77.75/81.11 → 83.76/85.62。
  - HGwI 在 OLS=0.9 处 61.88→70.88（严格阈值下 CRF 增益更大）。
- J-STSP Table III：最终 RODNet **85.98 AP / 87.86 AR**（Easy 96.97/98.02、Medium 76.11/78.57、Hard 67.28/72.60）。
- J-STSP Table V：CRF 把 car 定位误差从 CO 的 1.57m 降到 1.26m（std 1.12→0.64）。

**消融要点**：
- J-STSP Table IV（CRUW AP）：
  - CRF 监督是最大单项：vanilla 52.62→74.29（**+21.67**）。
  - HG 81.10 → +TDC 83.37 → +inception 83.76 → +M-Net+TDC 84.38 → 全配置 85.98。
  - M-Net/TDC/inception 三者各贡献约 +1.5~+4.3，可叠加。

**假设与局限**：
- 论文自述（WACV §6.4）：
  - 近距目标 RAMap 图案交叉导致两行人合并为单检出。
  - 大巴/火车等大目标分裂为多检出。
  - 噪声环境下误检（无目标处检出 car），作者寄望更大训练集。
- 隐含假设：
  - 训练期相机可用且标定准确（CRF 伪标签质量上限即单目 3D 定位精度 1.26m）。
  - RA 图无高度轴，俯仰信息完全放弃。
  - 跨帧 3D 卷积无任何运动对齐（靠网络自己学）。
  - Doppler 弃用。

**代码**：
- https://github.com/yizhou-wang/RODNet（289★，MIT，pushed 2022-08-11，覆盖 WACV+J-STSP 两版）。
- 实际读过的文件：
  - `rodnet/models/modules/mnet.py`：MNet 类，chirp 轴 Conv3d(3,1,1)/s2 + MaxPool3d，forward 逐窗循环。
  - `rodnet/models/rodnet_hgwi_v2.py` L13：RODNetHGwIDCN = MNet → RadarStackedHourglass，可选 DeformConvPack3D（TDC）；TDC 需 pytorch≤1.4+CUDA10.1。
- 依赖 cruw-devkit；数据集官网 cruwdataset.org。

**对 R4Det 的可用点与警告**：
- 可用：
  - OLS/L-NMS 的距离缩放容忍（s·κ）是 radar 证据特有的 NMS 思想，可直接搬进 SGCB 候选精修后的抑制逻辑。
  - CRF"两路概率图逐元素乘"的伪标签融合是证据融合的最朴素可微形式。
  - HGwI 多核时序 inception 是"不同时间尺度并行"的廉价实现。
- 警告 1（依赖"无相机"的程度）：整个方法论的监督信号来自相机+标定——放进 radar-camera 栈时，这套伪标签与真值 GT 冗余、收益归零；只有"无 GT 的域适应/自动标注"场景才保留价值。
- 警告 2：3D 卷积堆帧属于"无对齐直接聚合"，camera-only 的 BEVDet4D 同形态是负增益（B 报告 3.2）；radar RA 图上成立可能因为 heatmap 是功率强度图（静态背景反射也被强化），与"检测动态目标"的需求并不同构，迁移前需重验。
- 警告 3：RadarFormer 作者实测 RODNet 数字不可复现（见卡 6），引用其绝对值时须谨慎。

**核验状态**：
- 2003.01816v2（arXiv HTML）与 2102.05150（ar5iv HTML）全文读毕。
- WACV Table 1/2/3、J-STSP Table II/III/IV/V 数字逐行抄录。
- mnet.py / rodnet_hgwi_v2.py 代码实读。
- CRUW 序列划分数字转抄自 J-STSP Table II 的 fetch 转述（未逐行复核原始表，标低风险未核验项）。
- RRE/RRF：两版论文中均不存在（检索确认）。

---

### 卡 2 · Radar Transformer / RTN（Yataka 等，约 2021-2022，IEEE 付费墙）— 无 arXiv 版（任务书 id 2111.09043 证伪）

**一句话定位**：
定位级卡片——Yataka（后转 MERL）团队的户外 radar transformer/on-line learning 论文谱系的起点；本分支唯一无法建立可核验全文的必选项。

**研究问题**（据多源二手描述）：
- 在 radar data cube（range-azimuth-Doppler）上做在线学习的目标检测/分类。
- 用自车区域回波作为免标注正样本，适配不断变化的户外场景。

**方法（机制细节）**：
- 未核验。
- 仅能确认谱系事实：该团队后续在 arXiv 的可核验延续工作是室内多视角雷达检测 transformer RETR（2411.10293）、时序关联 SIRA（2411.02220）、RAPTR（2511.08387）、MMVR 数据集（2406.10708）——均为室内数据集，非自动驾驶。

**实验设置**：
- 未核验。

**主要结论（数字+表号）**：
- 未核验，不提供任何数字。

**消融要点**：
- 未核验。

**假设与局限**：
- 本卡片本身就是一条重要证据：任务书指定的"Radar Transformer/RTN"无法唯一定位。
- 两次检索摘要分别给出两种互相矛盾的标题：
  - 「Radar Transformer: On-Line Learning for Object Detection with Radar Data Cube」（ICRA 2022, Hitachi 系）。
  - 「... Classifying Pedestrians and Vehicles from Radar Data Cube」（ICRA 2022, MERL 系）。
- au:Yataka 的 arXiv 完整列表（6 篇）中无任何户外论文。
- 命名冲突警告：K-Radar 论文里的 "RTN" 指 Radar Tensor Network（无高度 2D dense conv 基线），与本条无关。

**代码**：
- 未定位到官方仓库。

**对 R4Det 的可用点与警告**：
- 无法基于未核验内容给任何机制建议。
- 可操作的结论：本谱系中"transformer 在 radar-only 上的可核验证据"应引用 RadarFormer（2304.08447）与 TransRAD（2501.17977）；时序在线学习思想由 RECORD（2212.11172）承接——三者均已全文核验。

**核验状态**：
- 身份未能唯一确定，全文未核验。
- 以下事实已核验：2111.09043 为 ORSA 论文（arXiv API）；arXiv 全库 ti/all 检索 "Radar Transformer" 仅 4 篇且均非此谱系（API 列表）；au:Yataka 全列表无户外论文（API）。

---

### 卡 3 · K-Radar（NeurIPS 2022 D&B Track，v4 2023-11-07）— arXiv 2206.08171

**一句话定位**：
4D radar tensor（Doppler×range×azimuth×elevation）全天气基准：35K 帧 + RTNH/RTN 双基线，两个核心结论——高度信息是 3D 检测的关键（+7.3 AP3D），4D radar 在雨夹雪/大雪中不掉点而同构 LiDAR 网络掉 20-30 点。

**研究问题**：
- 4DRT 这种"体量巨大但信息保真"的输入能否支撑端到端 3D 检测。
- elevation 维到底值多少 AP。
- 恶劣天气下 radar 与 LiDAR 的鲁棒性差距有多大。

**方法（机制细节）**：
- 4DRT 传感器：RETINA-4ST 雷达。
  - 分辨率：Doppler 0.06 m/s / range 0.46 m / azimuth 1° / elevation 1°。
  - 量程 118 m，FOV 107°×37°，10 Hz；张量分辨率 64×256×107°×37°（附录 Table 7）。
  - 单序列 4DRT 约 360GB，全数据集 12TB。
- 基线 RTNH（Radar Tensor Network with Height）：
  - 预处理把 4DRT 从极坐标转到笛卡尔 3DRT-XYZ（RoI 内），**Doppler 维直接取均值丢弃**。
  - 骨干 3D Sparse Conv Backbone（3D-SCB，稀疏+子流形卷积）。
  - 稀疏化：**只保留功率 top-10% 的测量值**（dense conv 内存不可行）。
- 基线 RTN（without Height）：同预处理，骨干 2D Dense Conv Backbone（2D-DCB，ResNeXt101 为代表结果），只编码 X,Y。
- 共同结构：FPN 式 neck（TransposeConv2D+concat）+ Faster R-CNN 式 anchor head（0°/90° 两 anchor，每 anchor 8 参数），focal + smooth L1。**无任何 LSTM/记忆机制**。
- 标注链路：3D 框在 LiDAR 点云里人工标注（4DRT 人眼不可读）。
  - 坏天气 LiDAR 失效时用 BEV-2D 辅助。
  - 标注从 LiDAR 坐标系经 1cm/像素校准工具转到雷达系（最大误差 0.5cm）。

**实验设置**：
- 数据：35K 帧、58 序列（20 Daejeon + 38 Gangwon）；93.3K 3D 框、5 类（sedan/bus-truck/pedestrian/bicycle/motorcycle）。
- 天气 7 档（normal/overcast/fog/rain/sleet/light snow/heavy snow）× 昼夜；传感器含 64 线 Ouster os2-64 + os1-128 LiDAR、四目 ZED2i、RTK-GPS+IMU（全防水）。
- 主实验只测 sedan 类（样本最多）。
- 训练：batch 4、11 epochs、Adam lr 1e-3、RTX3090。
- 指标：TP 判据 IoU>0.3（Geiger 式 AP，报 AP3D 与 APBEV）。

**主要结论（数字+表号）**：
- Table 3（高度信息）：
  - RTNH AP3D **47.44** / APBEV **58.39** / 显存 421MB。
  - RTN 40.12 / 50.67 / 520MB。
  - 高度 +7.32 AP3D / +7.72 APBEV，且稀疏卷积更省显存。
- Table 4（对 PointPillars-LiDAR，7 档天气，AP3D）：
  - RTNH total 47.4（normal 49.9、overcast 56.7、fog 52.8、rain 42.0、sleet 41.5、light snow 50.6、heavy snow 44.5）。
  - PointPillars total 45.4（52.3、56.0、42.2、44.5、**22.7、40.6、29.7**）。
  - APBEV：RTNH 58.4（sleet 60.3、heavy snow 56.6）；PointPillars 49.3（sleet **23.1**、heavy snow **30.8**）。
  - LiDAR 在 sleet/heavy snow 相对 normal 掉 22.6~33.5 点；RTNH 基本不掉甚至更高。
- 结论性警告（§4.3/仓库 docs/detection.md）：论文明说"我们不主张 4D Radar 总是优于 LiDAR"。
- KVAN 澄清：论文 v4 全文（24 页 pypdf 检索）与官方仓库（677 文件树检索）均无 KVAN；基线即 RTN/RTNH（+OpenPCDet 系 LiDAR 基线）。

**消融要点**：
- 核心消融就是 Table 3 的"有/无高度"同构对照（backbone 换 3D 稀疏 vs 2D dense，其余全同）。
- 没有记忆/门控类消融。

**假设与局限**：
- 论文自述（§5.1）：4DRT 只有前向 107° FOV（360° 存储 12TB 不可行）。
- 口径偏松：主实验仅 sedan 单类、仅 11 epochs、IoU 阈值仅 0.3。
- 隐含假设与事实：
  - 两条基线都把 Doppler 均值化丢弃，即**官方基线并未利用 Doppler**（Doppler 的价值在后续 CRT-Fusion 等 radar-camera 工作里才兑现）。
  - 标注依赖 LiDAR，坏天气标注质量下降（BEV-2D 辅助）。
  - top-10% 功率阈值是人工超参。

**代码**：
- https://github.com/kaist-avelab/K-Radar（621★；代码 Apache-2.0 / 数据 CC BY-NC-ND；pushed 2026-06-26，活跃）。
- 实际读过的文件：
  - `readme.md`：两阶段预处理叙述——stage1 按 3~10% 密度提取高功率测量、stage2 去旁瓣（旁瓣指示预处理"极大改善定位性能"）。
  - `docs/detection.md` L79-80：RTNH 47.4/49.9/56.7/52.8/42.0/41.5/50.6/44.5 与 RTN 40.1 行，与论文 Table 4 一致；L94：RTNH head 改用 OpenPCDet anchor head 格式。
  - 仓库树：configs/cfg_RTNH.yml、models/backbone_2d|3d。

**对 R4Det 的可用点与警告**：
- 可用 1：top-10% 功率稀疏化 + "3~10% 密度 + 旁瓣指示"预处理（readme）是 radar 证据准入的**信号级先例**——证据准入不止可以发生在候选级（SGDet3D++ AGR），也可以发生在信号级。
- 可用 2：高度信息 +7.32 AP3D 的同构对照是"高度轴价值"的最强公开证据，直接支撑 R4Det 保留高度轴/高度分箱设计（对应项目 c3_height_binning 线）。
- 可用 3：7 档天气分层评估协议可直接搬进实验协议。
- 警告 1：官方基线把 Doppler 均值化——"radar-only 没用好 Doppler"是本分支的系统性空白（见 94 文件问题 1）；R4Det 若在候选级用 Doppler 门控，空白真实存在。
- 警告 2：IoU>0.3 的低阈值 + 单类 + 11 epochs 使其绝对数字与 KITTI 口径（moderate、IoU 0.7）不可比——只能借机制结论，不能借数值。

**核验状态**：
- v4 PDF 全 24 页关键页（p7-10）逐段抽取；Table 3/4 数字逐行抄录。
- GitHub readme/detection.md 实读并与论文数字交叉一致。
- KVAN 不存在：pypdf 全文检索 + 仓库树检索双重确认。
- v1-v3 与 v4 的差异未逐版对比（v4 为 2023-11 修订版，本卡以 v4 为准）。

---

### 卡 4 · Exploiting Temporal Relations on Radar Perception（TRL，CVPR 2022）— arXiv 2204.01184

**一句话定位**：
radar-only BEV 检测+跟踪里"跨帧注意力"路线的代表——不用循环状态、不用运动补偿 warp，只在候选特征级做 masked cross-frame attention，把两帧关系交给数据驱动学习。

**研究问题**：
- 雷达（此处无 Doppler 可用）上如何用最便宜的时间信息提升检测与跟踪。
- 显式运动补偿是否必需。

**方法（机制细节）**：
- 输入：RADIATE 极坐标点云转 ego-centric 笛卡尔 BEV 图（像素值=反射强度体素化）。
  - 关键事实：RADIATE 的 Navtech CTS350-X 雷达**没有 Doppler/速度信息**。
- 流程：
  - 当前帧+过去帧（gap=3 检测；gap=1 跟踪）**通道维拼接**。
  - 共享 ResNet/EfficientNet 主干（U-Net 式三级 skip，下采样 4 倍）。
  - pre-heatmap 选 top-K 候选目标特征（K=8 最优，Fig.6）。
  - **Temporal Relational Layers**：cross-frame attention + self-attention，**帧内 attention 被 mask 禁掉**（只学帧间关系）。
  - positional encoding（D_pos=64）只加在 query/key 上、**不加在 value 上**。
  - 检测头：heatmap + w/l + θ 的 sin/cos + center offset；另有 moving-offset 头（跟踪用）。
- 时序载体明确为"候选级注意力"：
  - **无循环/记忆机制，无 ego-motion 补偿**——空间位移由数据驱动学习（原文："The spatial distance between the same object is conditional on the frame rate and vehicle's motion, and can be learned through a data-driven approach"）。
  - 只用两帧，作者明说不扩展到多帧（中间帧没有合适的拼接次序）。
- 损失：L = L_h + L_b + L_r + L_o。
  - heatmap 用 focal（α=2, β=4）；box 尺寸/朝向/偏移用 Smooth-L1。
- 跟踪：CenterTrack 式贪心欧氏关联（Algorithm 1）。

**实验设置**：
- 数据：RADIATE（61 序列）——train-good-weather 31 seq/22,383 帧；train-good+bad 12 seq/9,749 帧；test 18 seq/11,305 帧。
- 有向框标注+跟踪 ID；行人与行人群被排除；**类别不做区分**（雷达里车辆类别外观相似）。
- 指标：mAP@IoU 0.3/0.5/0.7；跟踪 MOTA/MOTP/IDSW/Frag/MT/PT。

**主要结论（数字+表号）**：
- Table 1（好天气训练，ResNet34-w.TRL）：
  - mAP@0.3/0.5/0.7 = **63.63±2.08 / 54.00±2.16 / 21.08±1.66**。
  - 坏天气加入训练（ResNet18-w.TRL）：58.87±3.31 / 46.42±3.24 / 15.59±2.31。
  - 基线：CenterPoint-OBB-EfficientNetB4 61.15/51.43/20.31；BBAVectors-ResNet34 60.88/51.26/19.86；RetinaNet-OBB-ResNet18 52.50/37.83/8.46。
- Table 2（RADIATE 原文口径 1152×1152，mAP@0.5）：
  - Ours-ResNet34 48.66 / ResNet18 48.02 vs FasterRCNN-ResNet50 45.31 / ResNet101 45.84。
- Table 3（跟踪，好天气训练）：
  - Ours-ResNet34-w.TRL：MOTA 0.3791 / MOTP 0.7188 / IDSW 474 / Frag 527。
  - CenterTrack-ResNet34：MOTA 0.1455 / MOTP 0.7005 / IDSW 802 / Frag 831。

**消融要点**：
- TRL 开关（ResNet18 好天气，Table 1）：
  - 57.48/47.90/16.85 → 62.79/53.11/20.57，即 **+5.31/+5.21/+3.72**（mAP@0.3/0.5/0.7）。
  - 跨帧注意力在严格 IoU 下增益更大。
  - 跟踪 MOTA 0.3293→0.3359。
- 候选数 K：K=8 前单调升、之后降（Fig.6，仅曲线无数值表）。
- 帧 gap：检测 3 / 跟踪 1。
- 无运动补偿消融（因为从未使用）。

**假设与局限**：
- 论文自述：
  - ghost objects（框内一团反射被视作虚影）。
  - 远目标回波淹没在静态杂波（低角分辨率）。
  - 雷达硬件低角/俯仰分辨率；RADIATE 无 Doppler；两帧上限。
- 隐含假设：
  - 两帧间位移可由注意力隐式学（帧率与车速变化大时未验证）。
  - 类别不区分绕开了雷达类间混淆这一硬问题。

**代码**：
- 未找到官方仓库（GitHub 检索无果）。

**对 R4Det 的可用点与警告**：
- 可用 1：这是"实例/候选级时序"（B 报告 §1.1 主流范式）在 radar-only 上的对偶证据：候选预算 K=8 + 帧间 masked attention +5.3 mAP@0.3。
  - 与 StreamPETR 的 top-K 记忆队列哲学同构，但把"运动对齐"也交给 attention 而非显式 anchor 投影。
  - 说明在观测极稀疏、速度通道缺失时，隐式对齐比显式 warp 可行。
- 可用 2：positional encoding 只进 q/k 不进 v 的细节，防止注意力直接搬运几何信息——SGCB 的 cross-frame 分支可参考。
- 警告 1：该机制的成立依赖"两帧、小 gap"——多帧/大 gap 下未验证，且作者明说不扩展；与 R4Det 的多帧记忆目标不同轴。
- 警告 2：类别不区分是规避而非解决；R4Det 的 KITTI 口径必须分车/行人。
- 警告 3（依赖"无相机"）：候选级 cross-frame attention 在相机在场时的对偶物就是 StreamPETR 式记忆队列（已被占）；radar-only 版本的独立价值在于"无速度通道时怎么对齐"——这条经验对 R4Det 的 radar 支路（速度低置信时 fallback）有意义。

**核验状态**：
- ar5iv 全文读毕；Table 1/2/3 数字逐行抄录。
- K=8 结论来自 Fig.6 曲线的 fetch 转述（数值未在表格中，标低精度未核验）。
- venue CVPR 2022 来自 arXiv comment。

---

### 卡 5 · RECORD（2022-12 arXiv v3，未标注 venue）— arXiv 2212.11172

**一句话定位**：
REcurrent Online object detectOR——MobileNetV2 式 2D 卷积里插两级 bottleneck LSTM 的因果循环检测器，0.69M 参数在线逐帧检测 radar RA 图；"循环隐状态"在 radar-only 检测上最干净的正例。

**研究问题**：
- 3D CNN（RODNet-CDC 34.5M、RAMP-CNN 104M）吃时间维太贵且非因果。
- 能否用轻量循环单元逐帧在线处理原始 radar 帧，达到相近精度。

**方法（机制细节）**：
- 编码器：2D convs（MobileNetV2 inverted residual）交错 **2 个 bottleneck LSTM 单元**（Liu & Zhu 式：depthwise-separable 卷积 + LeakyReLU 替代 tanh）。
  - 隐状态 H_k = {h0_k, h1_k}。
  - 递推 E(r_k, H_{k-1}) → (F_k, H_k)；解码器 D(F_k, H_k) → p_k。
  - 解码器 skip 连接把 bottleneck LSTM 隐状态 **concat** 进来（多视角变体的 "Temporal Multi-View Skip Connections" 同思路）。
  - 全模型 LayerNorm 化（LSTM 门内也用）。
- 两种训练制度：
  - buffer（many-to-one，12 帧序列，隐状态每 12 帧重置）。
  - online（many-to-many，32 帧序列，推理时不重置）。
- 代码级（models/record_oi.py）：RecordOI.forward → encoder 返回 st_features_lstm1/lstm2/backbone 三路，decoder 消费——**隐状态即 LSTM 两级特征**；无显式 top-K 筛选；未提供 detach/BPTT 截断说明。
- 输入：
  - RA 图（ROD2021，128×128，逐类 ConfMap 标注）。
  - 多视角变体 MV-RECORD 吃 RAD 立方（CARRADA 256×256×64，RA/RD/AD 三视角分割标注）。
- 损失：ROD2021 用 BCE；CARRADA 用 weighted CE + dice。
- 与 3D CNN 对比要点：3D 方法非因果（要看整个窗口）且重；RECORD 0.69M 参数 / 0.95 GMACS / 6.2ms。

**实验设置**：
- ROD2021：CRUW 子集，50 seq（40/10 分），30fps，3 类；测试集 70% 在评测平台出数。
- CARRADA：30 seq，10Hz，ped/cyclist/car/background，RA/RD 分割标注。
- 指标：OLS 系 AP/AR（0.5–0.9 步 0.05）；CARRADA 用逐类 IoU/mIoU。

**主要结论（数字+表号）**：
- Table I（ROD2021，5 seed 最优）：
  - RECORD online AP **73.5** / AR 81.2（0.69M、0.95 GMACS、6.2ms）。
  - buffer AP 72.8 / AR 82.8（5.0 GMACS、61.6ms）。
  - 基线：DANet 71.9/80.7；UTAE 68.4/78.4；T-RODNet 69.9/79.5。
  - **no-lstm 多视角 65.5 / 单视角 59.5**——循环状态在单视角上 +10.3 AP。
- Table V（CARRADA mIoU）：
  - MV-RECORD buffer：RA 44.5（TMVA-Net 41.3、MV-Net 26.8）；RD 63.2（TMVA-Net 58.7）。
  - RD 单视角 online 61.7 且参数少 8 倍（0.69M vs 5.6M）。
  - cyclist IoU 相对 TMVA-Net 翻倍（buffer 20.1 vs 8.6）。

**消融要点**：
- Table II（ConvRNN 类型，RA）：bottleneck LSTM **69.8±2.2** / **ConvGRU 69.7±2.4** / ConvLSTM 66.63±3.28（1.0M、11.6 GMACS）——门控类型几乎不影响，效率决定选择。
- Table III（skip 连接方式）：concat **69.8** / add 64.4 / none 63.7——**concat vs add 差 5.4**，比换循环单元重要。
- LSTM 移除见 Table I（multi 65.5 / single 59.5）。

**假设与局限**：
- 论文自述：
  - MV-RECORD online 训不动（找不到合适训练设置）。
  - CARRADA 10Hz 低帧率限制循环层可学内容（RA 视角尤甚）。
  - LayerNorm 占多视角模型推理时间高达 90%。
  - 建议实用化只用单视角（RAD 立方计算与存储负担大）。
- 隐含假设：
  - 30fps 高帧率下相邻帧隐式对齐可行。
  - 隐状态是全空间卷积图（非候选级），信息瓶颈靠通道数控制。
  - 未讨论 BPTT 截断细节（buffer 12 帧重置是最接近截断的机制）。

**代码**：
- https://github.com/colindecourt/record（22★，Apache-2.0，pushed 2023-04-25）。
- 实际读过：
  - `models/layers/bottleneck_lstm.py`：L6 BottleneckLSTMCell（W/Wy/Wi/Wbi/Wbf/Wbc/Wbo 卷积组）；L32 LeakyReLU；L37-40 norm='layer' 时各门 GroupNorm(1,C)；L53 forward(x,h,c)；L97 init_hidden；L108 BottleneckLSTM。
  - `models/record_oi.py`：L13 RecordOI；L35 encoder 三路输出。

**对 R4Det 的可用点与警告**：
- 可用 1（最重要）：与 R4Det 的 ConvGRU/RSSM 记忆**同构**的 radar-only 最强正例，三个可复用结论：
  - (a) ConvGRU ≈ bottleneck LSTM（69.7 vs 69.8）——门控类型不是关键，别在门控变体上花消融预算。
  - (b) **状态回注方式（skip concat vs add）值 5.4 AP，比换循环单元重要一个量级**——对应检查 SGCB/CBM 的读出是 concat 还是 add。
  - (c) online 无重置成立（32 帧窗训练），与 B 报告 P2"前向状态携带、每帧梯度"共识一致。
- 可用 2：单视角 online 6.2ms 的效率证据说明"循环状态不需要贵"。
- 警告 1（依赖"无相机"）：RECORD 的循环状态价值来自观测极稀疏（单张 RA 图信息量小，状态补充时间信息）。
  - 相机在场时每帧观测信息量倍增，同一状态的边际收益会被稀释。
  - B 报告 §1.1-4 的 CRT-Fusion 证据（dense 循环在 camera-only 上负增益）提示迁移风险集中在 dense 状态。
  - RECORD 是"全空间卷积隐状态"，正是 CBM 候选级记忆所反对的形态——迁移时应换载体而非照搬。
- 警告 2：RECORD 无 Doppler 输入（ROD2021 RA），其状态学习不依赖速度监督——这既是可迁移性优点，也意味着它无法回答"状态该不该装速度"。
- 警告 3：ROD2021 口径（OLS AP）与 KITTI 3D IoU 口径差异大。

**核验状态**：
- ar5iv v3 全文读毕；Table I/II/III/V 数字逐行抄录。
- bottleneck_lstm.py / record_oi.py 实读。
- venue 未标注（GitHub 引用同为 preprint）——如实记录。
- RRE/RRF：本文亦不存在。

---

### 卡 6 · RadarFormer（SCIA 2023，MBZUAI）— arXiv 2304.08447

**一句话定位**：
把 RODNet 的 CRUW/CO 协议搬到 MaXViT 多轴注意力上，用 1/10 参数量打平 RODNet——价值一半在效率证据，一半在"RODNet 数字不可复现"的诚实记录。

**研究问题**：
- radar RA 热图检测的 CNN 主干（61M 参数、47664 GMACs）能否换成多轴注意力主干，在精度不降的前提下大幅压缩。

**方法（机制细节）**：
- 输入：CRUW RAMap 128×128。
  - 保留 chirp 0/64/128/192 四个（原始 256 chirps）。
  - 实/虚通道与 chirp 维先合并——channel-chirp-time merging 模块（RODNet M-Net 的扩展），时间维降采样成 2D 并保留残差连接到上采样流。
- 主干：MaXViT（MBConv 倒残差块 + 块内 window attention + 网格 grid attention，局部+全局两轴）。
  - encoder-only，无检测 decoder；patch 用标准位置编码。
  - 接卷积+上采样块出 ConfMap。
- 监督用 CO（相机单目）协议，评测走 OLS+L-NMS。
- 规模：6.42M 参数 / 2123 GMACs vs RODNet 61.22M / 47664 GMACs（"约 20 倍 MAC、10 倍大小"）。

**实验设置**：
- CRUW 约 40 万帧；40 序列训练 / 10 测试（测试标注私有，走 ROD2021 平台）。
- 3 类；CO 监督（刻意选 RODNet 的较难设定）。
- 指标：AP/AR over OLS 0.5–0.9 步 0.05。

**主要结论（数字+表号）**：
- Table 1（CO 监督，AP/AR）：
  - RadarFormer **77.18 / 83.45**。
  - RODNet（原文报告值）77.40/80.80。
  - **RODNet*（作者用公开模型重训）72.32/79.62**。
  - 2D CNN 71.58/81.52；2D Transformer 75.03/81.99。
- Table 2（推理）：RadarFormer 84.35 ms / BP 700 ms vs RODNet 148.17 ms / 1920 ms。

**消融要点**（正文叙述，无独立消融表）：
- MaXViT 窗 8/16/24/48 均劣于 32（差 1-2%）。
- HiLo attention 上限 74.2；HRFormer 参数 872.9M 且效果差。
- 空间核调优 75.10→77.18。
- 训练 stride 重叠 ≥50-75% 带来约 +10%（"a jump of around 10%"）。
- MLP ratio 20-150 区间最优。

**假设与局限**：
- 论文自述：
  - 会预测出 GT 里不存在的目标（部分为标注噪声）。
  - 近距相邻目标漏检。
  - **"The exact values of RODNet were not replicable"**——官方模型在其数据划分上掉 5.08 AP。
- 隐含假设：CO 监督上限（未用 CRF）；ConfMap 协议本身无高度无速度。

**代码**：
- https://github.com/YahiDar/RadarFormer（30★，无 license 字段，pushed 2023-10-21）。未深读代码。

**对 R4Det 的可用点与警告**：
- 可用 1：复现性警示是本分支最重要的方法论产出之一——radar-only 文献横向数字不可直接比（同协议重训差 5 AP）。
  - 对 R4Det 的意义：任何"打平/超过某 radar-only 方法"的声明必须自己重训对照，不能引用原文数字。
- 可用 2：多轴注意力（window+grid）在 128×128 小图上以 1/10 参数打平大 CNN——若 SGCB 想引入注意力读出，这是效率参照。
- 警告 1：其结论均在 CRUW 的 2D RA + OLS 口径内，无 3D 框、无高度；向 KITTI 3D 口径迁移时全部需要重验。
- 警告 2：注意力超参结论（窗 32、MLP 20-150）是 CRUW 特定的弱结论，不值得迁移。

**核验状态**：
- ar5iv 全文读毕；Table 1/2 数字逐行抄录。
- 消融数字来自正文叙述的 fetch 转述（无表号，标"正文级"）。
- venue SCIA 2023 来自 arXiv comment。

---

### 卡 7 · SMURF（IEEE T-IV 2023，v3 2023-10-05）— arXiv 2307.10784

**一句话定位**：
4D radar 点云上的"pillar 几何分支 + KDE 密度分支"双表征融合——把点云密度场做成辅助证据通道，以 PointPillars 级的简单结构在 VoD/TJ4D 上拿到当时的 radar-only SOTA。

**研究问题**：
- radar 点云比 LiDAR 稀疏且不均匀，单一 pillar 表征丢失"回波密度"信息。
- 把密度显式建模成独立表征并融合，值多少 mAP。
- radar-only 能否追平/超过 camera+radar 融合。

**方法（机制细节）**：
- 输入：点云（非原始 tensor）。
  - VoD 用 5-scan 累积点云 `[x,y,z,RCS,v_r,v_rc,τ]`；TJ4DRadSet 单帧 `[x,y,z,v_r,SNR]`。
  - 选数据集时刻意排除 K-Radar，理由是其点云"只有 (x,y,z) 特征"缺 Doppler——与"K-Radar 官方基线丢弃 Doppler"互为印证。
- 分支 1（pillar 化）：PointPillars 式 pillar（0.16m）。
  - 每点特征加质心/几何中心偏移 `[x_c,y_c,z_c,x_p,y_p,z_p]`（Eq.1）。
  - 稀疏 (D,P,N) 张量 → (C1,H,W) 伪图。
- 分支 2（KDE 密度场）：
  - 对 (x,y,z,Doppler) 四维做多带宽高斯核密度估计（Eq.2-4），归一化（Eq.5-7）。
  - 体素化 0.16×0.16×0.24m，走 3D 子流形稀疏卷积 + 稀疏卷积（ML block）。
  - 出两张伪图（每带宽一张）。
- 融合：MRFF——**纯通道 concat**（无 attention）；再 MSFF（FPN 式多尺度融合）上采样至 160×160。
- 头：anchor-based 单阶段头（PointPillars 式）。
- 损失：SmoothL1(bbox) + focal(cls) + dir（Eq.8/11/13）。
- 训练：AdamW lr 1e-3，batch 16，V100，MMDetection3D。

**实验设置**：
- VoD（entire annotated area 与 driving corridor 两口径）、TJ4DRadSet（70m 内）。
- IoU 阈值：VoD 车 0.5、行人/骑行者 0.25；TJ4D 车/卡车 0.5、行人/骑行者 0.25。
- 报 AP_3D / AP_BEV 及 mAP。

**主要结论（数字+表号）**：
- Table II（VoD 5-scan，entire area AP3D）：
  - SMURF mAP3D **50.97**（car 42.31 / ped 39.09 / cyc 71.50）、mAPBEV 56.77。
  - 对照：RadarPillarNet 46.01、PointPillars 45.18、CenterPoint 45.42、PillarNeXt 42.23。
  - driving corridor：mAP3D 69.72 / mAPBEV 72.05（RadarPillarNet 65.86）。
- Table III（TJ4D）：
  - SMURF mAP3D **32.99**（car 28.47 / ped 26.22 / cyc 54.61 / truck 22.64）、mAPBEV 40.98。
  - 对照：RadarPillarNet 30.37/39.24、RPFA-Net 29.91、PointPillars 28.31。
  - 例外：ped AP3D 低于 PointPillars 的 28.33；car APBEV 低于 RadarPillarNet 的 45.72。
- Table IV（vs camera+radar 融合 RCFusion）：VoD SMURF 50.97 vs 49.65（+1.32）；TJ4D 32.99 vs 33.85（-0.86，可比）——radar-only 在 VoD 上反超同数据融合法。
- Table V（速度）：23.1 FPS vs RCFusion 4.7-10.8。

**消融要点**：
- Table I：
  - 去 pillar 只留 KDE：VoD mAP3D **26.97** / TJ4D **12.27**——**密度场单独用会崩**。
  - 去 KDE 只留 pillar：VoD 48.04，KDE 带来 **+2.93** mAP3D（逐类 car +1.20 / ped +2.00 / cyc +5.58）。
  - TJ4D 29.97→32.99（**+3.02**），骑行者 +5.52 / 卡车 +3.70。

**假设与局限**：
- 论文自述：
  - KDE 对背景密点无效（"points from background objects such as trees can also be dense"）。
  - TJ4D 行人/车点稀疏限制 KDE 提取（解释了对 PointPillars 的个别败绩）。
  - KDE 只作辅助特征。
- 隐含假设：
  - Doppler 可用且可靠（进 KDE 核）。
  - 5-scan 累积（VoD）本身是免费时序增益，论文未把"累积 vs 单帧"拆出来。

**代码**：
- 未找到官方仓库（GitHub 检索无果）。

**对 R4Det 的可用点与警告**：
- 可用 1：KDE 密度分支是"密度/支持度作为独立证据通道"的最简实现，与 R4Det 的 radar support 门控、CBM 证据准入同族。
  - 其消融给出关键边界——**密度证据必须挂在结构化几何载体（pillar）上**，独立使用崩溃（26.97 vs 50.97）。
  - 与 B 报告 P5 的"门控无干净几何前提时负贡献"（Sparse4D-Radar AMG -0.31）在两个模态里互证。
- 可用 2：radar-only 反超 radar-camera 融合（VoD +1.32）是"相机证据并不必然有用"的直接数据点，可用于论证弱观测分层评估里相机失分的场景。
- 警告 1（依赖"无相机"）：SMURF 的 Doppler 进 KDE 核——在 radar-camera 栈中相机深度/运动特征与 KDE 密度功能重叠，融合头若已有相机流，KDE 通道的边际收益未知（文献无此消融）。
- 警告 2：VoD 5-scan 累积未与单帧对照，其 mAP3D 50.97 里有隐式时序成分；与 RadarNeXt 的 VoD 50.48（同为 5-scan）口径一致，但与 TJ4D 单帧数字（32.99）跨数据集不可比。

**核验状态**：
- ar5iv v3 全文读毕；Table I/II/III/IV/V 数字逐行抄录。
- venue（IEEE T-IV）来自 arXiv comment。

---

### 卡 8 · RadarNeXt（2025-01，arXiv preprint）— arXiv 2501.02314

**一句话定位**：
4D radar 点云上的实时化之作——Rep-DWC 重参数化主干 + 单点 DCNv3 的 MDFEN neck，0.9-1.6M 参数跑 67-84 FPS，证明 pillar 路线的效率上限；"reliable"指精度/鲁棒性，无概率校准含义。

**研究问题**：
- radar-only 检测能否在边缘算力（Jetson Orin）上实时，且精度不显著落后 SOTA。

**方法（机制细节）**：
- 输入：VoD（5-scan，特征 [x,y,z,RCS,vr,vra,t]）与 TJ4D（单帧，[x,y,z,vr,R,SNR]）点云 pillar 化（0.16×0.16×5/6m），伪图 320×320×64 / 432×432×64。
- 主干 Rep-DWC：MobileOne 式可重参数化 depthwise 卷积——训练多分支、推理单分支；三阶段（3+5+5 层）。
- neck MDFEN：**单层 DCNv3 只放在最大尺度特征图的位置④**（N=4 组）+ PAN + FPN。
- 头：anchor-free CenterHead（PillarNeXt 式）。
- 损失：focal + L1 + IoU + dIoU + MSE corner（CenterFormer 式）加权组合。
- 无时序/记忆机制（VoD 的 5-scan 累积是数据层时序）；无不确定性组件。

**实验设置**：
- 同 SMURF 口径（VoD/TJ4D，IoU 0.5/0.25）。
- 报 mAP、FPS（RTX A4000 与 Jetson AGX Orin）、参数量。

**主要结论（数字+表号）**：
- Table I：
  - RadarNeXt(MDFEN)：1.580M，VoD mAP **50.48**（car 37.44/ped 41.83/cyc 72.16）、TJ4D **32.30**（car 26.24/ped 24.55/cyc 59.78/truck 18.64），67.10 FPS（A4000）/28.40 FPS（Orin）。
  - RadarNeXt(FPN)：0.899M，47.98/31.84，**83.57/33.07 FPS**（最快，"比 PointPillars 快 24%"）。
  - 对照：SMURF 50.97/32.99 但 24.70/11.60 FPS；RadarPillars 50.70（仅 VoD）；MUFASA 50.24/30.23；LXL-R 46.84/30.79；PointPillars 48.72/30.09（67.40/27.17 FPS）；SECOND 39.39/28.51；CenterPoint 45.83/27.90；PillarNeXt 39.98/18.26。
  - 定位自述："radar 检测器中 VoD 第三、TJ4D 第二"。

**消融要点**：
- Table II（主干）：Dense+FPN 4.726M/48.89/72.33 FPS vs RadarNeXt(FPN) 0.899M/47.98/83.57 FPS——参数 **-71%**、速度 +9%（A4000）/+5%（Orin），精度持平。
- Table III（DCNv3 位置）：位置④ **50.48** vs ①48.09 / ②47.45 / ③48.35 / ⑤49.13；**多点①②④反而降到 46.96**——可变形卷积单点注入优于多点。

**假设与局限**：
- 论文自述：
  - 精度低于 SMURF（VoD -0.49 / TJ4D -0.69）。
  - 静止目标检测待改进（future work 提"efficient attention mechanisms"）。
  - DCNv3 拖慢推理。
- 隐含假设：
  - pillar 化足够表达 radar 点云（高度信息压进 pillar 特征而非显式建模）。
  - "reliable"仅指对稀疏/噪声的精度鲁棒。

**代码**：
- https://github.com/Pay246-git468/RadarNeXt（32★，Apache-2.0，pushed 2025-12-10，活跃）。未深读代码。

**对 R4Det 的可用点与警告**：
- 可用 1：DCNv3 位置消融（单点④最优 50.48，多点①②④劣化至 46.96）是"对齐算子应集中注入而非铺开"的直接证据。
  - 与 R4Det 基座 DGTF 的 DCNv2 对齐分支单点设计互证（B 报告 P4-5），可用于 SGCB 对齐分支的设计辩护。
- 可用 2：Rep-DWC 重参数化是部署期效率手段，若 R4Det 需要车端演示可参照。
- 警告 1（依赖"无相机"）：本卡的"实时"比较（67-84 FPS）在 radar-camera 栈中无意义——融合管线瓶颈在相机编码器，radar 分支提速不改变系统瓶颈。
- 警告 2：其 VoD 50.48 vs SMURF 50.97 的 -0.49 差距在 5-scan 口径内；两者都未拆"累积 vs 单帧"，时序贡献被口径吸收。

**核验状态**：
- ar5iv v1 全文读毕；Table I/II/III 数字逐行抄录；FPS/参数量出自同表。
- venue 为 arXiv preprint（8 pages/5 figures/3 tables comment，未见期刊收录记录）。

---

### 卡 9 · TransRAD（IEEE Trans. Radar Systems 2025）— arXiv 2501.17977

**一句话定位**：
把 RetNet 的"空间衰减注意力"（Manhattan 距离 decay）当作雷达亮斑先验搬进 RAD 立方检测，Doppler 维不当序列而当 z 回归通道——radar tensor 路线 2025 年的代表。

**研究问题**：
- RAD（range-azimuth-Doppler）立方上，plain transformer 在噪声与类不平衡下难收敛（T-RODNet 22.57、RadarFormer 38.09 AP0.3）。
- 带空间衰减先验的 retention 结构能否稳定训练并吃下全部信号级信息。

**方法（机制细节）**：
- 输入：RADDet 的 RAD 立方（3D-FFT 后 256×256×64），Doppler 维最近邻插值到 256 → (256,256,256)。
  - 数据仅晴天采集（"real road environments under sunny conditions"）。
- 主干 RMT：块 = CPE（3×3 DWConv 位置编码）+ MaSA + FFN。
  - MaSA 把 RetNet 的一维 decay 推广成 2D 双向空间衰减 **D = γ^(|xₙ−xₘ|+|yₙ−yₘ|)**——注意力随 Manhattan 距离衰减，与"雷达目标亮核强、边缘弱"的物理先验对齐。
  - 前三 stage 用 decomposed MaSA，末 stage 用全 MaSA；stage 间 Patch Merging；Local Context Enhancement（DWConv）补局部特征；嵌入维 32/64/128/256。
  - **无时序 retention**：retention 是纯空间 2D 机制，与 RetNet 原版的序列递推不同——"Retentive"之名在此是空间先验而非状态记忆。
- neck：YOLOv8 式 FPN（top-down + C2f）。
- 头：anchor-free 解耦四头——objectness / 分类 / RA 平面 2D 框 / **Doppler 头回归 [z1,z2]** 出 3D 框。
  - Doppler 作为通道携带高度信息，避免 3D CNN/3D 特征图。
- 损失：CIoU+DFL（RA）、focal（objectness/分类，逆频率类权重，最低 0.05）、Smooth L1（Doppler）、IoU（3D 框）。
  - TAL（K=10）标签分配；总损失权重 α=[30,7.5,7.5,0.5,1.5,5.0,5.0,80,40]，后段迁移学习再调。
- LA-NMS：分类后跨类抑制——IoU>0.1 且类别不同的框去掉（解决"同物不同类"重复检出）。

**实验设置**：
- RADDet；3D AP 阈值 0.3–0.7 步 0.1；2D（RA/RD 平面）0.5–0.9。
- 6 类（person/bicycle/car/motorcycle/bus/truck）；报 FLOPs/参数/推理时延。

**主要结论（数字+表号）**：
- Table I（3D AP0.3→0.7）：
  - TransRAD **61.90 / 50.89 / 38.76 / 25.54 / 13.17**。
  - RadarResNet 52.90（AP0.3；8.07M，16.57ms）；RODNET-CDC 51.12（36.89M，21.40ms）；RODNET-HG 37.14；RAMP-CNN 44.04（487 GFLOPs）；T-RODNet 22.57；RadarFormer 38.09；YOLOv8 42.01（1.36 GFLOPs，5.49ms）。
  - TransRAD 自身 5.78M / 2.16 GFLOPs / 4.37ms。
- Table II（2D AP0.5）：RA 55.90、RD 51.80。

**消融要点**：
- Table III（3D AP0.3 起点 61.90）：
  - FPN 换单尺度 55.51（**-6.39**，最大单项）。
  - 解耦头换耦合头 59.75；去 2D+center loss 59.76；去 LA-NMS 59.14。

**假设与局限**：
- 论文自述：
  - 偶发误分类与漏检（Fig.5 摩托车漏检例）。
  - plain transformer（T-RODNet/RadarFormer 型）在 RADDet 上难收敛。
  - 未来工作含"更多样复杂环境"。
- 隐含假设：
  - RADDet 仅晴天——所有鲁棒性含义未经验证。
  - Doppler 维插值到 256 带来信息膨胀（分辨率 64→256 无新信息）。
  - z 回归精度受 Doppler 分辨率限制。

**代码**：
- https://github.com/radar-lab/TransRAD（26★，GPL-3.0，pushed 2025-09-24）。未深读代码。
- 命名警告：勿与 YahiDar/TransRadar（24★，RAD 立方 transformer，综述 2306.04242 Table II 里的 "TransRadar"，RADIal 上 AP 97.30）混淆——两个不同工作。

**对 R4Det 的可用点与警告**：
- 可用 1：MaSA 的"距离衰减注意力"是把 radar 证据的空间置信先验（亮核→边缘）直接写进注意力权重的实现。
  - 与 SGCB 的"几何条件化精修"同族：几何先验可以进算子权重而不只是进 gate。
- 可用 2：Doppler-as-z-channel 是"不用 3D 特征图出 3D 框"的轻量方案——若 R4Det 要从 2D BEV 头扩高度轴，这是最低成本路径。
- 可用 3：LA-NMS 跨类抑制（IoU>0.1）与逆频率类权重处理类不平衡——KITTI 口径下类别不均衡（行人少）可直接借鉴。
- 警告 1（依赖"无相机"）：RAD 立方信息密度极高（256³ 输入）但信息保真依赖雷达原始数据；融合栈中相机直接提供语义，"从信号级重建语义"的整条路线收益会被相机稀释——TransRAD 在融合栈中的可迁移部分只有衰减注意力先验与 LA-NMS。
- 警告 2：晴天-only 数据，任何"鲁棒"声明不适用。

**核验状态**：
- ar5iv v1 全文读毕；Table I/II/III 数字逐行抄录。
- venue（IEEE Trans Radar Systems）来自 arXiv comment。

---

### 卡 10 · 4D Millimeter-Wave Radar in Autonomous Driving: A Survey（综述，v4 2024-04-26）— arXiv 2306.04242

**一句话定位**：
4D mmWave 雷达自动驾驶综述——本分支用它做雷达-only 方法的谱系定位与口径对照表（RPC 点云系 vs pre-CFAR 信号系），并收集本库未单列卡片的方法数字。

**研究问题**：
- 4D 雷达（range/azimuth/elevation/Doppler 全维）在自动驾驶中的信号处理、数据生成、感知、SLAM 与数据集全景。

**方法（分类框架，Table II / §IV）**：
- **A. Radar Point Cloud（RPC）系**（§IV-A）：
  - LiDAR 基线改雷达：PointPillars / CenterPoint / PillarNeXt。
  - 雷达特化：RPFA-Net (2021)、MVFAN (2023)、RadarPillarNet/RPNet (2023)、LXL-R (2023)、SMIFormer (2023)、SMURF (2023)、RadarMFNet (2023)。
  - 子主题："Distinctive Information"（elevation/Doppler/RCS 编码，§IV-A1）与 "sparsity and irregularity"（多帧累积、KDE、attention，§IV-A2）。
- **B. pre-CFAR 信号系**（§IV-B）按输入分：
  - 4D tensor：RTNH / E-RTNH。
  - RAD 立方：TransRadar。
  - RD 图：FFTRadNet / T-FFTRadNet / FFTDASHNet。
  - RA 图；raw ADC：ADCNet / T-FFTRadNet。
- 雷达-only 挑战的原文口径：
  - 点云稀疏/噪声"显著重于 LiDAR"（§I）。
  - 角分辨率"远劣于 LiDAR"（IV-A2）。
  - "大量点分布在地面以下"（IV-A2）。
  - pre-CFAR 数据前景/背景比严重失衡（IV-D）。
  - Doppler 作为优势处理（ego 速度/运动补偿，§V-A），**全文无 Doppler ambiguity 的机制级讨论**。

**实验设置（数据集对照，Table III / §VI）**：
- Astyx 0.5K（首批 4D 数据集）。
- RADIal 25K（8.3K 标注，raw ADC）。
- VoD 8.7K；TJ4DRadSet 40K（7.8K 标注）。
- K-Radar 35K（唯一 4D tensor 多天气）。
- Dual Radar 50K（10K 标注）；SCORP 3.9K（低俯仰 30°）。
- Radatron 152K（16K 标注，RA 数据）。
- SLAM 向：ColoRadar 108K / MSC-RAD4R 90K / NTU4DRadLM 61K。
- RADIATE 未收录。

**主要结论（数字+表号）**：
- Table II 抽样：
  - VoD 3D/BEV：SMURF 50.97/69.72†、SMIFormer 48.77/71.13†、LXL-R 46.84/68.51†、RadarPillarNet 46.01/65.86†（†=5 帧累积口径）。
  - Astyx Easy/Mod/Hard：MVFAN 45.60/39.52/38.53、RPFA-Net 38.85/32.19/30.57。
  - **TJ4D 3D：RadarMFNet 42.61† vs SMURF 32.99**（同数据集同类方法差近 10 点，口径差异未解释——见 94 文件）。
  - K-Radar：E-RTNH 47.90/59.40 vs RTNH 47.44/58.39（3D/BEV）。
  - RADIal：FFTDASHNet 分割 mIoU 85.58 / 检测 AP 96.53；TransRadar 81.10/97.30。
- 能力上限定位：VoD 上最好 radar-only 达 47.0 mAP，"仍远低于 64 线 LiDAR 的 62.1 mAP"（IV-A1）。

**消融要点**：
- 不适用（综述）。

**假设与局限**：
- 引用截止约 2024 初；未覆盖 RADIATE。
- radar-only 与融合方法混编（§IV-C），需自行区分。
- 对 Doppler ambiguity、多径的机制级讨论缺失（与 94 文件问题 1 呼应）。

**代码**：
- 不适用。

**对 R4Det 的可用点与警告**：
- 可用：RPC 系 vs pre-CFAR 系的二分法是 related work 分节的现成骨架；Table III 数据集对照可直接进论文 dataset 段；"radar-only 上限 47.0 vs LiDAR 62.1"是论证 radar 证据需要相机互补的标准引用。
- 警告：其 Table II 数字来自各原文的异质口径（† 累积标记、IoU 阈值不一），横向比较必须回原论文核对——RadarMFNet 42.61 与 SMURF 32.99 的同表并置就是反例。

**核验状态**：
- ar5iv（v4）读毕；Table II/III 数字与挑战引语逐条抄录。
- 各数字的原始出处论文（SMIFormer/MVFAN/RadarMFNet/FFTDASHNet 等）未逐篇回查原文——标注为"二手数字，未核验原始表"。

---

## 附：本文件核验覆盖统计

- 全文级核验（逐表抄数）：RODNet 双版（2003.01816v2 + 2102.05150）、K-Radar（v4 PDF）、TRL（2204.01184）、RECORD（2212.11172v3）、RadarFormer（2304.08447）、SMURF（2307.10784v3）、RadarNeXt（2501.02314）、TransRAD（2501.17977）——8 篇。
- 定位级（无全文可核验）：Radar Transformer/RTN（1 篇，如实标注）。
- 综述（分类框架 + 二手数字标注）：2306.04242。
- 代码实读：RODNet（mnet.py、rodnet_hgwi_v2.py）、RECORD（bottleneck_lstm.py、record_oi.py）、K-Radar（readme.md、docs/detection.md）。
- 其余仓库仅核查存在性/活跃度/许可证：RadarNeXt（32★/Apache-2.0/活跃）、TransRAD（26★/GPL-3.0）、RadarFormer（30★/无 license）、Radatron（16★）。
- SKIP 项：RadarDet、RadarMFNet（arXiv 无法定位）；Radatron（无 arXiv，Springer 付费墙）；PF-RadarNet（不存在）；KVAN（不存在）；RTN 全文（IEEE 付费墙，检索无法唯一定位）。
