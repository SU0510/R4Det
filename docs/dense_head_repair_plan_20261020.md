# Dense head 修复：raw 几何、真实质量、排序一致性（2026-10-20）

## 决策

修复训练中的 dense head，而不是继续 post-NMS Truck-only reader。此次是工程修复路线，不声称 RSSM 创新，也不承诺 AP 增益。三个问题顺序明确：产出好 raw 框；学真实框质量；让同一质量进入 pre-topK/NMS 排序。

## 本次独立证据，不用历史结论替代源码

运行工具 `tools/probe_dense_head_contract.py`；**修正后**报告 `/data/lurui/work_dirs/dense_head_contract_cpu_20261020/report_legacy.json`（仓库副本 `docs/evidence/dense_head_contract_cpu_20261021_legacy.json`）。冻结 source `/data/lurui/work_dirs/pre_nms_safe_parallel_20261019/source`；config 为 GPMSF armA dense BPTT1 source 的落盘配置。配置、训练标注和七个源码文件 SHA 均在报告中。未修改 source，未占用 GPU，未训练。

> 2026-10-21 更正：初版报告没有在导入 box structure 前启用 `training_old_version.use_old_version()`，因此用了新 Box3DMode 分支，GT 的 local x/y 被对调。下文的尺寸顺序、residual 和梯度数字均以修正后的 legacy 报告为准；初版报告只保留为错误证据链。

1. source 的 legacy quality 为 `exp(-xy_error / gt_xy_diagonal)`，不看预测尺寸、z、yaw；中心和 bottom-z 相同、三维尺寸全翻倍，target=1 而真实包含关系 IoU=0.125。所有类别都受此缺陷影响；小类较宽松评测不等于机制正确。
2. source 分类为二值 FocalLoss，分配为正的框都使用类别目标1，不对 decoded 几何质量负责。legacy source 推理不使用 quality，不能把其当前低分现象归因于 legacy quality 参与排序。
3. 在真实训练 legacy 约定下，GT 前两维为局部 x/y size：Cyc 中位数 `[0.7560,1.7895]`、Car `[1.8308,4.5212]`、Truck `[2.6735,10.0189]`。source sizes `[0.78,1.77]` / `[1.84,4.56]` / `[2.66,10.76]` 已经与 GT tensor 顺序一致；Ped 的 `[0.60,0.80]` 也接近 GT `[0.6273,0.6555]`。因此 Car/Truck/Cyc 不存在需要交换 local xy 的 source 参数化错误。
4. 全部未增强 train：5706帧、23029个 xy 范围内四类 GT。为每个 GT 选本类模板的 nearest-BEV 最大 overlap（不考虑 GT 竞争），编码再 decode 通过。legacy 下 source abs(log xy residual) 中位数为 Cyc `[0.1183,0.0639]`、Car `[0.0463,0.0566]`、Truck `[0.1096,0.2934]`；交换 xy 后恶化到 `[0.8507,0.8304]`、`[0.9126,0.8990]`、`[1.3925,1.3262]`。相对误差超过 0.7 的 GT 数也从 Cyc/Car/Truck `2/0/99` 增至 `5077/11030/3632`。这是训练目标困难度证据，不是 learned error 或 AP 因果证明。
5. 同一选择下，正弦 yaw 残差在预测 residual=0 附近的梯度因子 `abs(cos(target_residual))` 中位数：legacy source 为 Ped/Cyc/Car/Truck `0.8046/0.9963/0.9986/0.9991`，交换 xy 后为 `0.5958/0.0855/0.0521/0.0406`。只描述零预测附近，不描述现有收敛 checkpoint 梯度。前128个/类独立 float64 几何显示 source 与交换参数的 exact anchor-IoU 中位数近似相同（Car `0.4797` 对 `0.4796`），因为 rotation=1.57 可交换长宽；不能拿近似 IoU 抵消 residual/地理轴已明显错位的事实。Truck 仍有 92/3632 GT 在中心最优时低于 `min_pos_iou=.35`，该结论不受本次 box 约定修正影响。
6. source 最终 head 特征 `[C,248,216]` 是 `[C,y,x]`，不能因中间 RSSM 使用 `[x,y]` 就误用 `x_major=True`。head 原 anchors endpoint x0..70.4、y-40..40；实际 feature cell center x0.16..68.96、y-39.52..39.52，最大偏移 `[1.44,0.48]m`。偏移不是已证明的系统预测残差，网络可部分补偿；必须训练验证，不能直接替换旧 checkpoint 的 decode grid。
7. 未增强 train Truck 92/3632（2.53%）即使中心最优也低于 min_pos_iou=.35；其他类0。不是大部分 Truck 都无正样本资格；不应先开展动态分配/anchor 模板搜索。大于阈值不等于实际分配，仍受 GT 竞争影响；增强也会改变结果。
8. 已有 cache 一个实际 record 的 `observation.bev` 是 `[256,248,216] float16`，支持不用重跑 RSSM 的 head 训练；现有544帧只是筛选子集，不足以替代完整 train 正式训练。

## 统一实现方案

### G：修复 raw head 的参数化与几何监督

- 冻结 backbone/fusion/RSSM；只训练 head，使用 head 输入 BEV 缓存，不使用 post-NMS 筛选样本。训练和验证都对完整 dense anchors 解码。
- 保留 source 的 Cyc/Car/Truck anchor sizes；legacy 探针证明它们已经是实际 box tensor 的局部 x/y 顺序。Ped 也不改。保留两方向、slot数量、类映射，不增模板。dataset 不按 anchor 修改 GT。不要使用已作废的 `TJ4D-R4Det_dense_head_g_geomfix_20261020.py` 尺寸交换配置；新配置为 `TJ4D-R4Det_dense_head_g_legacy_geomfix_20261021.py`。
- anchor 使用原 feature 的 `[y,x]` 布局、真实 extent、cell centers；不要使用中间 RSSM `[x,y]` 布局。旧模型原输出保留，改动在新 head 中训练。
- 回归保留 encoded SmoothL1（提供不相交框的梯度），增加 decoded rotated 3D IoU loss 提供尺度/高度/yaw联合几何目标。质量 target 必须 detach，而几何 loss 不得 detach。
- decoded box 是 bottom-z；微分 3D IoU kernel 若要求 center-z，先 `z_center=z_bottom+h/2`，不得直接复用现有 wrapper 当正确。先用解析包含关系、不同高度/旋转框和有限差分验证梯度。不能把 no_grad quality helper 当回归 loss。
- 第一版不新增 query、融合模块、按类别残差塔、动态分配。几何参数化和 IoU loss 是一个明确的修复包；初轮只能归因到修复包，不能宣称单项因果。

### Q：把质量学习接到 dense 框，修复监督与排序

- G head 训练完成后冻结。独立训练小型 box-conditioned quality 分支，输入同一 dense 候选的 BEV 特征及 detached decoded `x/y/z/dx/dy/dz/yaw`；第一版不加 Transformer。
- 输出按类 quality logits；目标 `q[i,c]=max rotated_3D_IoU(box[i], valid_GT_of_class_c)`，缺该类 GT 时为0。只对抽样候选计算；训练使用 GT，部署不使用 GT。合法 ignore 区域不作为背景监督。max-IoU不惩罚同一GT的重复框；重复抑制仍由原NMS负责，最终必须量化duplicate，不能将质量拟合当唯一TP预测。
- 覆盖原分配正例、高分类分真背景、decoded后意外变好的原负例、低分类分但接近GT的真实框。按类/前景背景采样，不能只学原正例或把所有原负例强设0。各组归一化明确，保留真实比例评测。
- soft-label BCE 学质量；branch 输入和 backbone 全冻结，避免本阶段改变框和类别分。所有抽样记录全train候选分布，不靠合成尺寸扰动产生正例。
- 推理固定 `score[i,c]=sqrt(sigmoid(cls[i,c])*sigmoid(q[i,c]))`，用于 pre-topK 和 class-wise NMS，二者共用分数。全局统一规则，不扫类别系数。sqrt 只是固定融合，不保证最优。这里不是Car改Truck的类别切换：监督的是每个真实框对各类GT的几何质量，负的类别切换oracle不否定这一训练任务。
- 旧 centerness 权重不能直接改名为 IoU 权重；新 branch 重新拟合。第一版不再同时引入 QFL；否则 quality 被重复计入且不易归因。
- Q 必须在 topK 之前影响候选存活。为避免全dense复杂 query，只使用轻量逐位置质量计算；候选框几何作为无梯度输入，按块处理，测实际推理开销。

## 最少实验，不再串行 oracle 门控

1. C0 matched control：相同缓存、训练长度、head初始化规则、优化器和样本顺序，用原参数化/原回归。保留原完整 source 42.1288 另作实际部署对照。
2. G：同样预算，启用上述 raw 几何修复包。C0/G 都重新初始化相同 head 子模块，避免一边旧权重一边新初始化。不得改训练数据范围、evaluator 或主指标口径。
3. Q：在选定 G 上冻结拟合；同一权重评测 quality off/on。off必须逐框逐分一致，on不改变任何 raw box，只改变 topK/NMS 的排序选择。这不是三次完整 RSSM 训练，是两次head训练加一次小质量分支拟合。

如果 G 明显输给 C0，不自动叠加 Q 作为掩盖；先保留这组直接训练证据，最多在同一冻结框上单独测试 Q 的排序价值，不能把结果写成完整 G+Q 成功。不存在“cal gate 失败所以主方案永不评测”的无限流程。

### 成本约束

- 已有544帧缓存只作代码/小样本拟合排错。正式用完整 train，fit/cal 只从 train 预先固定，val不得参与 loss/采样选择。
- 缓存只保留 head 输入、有效标注、必要元数据和 provenance。5706帧、256×248×216 FP16约146GiB（十进制156GB）未压缩，不默认可行；先检查现有完整缓存和磁盘，不能盲写。
- train cache 冻结了增强与随机 RSSM realization，不能冒充原在线增强分布。C0/G必须相同缓存；若保存增强视图，种子和额外存储显式登记。原有 float16 cache 要核对对 source raw 输出的量化影响，不能拿不一致当改头收益。
- 第一次100-step只测吞吐与梯度有效性，写出数据导出+拟合+验证预计GPU时；建议本轮筛选总预算上限6 GPU小时（实施前固定），超过不静默续跑。不是承诺实际一定6小时完成，更不启动完整RSSM重训。
- 优先GPU5/6/7；本次仅CPU探针，无任何训练已启动。

### 同一次训练必须给出的结果

- G：固定候选预算 raw coverage/每GT最优IoU、原TP损伤、四类官方AP和Overall，同时报告；raw改善但AP不升也是明确的排序/选择问题，不把覆盖当AP。
- Q off/on：相同框质量预测分桶误差、同类框排序一致性、固定pre-topK数量的GT覆盖、最终官方AP和duplicate/FP；相关系数改善本身不是成功。
- 正式训练完整逐epoch、四类指标、ep12–16均值（不足写实际窗口n）、所有已记录val峰值值+epoch；cal不可冒充正式val。
- 初轮只做一个seed，筛选增益需同时胜过matched control并不以破坏保护类换Overall；只为明确有效的版本做独立seed，不在噪声差异上重跑很多seed。

## 明确边界

上述为可实现的工程方案，解决三个问题的责任位置明确，不保证输入BEV具有足够定位信息，也不保证大幅AP提升。若完整dense G 在小样本训练拟合都失败，先修梯度/编码；若fit成功而cal失败，检查过拟合和特征信息，再决定解冻末端BEV适配层。不要直接全量RSSM长训或新增另一种post-NMS补丁。

本次交付是独立证据、可复跑探针及固定修复设计；生产head未修改，C0/G/Q未运行。已有工作树head/数据流修改属于其他任务，未覆盖、未纳入提交。
