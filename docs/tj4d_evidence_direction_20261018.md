# TJ4D：从数据与检测目标出发的改进方向（2026-10-18）

## 结论：主攻候选质量与几何假设验证，不继续盲加残差

现有证据不支持“加更多Transformer层/更长BPTT/更大残差就会涨AP”。优先实现并短筛：
**训练集几何模板产生竞争假设 → 保留高度分带的原图内外取证 → 实例内比较 → 检测质量重评分。**
这不是已证实的新模型提升；当前仅oracle诊断有显著空间，实际可学习性必须由calibration/官方val检验。
相对上一轮target-policy建议，新增的证据是score空间与有限几何假设空间已被正式评估器量化，
因此本轮不再局限于修原单点回归损失，而检验完整的“生成—取证—选择—排序”路径。

## 1. 一手论文核对（不是排行榜抄数）

2026-10-18实际获取并核对论文正文；HTML与SHA在`/data/lurui/work_dirs/tj4d_direction_space_20261018/primary_sources`。
部分文献为预印本，不将其默认标为已同行评审，也不宣称穷尽截至今日所有文献。
TJ4DRadSet论文中test与本仓库名为val的集合、IoU/难度/类别口径须另核对；论文mAP不与本仓库Overall直接排名。

|论文（一手编号）|对TJ4D/雷达特性的具体处理|本项目决策|
|---|---|---|
|CVFusion，arXiv:2507.04587 / ICCV2025|高召回proposal后，跨view局部点/网格取证；refine head同时预测confidence和box offsets|v1的fixed-score post-NMS属性回归不等价于完整两阶段检测；优先检验质量排序，不能用v1失败否定proposal路线|
|LXLv2，arXiv:2502.14503|雷达引导稀疏depth监督考虑点位置误差，one-to-many邻域及RCS条件化；跨层一致性|几何对应与不确定性比单纯扩大注意力更重要；不把一个radar点z当GT中心。新监督需要独立对照，不与本轮混改|
|HGSFusion，arXiv:2412.11489|语义/测量分布引导点生成；空间与模态同步处理点稀疏、角误差、恶劣光照|雷达覆盖低是真问题，但必须有几何/图像条件，不采用无约束BEV膨胀；新增生成支路成本高于缓存实例验证，列第二优先级|
|MSSF，arXiv:2411.15016|多阶段voxel-image采样；语义foreground监督缓解融合feature blurring|应保留物理空间与前景边界证据；原图内外和不同高度分别读取，不再只压成一个BEV平均特征|
|SFGFusion，arXiv:2510.19215|图像+雷达拟合对象二次曲面，产生dense depth与表面伪点|尺寸/边界需要对象表面信息；不能用无边界GT参数L1替代证据。完整曲面生成先不搬，先检验局部几何假设是否可区分|
|RCGDet3D，arXiv:2605.21112|从雷达编码稀疏性出发，研究Gaussian表达与图像引导属性估计|其动机与本项目0.99%格覆盖相符，但并不证明本项目直接替换encoder就有效；前端重写的预算/归因风险更高|
|SGDet3D++，arXiv:2609.27671，预印本|anchor-conditioned雷达几何支持验证图像关联；Doppler检查历史一致性|“anchor取证”已有高度相关工作，不能将一般hypothesis grounding冒充全新创新；其pose/timestamp时序不能直接套缺可靠ego pose的TJ4D|
|R4Det，arXiv:2603.11566|指出TJ4D缺ego pose；全景depth、pose-free时序与instance refinement|本项目不能无审计搬ego-motion memory；保留现有RSSM主线，当前切片不宣称新的RSSM机制贡献|

上述来源全部为原论文，不引用二手榜单。原文表格与摘要若不一致，不能混用其数字支持本项目涨点。
论文入口：
- https://arxiv.org/html/2507.04587v1
- https://arxiv.org/html/2502.14503
- https://arxiv.org/html/2412.11489
- https://arxiv.org/html/2411.15016
- https://arxiv.org/html/2510.19215
- https://arxiv.org/html/2605.21112
- https://arxiv.org/html/2609.27671
- https://arxiv.org/html/2603.11566

## 2. 项目证据合并：表现、缺陷与尚未证实的因果分开

1. §110：三seed的Car/Truck BEV–3D gap反复存在；旧dump的oracle指出高度/尺寸有空间，但不能替代新source归因。
2. §113：dense OCGR正式训练退化，coarse与residual协同及训练目标问题不能靠inference-off消融解释。
3. §120：image优于BEV-only/raw-radar，both没有超过image；当前没有继续加raw radar或多层Transformer的性能依据。
4. §121：Truck-z两臂五轮10/10负；损伤多数发生在仍保留的候选，过滤只解释少量。
5. §121：低分候选占据目标预算；超bound参数/不能转为检测成功的GT属性目标很多。原TP的理想GT属性并没有直接损伤它们，不能诬称错配已被证实。
6. 新审计：排序与有限假设空间都有量化潜力，但能否从观测学习仍未知，不能将oracle当新模型AP。

## 3. 新补证：同一source、2040帧、官方匹配/AP，无source前向

脚本`tools/audit_tj4d_direction_space.py`，运行产物`/data/lurui/work_dirs/tj4d_direction_space_20261018/report.json`。
计算约13.27秒；原source类AP复现到历史舍入容差内。下面全部是**诊断性oracle，不是可部署成绩**。
保留source评测成员和原bbox/ignore信息，不重新投影过滤或NMS，不修改GT。

|诊断变换|Car AP|Truck AP|相对source折算Overall变化|
|---|---:|---:|---:|
|source|52.11986|32.15917|0|
|只改score为same-class最大GT 3D IoU|66.28705|43.25513|+6.31578|
|21个有限几何假设，由GT IoU选择；score不动|61.32223|35.66656|+3.17744|
|有限假设选择+GT IoU重排序|61.74967|46.34946|+5.95502|

最大IoU重排不是数学最优AP上界：官方匹配竞争/重复框和离散召回采样会产生非单调交互；
因此第四行不必高于第二行，不能将这些数字相加或保证可兑现。所有oracle使用val GT，仅用于方向诊断，禁止部署。

有效moderate GT的候选覆盖（不是one-to-one recall/AP）：

|类别|有效GT|source任意分数覆盖|source score≥.25覆盖|假设集合任意分数覆盖|假设集合score≥.25覆盖|
|---|---:|---:|---:|---:|---:|
|Car|4180|2759|2173|3220|2455|
|Truck|1203|500|463|662|504|

结论：既有好候选排序错误，也有真实几何未过线；Truck还存在较大候选覆盖缺口。
仅当前post-NMS集合，即使有限几何假设也有+3.18的诊断空间，但不能证明这就是训练期最优结构。

## 4. 为什么做“多假设验证”，而非继续单点残差

- Truck训练fit尺寸跨度大：camera(length,height,width)的p10/p90约为[6.74,2.30,2.30]/[12.33,4.14,2.99]；单一均值会掩盖形态差异。
- 从4340 train-fit帧的9460 Car、2734 Truck annotation instances拟合各3个log-dimension k-medians；这些有重复track，不冒充独立对象。
- 各proposal保留identity，增加5个中心高度偏移×(原尺寸+3模板)，共21项；尺寸仍在原log bound±.7内。模板/偏移不由val调优。
- 每项分别在原图FPN0/1/2读取低/中/高三带及外侧xy1.35区域，对比对象内部/外部；不会先沿z平均。
- 实例内2层96维Transformer比较假设；分别输出选择logits与IoU质量，不把soft quality当未经验证的几何gate。
- teacher只教原错框且确实能跨IoU>.5的修复；原TP和无效修复都回identity，避免不可达参数target。
- source score×类别四分层均匀采样，直接应对已证实的低分预算淹没；这不是原v1的单变量target-policy消融。
- inference无GT、不改xy/yaw/class/slot；几何与排序分别读出，Ped/Cyc保持原样。原始雷达不在本轮新增主输入，因已有raw-radar臂未显示净增益。

这是完整“生成—证据—选择—排序”的探索性切片，不把多项设计打包后称为已经完成了单变量机制证明。
后续若有效，再做假设集合/质量评分/预算分层/TP保护训练期消融。空间检测头不等于新RSSM贡献；论文仍需预测/观测更新证据。

## 5. 运行前冻结与止损

可执行计划`me_rssm/box_query/experiment_hypothesis_screen_20261018.json`锁定实现/输入SHA、模板、预算与门槛。
仅复用544帧既有cache：fit432、calibration112，场景代理分组不交叉；source/prior不训练、不新增source导出。
两臂同初始化/样本draw/optimizer步数：完整evidence与geometry-only（同时屏蔽image/BEV，非严格计算量匹配）。
16轮，ep12–16五轮等权均值；主calibration模式joint，另列geometry-only/score-only部署拆解，不能代替训练期消融。
在112帧train-calibration复用官方转换/匹配/AP，不用代理计数替代排序效果；全量val AP尚无。
允许花全量val时间的门：joint两类窗口均值均不低于calibration source，折算Overall≥+.5，且超过geometry-only joint>.1。
这只是预算门，不是模型性能通过门；禁止自动长训。若失败就停止本切片并归因，不调多套val阈值追峰。
正式效果门仍是同协议Overall窗口≥+2且Car/Truck不退、Ped/Cyc不变；论文需要独立seed/未用于反复设计的确认协议。

## 6. 当前记录口径

本报告的第3节为单次oracle诊断，无训练epoch：区间均值不适用，全轮峰值不适用，best saved不适用。
新学习切片在预登记时尚未启动：正式全量val区间均值n=0、全轮峰值无、best saved无。
运行后保留完整16轮loss、全部calibration分类/损伤及ep12–16官方calibration AP，不能只挑峰值。

### 运行前补充核对与接线修复
- 现役source的`use_iou_branch=True`，但`anchor3d_head.py:759–779`的target实际是`exp(-xy_distance/gt_bev_diagonal)`，不是3D IoU；它看不到z/尺寸错误。该侧通道仅在loss读取，`get_bboxes`不使用其分数。类别标签的`BboxOverlapsNearest3D`也实际计算nearest BEV overlap。这支持“当前分数与3D成功未显式对齐”，不等于证明辅助loss有害或简单接线就会涨AP。
- 首次cache extraction在一个无Car/Truck帧遇到空tensor reshape，尚无optimizer step/学习结果；已补显式空集契约并复用先前非空帧缓存，未重新跑source。模型/目标/效果门不变，预登记保留parent时间与修订原因，不热改正在训练的模型。

## 最终结果更新（不覆盖初始假设与失败）
本轮两次缓存短筛、独立全量质量排序和post-hoc互补验证均完成。
最终有用分工：Car image几何、Truck source-only质量排序；同source窗口43.26812（+1.13932），
全记录峰值43.3995@R_ep14，Car/Truck均正、Ped/Cyc不变。完整曲线/81项均值见
`docs/tj4d_evidence_results_20261018.md`。增强和全类统一读出失败仍保留；组合是探索性的，
未达到原+2门、未完成独立确认或RSSM新机制。当前不启动长训。
