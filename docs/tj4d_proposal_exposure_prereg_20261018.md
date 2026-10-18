# Proposal误差暴露受控筛选（2026-10-18，训练前登记）

## 触发证据，不是看完新结果再改门
父筛选16轮已完成：112 train-calibration的source Car/Truck AP=89.25836/90.25661，
完整evidence的ep12–16 joint两类均值88.76232/89.36481，折算Overall−0.34696；未通过原预算门，停止，不做全量val。
同calibration的高分score≥.25候选可修复teacher仅Car1/Truck0，完整evidence所有五轮高分修复/损伤均0。
自然calibration接近饱和，既不能提供足够训练错误，也不足以检验新机制是否学会修复部署期几何错误。
source曾在这些train帧训练；calibration只对reader独立，不对source独立。与val的巨大差异还混有场景分布，不能全部归咎于记忆/过拟合。
父筛选的结果不支持继续堆网络，但也不能证明训练proposal分布正确时多假设机制仍无效。

## 本轮唯一干预：训练proposal误差分布
保留父筛选的完整evidence网络、初始化、损失、模板、读取特征、学习率与16×189更新步数。
原始fit数据保留，另对source Car/Truck score≥.1的proposal各产生4个扰动，
中心z均匀±0.5原高度，log(w,l,h)均匀±.35，不动xy/yaw/score/class。
不使用GT选生成对象或直接插GT框；GT仅用于原有监督目标。不同calibration seed，calibration不训练。
这使高分错误框在训练中真正出现，而不是只从source在训练集上的近正确框学习identity。
source-only对照直接复用父筛选ep12–16的五个权重，初始化/预算一致；不重跑其拟合。
仍使用class×score四分层采样，draw数固定48185，不因新增样本而增加optimizer步数。

## 原始校准与扰动压力测试双门
自然112帧保留原候选/官方AP，检查损伤；扰动calibration使用新生成的观测一致几何错误，检查学习能力。
双类均须：score≥.25的净修复超过source-only对照，修复≥teacher可修复的20%，损伤≤原TP的5%。
另须自然calibration geometry两类AP各不低于source−.25。所有条件用ep12–16五轮等权均值，不挑单点。
通过仅允许花全量val时间；正式主模式geometry，joint/score拆开报告，不自动长训。
正式效果仍须Overall≥+2且目标类不退，保护Ped/Cyc；扰动压力测试不能冒充真实AP。

## 输入/代码冻结与结果口径
可执行参数与SHA：`me_rssm/box_query/experiment_proposal_exposure_20261018.json`。
输出`/data/lurui/work_dirs/tj4d_proposal_exposure_screen_20261018`，只用GPU5；无source前向/新导出。
本登记时本轮区间均值n=0、全轮峰值无、best saved无；父筛选是calibration成绩，非新全量val。
记录完整16轮loss、自然/扰动逐类修复损伤、五轮全部官方calibration AP，不能只记最终摘要。
