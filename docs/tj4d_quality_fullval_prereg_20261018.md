# 独立排序方向：五权重一次共享前向全量val（2026-10-18）

几何分支的原始和保护读出均未过门，继续保持失败，不将其晋级或松动原门。
本次仅检验“source已有好框但3D质量分数未对齐”的独立排序假设：所有框/标签/原始slot不动，
Car/Truck score固定为sqrt(source_score × estimated_original_IoU)，Ped/Cyc分数逐位不动。

source-only和proposal-exposure两个训练条件，各评ep12–16五个已保存模型，不挑epoch、不调指数/阈值。
source同批次静态参考42.1288必须复现；三卡按frame index%3分片，每帧source前向只做一次服务全部10模型。
逐框boxes/scores/labels与既有reference逐位核对，source参数指纹前后不变；全部81官方AP键保留。

预算依据：独立的score-only读出在自然train-calibration上Car/Truck均值变化−0.16481/−0.13707，
均在本排序预算门的−.25内；而source固定框GT-IoU重排诊断仍有较大空间。这不是几何门通过，
不是质量分数已保证会提升val，而是值得花一次共享前向检验的低成本独立问题。

主判据仍为augmented的ep12–16 Overall均值≥source+2、Car/Truck不退、保护类不动；
全轮峰值必须写值+epoch；best saved另列，不以峰值晋级。探索性同一val反复设计不能当论文独立确认。
代码、10权重和关键输入SHA在`me_rssm/box_query/experiment_quality_fullval_20261018.json`。
运行不更新权重，不新增正式长训。输出`/data/lurui/work_dirs/tj4d_quality_fullval_20261018`。
