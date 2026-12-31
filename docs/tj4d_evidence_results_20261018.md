# TJ4D证据驱动实现与短筛完整记录（2026-10-18）

## 运行事实与边界
- 文献与方向证据见`docs/tj4d_evidence_direction_20261018.md`，对应8篇原论文HTML与来源SHA已保存。
- 已实现多几何假设取证/比较/选择/3D质量输出，不改source/prior；432 fit /112 train-calibration，仍是screening不是正式训练。
- 两次16轮拟合用GPU5，固定每轮48185对象draw/189步；source-only完整evidence、geometry-only是首轮两臂，次轮只改训练proposal误差暴露。
- 首轮fit/校准约48.08秒；proposal-exposure的增量cache+fit+评测约79.20秒。原544帧特征只复用，不重跑source。
- 一次真实空Car/Truck帧导致初次cache reshape失败，发生在optimizer前；已补空集测试并复用完成缓存，保留parent预登记修订。
- 初次两个主臂同参数初值/抽样/步数；次轮source-only对照复用首轮完整evidence权重，初始化/网络/损失/抽样规则/更新预算一致，仅fit population增加扰动。
- 原始calibration/保护性读出均未过门，不能说已提升自然val。全部失败保留，不通过换读出覆盖旧结果。
- 新source head审计证实：use_iou_branch=True，但target只是exp(-xy距离/GT BEV对角线)，不看z/尺寸；该输出未用于get_bboxes分数。源配置最近BEV分配标签+FocalLoss也不是解码后的3D IoU监督。见direction_space/head_objective_audit.json。
- **source训练集暴露必须澄清**：112 calibration只对reader独立，source训练见过这些帧；89/90 vs val52/32混合了source训练暴露和场景差异，不能仅凭差值认定全部为过拟合。
- 预登记时全量val口径为n=0、全轮峰值无；最终真实full-val见F/G节。B–D节AP仅train-calibration，禁止冒充完整val。

## 文献、配置、唯一变量与原始证据索引
- 对照source：`/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth`，固定D_ep16、非OCGR；同batch1完整val为42.1288。不能拿batch4的42.1124或历史40.88当本次配对增益的分母。
- 文献：CVFusion、LXLv2、HGSFusion、MSSF、SFGFusion、RCGDet3D、SGDet3D++、R4Det，原文与来源哈希在`/data/lurui/work_dirs/tj4d_direction_space_20261018/primary_sources`；逐篇比较见direction文档，不以他文跨协议AP作为本项目增益证据。
- 数据切分：`docs/box_query_v1_split_20261018.json`；544帧缓存fit432/cal112，完整候选分组fit4340/cal1366。分组为场景代理，不声称已验证真实scene独立。
- 方向空间：`tools/audit_tj4d_direction_space.py`；输出`/data/lurui/work_dirs/tj4d_direction_space_20261018/report.json`与`head_objective_audit.json`。
- 首轮预登记：`me_rssm/box_query/experiment_hypothesis_screen_20261018.json`；输出`/data/lurui/work_dirs/tj4d_hypothesis_verifier_screen_20261018`。21个假设=identity+5个z偏移×4种尺寸，模板只由fit GT得到；分高度图像/BEV取证，两层96维Transformer比较，真实3D-IoU输出。evidence与geometry-only对照并非原image-v1的target-policy单变量消融。
- 第二轮预登记：`me_rssm/box_query/experiment_proposal_exposure_20261018.json`、`docs/tj4d_proposal_exposure_prereg_20261018.md`；输出`/data/lurui/work_dirs/tj4d_proposal_exposure_screen_20261018`。唯一干预是fit proposal误差暴露，其余网络/初始化/优化更新预算不变。
- 保护读出：`me_rssm/box_query/experiment_guarded_readout_20261018.json`；同第二轮目录下`guarded_curve.json`/`guarded_summary.json`。在校准失败后提出，属探索，未继续训练。
- 排序完整val：`me_rssm/box_query/experiment_quality_fullval_20261018.json`、`docs/tj4d_quality_fullval_prereg_20261018.md`；输出`/data/lurui/work_dirs/tj4d_quality_fullval_20261018`。单独立项检验固定框排序，不代表通过旧几何门；也不是独立数据确认。
- 互补完整val：`me_rssm/box_query/experiment_complementary_readout_20261018.json`；输出`/data/lurui/work_dirs/tj4d_complementary_readout_20261018`。冻结组件后配对五轮标准评测，按预测类别路由；明确为看过组件val后的post-hoc组合。
- 原Car图像权重：`/data/lurui/work_dirs/box_query_v1_screen_paired_20261018/screen_parallel/screen_epoch_{12..16}.pth`中的`readers['image']`；Truck质量权重：首轮输出的`epoch_{12..16}.pth`中的`models['evidence']`。best saved为两个ep14 reader的配对及固定source，不存在新的联合训练checkpoint。

### 方向空间诊断（GT oracle，非可部署AP或数学上界）
|干预|Car AP|Truck AP|折算Overall变化|
|---|---:|---:|---:|
|source|52.11986|32.15917|0|
|仅同类IoU分数oracle|66.28705|43.25513|+6.31578|
|21个有限几何假设oracle，原分数|61.32223|35.66656|+3.17744|
|有限假设与分数oracle|61.74967|46.34946|+5.95502|

上述干预使用GT，仅定位可检验空间；匹配/重复框竞争使组合不单调，不能相加或当严格上界。
有效moderate GT的IoU>.5覆盖：Car source2759/4180→有限假设3220/4180，Truck500/1203→662/1203；
source score≥.25候选的对应覆盖Car2173→2455、Truck463→504。存在几何空间，不等于当前reader能学会选择。

## A. 原始训练错误覆盖：不是只看loss下降
|数据|类|score≥.25候选|原正确候选|可修复teacher|
|---|---|---:|---:|---:|
|natural_fit|Car|1095|715|3|
|natural_fit|Truck|268|238|1|
|augmented_fit|Car|4380|892|1952|
|augmented_fit|Truck|1072|297|635|
|natural_calibration|Car|151|118|1|
|natural_calibration|Truck|94|85|0|
|corrupt_calibration|Car|604|144|321|
|corrupt_calibration|Truck|376|113|196|

原fit高分可修复teacher仅Car3/Truck1；增强后1952/635。训练错误暴露不足有直接计数，而非凭校准AP猜测。
扰动构造无GT：source score≥.1，每候选4次z±.5原高度/log尺寸±.35，xy/yaw/score/class固定；calibration独立seed。

## B. 第一轮完整16 epoch动力学与高分修复
高分=source score≥.25；R/D为候选best同类IoU代理，不是官方匹配TP。
|ep|evidence loss|geometry-only loss|evidence Car R/D|evidence Truck R/D|control Car R/D|control Truck R/D|
|---:|---:|---:|---|---|---|---|
|1|1.259061|1.463732|0/0|0/0|0/0|0/0|
|2|0.308964|0.397892|0/0|0/1|0/0|0/0|
|3|0.281609|0.378970|0/0|0/0|0/0|0/0|
|4|0.268964|0.368544|0/0|0/0|0/0|0/0|
|5|0.266301|0.358795|0/0|0/0|0/0|0/0|
|6|0.257486|0.348353|0/0|0/0|0/0|0/0|
|7|0.254833|0.342622|0/0|0/0|0/0|0/0|
|8|0.251547|0.342644|0/0|0/0|0/0|0/0|
|9|0.250976|0.336028|0/0|0/0|0/0|0/0|
|10|0.249304|0.336335|0/0|0/0|0/0|0/0|
|11|0.247508|0.333543|0/0|0/0|0/0|0/0|
|12|0.245434|0.331199|0/0|0/0|0/0|0/0|
|13|0.242176|0.326943|0/0|0/0|0/0|0/0|
|14|0.241278|0.324134|0/0|0/0|0/0|0/0|
|15|0.240591|0.324146|0/0|0/0|0/0|0/0|
|16|0.241047|0.325280|0/0|0/0|0/0|0/0|

### 第一轮全部官方calibration AP（ep1–11未测AP，不能补造）
|ep|臂|geometry Car|geometry Truck|score Car|score Truck|joint Car|joint Truck|joint折算OverallΔ|
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|12|evidence|89.25861|90.27038|88.59563|89.22180|88.59548|89.23471|-0.42119|
|12|geometry_only|89.25836|90.25661|88.98494|90.57150|88.98494|90.57150|0.01037|
|13|evidence|89.25836|90.25661|88.98125|89.35028|88.97969|89.35028|-0.29625|
|13|geometry_only|89.25836|90.25661|88.99245|90.38092|88.99245|90.38092|-0.03540|
|14|evidence|89.25914|90.26604|88.97405|89.54425|88.97420|89.54425|-0.24913|
|14|geometry_only|89.25836|90.25661|88.94630|90.43720|88.94630|90.43720|-0.03287|
|15|evidence|89.25836|90.26347|88.50662|88.98593|88.50600|88.98339|-0.50639|
|15|geometry_only|89.25836|90.28811|88.94176|90.54420|88.94176|90.58452|0.00283|
|16|evidence|89.25836|90.27735|88.75783|89.70827|88.75625|89.71144|-0.26182|
|16|geometry_only|89.25836|90.28811|89.10991|90.48836|89.10991|90.52964|0.03114|

第一轮ep12–16 n=5各项均值：
```json
{
  "evidence": {
    "geometry": {
      "Car": 89.25856511254568,
      "Truck": 90.2667710178585,
      "implied_overall_delta": 0.002592588609567059
    },
    "score": {
      "Car": 88.76307629590829,
      "Truck": 89.3621085553687,
      "implied_overall_delta": -0.347445231172226
    },
    "joint": {
      "Car": 88.76232455203186,
      "Truck": 89.36481348293749,
      "implied_overall_delta": -0.3469569352491419
    }
  },
  "geometry_only": {
    "geometry": {
      "Car": 89.25835547374226,
      "Truck": 90.26921084592293,
      "implied_overall_delta": 0.003150135924813924
    },
    "score": {
      "Car": 88.99507163581234,
      "Truck": 90.48443649088352,
      "implied_overall_delta": -0.008864412317511495
    },
    "joint": {
      "Car": 88.99507163581234,
      "Truck": 90.5007558907733,
      "implied_overall_delta": -0.0047845623450648135
    }
  }
}
```
主joint折算OverallΔ均值−0.34696；全记录calibration delta峰值-0.24913 @ep14。best saved同点，仅指calibration可用权重，不参与全量val性能排名。
未通过原预算门：高分几何五轮均identity，质量排序没有提升这个近饱和校准集。

## C. proposal-exposure完整16 epoch动力学
|ep|loss|natural Car R/D|natural Truck R/D|corrupt Car R/D|corrupt Truck R/D|
|---:|---:|---|---|---|---|
|1|1.632432|0/0|0/0|52/0|79/2|
|2|0.540051|0/0|0/1|85/0|66/2|
|3|0.466726|0/0|0/1|115/0|71/7|
|4|0.431917|0/0|0/2|143/1|83/8|
|5|0.407097|0/0|0/2|95/1|75/13|
|6|0.383258|0/0|0/2|161/2|73/10|
|7|0.374817|0/1|0/5|191/1|75/15|
|8|0.358243|0/4|0/1|142/2|77/11|
|9|0.348878|0/1|0/4|161/2|81/14|
|10|0.338533|0/0|0/4|154/6|82/18|
|11|0.335616|0/1|0/3|146/2|79/9|
|12|0.322973|0/0|0/1|174/2|77/9|
|13|0.313981|0/2|0/3|179/1|81/9|
|14|0.304085|0/2|0/4|171/2|81/12|
|15|0.308167|0/2|0/3|180/2|81/8|
|16|0.306031|0/2|0/3|188/2|81/12|

### 次轮全部官方natural-calibration AP
|ep|geometry Car|geometry Truck|score Car|score Truck|joint Car|joint Truck|joint折算OverallΔ|
|---:|---:|---:|---:|---:|---:|---:|---:|
|12|89.25757|87.58610|88.81624|89.70785|88.81601|87.05089|-0.91202|
|13|86.29412|84.06776|89.09484|90.06824|86.49317|83.75283|-2.31724|
|14|86.29412|83.92501|89.08029|90.22812|85.95463|83.02125|-2.63477|
|15|86.29386|84.49659|89.17623|90.64161|86.22490|84.49719|-2.19822|
|16|86.29412|85.83007|89.30014|89.95188|86.39828|85.16167|-1.98876|

次轮ep12–16 n=5全部官方calibration均值：
```json
{
  "geometry": {
    "Car": 86.88675741652821,
    "Truck": 85.1811043734162,
    "implied_overall_delta": -1.8617759965053786
  },
  "score": {
    "Car": 89.09354831691476,
    "Truck": 90.11954021543525,
    "implied_overall_delta": -0.07546931090397635
  },
  "joint": {
    "Car": 86.77739900335128,
    "Truck": 84.69676640838465,
    "implied_overall_delta": -2.0102000910574995
  }
}
```
主joint折算OverallΔ均值−2.01020；全记录calibration delta峰值-0.91202 @ep12。best saved同点，仅为calibration。
未通过预算门。扰动压力测试学会修复不等于自然检测变好；不能以stress净TP宣传AP成功。

### 同预算受控机制结果（五轮每轮均值，不是五倍独立样本）
|条件|类|corrupt原TP|修复|损伤|净修复|可修复teacher|
|---|---|---:|---:|---:|---:|---:|
|corrupt_proxy|Car|144.0|178.4|1.8|176.6|321.0|
|corrupt_proxy|Truck|113.0|80.2|10.0|70.2|196.0|
|source_only_control_corrupt_proxy|Car|144.0|24.0|0.0|24.0|321.0|
|source_only_control_corrupt_proxy|Truck|113.0|28.4|0.0|28.4|196.0|

增强明确提升未见场景的可控错误修复能力（不是只有train loss改善），但选择器也破坏自然正确框。
因此“错误暴露不足”有受控支持，但并不足以单独解决真实AP，不能把泛化/读出问题划掉。

## D. 保护性读出：明确的训练校准后设计，不篡改原实验结论
固定条件：estimated IoU(original)≤.5且estimated IoU(selected)>.5才更新，否则逐位identity。
这使用的是预测期望IoU，不是经校准的成功概率；阈值来自评测IoU=.5，未做多阈值搜索。
设计在看过train-calibration失败之后，属探索性；同样应用于source-only对照，权重/优化步数均不变。
五轮均值：
```json
{
  "augmented": {
    "official": {
      "geometry": {
        "Car": 89.25835547374226,
        "Truck": 89.7160150818423,
        "implied_overall_delta": -0.13514880509533925
      },
      "score": {
        "Car": 89.09354831691476,
        "Truck": 90.11954021543525,
        "implied_overall_delta": -0.07546931090397635
      },
      "joint": {
        "Car": 89.09354831691476,
        "Truck": 89.86435159322325,
        "implied_overall_delta": -0.13926646645697716
      }
    },
    "corrupt": {
      "Car": {
        "original_tp": 144.0,
        "repair": 120.0,
        "damage": 0.4,
        "net": 119.6,
        "teacher_repair": 321.0
      },
      "Truck": {
        "original_tp": 113.0,
        "repair": 54.2,
        "damage": 2.6,
        "net": 51.6,
        "teacher_repair": 196.0
      }
    }
  },
  "source_only": {
    "official": {
      "geometry": {
        "Car": 89.25835547374226,
        "Truck": 90.25661030222366,
        "implied_overall_delta": 0.0
      },
      "score": {
        "Car": 88.76307629590829,
        "Truck": 89.3621085553687,
        "implied_overall_delta": -0.347445231172226
      },
      "joint": {
        "Car": 88.76266798958311,
        "Truck": 89.36109330838691,
        "implied_overall_delta": -0.3478011194989719
      }
    },
    "corrupt": {
      "Car": {
        "original_tp": 144.0,
        "repair": 14.6,
        "damage": 0.0,
        "net": 14.6,
        "teacher_repair": 321.0
      },
      "Truck": {
        "original_tp": 113.0,
        "repair": 12.2,
        "damage": 0.0,
        "net": 12.2,
        "teacher_repair": 196.0
      }
    }
  }
}
```
保护后Car natural几何AP不变，但Truck仍−0.54060，未满足每类不低于source−.25的预算门。
原失败、增强失败、保护性读出失败三项都保留；没有松动门宣称通过。
完整逐轮保护读出在guarded_curve.json；其自然/扰动窗口均值和各类统计不替代逐轮记录。

## E. 下一步及独立质量排序验证
几何分支止损，不继续加更多层/继续修改步长。独立score-only方向的自然calibration类AP变化−0.16481/−0.13707，
与几何选择不同，其不碰框、且已有固定框IoU重排+6.31578 Overall诊断空间；因此独立预登记一次低成本完整val，而不是推广失败几何分支。
固定sqrt(source score×predicted original IoU)，augmented为主，source-only为控制；所有ep12–16五权重评完，不调阈值/指数/选epoch。
详见`docs/tj4d_quality_fullval_prereg_20261018.md`；运行只在GPU5/6/7共享source一次前向，不新增训练。
全量结果已写入F节；排序单独未过原效果门，另有明确post-hoc组合见G节；均未达到+2，未启动长训。
后续应转检测器训练期的proposal覆盖、3D质量与几何联合监督，而不是再对同一个冻结原型做门槛搜索；具体结构仍需验证，不能承诺必涨。

### 保护性读出完整逐轮（官方train-calibration，不是full-val）
|ep|条件|geometry Car|geometry Truck|score Car|score Truck|joint Car|joint Truck|stress Car R/D|stress Truck R/D|
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
|12|augmented|89.25836|89.39266|88.81624|89.70785|88.81624|89.55847|123/1|51/2|
|12|source_only|89.25836|90.25661|88.59563|89.22180|88.59563|89.22053|12/0|12/0|
|13|augmented|89.25836|89.39266|89.09484|90.06824|89.09484|89.82602|125/0|49/2|
|13|source_only|89.25836|90.25661|88.98125|89.35028|88.97995|89.34914|12/0|19/0|
|14|augmented|89.25836|90.25661|89.08029|90.22812|89.08029|90.22812|116/1|57/3|
|14|source_only|89.25836|90.25661|88.97405|89.54425|88.97405|89.54293|12/0|19/0|
|15|augmented|89.25836|89.28153|89.17623|90.64161|89.17623|89.75809|108/0|54/2|
|15|source_only|89.25836|90.25661|88.50662|88.98593|88.50639|88.98459|22/0|5/0|
|16|augmented|89.25836|90.25661|89.30014|89.95188|89.30014|89.95107|128/0|60/4|
|16|source_only|89.25836|90.25661|88.75783|89.70827|88.75732|89.70827|15/0|6/0|

## 工程验证与复现
- 22项定向CPU测试通过，覆盖有限假设identity/边界/中心底面codec、GT隔离、空集、真实高度分带、反传、扰动和保护读出边界。
- 测试命令：`rtk proxy env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/lurui/envs/miniforge3/envs/r4det/bin/python -m pytest -q tests/test_tj4d_direction_space.py tests/test_tj4d_hypothesis_verifier.py tests/test_tj4d_proposal_exposure.py tests/test_tj4d_guarded_readout.py tests/test_tj4d_complementary_readout.py tests/test_box_query_screen_audit.py`。
- 默认pytest会加载现有Hydra插件并因缺少omegaconf.vendor报错；本任务仅禁用自动插件运行定向测试，没有更改依赖或声称全仓测试通过。
- 运行入口、精确参数、输入和代码SHA均在三个experiment计划及各输出plan.json；完整curve/population/summary保留在对应work_dir。
- 原始训练/val文档外的用户修改与另一会话的BalancedPredictiveRSSM工作不纳入本任务提交。

## F. 独立score-only完整val结果（已完成，不是校准代理）

2026-10-18，三卡5/6/7，共享source每帧一次，2040帧，各验证5权重×2条件。总wall-clock638.35秒（约10分38秒）。
每个分片的source boxes/scores/labels与既有静态reference逐位一致，source参数前后SHA不变；source官方AP复现42.1288。
所有几何/标签/raw slots不动，Ped/Cyc分数不动；81项官方AP均完整保留。权重不更新。

|R_ep|augmentation Overall|source-only Overall|augmentation Car|augmentation Truck|source-only Car|source-only Truck|
|---:|---:|---:|---:|---:|---:|---:|
|12|42.17950|42.49510|52.44140|32.04050|51.82620|33.91780|
|13|41.99160|42.68910|52.00100|31.72920|51.56510|34.95510|
|14|41.87550|42.74690|52.36540|30.90010|52.03400|34.71740|
|15|41.89700|42.28480|51.90900|31.44260|51.17490|33.72800|
|16|42.02470|42.46970|52.34210|31.52040|51.73310|33.90910|

**统一两主要口径，full-val R_ep12–16 n=5**：
- augmented：窗口均值41.99366（Δsource -0.13514）；全记录峰值42.1795@R_ep12；best saved同点，所有五权重均存在。
- source_only：窗口均值42.53712（Δsource +0.40832）；全记录峰值42.7469@R_ep14；best saved同点，所有五权重均存在。

主augmented方案失败：Overall−0.13514，Truck−0.63264。控制source-only有有限收益+0.40832，
由Truck+2.08628与Car−0.45324抵消，不能以这个总体小涨宣称满足“各目标类不退”的门。
这也说明synthetic压力测试更好不等于自然val更好，增强不能因为train loss/可控净TP好看就晋级。

## G. 互补类读出：实际官方验证为正，但属post-hoc探索

**同一个冻结source、同一次模态特征，不是两个完整检测器ensemble**。Car使用已验证image-v1几何+原始score；
Truck使用source-only verifier原始框+3D质量score；Ped/Cyc全保留。新增独立运行接口`me_rssm/box_query/observable_readout.py`。
读取的是预测类别，不使用GT路由；质量头输入原始proposal，不能误用Car修改后的框。
Car reader必须显式use_image=True/use_radar=False；两reader为eval。

本组合是在看到组件val后选择，不能冒充独立预登记创新或未见测试集确认；
不是按每类峰值选权重拼最优，而使用此前固定12–16五个匹配索引对全部评测。
索引R_ep不是source训练epoch，也不是两head共同联合训练的年龄：source固定D_ep16，两个head各自reader ep相同索引。

`tools/evaluate_tj4d_complementary_readout.py`复用已保存预测、无source前向/优化；
五份组合全部走原kitti_eval，且72个逐类别AP键分别与正确父组件逐项精确一致，避免拼接/排序改变评测语义。

|R_ep|Overall 3D mod|Δstatic source|Car strict|Truck strict|Ped loose|Cyc loose|
|---:|---:|---:|---:|---:|---:|---:|
|12|43.38940|1.26060|55.40330|33.91780|32.37190|51.86440|
|13|43.14490|1.01610|53.38820|34.95510|32.37190|51.86440|
|14|43.39950|1.27070|54.64430|34.71740|32.37190|51.86440|
|15|43.23210|1.10330|54.96410|33.72800|32.37190|51.86440|
|16|43.17470|1.04590|54.55340|33.90910|32.37190|51.86440|

**R_ep12–16五轮等权均值43.26812，较同batch1静态source42.1288为+1.13932**。
**全记录val峰值43.3995@R_ep14**；best saved同点，对应Car image reader S_ep14+Truck source-only verifier ep14的权重对，
不是一个新联合训练checkpoint。最新配对R_ep16为43.1747。

|主口径类别|source|组合窗口均值|Δ|
|---|---:|---:|---:|
|Car|52.11990|54.59066|+2.47076|
|Truck|32.15920|34.24548|+2.08628|
|Pedestrian|32.37190|32.37190|+0.00000|
|Cyclist|51.86440|51.86440|+0.00000|

五轮Overall都比source高约+1.02至+1.27，Car/Truck五轮各自均正，保护类不变。
这是当前可报告的真实正结果，不再是Truck退化换Car提升；但这些epoch不是独立seed，
同一个被反复查看的val上组合有适应性选择风险。**没有达到原Overall≥+2门，不自动长训。**

## H. 全部窗口逐项均值（81官方key，不以主指标摘要替代明细）

|metric|static source|source-only Q|augmented Q|互补组合|组合Δsource|
|---|---:|---:|---:|---:|---:|
|pts_bbox/KITTI/Pedestrian_3D_easy_strict|0.11350|0.11350|0.11350|0.11350|0.00000|
|pts_bbox/KITTI/Pedestrian_BEV_easy_strict|0.62550|0.62550|0.62550|0.62550|0.00000|
|pts_bbox/KITTI/Pedestrian_2D_easy_strict|41.50930|41.50930|41.50930|41.50930|0.00000|
|pts_bbox/KITTI/Pedestrian_3D_moderate_strict|0.12630|0.12630|0.12630|0.12630|0.00000|
|pts_bbox/KITTI/Pedestrian_BEV_moderate_strict|0.60810|0.60810|0.60810|0.60810|0.00000|
|pts_bbox/KITTI/Pedestrian_2D_moderate_strict|37.31400|37.31400|37.31400|37.31400|0.00000|
|pts_bbox/KITTI/Pedestrian_3D_hard_strict|0.12630|0.12630|0.12630|0.12630|0.00000|
|pts_bbox/KITTI/Pedestrian_BEV_hard_strict|0.60810|0.60810|0.60810|0.60810|0.00000|
|pts_bbox/KITTI/Pedestrian_2D_hard_strict|37.27560|37.27560|37.27560|37.27560|0.00000|
|pts_bbox/KITTI/Pedestrian_3D_easy_loose|36.55950|36.55950|36.55950|36.55950|0.00000|
|pts_bbox/KITTI/Pedestrian_BEV_easy_loose|40.06920|40.06920|40.06920|40.06920|0.00000|
|pts_bbox/KITTI/Pedestrian_2D_easy_loose|48.90160|48.90160|48.90160|48.90160|0.00000|
|pts_bbox/KITTI/Pedestrian_3D_moderate_loose|32.37190|32.37190|32.37190|32.37190|0.00000|
|pts_bbox/KITTI/Pedestrian_BEV_moderate_loose|35.64320|35.64320|35.64320|35.64320|0.00000|
|pts_bbox/KITTI/Pedestrian_2D_moderate_loose|44.44280|44.44280|44.44280|44.44280|0.00000|
|pts_bbox/KITTI/Pedestrian_3D_hard_loose|32.26480|32.26480|32.26480|32.26480|0.00000|
|pts_bbox/KITTI/Pedestrian_BEV_hard_loose|35.52550|35.52550|35.52550|35.52550|0.00000|
|pts_bbox/KITTI/Pedestrian_2D_hard_loose|44.31810|44.31810|44.31810|44.31810|0.00000|
|pts_bbox/KITTI/Cyclist_3D_easy_strict|29.54080|29.54080|29.54080|29.54080|0.00000|
|pts_bbox/KITTI/Cyclist_BEV_easy_strict|39.50340|39.50340|39.50340|39.50340|0.00000|
|pts_bbox/KITTI/Cyclist_2D_easy_strict|49.52180|49.52180|49.52180|49.52180|0.00000|
|pts_bbox/KITTI/Cyclist_3D_moderate_strict|26.62740|26.62740|26.62740|26.62740|0.00000|
|pts_bbox/KITTI/Cyclist_BEV_moderate_strict|35.99030|35.99030|35.99030|35.99030|0.00000|
|pts_bbox/KITTI/Cyclist_2D_moderate_strict|45.05490|45.05490|45.05490|45.05490|0.00000|
|pts_bbox/KITTI/Cyclist_3D_hard_strict|26.47260|26.47260|26.47260|26.47260|0.00000|
|pts_bbox/KITTI/Cyclist_BEV_hard_strict|35.82330|35.82330|35.82330|35.82330|0.00000|
|pts_bbox/KITTI/Cyclist_2D_hard_strict|44.83820|44.83820|44.83820|44.83820|0.00000|
|pts_bbox/KITTI/Cyclist_3D_easy_loose|56.39770|56.39770|56.39770|56.39770|0.00000|
|pts_bbox/KITTI/Cyclist_BEV_easy_loose|58.04050|58.04050|58.04050|58.04050|-0.00000|
|pts_bbox/KITTI/Cyclist_2D_easy_loose|60.08790|60.08790|60.08790|60.08790|0.00000|
|pts_bbox/KITTI/Cyclist_3D_moderate_loose|51.86440|51.86440|51.86440|51.86440|0.00000|
|pts_bbox/KITTI/Cyclist_BEV_moderate_loose|53.41090|53.41090|53.41090|53.41090|-0.00000|
|pts_bbox/KITTI/Cyclist_2D_moderate_loose|55.51840|55.51840|55.51840|55.51840|0.00000|
|pts_bbox/KITTI/Cyclist_3D_hard_loose|51.70270|51.70270|51.70270|51.70270|0.00000|
|pts_bbox/KITTI/Cyclist_BEV_hard_loose|53.13080|53.13080|53.13080|53.13080|0.00000|
|pts_bbox/KITTI/Cyclist_2D_hard_loose|55.31200|55.31200|55.31200|55.31200|0.00000|
|pts_bbox/KITTI/Car_3D_easy_strict|50.99110|50.88774|51.50812|53.45214|2.46104|
|pts_bbox/KITTI/Car_BEV_easy_strict|65.04910|62.36834|63.05006|65.00030|-0.04880|
|pts_bbox/KITTI/Car_2D_easy_strict|57.25420|55.03554|56.11578|58.93292|1.67872|
|pts_bbox/KITTI/Car_3D_moderate_strict|52.11990|51.66666|52.21178|54.59066|2.47076|
|pts_bbox/KITTI/Car_BEV_moderate_strict|65.28490|62.40390|63.41742|65.26188|-0.02302|
|pts_bbox/KITTI/Car_2D_moderate_strict|60.42160|57.54350|58.81122|62.18202|1.76042|
|pts_bbox/KITTI/Car_3D_hard_strict|50.07530|49.61238|50.13846|52.39510|2.31980|
|pts_bbox/KITTI/Car_BEV_hard_strict|62.78640|59.96918|60.93870|62.73000|-0.05640|
|pts_bbox/KITTI/Car_2D_hard_strict|58.07950|55.34068|56.52670|59.92046|1.84096|
|pts_bbox/KITTI/Car_3D_easy_loose|71.70890|67.35780|68.50132|71.72658|0.01768|
|pts_bbox/KITTI/Car_BEV_easy_loose|72.34660|67.73258|68.91844|72.39490|0.04830|
|pts_bbox/KITTI/Car_2D_easy_loose|69.19890|65.47422|66.45848|69.39496|0.19606|
|pts_bbox/KITTI/Car_3D_moderate_loose|71.65310|67.10912|68.65162|72.16732|0.51422|
|pts_bbox/KITTI/Car_BEV_moderate_loose|72.85070|67.74388|69.44750|72.92898|0.07828|
|pts_bbox/KITTI/Car_2D_moderate_loose|70.96740|66.56946|68.05206|71.22106|0.25366|
|pts_bbox/KITTI/Car_3D_hard_loose|68.93990|64.48912|65.98046|69.31310|0.37320|
|pts_bbox/KITTI/Car_BEV_hard_loose|70.06170|65.12294|66.76638|70.12792|0.06622|
|pts_bbox/KITTI/Car_2D_hard_loose|68.63540|64.33956|65.81062|68.83932|0.20392|
|pts_bbox/KITTI/Truck_3D_easy_strict|36.15370|38.01998|35.27060|38.01998|1.86628|
|pts_bbox/KITTI/Truck_BEV_easy_strict|44.36420|46.09420|43.65286|46.09420|1.73000|
|pts_bbox/KITTI/Truck_2D_easy_strict|34.66540|37.65586|36.18356|37.65586|2.99046|
|pts_bbox/KITTI/Truck_3D_moderate_strict|32.15920|34.24548|31.52656|34.24548|2.08628|
|pts_bbox/KITTI/Truck_BEV_moderate_strict|39.40840|41.62010|39.12688|41.62010|2.21170|
|pts_bbox/KITTI/Truck_2D_moderate_strict|33.12480|36.11974|34.17802|36.11974|2.99494|
|pts_bbox/KITTI/Truck_3D_hard_strict|28.33290|30.04104|27.66534|30.04104|1.70814|
|pts_bbox/KITTI/Truck_BEV_hard_strict|34.96000|36.63322|34.54538|36.63322|1.67322|
|pts_bbox/KITTI/Truck_2D_hard_strict|29.58580|31.96150|30.41092|31.96150|2.37570|
|pts_bbox/KITTI/Truck_3D_easy_loose|55.23290|55.84342|54.76298|55.84342|0.61052|
|pts_bbox/KITTI/Truck_BEV_easy_loose|57.56000|57.34466|56.57742|57.34466|-0.21534|
|pts_bbox/KITTI/Truck_2D_easy_loose|50.16430|50.56654|49.72204|50.56654|0.40224|
|pts_bbox/KITTI/Truck_3D_moderate_loose|50.07010|51.05150|49.50516|51.05150|0.98140|
|pts_bbox/KITTI/Truck_BEV_moderate_loose|53.15600|53.55404|52.27848|53.55404|0.39804|
|pts_bbox/KITTI/Truck_2D_moderate_loose|48.33650|48.87552|47.66878|48.87552|0.53902|
|pts_bbox/KITTI/Truck_3D_hard_loose|44.34060|45.01054|43.74678|45.01054|0.66994|
|pts_bbox/KITTI/Truck_BEV_hard_loose|46.98020|47.22164|46.20936|47.22164|0.24144|
|pts_bbox/KITTI/Truck_2D_hard_loose|43.32240|43.53016|42.72568|43.53016|0.20776|
|pts_bbox/KITTI/Overall_3D_easy|45.02550|45.46624|44.93400|46.10734|1.08184|
|pts_bbox/KITTI/Overall_BEV_easy|51.88080|51.64308|51.20316|52.30106|0.42026|
|pts_bbox/KITTI/Overall_2D_easy|50.22730|50.42024|50.32224|51.39458|1.16728|
|pts_bbox/KITTI/Overall_3D_moderate|42.12880|42.53712|41.99366|43.26812|1.13932|
|pts_bbox/KITTI/Overall_BEV_moderate|48.43680|48.26954|47.89960|48.98402|0.54722|
|pts_bbox/KITTI/Overall_2D_moderate|48.37690|48.40610|48.23762|49.56574|1.18884|
|pts_bbox/KITTI/Overall_3D_hard|40.59390|40.90524|40.44282|41.60090|1.00700|
|pts_bbox/KITTI/Overall_BEV_hard|46.60070|46.31466|46.03508|47.00488|0.40418|
|pts_bbox/KITTI/Overall_2D_hard|46.82390|46.73308|46.64190|47.87800|1.05410|

## I. 最终方向判断与下一步

1. **本轮最有证据的正方向是分量/类别观测能力分工，而非整体换Transformer**：Car原图高度取证可改善几何，Truck在当前冻结条件下保留框并改善3D质量排序更稳；两条能力都各有五轮同向证据。
2. 原始/增强/保护性几何更新仍判负，不能因为互补组合成功就回填为其“通过”。独立augmentation对实际质量排序也无收益，后续不默认保留。
3. 当前交付是可运行的双读出+实测+1.13932，不宣称已达到+2、更不宣称已完成RSSM机制创新；“一般box-query/grounding”已有相关论文。
4. 下一步应先验证该分工能否跨readout seed/独立source条件保持，沿真实3D质量监督与可观测几何更新推进；不对验证集再扫融合指数、类别阈值或各类峰值epoch。
5. 论文主张必须把这种观测更新落实到RSSM状态/不确定性与预测对照；既有prior仍输persistence时不能强行把工程涨点归功于prior。

产物：`tj4d_quality_fullval_20261018/{curve,summary,plan}.json`和所有81项AP/PKL；
`tj4d_complementary_readout_20261018/{curve,summary}.json`及五份PKL/逐类精确一致性记录。
定向CPU测试总计22项通过；没有改动任何正在训练的source或另外会话的GPU4工作。
