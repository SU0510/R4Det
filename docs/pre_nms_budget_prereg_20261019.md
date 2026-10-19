# pre-NMS候选预算正式AP方向门（2026-10-19）

- 证据：§128安全审计raw→topK损失1551GT，但最佳IoU框分数低，不可把coverage当AP。
- 假设：在不改变权重/排序/NMS/最终框数时，提高筛选前候选预算能否改善正式3D AP。
- GPU5/6/7分别topK1000/3000/6000，各完整2040帧；相同seed0、legacy Box3D、val pipeline、ep16权重、封存源码2769962。唯一干预是head.test_cfg.nms_pre；max_num300、nms_post300、score_thr0、nms_thr.5与分类分数保持原值，不改类别配额，不用GT筛框。
- 源码：`/data/lurui/work_dirs/pre_nms_safe_parallel_20261019/source`；新runner独立复制封存；不使用会话审核中的dirty模型/数据代码。调用原dataset.evaluate及已存在的numba-jit评估器，不调用会复制覆盖源码的tools/test_vod.py入口。
- 主指标Overall_3D_moderate；保留全部81项指标，重点逐类Ped/Cyc loose及Car/Truck strict、BEV、前向/端到端耗时。保存未修改的全量预测，可后续分析FP/覆盖；不为额外诊断重复做raw全量几何审计。
- topK1000对照历史ep16记录42.1124及全部metric key，若不复现先记录不一致并调查，不冒充历史等价。三组checkpoint加载值/首尾state摘要相同；输入hash前后核验；项目模块import来源必须在封存源码下。
- 本轮为同checkpoint反事实，不是新模型、不是多seed或独立验证，不用三个预算平均来冒充训练窗口。区间均值不适用（无训练epoch），全轮峰值不适用（无新训练曲线）；ep16是输入权重标识。
- 解释：AP不涨/回落则否定“单纯扩大候选预算即可兑现覆盖”的充分性，不否定质量学习/候选精修整体。AP上升先检查逐类收益/回退与耗时，只作下一方向证据，不自动长训、不追加预算搜索。
- 输出根目录：`/data/lurui/work_dirs/pre_nms_budget_ep16_20261019`；执行前JSON预登记`preregistration.json`；历史完整metric对照`reference_metrics.json`。
