# pre-NMS安全重审计：执行预登记（2026-10-19）

## 问题与不变项
- §126原raw93.73%/2426GT损失数值失真，不再用于方向选择；底层BEV核越界被clamp为1。换另一个仓内GPU IoU核同样失败，不能只换API。
- 旧报告还把164个`label=-1`的Other纳入micro总体；四目标类别实际GT数8917（999/2153/4361/1404），9081是含Other的注释数。新版显式排除-1并记录数量，不改变数据/模型/官方评测。
- source保持GP-MSF armA seed0 `epoch_16.pth`及同一历史配置；不使用IoU短训权重，不改变权重/推理分数/阈值/NMS/最终数量。
- 本次不是网络改动、训练或AP实验。区间均值和全轮峰值均不适用；不能据候选oracle承诺AP。

## 数值修复与有效性门
1. 用float64凸多边形裁剪计算旋转BEV交集，再合成bottom-centre 3D IoU；不调用此前出错的旋转IoU核。
2. 不设任意尺寸/分类分数过滤。只有严格几何上界证明IoU<=1e-10的pair允许省略（输出另有float32量化）；非有限/非正尺寸预测记数并明确排除，GT不合法则失败。绝不把显著非物理重叠截成1。
3. 每帧、每阶段，对几何/argmax/真实类别分数资格最优pair、阈值邻近pair及固定随机pair，用独立GEOS/Shapely复核；误差>2e-6立即失败。
4. 每分片首帧及每100帧，在同数据/RNG下比较原始forward与插桩forward，输出张量结构/dtype/shape/bytes摘要必须一致；首尾model state摘要必须一致；加载权重的所有匹配state逐位一致，历史已知三个多余buffer明确列出，其余不匹配拒绝。
5. 每帧检查阶段几何/同类资格IoU不增加（2e-5数值容差）；全量保留数值receipt、预测/GT最优框坐标，禁止JSON NaN。

## 五阶段与统计定义
`raw → pre_nms(top-K) → score_eligible → after_nms(不截断数量) → post_nms(真实部署输出)`。
- 不改部署输出。诊断额外重放同一head后处理，max_num设为`pre_count * num_classes + 1`，只取消最终截断；不能用-1，因为本仓会把它当Python负切片。
- 几何覆盖：是否存在足够IoU的框。argmax同类覆盖只作补充；真正的类别资格使用每个候选的GT类别分数`> score_thr`，而非把argmax当多类别NMS资格。
- 同时报IoU .25/.5及mixed（Ped/Cyc .25，Car/Truck .5），按类别与0–20/20–40/≥40m拆解；不称全类别strict。
- GT由完整dataset.get_ann_info获取，显式过滤非四目标标签；未复刻全部KITTI difficulty/ignore及一对一匹配，因此不是官方moderate recall。

## 三卡与合并门
- GPU5/6/7分别处理原始index `%3 = 0/1/2`，各680帧。通过Subset只选择采样index，不切data_infos，保证N4历史索引不变。
- 独立等待每张卡连续两次memory<=200MiB且util<=5%；不结束其他用户任务、不抢剩余2GB显存；有卡先空闲即可先跑该片，不强等三卡同时空。
- 源码用封存commit快照隔离并发工作区修改。后台controller及每卡状态/日志持续写盘。
- 合并要求3片齐全、2040个原始index与sample_id无重无漏、source/config/checkpoint/data/code哈希一致、state/parity门通过；与旧报告仅比较过滤后的GT identity，不参考其失真的raw数值。
- 产物根目录：`/data/lurui/work_dirs/pre_nms_safe_parallel_20261019`。每片frames.jsonl/progress/report、controller状态、最终merged/report.json及summary.md保留。
- 首帧CPU回放已对齐独立最大IoU `.383964/.701566/.669214`；17项定向CPU回归通过。这不代替真实GPU执行门。

## 决策
只在有效性门通过后区分候选生成、top-K、分数阈值、NMS、最终截断；不据旧raw93.73%立新结构，也不自动长训。质量短训权重的排序off/on是后续另一项实验，不混入本轮。
