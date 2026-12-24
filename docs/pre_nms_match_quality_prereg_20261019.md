# pre-NMS official-match / score-quality 审计预登记（2026-10-19）

## 目标与边界
- 只复核已有 §127–§130 审计暴露的三个假设：raw→topK 损失是否属于官方 moderate 有效 GT；分类分数是否与真实 3D IoU 脱钩；Truck raw 未覆盖主要由中心、尺寸、高度还是 yaw 导致。
- 不训练、不改模型、不改变已部署预测；不把 candidate-space 一对一匹配结果当 AP，也不把反事实修框当可部署收益。
- 固定封存源码 `2769962422feb80141c42ca1cc877de8248260b1`、GPMSF mainline dense BPTT1 seed0 `epoch_16.pth`、TJ4D val 2040 帧和原 legacy Box3D 数据路径。另一会话 dirty 代码不混入。

## 固定问题与统计口径
1. **官方 moderate 有效性**：按 TJ4D `clean_data` 规则，camera-range `0<r<=50` 为 easy、`50<r<=70` 为 moderate、`r>70` 为 hard，hard 与 difficulty<0 不计入 moderate。Other 不属于四目标类。
2. **一对一匹配**：按 KITTI-3D 的类别独立、GT 顺序、最高 IoU、未分配预测规则；Overall moderate 使用 Pedestrian/Cyclist loose=0.25、Car/Truck strict=0.5，且 IoU 必须严格大于阈值。pre-NMS 阶段对每个类别使用该类真实分类分数（不是 argmax 类别）作为候选空间，stage after/post 使用实际多类 NMS 输出。
3. **score-quality 相关性**：对 pre-NMS 候选保存 max-class score、best GT 对应类别分数、辅助 IoU 分支输出、best-IoU 和同类 best-IoU；计算 Pearson/Spearman，并同时给出全体、score>1e-3、IoU>0.1 子集。相关性只描述排序信息，不等于 AP。
4. **Truck raw geometry probe**：对官方 moderate 且 raw mixed IoU<0.5 的 Truck GT，取其 raw 最佳 IoU 框，分别只替换 GT width/length/height/dimensions/xy/z/yaw 及组合，观察反事实 IoU 是否达到 0.5；另按最佳 raw 框的 argmax 类拆 Car/Truck。

## 预期有效性门
- 全量 2040 个唯一 dataset index，顺序与 val 标注一致；target GT 8917，官方 moderate 8523。
- 单次前向/帧，输出不变，模型 state 前后 digest 相同；config/checkpoint/val/runner hash 固化。
- 若有效性门失败，不采用相关性或匹配数值；若通过，仅用于决定后续验证方向，不自动长训或启动新模块。

## 停止条件
- 本轮只作方向门。无论结果如何，不自动启动训练、不扫更多 topK、不直接更换 NMS/Transformer/GPMSF；后续模型修改必须另立 matched on/off 预登记与 AP 对照。
