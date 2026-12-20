# pre-NMS 类别配额保持质量排序预登记（2026-10-19）

## 目的与证据来源
- §131 证明现有 legacy IoU branch 在 Truck/Cyclist 有额外几何排序信息，但全局替换分类 score 会严重伤 Pedestrian/Cyclist；同时 raw→pre-NMS 仍有 1493 个官方 moderate GT 覆盖损失。
- 本实验只回答一个快速问题：**保持每层 topK 总数和每类配额不变，只在 Car/Truck（或仅 Truck）类内用现有 IoU branch 重排，能否在不牺牲 Ped/Cyc 的前提下把更可能匹配的候选送进 NMS，从而提升官方 AP？**
- 不训练、不改网络、不改 checkpoint、不改 NMS/score/最终 max_num；只改变每层 `nms_pre` 截断前的候选身份。最终进入 NMS 的分类分数和几何框完全保留原模型输出。

## 固定条件与唯一变量
- 固定封存源码 `2769962422feb80141c42ca1cc877de8248260b1`、GPMSF mainline dense BPTT1 seed0 `epoch_16.pth`、TJ4D val 2040 帧、legacy Box3D、原 evaluator、`nms_pre=1000`、`max_num=300`、BEV NMS IoU 0.5、score_thr=0。
- 每帧只调用一次 source forward；在同一组 head 输出上重放 baseline 与四个排序臂，避免不同 forward 噪声。
- baseline：原样 `scores.max(dim=1).topk(1000)`，必须逐帧不改变真实返回结果，81 项官方指标须与 §130 的 `topk_1000` 参照完全一致。
- 配额定义：先由 baseline 得到每层每个 argmax 类的 topK 名额；后续臂严格保持这些名额。只在名额内部重排，因此不会通过把 Ped/Cyc 名额挤给 Car/Truck 制造类别间 AP 转移。
- 四个臂：`quota_sqrt_car_truck`、`quota_quality_car_truck`、`quota_sqrt_truck`、`quota_quality_truck`。其中 `sqrt` 指 `sqrt(class_score * quality)`；quality 为现有 `conv_iou` sigmoid 输出（legacy centerness，不是 aligned IoU3D）。
- 当前 quality branch 未按真实 3D IoU 训练，因此本实验是**结构可用性门**，不是最终质量头方案；任何收益都必须之后用 aligned-IoU 训练复核。

## 预登记判据
1. 执行门：2040/2040 唯一帧、每帧一次 forward、四臂各2040输出、帧 identity/evaluator/source/checkpoint/hash 门通过、模型 state 前后一致、baseline 81项与 §130 完全一致。
2. 主判据：某一臂 `Overall_3D_moderate >= baseline + 0.15 AP`。
3. 防拆东墙：主判据臂不得使 Pedestrian 或 Cyclist 单项下降超过 0.25 AP，且 Car 或 Truck 至少一项提升 0.20 AP。未过此门只记为机制负结果。
4. 若 baseline 不能精确复现，或任一臂破坏了分类配额，整轮无效；不比较相对 AP。
5. 即使过门也不自动长训。下一步只能据此决定是否训练 aligned-IoU quality head，并另做 matched train-time on/off；禁止直接把 legacy quality rerank 当论文主贡献。

## 记录口径
- 本实验是同一 checkpoint 的推理反事实：**区间均值不适用；全轮峰值不适用；best saved 不适用。**
- 必须保留 81 项逐臂指标、逐类 AP、delta、selection overlap/替换率、baseline 精确复现门和完整运行回执。
- 证据目录：`/data/lurui/work_dirs/pre_nms_rankers_ep16_gpu3_20261019`。

## 执行修订与结果回执
- 执行中只追加无假设变更的修订：封存源码导入顺序、专用可写cwd、每帧输出wrap为单prediction、head tuple转部署`pts_bbox`映射、从已缓存输出评测。全部原因与runner SHA记录在`preregistration.json`的`prereg_amendments`。
- 有效前向完成2040帧×1次；baseline 81项与§130 `topk_1000`精确一致，AP `42.1288`。最佳臂`quota_sqrt_car_truck`仅`+0.0020 AP`，`quota_sqrt_truck +0.0001`；`quota_quality_car_truck -4.3701`、`quota_quality_truck -0.7905`。主门和防拆东墙门均FAIL。
- 旧runner在官方转换失败前未落盘逐层selection overlap；明确记为记录缺口，因负结果已决定停止该路线，不重跑2040帧补描述性统计。完整81项、失败回执与输出变化见`docs/training_runs_full.md` §132。
