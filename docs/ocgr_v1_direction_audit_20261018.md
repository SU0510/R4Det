# OCGR v1 方向审计与先前判断纠正（2026-10-18）

## 1. 结论与证据边界

- 撤回“dense OCGR v1 是最有可能显著提升 AP 的方案”的强判断。已有证据支持优先研究 Car/Truck 的垂直/尺寸误差，但不支持“同一 BEV 上加一个 residual 回归头即可学会修复”。这是从错误属性诊断跳到可学习性/结构有效性的未经验证推断。
- 当前 dense v1 不值得按原方案继续完整训练或马上补 seed。没有可报告的 Overall 提升；n=1 且 ep12–16 不完整，不宣称其期望收益已被统计证明为负。
- 几何问题仍值得研究，但需要先证明误差能从现有特征或新的对象局部证据中被预测，不能把 oracle 修复当作该证明，也不能把“加 gate/Transformer”当作已知解。
- 本次只读代码和已有日志，并执行 CPU 梯度探针；无新训练、无 GPU 任务、无新的 AP 评估。已有 inference-off 结果见训练记录 §113.7，只解释部署态路径依赖，不当作重新训练消融。

## 2. 完整可用窗口：不是各类一起改善

区间均值为 **ep12–15，4 个 val 记录等权均值**（默认 ep12–16 尚缺 ep16）。全轮峰值为 **38.8429 @ epoch 14**；best saved 为 **38.8429 @ epoch 14**。两者含义不同，ep15 无保存权重。完整逐 epoch 曲线在 `docs/training_runs_full.md` §113.4，不在此用摘要替代。

| moderate 指标 | baseline seed0 ep12–15 | OCGR seed0 ep12–15 | Δ |
|---|---:|---:|---:|
| Overall 3D | 39.1024 | 38.2466 | −0.8558 |
| Overall BEV | 46.4710 | 47.8497 | +1.3787 |
| Car 3D strict | 47.5347 | 44.8765 | −2.6583 |
| Truck 3D strict | 29.0504 | 30.3725 | +1.3221 |
| Pedestrian 3D loose | 30.4703 | 32.4497 | +1.9794 |
| Cyclist 3D loose | 49.3541 | 45.2879 | −4.0662 |

来源：baseline 来自 `docs/gpmsf_ap_gap_trajectory_20261017.json` 的 `bases.base_seed0.metrics`；OCGR 来自 `/data/lurui/work_dirs/ocgr_v1_dense_seed0/20261017_162203.log.json` 的所有 `mode=val` 行。先对未四舍五入值求均值/差，再按十进制四位舍入。

这正是需要避免的类别间补偿：Truck/Ped 获益，Car/Cyc 下降，Overall 不升。仅凭 ep14 四类都不升的单点叙事不够完整。BEV 上升而 3D 下降提示几何/质量关联值得检查，但不证明 residual 自身在做坏修正；OCGR 不修改 x/y code，跨模型 BEV 改善也可能来自共同训练后 coarse/feature/排序的变化。

## 3. 已确认的实现事实：并不存在受保护的 coarse 基线

代码位置：`mmdet3d/models/dense_heads/anchor3d_head.py:445-469,515-534,705-746,853-899`。

实现是：

```text
c = conv_reg(x)
r = 0.5 * tanh(g(stopgrad(x), stopgrad(c)))
y = c + scatter_geometry(r)
L = L_bbox(y, anchor_target) + 其他检测损失
```

不存在独立的 `L_bbox(c, target)`，没有冻结 coarse，也没有独立保留 coarse/refined 两套可用检测输出。

`detach` 切断的是经 g 的梯度，不是 `y=c+r` 中 c 的直接梯度。在该实现中有 `dL/dc = dL/dy`；且 `dL/dy` 随 r 改变，故 coarse 和共享特征的训练轨迹不受保护。zero-init 仅保证初始化恒等，不保证训练后的非退化。

### CPU 实测

使用仓库 `me_rssm/sanity/test_ocgr.py:make_head(True)` 的真实 Anchor3DHead，seed=20261018，两个 detach 均 True，final bias=0.3，输入 `[1,8,3,4]`，对输出回归张量计算平方误差并反传，hook 捕获 conv_reg 输出梯度：

- `dL_dcoarse_equals_dL_drefined = True`（逐位相等）；
- coarse weight grad norm `0.0374603942`；feature grad norm `0.0004585419`；residual bias grad norm `0.0105117876`；
- 一次 SGD step 后 coarse weight 已改变。

这是梯度契约的直接证明，不是 AP 根因的独立证明。它推翻“detach 保护 baseline”的设计前提；不能据此声称训练期相互补偿已被定量分解。

因此 inference-off 不可能被当成训练前基线的重建。§113.7 的 A=38.8429/B=30.9901 只证明这个 checkpoint 依赖分支，不能据此判断加入模块的净训练贡献。反过来，“关闭一定不可能恢复”也不是一般定理；若发生恢复，只能说明该 checkpoint 的即时 residual 效应有害，不等价于训练期因果效应。

## 4. 从几何瓶颈到结构的两处证据缺口

### 4.1 oracle 证明修什么，不证明从哪里学到

训练记录 §110.3 的 70.3% 是 **Car 近失配 GT 的 499/710**；62.9% 是其中 BEV-pass/3D-fail 子集的 z oracle 修复比例，不是所有 Car GT，更不是可直接兑现的 AP 增幅。该细粒度 oracle 来自 baseline seed0 ep14 一个 dump；多 seed 反复支持的是 Car/Truck 的 BEV–3D gap，不是 62.9% 跨 seed 可复现的可学习收益。

v1 只取已有 BEV 和 coarse anchor code，增加 3×3→ReLU→1×1 非线性；没有解码 proposal 后按对象几何去重采样原图或原始 radar 高度证据。它可能提升函数拟合能力，但未证明提供解决垂直歧义的新证据。相对于完整对象局部几何读取器，它验证的是更窄的“同特征回归容量是否足够”，不能用失败一概否定几何路线。

### 4.2 历史负结果没有得到足够权重

§26–28 已有 Truck residual / detach / tower 未形成合格 Overall 提升，§29 后有 Ped 专项回归尝试。配方和维度不同，不能作为 OCGR 的严格对照；但它们是“同一 BEV 上再加回归分支可能重复类别权衡”的明确警告。v1 相比这些实验增加 coarse 条件、有界五维 residual，并未验证自己解决了此前失败的根本约束。先前推荐高估了差异、低估了这些反证。

## 5. 不应再包装成已知根因的解释

- **缺 gate**：当前回归监督本来就只选择正样本（`loss_single` 的 `pos_inds`）。不是“全网格都在强制回归背景”。推理全 anchor 应用 residual 的确存在，但这本身不足以证明 gate 能提高 AP；需先证明有害修正能用部署时可用信号分离。
- **有界等于精细/安全**：scale=0.5 是 bbox-code 单位。coder `delta_xyzwhlr_bbox_coder.py:79-89` 中，尺寸是 exp(code)，故尺寸乘数允许约 0.607–1.649；yaw 可变约 ±28.6°，中心 z 可变约 ±0.5 anchor 高度，且 dh 会改变 bottom-z。边界不小，但还未测实际 residual 饱和/偏置，不能据此认定本轮发生过大修正。
- **loss_iou 是 3D 几何质量监督**：本 head 的该损失实际是 detached decoded xy 上的 `exp(-dist/diag)` 中心度代理，不能监督 z/尺寸/yaw 的 3D IoU 改善。v1 仍主要使用原 anchor code 回归目标，没有候选级净改善目标。
- **KL 死了就是 RSSM 死了**：99.8% free-nats clamp 说明该正则项大多数元素不活跃，不证明隐状态对输入不敏感，也不证明 prior/posterior 分布相同；两者 std 明显不同。它也未解释 OCGR-specific 差异。
- **ep15 比 ep14 低证明后面不会升**：不成立。ep15 止损是预算决策，并非晚期学习曲线已被证明无反弹；默认比较窗口未完成，应明确这一限制。

## 6. 方向判决和最小可证伪验证（仅建议，不启动）

**终止把 dense v1 作为高优先级结构继续押注；保留“对象局部垂直/尺寸证据读取”作为待验证假设，而不是新的高成功率承诺。** 这也不是已完成的 RSSM 机制创新：v1 本身只是检测头扩容。

如继续，只先做一个可隔离的问题：固定已训练 baseline 的全部参数、固定 train/val proposal 生成规则，从训练集缓存的特征/候选学习 residual，在独立 val 上评价。先限于证据最强的 Car z，既不重训 backbone，也不同时碰 KL/prior/Transformer。

- 同 BEV 条件能泛化修 z：才支持可读出性不足；
- 同 BEV 不行而对象局部 image/radar 证据有增益：才支持证据读取不足；
- 定位指标改善但按完整部署流程 AP 不升：检查 score、重复框、NMS，而非继续堆几何；
- 两者均不能改善净 FN→TP（必须扣 TP→FN）且无法保护其它类：暂停路线。

同一固定 baseline 使“baseline 与 baseline+correction”成为真正受控的模块增量比较，但不能替代端到端训练结论。数据必须 train-only 拟合、val 仅按预登记规则评估，不用 GT 生成推理候选，不在 val 上搜索 oracle gate。优先看可部署净通过率与完整 AP，不用训练 loss 下降或权重非零充当收益证明。
