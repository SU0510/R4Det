# 11 · AP 排序、定位质量与候选一致性

> 面向 R4Det、SGCB-Q、BASQ 的排序/质量文献卡。核验日期：2026-11-26。
> 证据级：A=原论文与官方关键实现均已核验；B=原论文/元数据已核验但原表或代码未完整复核；C=二手/仅摘要，不作为确定事实。

## 一句话结论

 dense detector 的 AP 瓶颈不是“分类头不够强”这一件事，而是 **训练样本、分类—定位联合表示、推理排序、top-K/NMS 四者不一致**。BASQ 已覆盖其中三段；后续最值得补的是部署边界候选学习和类别条件排序，而不是继续堆几何分支。

## 1. 方法地图

| 方法 | 核心问题 | 机制 | 与 BASQ 的关系 | 证据 |
| --- | --- | --- | --- | --- |
| AP-Loss (CVPR 2019) | 分类损失不等于 AP | 用 differentiable ranking surrogate + custom backward 替代逐样本分类 | BASQ pairwise ranking 的理论来源；实现不等价 | B |
| APE-Loss (CVPR 2022) | AP-Loss 的 ranking pair 不都具有信息量 | 用归一化分数与定位质量做自适应 pair 选择 | BASQ boundary-ring mining 可借鉴，不能直接搬聚类 | B |
| RankDetNet (CVPR 2021) | 独立优化 rank/localize 会冲突 | 在排序约束下联合学习 proposal 排序与定位 | 支持“质量残差应服务排序” | B |
| GFL/QFL (NeurIPS 2020) | 分类与定位质量表示/使用不一致 | 将质量并入分类向量，QFL 用连续软目标训练 | SGCB-Q/BASQ 的直接基础 | B |
| VarifocalNet (CVPR 2021 oral) | 分类分数或 cls×IoU 仍不能可靠排序 | 学习 IoU-aware classification score，Varifocal Loss 训练 | BASQ `cls + delta_q` 的最近邻 | A |
| TOOD (ICCV 2021 oral) | 分类与定位任务不对齐 | T-Head + `score^alpha * IoU^beta` task-aligned assignment | BASQ 候选/metric 设计来源 | A |
| PAA (ECCV 2020) | 固定 IoU assignment 与模型状态脱节 | 概率 anchor assignment + IoU prediction 用于 NMS | safe-band 的软 assignment 思路 | B |
| FreeAnchor (NeurIPS 2019) | 手工 IoU threshold 限制匹配 | maximum-likelihood learning-to-match | 不优先：改 assignment 会扩大实验面 | B |
| 3D IoU-Net (2020) | 3D NMS confidence 不准 | IoU-sensitive corner feature + 3D IoU alignment | 支持预测质量用于旋转 3D NMS | B |
| PISA (CVPR 2020) | 所有样本对 AP 贡献不同 | prime sample attention，按 AP 贡献重加权/采样 | 支持优先学习边界样本而非随机 hard mining | B |

## 2. AP-Loss 与 APE-Loss：从逐点分类到排序

### AP-Loss

- 原论文：*Towards Accurate One-Stage Object Detection with AP-Loss*，CVPR 2019，arXiv `1904.06373`，DOI `10.1109/CVPR.2019.00526`。
- 官方代码：`cccorn/ap-loss`，commit `10092a1ff261d93aeca9fcf52bfa1ed206442596`，MIT。
- 已核验代码事实：
  - 正例 logits 的最小值减去 `delta` 形成候选负例阈值；
  - custom backward 中正例梯度为 `-(1 - prec)`；
  - loss 为 `1 - sum(prec) / fg_num`。
- 能迁移：排序目标、precision-weighted positive 更新、只关注可能改变 AP 的负例。
- 不能直接迁移：官方 custom autograd 与 dense head/optimizer 的耦合；BASQ 的普通 pairwise softplus 只是 surrogate。
- R4Det 验证：与 SGCB-Q 同初始化、同卡同协议，单独替换 ranking loss；观察 Ped/Truck AP、top-K recall、ranking AUC，不能用总 loss 下降代替 AP。

### APE-Loss

- 原论文：*Revisiting AP Loss for Dense Object Detection: Adaptive Ranking Pair Selection*，CVPR 2022，arXiv `2207.12042`。
- 官方代码：`Xudangliatiger/APE-Loss`；本轮未逐行运行。
- 机制：认为 AP-Loss 的关键是 positive-negative ranking pair；用归一化排名分数与定位分数选择更可靠的 pair，并覆盖正例/负例两侧误差。
- 对 BASQ 的启示：boundary ring 应优先选“分类接近阈值且定位质量有区分度”的样本，而不是简单取 raw score 最大的负例。
- 风险：聚类/ pair selection 增加超参和训练不稳；v2 先做只读探针，确认现有 boundary ring 已覆盖高误差 pair 后再改。

## 3. GFL / QFL / VarifocalNet：质量融入分类表示

### GFL / QFL

- 原论文：*Generalized Focal Loss*，NeurIPS 2020，arXiv `2006.04388`。
- 代码事实：MMDetection `v2.28.2` commit `e9cae2d0787cd5c2fc6165a6061f92fa09e48fb1`，`gfocal_loss.py`：
  - 负例 target=0，权重 `sigmoid(pred)^beta`；
  - 正例 target=IoU，权重 `|IoU - sigmoid(pred)|^beta`。
- 论文链接的 `implus/GFocal` 本轮不可达，不能写成“官方仓库已读”；以 MMDetection 固定 commit 作为代码证据。
- BASQ 对应：`joint_logit = raw_cls.detach() + delta_q`，正例用旋转 3D IoU 软目标，负例零目标。
- 必须保持：训练与推理都用同一 joint score；否则 QFL 会退化为普通 cls。

### VarifocalNet

- 原论文：*VarifocalNet: An IoU-aware Dense Object Detector*，CVPR 2021 oral，arXiv `2008.13367`。
- 官方代码：`hyz-xmaster/VarifocalNet`，commit `f459696240b4442b75bcebbbe4f0910ee4e0f66b`，Apache-2.0。
- 已核验损失：
  - 正例 focal weight = IoU target；
  - 负例 focal weight = `alpha * |sigmoid(pred) - target|^gamma`；
  - 底层仍是 BCE-with-logits。
- 与 QFL 的区别：QFL 对正例使用“预测与软目标的误差”调制；Varifocal 直接按 IoU target 加权正例。
- R4Det 边界：旋转 3D IoU、雷达弱几何、Ped/Truck 稀疏正例都会放大软目标噪声；必须做 IoU target 分箱误差报告。

## 4. TOOD：任务对齐不是“把两个 loss 相加”

- 原论文：*TOOD: Task-aligned One-stage Object Detection*，ICCV 2021 oral，arXiv `2108.07755`。
- 官方代码：`fcjian/TOOD`，commit `1bda27c6f290c5b828c566eb95ea50fed75a53cb`，Apache-2.0。
- 已核验 metric：`alignment_metrics = bbox_scores^alpha * overlaps^beta`，且 score/IoU 均 detach 后参与 assignment。
- T-Head 同时学习 task-interactive 与 task-specific 特征；TAL 用 alignment metric 选 top-k 候选并处理多 GT 冲突。
- BASQ 对应：deployment-aligned miner 用 joint score 与 top-K 边界；SGCB uncertainty 作为质量条件。
- 不可直接迁移：TOOD 的 anchor-free “中心必须在 GT 内”约束不适用于 R4Det dense anchor；`alpha/beta` 也不应照抄 2D 默认值。

## 5. PAA、FreeAnchor 与 3D IoU-Net：assignment 与 NMS 质量

### PAA

- *Probabilistic Anchor Assignment with IoU Prediction for Object Detection*，ECCV 2020，arXiv `2007.08103`。
- 按模型当前分数拟合正负概率分布，并用预测 IoU 与分类组合作为 NMS score。
- 对 BASQ：safe-band 是“低权重难负例”而非 PAA 的概率 assignment；二者不能混称。若 v2 要动态 assignment，需要单独的样本分配协议和同容量对照。

### FreeAnchor

- *FreeAnchor: Learning to Match Anchors for Visual Object Detection*，NeurIPS 2019，arXiv `1909.02466`。
- 用检测 customized likelihood 做 learning-to-match，打破手工 IoU 限制。
- 对 R4Det：改动 assignment 会同时改变正负样本、bbox 回归和 SGCB 监督，属于高风险主线，不建议与 BASQ v2 同时做。

### 3D IoU-Net

- *3D IoU-Net: IoU Guided 3D Object Detector for Point Clouds*，arXiv `2004.04962`。
- 增加 3D IoU 分支，用 corner feature、corner geometry encoding 和 IoU alignment 提高 NMS confidence。
- 对 BASQ：证明“分类分数不是定位质量”在 3D point-cloud detection 中同样存在；但 BASQ 是 dense rotated 3D residual，不是 proposal-level corner branch。
- 外部结果仅说明机制可行，不是 R4Det 增益。

## 6. PISA：优先样本不等于最难样本

- *Prime Sample Attention in Object Detection*，CVPR 2020，arXiv `1904.04821`。注意标题不是 “Piecewise Sparse Attention”。
- 按样本对 mAP 的贡献排序，优先训练 prime samples；论文报告其优于随机采样及 OHEM/Focal 等 hard mining。
- 对 BASQ 的直接启示：
  - Ped/Truck 的 per-class quota 有必要，但配额必须服务 AP 边界；
  - 不能把所有低 IoU 背景都当 hard negative；
  - safe-band 只作用于已有 `label_weights == 0` 的背景，避免与正式 assignment 打架。
- 当前证据边界：safe-band +2.16 是 **post-NMS oracle 上界**，不是可部署 AP，不能写成模块收益。

## 7. 对 BASQ 的结论

1. **保留**：QFL joint score、deployment top-K mining、pairwise ranking、top-K membership、safe-band、train-only hierarchy。
2. **优先 v2 只读探针**：按 `raw score × IoU target` 或 TOOD metric 重排 boundary ring，检查是否覆盖更多高 AP 误差 pair。
3. **暂不引入**：FreeAnchor 式动态 assignment、PAA 概率 assignment、AP-Loss custom autograd 全套。
4. **验收指标**：除 Peak-3 Mean/BestVal 外，必须同时看 pre-NMS recall@1000、post-NMS recall@300、Ped/Truck AP、joint-score calibration、ranking AUC；只看总 AP 无法定位机制。

## 8. 代码入口

- 官方/固定 commit：`CODE_INDEX.md`
- clean-room 参考：`code/ranking_quality.py`
- 聚焦测试：`tests/test_lit_reference_code.py`
