# 97 · 不确定性 × 校准 × 质量：选型综合

> 输入：`14_uncertainty_calibration.md`、`11_ranking_ap_quality.md`、SGCB/BASQ 代码与实验口径。

## 1. 选型矩阵

| 方法 | 目标 | 训练变化 | 推理变化 | 能证明什么 | 不能证明什么 | 决策 |
| --- | --- | --- | --- | --- | --- | --- |
| Temperature scaling | 分类概率校准 | held-out 拟合 1 参数 | 单调 score transform | ECE/NLL 改善 | 3D 定位或 AP 自动提升 | P0 baseline |
| Focal calibration | 训练中改善校准 | focal + temperature | 温度变换 | 校准与精度关系 | QFL 场景必然有效 | P1 |
| MC dropout | epistemic uncertainty | dropout 已有 | N 次 forward | 预测分布方差 | 方差已校准/等于 SGCB logvar | 离线诊断 |
| Deep ensemble | epistemic uncertainty | N 个模型 | N 次 forward | 单模型遗漏的不确定性上界 | 低成本部署可行 | 离线 oracle |
| Evidential DL | belief/uncertainty 显式参数化 | 新 head/loss | 单次 | OOD/不确定性是否可学习 | IoU 质量自动准确 | P2 |
| Heteroscedastic NLL | aleatoric uncertainty | variance 监督 | 单次 | 观测噪声是否可建模 | epistemic 不确定性 | P1 诊断 |
| SGCB logvar/gate | 质量残差条件 | 已有 | 已有 | 与几何误差的相关性 | Bayesian/校准含义 | 保留并验证 |

## 2. 与 AP/排序的关系

- **Calibration 不等于 ranking**：温度是单调变换，不改变同类候选顺序；AP 通常不变。
- **Uncertainty 不等于 quality**：epistemic variance 高可能意味着模型没见过，aleatoric variance 高可能意味着雷达点差；二者都不直接等于 rotated IoU。
- **Quality 不等于 confidence**：一个高 cls score 的框可以定位很差；QFL/Varifocal 才把质量写入联合表示。
- 因此，uncertainty 模块若要影响 AP，必须明确接入哪条路径：candidate mining、quality target、ranking loss、NMS score 或 abstention。没有路径，就没有 AP 机制。

## 3. SGCB/BASQ 验证阶梯

### P0：相关性与 shuffle 对照

1. 收集 val 的 `logvar`、gate、raw cls、joint score、3D IoU、误差类型。
2. 按类别、距离、radar point count、遮挡/天气分箱。
3. 报告 logvar/gate 与 IoU error、FP/FN 的 Spearman/分箱统计。
4. 推理时 shuffle logvar/gate 输入，观察质量输出、NMS 排序和 AP 是否退化。

**通过**：存在稳定、跨类/跨距离可复现的误差关联，shuffle 后质量退化。
**停止**：无相关性，或只有训练集相关；此时 uncertainty conditioning 只是冗余特征。

### P1：calibration baseline

- 用独立 held-out calibration split 拟合温度。
- 报告 AP、ECE、NLL、reliability diagram、Ped/Truck 分组校准。
- 不在用于排名的同一 val 上拟合温度后直接宣称提升。

**停止**：ECE 改善但 AP/排序无变化，只能写 calibration 贡献，不能写 AP 主机制。

### P2：uncertainty oracle

- 小规模 MC dropout 或 2–3 个 ensemble 模型，只做离线探针。
- 检查高 variance 是否对应高 IoU error/OOD/传感器失效。
- 若 oracle 也无信号，停止 evidential/ensemble 路线。

## 4. 实施约束

- 正式训练仍用 systemd user service 保护性启动；uncertainty 探针不改变正在运行的 SGCB-Q。
- 同物理卡集合、同训练协议才比较；跨卡/跨协议只作混杂参照。
- 多次 stochastic forward 会改变 FPS/延迟；必须与 AP 一起报告。
- 训练日志、receipt、逐 epoch 曲线和 `docs/evidence/` 必须保留。

## 5. 当前结论

SGCB uncertainty conditioning 值得保留，但当前证据只支持“条件特征有效”这一层解释，不支持 Bayesian/calibration 宣称。下一步先做 P0 相关性与 shuffle 对照；若通过，再加 temperature calibration baseline；只有 oracle 显示单模型遗漏明显信号时，才考虑 evidential 或 ensemble。
