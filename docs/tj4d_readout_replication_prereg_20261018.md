# 固定互补读出的双新种子复核预登记（2026-10-18）

## 假设、边界与停止条件
探索结果：固定source D_ep16=42.1288；Car图像几何+Truck真实3D质量排序，reader ep12–16均值43.26812（+1.13932）、全记录峰值43.3995@R_ep14。
本次只检验读出初始化/抽样种子稳定性；不声称新数据、新source或RSSM机制确认。

- 新种子20261019、20261020是整数随机种子，不是运行日期。
- 网络/目标/fit432与cal112/模板/source/路由/几何界限/分数sqrt公式固定。
- 图像头仍按原方案同时监督Car/Truck，推理仅用Car几何；质量头保留原selection+3D-IoU损失，推理仅用Truck质量。
- 图像每种子16×432 frame-step；质量每种子16×48185 proposal draws、189步/epoch；精确优化器见JSON。
- GPU5/6各训一个图像seed，GPU7顺序训两个质量seed；复用缓存，无新source导出。
- 验证放到训练结束后，三卡各一次source遍历处理全部十个权重对。模型无dropout/BN，无依赖val的调度或提前停止；调度差异不改变训练更新。
- 五轮配对全部评测，不挑epoch、不调阈值、不按结果更换组合。
- **稳定性门**：两个新种子各自五轮均值≥source+0.8，Car/Truck均非负、Ped/Cyc不变。0.8是此次预先固定的收益保留标准，不替代原+2效果门。
- **原效果门**：每种子均值≥source+2且目标类不退；即使通过也不自动长训。
- 失败不补种子直到通过；软件错误保留失败事实、明确修订，不热改训练。

## 记录与复现
- 可执行计划：`me_rssm/box_query/experiment_readout_replication_20261018.json`；含代码/输入SHA和缓存stat inventory（不是tensor字节哈希）。
- 入口：`tools/confirm_tj4d_complementary_readout.py`。
- 输出：`/data/lurui/work_dirs/tj4d_readout_replication_20261018`；全16轮fit/cal曲线、全部81项val指标与分类拆解。
- 预登记时新full-val区间均值n=0、全轮峰值无、best saved无。结果分seed报告R_ep12–16 n=5均值、所有已测val峰值（值+epoch）；best saved单列为图像/质量权重对。
- 五epoch不是五个seed；静态source42.1288不混用历史batch4=42.1124或40.88。
- 这不是未见测试集确认，也不是完整检测器多seed复现。定向CPU测试23项通过；无依赖修改。

## 完成补记（不改预登记规则）
两新reader种子复核完成；窗口43.24290/43.29806，峰值43.5257@R_ep16/43.4918@R_ep13，均过+.8稳定性门、未过原+2门。完整结果见`docs/tj4d_readout_replication_results_20261018.md`和训练记录§123；未启动长训。
