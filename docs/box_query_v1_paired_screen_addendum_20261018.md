# Box-query v1：batch1 成对筛选口径补充预登记（2026-10-18）

## 目的与现有证据

优先验证 reader 的可学习性与官方 AP，不再扩展提速工程。
历史 source D_ep16 的三卡/per-rank batch4 验证为 42.1124；
`/data/lurui/work_dirs/box_query_v1_batch4_replay_20261018/result.json`
已在同一 batch4 口径精确重现该数值。
现有 export/validate_online 均逐帧 batch1，完整2040帧得到42.1288。
这不是 reader 收益；不得把42.1124与batch1结果混排。

## 执行契约（在任何 reader screen val 前冻结）

- 新 plan `me_rssm/box_query/experiment_v1_paired_screen.json`；旧 plan/失败报告保持原样。
- screen 静态成对 source = **42.1288**，容差仍 **0.0002**；历史42.1124另列。
- source权重/实现/数据/split/seed/精度/训练预算/四臂/修正范围均不变。
- 16个 S_ep，仅12–16完整val；四臂相同初始化，432 fit/112 calibration。
- both/geometry 继续长训门：S_ep12–16五轮等权均值相对同口径source≥+2AP，Car/Truck不退，Ped/Cyc逐项不变。
- 其他臂用于归因，不用峰值/事后换主臂替代该门；不自动启动正式全量长训。
- 新 full source 重放已有6分50秒结果，不再为提速重复跑；anomaly-off/numba-jit/544帧缓存/共享source验证保持。

## 唯一允许的跨 plan 复用：明确可追溯的预测载荷迁移

此段仅对旧预登记§8的“不可跨版本复用”作以下狭义例外，不准通用改哈希刷绿：
1. 迁移器先校验父/子plan全部输入与实现封存；除参照口径、运行修订说明、此补充文档外，语义必须完全相等。
2. 只复制已有完整 val predictions.pt；验证旧manifest的plan/source/legacy/GT检查、2040帧连续覆盖及载荷SHA。
3. 新manifest明确标注原manifest/载荷/父子plan SHA与复用原因；保留原文件不修改。
4. **不复用/改写旧smoke、oracle或gate**。新plan真实smoke重做，官方oracle从相同预测重新计算，仍走原fail-closed gate。
5. 原全量GT审计证据保留供引用，数据/loader封存未变，不重复执行同一审计。
6. cache导出可与准备独立并行；任何拟合必须等新gate和完整cache同时成功。

## 报告与止损

oracle +5.6830仅表示GT属性回放空间，不是可学习收益或数学严格上界。
当前reader区间均值：不适用（S_ep12–16 n=0）；全轮峰值：不适用；best saved：不适用。
后续保留全部逐轮/逐类/几何诊断与窗口逐项均值，不以摘要替代明细。
第一份完整val只能作早期信号；无稳定成对收益则不因oracle空间大而盲目长训。
