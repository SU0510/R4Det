# Box-query筛选：仅验证遍历三卡并行的执行修订（2026-10-18）

## 为什么切换

原GPU5串行验证S_ep12约32分钟，训练一轮仅约1分钟；GPU6/7空闲。
source frozen但每轮仍在线前向，四臂八读出与逐框诊断均在同一进程执行。
不继续扩展提速探针，改为直接在剩余真实验证上执行batch1三卡分片。

## 不变部分与边界

- base plan仍`experiment_v1_paired_screen.json`；全部原实现/输入封存、gate、cache、checkpoint约束继续校验。
- 新入口源码与本文由单独`box_query_parallel_execution_20261018.json`封存，回执明确记录执行修订SHA，不冒充原单卡执行。
- 原sealed screen.run训练循环、优化器、每步顺序、seed/RNG恢复、FP16特征往返、reader范围与读出、官方评测、停止门完全复用。
- **只有validate_online遍历替换**：GPU5/6/7 rank分别处理index%3==0/1/2，仍每次batch1。没有DDP、梯度同步、训练batch/预算变化。
- 每帧source预测boxes/scores/labels必须与已验证batch1完整artifact逐位相同；新一轮baseline AP仍必须42.1288±0.0002。
- 三片均完成、覆盖顺序/唯一性/数量通过后，按原全局顺序合并，再用原官方完整数据集评测；禁止各分片AP平均。
- 四臂和两读出全部保留，diagnostics原始计数求和，不删逐类/距离/点数诊断。
- 只从已经保存且完成val的checkpoint续训，保留所有已记录AP，不重训前序轮次。
- 若当前S_ep13未保存，仅放弃其尚未完成的验证和未保存更新，从S_ep12原optimizer/RNG重做S_ep13；完整原目录保留。
- source权重/cache/历史报告不改写，不重复全量导出/GT审计/smoke；分片原始产物与执行verified.json保留。
- 任一worker失败、source不一致、覆盖不全即报错，不生成完成回执，不自动开全量长训。

## 必要证明而非新增研究实验

9项纯CPU覆盖/顺序/汇总/拒绝缺片回归通过；真实剩余验证本身执行逐帧source等价与完整AP口径核验。
不为速度另跑整套性能或完整等价评测。已有S_ep12 AP保留；最终仍以S_ep12–16五轮等权均值与所有已记录val的峰值（值+epoch）报告。
