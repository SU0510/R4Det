# 小预算topK同前向配对对照（2026-10-19）

- 假设：上一轮扩大topK只有约+.025 AP，仍未回答1000是否过大。只检验nms_pre300/500/1000，不训练、不改权重/质量分数/类别配额/NMS/最终300框。
- 同GPMSF mainline seed0 ep16、legacy Box3D、封存源码2769962、val2040帧。GPU567按原dataset index%3分片，各680帧；Subset保留完整data_infos供N4历史索引。
- 每帧恰好一次网络forward；包装原get_bboxes_single，在同一组原始head输出对象上仅替换cfg.nms_pre重放300/500，返回原1000结果。首帧及每100帧再次重放1000逐位校验；所有帧返回1000结果与捕获输出校验。加载权重/历史几何常量、首尾state、导入来源、输入hash、帧ID及合并完整性均设硬门。
- 三片导出后，自动在GPU567分别合并300/500/1000全部2040帧，调用原dataset.evaluate，保留每组全部81项metrics、原始预测与KITTI预测。主指标Overall_3D_moderate；同步检查Ped/Cyc loose、Car/Truck strict，不能只报总体上涨。
- 本轮1000为主对照；与上一轮1000=42.1288全部81项比对，差异显式记录。历史42.1124精确复现未通过的问题仍未解决，不用其作为本轮Δ分母，不把小差值叫稳定收益。
- 区间均值不适用、全轮峰值不适用：只有同一ep16权重的推理反事实，无新训练曲线/权重。没有额外预算搜索或自动长训；若只是微小变动或类别收益互抵，结束预算方向。
- 输出：`/data/lurui/work_dirs/pre_nms_small_sameforward_ep16_20261019`。JSON预登记与runner在启动前复制封存，不随工作区修改；另一会话dirty改动不混入。
- 启动前检查：2项纯CPU回归通过（相同输入对象、唯一配置变量、baseline replay、方法恢复/异常恢复）；py_compile通过。不为此额外跑一轮GPU冒烟，直接以全量任务首帧硬门检查。
