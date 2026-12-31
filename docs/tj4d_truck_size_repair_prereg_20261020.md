# Truck 尺寸-only 可学习修复：预登记（2026-10-20，GPU4 preflight 已过，16e 待启动）

## 0. 状态与边界

2026-10-19 首次 GPU4 watchdog 启动后，正式训练在空 GT 帧暴露了实现 bug：有真实 Truck proposal、但同帧没有 Truck GT 时，target 被错误返回为长度 0。现已改为对每条 proposal 返回等长 identity target，并补充校准/full-val 空 GT 路径；544 帧缓存全量审计为 543 个 proposal 帧、24,794 条 proposal/target、其中 305 帧无同帧 Truck GT。47 项 CPU 契约测试通过。retry1 preflight 再次精确复现 Overall 42.1288；完成回执：`/data/lurui/work_dirs/truck_size_repair_preflight_20261020_retry1/PREFLIGHT_OK.json`（sha256 `9416a533107b562c2fae393fbcf0fcf7f0429d51122bc160f5e7b1765b065a57`），plan sha256 `8ce8f1c4e0a4b0855253cd064181f30426f51970f0c40cffeb1b87de4fa8001d`。

本文件冻结假设、唯一干预、数据契约、运行预算与停止门。实现已补齐并完成 CPU 契约测试；用户明确授权使用空闲 GPU4，watchdog 以 `<=1024 MiB` 且 `<=5%` 为启动门，不触碰 GPU5/6/7 的 MCI-Pred。GPU4 preflight 已通过：544 帧缓存与 split/source 契约成立，zero-code 对真实 reader 前向逐位 identity，缓存 source 预测精确复现 Overall 42.1288。runtime receipt：`/data/lurui/work_dirs/truck_size_repair_preflight_20261020/runtime_receipt.json`（sha256 `8de64683f2d25798f552f79590551466ab656eb8bd9e380eda59ce9c7e7261f0`）；完成回执：`/data/lurui/work_dirs/truck_size_repair_preflight_20261020/PREFLIGHT_OK.json`（sha256 `8bd11ad00dca32df518143e4eeff0153703719c117fc43e6b1e8ca40193cfb0a`）。正式 16e 训练启动后由新 runtime receipt 记录 PID/设备/占用；预登记本身仍不是实验结果。

固定参考：

- source：`/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth`，sha256 `45722f38fb19f6d49a39eafb7c384862ef1435b902c43219a007a9c4a1113fe1`；
- val GT：`data/TJ4D/TJ4D_infos_val.pkl`，sha256 `8c27e699d11fc07204d8802a54819d11114905dc74782122da41b3510e4f9af6`；
- 序列代理 split：`docs/box_query_v1_split_20261018.json`，sha256 `a8f7245fe84a0f7fd0c944c8d6d2c32008759fac6f164fb8e5e45a0346664dd1`；
- source batch1 静态参考：Overall 3D moderate `42.1288`，Car strict `52.1199`，Truck strict `32.1592`，Ped/Cyc moderate loose `32.3719 / 51.8644`。

本轮只针对 **argmax label 为 Truck 的 source 检测**；不分类、不恢复候选、不改 score、不改 NMS、不改 xy/yaw/bottom-z，也不改 RSSM/prior/fusion。

## 1. 为什么不能直接重复“尺寸分支”

已有 §121 的 `components.json` 已经用五个真实 reader 权重做了 `z-only / dims-only` 官方 AP 反事实，不是只算 GT oracle。下表是 **fixed source evaluation membership + source fallback** 诊断，不是可直接部署的严格因果分解：

| 固定成员/回退诊断（S_ep12–16，n=5） | Car 3D strict | Δ vs source | Truck 3D strict | Δ vs source | 折算 Overall Δ |
|---|---:|---:|---:|---:|---:|
| source | 52.1199 | — | 32.1592 | — | — |
| image reader, z-only | 54.7428 | +2.6229 | 31.7562 | −0.4029 | +0.5550 |
| image reader, dims-only | 52.0311 | −0.0888 | 32.2361 | +0.0769 | −0.0030 |
| both reader, z-only | 54.5498 | +2.4299 | 31.4485 | −0.7107 | +0.4298 |
| both reader, dims-only | 52.2280 | +0.1082 | 32.2456 | +0.0864 | +0.0487 |

原始证据：`/data/lurui/work_dirs/box_query_v1_offline_audit_20261018/components.json`，sha256 `0678d73a9bebc839d6f963751ff644a959f7901a17ce65aa66a9d87fa49e8c09`。脚本说明与 `caveat` 明确其为只读诊断：恢复原 source 评测槽位，被过滤槽位回退 source 几何，新增槽位不进入；因此下列数不能冒充新模型成绩。

因此：

1. “Truck 尺寸有 oracle 空间”成立：531 个 raw 未达标 Truck 中，仅替换尺寸有 368/531（69.30%）越过 0.5；但这只是 GT oracle。
2. “现有共享 reader 的 dims 输出能兑现”**不成立**：Truck 仅约 +0.08 AP，且 image 臂 Car 同时回退；折算 Overall 接近 0。
3. 已有约 +1.1 AP 的强 reader 主要来自 Car 几何与 Truck 质量重评分，不能把它的收益回填成尺寸修复成功。

所以本轮不是“再跑一遍 v1 dims 分支”，而是只检验一个新的目标策略：**只对固定 xy/bottom-z/yaw 下确实可由尺寸越过 0.5 的真实 Truck proposal 学习尺寸；原 TP 和不可修复框必须学成 no-op。**

## 2. Hypothesis 与可证伪预测

**H-size**：冻结 source 和现有观测路径，类别条件化的尺寸-only reader 能从真实 proposal 的局部 image/BEV 观测中学到可泛化的 Truck `w/l/h` 修正；在保持 score、xy、bottom-z、yaw、NMS 输出集合不变时，官方 Truck AP 提升且不损伤原 TP。

证伪条件：

- 机制门：在 train-calibration 的可修复集合上，预测尺寸不能稳定提高 IoU，或原 TP 损伤 >5%；
- 部署门：完整 val 的 S_ep12–16 五轮均值 Truck AP 不升，或 Car/Ped/Cyc 任一变化；
- 即使命中均值，若收益只来自单一 epoch 或由少数高分框重复匹配制造，也不进入正式训练。

## 3. 唯一干预与实现契约

### 3.1 模型/输入

- 复用 `BoxQueryReader` 的 image+BEV 取证路径与目标类 token；不新加 raw radar、全局 Transformer、RSSM 或 fusion 变量。
- 输出 code 从 4 维缩为 3 维，仅表示 `log(w/w0), log(l/l0), log(h/h0)`；**LiDAR bottom-centre x/y/z、yaw 永远为 identity**。`w/l/h` 改变高度时，派生 3D gravity-centre z 会随 `h/2` 改变，这是尺寸-only codec 的必然结果，不另加 z 预测。
- 训练前只读覆盖检查：fit 432 帧有 20,306 个真实 Truck 输出，其中 949 个可修复；cal 112 帧有 4,488 个，其中 168 个可修复。若改成“固定 gravity-centre z”则在相同真实输出上可修复正例为 0，因此该错误口径被显式排除。
- 尺寸 log-ratio 逐维硬 bound 为 `0.7`（约 2.01× 上限）；GT 目标超出任一分量 bound 的 proposal 归为不可修复并学 no-op，不裁剪成一个永远到不了 GT 的正样本。zero code 对 kernel/输出均逐位 identity。
- 推理只处理 `labels_3d == Truck(3)` 的 source 输出；Car/Ped/Cyc 的框、score、label 必须逐位不变。

### 3.2 真实 proposal 与 teacher 选择

只使用真实 source 输出，不使用 GT 插框或合成扰动框：

1. 对每个 Truck proposal，在同一帧同类 GT 中寻找“仅替换 w/l/h、保持 bottom-z/xy/yaw”后 3D IoU 最高的 GT；
2. 若 source 原框对该 GT 已经 `IoU >= 0.5`，target 固定为 identity；
3. 若 GT 尺寸的 log ratio 超出 `0.7` bound，target 固定为 identity；
4. 若 bounded GT 尺寸仍不能使 IoU `>= 0.5`，target 固定为 identity；
5. 仅当原框 `<0.5` 且 bounded 尺寸-only teacher `>=0.5` 时，使用 bounded GT log ratio 作为正 target。

此策略把“参数可达、确实跨阈值、原 TP 不退化”写进 target，而不是只把 GT 尺寸当回归标签。推理不使用 GT。

### 3.3 数据与采样

第一轮 screen 复用已存在的 544 帧真实缓存：

- `/data/lurui/work_dirs/box_query_v1_screen_paired_20261018/screen_cache/manifest.json`；
- sequence-proxy fit 432 帧、train-calibration 112 帧；两类都不来自 val；
- 保留全部真实 Truck proposal，包含低分框、false positive、无 GT/背景帧和无 Truck 帧；
- 按 source score 分层 `<0.01 / 0.01–0.1 / 0.1–0.25 / >=0.25` 等质量采样，避免高分框吞掉低分困难负例；
- 不做依据 val/GT 的候选挑选，不改变 topK、score、NMS 或输出槽位。

这是 post-NMS 尺寸修复 screen，因此本轮不需要 `top1000` 外候选；若以后迁到 pre-NMS，必须另立实验，不能把这里的结果直接搬过去。

### 3.4 训练预算

- 单卡物理 GPU4；用户已明确授权，watchdog 等到 `<=1024 MiB` 且 `<=5%` 后启动，GPU5/6/7 上的 MCI-Pred 保持不动。
- 16 个 reader epoch，`S_ep=1..16`，默认窗口 `S_ep12–16`；
- 432 optimizer steps/epoch（每帧一个真实缓存帧 step）、单步最多 batch 256 个真实 Truck proposal、AdamW `lr=3e-4`、`weight_decay=0.01`、grad clip 10；
- seed `20261021`，deterministic；
- source 全模块 `eval()`、BN 冻结、`no_grad`；只有 reader 参数接受梯度；
- 先只在 112 帧 train-calibration 做机制门，通过后才花 2040 帧 val 前向。

## 4. 评价与门

### 4.1 机制门（112 帧 train-calibration，官方 evaluator）

必须同时满足：

- 可修复 Truck teacher 数 >= 10；否则样本不足，实验无效而非“失败”；
- 预测尺寸相对 identity 在可修复集合上的 median 3D IoU 提升 > 0.05；
- work point `score>=0.25` 的 Net TP（repair − damage）> 0；
- 原 TP 被改坏比例 <= 5%；
- Truck 3D strict calibration AP 相对 source 不下降。

任一不满足：停止，不跑 full val，不改 loss/bound/采样阈值重试。

### 4.2 完整 val screen 门

只在机制门通过后执行，评估全部 2040 帧：

- 主摘要：`S_ep12–16` 五轮等权均值，n=5；
- Truck 3D strict 均值相对 source `>= +0.25`；
- 因 Ped/Cyc/Car 必须不变，折算 Overall 3D moderate `>= +0.06`；
- 五轮中至少 4 轮 Truck Δ 为正；
- 原 TP damage 与 repair 同时记录，不能只报净 AP；
- Car/Ped/Cyc 的 81 项中对应指标必须逐位不变（允许浮点格式化误差）。

未过门：停止尺寸-only 路线；不得凭单个峰值 epoch、改阈值、改 bound 或换成多公式融合继续挑 val。

### 4.3 通过后的边界

通过仅表示“尺寸分量在冻结 source 上可学习兑现”，允许下一步做独立 reader seed 和更大训练集确认；仍不等于：

- 独立 detector seed / 未见数据确认；
- 超过已有强 reader（43.2429/43.2981 window n=5）；
- 可写进论文的 RSSM 机制贡献。

只有与强 reader 的 matched on/off 组合也通过后，才讨论部署；论文主创新仍需 RSSM 机制证据。

## 5. 必须保存的逐项记录

- 配置、唯一变量、source/cache/split/实现 SHA、runtime receipt；
- 完整逐 epoch：loss、repair/damage、Truck median IoU、逐类 AP；
- `S_ep12–16` 窗口逐项均值、全轮峰值（值+epoch）、best saved（值+epoch，仅 checkpoint 可用性）；
- 每类别 3D/BEV/2D、Ped/Cyc 不变性、空点/低分/距离分层；
- 结论、失败归因与下一步；完成后更新 `docs/training_runs_full.md`，若 `docs/todo.md` 有对应项则标记完成。

## 6. 非目标

- 不预测 z、中心、xy、yaw；
- 不把 Car-argmax 的 Truck 漏检当作本轮尺寸修复覆盖；
- 不做 class reassignment、score recalibration、NMS 重排或 topK 扫描；
- 不修改 RSSM/prior/KL、GP-MSF、fusion 或检测头分类分支；
- 不把 GT oracle 的 69.30% 写成可学习收益。
