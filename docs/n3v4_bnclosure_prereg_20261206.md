# n3v4（BN 轮换闭合修复臂）预注册（2026-12-06，发射前冻结）

> 性质声明：**修复臂**（fix-only）。基座/协议/标签/边结构/损失全部继承
> n3v3 原样，唯一变量 = 双边重开路径的 BN（及一切 stateful buffer）统计
> 污染闭合。依据：n3v3 终态探针排查（§287）——四个损伤假设全证伪后，
> 唯一实测缺陷 = h 振幅 −6.6% / bev rms −5.3% 的系统性漂移（BN 轮换污染
> 指纹，未因果闭合）。

## 1. 假设

n3v3 判负（Peak-3 43.8264 vs det 45.9064，§286）的可修复成分 = 双边重开
路径的 BN 统计污染：G4 snapshot/restore 只覆盖 4 个 BN 模块，写分支
reentry 前向在 train mode 下更新未被覆盖的 stateful buffer，污染随训练
累积 → 解释"ep8 前同速、晚期压平、Cyc 先赚后崩（ep8 57.88 → ep18
51.65）"的曲线签名。闭合后若 AP 回升，BN 通道坐实；若不回升，clean 基座
不兑现为结构性（基座依赖假设收紧），n3 线终态。

## 2. 唯一干预（相对 n3v3）

- 基座：`official_parity_N3_18e_rssm_bptt0_gpu6base_det`（n3v3 同款）；
- write 包：n3v3 原样（双边 consecutive、存在性标签 + v2a 去噪）；
- **唯一变量**：写分支计算期 stateful 统计零污染——修复/补全
  `_snapshot_bn` 覆盖（含 `running_mean/var/num_batches_tracked` 全字段
  与全部被 reentry 前向触达的模块），若覆盖不可行则改用写分支计算期
  BN eval-mode 冻结（det 前向照常 train mode）；不碰损失、标签、边、
  权重、调度。
- 协议与 n3v3 完全一致：GPU6、18e、非分布式、`--deterministic --seed 0`、
  同初始化/评估。

## 3. 发射前置门（穷尽审计，不过则不发射）

- **审计探针**：加载 n3v3 ep18 ckpt，枚举模型内全部 stateful buffer
  （BN1d/2d 的 running_mean/var/num_batches_tracked 及其他任何
  running_* buffer），快照后执行一次含写分支的 train 前向
  （train_step 全链路），逐 buffer diff。
  - **发现泄漏** → 主仓修复覆盖 → 重复审计直至零漂移 → 进发射流程；
  - **零泄漏** → 假设前提崩塌（漂移应为 write 梯度经权重的正常传导，
    无统计污染可修），**臂不发射**，只记录审计证据并停。
- 审计探针须先 smoke（单 batch）再全量（规则 8）。

## 4. 发射前验收清单（fwv1 流程）

1. 单测：BN snapshot/restore 全字段等价（含 num_batches_tracked）；
2. CPU parity：vs n3v3 共享 state_dict 逐张量一致，仅 BN 闭合相关 diff；
3. ckpt 载入：无新增缺键，shape_mismatch=0；
4. 全链路 smoke（非分布式，真实 dataloader，train_step）：G1–G8 继承
   n3v3 版 + **G4 升级为穷尽版**（全部 stateful buffer 零漂移断言，非
   仅 4 模块）；
5. 协议审计：解析后配置 vs n3v3 逐键 diff，唯一变量 = BN 闭合；
6. 快照纪律：主仓 commit → 纯拷贝快照（无 .git）；
7. 保护性 unit：GPU6 UUID（`GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`）、
   TMPDIR 固化、Restart=on-failure/30s、StartLimit、work_dir 全新断言、
   `--deterministic --seed 0`；
8. 发射后四项验收 + 首桶状态零漂移在线键。

## 5. 在线机制门（不判定 AP）

- 穷尽零漂移断言全程在线（逐 step 抽样校验 stateful buffer 还原）；
- **h 振幅漂移探针 ep8/14/18**（复用 bev_readout，对照 det 同 epoch
  ckpt）：预期 ≈0（n3v3 实测 −6.6%）；
- Cyc 逐类曲线伴随记录（n3v3 签名类）。

## 6. AP 门与三向解读（发射前冻结）

- 主判据 Peak-3 `pts_bbox/KITTI/Overall_3D_moderate`；同卡同协议对照 =
  n3v3（43.8264）与 det 基线（45.9064）；
- **回升至 ~45.5+**：BN 通道坐实——G4 级穷尽修复成为一切双边重开臂的
  强制项，并回头标注 h2（§285）解读耦合（h2 共用同骨架）；
- **仍 ~44 平顶**：BN 证伪，clean 基座不兑现为结构性（基座依赖收敛为
  主因），n3 线终态冻结，write 线以 fwv1 基座为唯一兑现场；
- **中间值**：部分通道，逐类拆解（Cyc 恢复度为主读数）+ h 振幅漂移
  残差归因。

## 7. 跨臂耦合（发射前记录）

- h2（GPU5，在跑）与 n3v3/n3v4 共用双边重开骨架：发射前用审计探针对
  h2 快照骨架做同型审计（CPU 或 GPU6），若同泄漏记入 §285 解读条款；
  h2 本体不中断。

## 8. 排队项（不进本臂）

- sgcbv1 同卡 det 基线（§246.6 悬置，基座侧问题，另行排队）；
- 供给扩充在 clean 基座的复制（h2 在 fwv1 基座的判定先行，不重复）；
- 读取侧/位移回归/中位分裂（维持关闭）。
