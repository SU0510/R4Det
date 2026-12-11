# RSSM 健康度审计与复活设计（2026-12-11）

> 本文档沉淀 2026-12-10/11 会话的机制讨论链：DreamerV1/V3 定位 → free_nats 臂
> 证伪 → 消费者破产诊断 → 复活设计。证据均可回查（lit 卡、training_runs
> §150-151/§208.8/§209-210/§218、fwnats01 训练日志）。写作目的：给 BPTT 臂
> 预注册提供机制依据，并为论文 Analysis 章存料。

## 0. 一句话诊断

**V1 的 RSSM 健康，是因为它的每个部件都有一个"不破产的消费者"；
我们的 RSSM 所有消费者都破产了。** "Dreamer 机制迁移到感知失效"
（RCBEVDet ≈0、DriveWorld、我们的 predictor 线）的深层原因同此：
感知特征太静态，自监督消费者全部破产。

## 1. 谱系定位：结构上是 V1 形态，不是 V3

对在跑代码（BEVRSSMTemporalFusion）与 lit 卡（docs/lit/04，V1 卡为
2026-12-10 ar5iv+repo 实读版）逐维对照：

| 维度 | DreamerV1 | DreamerV3 | 我们 |
|---|---|---|---|
| 状态结构 | 稠密空间（conv RSSM） | 向量，z=32 categorical→1024 维无空间 | 稠密空间 (B,C,H,W) 逐 BEV cell |
| z 分布 | 对角高斯 | unimodal categorical | 对角高斯 |
| KL | β=1，free nits=3，**无 balancing** | free bits + balancing | per-cell floor + balanced dyn/rep |
| 训练时序 | 50 步 BPTT + 想象 | 同 | BPTT0 单步 filtering |
| 状态用法 | 采样（想象需要） | 采样 | 恒 posterior mean |
| 消费者 | 像素重建+reward+价值梯度（**不破产**） | 同 | 见 §3（**全破产**） |

引用分工：conv-RSSM+高斯空间状态引 V1（1912.01603）；free bits 引
PlaNet；KL balancing 引 V2/V3。**勿把 V3 当总架构出处**（其 z 无空间
结构，与对象寻址写入在定义上不兼容）。

## 2. free_nats 臂证伪（2026-12-11，fwnats01-gpu7，ep4 判）

**设计预期（已证伪）**：floor 1.0→0.1 会"放行 KL 梯度"，prior 开始被训练。

**实测**：kl_raw init 3.15 → 第一个 epoch 内塌至 0.03-0.04 并贴死
（地板 0.1 之下）；clamped_ratio 98-99%（KL 仍零梯度，loss≈0.104=地板）；
mu_diff_sq 0.008、post_std 0.248 / prior_std 0.275（prior/posterior 合并）；
AP 无害（ep1 22.93 / ep2 29.03 / ep3 38.08，轨迹健康）。

**方向性错误（教训入档）**：free-bits 地板的语义 = **向下压的停止点**
（保住水位以下的信息后停止施压），不是"打开就训练 prior"的开关。
下调地板 = 把塌缩平衡点往下邀请（0.38→0.03）。v1→v2 的 +3.12
（floor 0→1.0）与此自洽：**升地板才是提高信息水位**，方向与我提案相反。

**为何平衡点在地板之下、q≈p**：没有任何任务损失为 z 携带证据付钱——
读出有 `+feat` 残差旁路（检测可完全无视 z）、recon 轻松收敛、fw 写
只有 1/13 且压的是未来存在性不是证据角色。KL 无对手，压至吸收态。

## 3. 消费者破产审计

| 部件 | V1 的消费者（不破产） | 我们的消费者 | 状态 |
|---|---|---|---|
| z 证据角色 | 像素重建（细节无限难，工资永续） | recon(h,z)→feat，收敛 0.002——目标太静态，工资只付动态残差 | **破产** |
| h 时序角色 | 50 步 BPTT 的重建+价值梯度 | 检测走 `+feat` 旁路不付；fw 写 1/13；无 BPTT | **半破产** |
| prior/transition | KL(dyn)+想象轨迹重建 | KL 被地板+塌缩吸干；唯一活口 fw 写 | **破产** |
| 任务消费 | reward/价值（RL 货币） | AP（唯一的活消费者，但接不进状态深度） | 在场但断路 |

**统一死因**：感知特征准静态 → 一切"预测特征"类消费者目标可自预测 →
loss≈0 → 无压力。已证伪实例：recon 0.60→0.002；predictor 线
pred_loss 近零（inline −1.28 / bufpred −1.10，§209-210）；BalanceV1
std 双饱和（§218）。RCBEVDet ≈0、DriveWorld 同死法。

## 4. 历史解剖：BalanceV1 与 BPTT1（防再误读）

- **BalanceV1 判负 ≠ 时序梯度判负**。其三条动力学通道全死：pred 支路
  BPTT0 死代码（§208.8）；KL 被同一地板吸收（std 双饱和 §218）；
  bundle 混杂（balancing+free-bits+PPR 读出三件套，模块 docstring 自警）。
- **BPTT1 在修复包代码上 matched 判负 −1.95**（§150-151，24e，BPTT0
  41.2909）；数据流修复救不了（pre −2.16 / post −2.08，459f3f2 audit）；
  bundled BPTT1+KL hook 线索 +0.59（7081 行，方向偏正）；§212-Bb
  （fusion-only bptt1）两次 launch OOM 未启动。
- 修复链（507aa96→459f3f2→a502959）经 merge-base + hunk 抽查确认
  **在现役主线与全部现役快照树在位**（2026-12-11 逐盘 grep 验证）。

## 5. 复活设计（排序与门）

**主菜：BPTT k=2（checkpointed）**——把唯一不破产的消费者（检测）接进
时序通路。假设句（预注册用）：

> 缺失的成分 = 检测侧对时序信息的向上压力。fw 写有此方向但份额 1/13
> 太弱；十月 BPTT1 是无制导的 det 洪水（旧 spine、无 fw 写、无 guard、
> KL 死）。现在 checkpointed k=2 + fw 写在场 + guard 重标定的平衡
> 从未测过。

配置要点：k=2（seq_len=3 下即全历史梯度；k=1 有假阴性风险）；循环栈
逐帧 checkpoint（计算换显存，写路径 checkpoint 先例在）；测速门
≤3.2 s/iter 才发；**guard 重标定**（det 梯度进 θ_w 后 share 语义变，
P2 账本重测定 τ）或显式消融；逐 epoch 状态时序 AUC 轨迹探针必跑
（det 冲刷通道是新未知数）；18e 筛查；嵌套 checkpoint 与写分支
_FutureStateCheckpoint 的合成是最大工程风险。

**第二卡候补：z 读出手术**（拆/收窄 `+feat` 旁路，强迫检测消费 z）。
冻区（读出矩阵证伪 §272-275+#3），重开需明确假设；早期断粮风险
（z 初期是垃圾）需渐入门控；**只在 BPTT 臂显示"时序内容起来了但 AP
不动（有内容没消费）"时立项**。注意：对现役 checkpoint 做静态依赖度
探针是循环论证（量到的是旧平衡态，不是新制度下的潜力）——本问题只能
真训练验证（on/off 纪律）。

**明确不做**：KL 参数继续调（方向已证伪）；categorical z（无消费方，
换分布不治塌缩）；数据流修复去除（pre-repair BPTT1 实测更差 −2.16，
修复链在现役树全在位）；富重建/预测目标（consumer 破产会复发，
predictor 线已证伪）。

## 6. 论文框架（本审计的 Analysis 用法)

Method = Temporal State Programming：对象寻址未来存在性写入（活消费者）
× 课程化 horizon × 逐类梯度守护 ×（若成立）检测时序压力通路。

Analysis 核心论点：**自监督消费者破产**——感知特征准静态使 Dreamer 式
重建/预测压力消失（recon 0.002、pred_loss≈0 实测；RCBEVDet ≈0、
DriveWorld、predictor 线同死法），因此任务监督必须直接对象寻址写入
状态，且以梯度守护控制其份额。当前帧塌缩定律（GO-2/D1/侵蚀三证）与
本审计互为表里：塌缩 = 破产的表现形式。

## 7. fwnats01 臂处置（已终态，2026-12-11）

KL 功能性失效（floor 0.1 与 1.0 等效死）。**终态：用户令 ep6 出数即
掐**（12-11 14:12 UTC+8，ep7 中段截断），终态冻结于 runs §308、验收
与结论见 docs/fw_freenats_prereg_20261210.md §A：

- AP ep1-6 = 22.93/29.03/38.08/33.71/40.88/40.42——ep4 深坑（−5.7）
  为瞬态，ep5/ep6 落后 fwv1 同段 −1.2/−3.1（跨卡标注）；
- **ep1-6 曲线冻结为 BPTT 臂的同卡同协议 matched control**（det 冲刷
  判别基线）；ep1-5 checkpoint 已清理，ep6 留探针/分析；
- 运行插曲：04:55 UTC 快照盘（切自 95d4bc8，早于 46370a4 守卫）生产
  崩溃一次，Restart=on-failure 自动 resume 救回——快照盘落后 git 的
  坑第三次付费。

## 8. BPTT k=2 臂落码与发射（2026-12-11，本审计的直接产物）

§5 的"主菜"当日完成设计-实现-冒烟-发射全链（预注册
docs/fw_bptt2_prereg_20261211.md，验收 §L，runs §308）：

- **实现定稿**：写路径活图分支 = 折叠帧 no_grad（backbone 退图，fw
  家族纪律）+ fusion 段 checkpoint；`_FutureStateCheckpoint` 升级——
  重算叶子条件性 requires_grad、backward **回传 h_state/z_state 输入
  梯度**（feat 恒 None），k=2 状态链经 Function 节点贯通；burn-in
  契约逐字节不变；硬门改能力旗标 `accepts_future_write_bptt`；
- **与十月 BPTT1 的语义差异（−1.95 只作先验）**：覆盖范围（本臂
  backbone 无图，det 洪水物理限制在 θ_w）/ 历史帧损失（fw 写替代
  recon/KL，spine 既有契约）/ 深度（k=2 全历史 vs k=1）——干净单变量
  只相对 fwnats01 对照成立；
- **冒烟**：无 checkpoint 直通版第一迭代 OOM（22.43/23.52 GiB）→
  逐帧 checkpoint 定稿（即路线图预案）；50-iter 真训练 = 2.31-2.50
  s/iter（门 ≤3.2 过，开销仅 +5-13%）、21.4 GB（低于 BPTT0）、写损失
  正常；单测 4/4 含"边 0 权重 0 下帧 0 参数仅经状态链得梯度"的深度
  证明；
- **发射**：GPU7（14:12 UTC+8），验收五件套过，首迭代 2.503 s/iter
  与冒烟吻合；ETA ~2.6 天（≈12-14 晨）；
- **读数计划**：M1 = 状态时序 AUC（ep6/ep12 探针）vs fwnats01 对照
  不倒退且上升；M2 = guard 账本重测定；AP 无害线 −1.0；"有内容没
  消费"读数出现 → z 读出手术立项（§5 第二卡）。
