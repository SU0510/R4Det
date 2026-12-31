# 预注册草案：CandidateBeliefMemory（CBM）候选级概率 belief 记忆
## （SGCB v1 三卡栈 + CBM 单变量，18e）（2026-11-09，DRAFT）

> 本文档为**草案**（DRAFT），启动训练前由主线程定稿冻结；冻结后跑前不改动
> 任何验收门。实现已完成（me_rssm/cbm，分支 codex/cbm-20261109），实现落点与
> 偏差见 docs/agent_reports_20261109/C_cbm_implementation.md。体例沿用
> docs/canvas_dynamics_prereg_20261109.md。

## 1. 问题与假设

读出侧是本项目唯一稳定涨分通道（SGCB 配对 +3.07；dense predictor 线三次 AP
不兑现，文献确认该路线零正例）。文献空白已确认：所有 radar-camera 检测器
（CRT-Fusion/RCBEVDet++/Horizon3D/Sparse4D-Radar/SGDet3D++/4DR360/Doracamom/
R4Det）的历史机制全部是**确定性**的（阈值、门控、warp、替换规则），无一维护
「带不确定性的对象级 belief 状态」；最强确定性对照 = SGDet3D++ DVC（同容量
硬阈值替换规则，+3.19）。

**H1**：把帧级 dense predictor（已判负）的跨帧信息需求搬到**候选级**——给
top-K 候选各记一张 belief 卡片（位置/速度/不确定度），帧间 predict→correct，
以 detach 上下文注入 SGCB trunk——可以在不动 SGCB v1 增益的前提下带来 AP 净
增益。**H2**：概率状态（σ 加权精度混合、σ 动力学、软置信）提供确定性硬规则
不可复制的收益（由 DVC 同容量对照 + 概率必要性阶梯检验，见 §4 门 3/门 4）。
**H3**（下界）：CBM 投影层零初始化 + detach 注入保证初始恒等于 SGCB v1 栈，
训练下界不劣化（T9 逐位一致单测 + cbm-off eval 仪器）。

## 2. 变量边界

- **相对 SGCB-v1 三卡栈（单变量声明）**：唯一变量 = CBM 加入。SGCB v1 头、
  LACA、MotionAligned RSSM、KL、损失、数据流一位不动。
- **run 内自分离（主归因仪器）**：CBM 是零初始化附加通道——同 checkpoint
  **cbm-off eval**（`set_cbm_active(False)`：不查记忆 + 不喂 payload，cbm
  trunk 列恒零，与 SGCB-v1 逐位一致）在 ep8/ep12 配对执行，给出
  「SGCB-v1 三卡」首测数（填补 §207 只剩单卡口径的空白）；**cbm on−off 配对
  差 = CBM 净贡献**，另配 ctx shuffle 配对（§104.37 仪器，信息主仪器）。
- 正/负结果均可单变量归因（单变量 + run 内自分离双保险）；归因顺序：先
  CBM 机制探针（§4 门 1/门 5），再 on/off 配对，最后跨 run。

## 3. 设计冻结（已实现为准；偏差见实现报告）

**载体**：`CandidateBeliefMemory`（me_rssm/cbm/cbm_memory.py），K=256 槽位。
卡片字段：anchor(7)（xyzwlhyaw，来自该帧 decode 后候选）、vel(2)（帧间位移
EMA 0.7/0.3）、pooled ctx 源特征(2C+1=513，当前帧 SGCB ctx 在候选中心池化，
detach)、σ_pos(2)、conf、age、位移残差标量。槽位状态全部为普通张量，不注册
Parameter/buffer（不进 DDP 广播与 checkpoint）。

**可训练参数（仅二）**：emb_proj Linear(513→128)（槽位存 detach 池化源，
消费期活图投影——写期编码器只会喂 detach buffer，是 §208 死梯度陷阱）；
ctx_proj Linear(133→128)（卡片→trunk 列）。**两者零初始化**：初始 CBM 对头
输出零贡献，模型初始恒等于 SGCB v1 栈（T9 逐位一致；先例：sgcb delta_head
零初始化、canvas 写回门 g 零初始化）。注入点与 canvas_ctx 同层（trunk 输入
769→897，列拼接在 no_grad 采样段之外）。

**帧循环（N3=2 历史 + 1 评分帧；检测头只在评分帧运行，因此历史帧走
「记忆探针 pass」——主线程 2026-11-09 修正案）**：

1. **探针 pass（历史帧）**：`extract_feat(feat_or_dict=0)` 暂存融合特征与
   已发布的对齐态；`_cbm_observe_history_frame` 在 no_grad 下跑父级头卷积
   （跳过 refiner/NLL/assignment/loss），decode 取 score>τ top-K 候选建槽/
   更新。
   - `probe_frames='last'`（**冻结 v1 默认**）：只在帧 N-2 探针一次，记忆
     寿命 = 一次 predict→correct 进入评分帧；开销 = 每 iter 一次头卷积
     （无骨干重跑、无图）。
   - `probe_frames='all'`（后备臂）：每个历史帧探针，槽位有 age-2/age-1 两
     代，实现任务书原案的逐帧演化；开销 = 每多一历史帧 +1 次头卷积。
2. **Predict（每帧对所有活槽）**：anchor ← anchor + vel·Δt（Δt=1 帧常量，
   TJ4D ego 位移实测 ≈0，q90 0.0033m）；σ ← σ + 0.1。
3. **Associate**：score>τ（τ=0.3）top-K 候选（恒按分数降序）与活槽贪心
   最近邻匹配（候选逐个认领最近未占用槽，中心距 ≤1.5m）。
4. **Correct（匹配槽）**：xy 精度加权混合（w=1/σ² vs 1/σ_obs²，σ_obs=0.3m
   固定）；z/wlh/yaw 直接取观测（冻结不确定度模型只覆盖 xy）；vel ←
   0.7·vel+0.3·(obs−prev_anchor)；conf ← min(1, conf+0.2)；σ ← max(0.15,
   0.8·σ)；残差 = ‖obs−pred‖。
5. **新生**：未匹配且 score > 现存活槽 conf 中位数（torch.quantile 标准中
   位数）的候选按分数序补空槽；初值 σ=σ_obs、conf=0.5、vel=0、age=0；当帧
   新生豁免软死亡。
6. **软死亡**：未匹配活槽 conf×0.95；conf<0.3 或 age>5 逐出（FIFO 记账）。
7. **全部写入 detach（P2）**：记忆路径对 encoder/backbone/trunk 梯度恒 0
   （T2 硬断言；消费散射与收集在 no_grad 块之外——no_grad 包裹任一段都会
   复活 §208.8 死代码，T2/T10 已各抓住一处）。
8. **消费（仅评分帧，评分帧=头运行的帧）**：关联候选 anchor 逐个 gather
   匹配槽卡片 [emb 128 + σ(2)+conf+age/5+残差 共 5] → ctx_proj(133→128) →
   注入 SGCB trunk；无匹配槽的 anchor 卡片为全零向量 → 投影后为 bias（初始
   恒零）。v1 不改 cls score、不改匹配/损失（纯 ctx 增强）。
9. **样本边界**：`cbm_memory.reset()` 与 `temporal_fusion.reset_state()` 同
   点调用（forward_train + simple_test）；invalid 样本在 `reset_for_samples`
   同点 `reset_samples` 清空（T5）。
10. **eval 开关**：`set_cbm_active(False)` = cbm-off eval 仪器（§2）。
11. **DDP 垫片**：`project_ctx` 内含精确零的 emb_proj 参与项（0.0×有限值
    恒等），空匹配 iter 也保证全部 CBM 参数在图内（T7）。

**已知近似（冻结）**：LACA config 下评分帧头输入是 backward-projection 精炼
特征，而历史帧探针只见到融合特征（backward projection 仅当前帧运行）；候选
分布略偏移由 1.5m 关联门吸收。探针帧不喂 cls_logit_residual（candidate A）
——CBM config 不启用该通道，无实际影响。

## 4. 运行验收门（冻结；DRAFT 待主线程定稿）

1. **零训练关联质量探针（机制统计量，SGDet3D++ 式）**：现成 SGCB-v1
   checkpoint + CBM 头（strict=False 加载，CBM 侧零初始化），val 序列上
   cbm-active 前向收集 `memory.last_step_stats` 与逐匹配对 GT 距离。脚本口径
   （`me_rssm/sanity/probe_cbm_association_20261109.py`，启动前实现）：≥64
   个等距 val 序列、eval 模式、统计 ① match_rate = n_matched/n_candidates
   ② purity = 匹配槽中心 1.0m 内存在该帧 GT 中心的比例 ③ newborn_precision
   ④ slot 存活曲线。门：match_rate > 0.3 且 purity > 0.5（ep8 先跑，可独立
   于训练进度）。
2. **权重活性门**：ep2 vs ep4 CBM 侧（emb_proj/ctx_proj）非逐位变化；dense
   侧同查（应同步移动）。**冒烟期硬 sanity**：训练 ≥2 iter 后 cbm-on 与
   cbm-off eval 输出数值**不再相同**（若仍逐位相同 = 投影层死代码或 eval
   harness 漏传参——§181.6 教训；CPU 侧由 T10 以模拟训练权重先行覆盖）。
3. **DVC 同容量硬阈值对照（内置最强确定性对照）**：同 K=256 槽位表、同
   关联规则（score>0.3 top-K、1.5m 门、贪心最近邻），Correct 步替换为
   SGDet3D++ DVC 式硬规则（硬阈值替换：矛盾即整卡覆写/丢弃，无 σ 加权、无
   软置信、无 σ 动力学）。作为配置臂（`correct_mode='dvc'`，启动前实现）与
   概率版同协议对比；**概率版 AP 未能超过 DVC 臂 → 概率主张不成立**（P6）。
4. **概率必要性阶梯（reset §6 阶梯）**：① mean-only（精度混合 → 固定权
   重均值）② σ→0（σ 恒 σ_obs，无动力学）③ fixed-noise（σ 动力学 → 常量
   调度）。三臂与概率版 AP 差在窗口噪声内 → 「概率机制无必要」如实归档；
   任一臂显著更差 → 概率必要性成立。
5. **AP 门**：ep12 Overall_3D_moderate ≥ **max(主线 44.2573 − 1.0,
   cbm-off 基线 − 1.0)**；**cbm-off eval 同点单列**（SGCB-v1 三卡首测数）。
6. **弱观测分层评估**：按 radar 支持度分箱（val 序列按每帧 radar 点数四分
   位；GT 级按 radar 支撑点数分箱）报告 cbm on−off 配对差——假设：弱观测箱
   增益 ≥ 强观测箱（belief 记忆的价值集中在观测稀疏处）。
7. **机制-AP 关联门**：ctx shuffle 配对差（信息主仪器）显著 > 0 且
   on−off 显著 > 0 = CBM 有实活；on−off ≈ 0 = free-rider，如实记档。

## 5. 统一口径与对照

- 主窗口 ep12–16（n=5）区间均值 + 全轮峰值(+epoch) + best saved（奇偶
  epoch 与速度包条款由主线程定稿时确认）。
- **对照表**：
  | 对照 | 数值 | 协议 | 备注 |
  |---|---|---|---|
  | 主线 mask_v2（official parity 18e） | 44.2573 / 45.0920@ep13 | bs2×GA2×3GPU | 协议同 |
  | SGCB v1 单卡观测 | 46.3990 / 47.5247@ep9 | bs2×GA6 单卡 | 协议不同，单列 |
  | **cbm-off（同 ckpt）** | run 内产出 | bs2×GA2×3GPU | SGCB-v1 三卡首测数 |
  | DVC 同容量臂（如跑） | run 内产出 | bs2×GA2×3GPU | 门 3 |
- 单 seed 观测 run；协议 bs2×GA2×3GPU（有效 batch 12，`cumulative_iters=2`
  显式覆盖——laca_sgcb 的单卡 GA6 是遗产值，继承即协议偏离）。

## 6. 停止条件

- ep12 AP floor（门 5）击穿 → STOP + 门 1/门 7 探针归因；
- 门 1 关联质量探针两次（ep8/ep12）match_rate < 0.3 且 purity < 0.5 →
  「候选级跨帧关联不成立」判负止损，如实归档；
- 门 3 DVC 臂 ≥ 概率版 → 概率主张判负（机制归档，模块可作 ctx-only 保留
  评估）；门 4 三臂全平 → 同判；
- OOM/速度超出冒烟门且升级梯（探针帧 detach → 'all'→'last' → bs 调整）
  不可解 → STOP。

## 7. 启动前硬门

- [x] CPU 全套单测通过（T1 关闭逐位一致 / T2 梯度纪律 / T3 predict-correct
      数学 / T4 死亡-新生 / T5 reset / T6 全 invalid 恒等 / T7 DDP 参数参与
      / T8 参数预算 <1M / **T9 零初始化开启逐位一致** / **T10 detector 帧序
      集成 + 探针调度 + 布线契约**）；10/10 PASS，SGCB v1 回归 12/12 PASS。
- [x] 契约检查（config 内断言）：SGCBAnchor3DHead + sgcb/cbm 键齐备、
      `rssm_bptt_steps==0` 显式存在、seq_len==3、`publish_aligned_states==
      True`、samples_per_gpu==2、**cumulative_iters==2（三卡协议）**、
      base 链无 cbm 键漂移。
- [ ] DDP 3 卡 2-iter 冒烟：无 NaN/OOM、显存增量记录（CBM 静态估算 +115,712
      参数 ≈ 0.44 MiB 权重 + 槽位状态 B×256×513×4B ≈ 1.0 MiB@B=2，激活增量
      主要为 897 宽 trunk 列 + 消费卡暂存）、**cbm-on/off 输出发散断言**
      （训练 ≥2 iter 后）、find_unused_parameters=False 可行性结论（见实现
      报告：T7 垫片下可行；base config 维持历史 True，无新增 DDP 税）。
- [ ] `probe_cbm_association_20261109.py`（门 1）与 `correct_mode='dvc'`
      （门 3）实现并入硬门清单。

## 8. 文献与空白声明

- 概率式对象级状态：无文献正例也无反例（没人试过）——真空白，验证协议自建
  （门 1/3/4 即自建协议）。
- 最强确定性对照 SGDet3D++ DVC（+3.19，同容量对照先例）→ 门 3。
- detach 记忆先例：StreamPETR `rec_memory = topk_gather(...).detach()`；
  CBM 沿用 P2 detach 纪律并加活图投影（可训练输入恒 detach）。
