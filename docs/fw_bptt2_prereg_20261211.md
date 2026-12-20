# fw BPTT k=2 活图臂预注册（2026-12-11）

用户指令立项（"今晚 ep6 出来就掐掉上新的吧"）。**单变量 =
`model.rssm_bptt_steps 0 → 2`**，基座 = fwnats01 链逐字节继承
（fwv2abd2 spine + free_nats 0.1 + guard share_cap 0.4 + D2 + 课程 +
same_target 2:1），协议 18e / lr 2e-4，GPU7。对照 = **fwnats01 ep1-6
（同卡同协议 matched control）**；det 锚 = dkpdet 45.0699（GPU7）；
fw 线参照 = fwv1 46.6240（GPU5，跨卡标注）。

## 1. 假设（机制句，冻结）

> 缺失的成分 = 检测侧对时序通路的向上任务压力。fw 写有此方向但份额
> 仅 1/13；十月 BPTT1 是无制导的 det 洪水（旧 spine、无 fw 写、无
> guard、KL 死，matched 判负 −1.95 §150-151）。checkpointed 级 k=2
> （seq_len=3 下即全历史梯度）+ fw 写在图 + guard 平衡的组合从未测过；
> bundled BPTT1+KL hook 线索 +0.59 方向为正。

机制依据：消费者破产诊断（docs/rssm_v1_audit_and_revival_20261211.md
§3）——全部自监督消费者破产（recon 0.002 / pred_loss≈0 / 检测旁路 /
KL 吸收态），唯一不破产的消费者是检测，但 BPTT0 下其梯度永远到不了
θ_w（align→transition→encoder→posterior）。

**与十月 BPTT1 的语义差异（−1.95 只作先验、不作同位对照的原因）**：
① 覆盖范围——十月折叠帧 backbone 在图内（det 梯度直达历史帧
backbone），本臂历史帧 backbone 无图（feat 逐帧 detach，fw 家族纪律
+ 两帧 backbone 图实测第一迭代 OOM），梯度深度只存在于状态链，"det
洪水"被物理限制在 θ_w；② 历史帧损失——十月为图内 recon/KL，本臂为
fw 写分支存在性边（fw spine BPTT0 既有契约，非本臂变量）；③ 深度——
十月 k=1（burn_in=1），本臂 k=2 全历史。**干净单变量只相对 fwnats01
对照成立**（唯一变量 = 状态链梯度深度 0→2）。

## 2. 工程事实（2026-12-11 实现，本臂前置）

- 写路径新增活图分支：`detach_state=False` 时跳过
  `_FutureStateCheckpoint`（其 backward 对输入返回 None，不能承载时序
  链），直调 `_future_state_path`，状态不 detach 向下传；
- R4Det 折叠循环（`range(burn_in, N-1)`）现在按源帧索引消费写目标；
  bptt=2 时 burn_in=0，burn-in 循环为空，两条边（E2/E1）全部走活图；
- 硬门 `future_write requires rssm_bptt_steps=0` 改为能力旗标
  （`accepts_future_write_bptt`），其它 fusion 行为不变；
- burn-in 路径（detach_state=True）逐字节不动；n3v4 BN 闭包在活图分支
  同样成立（单测 4/4：图存续 / k=2 深度 / burn-in 回归 / 状态中性）。

## 3. 判定门（冻结）

| 门 | 判据 |
|---|---|
| **M1（机制主门）** | 状态时序 AUC（D1 探针同款，逐 epoch 采样）相对 fwnats01 对照**不倒退**且出现上升轨迹——检测压力接进时序通路的直接读数；det 冲刷（AUC 掉崖）= 机制证伪信号 |
| **M2（写梯度份额账本）** | guard 账本 \|g_w\|/\|g_det\| 重测定：det 梯度进 θ_w 后 share 语义改变，若实测 share 系统性 > 旧带（1/13–1/17），记录新带作为后续臂的 det_band 重标定输入（本臂不中途改 τ） |
| AP 无害线 | vs **fwnats01 matched 曲线**（ep1-6 同卡）与 **dkpdet 45.0699**（18e Peak-3 口径）：Peak-3 **−1.0 以内** |
| 速度门（发射前） | 50-iter 真训练冒烟 ≤ 3.2 s/iter（bs2），超门不发射 |
| 毒性哨兵 | std 双饱和（§218 配方中毒信号，出现即判负）；loss NaN/瞬态爆炸 |

**判读纪律**：十月 −1.95 是先验不是门——若 M1 上升且 AP 不劣于对照，
即使 Peak-3 无增益也判"机制成立、读出端是下一瓶颈"（z 读出手术的
立项条件达成）；若 M1 死（AUC 不动）→ 检测压力也拉不起时序内容，
fw 线整体转入"有内容没消费"与"根本没内容"的判别实验。

## 4. guard 姿态（单变量纪律）
guard 保持 ON、τ/share_max 继承（0.4）——中途改 τ = bundle。guard 的
测量机制（detached mini-pass）在活图制度下更安全（无单次穿越墙）。
账本重标定是**读数任务**（M2），不是本臂变量。

## 4.5 地板扼流风险与判别签名（2026-12-11 补，用户质询"0.1 是否设太低"）

**风险实质**：floor 0.1 下 KL 梯度在 0.1-1.0 nat/cell 区间是**活的**
（fwv2abd2@floor 1.0 的 kl_raw 平衡点 0.38 正落在此区间——fwnats01 里
0.38→0.03 的塌缩机制）。BPTT 若把检测压力推进状态链，信息涨过
0.1 nat/cell 即顶到 KL 逆风：**floor 0.1 可能扼住本臂要测的机制本身**。
（floor 1.0 下 1.0 nat/cell 以下免税，0.38 平衡点不受干预。）

**为什么不改**（发射时决策，留档）：① 干净对照只在 0.1 组合下成立
（fwnats01 同卡同协议）；② 换 1.0 无同卡 bptt0 对照（fwv2abd2 =
24e/GPU5 混杂）；③ 逆风上升的结论更强。

**判别签名（M1 读数分支预案，ep6/ep12 探针 + kl_raw 驻留形态）**：

| 读数组合 | 判读 |
|---|---|
| AUC 上升（任意幅度） | 机制成立，且为逆风上升——结论更强，floor 0.1 反成有利证据 |
| AUC 平/死 **且** kl_raw 驻留 0.1-0.3（被 det 推起、被 KL 压回的驻留形态，非贴地 0.03） | **地板扼流实锤** → 下一臂 = bptt2 + floor 1.0（对 fwbptt2 单变量） |
| AUC 平/死 **且** kl_raw 贴地 ≤0.05 | 深度本身未产生压力（det 梯度没到 θ_w 或量不足以顶开 KL）——回写梯度份额账本查断裂点 |

**Ladder 方案**：fwnats01(bptt0/0.1) → fwbptt2(bptt2/0.1) →（若扼流实锤）
fwbptt2@1.0(bptt2/1.0，对 fwbptt2 单变量 floor 0.1→1.0)——每步单变量，
同卡接力。用户裁决（2026-12-11）：先跑等出数，按签名分支，不预判。

## 5. 已知风险

- 显存：k=2 活图 = 两历史帧图 + 当前帧图共存到 backward（十月 BPTT1
  同量级先例在，fw 写头增量小）；冒烟实测为准，OOM 即不发射；
- 速度：活图不 checkpoint（换显存不换算力），k=2 三帧串行，预计
  ~2.9-3.2 s/iter（当前 BPTT0 2.21 s/iter × ~1.35）；
- 采样 RNG：活图分支无 checkpoint RNG 快照（无 recompute，不需要），
  --deterministic 语义不变；
- KL 仍功能死（floor 0.1 与 1.0 等效，fwnats01 已证）——本臂不指望
  KL 通道，E2/E1 写边是 θ_w 的另一路梯度源。

## 6. 发射链（今晚，ep6 出数后）

1. fwnats01 ep6 val 落盘 → `systemctl --user stop` + TERM 收尾 →
   nvidia-smi 核验 GPU7 显存回落（ghost context 教训）；
2. 主仓 commit 定稿 → `cp -a` 纯拷贝快照
   `/data/lurui/source/r4det_fwbptt2_20261211/`（无 git，规则 11）；
3. 保护性 unit（systemd-run --user，GPU7 UUID 带 GPU- 前缀，
   `--deterministic --seed 0`，OMP/TMPDIR 固化，Restart=on-failure +
   StartLimit，fw 家族走 nondist）；
4. 验收五件套：ActiveState/MainPID、cgroup 在 app.slice、receipt
   running、物理 UUID 正确、日志首个有限迭代。

## 7. fwnats01 处置

ep1-6 冻结为 BPTT 臂 matched control（同卡同协议，写进记录）；
ep6 后掐停，其 18e/fw-spine 参照角色由 ep1-6 数据承担（18e 全程
参照缺失的缺口留待 fwv2abd2 24e 判读折算）。

---

## §L 发射与验收记录（2026-12-11，14:12 UTC+8）

### L.1 发射事实

- **代码定格**：主仓 commit `b55a336`（实现+配置+预注册）+ `70e95d4`（语义
  差异澄清）；快照 = `/data/lurui/source/r4det_fwbptt2_20261211`（纯拷贝
  无 git，规则 11）；含 D2 空 batch 守卫（46370a4，fwnats01 快照曾因缺它
  生产崩溃——本快照切自修复后 HEAD，无此风险）；
- **unit**：transient `fwbptt2-gpu7`（systemd-run --user，nondist fw 家族
  协议）；属性：WorkingDirectory=快照、CVD=GPU-a29849fe-add2-351c-878e-
  b6b103bb091e（GPU7，UUID 带前缀）、TMPDIR=/data/lurui/tmp、OMP=8、
  Restart=on-failure / RestartSec=30s / StartLimit 600s×3；
- **训练命令**：run_arm_systemd_nondist.sh + bptt2 配置 + work_dir
  fwbptt2_18e_seed0_gpu7_20261211 + --deterministic --seed 0；
- work_dir 全新断言、GPU 显存预断言（<2000MiB 才放行）、配置链断言
  （bptt=2/free_nats 0.1/guard/D2/课程 hook/load_from 存在）全过——
  发射链一处断言修复（guard/D2/hook 在祖父级配置，_base_ 解析多一层）。

### L.2 验收五件套（发射时点全过）

| # | 项 | 实测 |
|---|---|---|
| 1 | ActiveState/SubState | active / running |
| 2 | MainPID cgroup | 1120901，`user@1001.service/app.slice/fwbptt2-gpu7.service`（非 Agent cgroup） |
| 3 | 物理 GPU | GPU-a29849fe…（GPU7）UUID 正确，显存 23.3GB / 利用率 100% |
| 4 | receipt/config 回显 | rssm_bptt_steps=2、max_epochs=18、Start running 落盘 |
| 5 | 首个有限训练迭代 | **Epoch [1][50/5706]，time 2.503 s/iter，memory 21354 MB，loss 有限**（14:16 UTC，与冒烟读数吻合） |

### L.3 发射前置门（全部通过）

- **速度门**：50-iter 真训练冒烟（GPU0，workspace 树）= iter50 2.496 /
  iter100 **2.313 s/iter**（门 ≤3.2；BPTT0 基线 2.21，开销 +5-13%）；显存
  21354→21372 MB 稳定（低于 fwnats01 的 22244，折叠帧 backbone 退图后反而
  省）；写损失正常产出（loss_rssm_future_write 0.0103 / valid_edges 0.84）；
- **正确性**：单测 4/4（图存续 / 边 0 权重 0 下帧 0 参数仅经状态链得梯度
  = k=2 深度证明 / burn-in 契约回归 / n3v4 BN 状态中性）；fw 回归 57 过
  （2 失败为 HEAD 预存旧账）；
- **首次尝试教训**：无 checkpoint 的直通活图版第一迭代 OOM（22.43/23.52
  GiB，deform align 处）→ 定稿 = 折叠帧 no_grad（backbone 退图）+ fusion
  段 checkpoint（重算叶子条件性 requires_grad，backward 回传 h/z 输入
  梯度）——逐帧 checkpoint 即路线图预案。

### L.4 读数计划（对应 §3 判定门）

- M1：状态时序 AUC 探针 ep6/ep12 采样（D1 探针同款），对照 = fwnats01
  ep1-6 冻结曲线（同卡同协议 matched）；
- M2：guard 账本（stat 通道）全程记录，判读时重测定 det_band；
- AP：18e 全程 Peak-3，无害线 vs dkpdet 45.0699 −1.0；逐类拆解读数
  （存在性 vs 几何的指向问题）；
- ETA ~2.6 天（≈12-14 晨）。
