# 主干（TRUNK）确立臂预注册：LACA+SGCB+DKP+fw（2026-12-09，发射前冻结）

## 1. 目的（用户定义的主干）

落地制度的**主干确立臂**：四个已各自验证的组件首次同框——
LACA（观测侧）+ SGCB decoded-kp 读出头 + DKP 解码 + fw v1 存在性写入。
此后一切新组件都在这个 config 上叠加（落地制度 §trunk 规则）。

## 1.5 BN 闭合随主干生效（2026-12-09 用户裁决）

- 用户裁决：v1 的 BN 泄漏**随主干一并修复**（合并判据首次应用：机制证据
  = 穷尽审计零漂移；无害证据 = n3v4 +0.63 且压平签名消失）；
- 已外科移植 8d00793 的 stateful 快照/恢复进主干快照
  `r4det_laca_sgcb_20261105`（仅 +3 helper + wrapper 重命名，签名与本快照
  逐字对齐，syntax/import 双验证过）；发射前用穷尽审计探针在本 config
  上复验零漂移（fw v1 单边路径）；
- 归因 caveat：双锚（dkpdet/fwv1）均带泄漏，主干比锚多一个闭合变量——
  闭合效应已有独立测量（n3v3→n3v4 +0.63）；如需本基座单独定价，后续补
  fwv1+闭合 resume 臂。

## 2. 唯一变量与组成

- **相对 dkpdet 锚（45.0699，同配方同卡 GPU7）唯一变量 = + fw v1 包**
  （`future_write=dict(...)` 与 fwv1 逐键一致，head_hidden 128 / w 0.1 /
  match 2.0 / ctx 1）；
- **相对 fwv1（46.6240，同基座同卡 GPU5）唯一变量 = sgcb.keypoints
  center→decoded（= dkp）**；
- 代码 = 快照 `r4det_laca_sgcb_20261105`（fwv1 与 dkpdet 各自跑过的同一
  棵树，两套实现都各自验证过，组合风险仅 config 级合并 + 包交互）；
- 18e / seed0 / deterministic / 单卡（nproc=1）/ interval=1 / bs2×GA6，
  全部继承 dkpdet 锚协议。

## 3. 判定门（发射前冻结）

- 主判据 Peak-3，双锚对照：≥ dkpdet+0.5（45.57）→ fw 在 dkp 主干上
  迁移成立，主干起步 ~45.6+；≥ fwv1−0.5（46.12）→ dkp 不拖累 fw；
  **双达标（≥46.12）→ 主干确立，之后一切组件在它上面叠**；
- 逐类必看：fw 的 VRU 驱动（Ped/Cyc）在 dkp 解码下是否保留；
- 机制在线门：write loss 有限不塌缩 + 逐边供给计数（fwv1 同款）；
- 中期 ep6–8 AUC 门沿用 fwv1 口径（≥0.70）。

## 4. 失败预案

- fw×dkp 交互损伤（低于 45.57）：逐类拆解定位（decode 改动对 fw 塑形
  的消费干扰？），回到组件级配对；
- 任何 crash：Resume lineage 记录，不得静默重跑。

## 5. 发射

- GPU6（取证探针收尾后即发）：transient unit `trunk-fwpkg-gpu6`，
  work_dir `trunk_laca_sgcb_dkp_fw_18e_seed0_20261209`，
  `--deterministic --seed 0`；config
  `TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw.py`
  （已 mmcv 解析验证：future_write ✓ / sgcb decoded ✓ / LACA ✓ / 18e ✓）。
- h2 终态（今晚）若供给包胜出，其组件按合并判据（机制证据+配对不伤害）
  叠加进主干，作为下一个循环。

## 6. 发射修正（2026-12-09，实际执行版，覆盖 §2/§5 的三处）

1. **fw 包改 n3v3/n3v4 包（用户裁决"要 n3 不要 fwv1/要带 BN 修复的最新版"）**：
   fwv1 五键不变，追加 `neg_filter=True, boundary_margin=3.0`（n3 线
   负例过滤 + BEV 边界裕量）；
2. **代码树改 `r4det_n3v4_20261206`（= 主仓 8d00793 拷贝）**：原生 BN 闭合
   （先于本 prereg 的外科移植版，更正统）+ 原生 neg_filter/boundary_margin
   支持；`decodedkp_18e.py` 基座 config 与老树逐字节相同（diff 验过）。
   否决了向 11-05 老树嵌合移植（future_write.py diff 398 行 + R4Det.py
   目标构建管道，chimera 风险高）；
3. **启动器改 non-distributed**：fw 写路径 reentrant checkpoint
   （`_FutureStateCheckpoint.backward` 二次 backward）与 DDP 结构性冲突
   （"marked ready only once"），首尝（05:09 UTC，照抄 dkpdet12e DDP 命令行）
   3 连崩，证据保全 `work_dirs/trunk_fwpkg_ddp_crash3x_20261209`；fw 家族
   协议本就是 nondist（n3v3 prereg §2 / §266）。单进程 nondist vs 单进程
   DDP 的梯度数值等价，但口径差异如实记录。
- 实际 config：`..._laca_sgcb_decodedkp_fw_n3pkg.py`（n3v4 树，mmcv 解析
  验证 + GPU6 4 分钟前台 smoke：iter50/5706、loss 5.07、write 0.0118、
  显存 21449 MB、`neg_filtered 0.20>0` 生效、无 traceback）；
- 实际 work_dir：`trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209`；
  05:39 fwv1 包误发 12 分钟日志保全于
  `work_dirs/trunk_fwpkg_fwv1pkg_aborted_20261209`；
- 判定门 §3 不变（双锚 + Peak-3 + 逐类），新增树漂移 caveat：双锚
  （dkpdet/fwv1）跑 11-05 树，本臂跑 8d00793 树，跨树比较作混杂参照标注。
