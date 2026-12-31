# DKP-det-12e 短线臂预注册（2026-12-09，发射前冻结；用户指令立项）

## 1. 假设与目的

DKP-det 锚（18e，Peak-3 45.0699，best ep15，GPU7）的峰值落在 ep12–16；
若 12e + lr 补偿（2e-4→3e-4）能达到同量级 AP，则后续同类锚/基线臂可用
12e（~2.5 天）替代 18e（~3.5 天），节省 ~30% 卡时。

## 2. 唯一变量（相对 DKP-det 锚）

- **代码逐位一致**：复用原快照 `/data/lurui/source/r4det_laca_sgcb_20261105/`
  （DKP-det 锚即从此快照跑，含 BN 泄漏时代码——与锚保持 parity 是本臂目的）；
- 仅三处 diff：`optimizer.lr 0.0002→0.0003`、`runner.max_epochs 18→12`
  （+顶层同名变量镜像）；cosine `min_lr_ratio` 不变（随 horizon 自适应）；
- 协议继承：单卡 distributed（nproc=1，`train_vod_runtime.py`，与锚
  unit 同形）、bs2×GA6、interval=1、`--deterministic --seed 0`、无
  load_from 覆盖（官方预训练初始化，与锚一致）。

## 3. 判定门（发射前冻结）

- 主判据 Peak-3 `pts_bbox/KITTI/Overall_3D_moderate`，对照锚 45.0699；
- **达标线：Peak-3 ≥ 45.07 − 1.4（同卡同配置重跑散布）= 43.67 且
  ≥ 锚 −1.4**，即"12e 与 18e 在散布带内不可分"→ 短线制式可用；
- 若 Peak-3 < 43.7：12e 明显欠拟合，短线制式否决，后续维持 18e；
- 参考读数：锚 ep12 = 45.8856（§293 勘误记录）——本臂 ep12 终值与锚
  ep12 直接对照（同 horizon 点位）；
- 曲线/逐类/窗口按标准三口径报告。

## 4. 发射与验收

- 保护性 transient unit `dkpdet12e-gpu7`（GPU7 UUID 锁卡、TMPDIR=/tmp
  与锚一致、Restart=on-failure/30s、StartLimit 600s×3）；
- work_dir `/data/lurui/work_dirs/dkpdet12e_lr3e4_gpu7_seed0_20261209/`（全新）；
- `--deterministic --seed 0`；发射后四项验收 + 首迭代确认。
