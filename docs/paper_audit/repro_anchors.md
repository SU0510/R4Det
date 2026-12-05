# 实验代码定版锚点（repro anchors，2026-11-19）

> 目的：把散落在快照树中的实验真实代码定版为 git commit，关闭 `missing_evidence.md` 的 M4/R8 复现性缺口。
> 方式：临时 index + `commit-tree`（不动任何现有 index/分支/工作文件，不影响在跑训练）。

## 拓扑事实（修复时发现，影响后续所有操作）

1. `/data/lurui/source/` 下的快照树多数是**主仓库 linked worktree 的 cp -a 拷贝**：其 `.git` 是 gitfile，指向
   `/home/lurui/workspace/R4Det/.git/worktrees/<name>`。**禁止在快照树内直接跑 `git add/commit`**——会与
   对应 /home worktree 共享 index/HEAD（例：`r4det_laca_sgcb_20261105` 与 `/home/lurui/source/r4det_officialized_bundle_20261104`
   共享同一管理目录、同一分支 `codex/cbm-20261109`）。
2. `r4det_e271dbe_writeback_20261113` **没有 `.git`**（纯目录拷贝），只能在主仓库侧用
   `GIT_WORK_TREE` + 临时 index 定版。
3. 训练记录 §209 所记快照 commit `2a90473` 与实测不符：实际 HEAD = `7e2aeec`（分支 `codex/cbm-20261109`），
   且快照含 **30 条未提交改动**（SGCB 实现本身从未进过 git）。单引用历史 commit 不足以复现实验，
   必须引用下表 tag。

## 锚点表

| 实验族 | tag | commit | tree | parent | 覆盖内容 |
|---|---|---|---|---|---|
| official_parity 主线 + LACA/SGCB 2×2 矩阵（§208 基线；§223/224/225 在跑四臂；§212-ws/§207 等全部 official_parity 族） | `paper-mainline/laca-sgcb-20261119` | `4d4bb66` | `45c0074` | `7e2aeec` | 52 文件（+1790/−2906）：`me_rssm/sgcb/` 包、`me_rssm/audit_hook.py`、`laca_sgcb` configs、`tests/test_sgcb_head.py` 等——即"SGCB 实现未提交"的那批工作区代码 |
| writeback/EID 线（writeback_concat run、EID 臂；`MotionAlignedWritebackConcatRSSMFusion`） | `paper-mainline/writeback-eid-20261119` | `ac59a2d` | `15d74e2` | `e271dbe` | 32 文件（+1068/−1907），含 `rssm_fusion.py` writeback 类（+79 行）——与 research_factbook §6-2 的定位一致 |

两 tag 指向的 commit 已在主仓库对象库中（workspace 任意 checkout 可直接引用），不依赖 `/data` 目录存活。

## 大产物排除与哈希锚定

- `diagnostics_20261108/`（474 MB，285 文件，§209-探针/§211/§212-ws 诊断产物）**未进 git**（results.pkl 可由
  checkpoint+日志重导出）。锚定：
  `tar -C /data/lurui/source/r4det_laca_sgcb_20261105 -cf - diagnostics_20261108 | sha256sum`
  = `c933c2736cc84fcb962e8bcfc16e4df8b0b6440fec690be997642cd9a056fa75`
- `build/`、`mmdet3d` 内编译产物（.so/__pycache__）按 .gitignore 排除，可由源码重建。

## 复现操作（论文 release 侧）

```bash
git checkout paper-mainline/laca-sgcb-20261119   # official_parity/LACA/SGCB 全族
git checkout paper-mainline/writeback-eid-20261119  # writeback/EID 线
```

## 剩余步骤（待在跑实验收口后，需占卡）

- [ ] `git worktree add ../r4det-paper-mainline paper-mainline/laca-sgcb-20261119`，用 runtime 入口
      （`--detect-anomaly off`）跑 `official_parity_N3_18e...laca_sgcb` config 1-iter 冒烟，
      确认 `kl_hook`/`sgcb`/`nan_guard` import 链全通 → M4/R8 正式关闭。
- [ ] §209 的快照 commit 笔误勘误回写训练记录（2a90473 → 7e2aeec + 本 tag）。
