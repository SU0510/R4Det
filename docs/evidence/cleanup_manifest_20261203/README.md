# 清理 manifest（2026-12-03，用户授权 A+B 类）

- 规范依据：AGENTS.md 清理规则（只删 `*.pth/*.ckpt`、先写 manifest；日志/曲线/receipts/evidence 一律保留）。
- 磁盘清理前：`/data` 509G/580G（93%），`work_dirs` 151G。
- 明细：`deleted_files.tsv`（size|mtime|path，19 个文件，18.9 GB）。
- 授权范围：用户本会话选定 **A 退役线权重 + B 完结臂中段 epoch**；C（v1 中段 epoch）与 D（tmp 中间物）未授权，未动。

## 删除理由

| 臂 | 删除内容 | 理由 |
|---|---|---|
| basq_v1_18e_20261128 | epoch_2..18 全部 9 个 | BASQ 线判负退役（ep2 veto，§252），用户授权"全部" |
| scqr_e_v1_18e_fix_20261127 | epoch_12 | §252.6 判负，提前停训让位 fw 发射门 |
| sgcbq_seed0_gpu7_18e_20261125 | epoch_14 | 线退役 |
| sgcb_laca_existence_curhz_detachcls_18e_gpu5_20261124 | epoch_14 | existence 线完结；保留 epoch_16 端点 |
| dkp18e_seed0_20261122 | epoch_14/16/17 | 被 GPU7 dkpdet 18e 臂取代；保留 epoch_18 |
| gpu1base_seed0_20261116 | epoch_16_freshopt、epoch_16_withopt_bak | det=False 掉队例外（§255.1）；保留 epoch_16 |
| run10 seed_1/seed_2 | epoch_14 | 24e 旧代仅作噪声参照（§242.5）；保留各 seed epoch_24 端点、epoch_avg SWA |

## 显式保留（防误删锚点）

- **seed_0/epoch_16.pth**：run10 seed0 Peak-3 39.1710（ep16/14/13）的唯一在盘锚点。
- future_write_v1 全部 epoch（用户未授权 C 类）；sgcbv1_repro ep12/18（对照 45.7505）；gpu6base_det（n3 对照）。
- 三个在跑训练 work_dirs（v2ac / n3-wbtree / dkpdet）零触碰。
- dpx_feature_cache_20261201（4.7G）：被 box_query experiment JSON 引用，未动。

## 执行记录

- 2026-12-03 执行：19 个文件按 manifest 全部删除成功；`/data` 509G→491G（可用 43G→60G）。
- 复核：basq 仅剩 `latest.pth`（12B 悬空 symlink，非权重，保留不碍事）；dkp18e epoch_18、run10 seed_0/epoch_16 锚点均在。
- 活动训练复核：v2ac-18e（GPU5）/ n3-wbtree（GPU6）/ dkpdet（GPU7）三 unit 全程未触碰。
