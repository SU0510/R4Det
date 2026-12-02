# fw_v1 GPU autopsy + n3 package 机器摘要（watcher 自动生成 2026-12-02T19:04:36+0000）

## 步骤状态（name:exit_code）

` wait:0 settle:0 smoke:0 p1_capture:1 p1_p2_analyze:1 p3_train_v1_ep2:1 p3_train_v1_ep4:1 p3_train_v1_ep6:1 p3_train_v1_ep8:1 p3_train_v1_ep10:1 p3_train_v1_ep12:1 p3_train_v1_ep14:1 p3_train_v1_ep16:1 p3_train_v1_ep18:1 p3_train_base_ep12:1 p3_train_base_ep18:1 p3_analyze:1 p1ext_analyze:1 p4_analyze:1 p5_v1_ep18:6 p5_base_ep18:6 n3_smoke:0 p1n3_capture:1 p1n3_p2n3_analyze:1 p3n3_analyze:1 p4n3_analyze:1 p5n3:6`

## v1 终态结算（pts_bbox/KITTI/Overall_3D_moderate）

- Peak-3 Mean = **46.624**（epochs [16, 15, 14]）
- Best Val = **46.9088**（epoch 15）
- ep12-16 稳定性体检：mean 46.058 / median 46.4701（epochs [12, 13, 14, 15, 16]）

## n3 包（跨卡诊断：n3/对照训练在 GPU6，捕获在 GPU5）

## 大文件落盘位置

- captures: `/data/lurui/work_dirs/fw_v1_autopsy_20261202/`（p1/p3*.pt、n3/ 子目录、p5_audit_*）
- 本目录仅存 readings JSON、日志与 summary
