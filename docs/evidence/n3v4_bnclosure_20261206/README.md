# n3v4 BN 轮换闭合 证据目录（2026-12-06，全程 GPU6 UUID 31dee648）

- audit_n3v3_ep18_smoke.json / audit_n3v3_ep18.json
  第一步穷尽状态审计（n3v3 快照代码 + ep18 ckpt，修复前）：smoke 1 批 / 全量 12 批 24 写调用。
  判定：W1（_forward_future_write entry->exit 窗口）12 buffer 泄漏 = encoder.0/1.bn + decoder.0/1.bn
  各 running_mean/running_var/num_batches_tracked，24/24 窗口非零漂移（含 write loss=0 的单类边批）；
  W2（loss.backward 重计算窗口）0 漂移（G4 swap 机制 backward 相位干净）。
- n3v3_launch_smoke_model_control.json：官方 n3v3 发射 smoke 在同环境复跑（对照，ALL GATES PASSED）。
- audit_n3v3_ep18_fixed_reaudit.json：修复后复审（ep18，12 批 24 窗口）：W1=0、W2=0，内容/版本/对象三重零漂移。
- n3v4_ep8_fixed_exhaustive_g4.json：穷尽 G4（ep8 ckpt + 修复代码，12 批 24 窗口，全模型 540 census buffer）：W1=0、W2=0。
- audit_h2_skeleton.json：h2 快照代码（a349627 拷贝，无修复）同型审计（随机初始化，h2 尚无已落盘 ckpt）：
  同泄漏，同 12 buffer 清单，12/12 窗口 W1 非零、W2 干净。
- n3v4_parity_ckpt_protocol.json：CPU parity（修复代码 vs n3v3 快照代码，同 config 同 seed，
  1329 shared 张量逐键 sha256 全等、零键差）+ ep8 ckpt 载入（missing=0/unexpected=0/shape_mismatch=0）
  + 协议审计（n3v4=n3v3 配置逐字节一致，唯一变量=代码）。
- n3v4_smoke_ep8_fixed.json + console log：官方 fw smoke G1-G8 全过（ep8 ckpt + 修复代码）。
- n3v4_unit_tests_console.log：新增单测 5 项（swap/restore 全字段+版本+对象同一性契约）。
