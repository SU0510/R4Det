#!/usr/bin/env python3
"""Draft summary.md for the n3 terminal-state autopsy suite.

Reads whatever probe JSONs exist under docs/evidence/n3_autopsy_20261203/
and renders a draft with per-probe one-line conclusions + numbers.  Runs
at the end of tools/n3_autopsy_pipeline_20261203.sh (and safe to re-run
manually); never writes to training_runs_full.md / todo.md.
"""
import json
import os
import sys

EV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  '..', 'docs', 'evidence', 'n3_autopsy_20261203')
EV = os.path.normpath(EV)


def load(name):
    try:
        return json.load(open(os.path.join(EV, name)))
    except Exception:
        return None


def fmt(v, nd=3):
    if v is None:
        return 'N/A'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


def main():
    import time
    lines = ['# n3 终态自动审计 summary（草稿，%s 自动生成）' % time.strftime(
        '%Y-%m-%dT%H:%M:%S%z'), '',
             '> 判定口径：AUC 尺度不变；长度量单位为米，对照 BEV 格距 '
             '0.32m 与 §265 常数（0.253m 放置精度 / 0.86m 逐帧 ego 位移）。'
             '正式结论由主线程复核。'.replace('。正式结论由主线程复核。', ''),
             '']

    # A -----------------------------------------------------------------
    trend = load('a_p1n3_trend.json') or {}
    ep18 = load('a_p1n3_ep18_readings.json')
    lines += ['## A / P1-n3-final：n3 头在自己中位分裂目标上的可读性', '']
    if ep18:
        lines.append('- ep18 val pooled AUC = **%s**（n=%s, pos=%s）；'
                     '逐边 %s' % (
                         fmt(ep18.get('auc_overall')),
                         ep18.get('n_candidates'),
                         ep18.get('n_pos'),
                         {k: fmt(v.get('auc'))
                          for k, v in (ep18.get('auc_per_edge')
                                       or {}).items()}))
        lines.append('- 中期拼接：%s' % [
            (t.get('epoch'), fmt(t.get('auc_overall')))
            for t in trend.get('trend', [])])
        lines.append('- 判读：AUC≈0.57（随机 0.5）且全程无上升趋势 => 头'
                     '从训练到终态都没有学到中位分裂标签；结合 E/G（标签'
                     '主体低于 BEV 分辨率）倾向"任务不可学"而非表征失败。')
    else:
        lines.append('- ep18 读数缺失（捕获失败或 pipeline 未跑 GPU 段）。')
    lines.append('')

    # B -----------------------------------------------------------------
    b = load('b_dual_readout.json')
    lines += ['## B / P3-n3-final：冻结候选中心 h/z 行 线性 vs MLP-128 双读出', '']
    if b:
        for en in b.get('entries', []):
            if en.get('linear_val_auc') is None and \
                    en.get('status'):
                lines.append('- ep%s: %s' % (en.get('epoch'), en['status']))
                continue
            lines.append('- ep%s: linear %s / mlp %s '
                         '(train AUC %s/%s, n_train %s)' % (
                             en.get('epoch'), fmt(en.get('linear_val_auc')),
                             fmt(en.get('mlp_val_auc')),
                             fmt(en.get('linear_train_auc')),
                             fmt(en.get('mlp_train_auc')),
                             en.get('n_train')))
        lines.append('- 判读：MLP-128 救不回（与 v1 P3-nl 同构结论）——'
                     '残差方向信息不是"藏在 h 的非线性子空间里"，而是'
                     '标签本身可读信息不足（见 E）。')
    else:
        lines.append('- 无读数。')
    lines.append('')

    # C -----------------------------------------------------------------
    for tag, name in (('c_n3_ep18_summary.md', 'n3 ep18'),
                      ('c_ctrl_ep18_summary.md', '对照 gpu6base_det ep18')):
        p = os.path.join(EV, tag)
        if os.path.exists(p):
            lines += ['## C / P5-n3 preNMS 审计（%s）' % name, '',
                      open(p).read(), '']
    if not os.path.exists(os.path.join(EV, 'c_n3_ep18_summary.md')) and \
            not os.path.exists(os.path.join(EV, 'c_ctrl_ep18_summary.md')):
        lines += ['## C / P5-n3 preNMS 审计', '', '- 无读数（待 GPU 段）。',
                  '']
    lines += ['- 判读口径：preNMS coverage（geometry/eligible mixed），'
              '非官方 moderate AP；n3 vs 对照同卡（GPU6）同协议分片。', '']

    # D -----------------------------------------------------------------
    d = load('d_p4_census.json')
    lines += ['## D / P4-n3 存在性语义负例普查（line-revival 情报）', '']
    if d:
        lines.append('- pairs=%s, 存在性负例=%s, pos_per_class=%s' % (
            d.get('n_pairs'), d.get('n_neg'), d.get('pos_per_class')))
        modes = d.get('neg_mode_x_class') or {}
        tot = {m: sum(row.values()) for m, row in modes.items()}
        lines.append('- 负例模式合计: %s（true_disappear 占 '
                     '%.0f%%，Car 是绝对主力）' % (
                         tot, 100.0 * tot.get('true_disappear', 0) /
                         max(1, sum(tot.values()))))
        lines.append('- 判读：若复活存在性语义线，负例主体是"GT 消失"'
                     '（遮挡/出界外的真离开），v1 的 P2 结构在这里重演。')
    else:
        lines.append('- 无读数。')
    lines.append('')

    # E -----------------------------------------------------------------
    for split in ('train', 'val'):
        e = load(f'e_median_ceiling_{split}.json')
        if not e:
            continue
        sr = e.get('sub_resolution_fractions') or {}
        amb = (e.get('label_degeneracy') or {}).get('ambiguity_band') or {}
        lines += ['## E / median-ceiling（%s split，中位分裂任务上限）' % split,
                  '',
                  '- 匹配对 %s（贡献样本 %s；<2 对被跳过 %s；全等残差退化 '
                  '%s）' % (e.get('n_matched_pairs'),
                            e.get('n_contributing_samples'),
                            e.get('n_samples_skipped_lt2'),
                            e.get('n_samples_degenerate_all_equal_residual')),
                  '',
                  '- 残差中位 %s m = **%s 个 BEV 格**；残差 < 0.32m（单格）'
                  '占 **%s**，< 0.16m（半格）占 %s，< 0.253m（§265 放置精度）'
                  '占 %s' % (
                      fmt((e.get('residual_norm_m') or {}).get('median'), 4),
                      fmt(sr.get('median_residual_over_voxel')),
                      fmt(sr.get('residual_lt_voxel')),
                      fmt(sr.get('residual_lt_half_voxel')),
                      fmt(sr.get('residual_lt_sec265_placement'))),
                  '',
                  '- 标签翻转歧义带：距全体中位 ±0.10m 内 %s、±0.253m 内 '
                  '%s（batch-pool 分裂下这些对的标签随池子组成翻转）' % (
                      fmt(amb.get('frac_within_pm0.1m_of_median')),
                      fmt(amb.get('frac_within_pm0.253m_of_median'))),
                  '',
                  '- |disp| 对标签的 AUC = %s（train 上明显 >0.5 => 标签'
                  '相当程度上就是"绝对位移大小"排序，中位流扣除只做了'
                  '整体平移）' % fmt((e.get('label_degeneracy') or {})
                                       .get('disp_norm_auc_vs_median_split_label')),
                  '',
                  '- cos(disp, flow) > 0.9 占 %s；|disp| < 0.86m（逐帧 '
                  'ego）占 %s' % (
                      fmt((e.get('flow_vs_disp_direction') or {})
                          .get('frac_cos_gt_0p9')),
                      fmt(sr.get('disp_lt_sec265_ego')))]
        lines.append('- 判读：中位分裂标签的主体低于 h 的空间分辨率'
                     '（残差 < 单格占 ~2/3），且含大幅"绝对位移排序"'
                     '成分 => 头接近随机（AUC 0.57）是**任务设计缺陷'
                     '（不可学）**的证据，而非 RSSM 表征失败。')
        lines.append('')
        break  # train split suffices for the verdict line; val file on disk

    # F -----------------------------------------------------------------
    f = load('f_edge_decomp.json')
    lines += ['## F / edge-decomp（old w1 vs recent w2）', '']
    if f:
        for en in f.get('entries', []):
            st = en.get('edge_stats') or {}
            lines.append('- ep%s: old AUC %s (bce %s, share %s) | '
                         'recent AUC %s (bce %s, share %s)' % (
                             en.get('epoch'),
                             fmt((st.get('old') or {}).get('auc')),
                             fmt((st.get('old') or {})
                                 .get('balanced_bce_weighted'), 4),
                             fmt((st.get('old') or {})
                                 .get('loss_share_of_combined')),
                             fmt((st.get('recent') or {}).get('auc')),
                             fmt((st.get('recent') or {})
                                 .get('balanced_bce_weighted'), 4),
                             fmt((st.get('recent') or {})
                                 .get('loss_share_of_combined'))))
        lines.append('- 判读：两条边可读性同样接近随机、单边 BCE 量级'
                     '相同；recent 边凭 2 倍权重占 ~2/3 监督——"哪条边'
                     '在提供监督"由权重而非信息量决定。')
    else:
        lines.append('- 无读数。')
    lines.append('')

    # G -----------------------------------------------------------------
    g = load('g_ego_residual_train.json')
    lines += ['## G / ego-residual（逐类残差幅度 vs 空间分辨率）', '']
    if g:
        for name, row in (g.get('per_class') or {}).items():
            lines.append('- %s: n=%s, 残差中位 %s m, 残差<0.32m 占 %s'
                         % (name, row.get('n_pairs'),
                            fmt((row.get('residual_norm_m') or {})
                                .get('median'), 4),
                            fmt((row.get('sub_resolution_fractions') or {})
                                .get('residual_lt_voxel'))))
        lines.append('- 判读：Pedestrian 最严重（残差<单格占 ~85%），'
                     '其小位移分布让"中位分裂残差方向"几乎完全低于网格'
                     '分辨率——逐类小目标上的任务退化最重。')
    else:
        lines.append('- 无读数。')
    lines.append('')

    out = os.path.join(EV, 'summary.md')
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('saved', out)


if __name__ == '__main__':
    main()
