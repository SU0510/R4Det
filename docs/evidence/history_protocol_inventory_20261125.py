#!/usr/bin/env python3
import ast
import glob
import hashlib
import json
import os
import re
import statistics
from collections import defaultdict

ROOT = '/data/lurui/work_dirs'
OUT = '/tmp/r4det_history_inventory.json'
MD = '/tmp/r4det_history_inventory.md'


def parse_scalar(text, key, default=None):
    m = re.search(rf'(?m)^{key}\s*=\s*([^\n#]+)', text)
    if not m:
        return default
    raw = m.group(1).strip()
    try:
        return ast.literal_eval(raw)
    except Exception:
        return raw.strip("'\"")


def findall_int(text, key):
    return [int(x) for x in re.findall(rf'\b{key}\s*=\s*(\d+)', text)]


def unique_value(values):
    vals = []
    for v in values:
        if v not in vals:
            vals.append(v)
    return vals[0] if len(vals) == 1 else ('MIXED:' + '|'.join(map(str, vals)) if vals else None)


def config_fields(config):
    seqs = findall_int(config, 'seq_len')
    bptts = findall_int(config, 'rssm_bptt_steps')
    spgs = findall_int(config, 'samples_per_gpu')
    workers = findall_int(config, 'workers_per_gpu')
    gas = findall_int(config, 'cumulative_iters')
    epochs = findall_int(config, 'max_epochs')
    lr = parse_scalar(config, 'lr')
    if not isinstance(lr, (int, float)):
        m = re.search(r'optimizer\s*=\s*dict\([^)]*?lr\s*=\s*([0-9.eE+-]+)', config, re.S)
        lr = float(m.group(1)) if m else None
    policy = parse_scalar(config, 'policy')
    if policy is None:
        policies = re.findall(r'\bpolicy\s*=\s*[\'\"]([^\'\"]+)', config)
        policy = policies[-1] if policies else None
    load_from = parse_scalar(config, 'load_from')
    resume_from = parse_scalar(config, 'resume_from')
    gpu_ids = re.search(r'gpu_ids\s*=\s*range\(0,\s*(\d+)\)', config)
    fusion = re.search(r'temporal_fusion\s*=\s*dict\(\s*type=\s*[\'\"]([^\'\"]+)', config)
    head = re.search(r'pts_bbox_head\s*=\s*dict\(\s*type=\s*[\'\"]([^\'\"]+)', config)
    return {
        'seq_len': unique_value(seqs),
        'bptt': unique_value(bptts),
        'spg': spgs[0] if spgs else None,
        'workers': workers[0] if workers else None,
        'ga': unique_value(gas) if gas else 1,
        'max_epochs': unique_value(epochs),
        'lr': lr,
        'policy': policy,
        'load_from': load_from,
        'resume_from': resume_from,
        'config_world': int(gpu_ids.group(1)) if gpu_ids else None,
        'fusion': fusion.group(1) if fusion else None,
        'head': head.group(1) if head else None,
        'use_igdr': parse_scalar(config, 'use_igdr'),
        'use_backward_projection': parse_scalar(config, 'use_backward_projection'),
    }


def receipt_info(d):
    ranks = set()
    det = set()
    resumes = set()
    fresh_starts = 0
    seeds = set()
    statuses = []
    for f in glob.glob(os.path.join(d, 'runtime_receipts', 'rank_*.json')):
        try:
            x = json.load(open(f))
        except Exception:
            continue
        ranks.add(str(x.get('rank')))
        argv = x.get('argv_forwarded', [])
        det.add('--deterministic' in argv)
        if '--resume-from' in argv:
            resumes.add(argv[argv.index('--resume-from') + 1])
        else:
            fresh_starts += 1
        if '--seed' in argv:
            seeds.add(argv[argv.index('--seed') + 1])
        if x.get('status'):
            statuses.append(x['status'])
    return {
        'world': len(ranks) if ranks else None,
        'deterministic': (list(det)[0] if len(det) == 1 else (True if True in det else None)),
        'resumes': sorted(resumes),
        'fresh_starts': fresh_starts,
        'seeds': sorted(seeds),
        'completed': bool(statuses) and all(s == 'completed' for s in statuses),
    }


def physical_gpus(d):
    rel = os.path.relpath(d, ROOT).lower()
    overrides = [
        ('writeback_concat_3card', '5,6,7'),
        ('official_parity_n3_18e_rssm_bptt0_mask_v2', '5,6,7'),
        ('official_parity_n3_18e_rssm_bptt0_balancev1_nolaca_official_pretrain', '5,6,7'),
        ('official_parity_n3_18e_rssm_bptt0_inline_pred_laca', '5,6,7'),
        ('official_parity_n3_18e_rssm_bptt0_laca_sgcb_bufpred', '5,6,7'),
        ('official_parity_n3_18e_rssm_bptt0_balancev1_klonly_laca_gc_official_pretrain', '5,6,7'),
        ('official_parity_n3_18e_rssm_bptt0_laca_sgcb_3card', '5,6,7'),
        ('official_parity_n3_18e_rssm_bptt0_laca_sgcb_cbmfix', '5,6,7'),
        ('official_parity_n3_18e_rssm_bptt0_laca_sgcb_cbm_seed0', '5,6,7'),
        ('fgfull_n3_no2d_igdr_bptt0_postfix_matched24e', '5,6,7'),
        ('run10_headv2_multiseed', '5,6,7'),
        ('rssm_kl0_n4_2x4_24e', '5,6,7'),
        ('official_parity_n3_18e_rssm_bptt0_laca_gpu4', '4'),
        ('official_parity_n3_18e_rssm_bptt0_gpu1base', '6'),
        ('official_parity_n3_18e_rssm_bptt0_gpu1sgcb', '7'),
        ('dvc_gpu1', '6'),
        ('eid_gpu1', '4'),
        ('writeback_gpu1', '6'),
        ('sgcbv1_repro18e_gpu5', '5'),
        ('sgcb_laca_sgcb_12e_gpu4', '4'),
        ('sgcbv1_dfpt', '4'),
        ('sgcbv2_laca', '4'),
        ('sgcbv2ws', '4'),
        ('truck2sz', '4'),
        ('sgcb_laca_sgcb_existence_curhz_detachcls', '5'),
        ('official_parity_n3_18e_rssm_bptt0_laca_sgcb_dkp', '7'),
        ('sgcbv1_hz64_speed18e_gpu6', '6'),
        ('sgcbq_seed0_gpu7', '7'),
        ('writeback_concat_no2d_gpu6', '6'),
    ]
    for needle, gpus in overrides:
        if needle in rel:
            return gpus, 'documented_override'
    candidates = []
    manifest_paths = [os.path.join(d, 'run_manifest.json')]
    for p in manifest_paths:
        if not os.path.exists(p):
            continue
        try:
            x = json.load(open(p))
        except Exception:
            continue
        for k in ('gpus', 'physical_gpus', 'cuda_visible_devices', 'CUDA_VISIBLE_DEVICES'):
            if k in x:
                candidates.append(str(x[k]))
    scripts = []
    bases = [d]
    if os.path.basename(d).startswith('seed_'):
        bases.append(os.path.dirname(d))
    for base in bases:
        scripts.extend(glob.glob(os.path.join(base, 'launch*.sh')))
        scripts.extend(glob.glob(os.path.join(base, '*launch*.sh')))
    for f in sorted(set(scripts)):
        try:
            text = open(f, errors='ignore').read()
        except Exception:
            continue
        for m in re.finditer(r'CUDA_VISIBLE_DEVICES\s*=\s*([0-9,\s]+)', text):
            candidates.append(','.join(re.findall(r'\d+', m.group(1))))
    norm = []
    for c in candidates:
        nums = re.findall(r'\d+', c)
        if nums:
            norm.append(','.join(nums))
    if len(set(norm)) == 1:
        return norm[0], 'launch/manifest'
    if len(set(norm)) > 1:
        return 'AMBIGUOUS:' + '|'.join(sorted(set(norm))), 'launch/manifest'
    return None, 'unknown'


def source_family(d, config):
    name = os.path.basename(d)
    parent = os.path.basename(os.path.dirname(d))
    m = re.search(r'\bproject_name\s*=\s*[\'\"]([^\'\"]+)', config)
    exp = m.group(1) if m else ''
    text = name + ' ' + parent + ' ' + exp
    low = text.lower()
    rules = [
        ('official_parity', 'official_parity'),
        ('matched24e', 'matched24'),
        ('run10_headv2', 'run10_3card'),
        ('rssm_n4_2x4_24e_pretrained_v2_head', 'run10_4card'),
        ('rssm_kl0', 'kl0'),
        ('cyccls', 'cyccls'),
        ('pedrot', 'legacy_variant'),
        ('truck_tower', 'legacy_variant'),
        ('crossmodal_fusion', 'legacy_variant'),
        ('shared_stem', 'legacy_variant'),
        ('dcrssm', 'legacy_variant'),
        ('fgfull_n4_no2d_igdr', 'n4_24e'),
        ('fgfull_n3_no2d_igdr', 'n3_24e'),
        ('a8_code_weight', 'wm_a8'),
        ('iou3d', 'iou3d'),
        ('q_integration', 'q_integration'),
        ('qonly', 'quality_line'),
        ('rssm_quality', 'quality_line'),
        ('quality_head', 'quality_line'),
        ('gpmsf', 'gp_msf'),
        ('gp_msf', 'gp_msf'),
        ('mci', 'mci'),
        ('lowdim', 'lowdim'),
        ('prior_readout', 'prior_screen'),
        ('balanced_prior', 'prior_screen'),
        ('wm1_strict_prior', 'prior_screen'),
        ('balanced_pred', 'balanced_screen'),
        ('balancev1', 'balanced_screen'),
        ('drop_pred', 'prediction_screen'),
        ('missing_obs', 'prediction_screen'),
        ('wm2_compact', 'prediction_screen'),
        ('dense_head', 'dense_head'),
        ('ped_centerhead', 'ped_branch'),
        ('ped_highres', 'ped_branch'),
        ('object_bev', 'object_bev'),
        ('rssm', 'legacy_rssm'),
        ('motion_align', 'legacy_rssm'),
        ('baseline', 'legacy_rssm'),
    ]
    for needle, fam in rules:
        if needle in low:
            return fam
    return 'other'


def lineage(fields, receipts):
    resumes = list(fields.get('resume_from') and [fields['resume_from']] or []) + receipts['resumes']
    resumes = [r for r in resumes if r not in (None, 'None')]
    if resumes:
        return 'fresh_then_resume' if receipts.get('fresh_starts') else 'resume'
    load = fields.get('load_from')
    if isinstance(load, str) and load:
        low = load.lower()
        if 'pretrained' in low:
            return 'pretrained_fresh'
        if 'epoch' in low or 'latest' in low or '/work_dirs/' in low:
            return 'warm_start'
        return 'load_from'
    return 'scratch'


def load_run(d):
    logjs = sorted(glob.glob(os.path.join(d, '2026*.log.json')))
    if not logjs:
        return None
    configs = []
    envs = []
    header_seed = None
    vals = {}
    origins = defaultdict(list)
    train_count = 0
    last_train = None
    for f in logjs:
        with open(f, errors='ignore') as fh:
            for ln, line in enumerate(fh, 1):
                try:
                    x = json.loads(line)
                except Exception:
                    continue
                if 'config' in x and 'env_info' in x:
                    configs.append(x['config'])
                    envs.append(x.get('env_info', ''))
                    if 'seed' in x:
                        header_seed = x['seed']
                if x.get('mode') == 'train':
                    train_count += 1
                    last_train = (int(x.get('epoch', 0)), int(x.get('iter', 0)))
                if x.get('mode') == 'val' and 'pts_bbox/KITTI/Overall_3D_moderate' in x:
                    e = int(x['epoch'])
                    vals[e] = float(x['pts_bbox/KITTI/Overall_3D_moderate'])
                    origins[e].append((os.path.basename(f), ln))
    if not configs:
        return None
    config = configs[0]
    fields = config_fields(config)
    field_sets = [config_fields(c) for c in configs]
    protocol_multi = len({(
        f['seq_len'], f['bptt'], f['spg'], f['ga'], f['max_epochs'],
        f['lr'], f['policy'], f['load_from'],
    ) for f in field_sets}) > 1
    mixed_protocol = any(
        isinstance(fields[k], str) and fields[k].startswith('MIXED:')
        for k in ('seq_len', 'bptt', 'spg', 'ga', 'max_epochs', 'lr', 'policy')
    )
    protocol_multi = protocol_multi or mixed_protocol
    receipts = receipt_info(d)
    world = receipts['world'] or fields['config_world']
    if world is None:
        m = re.search(r'GPU\s+([0-9,]+)', envs[0] if envs else '')
        world = len(m.group(1).split(',')) if m else None
    det = receipts['deterministic']
    if det is None:
        m = re.search(r'deterministic:\s*(True|False)', '\n'.join(envs))
        det = (m.group(1) == 'True') if m else None
    if det is None:
        for f in sorted(glob.glob(os.path.join(d, '2026*.log'))):
            text = open(f, errors='ignore').read()
            m = re.search(r'Set random seed to \d+, deterministic:\s*(True|False)', text)
            if m:
                det = m.group(1) == 'True'
                break
    seed = header_seed
    if seed is None:
        seed = int(receipts['seeds'][0]) if receipts['seeds'] else 0
    gpus, gpu_src = physical_gpus(d)
    lin = lineage(fields, receipts)
    fam = source_family(d, config)
    source_commit = None
    if envs:
        m = re.search(r'MMDetection3D:\s*[^+\n]+\+([0-9a-fA-F]+)', envs[0])
        source_commit = m.group(1) if m else None
    spg, ga = fields['spg'], fields['ga']
    eff = spg * ga * world if all(isinstance(v, int) for v in (spg, ga, world)) else None
    maxep = fields['max_epochs']
    complete = bool(vals) and isinstance(maxep, int) and max(vals) >= maxep
    if receipts['completed'] and vals:
        complete = max(vals) >= (maxep if isinstance(maxep, int) else max(vals))
    top = sorted(vals.items(), key=lambda kv: (-kv[1], -kv[0]))[:3]
    win = [(e, vals[e]) for e in sorted(vals) if 12 <= e <= 16]
    peak3 = statistics.mean(v for _, v in top) if len(top) == 3 else None
    best = max(vals.items(), key=lambda kv: kv[1]) if vals else (None, None)
    r = {
        'dir': d,
        'rel': os.path.relpath(d, ROOT),
        'name': os.path.basename(d),
        'family': fam,
        'source_commit': source_commit,
        'world': world,
        'gpus': gpus,
        'gpu_source': gpu_src,
        'spg': spg,
        'ga': ga,
        'effective_batch': eff,
        'seq_len': fields['seq_len'],
        'bptt': fields['bptt'],
        'workers': fields['workers'],
        'max_epochs': maxep,
        'lr': fields['lr'],
        'policy': fields['policy'],
        'deterministic': det,
        'seed': seed,
        'lineage': lin,
        'fusion': fields['fusion'],
        'head': fields['head'],
        'use_igdr': fields['use_igdr'],
        'use_backward_projection': fields['use_backward_projection'],
        'train_records': train_count,
        'last_train': last_train,
        'n_val': len(vals),
        'val_epochs': sorted(vals),
        'curve': vals,
        'origins': dict(origins),
        'top3': top,
        'peak3': peak3,
        'best_val': best[1],
        'best_epoch': best[0],
        'window': win,
        'window_mean': statistics.mean(v for _, v in win) if win else None,
        'window_median': statistics.median(v for _, v in win) if win else None,
        'complete': complete,
        'multi_config': len(set(configs)) > 1,
        'protocol_multi': protocol_multi,
        'config_sha': hashlib.sha256(config.encode()).hexdigest(),
        'log_files': [os.path.basename(f) for f in logjs],
    }
    r['classification'] = classification(r)
    return r


def classification(r):
    name = r['rel'].lower()
    if r['protocol_multi']:
        return 'protocol_changed'
    if 'invalid_loss_wiring_bug' in name or 'laca_sgcb_cbm_seed0_20261109' in name:
        return 'excluded_invalid'
    smoke_markers = ('smoke', 'probe', 'diag', 'preflight', 'entrydiff', 'grad_audit')
    if any(m in name for m in smoke_markers):
        return 'excluded_smoke'
    if r['n_val'] == 0 and r['last_train'] and r['last_train'][1] <= 100:
        return 'excluded_smoke'
    if r['peak3'] is None:
        return 'insufficient'
    return 'complete' if r['complete'] else 'truncated'


def protocol_key(r):
    card = r['gpus'] if r['gpus'] and not r['gpus'].startswith('AMBIGUOUS') else f"unknown_world{r['world']}"
    return (
        r['family'], card, r['world'], r['spg'], r['ga'], r['effective_batch'],
        r['seq_len'], r['bptt'], r['max_epochs'], r['lr'], r['policy'],
        r['lineage'], r['deterministic'],
    )


def key_label(k):
    fam, card, world, spg, ga, eff, seq, bptt, maxep, lr, policy, lin, det = k
    return (
        f"{fam} | GPU[{card}] | world={world} | spg={spg}×GA{ga}={eff} | "
        f"N{seq}/BPTT{bptt} | {maxep}e | lr={lr} | {policy} | {lin} | det={det}"
    )


def main():
    dirs = set()
    for pattern in ('*/2026*.log.json', '*/*/2026*.log.json'):
        for f in glob.glob(os.path.join(ROOT, pattern)):
            dirs.add(os.path.realpath(os.path.dirname(f)))
    runs = []
    for d in sorted(dirs):
        r = load_run(d)
        if r and r['train_records'] > 0:
            runs.append(r)
    strict = [r for r in runs if r['classification'] in ('complete', 'truncated')]
    groups = defaultdict(list)
    for r in strict:
        groups[protocol_key(r)].append(r)
    summary = []
    sortkey = lambda r: (-r['peak3'], -r['best_val'], -(r['window_mean'] or -1e9), -(r['window_median'] or -1e9), r['rel'])
    for k, rs in groups.items():
        complete = [r for r in rs if r['classification'] == 'complete']
        truncated = [r for r in rs if r['classification'] == 'truncated']
        summary.append({
            'key': k,
            'label': key_label(k),
            'n_runs': len(rs),
            'n_rankable': len(rs),
            'complete': sorted(complete, key=sortkey),
            'truncated': sorted(truncated, key=sortkey),
        })
    summary.sort(key=lambda g: (-g['n_rankable'], g['label']))
    special = {
        key: sorted([r for r in runs if r['classification'] == key], key=lambda r: r['rel'])
        for key in ('insufficient', 'protocol_changed', 'excluded_invalid', 'excluded_smoke')
    }
    out = {
        'root': ROOT,
        'n_dirs': len(dirs),
        'n_training_runs': len(runs),
        'n_strict_rankable': len(strict),
        'n_groups': len(summary),
        'groups': summary,
        'special': special,
    }
    json.dump(out, open(OUT, 'w'), ensure_ascii=False, indent=2)
    lines = [
        '# R4Det history inventory draft',
        '',
        f'- dirs_with_logs: {len(dirs)}',
        f'- training_runs: {len(runs)}',
        f'- strict_rankable: {len(strict)}',
        f'- protocol_groups: {len(summary)}',
        f'- insufficient: {len(special["insufficient"])}',
        f'- protocol_changed: {len(special["protocol_changed"])}',
        f'- excluded_invalid: {len(special["excluded_invalid"])}',
        f'- excluded_smoke: {len(special["excluded_smoke"])}',
        '',
    ]
    for g in summary:
        lines += [f"## {g['label']} (runs={g['n_runs']})", '']
        for title, rows in (('COMPLETE', g['complete']), ('TRUNCATED', g['truncated'])):
            if not rows:
                continue
            lines += [f'### {title}', '', '| # | run | Peak3 | top3 | Best | win mean/med | n |', '|---:|---|---:|---|---:|---|---:|']
            for i, r in enumerate(rows, 1):
                top = ','.join(f'ep{e}' for e, _ in r['top3'])
                win = f"{r['window_mean']:.4f}/{r['window_median']:.4f}" if r['window_mean'] is not None else '—'
                lines.append(f"| {i} | {r['rel']} | {r['peak3']:.4f} | {top} | {r['best_val']:.4f}@ep{r['best_epoch']} | {win} | {r['n_val']} |")
            lines.append('')
    for key in ('insufficient', 'protocol_changed', 'excluded_invalid', 'excluded_smoke'):
        lines += [f'## SPECIAL {key} ({len(special[key])})', '']
        for r in special[key]:
            lines.append(f"- {r['rel']} | n_val={r['n_val']} | last_train={r['last_train']} | {r['label'] if 'label' in r else ''}")
        lines.append('')
    open(MD, 'w').write('\n'.join(lines))
    print(json.dumps({
        'out': OUT, 'md': MD, 'n_dirs': len(dirs), 'n_training_runs': len(runs),
        'n_strict_rankable': len(strict), 'n_groups': len(summary),
        **{f'n_{k}': len(v) for k, v in special.items()},
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
