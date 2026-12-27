"""CPU-only, read-only forensics for the four standing claims about the mainline RSSM.

Claims under test (2026-10-16, user review):
  C1 "the current RSSM is deterministic, it has no stochasticity"
  C2 "it cannot predict future latent features"
  C3 "it uses the posterior" (the prior never reaches the output path)
  C4 "the prior receives no strong supervision"
  C5 "the reconstruction decoder contributes nothing"

Nothing here touches the live training (no GPU, no writes into run dirs).  The
tool collects, from artifacts that already exist on disk:

  1. per-epoch train-side RSSM statistics and val AP from a run's log.json
     (recon/KL magnitudes, free-bits clamp ratio, prior-posterior mean gap,
     posterior/prior std), so "how dead is each term" is a reproducible read;
  2. checkpoint forensics on the trained fusion module: how far the prior /
     posterior head biases drifted from their init constants, and the
     channel-level effective std under the softplus constraint that
     ``BEVRSSMTemporalFusion._constrained_logstd`` applies;
  3. a synthetic-input sampling demo on the loaded checkpoint: eval-mode
     forwards with ``deterministic=True`` are bit-identical, train-style
     forwards (``deterministic=False``, the flag ``R4Det.extract_feat`` sets
     from ``not self.training``) differ per draw; the relative z/output
     perturbation on that synthetic input is reported with an explicit
     out-of-distribution caveat;
  4. a noise-to-signal estimate for the training-time sampling noise using the
     run's own z L2 norms from the ``zutil_region`` probe artifact.

Usage (CPU only, never bind a training GPU):

  CUDA_VISIBLE_DEVICES= /home/lurui/envs/miniforge3/envs/r4det/bin/python \
    tools/probe_rssm_claims.py \
    --run-dir /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0 \
    --checkpoint /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0/epoch_14.pth \
    --config configs/r4det/TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py \
    --zutil-json /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0/zutil_region_ep14_w3_12.json \
    --out docs/rssm_claims_audit_20261016.json
"""

import argparse
import collections
import datetime
import glob
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

TRAIN_FIELDS = [
    'loss',
    'loss_rssm_recon',
    'loss_rssm_kl',
    'stat_clamped_ratio',
    'stat_kl_raw_mean',
    'stat_kl_effective_mean',
    'stat_mu_diff_sq',
    'stat_posterior_std',
    'stat_prior_std',
    'grad_norm',
]

# Resolved mainline temporal_fusion args (configs/r4det/
# TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py:205-228).
DEFAULT_FUSION = dict(
    in_channels=256,
    out_channels=256,
    kernel_size=3,
    latent_dim=256,
    hidden_dim=128,
    action_dim=0,
    kl_scale=1.0,
    free_nats=1.0,
    min_std=0.1,
    init_std=0.2,
    align_kernel_size=3,
    align_deform_groups=1,
    align_z_state=True,
    norm_cfg=dict(type='BN', requires_grad=True),
    act_cfg=dict(type='ReLU', inplace=True),
)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def git_revision():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def softplus(value):
    if value > 30.0:
        return value
    return math.log1p(math.exp(value))


def load_state_dict(path):
    checkpoint = torch.load(path, map_location='cpu')
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        return checkpoint['state_dict']
    return checkpoint


def get_tensor(state_dict, name):
    for key, value in state_dict.items():
        normalized = key[7:] if key.startswith('module.') else key
        if normalized == name:
            return value
    return None


def tensor_stats(tensor):
    if tensor is None:
        return None
    flat = tensor.detach().float().reshape(-1)
    return {
        'numel': int(flat.numel()),
        'mean': float(flat.mean()),
        'std': float(flat.std()),
        'abs_mean': float(flat.abs().mean()),
        'abs_max': float(flat.abs().max()),
        'l2_norm': float(flat.norm()),
    }


def effective_std_from_bias(bias, min_std):
    """Reproduce BEVRSSMTemporalFusion._constrained_logstd channel-wise.

    logstd_eff = log(min_std) + softplus(logstd_raw - log(min_std)),
    std = exp(logstd_eff), with logstd_raw approximated by the conv bias.
    """
    min_logstd = math.log(min_std)
    values = []
    for raw in bias.detach().float().reshape(-1).tolist():
        values.append(math.exp(min_logstd + softplus(raw - min_logstd)))
    return {
        'per_channel_mean': sum(values) / len(values),
        'per_channel_min': min(values),
        'per_channel_max': max(values),
    }


def checkpoint_forensics(state_dict, min_std):
    min_logstd = math.log(min_std)
    out = {}
    for head in ('prior_mu', 'prior_logstd', 'posterior_mu', 'posterior_logstd'):
        prefix = 'temporal_fusion.' + head
        bias = get_tensor(state_dict, prefix + '.bias')
        weight = get_tensor(state_dict, prefix + '.weight')
        entry = {
            'bias': tensor_stats(bias),
            'weight': tensor_stats(weight),
        }
        if bias is not None:
            if head.endswith('logstd'):
                init_bias = min_logstd
                entry['init_bias'] = init_bias
                entry['bias_delta_from_init'] = {
                    'mean': float(bias.mean()) - init_bias,
                    'abs_mean': float((bias - init_bias).abs().mean()),
                    'abs_max': float((bias - init_bias).abs().max()),
                }
                entry['effective_std_from_bias'] = effective_std_from_bias(
                    bias, min_std)
            else:
                # mmcv xavier_init sets biases to exactly 0 at build time.
                entry['init_bias'] = 0.0
                entry['bias_delta_from_init'] = {
                    'mean': float(bias.mean()),
                    'abs_mean': float(bias.abs().mean()),
                    'abs_max': float(bias.abs().max()),
                }
        out[head] = entry

    # Context: how far other consumers of z moved.
    for prefix_name in ('temporal_fusion.output_proj',
                        'temporal_fusion.encoder',
                        'temporal_fusion.decoder',
                        'temporal_fusion.transition'):
        total = 0.0
        numel = 0
        for key, value in state_dict.items():
            normalized = key[7:] if key.startswith('module.') else key
            if normalized.startswith(prefix_name) and normalized.endswith(
                    'weight'):
                total += float(value.detach().float().norm()) ** 2
                numel += int(value.numel())
        out.setdefault('_context', {})[prefix_name] = {
            'weight_l2_norm': math.sqrt(total),
            'weight_numel': numel,
        }
    decoder_bn = get_tensor(
        state_dict, 'temporal_fusion.decoder.0.bn.num_batches_tracked')
    if decoder_bn is not None:
        out['_context']['decoder_bn_batches_tracked'] = int(decoder_bn)
    return out


def parse_run_log(path):
    train = collections.defaultdict(lambda: collections.defaultdict(list))
    val = {}
    val_first = {}
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            epoch = record.get('epoch')
            if epoch is None:
                continue
            mode = record.get('mode')
            if mode == 'train':
                for key in TRAIN_FIELDS:
                    value = record.get(key)
                    if isinstance(value, (int, float)):
                        train[epoch][key].append(float(value))
            elif mode == 'val':
                ap = record.get('pts_bbox/KITTI/Overall_3D_moderate')
                if ap is not None:
                    val[epoch] = float(ap)
                    val_first.setdefault(epoch, float(ap))

    table = {}
    for epoch in sorted(train):
        row = {}
        for key, values in train[epoch].items():
            row[key] = sum(values) / len(values)
            row[key + '_n'] = len(values)
        row['val_Overall_3D_moderate'] = val.get(epoch)
        table[epoch] = row

    window = [ep for ep in range(12, 17) if ep in val]
    summary = {
        'train_epochs': sorted(train),
        'val_epochs': sorted(val),
        'window_ep12_16': {
            'epochs': window,
            'n': len(window),
            'val_mean': (sum(val[ep] for ep in window) / len(window)
                         if window else None),
        },
    }
    if val:
        peak_epoch = max(val, key=lambda ep: val[ep])
        summary['all_epoch_peak'] = {
            'epoch': peak_epoch,
            'val': val[peak_epoch],
        }
    if window:
        for key in ('loss_rssm_recon', 'loss_rssm_kl', 'stat_clamped_ratio',
                    'stat_kl_raw_mean', 'stat_mu_diff_sq',
                    'stat_posterior_std', 'stat_prior_std', 'loss'):
            values = [table[ep][key] for ep in window if key in table[ep]]
            if values:
                summary.setdefault('window_ep12_16', {})[key] = (
                    sum(values) / len(values))
    return table, summary


def _load_fusion_class():
    """Load MotionAlignedRSSMFusion without importing mmdet3d.models.

    ``mmdet3d/models/__init__.py`` pulls in CUDA-only ops (locatt asserts
    ``torch.cuda.is_available()``), so on a CPU-only probe the package import
    aborts.  Load the single file by path with a stub registry instead.
    """
    import importlib.util
    import types

    from mmcv.utils import Registry

    if 'mmdet3d.models' not in sys.modules:
        package = types.ModuleType('mmdet3d.models')
        package.__path__ = []
        sys.modules['mmdet3d.models'] = package
    if 'mmdet3d.models.builder' not in sys.modules:
        builder = types.ModuleType('mmdet3d.models.builder')
        builder.FUSION_LAYERS = Registry('fusion_layers')
        sys.modules['mmdet3d.models.builder'] = builder
    path = os.path.join(
        REPO_ROOT, 'mmdet3d', 'models', 'fusion_layers', 'rssm_fusion.py')
    spec = importlib.util.spec_from_file_location('rssm_fusion_cpu_probe',
                                                  path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MotionAlignedRSSMFusion


def build_fusion(config_path):
    MotionAlignedRSSMFusion = _load_fusion_class()

    kwargs = dict(DEFAULT_FUSION)
    if config_path:
        try:
            from mmcv import Config
            cfg = Config.fromfile(config_path)
            fusion_cfg = dict(cfg.model.temporal_fusion)
            fusion_cfg.pop('type', None)
            kwargs.update({k: v for k, v in fusion_cfg.items()
                           if v is not None})
        except Exception as error:  # pragma: no cover - reported in output
            print('[warn] config parse failed, using defaults: %s' % error)
    allowed = set(inspect.signature(
        MotionAlignedRSSMFusion.__init__).parameters) - {'self'}
    kwargs = {k: v for k, v in kwargs.items() if k in allowed}
    fusion = MotionAlignedRSSMFusion(**kwargs)
    return fusion, kwargs


def load_fusion_weights(fusion, state_dict):
    sub = {}
    for key, value in state_dict.items():
        normalized = key[7:] if key.startswith('module.') else key
        if normalized.startswith('temporal_fusion.'):
            sub[normalized[len('temporal_fusion.'):]] = value
    missing, unexpected = fusion.load_state_dict(sub, strict=False)
    return sub, sorted(missing), sorted(unexpected)


def sampling_demo(fusion, feat_rms, draws, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        channels = fusion.channels
        feat = torch.randn(1, channels, 64, 64) * feat_rms

        def run(deterministic):
            fusion.reset_state()
            output, _, _, _, z_t, stats = fusion(
                feat.clone(), deterministic=deterministic)
            return output, z_t, stats

        out_det_a, z_det_a, stats_det = run(True)
        out_det_b, z_det_b, _ = run(True)
        bitwise_equal = bool(torch.equal(out_det_a, out_det_b))

        z_rel, out_rel, sampled_std = [], [], []
        for _ in range(draws):
            out_s, z_s, stats_s = run(False)
            z_rel.append(float((z_s - z_det_a).norm() / z_det_a.norm()))
            out_rel.append(
                float((out_s - out_det_a).norm() / out_det_a.norm()))
            sampled_std.append(
                float(stats_s['stat_posterior_std']))

    return {
        'caveat': ('synthetic N(0, feat_rms) input, eval() BN mode; the '
                   'per-element magnitude of this demo is NOT the real-data '
                   'noise ratio (see noise_to_signal). It demonstrates the '
                   'code path: same input, deterministic flag only.'),
        'feat_rms': feat_rms,
        'draws': draws,
        'deterministic_forwards_bitwise_equal': bitwise_equal,
        'z_det_l2_norm': float(z_det_a.norm()),
        'z_det_rms_per_element': float(
            z_det_a.pow(2).mean().sqrt()),
        'sampled_vs_det_z_l2_ratio': {
            'mean': sum(z_rel) / len(z_rel),
            'min': min(z_rel),
            'max': max(z_rel),
        },
        'sampled_vs_det_output_l2_ratio': {
            'mean': sum(out_rel) / len(out_rel),
            'min': min(out_rel),
            'max': max(out_rel),
        },
        'module_reported_posterior_std': {
            'mean': sum(sampled_std) / len(sampled_std),
            'min': min(sampled_std),
            'max': max(sampled_std),
        },
    }


def noise_to_signal(zutil_json, latent_numel):
    with open(zutil_json) as handle:
        data = json.load(handle)
    per_sample = data.get('per_sample') or {}
    rows = []
    for key, record in per_sample.items():
        norms = record.get('z_t_norm') or {}
        # shuffle_z carries another sample's posterior mean: same scale as a
        # normal deployed z, so its L2 norm is a valid reference magnitude.
        reference = norms.get('shuffle_z')
        sigma = (record.get('normal_rssm_stats') or {}).get(
            'stat_posterior_std')
        if not reference or not sigma:
            continue
        z_rms = float(reference) / math.sqrt(latent_numel)
        rows.append({
            'sample': key,
            'posterior_std_mean': float(sigma),
            'reference_z_rms_per_element': z_rms,
            'noise_to_signal': float(sigma) / z_rms,
        })
    if not rows:
        return None
    ratios = [row['noise_to_signal'] for row in rows]
    return {
        'n_samples': len(rows),
        'latent_numel': latent_numel,
        'definition': ('mean posterior std (per element) / per-element RMS of '
                       'the shuffled posterior mean z (same run/checkpoint)'),
        'noise_to_signal_mean': sum(ratios) / len(ratios),
        'noise_to_signal_min': min(ratios),
        'noise_to_signal_max': max(ratios),
        'per_sample': rows,
    }


def main():
    import logging
    logging.getLogger('mmcv').setLevel(logging.ERROR)

    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', default=None)
    parser.add_argument('--zutil-json', default=None)
    parser.add_argument('--out', required=True)
    parser.add_argument('--feat-rms', type=float, default=0.584,
                        help='RMS of the BEV features entering the RSSM '
                             '(documented target rms of the recon probe).')
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--latent-numel', type=int,
                        default=256 * 216 * 248)
    args = parser.parse_args()

    logs = sorted(glob.glob(os.path.join(args.run_dir, '*.log.json')),
                  key=os.path.getsize)
    if not logs:
        raise SystemExit('no *.log.json under %s' % args.run_dir)
    log_path = logs[-1]

    table, summary = parse_run_log(log_path)
    state_dict = load_state_dict(args.checkpoint)
    forensics = checkpoint_forensics(state_dict, DEFAULT_FUSION['min_std'])
    fusion, fusion_kwargs = build_fusion(args.config)
    sub, missing, unexpected = load_fusion_weights(fusion, state_dict)
    demo = sampling_demo(fusion, args.feat_rms, args.draws)
    n2s = (noise_to_signal(args.zutil_json, args.latent_numel)
           if args.zutil_json else None)

    result = {
        'meta': {
            'created_utc': datetime.datetime.utcnow().isoformat() + 'Z',
            'git_head': git_revision(),
            'run_dir': args.run_dir,
            'log': log_path,
            'log_sha256': sha256(log_path),
            'checkpoint': args.checkpoint,
            'checkpoint_sha256': sha256(args.checkpoint),
            'config': args.config,
            'device': 'cpu',
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'torch': torch.__version__,
        },
        'fusion_kwargs_used': {k: str(v) for k, v in fusion_kwargs.items()},
        'fusion_weights': {
            'loaded_keys': len(sub),
            'missing': missing,
            'unexpected': unexpected,
        },
        'log_forensics': {
            'per_epoch': table,
            'summary': summary,
        },
        'checkpoint_forensics': forensics,
        'synthetic_sampling_demo': demo,
        'noise_to_signal': n2s,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as handle:
        json.dump(result, handle, indent=2, sort_keys=True)

    # ---- human summary -----------------------------------------------------
    print('log: %s' % log_path)
    print('checkpoint: %s' % args.checkpoint)
    print('fusion keys loaded=%d missing=%d unexpected=%d' % (
        len(sub), len(missing), len(unexpected)))
    print('\n[per-epoch train stats] ep | recon | kl | clamp | rawKL | '
          'muDiff^2 | postStd | priorStd | val3Dmod')
    for epoch in sorted(table):
        row = table[epoch]
        print('%2d | %.5f | %.4f | %.4f | %.3f | %.5f | %.4f | %.4f | %s' % (
            epoch,
            row.get('loss_rssm_recon', float('nan')),
            row.get('loss_rssm_kl', float('nan')),
            row.get('stat_clamped_ratio', float('nan')),
            row.get('stat_kl_raw_mean', float('nan')),
            row.get('stat_mu_diff_sq', float('nan')),
            row.get('stat_posterior_std', float('nan')),
            row.get('stat_prior_std', float('nan')),
            ('%.4f' % row['val_Overall_3D_moderate'])
            if row.get('val_Overall_3D_moderate') else 'NA'))
    window = summary.get('window_ep12_16', {})

    def fmt(source, key, spec='%.4f'):
        value = source.get(key)
        return spec % value if value is not None else 'NA'

    print('\n[window mean] ep12-16 recon=%s kl=%s clamp=%s muDiff2=%s '
          'postStd=%s priorStd=%s val=%s' % (
              fmt(window, 'loss_rssm_recon', '%.5f'),
              fmt(window, 'loss_rssm_kl'),
              fmt(window, 'stat_clamped_ratio'),
              fmt(window, 'stat_mu_diff_sq', '%.5f'),
              fmt(window, 'stat_posterior_std'),
              fmt(window, 'stat_prior_std'),
              fmt(window, 'val_mean')))
    peak = summary.get('all_epoch_peak')
    if peak:
        print('[all-epoch peak] %(val).4f @ep%(epoch)d' % peak)
    print('\n[checkpoint forensics]')
    for head in ('prior_mu', 'prior_logstd', 'posterior_mu',
                 'posterior_logstd'):
        entry = forensics[head]
        delta = entry['bias_delta_from_init']
        line = ('  %-17s bias_absmean=%.6f delta_from_init(absmean)=%.6f'
                % (head, entry['bias']['abs_mean'], delta['abs_mean']))
        if 'effective_std_from_bias' in entry:
            line += ' eff_std(mean)=%.4f' % (
                entry['effective_std_from_bias']['per_channel_mean'])
        print(line)
    print('\n[synthetic sampling demo] deterministic_equal=%s '
          'z_rel=%.4f out_rel=%.4f (synthetic input!)' % (
              demo['deterministic_forwards_bitwise_equal'],
              demo['sampled_vs_det_z_l2_ratio']['mean'],
              demo['sampled_vs_det_output_l2_ratio']['mean']))
    if n2s:
        print('[noise-to-signal] sigma_z / rms(z) = %.4f '
              '(n=%d samples, same run/ckpt)' % (
                  n2s['noise_to_signal_mean'], n2s['n_samples']))
    print('\nwrote %s' % args.out)


if __name__ == '__main__':
    main()
