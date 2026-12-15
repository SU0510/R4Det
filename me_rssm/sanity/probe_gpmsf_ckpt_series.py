#!/usr/bin/env python3
"""CPU-only checkpoint-series probe for the GP-MSF geometry branch.

Question this answers (user request 2026-10-17, "mine GP-MSF BPTT0 from the
existing checkpoints"): the branch's *state* is observable without a GPU, so we
can ask **when the branch stopped learning**, and whether the AP trajectory of a
run is even in phase with its branch state.  If the module converges at epoch k
while AP keeps climbing to epoch N, the late AP gain cannot be attributed to the
branch's own optimisation -- it must come from the shared trunk co-adapting.

Method (no training, no writes to any checkpoint, CPU only):

  * build the model ONCE from ``--config`` and snapshot the freshly initialised
    ``cross_attention`` module; that snapshot is the "step 0" reference the
    zero-initialised residual projections are defined against;
  * for each ``--ckpt label=path`` load ONLY the ``cross_attention.*`` tensors of
    that checkpoint into the module.  Missing/unexpected keys must be exactly the
    three ``persistent=False`` geometry constants, asserted, never silently
    dropped;
  * record per-checkpoint **weight invariants** (frobenius/spectral norm of the
    two output projections, ``softplus(gamma_raw)``, null-head logits, level
    biases) and the **drift** (relative L2 and cosine) of every parameter group
    against (a) the previous checkpoint and (b) the step-0 snapshot;
  * replay the real captured frame (``--capture``) through the module in eval
    mode and record how much of the module's own output the branch actually
    accounts for: rel-L2 of ``fused`` under ``no_r2c`` / ``no_i2r`` / ``no_both``
    against the unmodified path.

Caveat that must travel with every number: the upstream features in the capture
come from an ep4-vintage run, so the forward statistics characterise the module
*operator*, not the mature end-to-end detector.  The weight invariants and
drifts, by contrast, are exact for the checkpoint they are read from.
"""
import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from training_old_version import use_old_version  # noqa: F401
    use_old_version()
except Exception as exc:  # pragma: no cover - import guard only
    print('[warn] training_old_version not applied: %s' % exc)

NON_PERSISTENT = frozenset({'offset_bounds', 'z_refs', '_pos_enc'})

GROUPS = {
    'proj_r2c': ('proj_r2c.',),
    'proj_i2r': ('proj_i2r.',),
    'offset_conv': ('offset_conv.',),
    'level_bias': ('level_rad_bias', 'level_img_bias'),
    'null_head': ('null_rad', 'null_img'),
    'gamma': ('gamma_raw',),
    'score_heads': ('geom_score.', 'depth_score.'),
    'key_mlp': ('key_rad.', 'key_img.'),
    'proj_inputs': ('proj_cam.', 'proj_rad.'),
    'proj_levels': ('proj_rad_levels.', 'proj_img_levels.'),
    'norms': ('norm_cam.', 'norm_rad.'),
}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + '\n')
    os.replace(tmp, path)


def flat(sd, prefixes):
    return [sd[k].float().reshape(-1) for k in sd
            if k.startswith(prefixes) and sd[k].is_floating_point()]


def group_stats(sd):
    out = {}
    for name, prefixes in GROUPS.items():
        tensors = flat(sd, prefixes)
        if not tensors:
            continue
        v = torch.cat(tensors)
        out[name] = dict(n_param=int(v.numel()), fro=float(v.norm()),
                         rms=float(v.pow(2).mean().sqrt()),
                         absmax=float(v.abs().max()))
    for name in ('proj_r2c', 'proj_i2r'):
        w = sd[name + '.weight'].float().reshape(sd[name + '.weight'].shape[0], -1)
        sv = torch.linalg.svdvals(w)
        out[name]['spectral'] = float(sv[0])
        out[name]['stable_rank'] = float(w.pow(2).sum() / sv[0].pow(2))
    return out


def drift(cur, ref, prefixes):
    a = torch.cat(flat(cur, prefixes)) if flat(cur, prefixes) else None
    b = torch.cat(flat(ref, prefixes)) if flat(ref, prefixes) else None
    if a is None or b is None or a.numel() != b.numel():
        return None
    denom = float(b.norm())
    if denom == 0:
        return dict(rel_l2=float(a.norm()), cosine=None)
    return dict(rel_l2=float((a - b).norm() / denom),
                cosine=float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--capture', required=True)
    ap.add_argument('--ckpt', action='append', required=True, help='label=path')
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--query-chunk', type=int, default=4096)
    ap.add_argument('--no-forward', action='store_true',
                    help='weights/drift only (skips the capture replay)')
    args = ap.parse_args()

    torch.set_num_threads(int(args.threads))
    torch.set_grad_enabled(False)

    from mmcv import Config
    from mmdet3d.models import build_model
    import me_rssm  # noqa: F401
    try:
        from mmdet.utils import compat_cfg
    except ImportError:
        from mmdet3d.utils import compat_cfg

    ckpts = []
    for spec in args.ckpt:
        lab, p = spec.split('=', 1)
        ckpts.append((lab, p))

    report = dict(status='running', config=os.path.abspath(args.config),
                  capture=os.path.abspath(args.capture), threads=int(args.threads),
                  caveat=('forward statistics replay upstream features captured from an '
                          'ep4-vintage run: they characterise the module operator, not the '
                          'mature detector; weight invariants are exact for their ckpt'),
                  non_persistent_expected=sorted(NON_PERSISTENT), series={})
    save = lambda: write_json(args.out, report)  # noqa: E731
    save()

    cfg = compat_cfg(Config.fromfile(args.config))
    cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                               figures_path=str(Path(args.out).parent))
    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    fusion = model.cross_attention
    fusion.eval()
    fusion.collect_stats = True
    fusion.query_chunk = int(args.query_chunk)
    fusion.active_cells_only = True
    fusion.require_geo = False
    init_state = {k: v.detach().clone() for k, v in fusion.state_dict().items()}

    report['module'] = dict(bev_shape=list(fusion.bev_shape), embed_dim=int(fusion.embed_dim),
                            num_heads=int(fusion.num_heads), num_offsets=int(fusion.num_offsets),
                            num_rad_levels=int(fusion.num_rad_levels),
                            num_image_levels=int(fusion.image_num_levels))
    report['step0'] = group_stats(init_state)
    save()

    img = radar = geo = None
    if not args.no_forward:
        dump = torch.load(args.capture, map_location='cpu')
        img, radar = dump['img'].detach(), dump['radar'].detach()
        geo = {}
        for k, v in dump['geo'].items():
            if k in ('img_feats', 'radar_levels', 'points'):
                geo[k] = [x.detach() if torch.is_tensor(x) else x for x in v]
            elif torch.is_tensor(v):
                geo[k] = v.detach()
            else:
                geo[k] = v
        report['capture_meta'] = dump.get('meta', {})
        save()

    def run_ref():
        return fusion(img, radar, geo=geo)

    prev_state = None
    for lab, path in ckpts:
        t0 = time.time()
        ck = torch.load(path, map_location='cpu')
        sd = ck.get('state_dict', ck)
        sub = {k[len('cross_attention.'):]: v for k, v in sd.items()
               if k.startswith('cross_attention.')}
        if not sub:
            raise SystemExit('no cross_attention.* tensors in %s' % path)
        missing, unexpected = fusion.load_state_dict(sub, strict=False)
        # the checkpoint stores three persistent=False geometry constants that a
        # freshly built module recomputes in __init__; they are the ONLY keys
        # allowed to differ on either side of load_state_dict.
        if set(unexpected) - NON_PERSISTENT:
            raise SystemExit('unexpected keys %s in %s' % (sorted(set(unexpected) - NON_PERSISTENT), path))
        if set(missing) - NON_PERSISTENT:
            raise SystemExit('unexpected missing keys %s' % sorted(set(missing) - NON_PERSISTENT))
        rec_keys = dict(n_missing=len(missing), n_unexpected=len(unexpected),
                        missing=sorted(missing), unexpected=sorted(unexpected))
        cur = {k: v.detach().clone() for k, v in fusion.state_dict().items()}
        rec = dict(path=os.path.abspath(path), ckpt_epoch=ck.get('meta', {}).get('epoch'),
                   load_bookkeeping=rec_keys,
                   weights=group_stats(cur),
                   gamma=float(torch.nn.functional.softplus(cur['gamma_raw'])),
                   null_rad=[float(x) for x in cur['null_rad'].flatten()],
                   null_img=[float(x) for x in cur['null_img'].flatten()],
                   level_rad_bias_mean=float(cur['level_rad_bias'].mean()),
                   level_img_bias_mean=float(cur['level_img_bias'].mean()),
                   drift_from_step0={}, drift_from_prev={})
        for name, prefixes in GROUPS.items():
            d0 = drift(cur, init_state, prefixes)
            if d0:
                rec['drift_from_step0'][name] = d0
        if prev_state is not None:
            for name, prefixes in GROUPS.items():
                dp = drift(cur, prev_state, prefixes)
                if dp:
                    rec['drift_from_prev'][name] = dp
        if not args.no_forward:
            out_ref = run_ref()
            rec['forward'] = dict(
                fused_rms=float(out_ref.pow(2).mean().sqrt()),
                last_stats={k: v for k, v in (fusion.last_stats or {}).items()})
            base = out_ref
            denom = float(base.pow(2).sum()) ** 0.5
            for tag, zero_r2c, zero_i2r in (('no_r2c', True, False),
                                            ('no_i2r', False, True),
                                            ('no_both', True, True)):
                hooks = []
                if zero_r2c:
                    hooks.append(fusion.proj_r2c.register_forward_hook(
                        lambda m, i, o: torch.zeros_like(o)))
                if zero_i2r:
                    hooks.append(fusion.proj_i2r.register_forward_hook(
                        lambda m, i, o: torch.zeros_like(o)))
                try:
                    alt = fusion(img, radar, geo=geo)
                finally:
                    for h in hooks:
                        h.remove()
                rec['forward'][tag] = dict(
                    rel_l2_vs_ref=float((alt - base).pow(2).sum()) ** 0.5 / (denom + 1e-12),
                    fused_rms=float(alt.pow(2).mean().sqrt()))
        rec['seconds'] = time.time() - t0
        report['series'][lab] = rec
        prev_state = cur
        print('[%s] gamma %.4f  |proj_r2c| %.4f (spec %.4f)  |proj_i2r| %.4f (spec %.4f)  '
              'drift_prev(r2c/i2r/offset/level/null) %s' % (
                  lab, rec['gamma'], rec['weights']['proj_r2c']['fro'],
                  rec['weights']['proj_r2c']['spectral'],
                  rec['weights']['proj_i2r']['fro'], rec['weights']['proj_i2r']['spectral'],
                  ' '.join('%.3f' % rec['drift_from_prev'].get(g, {}).get('rel_l2', float('nan'))
                           for g in ('proj_r2c', 'proj_i2r', 'offset_conv', 'level_bias',
                                     'null_head'))), flush=True)
        save()

    report['status'] = 'ok'
    save()
    print('[json] %s' % args.out)


if __name__ == '__main__':
    main()
