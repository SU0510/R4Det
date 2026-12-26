#!/usr/bin/env python
"""Head temporal-consumption probe (spec: docs/head_temporal_consumption_probe_spec.md).

Read-only counterfactual probe on a trained trunk checkpoint:
  A = normal val forward (full temporal fusion)
  B = bypass: fusion output replaced by the current-frame feat (head sees no
      temporal contribution; state h/z still rolls normally)
Paired dAP = B - A decides whether the detection head consumes the RSSM
temporal output (gate for a proposed native RSSM dense pretraining).

Monkeypatch only (spec S9): wraps model.temporal_fusion.forward in the probe
process; nothing is committed into model code.  Run with bs=1 on the standard
val set; per-call temporal-residual magnitude ratio ||out-feat||/||feat|| is
recorded as auxiliary readout.

Usage:
  python tools/probe_head_temporal_consumption_20261216.py \
      --mode smoke|a|b --config <cfg> --ckpt <ckpt> --out <json>
"""
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

# offline-eval rule (docs/training_runs_full.md S313): legacy box3d structs
# must be active BEFORE dataset/structure modules import.
import training_old_version  # noqa: E402
training_old_version.use_old_version()

torch.set_num_threads(4)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


class FusionProbe:
    """Wraps temporal_fusion.forward; measures residual, optionally bypasses."""

    def __init__(self, fusion):
        self.fusion = fusion
        self.orig_forward = fusion.forward
        self.bypass = False
        self.noise_matched = False
        self.n_calls = 0
        self.n_bypass = 0
        self.ratios = []          # ||out-feat||_F / ||feat||_F per call
        self.resid_norms = []
        self.feat_norms = []
        self.h_seen = []          # h_t snapshots for state-rolling check
        self.z_seen = []
        self.t_start = time.time()

    def install(self):
        fusion = self.fusion
        probe = self

        def patched(feat, *args, **kwargs):
            out = probe.orig_forward(feat, *args, **kwargs)
            probe.n_calls += 1
            out0 = out[0]
            resid = out0 - feat
            fn = float(feat.norm().item())
            rn = float(resid.norm().item())
            probe.feat_norms.append(fn)
            probe.resid_norms.append(rn)
            probe.ratios.append(rn / max(fn, 1e-12))
            probe.h_seen.append(out[3].detach().clone())
            probe.z_seen.append(out[4].detach().clone())
            if len(probe.h_seen) > 2:
                probe.h_seen.pop(0)
                probe.z_seen.pop(0)
            if probe.bypass:
                # spec S4: B output must BE the current-frame feat, bitwise.
                # Replacement is by construction (identity); count it so the
                # summary can assert the bypass actually fired every call.
                probe.n_bypass += 1
                out = (feat,) + tuple(out[1:])
                assert out[0] is feat
            elif probe.noise_matched:
                # B-prime control (user-approved 2026-12-16): keep the residual
                # AMPLITUDE distribution, destroy its spatial CONTENT.  Replace
                # (out0 - feat) with per-frame per-channel mean + std * white
                # noise.  dAP(B') ~ dAP(B)  => drop was distribution shift, not
                # temporal content.  dAP(B') ~ 0 << dAP(B) => content matters.
                probe.n_bypass += 1
                resid = out0 - feat
                mu = resid.mean(dim=(2, 3), keepdim=True)
                sd = resid.std(dim=(2, 3), keepdim=True)
                matched = mu + torch.randn_like(resid) * sd
                out = (feat + matched,) + tuple(out[1:])
            if probe.n_calls % 200 == 0:
                rate = probe.n_calls / (time.time() - probe.t_start)
                print(f'[probe] fusion calls={probe.n_calls} '
                      f'rate={rate:.2f}/s elapsed={time.time()-probe.t_start:.0f}s',
                      flush=True)
            return out

        fusion.forward = patched

    def uninstall(self):
        self.fusion.forward = self.orig_forward


def run_pass(mode, cfg_path, ckpt_path, out_path, max_batches=None):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmdet3d.apis import single_gpu_test
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(cfg_path)
    # replicate train_vod.py:174 -- R4Det.__init__ requires meta_info
    project = os.path.splitext(os.path.basename(cfg_path))[0]
    figures_path = os.path.join('/tmp', 'head_temporal_probe_figures')
    os.makedirs(figures_path, exist_ok=True)
    cfg.model.update(meta_info={'figures_path': figures_path,
                                'project_name': project})
    model = build_model(cfg.model,
                        train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, f'missing keys: {missing[:5]}'
    print(f'[probe] ckpt loaded: missing={len(missing)} '
          f'unexpected={len(unexpected)} ({[k for k in unexpected[:5]]})',
          flush=True)
    model = model.cuda().eval()

    probe = FusionProbe(model.temporal_fusion)
    probe.bypass = (mode == 'b')
    probe.noise_matched = (mode == 'bprime')
    probe.install()

    dataset = build_dataset(cfg.data.val, dict(test_mode=True))
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2,
                              dist=False, shuffle=False)
    if max_batches is not None:
        from torch.utils.data import Subset
        idx = list(range(min(max_batches, len(dataset))))
        dataset = Subset(dataset, idx)
        loader = build_dataloader(dataset, samples_per_gpu=1,
                                  workers_per_gpu=2, dist=False,
                                  shuffle=False)
    wrapped = MMDataParallel(model, device_ids=[0])

    print(f'[probe] mode={mode} frames={len(dataset)} '
          f'ckpt_sha={sha256(ckpt_path)[:12]}', flush=True)
    t0 = time.time()
    results = single_gpu_test(wrapped, loader)
    t_val = time.time() - t0
    print(f'[probe] forward done in {t_val/60:.1f} min', flush=True)

    probe.uninstall()
    if max_batches is not None:
        # smoke: no AP (3 frames vs full GT would mismatch); verify result
        # structure, finiteness and non-empty detections instead.
        n_boxes = sum(len(r['pts_bbox']['scores_3d']) for r in results)
        all_finite = all(
            bool(torch.isfinite(r['pts_bbox']['scores_3d']).all())
            for r in results if len(r['pts_bbox']['scores_3d']))
        print(f'[probe][SMOKE] frames={len(results)} total_boxes={n_boxes} '
              f'finite={all_finite}', flush=True)
        assert len(results) == max_batches
        summary = dict(mode=mode, noise_matched=probe.noise_matched, smoke=True, frames=len(results),
                       total_boxes=int(n_boxes), finite=bool(all_finite),
                       fusion_calls=probe.n_calls,
                       bypass_calls=probe.n_bypass,
                       state_rolls=bool(
                           len(probe.h_seen) == 2 and
                           not torch.equal(probe.h_seen[0], probe.h_seen[1]) and
                           not torch.equal(probe.z_seen[0], probe.z_seen[1])),
                       residual_ratio_mean=float(np.mean(probe.ratios)),
                       residual_norm_mean=float(np.mean(probe.resid_norms)),
                       feat_norm_mean=float(np.mean(probe.feat_norms)))
        with open(out_path, 'w') as f:
            json.dump(summary, f, indent=2, sort_keys=True)
        print('[probe] SMOKE ' + json.dumps(summary, sort_keys=True),
              flush=True)
        return summary

    eval_res = dataset.evaluate(results, logger='print')

    h_roll = bool(probe.h_seen[-1] is not None and len(probe.h_seen) == 2 and
                  not torch.equal(probe.h_seen[0], probe.h_seen[1]))
    summary = dict(
        mode=mode,
        ckpt=ckpt_path,
        ckpt_sha256=sha256(ckpt_path),
        config=cfg_path,
        frames=len(dataset),
        val_forward_minutes=t_val / 60.0,
        fusion_calls=probe.n_calls,
        bypass_calls=probe.n_bypass,
        bypass_covers_all=(probe.n_bypass == probe.n_calls),
        state_rolls=(h_roll and
                     not torch.equal(probe.z_seen[0], probe.z_seen[1])),
        residual_ratio_mean=float(np.mean(probe.ratios)),
        residual_ratio_median=float(np.median(probe.ratios)),
        residual_norm_mean=float(np.mean(probe.resid_norms)),
        feat_norm_mean=float(np.mean(probe.feat_norms)),
        eval={k: float(v) for k, v in eval_res.items()
              if isinstance(v, (int, float))},
    )
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print('[probe] SUMMARY ' + json.dumps(
        {k: v for k, v in summary.items()
         if k in ('mode', 'frames', 'fusion_calls', 'state_rolls',
                  'residual_ratio_mean')}, sort_keys=True), flush=True)
    for k, v in sorted(summary['eval'].items()):
        if 'moderate' in k.lower() or 'Overall' in k:
            print(f'[probe] {k}: {v}', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('smoke', 'a', 'b', 'bprime'), required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--max-batches', type=int, default=None)
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run_pass(a.mode, a.config, a.ckpt, a.out, max_batches=a.max_batches)


if __name__ == '__main__':
    main()
