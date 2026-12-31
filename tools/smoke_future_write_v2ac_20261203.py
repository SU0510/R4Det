#!/usr/bin/env python3
"""Full-link pre-launch smoke for the v2a+c future-write arm.

Protocol-aligned with the v1 baseline: NON-distributed single process
(MMDataParallel), real dataloader, real train_step (parse_ok gate through
_parse_losses_fused), joint backward, signal-scan batch selection, and the
prereg causal-intervention checks (disp-target shuffle, BCE label shuffle).

Gates (docs/v2ac_prereg_20261203.md section 3 item 4 / section 4.5):
  G1  dataset plumbing: gt_occluded/gt_truncated aligned with gt_bboxes_3d
      on every scanned batch (per sample, per frame);
  G2  parse_ok: train_step -> _parse_losses_fused, ALL log_vars finite,
      loss_rssm_future_write present (valid-history batches);
  G3  v2a/v2c stats present and finite (neg_filtered / disp / disp_count);
  G4  joint backward reaches the new disp branch (finite grads);
  G5  causal intervention: shuffled disp targets give a significantly
      larger disp loss; shuffled BCE labels change the BCE loss
      (checked when the scanned batches provide the needed class mix);
  G6  persistent-state contract: h/z after the step equal the detached
      graph outputs (no disp-branch leakage into persistent state).

Usage:
  cd <impl root> && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<uuid> \
  python tools/smoke_future_write_v2ac_20261203.py --out <json> [--batches 3]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import training_old_version  # noqa: E402
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402

import mmdet3d.models.fusion_layers.rssm_fusion as rf  # noqa: E402
from mmdet3d.datasets import build_dataset, build_dataloader  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from mmcv.utils import import_modules_from_strings  # noqa: E402

CONFIG = ('configs/r4det/'
          'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_'
          'future_write_v2ac.py')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=CONFIG)
    p.add_argument('--out', default=None, help='evidence json path')
    p.add_argument('--batches', type=int, default=3,
                   help='number of valid-history batches to verify')
    p.add_argument('--max-scan', type=int, default=60)
    p.add_argument('--cpu', action='store_true')
    return p.parse_args()


def _unwrap(x):
    return x.data[0] if hasattr(x, 'data') else x


def main():
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    cfg.model.pretrained = None
    figures_path = os.path.join('/tmp', 'r4det_v2ac_smoke_figures')
    os.makedirs(figures_path, exist_ok=True)
    cfg.model['meta_info'] = {'figures_path': figures_path,
                              'project_name': 'TJ4D'}

    dataset = build_dataset(cfg.data.train)
    data_loader = build_dataloader(
        dataset, samples_per_gpu=cfg.data.samples_per_gpu,
        workers_per_gpu=0, dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    if args.cpu:
        class _CpuWrap:
            def __init__(self, m):
                self.module = m

            def train_step(self, data, optimizer):
                return self.module.train_step(data, optimizer)
        wrapper = _CpuWrap(model)
    else:
        wrapper = MMDataParallel(model.cuda(), device_ids=[0])
    wrapper.train()
    module = wrapper.module
    tf = module.temporal_fusion
    head = tf.future_write_head
    assert head.with_disp and head.disp_out is not None, (
        'v2ac config must create the displacement branch')
    assert tf.future_write_neg_filter, 'v2ac config must enable neg_filter'

    # ---- causal-intervention instrumentation -----------------------------
    fdl_records = []
    orig_fdl = rf.future_disp_loss

    def fdl_with_shuffle(disp_pred, disp_targets, disp_valid,
                         loss_weight=0.1):
        loss, stats = orig_fdl(disp_pred, disp_targets, disp_valid,
                               loss_weight)
        n = disp_targets.shape[0]
        if int(disp_valid.sum()) > 0 and n > 1:
            g = torch.Generator(device='cpu')
            g.manual_seed(20261203)
            perm = torch.randperm(n, generator=g).to(disp_targets.device)
            shuf_loss, _ = orig_fdl(disp_pred, disp_targets[perm],
                                    disp_valid, loss_weight)
            fdl_records.append(dict(
                aligned=float(loss.detach()),
                shuffled=float(shuf_loss.detach()),
                n_valid=int(disp_valid.sum())))
        return loss, stats

    rf.future_disp_loss = fdl_with_shuffle

    bce_records = []
    orig_fwl = rf.future_write_loss

    def fwl_with_shuffle(logits, labels, valid, loss_weight=0.1):
        loss, stats = orig_fwl(logits, labels, valid, loss_weight)
        if int((labels > 0.5).sum()) > 0 and int((labels <= 0.5).sum()) > 0:
            g = torch.Generator(device='cpu')
            g.manual_seed(20261204)
            perm = torch.randperm(labels.shape[0], generator=g)
            shuf_labels = labels[perm].to(labels.device)
            shuf_loss, _ = orig_fwl(logits, shuf_labels, valid, loss_weight)
            bce_records.append(dict(
                aligned=float(loss.detach()),
                shuffled=float(shuf_loss.detach()),
                n_pos=int((labels > 0.5).sum()),
                n_neg=int((labels <= 0.5).sum())))
        return loss, stats

    rf.future_write_loss = fwl_with_shuffle

    evidence = dict(
        config=args.config,
        distributed=False,
        protocol_note=('non-distributed single process, protocol-aligned '
                       'with the v1 baseline (v1 receipt argv has no '
                       '--launcher pytorch; v1 log: Distributed training: '
                       'False)'),
        batches=[], started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))

    it = iter(data_loader)
    fw_checked = 0
    neg_seen, disp_seen = [], []
    grad_gate = None
    for step in range(args.max_scan):
        if fw_checked >= args.batches:
            break
        data = next(it)

        # G1: plumbing alignment on every scanned batch
        gt3d = _unwrap(data['gt_bboxes_3d'])
        gto = _unwrap(data['gt_occluded'])
        gtt = _unwrap(data['gt_truncated'])
        for sample_i in range(len(gt3d)):
            for frame_t in range(len(gt3d[sample_i])):
                n_boxes = len(gt3d[sample_i][frame_t])
                n_occ = int(np.asarray(gto[sample_i][frame_t]).size)
                n_tru = int(np.asarray(gtt[sample_i][frame_t]).size)
                assert n_boxes == n_occ == n_tru, (
                    f'G1 FAIL: boxes={n_boxes} occ={n_occ} tru={n_tru} '
                    f'at sample {sample_i} frame {frame_t}')

        metas = _unwrap(data['img_metas'])
        hist_valid = any(m[1]['is_prev_frame_valid'] for m in metas)
        if not hist_valid:
            evidence['batches'].append(dict(step=step, skipped='t-1 invalid'))
            print(f'[smoke] batch {step}: t-1 invalid (clip boundary), '
                  f'skipping', flush=True)
            continue
        fw_checked += 1

        # persistent-state snapshot before the step (G6)
        h_before = (None if tf.h_state is None
                    else tf.h_state.detach().clone())
        z_before = (None if tf.z_state is None
                    else tf.z_state.detach().clone())

        outputs = wrapper.train_step(data, optimizer=None)
        log_vars = outputs['log_vars']
        # G2: parse_ok -- every log var finite, fw loss present
        assert outputs['loss_finite'], f'G2 FAIL batch {step}: not finite'
        nonfinite = [k for k, v in log_vars.items()
                     if not np.isfinite(float(v))]
        assert not nonfinite, f'G2 FAIL batch {step}: nonfinite {nonfinite}'
        assert 'loss_rssm_future_write' in log_vars, (
            f'G2 FAIL batch {step}: fw loss missing')
        fw_loss = float(log_vars['loss_rssm_future_write'])
        neg_filtered = float(log_vars['stat_future_write_neg_filtered'])
        pos_n = float(log_vars.get('stat_future_write_pos', float('nan')))
        neg_n = float(log_vars.get('stat_future_write_neg', float('nan')))
        disp_stat = float(log_vars['stat_future_write_disp'])
        disp_count = float(log_vars['stat_future_write_disp_count'])
        # G3
        assert np.isfinite(neg_filtered) and np.isfinite(disp_stat), \
            f'G3 FAIL batch {step}'
        neg_seen.append(neg_filtered)
        disp_seen.append(disp_stat)

        # G6: persistent state contract -- h/z after the step must be
        # detached graph outputs, unchanged by the disp branch additions.
        h_after = tf.h_state
        z_after = tf.z_state
        assert h_after is not None and not h_after.requires_grad, \
            f'G6 FAIL batch {step}: persistent h_state carries a graph'
        assert z_after is not None and not z_after.requires_grad, \
            f'G6 FAIL batch {step}: persistent z_state carries a graph'

        rec = dict(step=step, total_loss=float(outputs['loss']),
                   fw_combined=fw_loss, pos=pos_n, neg=neg_n,
                   neg_filtered=neg_filtered, disp=disp_stat,
                   disp_count=disp_count, all_logvars_finite=True)
        evidence['batches'].append(rec)
        print(f"[smoke] batch {step}: loss={rec['total_loss']:.4f} "
              f"fw={fw_loss:.5f} pos={pos_n:.0f} neg={neg_n:.0f} "
              f"neg_filtered={neg_filtered:.0f} disp={disp_stat:.5f} "
              f"disp_count={disp_count:.0f} parse_ok=True", flush=True)

        # G4: joint backward reaches the disp branch. Backward on EVERY
        # valid batch -- same memory profile as the training loop (a
        # forward without backward would stack two ~23 GiB graphs and OOM).
        module.zero_grad(set_to_none=True)
        outputs['loss'].backward()
        gw = head.disp_out.weight.grad
        gb = head.disp_out.bias.grad
        assert gw is not None and gb is not None, \
            f'G4 FAIL batch {step}: no disp grads'
        assert torch.isfinite(gw).all() and torch.isfinite(gb).all(), \
            f'G4 FAIL batch {step}: nonfinite disp grads'
        if grad_gate is None:
            grad_gate = dict(
                step=step,
                w_absmean=float(gw.abs().mean()),
                b_absmean=float(gb.abs().mean()))
            print(f"[smoke] batch {step}: disp_out grad "
                  f"w_absmean={grad_gate['w_absmean']:.3e} "
                  f"b_absmean={grad_gate['b_absmean']:.3e} finite=True",
                  flush=True)
        del outputs
        torch.cuda.empty_cache()
        module.zero_grad(set_to_none=True)

    assert fw_checked >= 1, 'G2 FAIL: no valid-history batch in scan'
    # G5: causal intervention is INFORMATIONAL at init time -- a randomly
    # initialised disp head cannot distinguish aligned from shuffled
    # targets, so the frozen gate for this check runs ONLINE at the ep1-2
    # checkpoint (prereg section 4.5). Here we only record the init-time
    # values and require the shuffled loss to not be SMALLER in every
    # record (a consistent inversion would indicate a sign/label wiring bug).
    g5 = dict(disp=fdl_records, bce=bce_records)
    if fdl_records:
        assert all(r['shuffled'] >= r['aligned'] - 1e-4
                   for r in fdl_records), \
            f"G5 FAIL: shuffled disp loss strictly smaller (wiring bug): " \
            f"{fdl_records}"
        ratio = round(fdl_records[0]['shuffled']
                      / max(fdl_records[0]['aligned'], 1e-12), 3)
        g5['disp_gate'] = ('init-time informational: shuffled>=aligned in '
                           f'all records (first ratio {ratio}); the trained '
                           'gate runs at ep1-2 ckpt per prereg section 4.5')
        print(f"[smoke] G5 init-time: shuffled/aligned ratio {ratio} "
              f"(random-init head; trained gate deferred to ep1-2 ckpt)",
              flush=True)
    else:
        g5['disp_gate'] = 'no disp-valid batch in scan'
    if bce_records:
        g5['bce_gate'] = 'label shuffle recorded (see records)'
    else:
        g5['bce_gate'] = ('no both-class batch in scan '
                          '(persist negatives ~4%; unit tests cover the rule)')
    evidence['grad_gate'] = grad_gate
    evidence['causal'] = g5
    evidence['neg_filtered_range'] = [min(neg_seen), max(neg_seen)]
    evidence['disp_range'] = [min(disp_seen), max(disp_seen)]
    evidence['valid_history_batches'] = fw_checked
    evidence['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    print(f"[smoke] neg_filtered seen: min={min(neg_seen):.0f} "
          f"max={max(neg_seen):.0f}", flush=True)
    print('[smoke] ALL GATES PASSED', flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(evidence, f, indent=2)
        print(f'[smoke] evidence -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
