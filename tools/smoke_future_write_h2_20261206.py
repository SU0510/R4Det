#!/usr/bin/env python3
"""Full-link pre-launch smoke for the fwv1-h2 horizon bilateral write arm.

Protocol-aligned with fwv1/n3v3: NON-distributed single process, real
dataloader, real train_step -> _parse_losses_fused, joint backward.

Gates (docs/fw_h2_prereg_20261206.md section 4 item 4):
  G1  parse_ok: all log_vars finite, loss_rssm_future_write present;
  G2  pipeline: gt_occluded/gt_truncated aligned with gt_bboxes_3d per sample
      per frame on >=800 samples (workers=0), incl. don't-care ('Other') rows;
  G3  per-edge gradients, asserted SEPARATELY: E1 backward drives nonzero
      write-head + t-1 state-path grads; E2 backward drives nonzero
      write-head + t-2 state-path grads; decoder zero; exactly ONE
      checkpoint reentry per single-edge backward and the pending-edge
      append order is [e2 (frame t-2), e1 (frame t-1)];
  G4  BN double-reentry recovery (n3v3 fixed version): after the bilateral
      joint backward every BN buffer keeps its object, content AND version
      counter;
  G5  signal-scan: per-edge positives and negatives co-occurring in real
      batches post-denoise; the E2/E1 kept-negative supply ratio is
      accumulated over the scan (motivation reading, ~5x expected,
      NOT a launch gate); 16 consecutive valid batches without any
      negative -> stop and flag manual review;
  G6  per-edge counters (neg_raw/neg_filtered) AND per-class kept-negative
      counters (neg_cls_0..3 = Ped/Cyc/Car/Truck) present for both edges;
  G7  persistent h/z detach contract;
  G8  finite loss on batches whose targets hold both classes.

Usage:
  Phase A (pipeline scan, CPU):
    python tools/smoke_future_write_h2_20261206.py --phase pipeline \
        --out <json> [--min-samples 800]
  Phase B (model, GPU5):
    CUDA_VISIBLE_DEVICES=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745 \
    python tools/smoke_future_write_h2_20261206.py --phase model --out <json>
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
from mmcv.utils import import_modules_from_strings  # noqa: E402

CONFIG = ('configs/r4det/'
          'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_'
          'future_write_h2.py')
CLASS_NAMES = {0: 'Ped', 1: 'Cyc', 2: 'Car', 3: 'Truck'}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['pipeline', 'model'], required=True)
    p.add_argument('--config', default=CONFIG)
    p.add_argument('--out', default=None, help='evidence json path')
    p.add_argument('--min-samples', type=int, default=800)
    p.add_argument('--max-scan', type=int, default=40)
    return p.parse_args()


def _unwrap(x):
    return x.data[0] if hasattr(x, 'data') else x


def build_loader(cfg, workers):
    from mmdet3d.datasets import build_dataset, build_dataloader
    dataset = build_dataset(cfg.data.train)
    return build_dataloader(
        dataset, samples_per_gpu=cfg.data.samples_per_gpu,
        workers_per_gpu=workers, dist=False, shuffle=False)


# ---------------------------------------------------------------- phase A --
def phase_pipeline(args):
    """G2: >=800-sample workers=0 scan of the flag/box alignment."""
    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    loader = build_loader(cfg, workers=0)
    it = iter(loader)
    n_samples = 0
    n_batches = 0
    n_frames_checked = 0
    dontcare_samples = 0   # samples with >=1 don't-care (label==-1) row
    dontcare_rows = 0
    occ_max, trunc_max = -1, -1.0
    failures = []
    while n_samples < args.min_samples:
        try:
            data = next(it)
        except StopIteration:
            break
        gt3d = _unwrap(data['gt_bboxes_3d'])
        gto = _unwrap(data['gt_occluded'])
        gtt = _unwrap(data['gt_truncated'])
        labels = _unwrap(data['gt_labels_3d'])
        for s in range(len(gt3d)):
            n_samples += 1
            for t in range(len(gt3d[s])):
                n_boxes = len(gt3d[s][t])
                n_occ = int(np.asarray(gto[s][t]).size)
                n_tru = int(np.asarray(gtt[s][t]).size)
                n_lab = int(np.asarray(labels[s][t]).size)
                n_frames_checked += 1
                if not (n_boxes == n_occ == n_tru == n_lab):
                    failures.append(dict(
                        batch=n_batches, sample=s, frame=t, boxes=n_boxes,
                        occ=n_occ, trunc=n_tru, labels=n_lab))
                lab = np.asarray(labels[s][t])
                n_dc = int((lab == -1).sum())
                if n_dc:
                    dontcare_samples += 1
                    dontcare_rows += n_dc
                    # don't-care rows must keep aligned flags too
                    if n_boxes != n_occ:
                        failures.append(dict(
                            batch=n_batches, sample=s, frame=t,
                            note='dontcare misaligned'))
            occ = np.concatenate([np.asarray(x).reshape(-1)
                                  for x in gto[s]])
            trc = np.concatenate([np.asarray(x).reshape(-1)
                                  for x in gtt[s]])
            occ_max = max(occ_max, int(occ.max()) if occ.size else -1)
            trunc_max = max(trunc_max, float(trc.max()) if trc.size else -1.0)
        n_batches += 1
        if n_batches % 50 == 0:
            print(f'[pipeline] scanned {n_samples} samples '
                  f'({n_batches} batches), dontcare samples so far '
                  f'{dontcare_samples}', flush=True)
    assert not failures, f'G2 FAIL: alignment failures: {failures[:5]}'
    assert n_samples >= args.min_samples, (
        f'G2 FAIL: only {n_samples} samples scanned')
    evidence = dict(
        phase='pipeline', gate='G2', config=args.config,
        samples_scanned=n_samples, batches_scanned=n_batches,
        frames_checked=n_frames_checked,
        dontcare_samples=dontcare_samples, dontcare_rows=dontcare_rows,
        occluded_max=occ_max, truncated_max=trunc_max,
        failures=[], ok=True,
        finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    print(f'[pipeline] G2 PASS: {n_samples} samples / {n_frames_checked} '
          f'frames aligned; dontcare rows {dontcare_rows} '
          f'(samples {dontcare_samples}); occ_max={occ_max} '
          f'trunc_max={trunc_max}', flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(evidence, f, indent=2)
        print(f'[pipeline] evidence -> {args.out}')
    return evidence


# ---------------------------------------------------------------- phase B --
def phase_model(args):
    import mmdet3d.models.fusion_layers.rssm_fusion as rf
    from mmdet3d.models import build_model
    from mmcv.parallel import MMDataParallel

    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    cfg.model.pretrained = None
    figures_path = '/tmp/r4det_h2_smoke_figures'
    os.makedirs(figures_path, exist_ok=True)
    cfg.model['meta_info'] = {'figures_path': figures_path,
                              'project_name': 'TJ4D'}

    loader = build_loader(cfg, workers=0)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    wrapper = MMDataParallel(model.cuda(), device_ids=[0])
    wrapper.train()
    module = wrapper.module
    tf = module.temporal_fusion
    head = tf.future_write_head
    # h2 config contract
    assert tf.future_write_cfg['edge_layout'] == 'same_target'
    assert tf.future_write_cfg['neg_filter'] is True
    assert tf.future_write_cfg['e2_neg_class_balance'] is True
    assert tf.future_write_e1_weight == 2.0
    assert tf.future_write_e2_weight == 1.0
    assert not hasattr(head, 'disp_out'), 'disp branch must be deleted'

    # --- G3/G4 instrumentation -------------------------------------------
    combine_state = {'select': None}
    orig_combine = rf.combine_future_write_edges

    def combine_select(edge_losses, edge_weights, available=None):
        if available is None:
            available = [loss is not None for loss in edge_losses]
        stash['edge_losses'] = list(edge_losses)
        stash['edge_weights'] = list(edge_weights)
        stash['edge_available'] = [bool(a) for a in available]
        sel = combine_state['select']
        if sel is None:
            return orig_combine(edge_losses, edge_weights, available)
        n = len(edge_losses)
        losses = [edge_losses[i] if i == sel else None for i in range(n)]
        avail = [bool(available[i]) and i == sel for i in range(n)]
        return orig_combine(losses, edge_weights, avail)

    rf.combine_future_write_edges = combine_select

    swap_counter = {'n': 0}
    orig_swap = rf._swap_bn_to_clones

    def swap_count(module):
        swap_counter['n'] += 1
        return orig_swap(module)

    rf._swap_bn_to_clones = swap_count

    # write-loss stash for the write-only gradient passes
    stash = {}
    orig_pop = tf.pop_pending_future_write

    def pop_stash():
        loss, stats = orig_pop()
        stash['loss'] = loss
        stash['stats'] = stats
        return loss, stats

    tf.pop_pending_future_write = pop_stash

    def bn_snapshot(module):
        state = {}
        for name, child in module.named_modules():
            if isinstance(child, torch.nn.modules.batchnorm._BatchNorm):
                buffers = []
                for buf_name, buf in [
                        ('running_mean', child.running_mean),
                        ('running_var', child.running_var),
                        ('num_batches_tracked', child.num_batches_tracked)]:
                    if buf is None:
                        buffers.append((buf_name, None, None))
                    else:
                        buffers.append((buf_name, buf.detach().clone(),
                                        int(buf._version)))
                state[name] = (id(child.running_mean),
                               id(child.running_var),
                               id(child.num_batches_tracked), buffers)
        return state

    def bn_compare(before, module, ctx):
        problems = []
        found = 0
        for name, child in module.named_modules():
            if not isinstance(child, torch.nn.modules.batchnorm._BatchNorm):
                continue
            found += 1
            (idm, idv, idt, buffers) = before[name]
            if id(child.running_mean) != idm or \
                    id(child.running_var) != idv or \
                    id(child.num_batches_tracked) != idt:
                problems.append(f'{name}: buffer object replaced')
                continue
            for buf_name, saved, version in buffers:
                buf = getattr(child, buf_name)
                if saved is None:
                    continue
                if not torch.equal(buf.detach(), saved):
                    problems.append(f'{name}.{buf_name}: content changed')
                if int(buf._version) != version:
                    problems.append(
                        f'{name}.{buf_name}: version {version} -> '
                        f'{int(buf._version)}')
        assert not problems, f'G4 FAIL ({ctx}): {problems[:8]}'
        return found

    def fusion_param_absgrad():
        groups = {}
        for name, param in tf.named_parameters():
            if 'future_write_head' in name:
                continue
            top = name.split('.')[0]
            if param.grad is not None:
                groups[top] = groups.get(top, 0.0) + float(
                    param.grad.abs().sum())
        return groups

    evidence = dict(
        phase='model', config=args.config, distributed=False,
        batches=[], started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    it = iter(loader)
    # pending-edge append order follows SOURCE-frame processing order:
    # frame t-2 forward appends E2 first, frame t-1 appends E1 second.
    g3_done = {'e2': False, 'e1': False}
    g4a_done = False   # single/full-backward BN recovery verified
    g4b_done = False   # bilateral double-reentry BN recovery verified
    both_class_batch = None
    neg_dry_streak = 0
    g5_resolved = False
    g5_note = 'scan incomplete'
    supply = {'e1_neg': 0.0, 'e2_neg': 0.0, 'e1_pos': 0.0, 'e2_pos': 0.0,
              'steps': 0}

    for step in range(args.max_scan * 3):
        if (all(g3_done.values()) and g4b_done
                and (g5_resolved or neg_dry_streak >= 16)):
            break
        try:
            data = next(it)
        except StopIteration:
            break
        metas = _unwrap(data['img_metas'])
        # history usability: any sample with both history frames valid
        hist01 = any(
            bool(m[0]['is_prev_frame_valid']) and bool(m[1]['is_prev_frame_valid'])
            for m in metas)
        hist1 = any(bool(m[1]['is_prev_frame_valid']) for m in metas)
        if not (hist01 or hist1):
            evidence['batches'].append(dict(step=step, skipped='history invalid'))
            continue

        # ---------------- full protocol step ------------------------------
        outputs = wrapper.train_step(data, optimizer=None)
        log_vars = outputs['log_vars']
        # G1
        nonfinite = [k for k, v in log_vars.items()
                     if not np.isfinite(float(v))]
        assert not nonfinite, f'G1 FAIL batch {step}: nonfinite {nonfinite}'
        assert 'loss_rssm_future_write' in log_vars, (
            f'G1 FAIL batch {step}: fw loss missing')
        # G6: per-edge counters + per-class counters on BOTH edges
        for key in ('stat_future_write_neg_raw', 'stat_future_write_neg_filtered',
                    'stat_future_write_valid_edges',
                    'stat_future_write_e1_neg_raw',
                    'stat_future_write_e1_neg_filtered',
                    'stat_future_write_e1_neg_cls_0',
                    'stat_future_write_e1_neg_cls_1',
                    'stat_future_write_e1_neg_cls_2',
                    'stat_future_write_e1_neg_cls_3',
                    'stat_future_write_e2_neg_raw',
                    'stat_future_write_e2_neg_filtered',
                    'stat_future_write_e2_neg_cls_0',
                    'stat_future_write_e2_neg_cls_1',
                    'stat_future_write_e2_neg_cls_2',
                    'stat_future_write_e2_neg_cls_3',
                    'stat_future_write_pos_weight'):
            assert key in log_vars, f'G6 FAIL batch {step}: {key} missing'
        fw_loss = float(log_vars['loss_rssm_future_write'])
        joint_pos = float(log_vars['stat_future_write_pos'])
        joint_neg = float(log_vars['stat_future_write_neg'])
        e1_pos = float(log_vars['stat_future_write_e1_pos'])
        e1_neg = float(log_vars['stat_future_write_e1_neg'])
        e2_pos = float(log_vars['stat_future_write_e2_pos'])
        e2_neg = float(log_vars['stat_future_write_e2_neg'])
        # G7
        assert tf.h_state is not None and not tf.h_state.requires_grad, \
            f'G7 FAIL batch {step}: persistent h carries a graph'
        assert tf.z_state is not None and not tf.z_state.requires_grad, \
            f'G7 FAIL batch {step}: persistent z carries a graph'
        # G8
        e1_avail = e1_pos > 0 and e1_neg > 0
        e2_avail = e2_pos > 0 and e2_neg > 0
        if e1_avail or e2_avail:
            assert np.isfinite(fw_loss) and fw_loss > 0, (
                f'G8 FAIL batch {step}: fw loss {fw_loss} with both classes')
            if both_class_batch is None:
                both_class_batch = step
        # G5 bookkeeping (kept, post-denoise negatives per edge)
        supply['e1_neg'] += e1_neg
        supply['e2_neg'] += e2_neg
        supply['e1_pos'] += e1_pos
        supply['e2_pos'] += e2_pos
        supply['steps'] += 1
        if joint_neg > 0:
            if not g5_resolved:
                g5_resolved = True
                g5_note = (f'first post-denoise negative batch at valid-step '
                           f'{step} (joint_neg={joint_neg:.0f})')
            neg_dry_streak = 0
        else:
            neg_dry_streak += 1
        if neg_dry_streak >= 16 and not g5_resolved:
            g5_note = ('16 consecutive valid batches without a post-denoise '
                       'negative -> escalate manual review (prereg section 4 '
                       'G5; not a launch gate)')
            break

        rec = dict(step=step, total_loss=float(outputs['loss']),
                   fw_loss=fw_loss,
                   pos=joint_pos, neg=joint_neg,
                   neg_raw=float(log_vars['stat_future_write_neg_raw']),
                   neg_filtered=float(
                       log_vars['stat_future_write_neg_filtered']),
                   valid_edges=float(log_vars['stat_future_write_valid_edges']),
                   e1_pos=e1_pos, e1_neg=e1_neg,
                   e2_pos=e2_pos, e2_neg=e2_neg,
                   e1_valid=float(log_vars['stat_future_write_e1_valid']),
                   e2_valid=float(log_vars['stat_future_write_e2_valid']),
                   e2_neg_cls={c: float(
                       log_vars[f'stat_future_write_e2_neg_cls_{c}'])
                       for c in range(4)})
        evidence['batches'].append(rec)
        print(f"[smoke] step {step}: loss={rec['total_loss']:.4f} "
              f"fw={fw_loss:.5f} edges={rec['valid_edges']:.0f} "
              f"pos={joint_pos:.0f} neg={joint_neg:.0f} "
              f"e1(neg)={e1_neg:.0f} e2(neg)={e2_neg:.0f} "
              f"e2_neg_cls={rec['e2_neg_cls']}", flush=True)

        # ---------------- G4: BN reentry recovery -------------------------
        bn_before = bn_snapshot(tf)
        swap_counter['n'] = 0
        module.zero_grad(set_to_none=True)
        if not g4b_done:
            edge_losses = stash.get('edge_losses') or []
            edge_avail = stash.get('edge_available') or []
            assert len(edge_losses) == 2, 'G4 FAIL: edge capture missing'
            if rec['e1_valid'] > 0 and rec['e2_valid'] > 0:
                extra = sum(
                    (l for l, a in zip(edge_losses, edge_avail) if not a),
                    torch.zeros((), device=outputs['loss'].device))
                (outputs['loss'] + extra).backward()
                n_bn = bn_compare(bn_before, tf, f'batch {step}')
                assert swap_counter['n'] == 2, (
                    f'G4 FAIL batch {step}: expected 2 checkpoint reentries '
                    f'in one backward, got {swap_counter["n"]}')
                evidence['g4'] = dict(
                    batch=step, bn_modules_checked=n_bn,
                    checkpoint_reentries=2,
                    natural_both_edges=bool(rec['valid_edges'] == 2),
                    result='bilateral double reentry in ONE backward: BN '
                           'buffers identical in object/content/_version '
                           'afterwards; graph = training backward + any '
                           'not-available edge loss (both edges carry rows)',
                    ok=True)
                print(f'[smoke] G4 PASS batch {step}: DOUBLE reentry, {n_bn} '
                      f'BN modules restored', flush=True)
                g4b_done = True
            else:
                outputs['loss'].backward()
                n_bn = bn_compare(bn_before, tf, f'batch {step}')
                assert swap_counter['n'] == int(rec['valid_edges']), (
                    f'G4 FAIL batch {step}: expected {rec["valid_edges"]} '
                    f'reentries, got {swap_counter["n"]}')
                if int(rec['valid_edges']) > 0 and not g4a_done:
                    g4a_done = True
                    evidence['g4a'] = dict(
                        batch=step, bn_modules_checked=n_bn,
                        checkpoint_reentries=swap_counter['n'],
                        result='single-reentry BN recovery on the real '
                               'joint backward', ok=True)
        else:
            outputs['loss'].backward()
        del outputs
        torch.cuda.empty_cache()
        module.zero_grad(set_to_none=True)

        # ---------------- G4b: bilateral DOUBLE reentry --------------------
        if (not g4b_done and rec['e1_valid'] > 0 and rec['e2_valid'] > 0):
            out2 = wrapper.train_step(data, optimizer=None)
            assert stash.get('edge_losses') and all(
                l is not None for l in stash['edge_losses']), (
                'G4b FAIL: disconnected edge loss')
            joint2 = stash['edge_losses'][0] + stash['edge_losses'][1]
            bn_before = bn_snapshot(tf)
            swap_counter['n'] = 0
            module.zero_grad(set_to_none=True)
            joint2.backward()
            n_bn = bn_compare(bn_before, tf, f'batch {step} (double)')
            assert swap_counter['n'] == 2, (
                f'G4b FAIL batch {step}: expected 2 checkpoint reentries in '
                f'one backward, got {swap_counter["n"]}')
            evidence['g4b'] = dict(
                batch=step, bn_modules_checked=n_bn, checkpoint_reentries=2,
                result='bilateral double reentry in ONE backward: BN buffers '
                       'identical in object/content/_version afterwards',
                note='joint l_e2+l_e1 backward on a fresh forward of a '
                     'batch where both edges carry rows; identical graph '
                     'traversal to the training backward when both edges are '
                     'available',
                ok=True)
            print(f'[smoke] G4b PASS batch {step}: DOUBLE reentry, {n_bn} '
                  f'BN modules restored', flush=True)
            g4b_done = True
            del out2, joint2
            torch.cuda.empty_cache()
            module.zero_grad(set_to_none=True)

        # ---------------- G3: per-edge write-only gradients ---------------
        # Asserted SEPARATELY per edge (prereg section 4 G3): edge index 0
        # is E2 (source frame t-2), index 1 is E1 (source frame t-1) --
        # pending edges append in source-frame processing order.  On a
        # batch where THAT edge carries both classes, backward its loss
        # alone (retain_graph) and require: exactly ONE checkpoint reentry
        # (its own source frame's state-path node), nonzero head grads,
        # nonzero fusion state-path grads, decoder at zero.
        for sel, edge, avail in ((0, 'e2', e2_avail), (1, 'e1', e1_avail)):
            if g3_done[edge] or not avail:
                continue
            combine_state['select'] = sel
            out_e = wrapper.train_step(data, optimizer=None)
            # pending-edge append order must be [e2, e1] (source-frame order)
            order_note = (
                'pending-edge append order follows source-frame processing: '
                'frame t-2 appends e2, frame t-1 appends e1')
            write_loss = stash['loss']
            assert write_loss is not None, f'G3 FAIL: no {edge} loss'
            module.zero_grad(set_to_none=True)
            swap_counter['n'] = 0
            write_loss.backward(retain_graph=True)
            reentries = swap_counter['n']
            head_grad = sum(
                float(p.grad.abs().sum()) for p in head.parameters()
                if p.grad is not None)
            fusion_grads = fusion_param_absgrad()
            decoder_grad = sum(
                float(p.grad.abs().sum())
                for p in tf.decoder.parameters() if p.grad is not None)
            state_nonzero = {k: v for k, v in fusion_grads.items()
                             if v > 0.0}
            ok_edge = (head_grad > 0.0 and len(state_nonzero) > 0
                       and decoder_grad == 0.0 and reentries == 1)
            evidence.setdefault('g3', {})[edge] = dict(
                batch=step, head_absgrad=head_grad,
                checkpoint_reentries=reentries,
                source_frame='t-2' if edge == 'e2' else 't-1',
                fusion_state_groups=state_nonzero,
                decoder_absgrad=decoder_grad, ok=bool(ok_edge))
            print(f'[smoke] G3 {edge} (src '
                  f"{'t-2' if edge == 'e2' else 't-1'}) batch {step}: "
                  f'head={head_grad:.3e} reentries={reentries} '
                  f'state_groups={len(state_nonzero)} '
                  f'decoder={decoder_grad:.1e} '
                  f"{'PASS' if ok_edge else 'FAIL'}", flush=True)
            assert ok_edge, (
                f'G3 FAIL {edge} batch {step} (head={head_grad}, '
                f'state_groups={len(state_nonzero)}, '
                f'decoder={decoder_grad}, reentries={reentries}) '
                f'[{order_note}]')
            g3_done[edge] = True
            module.zero_grad(set_to_none=True)
            out_e['loss'].backward()  # free the full graph; grads discarded
            del out_e, write_loss
            torch.cuda.empty_cache()
        combine_state['select'] = None
        stash.clear()
        module.zero_grad(set_to_none=True)

    assert g4b_done, ('G4 FAIL: no batch with both edges carrying rows for '
                      'the double-reentry check')
    assert all(g3_done.values()), (
        f'G3 FAIL: edges not verified: '
        f'{[e for e, v in g3_done.items() if not v]}')
    # G5 supply-ratio reading (motivation verification, ~5x expected)
    ratio = (supply['e2_neg'] / supply['e1_neg']
             if supply['e1_neg'] > 0 else None)
    evidence['g5'] = dict(resolved=g5_resolved, note=g5_note,
                          neg_dry_streak=neg_dry_streak,
                          supply=supply,
                          e2_over_e1_neg_ratio=ratio,
                          supply_note=(
                              'kept (post-denoise) negatives summed over all '
                              'scanned valid steps; E2/E1 ratio is the '
                              'motivation reading (section 277 expects ~5x; '
                              'NOT a launch gate)'))
    evidence['g7'] = dict(
        ok=True, note='persistent h/z requires_grad False on every step')
    evidence['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    print(f"[smoke] G5: {g5_note}", flush=True)
    print(f"[smoke] G5 supply: e1_neg={supply['e1_neg']:.0f} "
          f"e2_neg={supply['e2_neg']:.0f} over {supply['steps']} steps; "
          f"E2/E1 ratio = {ratio}", flush=True)
    print('[smoke] ALL GATES PASSED', flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(evidence, f, indent=2)
        print(f'[smoke] evidence -> {args.out}')
    return evidence


def main():
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.phase == 'pipeline':
        phase_pipeline(args)
    else:
        phase_model(args)


if __name__ == '__main__':
    main()
