#!/usr/bin/env python3
"""CPU-only, no-grad audit of the active-cell compaction (record section 104.9).

The GPU gate (gpmsf_real_equiv.py) compares dense vs compact *outputs* and
*gradients* through the layer hooks.  This script attacks the one claim the
compaction rests on, at the level of individual cells and without a GPU:

  C1  ``_active_cells`` == (valid_i | valid_r) exactly, i.e. no cell that the
      dense path marks valid is dropped;
  C2  the dense-path message canvases M_R / M_I are zero on every dropped cell;
  C3  the per-cell canvases (M_R, M_I, valid_r, valid_i) of the compact path
      equal the dense ones on every active cell, for several chunk sizes.

It rebuilds the dense per-cell canvases by recording every ``_chunk`` call
(the dense loop walks the canvas in order, the compact loop walks the sorted
active-first permutation), so both routes can be compared cell by cell.

Real captured frame (``real_frame_ep4_capture.pt``) + the weights of a freshly
initialised arm (``--checkpoint`` optional).  Read-only: no training, no write
to any weight file.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--capture', required=True)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--chunks', default='4096,8192,0',
                    help='comma separated query_chunk values (0 = single chunk)')
    ap.add_argument('--samples', type=int, default=2)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--grad-checkpoint', default='off', choices=('on', 'off'))
    return ap.parse_args()


def main():
    args = parse_args()
    torch_threads = int(args.threads)
    import numpy as np  # noqa: F401
    import torch
    torch.set_num_threads(torch_threads)
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    import me_rssm  # noqa: F401
    try:
        from mmdet.utils import compat_cfg
    except ImportError:
        from mmdet3d.utils import compat_cfg

    report = dict(status='running', config=args.config, capture=args.capture,
                  checkpoint=args.checkpoint, device='cpu',
                  grad_checkpoint=args.grad_checkpoint, samples=int(args.samples),
                  list_no_grad=True, no_ap_claim=True, no_weights_written=True)
    out = Path(args.out)
    save = lambda: write_json(out, report)  # noqa: E731
    save()
    try:
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        cfg = compat_cfg(Config.fromfile(args.config))
        cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                                   figures_path=str(out.parent))
        model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                            test_cfg=cfg.get('test_cfg'))
        model.init_weights()
        if args.checkpoint:
            load_checkpoint(model, args.checkpoint, map_location='cpu', strict=False)
        fusion = model.cross_attention
        fusion.grad_checkpoint = args.grad_checkpoint == 'on'
        dump = torch.load(args.capture, map_location='cpu')
        n = int(args.samples)
        img = dump['img'][:n].detach()
        radar = dump['radar'][:n].detach()
        geo = {}
        for k, v in dump['geo'].items():
            if k in ('img_feats', 'radar_levels', 'points'):
                geo[k] = [x[:n].detach() if torch.is_tensor(x) else x for x in v]
            elif torch.is_tensor(v):
                geo[k] = v[:n].detach()
            else:
                geo[k] = v
        report['frame'] = dict(batch=int(img.shape[0]), cells=int(fusion.bev_shape[0] * fusion.bev_shape[1]),
                               num_views=int(geo['num_views']))

        q = int(fusion.bev_shape[0] * fusion.bev_shape[1])

        def observe(chunk):
            """Run the fusion with the given query_chunk, recording every chunk."""
            fusion.query_chunk = int(chunk)
            records = []
            active_seen = {}
            original_chunk = fusion._chunk
            original_active = fusion._active_cells

            def rec_chunk(q_cam_c, q_rad_c, f_cat_c, cell_xy_c, e_r_c, e_t_c, m_par_c, ctx):
                res = original_chunk(q_cam_c, q_rad_c, f_cat_c, cell_xy_c, e_r_c,
                                     e_t_c, m_par_c, ctx)
                records.append(dict(
                    m_r=res[0].detach().clone(), m_i=res[1].detach().clone(),
                    valid_r=res[3].detach().clone(), valid_i=res[4].detach().clone()))
                return res

            def rec_active(ctx, f_cat_f, cell_xy, e_r, e_t):
                act = original_active(ctx, f_cat_f, cell_xy, e_r, e_t)
                active_seen['active'] = act.detach().clone()
                return act

            fusion._chunk = rec_chunk
            fusion._active_cells = rec_active
            try:
                with torch.no_grad():
                    out_v = fusion(img, radar, geo=geo)
            finally:
                fusion._chunk = original_chunk
                fusion._active_cells = original_active
            rec = dict(out=out_v.detach().clone(),
                       chunk_sizes=[int(r['m_r'].shape[-1]) for r in records])
            cat = {key: (torch.cat([r[key] for r in records], dim=-1) if records else None)
                   for key in ('m_r', 'm_i', 'valid_r', 'valid_i')}
            active = active_seen.get('active')
            n_total = 0 if cat['m_r'] is None else int(cat['m_r'].shape[-1])
            if n_total and n_total != q:
                # compact route: chunks walk the active-first permutation
                assert active is not None, 'compact run without _active_cells'
                order = torch.argsort(active.to(torch.uint8), dim=1,
                                      descending=True, stable=True)[:, :n_total]
                for key in ('m_r', 'm_i', 'valid_r', 'valid_i'):
                    full = torch.zeros((cat[key].shape[0], cat[key].shape[1], q),
                                       dtype=cat[key].dtype)
                    full.scatter_(2, order.unsqueeze(1).expand(-1, cat[key].shape[1], -1),
                                  cat[key])
                    cat[key] = full
                rec['compact_cells'] = n_total
            rec.update(cat)
            rec['active'] = active
            return rec

        def maxdiff(a, b):
            if a is None or b is None:
                return None
            return float((a.float() - b.float()).abs().max())

        report['conditions'] = []
        for chunk in [int(c) for c in str(args.chunks).split(',') if c.strip() != '']:
            entry = dict(query_chunk=int(chunk), cells=q)
            opt = fusion.state_dict()
            base = {k: v.detach().clone() for k, v in opt.items()}
            # ---- dense ---------------------------------------------------
            fusion.load_state_dict(base)
            fusion.active_cells_only = False
            dense = observe(chunk)
            # ---- compact -------------------------------------------------
            fusion.load_state_dict(base)
            fusion.active_cells_only = True
            compact = observe(chunk)
            act = dense['active']
            if act is None:
                act = compact['active']
            truth_valid = (dense['valid_r'] | dense['valid_i']).squeeze(1)      # (B,q)
            truth_nonzero = ((dense['m_r'].abs().amax(dim=1) > 0) |
                             (dense['m_i'].abs().amax(dim=1) > 0))
            missed_valid = (truth_valid & ~act)
            missed_nonzero = (truth_nonzero & ~act)
            dropped = ~act
            entry.update(
                dense_chunks=list(dense['chunk_sizes']),
                compact_chunks=list(compact['chunk_sizes']),
                active_cells_per_sample=[int(v) for v in act.sum(dim=1).tolist()],
                active_rate=float(act.float().mean()),
                # C1 / C2: the claim the compaction rests on
                dropped_but_valid_cells=int(missed_valid.sum()),
                dropped_but_nonzero_cells=int(missed_nonzero.sum()),
                max_abs_m_r_on_dropped_cells=float(
                    (dense['m_r'].abs() * dropped.unsqueeze(1)).max()) if dropped.any() else 0.0,
                max_abs_m_i_on_dropped_cells=float(
                    (dense['m_i'].abs() * dropped.unsqueeze(1)).max()) if dropped.any() else 0.0,
                valid_rate_from_dense=float(truth_valid.float().mean()),
                # C3: dense vs compact per-cell canvases
                dense_vs_compact_m_r=maxdiff(compact['m_r'], dense['m_r']),
                dense_vs_compact_m_i=maxdiff(compact['m_i'], dense['m_i']),
                dense_vs_compact_valid_r=int((compact['valid_r'] != dense['valid_r']).sum()),
                dense_vs_compact_valid_i=int((compact['valid_i'] != dense['valid_i']).sum()),
                dense_vs_compact_out=maxdiff(compact['out'], dense['out']),
                dropped_messages_exact_zero_in_compact=bool(
                    (compact['m_r'].abs().max() == 0) and (compact['m_i'].abs().max() == 0)
                    if compact['m_r'] is not None else None),
            )
            report['conditions'].append(entry)
            save()
        report['status'] = 'complete'
    except BaseException as error:  # noqa: BLE001
        report['status'] = 'failed'
        report['error'] = f'{type(error).__name__}: {error}'
        save()
        raise
    save()
    print(json.dumps({c['query_chunk']: {k: v for k, v in c.items()
                                         if k != 'dense_chunks'} for c in report['conditions']},
                     indent=1)[:4000])


if __name__ == '__main__':
    main()
