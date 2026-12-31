#!/usr/bin/env python
"""CPU unit smoke for the option-b predictive RSSM pretrain (Phase 0.5).

Validates ONLY the CPU-testable new code paths (the full forward needs CUDA
deformable-align ops -> that is the GPU Phase-1 smoke):
  1. predictive config flags (forecast_occ on, fw None, boxes off, bptt2)
  2. full model builds (catches construction errors from the rssm_fusion /
     R4Det edits)
  3. occ_pred_head exists on the fusion
  4. _build_bev_occupancy: correct shape + a known point lands in the expected
     cell (x->dim2, y->dim3) + out-of-range dropped
  5. forecast_loss: finite + gradient reaches occ_pred_head
Run: python tools/rssm_predictive_cpu_smoke_20261216.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault('OMP_NUM_THREADS', '4')

import torch  # noqa: E402

# mmdet3d import asserts CUDA availability; stub it so the model can be BUILT
# on CPU. No CUDA op is executed here (unit tests use plain CPU tensors; the
# deformable-align forward is exercised only in the GPU Phase-1 smoke).
torch.cuda.is_available = lambda: True

import training_old_version  # noqa: E402
training_old_version.use_old_version()
torch.set_num_threads(4)

CFG = ('configs/r4det/'
       'TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py')
results = {}


def main():
    from mmcv import Config
    from mmdet3d.models import build_model

    cfg = Config.fromfile(CFG)
    tf = cfg.model.temporal_fusion
    results['cfg_forecast_enabled'] = bool(
        tf.get('forecast_occ', {}).get('enabled', False))
    results['cfg_fw_none'] = tf.get('future_write', 'MISSING') is None
    results['cfg_box_off'] = bool(cfg.model.use_box3d_supervision is False)
    results['cfg_bptt2'] = int(cfg.model.get('rssm_bptt_steps', -1)) == 2
    results['cfg_eval_disabled'] = int(cfg.evaluation.interval) >= 1000000
    results['cfg_max_epochs'] = int(cfg.runner.max_epochs)

    cfg.model.update(meta_info={'figures_path': '/tmp/pred_smoke_fig',
                                'project_name': 'pred_smoke'})
    os.makedirs('/tmp/pred_smoke_fig', exist_ok=True)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    model = model.cpu().eval()
    fusion = model.temporal_fusion
    results['model_built'] = True
    results['occ_head_exists'] = hasattr(fusion, 'occ_pred_head')
    results['forecast_cfg_set'] = getattr(fusion, 'forecast_cfg', None) is not None

    # ---- 4. occupancy projection --------------------------------------
    bev_h, bev_w = model.bev_h_, model.bev_w_
    pts0 = torch.tensor([[34.56, 0.0, 0.0, 1.0, 0.0],   # -> i=108, j=124
                         [100.0, 0.0, 0.0, 1.0, 0.0],   # x out of range -> drop
                         [0.16, -39.52, 0.0, 1.0, 0.0]])  # -> i=0, j=0
    occ = model._build_bev_occupancy([pts0, None], (2, 1, bev_h, bev_w),
                                     torch.device('cpu'))
    results['occ_shape_ok'] = tuple(occ.shape) == (2, 1, bev_h, bev_w)
    results['occ_known_cell'] = bool(occ[0, 0, 108, 124] == 1.0)
    results['occ_origin_cell'] = bool(occ[0, 0, 0, 0] == 1.0)
    results['occ_oor_dropped'] = bool(occ[0].sum() == 2.0)  # only 2 in-range
    results['occ_empty_sample'] = bool(occ[1].sum() == 0.0)  # None -> zeros

    # ---- 5. forecast loss + gradient to occ_pred_head ------------------
    h = torch.randn(2, fusion.h_dim, bev_h, bev_w, requires_grad=True)
    pred = fusion.occ_pred_head(h)
    results['pred_shape_ok'] = tuple(pred.shape) == (2, 1, bev_h, bev_w)
    target = occ
    loss = fusion.forecast_loss(pred, target)
    results['forecast_finite'] = bool(torch.isfinite(loss))
    loss.backward()
    head_grad = fusion.occ_pred_head[-1].weight.grad
    results['head_grad_flows'] = bool(
        head_grad is not None and torch.isfinite(head_grad).all()
        and head_grad.abs().sum() > 0)
    results['h_state_grad_flows'] = bool(
        h.grad is not None and h.grad.abs().sum() > 0)
    results['forecast_loss_value'] = float(loss)
    # fg weighting sanity: occupied cells weighted fg_alpha
    results['fg_alpha'] = float(fusion.forecast_fg_alpha)

    results['ALL_PASS'] = all(
        v is True for k, v in results.items()
        if k.endswith('_ok') or k in (
            'cfg_forecast_enabled', 'cfg_fw_none', 'cfg_box_off', 'cfg_bptt2',
            'cfg_eval_disabled', 'model_built', 'occ_head_exists',
            'forecast_cfg_set', 'occ_known_cell', 'occ_origin_cell',
            'occ_oor_dropped', 'occ_empty_sample', 'forecast_finite',
            'head_grad_flows', 'h_state_grad_flows'))

    import json
    print(json.dumps(results, indent=2, sort_keys=True))
    out = os.path.join(ROOT, 'docs', 'evidence',
                       'rssm_predictive_phase05_20261216')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'cpu_smoke.json'), 'w') as f:
        json.dump(results, f, indent=2, sort_keys=True)
    print('ALL_PASS =', results['ALL_PASS'])
    return 0 if results['ALL_PASS'] else 1


if __name__ == '__main__':
    sys.exit(main())