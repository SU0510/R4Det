"""CPU smoke for the S230 decoded-kp ws6e arm BEFORE GPU launch.

Run:  cd /data/lurui/source/r4det_laca_sgcb_20261105 && \
      python me_rssm/sanity/smoke_dkp_ws6e_cpu_20261122.py

Checks (convention: me_rssm/sanity/test_config_build.py)
S1. ws6e config parses; contract fields (keypoints value, load_from,
    max_epochs=6, GA6, workers).
S2. The FULL R4Det detector builds from the merged config on CPU and the
    head wiring carries the decoded-kp mode with every v1 invariant
    intact (gate bias -4.0, zero-init delta head, no cbm, no canvas,
    trunk width = in_channels + 2*256 + 1).
S3. Warm-start checkpoint (epoch_16.pth of the paired 12e arm) loads with
    strict=False: no missing/unexpected keys beyond the recorded v1 set
    (architecture is UNCHANGED by the port; _kpt_units is a non-persistent
    buffer and must NOT appear in the checkpoint diff).
"""

import os
import sys
import tempfile

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
from mmcv import Config  # noqa: E402

from mmdet3d.models import build_model  # noqa: E402

CFG = os.path.join(
    _REPO, 'configs/r4det/',
    'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_ws6e.py')
CKPT = ('/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/'
        'epoch_16.pth')


def main():
    print('SMOKE S1: config parse')
    cfg = Config.fromfile(CFG)
    sgcb = cfg.model.pts_bbox_head.sgcb
    assert sgcb.keypoints == 'decoded_4corners_4mids'
    assert cfg.load_from == CKPT
    assert cfg.runner.max_epochs == 6
    assert cfg.optimizer_config.cumulative_iters == 6
    assert cfg.data.samples_per_gpu == 2 and cfg.data.workers_per_gpu == 4
    assert 'cbm' not in cfg.model.pts_bbox_head
    print('SMOKE S1 PASS')

    print('SMOKE S2: build full detector (CPU)')
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='dkp_smoke_fig_'),
        project_name='dkp_ws6e_smoke'))
    model = build_model(cfg.model)
    head = model.pts_bbox_head
    ref = head.sgcb_refiner
    assert type(head).__name__ == 'SGCBAnchor3DHead'
    assert ref.keypoints == 'decoded_4corners_4mids'
    assert tuple(ref._kpt_units.shape) == (9, 2)
    assert float(ref.gate_head.bias) == -4.0, 'v1 gate bias changed!'
    assert float(ref.delta_head.weight.abs().sum()) == 0.0, (
        'v1 zero-init delta changed!')
    assert head.use_cbm is False and head.cbm_memory is None
    assert ref.canvas_ctx_channels == 0
    assert ref.cbm_ctx_channels == 0
    in_dim = ref.trunk[0].in_features
    assert in_dim == head.in_channels + 2 * ref.ctx_channels + 1, (
        f'trunk width drifted: {in_dim} != '
        f'{head.in_channels} + 2*{ref.ctx_channels} + 1')
    n_new = sum(p.numel() for p in ref.parameters())
    print(f'SMOKE S2 PASS (head in_channels={head.in_channels}, '
          f'trunk in_dim={in_dim}, refiner params={n_new})')

    print('SMOKE S3: warm-start checkpoint compatibility (CPU)')
    sd = torch.load(CKPT, map_location='cpu')
    sd_keys = set(sd['state_dict'].keys())
    model_keys = {k for k, _ in model.state_dict().items()}
    assert not any('_kpt_units' in k for k in sd_keys), (
        '_kpt_units must be a non-persistent buffer (not in checkpoints)')
    extra = sorted(sd_keys - model_keys)
    absent = sorted(model_keys - sd_keys)
    assert not extra and not absent, (
        f'checkpoint/model key mismatch: {len(extra)} extra, '
        f'{len(absent)} missing ({extra[:3]} / {absent[:3]})')
    ret = model.load_state_dict(sd['state_dict'], strict=True)
    assert not ret.missing_keys and not ret.unexpected_keys
    print(f'SMOKE S3 PASS (strict load of {len(sd_keys)} keys: full '
          f'warm start, zero key drift)')
    print('SMOKE ALL PASS')


if __name__ == '__main__':
    main()
