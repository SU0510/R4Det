"""CPU smoke for the S230 decoded-kp FRESH 18e arm BEFORE GPU launch.

(Supersedes the ws6e smoke; the 6e warm-start design was rejected by the
user -- false-negative bias for geometric head changes.)

Run:  cd /data/lurui/source/r4det_laca_sgcb_20261105 && \
      python me_rssm/sanity/smoke_dkp18e_cpu_20261122.py

Checks (convention: me_rssm/sanity/test_config_build.py)
S1. 18e config parses; contract fields (keypoints value, FRESH load_from
    = base pretrained_tj4d, max_epochs=18, NaN-guard hook, GA6, ckpt
    interval=1, workers).
S2. The FULL R4Det detector builds from the merged config on CPU and the
    head wiring carries the decoded-kp mode with every v1 invariant
    intact (gate bias -4.0, zero-init delta head, no cbm, no canvas,
    trunk width = in_channels + 2*256 + 1); the NaN-guard hook resolves.
S3. Base pretrained checkpoint (pretrained_tj4d.pth) loads with
    strict=False and the key diff matches the fresh-start expectation
    (LACA + SGCB extras freshly initialised, same family as both v1
    anchor runs); NO epoch_16 warm start anywhere.
"""

import os
import sys
import tempfile

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

CFG = os.path.join(
    _REPO, 'configs/r4det/',
    'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py')
CKPT = '/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth'


def main():
    print('SMOKE S1: config parse')
    cfg = Config.fromfile(CFG)
    sgcb = cfg.model.pts_bbox_head.sgcb
    assert sgcb.keypoints == 'decoded_4corners_4mids'
    assert cfg.load_from == CKPT, cfg.load_from
    assert cfg.resume_from is None
    assert cfg.runner.max_epochs == 18
    assert cfg.optimizer_config.type == 'NaNGuardCumulativeOptimizerHook'
    assert cfg.optimizer_config.cumulative_iters == 6
    assert cfg.checkpoint_config.interval == 1
    assert cfg.data.samples_per_gpu == 2 and cfg.data.workers_per_gpu == 4
    assert 'me_rssm.nan_guard' in cfg.custom_imports.imports
    assert 'cbm' not in cfg.model.pts_bbox_head
    print('SMOKE S1 PASS')

    print('SMOKE S2: build full detector (CPU)')
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='dkp_smoke_fig_'),
        project_name='dkp18e_smoke'))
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
    # NaN-guard hook must resolve from the registered module
    from mmcv.runner import HOOKS
    assert HOOKS.get('NaNGuardCumulativeOptimizerHook') is not None
    n_new = sum(p.numel() for p in ref.parameters())
    print(f'SMOKE S2 PASS (head in_channels={head.in_channels}, '
          f'trunk in_dim={in_dim}, refiner params={n_new}, '
          f'NaN-guard hook registered)')

    print('SMOKE S3: fresh-start pretrained checkpoint compatibility (CPU)')
    # key-diff contract vs the V1 BASE build (test_config_build C4
    # convention): the decoded-kp port must change ZERO keys, so the
    # missing/extra sets against pretrained_tj4d.pth must be IDENTICAL to
    # the v1 anchor config's (the extra ckpt keys belong to head modules
    # the mask_v2-lineage config does not build -- same for both).
    base_cfg = Config.fromfile(os.path.join(
        _REPO, 'configs/r4det/',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'))
    base_cfg.model.update(meta_info=cfg.model.meta_info)
    base_model = build_model(base_cfg.model)
    sd = torch.load(CKPT, map_location='cpu')
    sd_keys = set(sd['state_dict'].keys())
    model_keys = {k for k, _ in model.state_dict().items()}
    base_keys = {k for k, _ in base_model.state_dict().items()}
    missing = sorted(model_keys - sd_keys)
    extra = sorted(sd_keys - model_keys)
    base_missing = sorted(base_keys - sd_keys)
    base_extra = sorted(sd_keys - base_keys)
    assert missing == base_missing, (
        f'fresh-init key set drifted vs v1 base: {len(missing)} vs '
        f'{len(base_missing)}')
    assert extra == base_extra, (
        f'ckpt extra-key set drifted vs v1 base: {len(extra)} vs '
        f'{len(base_extra)}')
    print(f'SMOKE S3 key diff IDENTICAL to v1 base '
          f'(absent/freshly-init={len(missing)}, ckpt-extra={len(extra)})')
    for k in missing[:5]:
        print('  freshly init (expected):', k)
    ret = model.load_state_dict(sd['state_dict'], strict=False)
    # strict=False load: missing = freshly-init set (PyTorch exempts
    # BN num_batches_tracked buffers from missing_keys, hence the filter
    # on BOTH sides); unexpected = the pretrained ckpt's historical head
    # keys the mask_v2-lineage config does not build (same as the v1
    # anchor runs)
    assert sorted(ret.unexpected_keys) == extra
    assert sorted(k for k in ret.missing_keys
                  if 'num_batches_tracked' not in k) == \
        sorted(k for k in missing if 'num_batches_tracked' not in k)
    # the rejected warm start must NOT be referenced
    assert 'epoch_16' not in str(cfg.load_from)
    print('SMOKE S3 PASS (pretrained init, no epoch_16 warm start)')
    print('SMOKE ALL PASS')


if __name__ == '__main__':
    main()
