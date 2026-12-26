"""probe5: cbm-on / cbm-off paired val eval of ONE checkpoint (read-only).

Zero change to repo code and zero re-implementation of the metric path: this
runs the repo's own ``tools/test_vod.py`` verbatim (via runpy, so the official
TJ4D eval-tool swap, the official dataloader and ``dataset.evaluate`` are all
the stock ones), monkeypatching only ONE thing -- the freshly built model's
``pts_bbox_head`` gets ``set_cbm_active(CBM_ACTIVE)``, the designed in-run
on/off self-separation instrument
(``me_rssm/sgcb/sgcb_head.py:613``; usage ``me_rssm/cbm/test_cbm.py:752-758``).

``set_cbm_active`` only flips a python bool (``self._cbm_active``). With
``False`` every memory query/update is skipped and ``_cbm_level`` returns
None, so the refiner receives ``cbm=None`` and its CBM context columns are
exactly zero (``SGCBRefiner._anchor_mlp_chunk``), i.e. the pre-CBM SGCB-v1
behaviour. With ``True`` it is the ``__init__`` default (no-op assignment).

Env:
  CBM_ACTIVE   1 = cbm-on arm (default), 0 = cbm-off arm
argv: forwarded verbatim to tools/test_vod.py.

Usage (from anywhere; cwd is forced to the snapshot root):
  CBM_ACTIVE=0 PYTHONPATH=<snapshot> CUDA_VISIBLE_DEVICES=4 \
    python diagnostics_20261108/probe5_cbm_off_ep6/probe5_eval_cbm_pair.py \
    --config configs/r4det/<cfg>.py --checkpoint <ckpt> --eval bbox \
    --gpu-id 0 --launcher none
"""
import os
import runpy
import sys

ROOT = '/data/lurui/source/r4det_laca_sgcb_20261105'
os.chdir(ROOT)                      # test_vod.py copies eval tools by relpath
sys.path.insert(0, ROOT)            # snapshot mmdet3d wins over site-packages

ACTIVE = os.environ.get('CBM_ACTIVE', '1')
if ACTIVE not in ('0', '1'):
    raise SystemExit(f'CBM_ACTIVE must be 0 or 1, got {ACTIVE!r}')

import mmdet3d.models as _mm3d_models   # noqa: E402

_orig_build_model = _mm3d_models.build_model


def _build_model_patched(*args, **kwargs):
    model = _orig_build_model(*args, **kwargs)
    head = getattr(model, 'pts_bbox_head', None)
    if head is None or not hasattr(head, 'set_cbm_active'):
        raise RuntimeError(
            'pts_bbox_head lacks set_cbm_active: wrong config for probe5')
    if getattr(head, 'cbm_memory', None) is None:
        raise RuntimeError(
            'model was built without cbm=dict(...): nothing to switch off')
    want = ACTIVE == '1'
    before = bool(head._cbm_active)
    head.set_cbm_active(want)
    print(f'[probe5] CBM_ACTIVE={ACTIVE}  cbm_memory=runtime  '
          f'_cbm_active {before} -> {bool(head._cbm_active)}  '
          f'probe_frames={getattr(head, "cbm_probe_frames", "n/a")}',
          flush=True)
    return model


_mm3d_models.build_model = _build_model_patched

if __name__ == '__main__':
    sys.argv = ['tools/test_vod.py'] + sys.argv[1:]
    runpy.run_path(os.path.join(ROOT, 'tools/test_vod.py'),
                   run_name='__main__')
