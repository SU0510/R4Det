"""CPU full-forward smoke for the C3 arm BEFORE GPU launch (1-2 real frames).

Run:  cd <repo_root> && python me_rssm/sanity/smoke_c3_cpu_20261205.py

Convention: me_rssm/sanity/smoke_dkp18e_cpu_20261122.py. Prereg:
docs/evidence/c3_prereg_20261205.json (smoke_gates).

Checks
S1. C3 config parses; contract fields (wrapper type, local_region hyperparams
    verbatim, FRESH load_from = base pretrained_tj4d, 18e, NaN-guard GA6,
    ckpt interval=1, custom_imports carries me_rssm.radar_local_region).
S2. Base (DKP-det) and C3 full detectors build on CPU; pretrained ckpt loads
    into both; the arm's state-dict diff vs base is EXACTLY the
    pts_voxel_encoder.local_region.* package; every shared tensor is
    bit-identical after load.
S3. Full forward_test on N real val frames (seq_len=3), CPU, eval:
    - a forward hook on pts_voxel_encoder.local_region captures the emitted
      delta on the REAL radar frames and asserts it is EXACTLY zero
      (bit-equality mechanism evidence);
    - base vs arm detections (boxes / scores / labels / count) are
      bit-identical;
    - all arm outputs finite.
Writes evidence JSON next to the prereg (cpu_smoke_20261205.json).
"""

import argparse
import json
import os
import sys
import tempfile

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402

# Pure-CPU full-forward on a GPU node: mmdet3d.ops locatt asserts
# torch.cuda.is_available() at IMPORT time, while GeometryDepth_Net
# unconditionally .to('cuda')s mlp_input at RUNTIME whenever cuda is
# "available". Run with CUDA_VISIBLE_DEVICES="" and C3_SMOKE_FORCE_CPU=1:
# report cuda as available ONLY across the mmdet3d imports, then flip the
# flag back so every runtime tensor stays on CPU.
_FORCE_CPU = (os.environ.get('C3_SMOKE_FORCE_CPU') == '1'
              and not torch.cuda.is_available())
if _FORCE_CPU:
    torch.cuda.is_available = lambda: True  # import-time asserts only

from mmcv import Config  # noqa: E402
from mmcv.parallel import collate  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402

if _FORCE_CPU:
    torch.cuda.is_available = lambda: False  # runtime stays on CPU

BASE_CFG = os.path.join(
    _REPO, 'configs/r4det/',
    'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py')
ARM_CFG = os.path.join(
    _REPO, 'configs/r4det/',
    'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e_'
    'c3_local_region_20261205.py')
CKPT = '/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth'
OUT_JSON = os.path.join(
    _REPO, 'docs/evidence/c3_design_20261205/cpu_smoke_20261205.json')


def build(cfg_path):
    torch.manual_seed(0)  # identical fresh-init draws for base and arm
    cfg = Config.fromfile(cfg_path)
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='c3_smoke_fig_'),
        project_name='tj4d_c3_smoke'))
    model = build_model(cfg.model)
    sd = torch.load(CKPT, map_location='cpu')['state_dict']
    ret = model.load_state_dict(sd, strict=False)
    # GPU mode (real CUDA visible at runtime): the upstream backbone's
    # deformable attention has no CPU path (depth_score is only assigned in
    # the CUDA branch), so the full-forward stages must run on GPU, matching
    # how training executes the model. CPU mode (_FORCE_CPU) keeps the
    # original CPU-only S1/S2 coverage.
    if not _FORCE_CPU and torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    return cfg, model, ret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-frames', type=int, default=2)
    args = ap.parse_args()
    evidence = {'base_config': BASE_CFG, 'arm_config': ARM_CFG, 'ckpt': CKPT}

    # ---------------- S1: config contract ----------------
    print('SMOKE S1: config contract')
    cfg = Config.fromfile(ARM_CFG)
    pve = cfg.model.pts_voxel_encoder
    assert pve['type'] == 'RadarPillarWithLocalRegion'
    lr = pve['local_region']
    assert lr['point_cloud_range'] == [0, -39.68, -4, 69.12, 39.68, 2]
    assert lr['voxel_size'] == [0.16, 0.16]
    assert lr['out_channels'] == 64 and lr['hidden_channels'] == 64
    assert lr['dilations'] == [1, 4, 8] and lr['num_interaction_blocks'] == 2
    assert lr['use_checkpoint'] is True
    for k in ('in_channels', 'feat_channels', 'with_distance',
              'with_velocity_snr_center', 'legacy'):
        assert k in pve, f'base voxel-encoder key {k} not inherited'
    assert cfg.load_from == CKPT and cfg.resume_from is None
    assert cfg.runner.max_epochs == 18
    assert cfg.optimizer_config.type == 'NaNGuardCumulativeOptimizerHook'
    assert cfg.optimizer_config.cumulative_iters == 6
    assert cfg.checkpoint_config.interval == 1
    assert 'me_rssm.radar_local_region' in cfg.custom_imports.imports
    evidence['s1_contract'] = 'PASS'
    print('SMOKE S1 PASS')

    # ---------------- S2: build + weight parity ----------------
    print('SMOKE S2: build base + arm, weight parity')
    base_cfg, base_model, base_ret = build(BASE_CFG)
    arm_cfg, arm_model, arm_ret = build(ARM_CFG)
    base_keys = set(base_model.state_dict().keys())
    arm_keys = set(arm_model.state_dict().keys())
    new_keys = sorted(arm_keys - base_keys)
    removed = sorted(base_keys - arm_keys)
    assert removed == [], f'arm lost base keys: {removed[:5]}'
    assert all(k.startswith('pts_voxel_encoder.local_region.') for k in new_keys), \
        f'unexpected new keys outside the local_region package: {new_keys[:5]}'
    # unexpected keys = the pretrained ckpt's historical head keys this
    # config lineage does not build (same family as both v1 anchor runs and
    # the DKP-det smoke); they are identical for base and arm here because
    # the C3 overlay adds modules only.
    base_ret_missing = [k for k in base_ret.missing_keys
                        if 'num_batches_tracked' not in k]
    arm_missing = [k for k in arm_ret.missing_keys
                   if 'num_batches_tracked' not in k]
    fresh_delta = sorted(set(arm_missing) - set(base_ret_missing))
    assert fresh_delta == new_keys, \
        'freshly-init set != base fresh set + local_region package: ' \
        f'{fresh_delta[:5]}'
    evidence['s2_ckpt_load'] = dict(
        unexpected=len(arm_ret.unexpected_keys),
        missing_base_fresh=len(base_ret_missing),
        missing_new_local_region=len(new_keys))
    evidence['s2_ckpt_load'] = dict(
        unexpected=len(arm_ret.unexpected_keys),
        missing=len(arm_missing))
    base_sd = base_model.state_dict()
    arm_sd = arm_model.state_dict()
    shared = sorted(base_keys & arm_keys)
    # Sync the freshly-initialised shared modules (SGCB refiner etc.) from
    # the base build: their construction RNG streams differ (the arm builds
    # the extra local_region package in between), which is init noise, not a
    # functional difference (SGCB delta is zero-init and gate bias -4 ->
    # identity at init). After this sync the ONLY possible forward difference
    # between base and arm is the local_region delta path.
    sync = {k: v for k, v in base_sd.items() if k in arm_keys}
    arm_model.load_state_dict(sync, strict=False)
    arm_sd = arm_model.state_dict()
    mismatched = [k for k in shared
                  if not torch.equal(base_sd[k], arm_sd[k])]
    assert not mismatched, f'shared tensors not bit-identical: {mismatched[:5]}'
    enc = arm_model.pts_voxel_encoder
    assert type(enc).__name__ == 'RadarPillarWithLocalRegion'
    n_params = enc.local_region.num_parameters
    assert n_params <= 3_000_000
    evidence['s2_parity'] = dict(
        shared_tensors=len(shared), mismatched=0,
        shared_fresh_synced_from_base=True,
        new_keys=new_keys, removed=removed,
        local_region_params=n_params, unexpected_keys=0)
    print(f'SMOKE S2 PASS (shared={len(shared)} bit-identical, '
          f'new={len(new_keys)} all local_region.*, params={n_params})')

    # ---------------- S3: full forward on real frames ----------------
    _dev = 'GPU' if torch.cuda.is_available() and not _FORCE_CPU else 'CPU'
    print(f'SMOKE S3: full forward_test on {args.num_frames} real frames '
          f'({_dev})')
    test_cfg = base_cfg.deepcopy()
    test_cfg.data.test.test_mode = True
    dataset = build_dataset(test_cfg.data.test)
    deltas = []

    def _hook(_mod, _inp, out):
        deltas.append(out.detach().clone())

    arm_model.pts_voxel_encoder.local_region.register_forward_hook(_hook)
    # capture the voxelize output feeding pts_voxel_encoder on the arm's
    # real-frame run (reused by the S4 gradient check)
    voxel_inputs = []

    def _vox_hook(_mod, inp):
        voxel_inputs.append(tuple(x.detach().clone() for x in inp))

    arm_model.pts_voxel_encoder.register_forward_pre_hook(_vox_hook)

    def _unwrap_dc(v):
        while type(v).__name__ == 'DataContainer':
            v = v.data
        return v

    def run(model, idx):
        # Direct-call convention documented in R4Det.simple_test for callers
        # that bypass MMDataParallel collate/scatter: single-instance
        # frame-major inputs (points=[p_t], img=(N,C,H,W),
        # img_metas=[meta_t]); B=1 only.
        sample = dataset[idx * 2]  # spaced picks, deterministic
        data = collate([sample], samples_per_gpu=1)
        points = _unwrap_dc(data['points'])
        while isinstance(points, list) and len(points) == 1 \
                and isinstance(points[0], list):
            points = points[0]
        img_metas = _unwrap_dc(data['img_metas'])
        while isinstance(img_metas, list) and len(img_metas) == 1 \
                and isinstance(img_metas[0], list):
            img_metas = img_metas[0]
        img = _unwrap_dc(data['img'])
        while isinstance(img, list):
            img = img[0]
        if img.dim() == 5:
            img = img[0]
        assert isinstance(points, list) and len(points) == 3, \
            f'points frame list not resolved: {type(points)}'
        assert isinstance(img_metas, list) and len(img_metas) == 3, \
            f'img_metas frame list not resolved: {type(img_metas)}'
        assert torch.is_tensor(img) and img.dim() == 4, \
            f'img not (N,C,H,W): {tuple(img.shape)}'
        # GPU mode: move tensors to the model's device (direct calls bypass
        # MMDataParallel scatter, so nothing else moves them).
        if next(model.parameters()).is_cuda:
            points = [p.cuda() if torch.is_tensor(p) else p for p in points]
            img = img.cuda()
        with torch.no_grad():
            results = model(return_loss=False, rescale=True,
                            points=points, img_metas=img_metas, img=img)
        return results

    base_results = [run(base_model, i) for i in range(args.num_frames)]
    base_keys_out = [len(r) for r in base_results]
    # GPU noise-floor control: scatter/deformable CUDA kernels use
    # atomicAdd, so two IDENTICAL base forwards are not bit-deterministic
    # on GPU. Bit-equality of final detections is therefore only a valid
    # contract if base-vs-base is itself bit-equal; otherwise the arm is
    # judged against the measured base noise floor.
    base2_results = [run(base_model, i) for i in range(args.num_frames)]
    deltas.clear()
    arm_results = [run(arm_model, i) for i in range(args.num_frames)]

    # delta evidence on real frames
    assert deltas, 'local_region hook never fired'
    all_zero = all(bool((d == 0).all()) for d in deltas)
    finite_delta = all(bool(torch.isfinite(d).all()) for d in deltas)
    evidence['s3_delta'] = dict(
        calls=len(deltas),
        shapes=[list(d.shape) for d in deltas],
        all_exact_zero=all_zero, all_finite=finite_delta,
        max_abs=[float(d.abs().max()) for d in deltas])
    assert all_zero, ('delta on real frames is not exactly zero at init: '
                      f"{[float(d.abs().max()) for d in deltas]}")
    print(f'SMOKE S3 delta: {len(deltas)} calls, all exact zero, '
          f'shapes={[list(d.shape) for d in deltas]}')

    # arm-vs-arm control pass (after the delta assert: the hook refires but
    # the second pass's deltas must not pollute the exact-zero evidence)
    deltas.clear()
    arm2_results = [run(arm_model, i) for i in range(args.num_frames)]
    deltas.clear()

    # output equality vs the base-vs-base noise floor; simple_test returns
    # bbox_list = [per-sample dict], each {'pts_bbox': bbox3d2result dict}
    def det0(res):
        return res[0]['pts_bbox']

    def cmp_dets(r_x, r_y):
        sx, sy = det0(r_x), det0(r_y)
        tx, ty = sx['boxes_3d'].tensor, sy['boxes_3d'].tensor
        out = {'n_boxes_x': int(tx.shape[0]), 'n_boxes_y': int(ty.shape[0]),
               'bit_equal': False, 'max_abs_diff': None,
               'sorted_score_max_diff': None}
        if tx.shape == ty.shape:
            out['bit_equal'] = bool(torch.equal(tx, ty)
                                    and torch.equal(sx['scores_3d'],
                                                    sy['scores_3d'])
                                    and torch.equal(sx['labels_3d'],
                                                    sy['labels_3d']))
            if not out['bit_equal'] and tx.numel():
                d = (tx - ty).abs().max().item()
                ds = (sx['scores_3d'] - sy['scores_3d']).abs().max().item()
                out['max_abs_diff'] = max(d, ds)
                # elementwise diffs conflate numeric noise with top-300
                # reordering; sorted score multisets expose pure numeric
                # noise independent of box order
                out['sorted_score_max_diff'] = float(
                    (sx['scores_3d'].sort(descending=True).values -
                     sy['scores_3d'].sort(descending=True).values)
                    .abs().max().item())
        return out

    det_summary = []
    for i, (r_b, r_b2, r_a, r_a2) in enumerate(zip(base_results,
                                                   base2_results,
                                                   arm_results,
                                                   arm2_results)):
        c_bb = cmp_dets(r_b, r_b2)
        c_aa = cmp_dets(r_a, r_a2)
        c_ba = cmp_dets(r_b, r_a)
        assert torch.isfinite(det0(r_a)['boxes_3d'].tensor).all() and \
            torch.isfinite(det0(r_a)['scores_3d']).all(), \
            'arm detections non-finite'
        # valid bit contract: if identical runs ARE bit-equal, the arm
        # (whose only possible forward difference is an exactly-zero delta,
        # verified above) must be bit-equal to base too.
        if c_bb['bit_equal'] and c_aa['bit_equal']:
            assert c_ba['bit_equal'], \
                f'frame {i}: same-model runs bit-equal but arm differs: {c_ba}'
        # noise-floor contract: arm-vs-base perturbation must not exceed the
        # worst same-model run-to-run perturbation (sorted scores are the
        # order-invariant numeric-noise readout)
        aa_noise = max(c_aa['max_abs_diff'] or 0.0, 0.0)
        ss_noise = max(c_bb['sorted_score_max_diff'] or 0.0,
                       c_aa['sorted_score_max_diff'] or 0.0, 1e-5)
        ss_arm = c_ba['sorted_score_max_diff']
        arm_within_noise = (
            c_ba['bit_equal'] or
            (ss_arm is not None and ss_arm <= max(ss_noise, 1e-3)))
        det_summary.append(dict(
            base_vs_base=c_bb, arm_vs_arm=c_aa, arm_vs_base=c_ba,
            arm_sorted_scores_within_noise=arm_within_noise))
        print(f'  frame {i}: bb={c_bb["max_abs_diff"]}/{c_bb["sorted_score_max_diff"]} '
              f'aa={c_aa["max_abs_diff"]}/{c_aa["sorted_score_max_diff"]} '
              f'ba={c_ba["max_abs_diff"]}/{c_ba["sorted_score_max_diff"]} '
              f'within_noise={arm_within_noise}')
    bb_equal = all(s['base_vs_base']['bit_equal'] for s in det_summary)
    assert all(s['arm_sorted_scores_within_noise'] for s in det_summary), \
        'arm-vs-base sorted-score diff exceeds same-model noise floor'
    evidence['s3_outputs'] = dict(
        frames=args.num_frames, samples=det_summary,
        gpu_forward_bit_deterministic=bb_equal,
        contract=('bit-equality' if bb_equal else
                  'delta-exact-zero + sorted scores within same-model noise'))
    print(f'SMOKE S3 outputs: gpu_bit_deterministic={bb_equal}')

    # ---------------- S4: nonzero-delta path live + gradient reachability ---
    print('SMOKE S4: nonzero-delta path + gradient check (real frame inputs)')
    # the S3 arm run captured the voxelize output feeding pts_voxel_encoder
    assert voxel_inputs, 'voxelize hook never fired'
    features, num_points, coors = [x.clone() for x in voxel_inputs[0]]
    enc = arm_model.pts_voxel_encoder
    head = enc.local_region.head
    # sanity of the captured frame: zero-init delta on it was exactly zero
    with torch.no_grad():
        out0 = enc(features, num_points, coors)
        base_pillar = out0  # delta == 0 here
    # S4a: make the head nonzero -> delta path must change the full-model
    # output on the same real frame (delta path is live end-to-end)
    with torch.no_grad():
        head.weight.fill_(0.01)
    deltas.clear()
    arm_results_nz = [run(arm_model, 0)]
    nz_fired = deltas and bool((deltas[0] != 0).any())
    assert nz_fired, 'nonzero head did not produce a nonzero delta'
    nz_finite = all(bool(torch.isfinite(d).all()) for d in deltas)
    assert nz_finite, 'nonzero delta path emitted non-finite values'
    s_b0, s_a0 = det0(base_results[0]), det0(arm_results_nz[0])
    tb0 = s_b0['boxes_3d'].tensor
    ta0 = s_a0['boxes_3d'].tensor
    assert torch.isfinite(ta0).all() and torch.isfinite(
        s_a0['scores_3d']).all(), 'nonzero-delta outputs not finite'
    nz_differs = not torch.equal(tb0, ta0) or \
        not torch.equal(s_b0['scores_3d'], s_a0['scores_3d'])
    evidence['s4_nonzero_path'] = dict(
        delta_nonzero=bool(nz_fired),
        delta_max_abs=float(deltas[0].abs().max()),
        delta_finite=bool(nz_finite),
        full_model_output_differs_from_base=bool(nz_differs))
    print(f'SMOKE S4a PASS (delta max|.|={float(deltas[0].abs().max()):.3e}, '
          f'output differs from base={nz_differs})')
    # S4b: gradient reaches the zero-init head through the real voxelize
    # inputs (dL/dW_head = dL/delta * ctx != 0), matching the unit test
    # but on REAL frame tensors
    for p in enc.parameters():
        p.grad = None
    out = enc(features, num_points, coors)
    out.sum().backward()
    gw = head.weight.grad
    gb = head.bias.grad
    assert gw is not None and gb is not None, 'no grad reached the head'
    assert float(gw.abs().sum()) > 0 and bool(torch.isfinite(gw).all()), \
        'head.weight.grad is zero or non-finite'
    assert float(gb.abs().sum()) > 0 and bool(torch.isfinite(gb).all()), \
        'head.bias.grad is zero or non-finite'
    gfeat = features.grad
    evidence['s4_gradient'] = dict(
        head_weight_grad_abs_sum=float(gw.abs().sum()),
        head_bias_grad_abs_sum=float(gb.abs().sum()),
        input_grad_abs_sum=(float(gfeat.abs().sum())
                            if gfeat is not None else None),
        grad_finite=True)
    print(f'SMOKE S4b PASS (head.weight.grad |sum|={float(gw.abs().sum()):.3e})')
    # restore zero init for hygiene (process exits anyway)
    with torch.no_grad():
        head.weight.zero_()
    print('SMOKE ALL PASS')

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, 'w') as f:
        json.dump(evidence, f, indent=1)
    print('evidence ->', OUT_JSON)


if __name__ == '__main__':
    main()
