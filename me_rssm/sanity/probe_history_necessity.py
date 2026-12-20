#!/usr/bin/env python3
"""Counterfactual battery: does temporal history actually help the detector?

Read-only. Loads one mature checkpoint, replays the FULL KITTI val split once
per arm, and stores per-arm predictions + AP + per-sample feature statistics.
No training, no config/model/source rewriting, no queue changes.

Arms (each is a counterfactual applied to the temporal fusion only):
  reference         deployed path, no patch at all
  identity          all probe plumbing installed, zero intervention (bit-exact gate)
  current_only      history frames never enter the temporal fusion
  zero_history      history frames enter with their BEV feature zeroed
  shuffle_history   history frames enter with the batch-rolled BEV feature (another
                    sample's history; never its own when B>1)
  transplant_h      current-frame h_state replaced by a valid donor row's history
  transplant_z      current-frame z_state replaced by a valid donor row's history
  transplant_hz     both current-frame h_state and z_state replaced by a donor
  direct_only       current-frame temporal residual zeroed (output = raw current BEV)
  prior_only        current-frame latent comes from the prior p(z|h) instead of q
  zero_z            current-frame latent z_t = 0
  shuffle_z         current-frame latent replaced by the batch-rolled mu_q (another
                    sample's z; never its own when B>1)
  reverse_history   history frames replayed in reverse temporal order
  hist_last1        only the most recent history frame reaches the RSSM (shallower
                    inference-time history; pair with current_only = k=0 and
                    reference = k=3 to read the marginal value of history depth)
  hist_last2        only the two most recent history frames reach the RSSM
  hist_drop_recent  every history frame except the most recent one reaches the RSSM
                    (tests recency: same frame count, oldest-first order kept)

Feature-level quantities recorded per arm (all val samples):
  residual / raw current feature norm  (||fused - raw|| / ||raw||, pre-mask)
  deployed delta / raw current feature norm (||pts_feats - raw|| / ||raw||)
  mask-fallback fraction (last history frame invalid -> deployed sample keeps raw)
plus, on a fixed evenly-spaced subsample, paired L2 vs the reference feature and
vs the reference head-output vector.

Usage:
  CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/probe_history_necessity.py \
    --config configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py \
    --checkpoint /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/epoch_16.pth \
    --out-dir /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/history_necessity_ep16

Smoke (wiring only, deliberately no AP):
  ... --limit 8 --arms all
"""

import argparse
import hashlib
import inspect
import json
import os
import random
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Priority order: gate first, then the core history arms, then the reading-path
# arms; a partial run still answers the stage-0 question in that order.
ARMS = (
    'reference',
    'identity',
    'current_only',
    'zero_history',
    'shuffle_history',
    'reverse_history',
    'transplant_h',
    'transplant_z',
    'transplant_hz',
    'hist_last1',
    'hist_last2',
    'hist_drop_recent',
    'direct_only',
    'prior_only',
    'zero_z',
    'shuffle_z',
)
TRANSPLANT_ARMS = ('transplant_h', 'transplant_z', 'transplant_hz')
BATCH_DONOR_ARMS = ('shuffle_history', 'shuffle_z') + TRANSPLANT_ARMS
PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
PER_CLASS = {
    'Car': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'Truck': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'Pedestrian': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'Cyclist': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}
BEV_PRIMARY = 'pts_bbox/KITTI/Overall_BEV_moderate'
RSSM_FUSIONS = (
    'MotionAlignedRSSMFusion', 'StrictPriorReadoutRSSMFusion')
GRU_FUSIONS = ('TemporalDeformableFusionBaseline',)
SUPPORTED_FUSIONS = RSSM_FUSIONS + GRU_FUSIONS
RSSM_ONLY_ARMS = frozenset((
    'transplant_h', 'transplant_z', 'transplant_hz', 'direct_only',
    'prior_only', 'zero_z', 'shuffle_z',
))


def validate_fusion_arms(fusion_type, arms):
    """Reject unsupported fusions and RSSM-specific arms on the GRU control."""
    if fusion_type not in SUPPORTED_FUSIONS:
        raise ValueError(
            'history battery supports %s, got %s'
            % (SUPPORTED_FUSIONS, fusion_type))
    if fusion_type in GRU_FUSIONS:
        incompatible = sorted(set(arms) & RSSM_ONLY_ARMS)
        if incompatible:
            raise ValueError(
                'RSSM-specific arms cannot run on %s: %s'
                % (fusion_type, ', '.join(incompatible)))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    """Hash values (not storage ids) with an explicit type tag per node."""
    digest = hashlib.sha256()

    def visit(x):
        tag = type(x).__module__ + '.' + type(x).__qualname__
        digest.update((tag + '\0').encode())
        if torch.is_tensor(x):
            y = x.detach().cpu().contiguous()
            digest.update(str((tuple(y.shape), y.dtype)).encode())
            # A size-1 last dim with stride 0 is "contiguous" to torch but
            # rejects view(uint8); np.ascontiguousarray materialises it.
            if y.dtype == torch.bfloat16:
                y = y.to(torch.float32)
            digest.update(np.ascontiguousarray(y.numpy()).tobytes())
        elif isinstance(x, np.ndarray):
            digest.update(str((x.shape, x.dtype)).encode())
            digest.update(x.tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                visit(k)
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            digest.update(str(len(x)).encode())
            for item in x:
                visit(item)
        elif x is None or isinstance(x, (str, int, float, bool, np.generic)):
            digest.update(repr(x).encode())
        elif isinstance(x, type):
            digest.update((x.__module__ + '.' + x.__qualname__).encode())
        elif hasattr(x, 'tensor'):
            visit(x.tensor)
        elif type(x).__name__ == 'DataContainer':
            visit(x.data)
        else:
            raise TypeError('no stable fingerprint for ' + tag)
        digest.update(b'\0END\0')

    visit(value)
    return digest.hexdigest()


def flatten_head_outputs(outs):
    flat = []

    def visit(value):
        if value is None:
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
            return
        if torch.is_tensor(value):
            flat.append(value.detach().float().reshape(-1))

    visit(outs)
    if not flat:
        return torch.zeros(0)
    return torch.cat(flat)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--arms', default='all',
                        help='comma list of arms or "all"')
    parser.add_argument('--limit', type=int,
                        help='prefix wiring smoke; deliberately NO AP')
    parser.add_argument('--samples-per-gpu', type=int, default=None,
                        help='val batch size (shuffle/transplant arms need >=2; default 4)')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--store-samples', type=int, default=32,
                        help='evenly spaced samples kept for paired feature/head L2')
    parser.add_argument('--no-save-predictions', action='store_true',
                        help='retain AP/summary receipts but omit per-arm prediction pickles')
    parser.add_argument('--resume', action='store_true',
                        help='skip arms whose ap.json/predictions already exist')
    return parser.parse_args()


def donor_indices(valid_mask, batch_size):
    """Return deterministic, non-self donor rows from valid history states.

    A donor is only an RSSM state source. The recipient's current-frame BEV
    feature is left untouched, so the intervention keeps F_t fixed.
    """
    if batch_size < 2:
        raise ValueError('state transplant needs batch size >= 2')
    if valid_mask is None:
        valid = list(range(batch_size))
    else:
        values = valid_mask.detach().cpu().tolist() \
            if torch.is_tensor(valid_mask) else list(valid_mask)
        valid = [i for i, value in enumerate(values) if bool(value)]
    donors = []
    for recipient in range(batch_size):
        eligible = [i for i in valid if i != recipient]
        donors.append(None if not eligible
                      else eligible[recipient % len(eligible)])
    return donors


def transplant_states(fusion, valid_mask, mode):
    """Replace current-frame h/z states with donor history states in place."""
    if mode not in TRANSPLANT_ARMS:
        raise ValueError('unknown transplant mode: ' + mode)
    if fusion.h_state is None or fusion.z_state is None:
        raise RuntimeError('state transplant requires warm RSSM history')
    batch_size = fusion.h_state.shape[0]
    donors = donor_indices(valid_mask, batch_size)
    # Null donors leave the recipient's own state in place. They are counted
    # separately and cannot silently become a zero-state intervention.
    donor_index = torch.tensor(
        [batch_size - 1 if donor is None else donor for donor in donors],
        device=fusion.h_state.device, dtype=torch.long)
    keep = torch.tensor(
        [donor is not None for donor in donors],
        device=fusion.h_state.device)
    if mode in ('transplant_h', 'transplant_hz'):
        selected = fusion.h_state[donor_index].clone()
        selected[~keep] = fusion.h_state[~keep]
        fusion.h_state = selected
    if mode in ('transplant_z', 'transplant_hz'):
        selected = fusion.z_state[donor_index].clone()
        selected[~keep] = fusion.z_state[~keep]
        fusion.z_state = selected
    return donors


def stub_frame(feat):
    """History-frame return value for arms that suppress the RSSM step.

    R4Det only reads fusion_out[0], [1], [2], [5] on the history branch and
    returns the feature immediately; None recon/kl/stats keeps every
    downstream guard untouched.
    """
    return (feat, None, None, None, None, None)


class ArmState:
    """Per-arm bookkeeping shared by the extract_feat / fusion wrappers."""

    def __init__(self, arm, store_indices):
        self.arm = arm
        self.store_indices = set(store_indices)
        self.role = None
        self.mask = None
        self.batch_offset = 0
        self.history_buffer = []
        self.history_call = 0
        self.history_per_seq = None
        self.current_input = None
        self.current_premask = None
        self.records = {
            'raw_norm': [], 'premask_norm': [], 'residual_norm': [],
            'deployed_delta_norm': [], 'deployed_norm': [],
            'last_hist_valid': [],
        }
        self.stored_features = {}
        self.stored_head_vectors = {}
        self.transplant_donors = []
        self.transplant_null_rows = 0

    def record_current(self, out, model):
        raw = self.current_input.detach().float()
        pre = self.current_premask.detach().float()
        post = out['pts_feats'][0].detach().float()
        batch = raw.shape[0]
        raw64, pre64, post64 = raw.double(), pre.double(), post.double()
        raw_norm = raw64.flatten(1).norm(dim=1)
        pre_norm = pre64.flatten(1).norm(dim=1)
        res_norm = (pre64 - raw64).flatten(1).norm(dim=1)
        post_norm = post64.flatten(1).norm(dim=1)
        # pts_feats[0] is the detector's (B, C, W, H) layout while the fusion
        # input is (B, C, H, W); compare the same elements, not the layout.
        post_matched = post64
        if tuple(post64.shape[2:]) != tuple(raw64.shape[2:]):
            post_matched = post64.permute(0, 1, 3, 2)
        if tuple(pre64.shape[2:]) != tuple(raw64.shape[2:]):
            pre64 = pre64.permute(0, 1, 3, 2)
        delta_norm = (post_matched - raw64).flatten(1).norm(dim=1)
        mask = self.mask
        for i in range(batch):
            index = self.batch_offset + i
            self.records['raw_norm'].append(float(raw_norm[i]))
            self.records['premask_norm'].append(float(pre_norm[i]))
            self.records['residual_norm'].append(float(res_norm[i]))
            self.records['deployed_norm'].append(float(post_norm[i]))
            self.records['deployed_delta_norm'].append(float(delta_norm[i]))
            valid = bool(mask[i]) if mask is not None else True
            self.records['last_hist_valid'].append(valid)
            if index in self.store_indices:
                self.stored_features[index] = post[i].to(torch.float16).cpu()
                head = model.pts_bbox_head(
                    [post[i:i + 1]], cls_logit_residual=None)
                self.stored_head_vectors[index] = \
                    flatten_head_outputs(head).to(torch.float16).cpu()

    def summary(self):
        res = np.asarray(self.records['residual_norm'], dtype=np.float64)
        raw = np.asarray(self.records['raw_norm'], dtype=np.float64)
        delta = np.asarray(self.records['deployed_delta_norm'], dtype=np.float64)
        valid = np.asarray(self.records['last_hist_valid'], dtype=bool)
        out = {}

        def add(name, values):
            values = np.asarray(values, dtype=np.float64)
            values = values[np.isfinite(values)]
            if not values.size:
                out[name] = None
                return
            out[name] = dict(
                n=int(values.size), mean=float(values.mean()),
                median=float(np.median(values)),
                p10=float(np.percentile(values, 10)),
                p90=float(np.percentile(values, 90)),
                max=float(values.max()))

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio_all = res / raw
            ratio_valid = res[valid] / raw[valid]
            delta_all = delta / raw
            delta_valid = delta[valid] / raw[valid]
        add('residual_over_raw_all', ratio_all)
        add('residual_over_raw_history_valid', ratio_valid)
        add('deployed_delta_over_raw_all', delta_all)
        add('deployed_delta_over_raw_history_valid', delta_valid)
        add('residual_abs', res)
        add('raw_abs', raw)
        out['n_samples'] = int(raw.size)
        out['mask_fallback_fraction'] = float((~valid).mean()) if raw.size else None
        out['transplant'] = dict(
            attempted_rows=len(self.transplant_donors),
            null_donor_rows=self.transplant_null_rows,
            non_self_rows=(len(self.transplant_donors)
                           - self.transplant_null_rows))
        return out


def install_arm(model, arm, store_indices):
    """Install one counterfactual on the live detector. Returns (state, restore)."""
    fusion = model.temporal_fusion
    state = ArmState(arm, store_indices)
    # Number of history frames the detector feeds per sequence (seq_len - 1).
    state.history_per_seq = max(0, int(getattr(model, 'seq_len', 4)) - 1)
    orig_forward = fusion.forward           # bound; still carries @auto_fp16
    orig_extract = model.extract_feat       # bound
    extract_sig = inspect.signature(orig_extract)

    def extract_wrapped(*args, **kwargs):
        bound = extract_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        state.role = 'current' if bound.arguments['feat_or_dict'] == 1 else 'history'
        state.mask = bound.arguments.get('is_valid_mask')
        out = orig_extract(*args, **kwargs)
        if state.role == 'current':
            state.record_current(out, model)
        state.role = None
        return out

    def forward_wrapped(feat, **kwargs):
        if state.role == 'history':
            if arm == 'current_only':
                return stub_frame(feat)
            if arm == 'reverse_history':
                state.history_buffer.append(
                    (feat, state.mask, dict(kwargs)))
                return stub_frame(feat)
            if arm in ('hist_last1', 'hist_last2', 'hist_drop_recent'):
                per_seq = state.history_per_seq or 0
                index = state.history_call
                state.history_call += 1
                if index < per_seq:
                    keep_depth = {'hist_last1': 1, 'hist_last2': 2}.get(arm)
                    if keep_depth is not None and index < per_seq - keep_depth:
                        return stub_frame(feat)
                    if arm == 'hist_drop_recent' and index == per_seq - 1:
                        return stub_frame(feat)
                    return orig_forward(feat, **kwargs)
                return orig_forward(feat, **kwargs)
            if arm == 'zero_history':
                feat = torch.zeros_like(feat)
            elif arm == 'shuffle_history' and feat.shape[0] > 1:
                feat = feat.roll(1, dims=0)
            return orig_forward(feat, **kwargs)

        if arm in ('hist_last1', 'hist_last2', 'hist_drop_recent'):
            # every sequence ends with exactly one current-frame call, so this
            # resyncs the depth index even if a whole history step was skipped
            state.history_call = 0
        if arm == 'reverse_history' and state.history_buffer:
            for buffered_feat, buffered_mask, buffered_kwargs in \
                    reversed(state.history_buffer):
                if buffered_mask is None or bool(buffered_mask.any()):
                    orig_forward(buffered_feat, **buffered_kwargs)
                if buffered_mask is not None and bool((~buffered_mask).any()):
                    fusion.reset_for_samples(~buffered_mask)
            state.history_buffer = []

        if arm in TRANSPLANT_ARMS:
            donors = transplant_states(fusion, state.mask, arm)
            state.transplant_donors.extend(donors)
            state.transplant_null_rows += sum(
                donor is None for donor in donors)

        state.current_input = feat
        call_kwargs = dict(kwargs)
        if arm == 'prior_only':
            call_kwargs['use_posterior'] = False
        with latent_hook(fusion, arm):
            out = orig_forward(feat, **call_kwargs)
        state.current_premask = out[0]
        return out

    model.extract_feat = extract_wrapped
    fusion.forward = forward_wrapped

    def restore():
        if 'forward' in fusion.__dict__:
            del fusion.__dict__['forward']
        if 'extract_feat' in model.__dict__:
            del model.__dict__['extract_feat']

    return state, restore


@contextmanager
def latent_hook(fusion, arm):
    """zero_z / shuffle_z (posterior_mu rewrite) and direct_only (residual off).

    Scoped to the current-frame forward only; the history replay never runs
    inside this context.
    """
    handles = []
    if arm in ('zero_z', 'shuffle_z'):
        def z_hook(module, inputs, output):
            if arm == 'zero_z':
                return torch.zeros_like(output)
            if output.shape[0] > 1:
                return output.roll(1, dims=0)
            return output
        handles.append(fusion.posterior_mu.register_forward_hook(z_hook))
    if arm == 'direct_only':
        def proj_hook(module, inputs, output):
            return torch.zeros_like(output)
        handles.append(fusion.output_proj.register_forward_hook(proj_hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def load_stored(arm_dir):
    features_path = arm_dir / 'stored_features.pt'
    heads_path = arm_dir / 'stored_head_vectors.pt'
    if not features_path.exists() or not heads_path.exists():
        return None
    return dict(features=torch.load(str(features_path)),
                heads=torch.load(str(heads_path)))


def paired_l2(arm_values, ref_values):
    """Paired L2 ratio ||arm - ref|| / ||ref|| per stored sample."""
    ratios, head_ratios = [], []
    for index, ref_feat in ref_values['features'].items():
        arm_feat = arm_values['features'].get(index)
        if arm_feat is None:
            continue
        a = arm_feat.double()
        r = ref_feat.double()
        denom = r.norm().item()
        if denom > 0:
            ratios.append((a - r).norm().item() / denom)
        ref_head = ref_values['heads'].get(index)
        arm_head = arm_values['heads'].get(index)
        if ref_head is not None and arm_head is not None:
            rh = ref_head.double()
            denom_h = rh.norm().item()
            if denom_h > 0:
                head_ratios.append(
                    (arm_head.double() - rh).norm().item() / denom_h)
    out = {}
    for name, values in (('feature_l2_ratio', ratios),
                         ('head_l2_ratio', head_ratios)):
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        if not values.size:
            out[name] = None
            continue
        out[name] = dict(
            n=int(values.size), mean=float(values.mean()),
            median=float(np.median(values)),
            p90=float(np.percentile(values, 90)), max=float(values.max()))
    return out


def main():
    args = parse_args()
    arm_list = list(ARMS) if args.arms == 'all' else [
        arm.strip() for arm in args.arms.split(',') if arm.strip()]
    unknown = [arm for arm in arm_list if arm not in ARMS]
    if unknown:
        raise SystemExit('unknown arms: ' + ', '.join(unknown))

    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('4', '5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to exactly one of 4,5,6,7 '
            '(4 = idle probe GPU; 5/6/7 only when the formal run is stopped)')

    import training_old_version
    training_old_version.use_old_version()
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:  # pragma: no cover
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; --help and CPU tests need no GPU')

    out_dir = Path(args.out_dir)
    if args.resume:
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=False)

    raw_cfg = Config.fromfile(args.config)
    # compat_cfg() drops per-split loader keys; read the val batch size first.
    raw_val_spg = raw_cfg.data.get('val', {}).get(
        'samples_per_gpu', raw_cfg.data.get('samples_per_gpu', 1))
    raw_workers = raw_cfg.data.get('val', {}).get(
        'workers_per_gpu', raw_cfg.data.get('workers_per_gpu', 2))
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    full_count = len(dataset)
    if args.limit is not None:
        dataset.data_infos = dataset.data_infos[:args.limit]
    if not len(dataset):
        raise ValueError('empty validation dataset')

    samples_per_gpu = args.samples_per_gpu
    if samples_per_gpu is None:
        samples_per_gpu = raw_val_spg if raw_val_spg else 1
    if args.workers == 2:
        args.workers = raw_workers if raw_workers else 2
    if samples_per_gpu < 2 and any(
            arm in arm_list for arm in BATCH_DONOR_ARMS):
        raise SystemExit(
            'history-shuffle and state-transplant arms need '
            '--samples-per-gpu >= 2')

    cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                               figures_path=str(out_dir / 'figures'))
    (out_dir / 'figures').mkdir(exist_ok=True)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(
        model, args.checkpoint, map_location='cpu', strict=True)
    epoch = checkpoint.get('meta', {}).get('epoch')
    del checkpoint
    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()

    fusion = model.temporal_fusion
    head = model.pts_bbox_head
    validate_fusion_arms(type(fusion).__name__, arm_list)
    if getattr(fusion, 'cls_residual_enabled', False):
        raise ValueError('semantic-readout arms are out of scope for stage 0')
    if model.ped_center_head is not None or not head.use_sigmoid_cls or \
            not head.use_direction_classifier:
        raise ValueError('only the standard sigmoid Anchor3DHead is supported')

    store_indices = []
    if args.store_samples > 0 and len(dataset) > 0:
        step = max(1, len(dataset) // args.store_samples)
        store_indices = list(range(0, len(dataset), step))[:args.store_samples]

    state_sha = fingerprint(model.state_dict())
    sources = [args.config, args.checkpoint, cfg.data.val.ann_file,
               inspect.getfile(type(head.bbox_coder)),
               ROOT / 'mmdet3d/models/detectors/R4Det.py',
               ROOT / 'mmdet3d/models/fusion_layers/rssm_fusion.py',
               ROOT / 'mmdet3d/models/fusion_layers/temporal_r4det_fusion.py',
               ROOT / 'me_rssm/strict_prior_readout_rssm.py',
               ROOT / 'mmdet3d/models/dense_heads/anchor3d_head.py',
               ROOT / 'mmdet3d/core/evaluation/kitti_utils/eval.py',
               ROOT / 'me_rssm/sanity/eval_dump_c.py', __file__]
    report = dict(
        status='running', scope='paired temporal-history necessity',
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=epoch, cuda_visible_devices=visible,
        fusion_type=type(fusion).__name__,
        samples_per_gpu=samples_per_gpu, workers=args.workers,
        save_predictions=not args.no_save_predictions,
        full_val_count=full_count, evaluated_count=len(dataset),
        smoke=args.limit is not None, store_indices=store_indices,
        classes=list(dataset.CLASSES), state_sha=state_sha,
        sources={str(Path(p).resolve()): sha256_file(p) for p in sources},
        arms={}, checks={}, feature_level={}, ap_deltas={})
    cfg.dump(str(out_dir / 'resolved_config.py'))
    report['sources'][str(out_dir / 'resolved_config.py')] = \
        sha256_file(out_dir / 'resolved_config.py')

    def save_report():
        with open(out_dir / 'report.json', 'w') as handle:
            json.dump(report, handle, indent=2, sort_keys=True)

    save_report()
    reference_result = None
    reference_stored = None
    try:
        for arm in arm_list:
            arm_dir = out_dir / f'arm_{arm}'
            if args.resume and (arm_dir / 'summary.json').exists():
                print(f'[resume] skip {arm}')
                with open(arm_dir / 'summary.json') as handle:
                    row = json.load(handle)
                report['arms'][arm] = row
                stored = load_stored(arm_dir)
                if arm == 'reference':
                    reference_result = row
                    reference_stored = stored
                else:
                    if stored is not None and reference_stored is not None:
                        report['feature_level'][arm] = paired_l2(
                            stored, reference_stored)
                    if row.get('ap') and reference_result is not None \
                            and reference_result.get('ap'):
                        ref_ap = reference_result['ap']
                        report['ap_deltas'][arm] = {
                            key: row['ap'][key] - ref_ap[key]
                            for key in ref_ap
                            if isinstance(ref_ap[key], (int, float))
                            and isinstance(row['ap'].get(key), (int, float))}
                        report['ap_deltas'][arm]['--primary--'] = \
                            row['primary_3d_moderate'] - \
                            reference_result['primary_3d_moderate']
                save_report()
                continue
            arm_dir.mkdir(exist_ok=True)
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            fusion.reset_state()
            loader = build_dataloader(
                dataset, samples_per_gpu=samples_per_gpu,
                workers_per_gpu=args.workers, dist=False, shuffle=False,
                seed=0)
            state, restore = install_arm(model, arm, store_indices)
            outputs, input_shas = [], []
            batch_offset = 0
            started = time.time()
            progress = mmcv.ProgressBar(len(dataset))
            try:
                for data in loader:
                    state.batch_offset = batch_offset
                    input_shas.append(fingerprint(data))
                    with torch.no_grad():
                        results = parallel(
                            return_loss=False, rescale=True, **data)
                    batch_offset += len(results)
                    outputs.extend(results)
                    progress.update(len(results))
            finally:
                restore()
            if len(outputs) != len(dataset):
                raise AssertionError('prediction/dataset length mismatch')
            if fingerprint(model.state_dict()) != state_sha:
                raise AssertionError('parameters or persistent buffers changed')
            for path, expected in report['sources'].items():
                if sha256_file(path) != expected:
                    raise AssertionError('source changed during run: ' + path)
            row = dict(
                seconds=time.time() - started, n=len(outputs),
                prediction_sha=fingerprint(outputs), input_sha=input_shas,
                metrics=state.summary())
            stored = dict(features=state.stored_features,
                          heads=state.stored_head_vectors)
            row['ap'] = None
            row['primary_3d_moderate'] = None
            if args.limit is None:
                row['ap'] = dataset.evaluate(
                    outputs, **eval_kwargs_from_cfg(cfg, 'bbox'))
                row['primary_3d_moderate'] = row['ap'].get(PRIMARY)
                with open(arm_dir / 'ap.json', 'w') as handle:
                    json.dump(row['ap'], handle, indent=2, sort_keys=True)
            if not args.no_save_predictions:
                mmcv.dump(outputs, str(arm_dir / 'predictions.pkl'))
            with open(arm_dir / 'summary.json', 'w') as handle:
                json.dump(row, handle, indent=2, sort_keys=True)
            if arm == 'reference':
                reference_result = row
                reference_stored = stored
            elif reference_result is not None:
                if arm == 'identity':
                    exact = row['prediction_sha'] == \
                        reference_result['prediction_sha']
                    report['checks']['identity'] = dict(
                        bit_exact=bool(exact),
                        reference_sha=reference_result['prediction_sha'],
                        identity_sha=row['prediction_sha'])
                    if not exact:
                        raise AssertionError(
                            'identity arm changed deployed predictions')
                if reference_stored is not None:
                    report['feature_level'][arm] = paired_l2(
                        stored, reference_stored)
                if row['ap'] is not None and reference_result['ap'] is not None:
                    ref_ap = reference_result['ap']
                    report['ap_deltas'][arm] = {
                        key: row['ap'][key] - ref_ap[key]
                        for key in ref_ap
                        if isinstance(ref_ap[key], (int, float))
                        and isinstance(row['ap'].get(key), (int, float))}
                    report['ap_deltas'][arm]['--primary--'] = \
                        row['primary_3d_moderate'] - \
                        reference_result['primary_3d_moderate']
            report['arms'][arm] = row
            save_report()
            del outputs, stored
            torch.cuda.empty_cache()
            if state.stored_features:
                torch.save(state.stored_features,
                           str(arm_dir / 'stored_features.pt'))
            if arm == 'reference' and state.stored_head_vectors:
                torch.save(state.stored_head_vectors,
                           str(arm_dir / 'stored_head_vectors.pt'))
        report['status'] = 'smoke_complete_no_ap' if args.limit is not None \
            else 'full_val_complete'
        save_report()
    except BaseException as error:
        report.update(status='failed',
                      error=type(error).__name__ + ': ' + str(error))
        save_report()
        raise

    print('\n[stage-0 history necessity] ' + report['status'])
    for arm in arm_list:
        row = report['arms'].get(arm, {})
        primary = row.get('primary_3d_moderate')
        delta = report['ap_deltas'].get(arm, {}).get('--primary--')
        feat = report['feature_level'].get(arm, {}).get('feature_l2_ratio')
        primary_txt = 'n/a' if primary is None else format(primary, '.4f')
        delta_txt = 'n/a' if delta is None else format(delta, '+.4f')
        feat_txt = 'n/a' if not feat else format(feat['mean'], '.4f')
        print('  {:16s} 3D_mod={}  d(3D_mod)={}  featL2/ref={}'.format(
            arm, primary_txt, delta_txt, feat_txt))
    print(f"\n[json] {out_dir / 'report.json'}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
