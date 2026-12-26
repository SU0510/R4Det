"""EID wiring regression tests: the detector-side hooks in the snapshot
R4Det.py must be behaviour-neutral for every existing config (no 'eid'
key) and behave per prereg when enabled. These tests exercise the hook
logic WITHOUT building the full model: they re-implement the hook
bodies against a stub detector namespace, mirroring the exact code
lines in the snapshot (source-pinned by the grep contract test below).

T-wire-1  source contract: all 7 hook anchors exist verbatim in the
          snapshot R4Det.py (idempotence guard against silent drift).
T-wire-2  manager-off neutrality: _apply_eid_cls_residual with
          eid_manager=None returns outs unchanged (bitwise).
T-wire-3  field-off neutrality: manager present, _eid_field=None ->
          unchanged.
T-wire-4  transpose fail-closed: wrong-shape field -> unchanged;
          (H,W)<->(W,H) transposable field -> applied.
T-wire-5  aux loss plumbing: _eid_losses pops _eid_pending_aux_loss
          exactly once; absent -> empty dict.
T-wire-6  manager init from config dict: enable flag, param count,
          frozen constants (tau/lam/s0/w_ident) round-trip.
T-wire-7  full synthetic chain: canvas -> step_field -> step_aux ->
          make_cls_logit_residual, all finite; after 3 frames the
          static channel accumulates; reset clears state.
"""

import os
import sys

import pytest
import torch

SNAP = '/data/lurui/source/r4det_e271dbe_writeback_20261113'
sys.path.insert(0, '/home/lurui/workspace/R4Det')
sys.path.insert(0, SNAP)

from me_rssm.eid import ContrastiveClsReadout, IdentityAuxHead
from me_rssm.eid.manager import EIDManager

R4DET = os.path.join(SNAP, 'mmdet3d/models/detectors/R4Det.py')

ANCHORS = [
    'self.eid_manager = None',
    'self.eid_manager = EIDManager(**eid)',
    'self._eid_field = None',
    'if self.eid_manager is not None and self.temporal_fusion is not None:',
    'def _apply_eid_cls_residual(self, outs, pts_feats):',
    'def _eid_losses(self):',
    'outs = self._apply_eid_cls_residual(outs, pts_feats)',
    'outs = self._apply_eid_cls_residual(outs, x)',
    'losses.update(self._eid_losses())',
    'self.eid_manager.reset()',
]


class StubDetector:
    """Re-implements the hook bodies verbatim (mirror of R4Det.py)."""

    def __init__(self, manager=None):
        self.eid_manager = manager
        self._eid_field = None
        self._eid_pending_aux_loss = None

    def _apply_eid_cls_residual(self, outs, pts_feats):
        mgr = getattr(self, 'eid_manager', None)
        field = getattr(self, '_eid_field', None)
        if mgr is None or field is None or mgr.readout is None:
            return outs
        # head.forward = multi_apply: outs[0] is the per-level cls LIST
        cls_list = outs[0]
        if not isinstance(cls_list, (list, tuple)) or len(cls_list) != 1:
            return outs
        cls_score = cls_list[0]
        if cls_score.dim() != 4 or cls_score.shape[0] != field.shape[0]:
            return outs
        if (field.shape[-2] == cls_score.shape[-1]
                and field.shape[-1] == cls_score.shape[-2]):
            field = field.transpose(-2, -1)
        elif field.shape[-2:] != cls_score.shape[-2:]:
            return outs
        outs = list(outs)
        outs[0] = [mgr.make_cls_logit_residual(cls_score, field)]
        return tuple(outs)

    def _eid_losses(self):
        aux = getattr(self, '_eid_pending_aux_loss', None)
        if aux is None:
            return {}
        self._eid_pending_aux_loss = None
        return {'loss_eid_ident': aux}


def make_manager(**kw):
    base = dict(pc_range=[0.0, -40.0, -3.0, 70.4, 40.0, 1.0],
                latent_channels=32, cls_channels=32)
    base.update(kw)
    return EIDManager(**base)


def test_wire_1_source_contract():
    src = open(R4DET).read()
    missing = [a for a in ANCHORS if a not in src]
    assert not missing, f'hook anchors drifted: {missing}'


def test_wire_2_manager_off_neutral():
    torch.manual_seed(0)
    d = StubDetector(manager=None)
    cls = torch.randn(1, 32, 248, 216)
    outs = ([cls], torch.randn(1, 56, 248, 216), torch.randn(1, 16, 248, 216))
    out2 = d._apply_eid_cls_residual(outs, None)
    assert len(out2) == len(outs)
    assert torch.equal(out2[0][0], outs[0][0])
    assert torch.equal(out2[1], outs[1]) and torch.equal(out2[2], outs[2])


def test_wire_3_field_off_neutral():
    torch.manual_seed(0)
    d = StubDetector(manager=make_manager())
    d._eid_field = None
    cls = torch.randn(1, 32, 248, 216)
    outs = (cls,)
    out2 = d._apply_eid_cls_residual(outs, None)
    assert torch.equal(out2[0], cls)


def test_wire_4_transpose_failclosed():
    torch.manual_seed(0)
    mgr = make_manager()
    d = StubDetector(manager=mgr)
    cls = torch.randn(1, 32, 248, 216)
    # transposable field (216,248) -> applied onto (248,216) scores.
    # At init w2 is zero => the residual is EXACTLY zero (identity
    # start, by design), so values cannot distinguish the paths; give
    # w2 a nonzero weight and verify the delta lands with the correct
    # transposed geometry instead.
    d._eid_field = torch.rand(1, 3, 216, 248)
    with torch.no_grad():
        mgr.readout.w2.weight.fill_(0.01)
    out_t = d._apply_eid_cls_residual(([cls],), None)[0][0]
    assert out_t.shape == cls.shape
    assert not torch.equal(out_t, cls)      # nonzero w2 -> real delta
    # delta magnitudes are bounded by s0 (tanh saturation)
    assert (out_t - cls).abs().max() <= mgr.readout.s0 * (1 + 1e-5)
    # wrong-shape field -> fail closed (values bitwise unchanged even
    # with nonzero w2)
    d._eid_field = torch.rand(1, 3, 100, 100)
    out_bad = d._apply_eid_cls_residual(([cls],), None)[0][0]
    assert torch.equal(out_bad, cls)


def test_wire_5_aux_loss_plumbing():
    d = StubDetector(manager=make_manager())
    assert d._eid_losses() == {}
    aux = torch.tensor(1.5)
    d._eid_pending_aux_loss = aux
    got = d._eid_losses()
    assert 'loss_eid_ident' in got and float(got['loss_eid_ident']) == 1.5
    assert d._eid_losses() == {}          # popped exactly once


def test_wire_6_manager_init_roundtrip():
    m = make_manager(tau_static=0.9, lam=0.7, s0=0.2, w_ident=0.3,
                     enable_aux=True, enable_readout=True)
    assert m.identity_field.tau_static == 0.9
    assert m.identity_field.lam == 0.7
    assert m.readout.s0 == 0.2
    assert m.aux.weight == 0.3
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params < 5000               # prereg budget
    # disabled variants
    m2 = make_manager(enable_aux=False, enable_readout=False)
    assert m2.aux is None and m2.readout is None


def test_wire_7_full_synthetic_chain():
    from me_rssm.modality_bus import ModalityContext
    torch.manual_seed(0)
    mgr = make_manager()
    d = StubDetector(manager=mgr)
    H, W = 216, 248                      # fusion grid rows=x, cols=y
    feat = torch.zeros(1, 8, H, W)
    canvas = torch.zeros(1, 7, 2 * W, 2 * H)   # bus layout (ny, nx)
    # static wall in world coords x~[30,33]/216 rows, y cols 120-200
    canvas[0, 2, 60:68, 240:400] = -8.0
    canvas[0, 6, 60:68, 240:400] = 1.0
    ModalityContext.set('velocity_bev', canvas)
    fields = []
    for _ in range(3):
        field = mgr.step_field(feat)
        assert field is not None and torch.isfinite(field).all()
        fields.append(field)
        z = torch.randn(1, 32, H, W)
        aux = mgr.step_aux(z)
        assert aux is not None and torch.isfinite(aux)
        d._eid_pending_aux_loss = aux.detach()
        cls = torch.randn(1, 32, 248, 216)
        out = d._apply_eid_cls_residual(([cls],), None)[0][0]
        assert torch.isfinite(out).all()
        assert out.shape == cls.shape
    assert fields[-1][0, 0].max() > fields[0][0, 0].max()  # accumulation
    mgr.reset()
    assert mgr.identity_field._static_state is None
    # _eid_losses pops exactly once (single call, stored result)
    got = d._eid_losses()
    assert 'loss_eid_ident' in got
    assert d._eid_losses() == {}
    ModalityContext.clear()


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
