"""CPU contracts for the loss/module gradient attribution probe."""

import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'object_bev_gradient_attribution',
    ROOT / 'me_rssm/sanity/attribute_object_bev_gradients.py')
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def test_loss_groups_are_disjoint_and_cover_training_keys():
    expected = {
        'loss_cls[0]': 'main_dense_head',
        'bev_mask_ce_loss_former': 'main_aux',
        'object_bev.loss_cls': 'query_final',
        'object_bev.d0.loss_bbox': 'query_d0',
        'object_bev.d1.loss_bbox': 'query_d1',
        'object_bev.loss_prior_box': 'prior_supervision',
        'object_bev.loss_prior_occupancy': 'prior_supervision',
        'object_bev.loss_kl': 'kl',
        'object_bev.loss_posterior_occupancy': 'recon_occupancy_proxy',
    }
    assert {key: PROBE.loss_group(key) for key in expected} == expected


def test_module_buckets_keep_frontend_aggregate_and_subgroups():
    assert PROBE.module_groups_for(
        'object_bev_bank.state_module.transition.weight') == ('state',)
    assert PROBE.module_groups_for('object_bev_bank.cls_head.weight') == (
        'bank_other',)
    assert PROBE.module_groups_for('object_bev_writer.projection.weight') == (
        'writer',)
    assert PROBE.module_groups_for('pts_bbox_head.cls.weight') == (
        'dense_head',)
    assert PROBE.module_groups_for('rangeview_foreground.conv.weight') == (
        'frontend', 'frontend_rangeview')
    assert PROBE.module_groups_for('img_backbone.conv.weight') == (
        'frontend', 'frontend_other')


def test_classify_losses_ignores_detached_diagnostics():
    losses = {
        'loss_cls': torch.tensor(1.0, requires_grad=True),
        'object_bev.loss_kl': torch.tensor(2.0, requires_grad=True),
        'object_bev.kl_raw': torch.tensor(3.0),
        'object_bev.posterior_match_count': torch.tensor(4.0),
    }
    grouped = PROBE.classify_losses(PROBE.flatten_losses(losses))
    assert grouped['main_dense_head'] == ['loss_cls']
    assert grouped['kl'] == ['object_bev.loss_kl']
    assert sum(len(keys) for keys in grouped.values()) == 2


def test_flatten_losses_accepts_runner_style_lists():
    losses = {
        'loss_cls': [
            torch.tensor(1.0, requires_grad=True),
            torch.tensor(2.0, requires_grad=True),
        ],
        'loss_dir': (torch.tensor(3.0, requires_grad=True),),
        'detached': torch.tensor(4.0),
    }
    flat = PROBE.flatten_losses(losses)
    assert sorted(flat) == ['loss_cls[0]', 'loss_cls[1]', 'loss_dir[0]']
    assert float(PROBE.loss_sum(flat, sorted(flat))) == 6.0


def test_gradient_snapshot_reports_exact_parameter_and_group_norms():
    class State(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([3.0, 4.0]))

    class Bank(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.state_module = State()

    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.object_bev_bank = Bank()

    model = Holder()
    parameter = model.object_bev_bank.state_module.weight
    (parameter.square().sum()).backward()
    stats = PROBE._gradient_snapshot(
        model, PROBE._parameter_buckets(model))
    assert stats['nonfinite_param_count'] == 0
    assert abs(stats['modules']['state']['norm'] - 10.0) < 1e-6
    assert stats['modules']['state']['max_param']['name'] == (
        'object_bev_bank.state_module.weight')
    assert stats['modules']['bank_other']['grad_tensor_count'] == 0
