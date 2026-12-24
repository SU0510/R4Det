"""CPU-only contract tests for the standalone BEV object RSSM state."""

import importlib.util
import inspect
import math
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch


_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = '_object_bev_state_test'
_PACKAGE_ROOT = _ROOT / 'me_rssm'


def _install_package(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_install_package(_PACKAGE, _PACKAGE_ROOT)
_install_package(_PACKAGE + '.object_query', _PACKAGE_ROOT / 'object_query')
_install_package(_PACKAGE + '.object_bev', _PACKAGE_ROOT / 'object_bev')
_OLD_STATE = _load_module(
    _PACKAGE + '.object_query.state',
    _PACKAGE_ROOT / 'object_query' / 'state.py')
_MODULE = _load_module(
    _PACKAGE + '.object_bev.state',
    _PACKAGE_ROOT / 'object_bev' / 'state.py')
ObjectQueryRSSM = _OLD_STATE.ObjectQueryRSSM
ObjectBEVRSSM = _MODULE.ObjectBEVRSSM


_B, _K = 2, 3
_F, _H, _Z, _A = 8, 6, 4, 3


def _model(mode='rssm'):
    torch.manual_seed(7)
    return ObjectBEVRSSM(
        feature_dim=_F,
        hidden_dim=_H,
        latent_dim=_Z,
        anchor_dim=_A,
        mode=mode,
    )


def _inputs(batch=_B, num_queries=_K):
    torch.manual_seed(11)
    return (
        torch.randn(batch, num_queries, _H),
        torch.randn(batch, num_queries, _Z),
        torch.randn(batch, num_queries, _A),
    )


def _observation(batch=_B, num_queries=_K):
    torch.manual_seed(13)
    return torch.randn(batch, num_queries, _F)


def test_import_is_independent_of_mmdet_and_cuda():
    # Other tests may legitimately import mmdet; check our loader in isolation.
    script = '''
import runpy
import sys
import torch

assert not torch.cuda.is_initialized()
before = set(sys.modules)
# Execute this file's exact standalone loader, without running its test functions.
namespace = runpy.run_path(sys.argv[1])
assert namespace['ObjectBEVRSSM'].__mro__[1] is namespace['ObjectQueryRSSM']
added = set(sys.modules) - before
assert not any(
    name == 'mmdet' or name.startswith('mmdet.')
    or name == 'mmdet3d' or name.startswith('mmdet3d.')
    for name in added), sorted(added)
assert not torch.cuda.is_initialized()
'''
    result = subprocess.run(
        [sys.executable, '-c', script, str(Path(__file__).resolve())],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_defaults_predict_signature_and_no_current_input():
    model = ObjectBEVRSSM()
    assert model.feature_dim == 128
    assert model.hidden_dim == 128
    assert model.latent_dim == 32
    assert model.anchor_dim == 8
    assert model.mode == 'rssm'

    signature = inspect.signature(ObjectBEVRSSM.predict)
    assert list(signature.parameters) == [
        'self', 'h_prev', 'z_prev', 'anchor_encoding']
    for forbidden in ('current', 'current_observation', 'gt'):
        assert forbidden not in signature.parameters

    deterministic = ObjectBEVRSSM(mode='deterministic')
    assert deterministic.mode == 'deterministic'
    with pytest.raises(ValueError, match="mode must be"):
        ObjectBEVRSSM(mode='invalid')


def test_shapes_diagnostics_and_prior_contract():
    model = _model().eval()
    h, z, anchor = _inputs()
    prior = model.predict(h, z, anchor)
    assert set(prior) == {'h', 'mu_p', 'log_std_p', 'feature'}
    assert prior['h'].shape == (_B, _K, _H)
    assert prior['mu_p'].shape == (_B, _K, _Z)
    assert prior['log_std_p'].shape == (_B, _K, _Z)
    assert prior['feature'].shape == (_B, _K, _F)

    prior_before = {key: value.clone() for key, value in prior.items()}
    output = model.update(prior, _observation())
    required = {
        'h', 'z', 'mu_q', 'log_std_q', 'mu_p', 'log_std_p', 'feature',
        'kl', 'kl_raw', 'kl_dyn', 'kl_rep', 'kl_per_dim',
        'free_nats_fraction', 'posterior_std_mean',
    }
    assert required.issubset(output)
    assert 'recon' not in output
    assert output['z'].shape == (_B, _K, _Z)
    assert output['kl'].shape == (_B, _K)
    assert output['kl_raw'].shape == (_B, _K)
    assert output['kl_dyn'].shape == (_B, _K)
    assert output['kl_rep'].shape == (_B, _K)
    assert output['kl_per_dim'].shape == (_B, _K, _Z)
    assert output['free_nats_fraction'].shape == ()
    assert output['posterior_std_mean'].shape == ()
    assert not output['kl_per_dim'].requires_grad
    assert not output['free_nats_fraction'].requires_grad
    assert not output['posterior_std_mean'].requires_grad

    for key, value in prior.items():
        assert torch.equal(value, prior_before[key]), key
    for log_std in (output['log_std_p'], output['log_std_q']):
        std = log_std.exp()
        assert torch.isfinite(std).all()
        assert (std >= model.min_std - 1e-6).all()
        assert (std <= model.max_std + 1e-6).all()
    assert 0.0 <= output['free_nats_fraction'].item() <= 1.0
    assert torch.isfinite(output['kl']).all()
    assert (output['kl'] >= 0.0).all()


def test_std_is_smooth_bounded_and_initialized_at_half():
    model = _model()
    for head in (model.prior_log_std, model.posterior_log_std):
        assert torch.equal(head.weight, torch.zeros_like(head.weight))
        initialized = model._constrain_log_std(head.bias).exp()
        torch.testing.assert_close(
            initialized, torch.full_like(initialized, 0.5),
            atol=1e-6, rtol=0.0)

    h, z, anchor = _inputs()
    prior = model.eval().predict(h, z, anchor)
    output = model.update(prior, _observation())
    torch.testing.assert_close(
        prior['log_std_p'].exp(), torch.full_like(prior['log_std_p'], 0.5),
        atol=1e-6, rtol=0.0)
    torch.testing.assert_close(
        output['log_std_q'].exp(), torch.full_like(output['log_std_q'], 0.5),
        atol=1e-6, rtol=0.0)

    raw = torch.linspace(-20.0, 20.0, 401, requires_grad=True)
    log_std = model._constrain_log_std(raw)
    std = log_std.exp()
    assert torch.isfinite(std).all()
    assert (std >= model.min_std - 1e-7).all()
    assert (std <= model.max_std + 1e-7).all()
    interior = raw.detach().abs() <= 5.0
    assert (std[interior] > model.min_std).all()
    assert (std[interior] < model.max_std).all()
    log_std.sum().backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()

    biases = torch.stack([
        model.prior_log_std.bias.mean(),
        model.posterior_log_std.bias.mean(),
    ])
    initialized = model._constrain_log_std(biases).exp()
    assert (initialized > model.min_std).all()
    assert (initialized < model.max_std).all()


def test_eval_uses_mean_and_train_samples():
    model = _model().eval()
    h, z, anchor = _inputs()
    prior = model.predict(h, z, anchor)
    observation = _observation()
    first = model.update(prior, observation)
    second = model.update(prior, observation)
    torch.testing.assert_close(first['z'], first['mu_q'])
    for key in first:
        assert torch.equal(first[key], second[key]), key

    model.train()
    torch.manual_seed(123)
    first = model.update(prior, observation)
    torch.manual_seed(123)
    second = model.update(prior, observation)
    for key in first:
        assert torch.equal(first[key], second[key]), key
    assert not torch.allclose(first['z'], first['mu_q'])


def test_deterministic_mode_keeps_mean_and_zero_kl_diagnostics():
    model = _model('deterministic').train()
    h, z, anchor = _inputs()
    prior = model.predict(h, z, anchor)
    output = model.update(prior, _observation(), deterministic=False)

    assert torch.equal(output['z'], output['mu_q'])
    assert torch.equal(output['kl'], torch.zeros_like(output['kl']))
    assert torch.equal(output['kl_raw'], torch.zeros_like(output['kl_raw']))
    assert torch.equal(output['kl_dyn'], torch.zeros_like(output['kl_dyn']))
    assert torch.equal(output['kl_rep'], torch.zeros_like(output['kl_rep']))
    assert torch.equal(
        output['kl_per_dim'], torch.zeros_like(output['kl_per_dim']))
    assert output['free_nats_fraction'].item() == 0.0
    assert output['posterior_std_mean'].item() > 0.0


def test_empty_query_bank_has_zero_posterior_std_diagnostic():
    model = _model().eval()
    h, z, anchor = _inputs(num_queries=0)
    prior = model.predict(h, z, anchor)
    output = model.update(prior, _observation(num_queries=0))

    assert output['posterior_std_mean'].shape == ()
    assert output['posterior_std_mean'].item() == 0.0
    assert output['free_nats_fraction'].item() == 0.0
    assert output['kl'].shape == (_B, 0)
    assert output['kl_per_dim'].shape == (_B, 0, _Z)


def _directional_inputs():
    q_mean = torch.full((1, 1, _Z), 2.0, requires_grad=True)
    q_log_std = torch.full(
        (1, 1, _Z), math.log(0.7), requires_grad=True)
    p_mean = torch.zeros(1, 1, _Z, requires_grad=True)
    p_log_std = torch.full(
        (1, 1, _Z), math.log(0.5), requires_grad=True)
    return q_mean, q_log_std, p_mean, p_log_std


def test_directional_stop_grads_route_each_kl_term():
    model = _model()

    q_mean, q_log_std, p_mean, p_log_std = _directional_inputs()
    terms = model._kl_terms(q_mean, q_log_std, p_mean, p_log_std)
    assert terms['kl_dyn'].item() > model.free_nats
    terms['kl_dyn'].sum().backward()
    assert q_mean.grad is None
    assert q_log_std.grad is None
    assert p_mean.grad is not None
    assert p_log_std.grad is not None
    assert p_mean.grad.abs().sum() > 0.0
    assert p_log_std.grad.abs().sum() > 0.0

    q_mean, q_log_std, p_mean, p_log_std = _directional_inputs()
    terms = model._kl_terms(q_mean, q_log_std, p_mean, p_log_std)
    assert terms['kl_rep'].item() > model.free_nats
    terms['kl_rep'].sum().backward()
    assert q_mean.grad is not None
    assert q_log_std.grad is not None
    assert p_mean.grad is None
    assert p_log_std.grad is None
    assert q_mean.grad.abs().sum() > 0.0
    assert q_log_std.grad.abs().sum() > 0.0


def test_free_nats_is_per_query_and_saturates_kl_gradient():
    model = _model()
    q_mean = torch.zeros(2, 3, _Z, requires_grad=True)
    q_log_std = torch.full(
        (2, 3, _Z), math.log(0.5), requires_grad=True)
    p_mean = torch.zeros(2, 3, _Z, requires_grad=True)
    p_log_std = torch.full(
        (2, 3, _Z), math.log(0.5), requires_grad=True)

    terms = model._kl_terms(q_mean, q_log_std, p_mean, p_log_std)
    assert (terms['kl_dyn'] < model.free_nats).all()
    assert (terms['kl_rep'] < model.free_nats).all()
    torch.testing.assert_close(
        terms['kl'],
        torch.full((2, 3), model.dyn_weight * model.free_nats
                   + model.rep_weight * model.free_nats))
    assert terms['free_nats_fraction'].item() == 1.0

    terms['kl'].sum().backward()
    for tensor in (q_mean, q_log_std, p_mean, p_log_std):
        assert tensor.grad is not None
        assert torch.equal(tensor.grad, torch.zeros_like(tensor.grad))
