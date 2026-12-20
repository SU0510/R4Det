import importlib.util
import sys
from pathlib import Path

import pytest
import torch


_PATH = Path(__file__).resolve().parents[1] / 'me_rssm' / 'object_query' / 'state.py'
_SPEC = importlib.util.spec_from_file_location('_object_query_state_test', _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
ObjectQueryRSSM = _MODULE.ObjectQueryRSSM


_B, _K = 2, 3
_F, _H, _Z, _A = 8, 6, 4, 3


def _model(mode='rssm'):
    torch.manual_seed(7)
    return ObjectQueryRSSM(
        feature_dim=_F, hidden_dim=_H, latent_dim=_Z,
        anchor_dim=_A, mode=mode, min_std=0.1)


def _inputs(batch=_B, num_queries=_K):
    torch.manual_seed(11)
    return (torch.randn(batch, num_queries, _H),
            torch.randn(batch, num_queries, _Z),
            torch.randn(batch, num_queries, _A))


def _observation(batch=_B, num_queries=_K):
    return torch.randn(batch, num_queries, _F)


def test_shapes_bounds_and_prior_is_untouched_by_update():
    model = _model().eval()
    h, z, anchor = _inputs()
    prior = model.predict(h, z, anchor)
    assert set(prior) == {'h', 'mu_p', 'log_std_p', 'feature'}
    assert prior['h'].shape == (_B, _K, _H)
    assert prior['mu_p'].shape == (_B, _K, _Z)
    assert prior['log_std_p'].shape == (_B, _K, _Z)
    assert prior['feature'].shape == (_B, _K, _F)

    prior_before = {key: value.clone() for key, value in prior.items()}
    out = model.update(prior, _observation())
    assert set(out) == {
        'h', 'z', 'mu_q', 'log_std_q', 'mu_p', 'log_std_p',
        'feature', 'kl'}
    assert out['z'].shape == (_B, _K, _Z)
    assert out['mu_q'].shape == (_B, _K, _Z)
    assert out['log_std_q'].shape == (_B, _K, _Z)
    assert out['feature'].shape == (_B, _K, _F)
    assert out['kl'].shape == (_B, _K)

    for key, value in prior.items():
        assert torch.equal(value, prior_before[key])
    assert torch.equal(out['h'], prior['h'])
    assert torch.equal(out['mu_p'], prior['mu_p'])
    assert torch.equal(out['log_std_p'], prior['log_std_p'])
    for log_std in (out['log_std_p'], out['log_std_q']):
        std = log_std.exp()
        assert torch.isfinite(std).all()
        assert (std >= model.min_std).all()
        assert (std <= 1.0).all()
    assert torch.isfinite(out['kl']).all()
    assert (out['kl'] >= 0).all()


def test_finite_gradients_for_both_modes():
    for mode in ('rssm', 'deterministic'):
        model = _model(mode).train()
        h, z, anchor = _inputs()
        prior = model.predict(h, z, anchor)
        out = model.update(prior, _observation(), deterministic=False)
        loss = prior['feature'].square().mean() + out['feature'].square().mean()
        loss = loss + out['mu_q'].square().mean() + out['kl'].mean()
        loss.backward()
        unused = ({'prior_mu.weight', 'prior_mu.bias',
                   'prior_log_std.weight', 'prior_log_std.bias',
                   'posterior_log_std.weight', 'posterior_log_std.bias'}
                  if mode == 'deterministic' else set())
        for name, parameter in model.named_parameters():
            if name in unused:
                assert parameter.grad is None, name
                continue
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name


def test_eval_is_repeatable_and_training_sampling_is_seeded():
    model = _model().eval()
    h, z, anchor = _inputs()
    prior = model.predict(h, z, anchor)
    obs = _observation()
    first = model.update(prior, obs)
    second = model.update(prior, obs)
    for key in first:
        assert torch.equal(first[key], second[key]), key

    model.train()
    torch.manual_seed(123)
    first = model.update(prior, obs)
    torch.manual_seed(123)
    second = model.update(prior, obs)
    for key in first:
        assert torch.equal(first[key], second[key]), key
    assert not torch.allclose(first['z'], first['mu_q'])


def test_deterministic_control_uses_mean_and_zero_kl():
    model = _model('deterministic').train()
    h, z, anchor = _inputs()
    prior = model.predict(h, z, anchor)
    out = model.update(prior, _observation(), deterministic=False)
    assert torch.equal(out['z'], out['mu_q'])
    assert torch.equal(out['kl'], torch.zeros_like(out['kl']))


def test_empty_query_bank_is_supported():
    model = _model('deterministic').eval()
    h, z, anchor = _inputs(num_queries=0)
    prior = model.predict(h, z, anchor)
    out = model.update(prior, _observation(num_queries=0))
    assert prior['h'].shape == (_B, 0, _H)
    assert prior['mu_p'].shape == (_B, 0, _Z)
    assert out['z'].shape == (_B, 0, _Z)
    assert out['kl'].shape == (_B, 0)


def test_mismatched_object_shapes_are_rejected():
    model = _model()
    h, z, anchor = _inputs()
    with pytest.raises(ValueError, match='share \\[B, K\\]'):
        model.predict(h, z[:1], anchor)
    prior = model.predict(h, z, anchor)
    with pytest.raises(ValueError, match='observation \\[B, K\\]'):
        model.update(prior, _observation(batch=1))
    with pytest.raises(ValueError, match='feature_dim'):
        model.update(prior, _observation().new_empty(_B, _K, _F + 1))


def test_calls_do_not_leak_recurrent_state():
    model = _model().eval()
    h, z, anchor = _inputs()
    prior = model.predict(h, z, anchor)
    obs = _observation()
    first = model.update(prior, obs)

    other_h, other_z, other_anchor = _inputs(batch=4, num_queries=5)
    other_prior = model.predict(other_h, other_z, other_anchor)
    model.update(other_prior, _observation(batch=4, num_queries=5))

    second = model.update(prior, obs)
    for key in first:
        assert torch.equal(first[key], second[key]), key
    assert not hasattr(model, 'h_state')
    assert not hasattr(model, 'z_state')
