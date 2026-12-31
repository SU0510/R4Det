"""CPU contract for the C3 height fold (docs/c3_height_binning_prereg_20261026.md).

The whole point of the flag is that the default path is untouched: with the
mainline ``zbound`` the splat yields Z=1, so ``channel`` must reproduce ``mean``
bit-for-bit. With Z>1 it must keep every bin and not mix them.
"""
import torch

from mmdet3d.models.utils.height_fold import fold_height


def test_mean_is_the_single_bin_reference():
    feats = torch.randn(2, 4, 3, 5, 1)
    torch.testing.assert_close(fold_height(feats, 'mean'), feats[..., 0])
    torch.testing.assert_close(fold_height(feats, 'channel'), feats[..., 0])


def test_channel_keeps_every_bin_without_mixing():
    feats = torch.arange(2 * 2 * 1 * 1 * 3, dtype=torch.float32).view(2, 2, 1, 1, 3)
    folded = fold_height(feats, 'channel')
    assert folded.shape == (2, 6, 1, 1)
    # bin-major layout: channel = z * C + c
    for b in range(2):
        for z in range(3):
            for c in range(2):
                assert folded[b, z * 2 + c, 0, 0] == feats[b, c, 0, 0, z]
    # each bin's own values survive: no bin is an average of the others
    assert not torch.allclose(folded[:, 0], folded[:, 2])


def test_channel_preserves_gradients_per_bin():
    feats = torch.zeros(1, 2, 1, 1, 3, requires_grad=True)
    fold_height(feats, 'channel').sum().backward()
    # every element feeds exactly one output channel, so all grads are 1
    assert torch.allclose(feats.grad, torch.ones_like(feats))


def test_rejects_unknown_mode():
    try:
        fold_height(torch.zeros(1, 1, 1, 1, 1), 'bins')
    except ValueError as err:
        assert 'height_fold' in str(err)
    else:
        raise AssertionError('unknown mode must not be silently accepted')


def test_detector_flag_defaults_to_mean():
    import inspect
    from mmdet3d.models.detectors.R4Det import R4Det
    default = inspect.signature(R4Det.__init__).parameters['height_fold'].default
    assert default == 'mean'
