import torch


def fold_height(feats, mode='mean'):
    """Reduce the LSS height axis of ``[B, C, X, Y, Z]`` BEV features.

    ``mean`` is the original behaviour: with ``zbound`` giving Z=1 it is a no-op,
    and it stays the default so every existing arm is bit-identical.
    ``channel`` keeps the height axis and folds it into channels (bin-major,
    channel = z * C + c), which only carries new information when the splat
    really produces Z>1. With Z=1 both modes return the same values, which
    tests/test_height_fold.py pins. Rationale:
    docs/c3_height_binning_prereg_20261026.md.
    """
    if mode == 'mean':
        return feats.mean(-1)
    if mode == 'channel':
        b, c, x, y, z = feats.shape
        return feats.permute(0, 4, 1, 2, 3).reshape(b, z * c, x, y)
    raise ValueError(f'unknown height_fold mode: {mode!r}')
