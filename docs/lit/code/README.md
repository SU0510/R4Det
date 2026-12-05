# Literature code references

These modules are small, clean-room PyTorch references to mechanisms described in the literature cards. They are **not official implementations** and must not replace audited production operators without numerical parity tests.

| Module | Reference | Use |
| --- | --- | --- |
| `ranking_quality.py` | GFL/QFL, VarifocalNet, TOOD, AP-style ranking | Loss shape, gradient direction, and candidate-score semantics |
| `long_tail.py` | Class-Balanced Loss, Seesaw, LT3D hierarchy, logit adjustment | Reweighting and train-only hierarchy prototypes |
| `active_sampling.py` | AS-Det | Straight-through point weights and detached focal-KL weighting |
| `uncertainty.py` | Temperature scaling, evidential DL, MC dropout | Calibration and uncertainty metric prototypes |

## Run tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/lurui/envs/miniforge3/envs/r4det/bin/python \
  -m pytest -q tests/test_lit_reference_code.py
```

The plugin-autoload setting isolates this small suite from project-wide Hydra/MMLab pytest plugins. Tests are CPU-only and require PyTorch.

## Official-code boundary

Official repositories, immutable commits, licenses, and key files are recorded in `../CODE_INDEX.md` and `../code_index.json`.

- `AP-Loss` uses a custom backward rule; `pairwise_ranking_loss()` is only a differentiable ranking surrogate.
- `AS-Det` is GPL-3.0. `active_sampling.py` is a mathematical clean-room reference, not copied source.
- QFL and Varifocal formulas are also available in Apache-2.0 MMDetection-derived repositories; use the pinned entries in the index when exact behavior matters.
- SGCB, SGCB-Q, and BASQ production code lives in `/data/lurui/source/r4det_sgcbq_20261125`, not in this directory or the main repository's import path.
