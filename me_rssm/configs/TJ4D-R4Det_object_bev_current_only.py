"""Current-observation-only control with the same three-frame supervision."""

_base_ = ['./TJ4D-R4Det_object_bev_deterministic.py']

model = dict(
    use_history=False,
)
