"""Deterministic-state control for the object-BEV query bank."""

_base_ = ['./TJ4D-R4Det_object_bev_rssm.py']

model = dict(
    object_bev_bank=dict(state_mode='deterministic'),
)
