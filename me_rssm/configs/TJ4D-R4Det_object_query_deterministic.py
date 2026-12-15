"""Deterministic-state control for the object-query detector."""

_base_ = ['./TJ4D-R4Det_object_query_rssm.py']

model = dict(
    pts_bbox_head=dict(state_mode='deterministic'),
)
