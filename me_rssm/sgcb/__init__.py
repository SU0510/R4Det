"""SGCB: State-Guided Contextual Box refinement for the Anchor3DHead.

Importing this package registers ``SGCBAnchor3DHead`` with the mmdet HEADS
registry so a config can select it with
``pts_bbox_head=dict(type='SGCBAnchor3DHead', sgcb=dict(...))``.

The detector (R4Det) feeds the head the motion-aligned RSSM states published
by ``MotionAlignedRSSMFusion`` (``publish_aligned_states=True``) plus a radar
occupancy channel; see me_rssm/sgcb/sgcb_head.py for the module contract.
"""

from .sgcb_head import SGCBAnchor3DHead, SGCBRefiner

__all__ = ['SGCBAnchor3DHead', 'SGCBRefiner']
