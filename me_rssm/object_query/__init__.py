"""Object-query detector package.

Imports stay lazy so lightweight aggregation/state tests do not require the
complete detector stack.  Configs import ``me_rssm.object_query.detector``
explicitly; that module registers the head before the detector is built.
"""

__all__ = []
