"""Object-query BEV modules.

Package import stays lightweight: the detector is resolved lazily so CPU tests
can import geometry primitives without constructing MMDetection3D.
"""

from importlib import import_module


__all__ = [
    'ObjectBEVQueryBank',
    'ObjectBEVWriter',
    'ObjectBEVR4Det',
    'load_object_bev_checkpoint',
]


def __getattr__(name):
    if name == 'ObjectBEVQueryBank':
        return import_module('.bank', __name__).ObjectBEVQueryBank
    if name == 'ObjectBEVWriter':
        return import_module('.geometry', __name__).ObjectBEVWriter
    if name in ('ObjectBEVR4Det', 'load_object_bev_checkpoint'):
        module = import_module('.detector', __name__)
        return getattr(module, name)
    raise AttributeError(name)
