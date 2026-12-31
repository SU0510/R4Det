# Copyright (c) OpenMMLab. All rights reserved.
import mmdet.apis.train as _mmdet_train
from mmdet.apis import train_detector
from mmseg.apis import train_segmentor


def train_model_vod(model,
                    dataset,
                    cfg,
                    distributed=False,
                    validate=False,
                    timestamp=None,
                    meta=None):
    """A function wrapper for launching model training according to cfg.

    Because we need different eval_hook in runner. Should be deprecated in the
    future.
    """

    if cfg.model.type in ['EncoderDecoder3D']:
        train_segmentor(
            model,
            dataset,
            cfg,
            distributed=distributed,
            validate=validate,
            timestamp=timestamp,
            meta=meta)
    else:
        orig_build_ddp = None
        if distributed and cfg.get('gradient_as_bucket_view', False):
            orig_build_ddp = _mmdet_train.build_ddp

            def _build_ddp_with_bucket_view(*args, **kwargs):
                kwargs.setdefault('gradient_as_bucket_view', True)
                return orig_build_ddp(*args, **kwargs)

            _mmdet_train.build_ddp = _build_ddp_with_bucket_view
        try:
            train_detector(
                model,
                dataset,
                cfg,
                distributed=distributed,
                validate=validate,
                timestamp=timestamp,
                meta=meta)
        finally:
            if orig_build_ddp is not None:
                _mmdet_train.build_ddp = orig_build_ddp
