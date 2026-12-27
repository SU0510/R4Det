
from collections import OrderedDict
from math import isfinite as math_isfinite
from os import path as osp

import mmcv
import torch
import torch.distributed as dist
from mmcv.parallel import DataContainer as DC
from mmcv.runner import auto_fp16

from mmdet3d.core import Box3DMode, Coord3DMode, show_result
from mmdet.models.detectors import BaseDetector


class Base3DDetector(BaseDetector):
    """Base class for detectors."""

    def forward_test(self, points, img_metas, img=None, **kwargs):
        """
        Args:
            points (list[torch.Tensor]): the outer list indicates test-time
                augmentations and inner torch.Tensor should have a shape NxC,
                which contains all points in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch
            img (list[torch.Tensor], optional): the outer
                list indicates test-time augmentations and inner
                torch.Tensor should have a shape NxCxHxW, which contains
                all images in the batch. Defaults to None.
        """
        for var, name in [(points, 'points'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))

        num_augs = len(points)
        if num_augs != len(img_metas):
            raise ValueError(
                'num of augmentations ({}) != num of image meta ({})'.format(
                    len(points), len(img_metas)))

        if num_augs == 1:
            img = [img] if img is None else img
            return self.simple_test(points[0], img_metas[0], img[0], **kwargs)
        else:
            return self.aug_test(points, img_metas, img, **kwargs)

    @auto_fp16(apply_to=('img', 'points'))
    def forward(self, return_loss=True, **kwargs):
        """Calls either forward_train or forward_test depending on whether
        return_loss=True.

        Note this setting will change the expected inputs. When
        `return_loss=True`, img and img_metas are single-nested (i.e.
        torch.Tensor and list[dict]), and when `resturn_loss=False`, img and
        img_metas should be double nested (i.e.  list[torch.Tensor],
        list[list[dict]]), with the outer list indicating test time
        augmentations.
        """
        if return_loss:
            return self.forward_train(**kwargs)
        else:
            return self.forward_test(**kwargs)

    def show_results(self, data, result, out_dir, show=False, score_thr=None):
        """Results visualization.

        Args:
            data (list[dict]): Input points and the information of the sample.
            result (list[dict]): Prediction results.
            out_dir (str): Output directory of visualization result.
            show (bool, optional): Determines whether you are
                going to show result by open3d.
                Defaults to False.
            score_thr (float, optional): Score threshold of bounding boxes.
                Default to None.
        """
        for batch_id in range(len(result)):
            if isinstance(data['points'][0], DC):
                points = data['points'][0]._data[0][batch_id].numpy()
            elif mmcv.is_list_of(data['points'][0], torch.Tensor):
                points = data['points'][0][batch_id]
            else:
                ValueError(f"Unsupported data type {type(data['points'][0])} "
                           f'for visualization!')
            if isinstance(data['img_metas'][0], DC):
                pts_filename = data['img_metas'][0]._data[0][batch_id][
                    'pts_filename']
                box_mode_3d = data['img_metas'][0]._data[0][batch_id][
                    'box_mode_3d']
            elif mmcv.is_list_of(data['img_metas'][0], dict):
                pts_filename = data['img_metas'][0][batch_id]['pts_filename']
                box_mode_3d = data['img_metas'][0][batch_id]['box_mode_3d']
            else:
                ValueError(
                    f"Unsupported data type {type(data['img_metas'][0])} "
                    f'for visualization!')
            file_name = osp.split(pts_filename)[-1].split('.')[0]

            assert out_dir is not None, 'Expect out_dir, got none.'

            pred_bboxes = result[batch_id]['boxes_3d']
            pred_labels = result[batch_id]['labels_3d']

            if score_thr is not None:
                mask = result[batch_id]['scores_3d'] > score_thr
                pred_bboxes = pred_bboxes[mask]
                pred_labels = pred_labels[mask]

            # for now we convert points and bbox into depth mode
            if (box_mode_3d == Box3DMode.CAM) or (box_mode_3d
                                                  == Box3DMode.LIDAR):
                points = Coord3DMode.convert_point(points, Coord3DMode.LIDAR,
                                                   Coord3DMode.DEPTH)
                pred_bboxes = Box3DMode.convert(pred_bboxes, box_mode_3d,
                                                Box3DMode.DEPTH)
            elif box_mode_3d != Box3DMode.DEPTH:
                ValueError(
                    f'Unsupported box_mode_3d {box_mode_3d} for conversion!')
            pred_bboxes = pred_bboxes.tensor.cpu().numpy()
            show_result(
                points,
                None,
                pred_bboxes,
                out_dir,
                file_name,
                show=show,
                pred_labels=pred_labels)

    # ------------------------------------------------------------------ #
    # Single-sync loss parsing (2026-11-24, infrastructure-only change).
    #
    # Upstream mmdet BaseDetector._parse_losses calls .item() on every
    # log_var every iteration (30+ keys for R4Det => 30+ GPU->CPU syncs),
    # which repeatedly drains the CPU/GPU pipeline and keeps GPU util at
    # 67-89%. This override batches ALL per-key readbacks into ONE D2H
    # copy and additionally exposes a precomputed finite flag for the
    # NaNGuardCumulativeOptimizerHook (saves its per-iter isfinite sync).
    #
    # BIT-EQUALITY CONTRACT (vs upstream):
    # - same .mean() calls, same insertion order, same 'loss'-substring
    #   summation order as upstream (rssm_fusion relies on the naming
    #   rule to keep diagnostics out of the total);
    # - same dist.all_reduce(div world_size) math, folded into ONE
    #   all_reduce over a stacked vector (per-element reduction is
    #   independent, so results are elementwise identical);
    # - float(host[i]) is the same number .item() would return;
    # - the finite flag is isfinite() of the TOTAL loss only, matching
    #   what the guard's `_is_finite_scalar(runner.outputs['loss'])`
    #   would compute (diagnostic stats going NaN do NOT flip it).
    # Nothing here touches RNG or the autograd graph: the weight
    # trajectory is bit-identical to the upstream path.
    # ------------------------------------------------------------------ #
    def _parse_losses_fused(self, losses):
        log_vars = OrderedDict()
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                log_vars[loss_name] = loss_value.mean()
            elif isinstance(loss_value, list):
                log_vars[loss_name] = sum(_loss.mean() for _loss in loss_value)
            else:
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')

        loss = sum(_value for _key, _value in log_vars.items()
                   if 'loss' in _key)

        # If the loss_vars has different length, GPUs will wait infinitely
        if dist.is_available() and dist.is_initialized():
            log_var_length = torch.tensor(len(log_vars), device=loss.device)
            dist.all_reduce(log_var_length)
            message = (f'rank {dist.get_rank()}' +
                       f' len(log_vars): {len(log_vars)}' + ' keys: ' +
                       ','.join(log_vars.keys()))
            assert log_var_length == len(log_vars) * dist.get_world_size(), \
                'loss log variables are different across GPUs!\n' + message

        log_vars['loss'] = loss
        # Optional diagnostics (e.g. history-consumer stats) can be inserted
        # in different orders on different ranks; sort names so every rank's
        # stacked reduction vector has the same key-to-slot mapping.
        names = sorted(log_vars.keys())
        values = [log_vars[name] for name in names]

        stackable = all(
            isinstance(v, torch.Tensor) and v.numel() == 1
            and v.dtype == torch.float32
            for v in values)

        if not stackable:
            # conservative fallback: upstream per-key path, unchanged
            for name, value in log_vars.items():
                if dist.is_available() and dist.is_initialized():
                    value = value.data.clone()
                    dist.all_reduce(value.div_(dist.get_world_size()))
                log_vars[name] = value.item()
            finite = math_isfinite(log_vars['loss'])
            return loss, log_vars, finite

        if dist.is_available() and dist.is_initialized():
            vec = torch.stack(values).clone()
            vec.div_(dist.get_world_size())
            dist.all_reduce(vec)
        else:
            vec = torch.stack(values)

        host = vec.cpu()  # the ONLY GPU->CPU sync of this function
        log_vars = OrderedDict(
            (name, float(host[i])) for i, name in enumerate(names))
        # host is already on CPU: no GPU sync here
        finite = bool(torch.isfinite(host[names.index('loss')]))
        return loss, log_vars, finite

    def train_step(self, data, optimizer):
        losses = self(**data)
        loss, log_vars, loss_finite = self._parse_losses_fused(losses)

        outputs = dict(
            loss=loss,
            log_vars=log_vars,
            num_samples=len(data['img_metas']),
            loss_finite=loss_finite)

        return outputs

    def val_step(self, data, optimizer=None):
        losses = self(**data)
        loss, log_vars, _ = self._parse_losses_fused(losses)

        log_vars_ = dict()
        for loss_name, loss_value in log_vars.items():
            k = loss_name + '_val'
            log_vars_[k] = loss_value

        outputs = dict(
            loss=loss, log_vars=log_vars_, num_samples=len(data['img_metas']))

        return outputs