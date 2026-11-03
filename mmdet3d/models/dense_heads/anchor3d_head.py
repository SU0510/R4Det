
import numpy as np
import torch
import torch.nn.functional as F
from mmcv.runner import BaseModule, force_fp32
from mmcv.cnn import build_norm_layer
from torch import nn as nn

from mmdet3d.core import (PseudoSampler, box3d_multiclass_nms, limit_period,
                          xywhr2xyxyr)
from mmdet.core import (build_assigner, build_bbox_coder,
                        build_prior_generator, build_sampler, multi_apply)
from ..builder import HEADS, build_loss
from .train_mixins import AnchorTrainMixin


@HEADS.register_module()
class Anchor3DHead(BaseModule, AnchorTrainMixin):
    """Anchor head for SECOND/PointPillars/MVXNet/PartA2.

    Args:
        num_classes (int): Number of classes.
        in_channels (int): Number of channels in the input feature map.
        train_cfg (dict): Train configs.
        test_cfg (dict): Test configs.
        feat_channels (int): Number of channels of the feature map.
        use_direction_classifier (bool): Whether to add a direction classifier.
        anchor_generator(dict): Config dict of anchor generator.
        assigner_per_size (bool): Whether to do assignment for each separate
            anchor size.
        assign_per_class (bool): Whether to do assignment for each class.
        diff_rad_by_sin (bool): Whether to change the difference into sin
            difference for box regression loss.
        dir_offset (float | int): The offset of BEV rotation angles.
            (TODO: may be moved into box coder)
        dir_limit_offset (float | int): The limited range of BEV
            rotation angles. (TODO: may be moved into box coder)
        bbox_coder (dict): Config dict of box coders.
        loss_cls (dict): Config of classification loss.
        loss_bbox (dict): Config of localization loss.
        loss_dir (dict): Config of direction classifier loss.
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 train_cfg,
                 test_cfg,
                 feat_channels=256,
                 use_direction_classifier=True,
                 anchor_generator=dict(
                     type='Anchor3DRangeGenerator',
                     range=[0, -39.68, -1.78, 69.12, 39.68, -1.78],
                     strides=[2],
                     sizes=[[3.9, 1.6, 1.56]],
                     rotations=[0, 1.57],
                     custom_values=[],
                     reshape_out=False),
                 assigner_per_size=False,
                 assign_per_class=False,
                 diff_rad_by_sin=True,
                 dir_offset=0, #-np.pi / 2,
                 dir_limit_offset=1,#原本是0
                 bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=True,
                     loss_weight=1.0),
                 loss_bbox=dict(
                     type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=2.0),
                 loss_bbox3d=None,
                 loss_dir=dict(type='CrossEntropyLoss', loss_weight=0.2),
                 init_cfg=None,
                 truck_refine=False,
                 truck_refine_channels=64,
                 truck_refine_dims=(0, 1, 4),
                 truck_anchor_class=None,
                 truck_refine_detach=False,
                 truck_tower=False,
                 truck_tower_channels=64,
                 truck_tower_dims=(0, 1, 4),
                 ped_refine=False,
                 ped_refine_channels=64,
                 ped_refine_dims=(0, 1, 2, 3, 4, 5, 6),
                 ped_refine_detach=False,
                 shared_stem=False,
                 allow_train_reg_feats=False,
                 shared_stem_channels=256,
                 shared_stem_kernel_size=3,
                 shared_stem_residual_scale=0.1,
                 cyc_cls_branch=False,
                 cyc_cls_branch_channels=64,
                 cyc_cls_branch_class=1,
                 ocgr_refine=False,
                 ocgr_channels=64,
                 ocgr_dims=(2, 3, 4, 5, 6),
                 ocgr_residual_scale=(0.5, 0.5, 0.5, 0.5, 0.5),
                 ocgr_detach_condition=True,
                 ocgr_detach_features=True,
                 norm_cfg=dict(type='GN', num_groups=32),
                 iou_target_type='legacy_centerness',
                 iou_per_class=False,
                 iou_negative_samples=0,
                 iou_geometry_samples=0,
                 iou_score_fusion=False,
                 iou_score_classes=None,
                 rssm_quality=False,
                 rssm_quality_channels=512,
                 rssm_quality_hidden_channels=64,
                 rssm_quality_context_mode='real',
                 rssm_quality_residual_bias=True,
                 rssm_quality_use_local_context=False,
                 **kwargs):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.feat_channels = feat_channels
        self.diff_rad_by_sin = diff_rad_by_sin
        self.use_direction_classifier = use_direction_classifier
        self.ignore_dir_classes = kwargs.get('ignore_dir_classes', [])
        self.anchor_class_mapping = kwargs.get('anchor_class_mapping', None)
        self.use_iou_branch = kwargs.get('use_iou_branch', False)
        # Opt-in: old configs/checkpoints retain their historical loss/scores.
        if iou_target_type not in ('legacy_centerness', 'aligned_iou3d'):
            raise ValueError('unknown iou_target_type')
        if iou_target_type != 'legacy_centerness' and not self.use_iou_branch:
            raise ValueError('aligned_iou3d requires use_iou_branch=True')
        if not isinstance(iou_per_class, bool):
            raise ValueError('iou_per_class must be boolean')
        if iou_per_class and not self.use_iou_branch:
            raise ValueError('per-class quality requires use_iou_branch=True')
        if iou_score_fusion and (not self.use_iou_branch or
                                 iou_target_type != 'aligned_iou3d'):
            raise ValueError('quality scoring requires aligned_iou3d supervision')
        if iou_score_classes is not None:
            iou_score_classes = tuple(iou_score_classes)
            if (not iou_score_classes or len(set(iou_score_classes)) != len(iou_score_classes)
                    or any(not isinstance(c, int) or not 0 <= c < num_classes
                           for c in iou_score_classes)):
                raise ValueError('iou_score_classes must be unique foreground class IDs')
        if (not isinstance(iou_negative_samples, int) or iou_negative_samples < 0
                or (iou_negative_samples and iou_target_type != 'aligned_iou3d')):
            raise ValueError('iou_negative_samples requires aligned_iou3d and a nonnegative count')
        if (not isinstance(iou_geometry_samples, int)
                or iou_geometry_samples < 0
                or (iou_geometry_samples and (iou_target_type != 'aligned_iou3d'
                                              or not iou_per_class))):
            raise ValueError('iou_geometry_samples requires per-class aligned_iou3d '
                             'and a nonnegative count')
        self.iou_target_type = iou_target_type
        self.iou_per_class = iou_per_class
        self.iou_negative_samples = iou_negative_samples
        self.iou_geometry_samples = iou_geometry_samples
        self.iou_score_fusion = iou_score_fusion
        self.iou_score_classes = iou_score_classes
        self.rssm_quality = bool(rssm_quality)
        self.rssm_quality_channels = int(rssm_quality_channels)
        self.rssm_quality_hidden_channels = int(
            rssm_quality_hidden_channels)
        self.rssm_quality_context_mode = rssm_quality_context_mode
        if not isinstance(rssm_quality_residual_bias, bool):
            raise ValueError('rssm_quality_residual_bias must be boolean')
        self.rssm_quality_residual_bias = rssm_quality_residual_bias
        if not isinstance(rssm_quality_use_local_context, bool):
            raise ValueError(
                'rssm_quality_use_local_context must be boolean')
        self.rssm_quality_use_local_context = (
            rssm_quality_use_local_context)
        if self.rssm_quality:
            if (not self.use_iou_branch
                    or iou_target_type != 'aligned_iou3d'
                    or not iou_per_class):
                raise ValueError(
                    'rssm_quality requires per-class aligned_iou3d quality')
            if self.rssm_quality_channels <= 0:
                raise ValueError('rssm_quality_channels must be positive')
            if self.rssm_quality_hidden_channels <= 0:
                raise ValueError(
                    'rssm_quality_hidden_channels must be positive')
            if self.rssm_quality_context_mode not in (
                    'real', 'zero', 'shift'):
                raise ValueError(
                    'rssm_quality_context_mode must be real, zero, or shift')
        elif self.rssm_quality_use_local_context:
            raise ValueError(
                'rssm_quality_use_local_context requires rssm_quality=True')
        if iou_target_type == 'aligned_iou3d':
            # New-mode checkpoints record actual exposure to the new target.
            # This counts supervised batches, NOT successful optimizer steps.
            self.register_buffer('_iou3d_supervised_batches', torch.zeros((), dtype=torch.long))
        self.confusion_pairs = kwargs.get('confusion_pairs', None)
        self.confusion_loss_weight = kwargs.get('confusion_loss_weight', 0.0)
        # Truck-specific residual refinement (dx, dy, dl only), to prioritize
        # Truck center + length regression without disturbing other classes.
        self.truck_refine = truck_refine
        self.truck_refine_channels = truck_refine_channels
        self.truck_refine_dims = tuple(truck_refine_dims)
        self.truck_anchor_class = truck_anchor_class
        self.truck_refine_detach = truck_refine_detach
        self.truck_tower = truck_tower
        self.truck_tower_channels = truck_tower_channels
        self.truck_tower_dims = tuple(truck_tower_dims)
        self.ped_refine = ped_refine
        self.ped_refine_channels = ped_refine_channels
        self.ped_refine_dims = tuple(ped_refine_dims)
        self.ped_refine_detach = ped_refine_detach
        self.shared_stem = shared_stem
        self.allow_train_reg_feats = bool(allow_train_reg_feats)
        self.shared_stem_channels = shared_stem_channels
        self.shared_stem_kernel_size = shared_stem_kernel_size
        self.shared_stem_residual_scale = shared_stem_residual_scale
        self.cyc_cls_branch = cyc_cls_branch
        self.cyc_cls_branch_channels = cyc_cls_branch_channels
        self.cyc_cls_branch_class = cyc_cls_branch_class
        self.ocgr_refine = ocgr_refine
        self.ocgr_channels = ocgr_channels
        self.ocgr_dims = tuple(int(d) for d in ocgr_dims)
        self.ocgr_residual_scale = tuple(float(s) for s in ocgr_residual_scale)
        self.ocgr_detach_condition = ocgr_detach_condition
        self.ocgr_detach_features = ocgr_detach_features
        if len(self.ocgr_dims) != len(self.ocgr_residual_scale):
            raise ValueError(
                'ocgr_dims and ocgr_residual_scale must have equal length')
        self.norm_cfg = norm_cfg
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.assigner_per_size = assigner_per_size
        self.assign_per_class = assign_per_class
        self.dir_offset = dir_offset
        self.dir_limit_offset = dir_limit_offset
        import warnings
        warnings.warn(
            'dir_offset and dir_limit_offset will be depressed and be '
            'incorporated into box coder in the future')
        self.fp16_enabled = False
        # build anchor generator
        self.anchor_generator = build_prior_generator(anchor_generator)
        # In 3D detection, the anchor stride is connected with anchor size
        self.num_anchors = self.anchor_generator.num_base_anchors
        # build box coder
        self.bbox_coder = build_bbox_coder(bbox_coder)
        self.box_code_size = self.bbox_coder.code_size
        if any(d < 0 or d >= self.box_code_size for d in self.ocgr_dims):
            raise ValueError(
                f'ocgr_dims must be in [0, {self.box_code_size}), '
                f'got {self.ocgr_dims}')

        # build loss function
        self.use_sigmoid_cls = loss_cls.get('use_sigmoid', False)
        if self.iou_target_type == 'aligned_iou3d' and not self.use_sigmoid_cls:
            raise ValueError('aligned_iou3d currently requires sigmoid classification')
        self.sampling = loss_cls['type'] not in ['FocalLoss', 'GHMC']
        if not self.use_sigmoid_cls:
            self.num_classes += 1
        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.loss_bbox3d = (build_loss(loss_bbox3d)
                            if loss_bbox3d is not None else None)
        self.loss_dir = build_loss(loss_dir)
        self.fp16_enabled = False

        self._init_layers()
        self._init_assigner_sampler()

        if init_cfg is None:
            self.init_cfg = dict(
                type='Normal',
                layer='Conv2d',
                std=0.01,
                override=dict(
                    type='Normal', name='conv_cls', std=0.01, bias_prob=0.01))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self.iou_target_type == 'aligned_iou3d':
            key = prefix + '_iou3d_supervised_batches'
            # strict=False permits migration; a missing marker must reset trust.
            if key not in state_dict:
                self._iou3d_supervised_batches.zero_()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _init_assigner_sampler(self):
        """Initialize the target assigner and sampler of the head."""
        if self.train_cfg is None:
            return

        if self.sampling:
            self.bbox_sampler = build_sampler(self.train_cfg.sampler)
        else:
            self.bbox_sampler = PseudoSampler()
        if isinstance(self.train_cfg.assigner, dict):
            self.bbox_assigner = build_assigner(self.train_cfg.assigner)
        elif isinstance(self.train_cfg.assigner, list):
            self.bbox_assigner = [
                build_assigner(res) for res in self.train_cfg.assigner
            ]

    def _cls_residual_channel_map(self, device):
        """(dst, src) channel indices that broadcast a per-class residual.

        ``conv_cls`` uses the ``[anchor * num_classes + class]`` layout with
        flat anchors in ``[size, rot]`` order (size-major, rot-inner), and
        ``anchor_class_mapping`` gives the class of each *size* slot. A
        per-class residual emitted by the RSSM readout therefore lands on
        ``a * num_classes + anchor_class_mapping[a // num_rot]``.
        Cached per device; see unit test T5 for the layout contract.
        """
        cache = self.__dict__.setdefault('_cls_residual_map_cache', {})
        key = (device.type, device.index)
        hit = cache.get(key)
        if hit is not None:
            return hit
        if self.anchor_class_mapping is None:
            raise ValueError(
                'a per-class cls_logit_residual needs anchor_class_mapping '
                'to be configured')
        num_rot = len(self.anchor_generator.rotations)
        dst, src = [], []
        for a in range(self.num_anchors):
            cls_token = int(self.anchor_class_mapping[a // num_rot])
            dst.append(a * self.num_classes + cls_token)
            src.append(cls_token)
        dst = torch.as_tensor(dst, device=device, dtype=torch.long)
        src = torch.as_tensor(src, device=device, dtype=torch.long)
        cache[key] = (dst, src)
        return dst, src

    def _expand_cls_logit_residual(self, residual, ref):
        """Broadcast / validate a z->class-logit residual onto ``conv_cls``.

        Accepts either one logit per class (broadcast over the anchor slots of
        that class) or one per ``conv_cls`` channel. Always returns
        ``(B, cls_out_channels, H, W)`` in ``ref``'s dtype.
        """
        if residual.dim() != 4:
            raise ValueError(
                'cls_logit_residual must be (B, C, H, W), got shape '
                f'{tuple(residual.shape)}')
        if residual.shape[-2:] != ref.shape[-2:]:
            raise ValueError(
                'cls_logit_residual grid mismatch: feature '
                f'{tuple(ref.shape[-2:])}, residual {tuple(residual.shape[-2:])}')
        if residual.shape[0] != ref.shape[0]:
            raise ValueError(
                'cls_logit_residual batch mismatch: feature '
                f'{ref.shape[0]}, residual {residual.shape[0]}')
        channels = residual.shape[1]
        if channels == self.cls_out_channels:
            expanded = residual
        elif channels == self.num_classes:
            dst, src = self._cls_residual_channel_map(ref.device)
            expanded = ref.new_zeros(
                (ref.shape[0], self.cls_out_channels) + tuple(ref.shape[-2:]))
            expanded[:, dst] = residual.index_select(1, src).to(expanded.dtype)
        else:
            raise ValueError(
                'cls_logit_residual channel count must be num_classes '
                f'({self.num_classes}) or cls_out_channels '
                f'({self.cls_out_channels}), got {channels}')
        self._cls_residual_rms = residual.detach().float().pow(
            2).mean().sqrt()
        return expanded

    def _anchor_class_channel_inds(self, dims, class_token):
        """Resolve conv_reg channel indices for one class's anchor slots.

        Args:
            dims (tuple[int]): box-code dims to select (e.g. (0, 1, 4)).
            class_token (int): class index whose anchors to touch. Anchor
                slots are [size, rot] (size-major, rot-inner); each class
                owns a contiguous run of sizes given by the size index where
                that class first appears in ``anchor_class_mapping`` through
                the index where it last appears.

        Returns:
            list[int]: flat channel indices in conv_reg's
                [anchor * code_size + dim] layout.
        """
        cls_tokens = self.anchor_class_mapping
        class_token = int(class_token)
        start = cls_tokens.index(class_token)
        end = len(cls_tokens) - 1 - cls_tokens[::-1].index(class_token)
        num_rot = len(self.anchor_generator.rotations)
        anchor_flat_start = start * num_rot
        anchor_flat_end = (end + 1) * num_rot
        anchor_flat = list(range(anchor_flat_start, anchor_flat_end))

        inds = []
        for a in anchor_flat:
            for d in dims:
                inds.append(a * self.box_code_size + d)
        return inds

    def _truck_channel_inds(self, dims):
        """Resolve conv_reg channel indices for the Truck anchors."""
        num_rot = len(self.anchor_generator.rotations)
        if self.truck_anchor_class is not None:
            truck_size_idx = self.truck_anchor_class
        elif self.anchor_class_mapping is not None:
            # last distinct class token = Truck; its anchors are the tail
            truck_size_idx = len(self.anchor_class_mapping) - 1
        else:
            # no mapping: assume Truck is the last anchor size slot
            truck_size_idx = self.anchor_generator.num_base_anchors // num_rot - 1

        # flat anchor indices in [size, rot] (size-major, rot-inner) order
        self.num_truck_rot = num_rot
        anchor_flat_start = truck_size_idx * num_rot
        anchor_flat = list(range(anchor_flat_start, anchor_flat_start + num_rot))

        inds = []
        for a in anchor_flat:
            for d in dims:
                inds.append(a * self.box_code_size + d)
        return inds

    def _class_logit_channel_inds(self, class_token):
        """Resolve conv_cls channel indices for one class across all anchors.

        conv_cls uses the ``[anchor * num_classes + class]`` layout, so each
        anchor contributes exactly one channel for the requested class.  Every
        anchor slot keeps its own logit; this is not restricted to the anchors
        whose base size is dedicated to that class.
        """
        class_token = int(class_token)
        return [
            a * self.num_classes + class_token
            for a in range(self.num_anchors)
        ]

    def _init_layers(self):
        """Initialize neural network layers of the head."""
        self.cls_out_channels = self.num_anchors * self.num_classes
        if self.shared_stem:
            padding = self.shared_stem_kernel_size // 2
            norm_name, norm_layer = build_norm_layer(
                self.norm_cfg, self.shared_stem_channels)
            self.shared_stem_layer = nn.Sequential(
                nn.Conv2d(
                    self.feat_channels,
                    self.shared_stem_channels,
                    self.shared_stem_kernel_size,
                    padding=padding),
                norm_layer,
                nn.ReLU(inplace=True))
        self.conv_cls = nn.Conv2d(self.feat_channels, self.cls_out_channels, 1)
        self.conv_reg = nn.Conv2d(self.feat_channels,
                                  self.num_anchors * self.box_code_size, 1)
        if self.use_direction_classifier:
            self.conv_dir_cls = nn.Conv2d(self.feat_channels,
                                          self.num_anchors * 2, 1)
        self.quality_channels = None
        if self.use_iou_branch:
            self.quality_channels = self.num_anchors * (
                self.num_classes if self.iou_per_class else 1)
            self.conv_iou = nn.Conv2d(
                self.feat_channels, self.quality_channels, 1)
            if self.rssm_quality:
                residual_in_channels = self.rssm_quality_channels
                if self.rssm_quality_use_local_context:
                    residual_in_channels += self.feat_channels
                self.rssm_quality_proj = nn.Sequential(
                    nn.Conv2d(
                        residual_in_channels,
                        self.rssm_quality_hidden_channels,
                        1,
                        bias=False),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(
                        self.rssm_quality_hidden_channels,
                        self.quality_channels,
                        1,
                        bias=self.rssm_quality_residual_bias),
                )
                nn.init.constant_(self.rssm_quality_proj[-1].weight, 0.0)
                if self.rssm_quality_proj[-1].bias is not None:
                    nn.init.constant_(self.rssm_quality_proj[-1].bias, 0.0)

        # --- Truck-specific regression branches ---
        # Both branches only touch Truck anchor channels in the bbox output.
        # Channel indices map into conv_reg's [anchor * code_size + dim]
        # layout. The final conv of each branch is zero-initialized so that at
        # training start the branch output is zero.
        self._truck_refine_inds = None
        if self.truck_refine:
            # Truck residual refinement (dx, dy, dl): base conv_reg still
            # predicts everything; this branch only adds Truck corrections.
            self._truck_refine_inds = self._truck_channel_inds(
                self.truck_refine_dims)
            n_out = self.num_truck_rot * len(self.truck_refine_dims)

            refine_layers = [
                nn.Conv2d(self.feat_channels, self.truck_refine_channels, 3,
                          padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.truck_refine_channels, n_out, 1),
            ]
            self.truck_refine_conv = nn.Sequential(*refine_layers)
            # zero-init the final 1x1 so refinement starts at zero
            nn.init.constant_(self.truck_refine_conv[-1].weight, 0.0)
            nn.init.constant_(self.truck_refine_conv[-1].bias, 0.0)

        self._truck_tower_inds = None
        if self.truck_tower:
            # Truck independent regression tower: directly predicts (dx, dy, dl)
            # for Truck anchors and REPLACES the shared conv_reg output for
            # those channels. No residual addition — the shared conv_reg no
            # longer receives gradient on these Truck channels.
            self._truck_tower_inds = self._truck_channel_inds(
                self.truck_tower_dims)
            n_out = self.num_truck_rot * len(self.truck_tower_dims)

            tower_layers = [
                nn.Conv2d(self.feat_channels, self.truck_tower_channels, 3,
                          padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.truck_tower_channels, n_out, 1),
            ]
            self.truck_tower_conv = nn.Sequential(*tower_layers)
            # zero-init the final 1x1 so the tower starts outputting zero
            nn.init.constant_(self.truck_tower_conv[-1].weight, 0.0)
            nn.init.constant_(self.truck_tower_conv[-1].bias, 0.0)

        self._ped_refine_inds = None
        if self.ped_refine:
            # Pedestrian residual refinement over the FULL 7D box code
            # (dx, dy, dz, dw, dl, dh, dθ). Adds to shared conv_reg output for
            # the 3 Ped anchor slots only. Input detached by default in v1 to
            # verify head capacity in isolation (no shared-BEV feature drain).
            self._ped_refine_inds = self._anchor_class_channel_inds(
                self.ped_refine_dims, 0)  # class token 0 = Pedestrian
            n_out = len(self._ped_refine_inds)

            layers = [
                nn.Conv2d(self.feat_channels, self.ped_refine_channels, 3,
                          padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.ped_refine_channels, n_out, 1),
            ]
            self.ped_refine_conv = nn.Sequential(*layers)
            # zero-init the final 1x1 so refinement starts at zero
            nn.init.constant_(self.ped_refine_conv[-1].weight, 0.0)
            nn.init.constant_(self.ped_refine_conv[-1].bias, 0.0)

        # --- Cyclist-specific classification residual branch ---
        # Adds a learned residual to the Cyclist logit channel of every anchor
        # (12 anchors -> 12 Cyclist logits), giving Cyclist its own 3x3 context
        # without touching other classes, regression, or the shared conv_cls.
        # The final 1x1 is zero-initialized so the branch starts as identity.
        self._cyc_cls_branch_inds = None
        if self.cyc_cls_branch:
            self._cyc_cls_branch_inds = self._class_logit_channel_inds(
                self.cyc_cls_branch_class)
            n_out = len(self._cyc_cls_branch_inds)
            cyc_layers = [
                nn.Conv2d(self.feat_channels, self.cyc_cls_branch_channels, 3,
                          padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.cyc_cls_branch_channels, n_out, 1),
            ]
            self.cyc_cls_branch_conv = nn.Sequential(*cyc_layers)
            nn.init.constant_(self.cyc_cls_branch_conv[-1].weight, 0.0)
            nn.init.constant_(self.cyc_cls_branch_conv[-1].bias, 0.0)

        # --- Object/candidate-conditioned geometry refinement (OCGR) ---
        # This v1 branch is deliberately head-local: it conditions on the
        # coarse bbox code at each anchor/grid cell, while the default config
        # detaches both conditions so the shared coarse detector is protected.
        # Only the registered geometry dimensions are touched; the final 1x1
        # is zero-initialized, making the branch an exact identity at start.
        self._ocgr_inds = None
        if self.ocgr_refine:
            self._ocgr_inds = [
                a * self.box_code_size + d
                for a in range(self.num_anchors)
                for d in self.ocgr_dims
            ]
            n_out = len(self._ocgr_inds)
            self.ocgr_conv = nn.Sequential(
                nn.Conv2d(
                    self.feat_channels + self.num_anchors * self.box_code_size,
                    self.ocgr_channels,
                    3,
                    padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.ocgr_channels, n_out, 1),
            )
            nn.init.constant_(self.ocgr_conv[-1].weight, 0.0)
            nn.init.constant_(self.ocgr_conv[-1].bias, 0.0)

    def init_weights(self):
        super().init_weights()
        # init_cfg applies Normal over every Conv2d in super().init_weights(),
        # which would overwrite the zero-initialization set in _init_layers for
        # the Truck branches. Re-apply zero-init to the final conv of each
        # branch so their outputs are exactly zero at training start. Baseline
        # (all Truck branches disabled) is unaffected.
        if self.truck_refine:
            nn.init.constant_(self.truck_refine_conv[-1].weight, 0.0)
            nn.init.constant_(self.truck_refine_conv[-1].bias, 0.0)
        if self.truck_tower:
            nn.init.constant_(self.truck_tower_conv[-1].weight, 0.0)
            nn.init.constant_(self.truck_tower_conv[-1].bias, 0.0)
        if self.ped_refine:
            nn.init.constant_(self.ped_refine_conv[-1].weight, 0.0)
            nn.init.constant_(self.ped_refine_conv[-1].bias, 0.0)
        if self.cyc_cls_branch:
            nn.init.constant_(self.cyc_cls_branch_conv[-1].weight, 0.0)
            nn.init.constant_(self.cyc_cls_branch_conv[-1].bias, 0.0)
        if self.ocgr_refine:
            nn.init.constant_(self.ocgr_conv[-1].weight, 0.0)
            nn.init.constant_(self.ocgr_conv[-1].bias, 0.0)
        if self.rssm_quality:
            nn.init.constant_(self.rssm_quality_proj[-1].weight, 0.0)
            if self.rssm_quality_proj[-1].bias is not None:
                nn.init.constant_(self.rssm_quality_proj[-1].bias, 0.0)

    def forward_single(self, x, cls_logit_residual=None, reg_x=None):
        """Forward function on a single-scale feature map.

        Args:
            x (torch.Tensor): Input features for classification.
            cls_logit_residual (torch.Tensor, optional):
                ``(B, num_classes | cls_out_channels, H, W)`` additive
                class-logit evidence produced outside the head (candidate A's
                z->classification readout). ``None`` (the default, and the
                only behaviour of every existing config) leaves the head
                bit-identical.
            reg_x (torch.Tensor, optional): Alternate source for bbox,
                direction, and geometry-refinement branches. Eval use is always
                allowed; training requires the head-level
                ``allow_train_reg_feats`` contract. The classification and
                quality branches always read ``x``.

        Returns:
            tuple[torch.Tensor]: Contain score of each class, bbox
                regression and direction classification predictions.
        """

        cls_x = x
        if reg_x is None:
            reg_x = x
        if self.shared_stem:
            cls_stem = self.shared_stem_layer(cls_x)
            cls_x = cls_x + self.shared_stem_residual_scale * cls_stem
            if reg_x is x:
                reg_x = cls_x
            else:
                reg_stem = self.shared_stem_layer(reg_x)
                reg_x = reg_x + self.shared_stem_residual_scale * reg_stem

        cls_score = self.conv_cls(cls_x)
        bbox_pred = self.conv_reg(reg_x)

        if self.ocgr_refine:
            ocgr_x = reg_x.detach() if self.ocgr_detach_features else reg_x
            ocgr_bbox = (bbox_pred.detach()
                         if self.ocgr_detach_condition else bbox_pred)
            ocgr_input = torch.cat([ocgr_x, ocgr_bbox], dim=1)
            ocgr_raw = self.ocgr_conv(ocgr_input)
            scale = x.new_tensor(self.ocgr_residual_scale).repeat(
                self.num_anchors)
            ocgr_residual = torch.tanh(ocgr_raw) * scale.view(1, -1, 1, 1)
            inds = torch.as_tensor(self._ocgr_inds, device=x.device,
                                   dtype=torch.long)
            bbox_pred = bbox_pred.clone()
            bbox_pred.index_add_(1, inds, ocgr_residual)
            self._ocgr_residual_rms = ocgr_residual.detach().float().pow(
                2).mean().sqrt()
            self._ocgr_active_ratio = (
                (ocgr_residual.detach().abs() > 1e-6).float().mean())

        if self.cyc_cls_branch:
            cyc_res = self.cyc_cls_branch_conv(cls_x)  # [B, num_anchors, H, W]
            inds = torch.tensor(self._cyc_cls_branch_inds, device=x.device,
                                dtype=torch.long)
            cls_score = cls_score.clone()
            cls_score.index_add_(1, inds, cyc_res)

        if cls_logit_residual is not None:
            # Candidate A readout: additive class evidence from the stochastic
            # state. Applied AFTER conv_cls/cyc_cls_branch and only to the
            # class logits — conv_reg / conv_dir_cls never see it, so the
            # geometric residual stays separate. A zero-initialised producer
            # makes this term exactly 0 (bit-identity at step 0).
            cls_score = cls_score + self._expand_cls_logit_residual(
                cls_logit_residual, cls_score)

        if self.truck_tower:
            tower = self.truck_tower_conv(reg_x)  # [B, n_out, H, W]
            inds = torch.tensor(self._truck_tower_inds, device=x.device,
                                dtype=torch.long)
            bbox_pred = bbox_pred.clone()
            bbox_pred.index_copy_(1, inds, tower)

        if self.truck_refine:
            refine_input = reg_x.detach() if self.truck_refine_detach else reg_x
            refine = self.truck_refine_conv(refine_input)  # [B, n_out, H, W]
            inds = torch.tensor(self._truck_refine_inds, device=x.device,
                                dtype=torch.long)
            bbox_pred = bbox_pred.clone()
            bbox_pred.index_add_(1, inds, refine)

        if self.ped_refine:
            refine_input = reg_x.detach() if self.ped_refine_detach else reg_x
            refine = self.ped_refine_conv(refine_input)  # [B, n_out, H, W]
            inds = torch.tensor(self._ped_refine_inds, device=x.device,
                                dtype=torch.long)
            bbox_pred = bbox_pred.clone()
            bbox_pred.index_add_(1, inds, refine)

        dir_cls_preds = None
        if self.use_direction_classifier:
            dir_cls_preds = self.conv_dir_cls(reg_x)

        return cls_score, bbox_pred, dir_cls_preds

    def _quality_score_logits(self, feat):
        """Combine local BEV quality with an optional detached RSSM context.

        The residual branch is zero-initialized, so ``rssm_quality=True``
        starts from the exact Q-only function. RSSM h/z never receive gradient
        through this readout; only the projection and ``conv_iou`` train.  With
        ``rssm_quality_use_local_context`` the candidate-local detector feature
        is detached and concatenated before the zero-initialized residual; this
        keeps the residual a candidate consumer rather than a global re-readout.
        """
        logits = self.conv_iou(feat)
        if not self.rssm_quality:
            return logits
        from me_rssm.modality_bus import ModalityContext
        context = ModalityContext.get('rssm_quality_context')
        if context is None:
            raise RuntimeError(
                'rssm_quality=True requires rssm_quality_context from the '
                'temporal fusion forward')
        if context.dim() != 4 or context.shape[0] != feat.shape[0]:
            raise ValueError(
                'rssm_quality_context batch/layout mismatch: '
                f'context={tuple(context.shape)}, feat={tuple(feat.shape)}')
        if context.shape[1] != self.rssm_quality_channels:
            raise ValueError(
                'rssm_quality_context channel mismatch: '
                f'{context.shape[1]} != {self.rssm_quality_channels}')
        if context.shape[-2:] != feat.shape[-2:]:
            # The detector transposes BEV from the fusion convention
            # (H=216, W=248) to the anchor-head convention (H=248, W=216)
            # after the RSSM forward. Accept only that exact canonical
            # transpose; any other spatial mismatch still fails closed.
            if (context.shape[-2] == feat.shape[-1]
                    and context.shape[-1] == feat.shape[-2]):
                context = context.transpose(-2, -1).contiguous()
            else:
                raise ValueError(
                    'rssm_quality_context spatial mismatch: '
                    f'{tuple(context.shape[-2:])} != '
                    f'{tuple(feat.shape[-2:])}')
        context = context.detach().to(device=feat.device, dtype=feat.dtype)
        if self.rssm_quality_context_mode == 'zero':
            context = torch.zeros_like(context)
        elif self.rssm_quality_context_mode == 'shift':
            shifts = (context.shape[-2] // 2, context.shape[-1] // 2)
            context = torch.roll(context, shifts=shifts, dims=(-2, -1))
        if self.rssm_quality_use_local_context:
            context = torch.cat((feat.detach(), context), dim=1)
        return logits + self.rssm_quality_proj(context)

    def forward(self, feats, cls_logit_residual=None, reg_feats=None):
        """Forward pass.

        Args:
            feats (list[torch.Tensor]): Multi-level features, e.g.,
                features produced by FPN.
            cls_logit_residual (torch.Tensor | list[torch.Tensor] | None):
                additive class-logit evidence, either a single
                ``(B, C, H, W)`` map (single-level heads — the mainline) or one
                map per level. ``None`` keeps the behaviour of every existing
                config bit-identical.
            reg_feats (list[torch.Tensor] | None): Alternate features for
                bbox/direction branches. Classification and IoU quality remain
                on ``feats``. Training use is fail-closed unless
                ``allow_train_reg_feats=True``. ``None`` keeps the original path
                bit-identical.

        Returns:
            tuple[list[torch.Tensor]]: Multi-level class score, bbox
                and direction predictions.
        """

        if feats is not None and len(feats) > 0:
            first_feat = feats[0]
        if reg_feats is not None:
            if self.training and not self.allow_train_reg_feats:
                raise ValueError(
                    'reg_feats in training requires '
                    'allow_train_reg_feats=True')
            if isinstance(reg_feats, torch.Tensor):
                reg_feats = [reg_feats]
            if len(reg_feats) != len(feats):
                raise ValueError(
                    'reg_feats level count mismatch: features '
                    f'{len(feats)}, regression features {len(reg_feats)}')
            for index, (feat, reg_feat) in enumerate(zip(feats, reg_feats)):
                if tuple(feat.shape) != tuple(reg_feat.shape):
                    raise ValueError(
                        'reg_feats shape mismatch at level '
                        f'{index}: {tuple(feat.shape)} != '
                        f'{tuple(reg_feat.shape)}')

        if self.use_iou_branch:
            self._iou_preds = [
                self._quality_score_logits(f).sigmoid() for f in feats]

        if cls_logit_residual is None:
            residuals = [None] * len(feats)
        elif isinstance(cls_logit_residual, (list, tuple)):
            if len(cls_logit_residual) != len(feats):
                raise ValueError(
                    'cls_logit_residual level count mismatch: features '
                    f'{len(feats)}, residual {len(cls_logit_residual)}')
            residuals = list(cls_logit_residual)
        else:
            if len(feats) != 1:
                raise ValueError(
                    'a single cls_logit_residual needs exactly one feature '
                    f'level, got {len(feats)}')
            residuals = [cls_logit_residual]

        if reg_feats is None:
            reg_feats = [None] * len(feats)
        outputs = multi_apply(
            self.forward_single, feats, residuals, reg_feats)
        if self.use_iou_branch:
            # The IoU loss is reconstructed from a side channel because the
            # public forward return signature is kept stable for callers.  Pin
            # it to this forward's class tensors so a stale call cannot train
            # the IoU branch against another feature map.
            self._iou_loss_cls_refs = tuple(outputs[0])
        if self.iou_score_fusion:
            # Prevent a stale forward's side-channel from scoring new boxes.
            self._iou_score_cls_refs = tuple(outputs[0])
        return outputs

    def get_anchors(self, featmap_sizes, input_metas, device='cuda'):
        """Get anchors according to feature map sizes.

        Args:
            featmap_sizes (list[tuple]): Multi-level feature map sizes.
            input_metas (list[dict]): contain pcd and img's meta info.
            device (str): device of current module.

        Returns:
            list[list[torch.Tensor]]: Anchors of each image, valid flags
                of each image.
        """
        num_imgs = len(input_metas)
        # since feature map sizes of all images are the same, we only compute
        # anchors for one time
        multi_level_anchors = self.anchor_generator.grid_anchors(
            featmap_sizes, device=device)
        anchor_list = [multi_level_anchors for _ in range(num_imgs)]
        return anchor_list

    def loss_single(self, cls_score, bbox_pred, dir_cls_preds, labels,
                    label_weights, bbox_targets, bbox_weights, dir_targets,
                    dir_weights, iou_pred, anchors, num_total_samples,
                    quality_gt_bboxes=None, quality_gt_labels=None):
        """Calculate loss of Single-level results.

        Args:
            cls_score (torch.Tensor): Class score in single-level.
            bbox_pred (torch.Tensor): Bbox prediction in single-level.
            dir_cls_preds (torch.Tensor): Predictions of direction class
                in single-level.
            labels (torch.Tensor): Labels of class.
            label_weights (torch.Tensor): Weights of class loss.
            bbox_targets (torch.Tensor): Targets of bbox predictions.
            bbox_weights (torch.Tensor): Weights of bbox loss.
            dir_targets (torch.Tensor): Targets of direction predictions.
            dir_weights (torch.Tensor): Weights of direction loss.
            num_total_samples (int): The number of valid samples.

        Returns:
            tuple[torch.Tensor]: Losses of class, bbox
                and direction, respectively.
        """
        loss_dir = None
        # classification loss
        if num_total_samples is None:
            num_total_samples = int(cls_score.shape[0])
        labels = labels.reshape(-1)
        label_weights = label_weights.reshape(-1)
        cls_score = cls_score.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
        assert labels.max().item() <= self.num_classes
        loss_cls = self.loss_cls(
            cls_score, labels, label_weights, avg_factor=num_total_samples)

        # Car<->Truck (or arbitrary class-pair) confusion suppression:
        # on positive samples of class A, explicitly push class B's logit down
        # (and vice versa). This targets hard false positives directly, instead
        # of waiting for the plain per-class focal term to fix them.
        if self.confusion_pairs is not None and self.confusion_loss_weight > 0:
            loss_conf = cls_score.new_zeros(())
            total_pairs = 0
            for cls_a, cls_b in self.confusion_pairs:
                mask_a = labels == cls_a
                mask_b = labels == cls_b
                n_a = int(mask_a.sum())
                n_b = int(mask_b.sum())
                if n_a > 0:
                    loss_conf = loss_conf + F.binary_cross_entropy_with_logits(
                        cls_score[mask_a, cls_b],
                        cls_score.new_zeros(n_a),
                        reduction='sum')
                    total_pairs += n_a
                if n_b > 0:
                    loss_conf = loss_conf + F.binary_cross_entropy_with_logits(
                        cls_score[mask_b, cls_a],
                        cls_score.new_zeros(n_b),
                        reduction='sum')
                    total_pairs += n_b
            if total_pairs > 0:
                loss_conf = loss_conf / total_pairs
            loss_cls = loss_cls + self.confusion_loss_weight * loss_conf

        # regression loss
        bbox_pred = bbox_pred.permute(0, 2, 3,
                                      1).reshape(-1, self.box_code_size)
        bbox_targets = bbox_targets.reshape(-1, self.box_code_size)
        bbox_weights = bbox_weights.reshape(-1, self.box_code_size)

        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0)
                    & (labels < bg_class_ind)).nonzero(
                        as_tuple=False).reshape(-1)
        num_pos = len(pos_inds)

        pos_bbox_pred = bbox_pred[pos_inds]
        pos_bbox_targets = bbox_targets[pos_inds]
        pos_bbox_weights = bbox_weights[pos_inds]
        # Decoded IoU must see the raw yaw residual, not the sin-difference
        # representation used only by the encoded SmoothL1 term.
        raw_pos_bbox_pred = pos_bbox_pred
        raw_pos_bbox_targets = pos_bbox_targets
        if self.iou_target_type == 'aligned_iou3d':
            # Keep raw yaw residuals before add_sin_difference below.
            quality_bbox_pred = pos_bbox_pred.detach()
            quality_bbox_targets = pos_bbox_targets.detach()

        # dir loss
        if self.use_direction_classifier:
            dir_cls_preds = dir_cls_preds.permute(0, 2, 3, 1).reshape(-1, 2)
            dir_targets = dir_targets.reshape(-1)
            dir_weights = dir_weights.reshape(-1)
            pos_dir_cls_preds = dir_cls_preds[pos_inds]
            pos_dir_targets = dir_targets[pos_inds]
            pos_dir_weights = dir_weights[pos_inds]

        if num_pos > 0:
            code_weight = self.train_cfg.get('code_weight', None)
            if code_weight:
                pos_bbox_weights = pos_bbox_weights * bbox_weights.new_tensor(
                    code_weight)
            if self.diff_rad_by_sin:
                pos_bbox_pred, pos_bbox_targets = self.add_sin_difference(
                    pos_bbox_pred, pos_bbox_targets)
            loss_bbox = self.loss_bbox(
                pos_bbox_pred,
                pos_bbox_targets,
                pos_bbox_weights,
                avg_factor=num_total_samples)

            loss_bbox3d = None
            if self.loss_bbox3d is not None:
                pos_anchors = anchors[pos_inds % anchors.size(0)]
                # Prediction stays attached: this is the geometric regression
                # signal. Only the decoded target is detached.
                decoded_pos = self.bbox_coder.decode(
                    pos_anchors, raw_pos_bbox_pred)
                with torch.no_grad():
                    decoded_target = self.bbox_coder.decode(
                        pos_anchors, raw_pos_bbox_targets)
                bbox3d_kwargs = {}
                if getattr(self.loss_bbox3d, 'needs_labels', False):
                    bbox3d_kwargs['labels'] = labels[pos_inds]
                loss_bbox3d = self.loss_bbox3d(
                    decoded_pos[:, :7],
                    decoded_target[:, :7].detach(),
                    pos_bbox_weights,
                    avg_factor=num_total_samples,
                    **bbox3d_kwargs)

            # direction classification loss
            loss_dir = None
            if self.use_direction_classifier:
                # Apply ignore_dir_classes: zero out dir weights for excluded classes
                if self.ignore_dir_classes:
                    pos_labels = labels[pos_inds]
                    pos_dir_weights = pos_dir_weights.clone()
                    for ignore_cls in self.ignore_dir_classes:
                        pos_dir_weights[pos_labels == ignore_cls] = 0.0
                loss_dir = self.loss_dir(
                    pos_dir_cls_preds,
                    pos_dir_targets,
                    pos_dir_weights,
                    avg_factor=num_total_samples)
        else:
            loss_bbox = pos_bbox_pred.sum()
            loss_bbox3d = (pos_bbox_pred.sum()
                           if self.loss_bbox3d is not None else None)
            if self.use_direction_classifier:
                loss_dir = pos_dir_cls_preds.sum()

        # IoU-aware quality branch loss
        loss_iou = None
        if iou_pred is not None and num_pos > 0:
            with torch.no_grad():
                # anchors is per-image; pos_inds are batch-level. All images share same anchor layout, so use modulo.
                num_anchors_per_img = anchors.size(0)
                pos_anchors = anchors[pos_inds % num_anchors_per_img]
                valid_pos_quality = None
                if self.iou_target_type == 'aligned_iou3d':
                    from .iou3d_quality import (
                        aligned_bottom_iou3d, finite_bottom_box_mask)
                    pos_pred_boxes = self.bbox_coder.decode(
                        pos_anchors, quality_bbox_pred)
                    pos_gt_boxes = self.bbox_coder.decode(
                        pos_anchors, quality_bbox_targets)
                    valid_pos_quality = (
                        finite_bottom_box_mask(pos_pred_boxes) &
                        finite_bottom_box_mask(pos_gt_boxes))
                    if valid_pos_quality.any():
                        iou_target = aligned_bottom_iou3d(
                            pos_pred_boxes[valid_pos_quality],
                            pos_gt_boxes[valid_pos_quality])
                    else:
                        iou_target = pos_pred_boxes.new_zeros(0)
                else:
                    # Historical target preserved for exact legacy replay.
                    pos_pred_boxes = self.bbox_coder.decode(pos_anchors, pos_bbox_pred)
                    pos_gt_boxes = self.bbox_coder.decode(pos_anchors, pos_bbox_targets)
                    pred_xy = pos_pred_boxes[:, :2]
                    gt_xy = pos_gt_boxes[:, :2]
                    gt_dims = pos_gt_boxes[:, 3:5]  # w, l
                    diag = torch.sqrt(gt_dims[:, 0]**2 + gt_dims[:, 1]**2 + 1e-6)
                    dist = torch.sqrt(((pred_xy - gt_xy)**2).sum(dim=1))
                    iou_target = torch.exp(-dist / diag).clamp(0, 1)
            iou_pred_flat = iou_pred.permute(0, 2, 3, 1)
            if self.iou_per_class:
                iou_pred_flat = iou_pred_flat.reshape(-1, self.num_classes)
                pos_iou_pred = iou_pred_flat[pos_inds, labels[pos_inds]]
            else:
                iou_pred_flat = iou_pred_flat.reshape(-1)
                pos_iou_pred = iou_pred_flat[pos_inds]
            if valid_pos_quality is not None:
                pos_iou_pred = pos_iou_pred[valid_pos_quality]
            if iou_target.numel():
                loss_iou = F.l1_loss(
                    pos_iou_pred, iou_target, reduction='none').mean()
            else:
                loss_iou = iou_pred.sum() * 0
        elif iou_pred is not None:
            # Empty/no-positive batches stay differentiable.  Keep this level's
            # IoU loss present so DDP sees the same loss keys on every rank.
            loss_iou = iou_pred.sum() * 0
        if iou_pred is not None and self.iou_target_type == 'aligned_iou3d':
            supervised = num_pos > 0
            if self.iou_negative_samples or self.iou_geometry_samples:
                negative_loss = self._iou3d_negative_loss(
                    iou_pred, bbox_pred, cls_score, labels, label_weights, anchors,
                    quality_gt_bboxes, quality_gt_labels)
                if negative_loss is not None:
                    # Balance groups, not millions of background anchors vs positives.
                    loss_iou = (loss_iou + negative_loss) * .5 if num_pos else negative_loss
                    supervised = True
            if supervised and self.training and torch.is_grad_enabled():
                self._iou3d_supervised_batches.add_(1)

        return loss_cls, loss_bbox, loss_dir, loss_iou, loss_bbox3d

    def _iou3d_negative_loss(self, iou_pred, bbox_pred, cls_score, labels,
                             label_weights, anchors, gt_boxes, gt_labels):
        """Real high-score background anchors; no generated corruptions.

        A negative anchor can decode onto a GT after regression. Its target is
        maximum geometric IoU to valid GT, NOT blindly zero. Classification
        continues handling class/background identity under the old assignment.
        Ignored anchors (zero label weight) never enter quality supervision.
        """
        if self.iou_per_class:
            return self._iou3d_per_class_negative_loss(
                iou_pred, bbox_pred, cls_score, labels, label_weights,
                anchors, gt_boxes, gt_labels)
        from .iou3d_quality import max_bottom_iou3d
        batch = iou_pred.shape[0]
        if gt_boxes is None or gt_labels is None or len(gt_boxes) != batch or len(gt_labels) != batch:
            raise ValueError('hard-negative quality needs per-image GT boxes/labels')
        count = anchors.shape[0]
        if len(labels) != batch * count:
            raise ValueError('quality anchor/batch layout mismatch')
        indices, targets = [], []
        with torch.no_grad():
            for image in range(batch):
                offset = image * count
                local = ((labels[offset:offset+count] == self.num_classes) &
                         (label_weights[offset:offset+count] > 0)).nonzero(as_tuple=False).flatten()
                if not len(local):
                    continue
                confidence = cls_score[offset + local].detach().sigmoid().max(dim=1).values
                local = local[confidence.topk(min(self.iou_negative_samples, len(local))).indices]
                decoded = self.bbox_coder.decode(anchors[local], bbox_pred[offset+local].detach())
                gt = gt_boxes[image]
                gt = gt.tensor if hasattr(gt, 'tensor') else gt
                valid = (gt_labels[image] >= 0) & (gt_labels[image] < self.num_classes)
                target = max_bottom_iou3d(decoded, gt[valid].to(decoded.device))
                indices.append(offset+local)
                targets.append(target)
        if not indices:
            return None
        predicted = iou_pred.permute(0,2,3,1).reshape(-1)[torch.cat(indices)]
        return F.l1_loss(predicted, torch.cat(targets), reduction='mean')

    def _iou3d_per_class_negative_loss(
            self, iou_pred, bbox_pred, cls_score, labels, label_weights,
            anchors, gt_boxes, gt_labels):
        """Stratified background quality with same-class IoU targets.

        ``iou_negative_samples`` selects the highest-scoring assigned-background
        anchors per class. ``iou_geometry_samples`` deterministically samples a
        wider background pool, computes each anchor's best same-class IoU, and
        keeps the best geometry regardless of classification score. The two
        groups are averaged separately so high-confidence false positives do
        not dominate recovered low-score geometry.
        """
        from .iou3d_quality import max_bottom_iou3d
        batch = iou_pred.shape[0]
        if gt_boxes is None or gt_labels is None or len(gt_boxes) != batch or len(gt_labels) != batch:
            raise ValueError('stratified quality needs per-image GT boxes/labels')
        count = anchors.shape[0]
        if len(labels) != batch * count:
            raise ValueError('per-class quality anchor/batch layout mismatch')

        quality = iou_pred.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
        high_losses, geometry_losses = [], []
        with torch.no_grad():
            for image in range(batch):
                offset = image * count
                local = ((labels[offset:offset+count] == self.num_classes) &
                         (label_weights[offset:offset+count] > 0)).nonzero(
                             as_tuple=False).flatten()
                if not len(local):
                    continue
                gt = gt_boxes[image]
                gt = gt.tensor if hasattr(gt, 'tensor') else gt
                image_labels = gt_labels[image]
                valid = ((image_labels >= 0) &
                         (image_labels < self.num_classes))

                geometry_local = None
                geometry_targets = None
                if self.iou_geometry_samples and len(local):
                    pool_size = min(self.iou_geometry_samples, len(local))
                    positions = torch.linspace(
                        0, len(local) - 1, pool_size, device=local.device).round().long()
                    geometry_local = local[positions.unique()]
                    decoded = self.bbox_coder.decode(
                        anchors[geometry_local],
                        bbox_pred[offset + geometry_local].detach())
                    geometry_targets = {}
                    for class_id in range(self.num_classes):
                        same_class = valid & (image_labels == class_id)
                        same_gt = gt[same_class].to(decoded.device)
                        geometry_targets[class_id] = max_bottom_iou3d(decoded, same_gt)

                confidence = cls_score[offset + local].detach().sigmoid()
                for class_id in range(self.num_classes):
                    same_class = valid & (image_labels == class_id)
                    same_gt = gt[same_class].to(anchors.device)

                    if self.iou_negative_samples:
                        take = min(self.iou_negative_samples, len(local))
                        high_local = local[confidence[:, class_id].topk(take).indices]
                        decoded = self.bbox_coder.decode(
                            anchors[high_local],
                            bbox_pred[offset + high_local].detach())
                        target = max_bottom_iou3d(decoded, same_gt)
                        high_losses.append((offset + high_local, class_id, target))

                    if geometry_local is not None and len(geometry_local):
                        target = geometry_targets[class_id]
                        take = min(self.iou_negative_samples or len(target), len(target))
                        selected = target.topk(take).indices
                        geometry_losses.append((
                            offset + geometry_local[selected], class_id,
                            target[selected]))

        def grouped_loss(groups):
            if not groups:
                return None
            values = []
            for indices, class_id, target in groups:
                values.append(F.l1_loss(
                    quality[indices, class_id], target, reduction='mean'))
            return torch.stack(values).mean()

        high_loss = grouped_loss(high_losses)
        geometry_loss = grouped_loss(geometry_losses)
        if high_loss is None:
            return geometry_loss
        if geometry_loss is None:
            return high_loss
        return (high_loss + geometry_loss) * .5

    @staticmethod
    def add_sin_difference(boxes1, boxes2):
        """Convert the rotation difference to difference in sine function.

        Args:
            boxes1 (torch.Tensor): Original Boxes in shape (NxC), where C>=7
                and the 7th dimension is rotation dimension.
            boxes2 (torch.Tensor): Target boxes in shape (NxC), where C>=7 and
                the 7th dimension is rotation dimension.

        Returns:
            tuple[torch.Tensor]: ``boxes1`` and ``boxes2`` whose 7th
                dimensions are changed.
        """
        rad_pred_encoding = torch.sin(boxes1[..., 6:7]) * torch.cos(
            boxes2[..., 6:7])
        rad_tg_encoding = torch.cos(boxes1[..., 6:7]) * torch.sin(boxes2[...,
                                                                         6:7])
        boxes1 = torch.cat(
            [boxes1[..., :6], rad_pred_encoding, boxes1[..., 7:]], dim=-1)
        boxes2 = torch.cat([boxes2[..., :6], rad_tg_encoding, boxes2[..., 7:]],
                           dim=-1)
        return boxes1, boxes2

    @force_fp32(apply_to=('cls_scores', 'bbox_preds', 'dir_cls_preds'))
    def loss(self,
             cls_scores,
             bbox_preds,
             dir_cls_preds,
             gt_bboxes,
             gt_labels,
             input_metas,
             bev_semantic_mask=None,
             gt_bboxes_ignore=None):
        """Calculate losses.

        Args:
            cls_scores (list[torch.Tensor]): Multi-level class scores.
            bbox_preds (list[torch.Tensor]): Multi-level bbox predictions.
            dir_cls_preds (list[torch.Tensor]): Multi-level direction
                class predictions.
            gt_bboxes (list[:obj:`BaseInstance3DBoxes`]): Gt bboxes
                of each sample.
            gt_labels (list[torch.Tensor]): Gt labels of each sample.
            input_metas (list[dict]): Contain pcd and img's meta info.
            gt_bboxes_ignore (list[torch.Tensor]): Specify
                which bounding boxes to ignore.

        Returns:
            dict[str, list[torch.Tensor]]: Classification, bbox, and
                direction losses of each level.

                - loss_cls (list[torch.Tensor]): Classification losses.
                - loss_bbox (list[torch.Tensor]): Box regression losses.
                - loss_dir (list[torch.Tensor]): Direction classification
                    losses.
        """



        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.anchor_generator.num_levels
        device = cls_scores[0].device
        iou_preds = getattr(self, '_iou_preds', None)
        if self.use_iou_branch:
            refs = getattr(self, '_iou_loss_cls_refs', ())
            if (iou_preds is None or len(refs) != len(cls_scores)
                    or any(a is not b for a, b in zip(refs, cls_scores))):
                raise RuntimeError(
                    'IoU loss side-channel does not match this forward')
        anchor_list = self.get_anchors(
            featmap_sizes, input_metas, device=device)
        # ``anchor_target_3d`` concatenates each image's per-level anchors in
        # place.  Keep the per-level views before that mutation; otherwise the
        # IoU branch receives one single-anchor tensor instead of every level.
        anchor_levels = [
            anchors.reshape(-1, self.box_code_size)
            for anchors in anchor_list[0]
        ] if anchor_list else [None] * len(cls_scores)
        label_channels = self.cls_out_channels if self.use_sigmoid_cls else 1
        gt_bboxes = [b.to(device) for b in gt_bboxes]



        cls_reg_targets = self.anchor_target_3d(
            anchor_list,
            gt_bboxes,
            input_metas,
            gt_bboxes_ignore_list=gt_bboxes_ignore,
            gt_labels_list=gt_labels,
            num_classes=self.num_classes,
            label_channels=label_channels,
            sampling=self.sampling,
            bev_semantic_mask_list=bev_semantic_mask)



        if cls_reg_targets is None:
            return None
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         dir_targets_list, dir_weights_list, num_total_pos,
         num_total_neg) = cls_reg_targets

        num_total_samples = (
            num_total_pos + num_total_neg if self.sampling else num_total_pos)

        # The IoU predictions are pinned to the forward above.  For heads
        # without the auxiliary branch preserve the historical no-IoU path.
        if not self.use_iou_branch and iou_preds is None:
            iou_preds = [None] * len(cls_scores)
        quality_kwargs = (
            dict(quality_gt_bboxes=gt_bboxes, quality_gt_labels=gt_labels)
            if (self.iou_target_type == 'aligned_iou3d'
                and (self.iou_negative_samples or self.iou_geometry_samples))
            else {})
        dir_cls_inputs = (
            dir_cls_preds if dir_cls_preds is not None
            else [None] * len(cls_scores))
        (losses_cls, losses_bbox, losses_dir, losses_iou,
         losses_bbox3d) = multi_apply(
            self.loss_single,
            cls_scores,
            bbox_preds,
            dir_cls_inputs,
            labels_list,
            label_weights_list,
            bbox_targets_list,
            bbox_weights_list,
            dir_targets_list,
            dir_weights_list,
            iou_preds,
            anchor_levels,
            num_total_samples=num_total_samples, **quality_kwargs)
        loss_dict = dict(loss_cls=losses_cls, loss_bbox=losses_bbox)
        available_bbox3d_losses = [l for l in losses_bbox3d if l is not None]
        if available_bbox3d_losses:
            loss_dict['loss_bbox3d'] = available_bbox3d_losses
        if any(l is not None for l in losses_dir):
            if any(l is None for l in losses_dir):
                raise RuntimeError(
                    'direction loss is only partially available across '
                    'feature levels')
            loss_dict['loss_dir'] = losses_dir
        available_iou_losses = [l for l in losses_iou if l is not None]
        if available_iou_losses:
            # A legacy IoU level without positives legitimately has no target.
            # MMDetection's parser sums lists directly and rejects None entries.
            loss_dict['loss_iou'] = available_iou_losses
        return loss_dict

    def get_bboxes(self,
                   cls_scores,
                   bbox_preds,
                   dir_cls_preds,
                   input_metas,
                   cfg=None,
                   rescale=False):
        """Get bboxes of anchor head.

        Args:
            cls_scores (list[torch.Tensor]): Multi-level class scores.
            bbox_preds (list[torch.Tensor]): Multi-level bbox predictions.
            dir_cls_preds (list[torch.Tensor]): Multi-level direction
                class predictions.
            input_metas (list[dict]): Contain pcd and img's meta info.
            cfg (:obj:`ConfigDict`): Training or testing config.
            rescale (list[torch.Tensor]): Whether th rescale bbox.

        Returns:
            list[tuple]: Prediction resultes of batches.
        """
        assert len(cls_scores) == len(bbox_preds)
        assert (dir_cls_preds is None
                or len(cls_scores) == len(dir_cls_preds))
        num_levels = len(cls_scores)
        featmap_sizes = [cls_scores[i].shape[-2:] for i in range(num_levels)]
        device = cls_scores[0].device
        mlvl_anchors = self.anchor_generator.grid_anchors(
            featmap_sizes, device=device)
        mlvl_anchors = [
            anchor.reshape(-1, self.box_code_size) for anchor in mlvl_anchors
        ]
        result_list = []
        if self.iou_score_fusion:
            if self._iou3d_supervised_batches.item() <= 0:
                raise RuntimeError('quality scoring refused: no aligned_iou3d supervision; '
                                   'old centerness weights must be retrained')
            refs = getattr(self, '_iou_score_cls_refs', ())
            if len(refs) != num_levels or any(a is not b for a, b in zip(refs, cls_scores)):
                raise RuntimeError('quality side-channel does not match this forward')
        for img_id in range(len(input_metas)):
            cls_score_list = [
                cls_scores[i][img_id].detach() for i in range(num_levels)
            ]
            bbox_pred_list = [
                bbox_preds[i][img_id].detach() for i in range(num_levels)
            ]
            dir_cls_pred_list = (
                [dir_cls_preds[i][img_id].detach()
                 for i in range(num_levels)]
                if dir_cls_preds is not None else [None] * num_levels)
            input_meta = input_metas[img_id]
            quality_kwargs = (dict(iou_scores=[p[img_id].detach() for p in self._iou_preds])
                              if self.iou_score_fusion else {})
            proposals = self.get_bboxes_single(cls_score_list, bbox_pred_list,
                                               dir_cls_pred_list, mlvl_anchors,
                                               input_meta, cfg, rescale, **quality_kwargs)
            result_list.append(proposals)
        return result_list

    def get_bboxes_single(self,
                          cls_scores,
                          bbox_preds,
                          dir_cls_preds,
                          mlvl_anchors,
                          input_meta,
                          cfg=None,
                          rescale=False,
                          iou_scores=None):
        """Get bboxes of single branch.

        Args:
            cls_scores (torch.Tensor): Class score in single batch.
            bbox_preds (torch.Tensor): Bbox prediction in single batch.
            dir_cls_preds (torch.Tensor): Predictions of direction class
                in single batch.
            mlvl_anchors (List[torch.Tensor]): Multi-level anchors
                in single batch.
            input_meta (list[dict]): Contain pcd and img's meta info.
            cfg (:obj:`ConfigDict`): Training or testing config.
            rescale (list[torch.Tensor]): whether th rescale bbox.

        Returns:
            tuple: Contain predictions of single batch.

                - bboxes (:obj:`BaseInstance3DBoxes`): Predicted 3d bboxes.
                - scores (torch.Tensor): Class score of each bbox.
                - labels (torch.Tensor): Label of each bbox.
        """
        cfg = self.test_cfg if cfg is None else cfg
        assert len(cls_scores) == len(bbox_preds) == len(mlvl_anchors)
        mlvl_bboxes = []
        mlvl_scores = []
        mlvl_dir_scores = []
        if self.iou_score_fusion:
            if self._iou3d_supervised_batches.item() <= 0:
                raise RuntimeError('quality scoring requires retrained aligned_iou3d weights')
            if iou_scores is None or len(iou_scores) != len(cls_scores):
                raise ValueError('quality map required for every feature level')
        for level, (cls_score, bbox_pred, dir_cls_pred, anchors) in enumerate(zip(
                cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors)):
            assert cls_score.size()[-2:] == bbox_pred.size()[-2:]
            if dir_cls_pred is not None:
                assert cls_score.size()[-2:] == dir_cls_pred.size()[-2:]
                dir_cls_pred = dir_cls_pred.permute(1, 2, 0).reshape(-1, 2)
                dir_cls_score = torch.max(dir_cls_pred, dim=-1)[1]

            cls_score = cls_score.permute(1, 2,
                                          0).reshape(-1, self.num_classes)
            if self.use_sigmoid_cls:
                scores = cls_score.sigmoid()
            else:
                scores = cls_score.softmax(-1)

            bbox_pred = bbox_pred.permute(1, 2,
                                          0).reshape(-1, self.box_code_size)
            if dir_cls_pred is None:
                # Without a direction classifier, decode every box with the
                # zero direction bin rather than dereferencing None.
                dir_cls_score = bbox_pred.new_zeros(
                    bbox_pred.shape[0], dtype=torch.long)
            if self.iou_score_fusion:
                quality_map = iou_scores[level]
                quality_channels = self.num_anchors * (
                    self.num_classes if self.iou_per_class else 1)
                if (quality_map.ndim != 3 or quality_map.shape[0] != quality_channels
                        or quality_map.shape[1:] != cls_scores[level].shape[1:]):
                    raise ValueError('quality map anchor/spatial layout mismatch')
                if self.iou_per_class:
                    from .iou3d_quality import fuse_iou3d_scores_per_class
                    quality = quality_map.permute(1, 2, 0).reshape(
                        -1, self.num_classes)
                    scores = fuse_iou3d_scores_per_class(
                        scores, quality, self.iou_score_classes)
                else:
                    from .iou3d_quality import fuse_iou3d_scores
                    quality = quality_map.permute(1, 2, 0).reshape(-1)
                    scores = fuse_iou3d_scores(
                        scores, quality, self.num_classes,
                        self.iou_score_classes)



            nms_pre = cfg.get('nms_pre', -1)
            if nms_pre > 0 and scores.shape[0] > nms_pre:
                if self.use_sigmoid_cls:
                    max_scores, _ = scores.max(dim=1)
                else:
                    max_scores, _ = scores[:, :-1].max(dim=1)
                _, topk_inds = max_scores.topk(nms_pre)
                anchors = anchors[topk_inds, :]
                bbox_pred = bbox_pred[topk_inds, :]
                scores = scores[topk_inds, :]
                dir_cls_score = dir_cls_score[topk_inds]

            bboxes = self.bbox_coder.decode(anchors, bbox_pred)

            mlvl_bboxes.append(bboxes)
            mlvl_scores.append(scores)
            mlvl_dir_scores.append(dir_cls_score)

        mlvl_bboxes = torch.cat(mlvl_bboxes)
        mlvl_bboxes_for_nms = xywhr2xyxyr(input_meta['box_type_3d'](
            mlvl_bboxes, box_dim=self.box_code_size).bev)
        mlvl_scores = torch.cat(mlvl_scores)
        mlvl_dir_scores = torch.cat(mlvl_dir_scores)
        if self.use_sigmoid_cls:
            # Add a dummy background class to the front when using sigmoid
            padding = mlvl_scores.new_zeros(mlvl_scores.shape[0], 1)
            mlvl_scores = torch.cat([mlvl_scores, padding], dim=1)

        score_thr = cfg.get('score_thr', 0)
        results = box3d_multiclass_nms(mlvl_bboxes, mlvl_bboxes_for_nms,
                                       mlvl_scores, score_thr, cfg.max_num,
                                       cfg, mlvl_dir_scores)

        bboxes, scores, labels, dir_scores = results

        if bboxes.shape[0] > 0 and self.use_direction_classifier:
            # Only a direction classifier provides the second half-period bin.
            # Without one, bbox_coder.decode() already returned the full yaw;
            # folding it modulo pi here would silently destroy that heading.
            dir_rot = limit_period(bboxes[..., 6] - self.dir_offset,
                                   0, np.pi)

            bboxes[..., 6] = (
                    dir_rot + self.dir_offset +
                    np.pi * dir_scores.to(bboxes.dtype))
        bboxes = input_meta['box_type_3d'](bboxes, box_dim=self.box_code_size)
        return bboxes, scores, labels
