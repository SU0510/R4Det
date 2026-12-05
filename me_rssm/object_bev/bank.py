"""History-conditioned object query bank for dense BEV detector consumers.

The bank deliberately stops at query-level predictions and local decoded
fields.  It never produces final detections; a separate detector owns the
dense detection head and any final box decoding.
"""

import math

import torch
import torch.nn as nn

from mmdet.models import HEADS

from ..object_query.head import ObjectQueryHead
from .geometry import (
    ObjectLocalDecoder,
    balanced_occupancy_loss,
    occupancy_targets,
)
from .state import ObjectBEVRSSM


@HEADS.register_module()
class ObjectBEVQueryBank(ObjectQueryHead):
    """A recurrent query bank with an observation-independent prior readout.

    The prior is predicted exactly once from the cached object state and anchor.
    Every decoder layer then reads the current observation through its own
    posterior correction, while sharing that same prior.  Consequently decoder
    depth is not temporal rollout depth.

    Args:
        num_classes: Number of foreground classes.
        num_queries: Total query-bank size ``K``.
        num_memory: Number of cached history slots ``M``.
        embed_dims: Query/observation feature width.
        hidden_dim: Deterministic RSSM state width.
        latent_dim: Stochastic RSSM state width.
        num_layers: Number of posterior correction/refinement layers.
        pc_range: Detector point-cloud range.
        aggregation: Current-observation sampler, usually
            ``ObjectGeometryAggregation``.
        state_mode: ``'rssm'`` or the matched ``'deterministic'`` control.
        kl_weight: Weight for the last-layer posterior KL only.
        decoder_rank: Low-rank local BEV field width.
        decoder_resolution: Side length of each local occupancy map.
        support_scale: Local support multiplier used by occupancy targets.
        posterior_loss_weight: Weight for inherited multi-layer posterior
            classification/box auxiliary losses.
        occupancy_loss_weight: Posterior and prior local occupancy weight.
        prior_loss_weight: Prior box/classification occupancy weight.
        prior_delta_scale: Scale of the normalized prior anchor residual.  The
            default matches the existing one-step refinement scale; it is an
            optimization starting point, not a verified physical ``dt``.
    """

    def __init__(self,
                 num_classes=4,
                 num_queries=128,
                 num_memory=64,
                 embed_dims=128,
                 hidden_dim=128,
                 latent_dim=32,
                 num_layers=3,
                 pc_range=(-51.2, -51.2, -5.0, 51.2, 51.2, 3.0),
                 aggregation=None,
                 state_mode='rssm',
                 kl_weight=0.001,
                 train_cfg=None,
                 test_cfg=None,
                 decoder_rank=16,
                 decoder_resolution=7,
                 support_scale=2.0,
                 posterior_loss_weight=0.25,
                 occupancy_loss_weight=0.1,
                 prior_loss_weight=0.1,
                 prior_delta_scale=0.02,
                 **kwargs):
        super().__init__(
            num_classes=num_classes,
            num_queries=num_queries,
            num_memory=num_memory,
            embed_dims=embed_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            pc_range=pc_range,
            aggregation=aggregation,
            state_mode=state_mode,
            kl_weight=kl_weight,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            **kwargs)

        self.state_module = ObjectBEVRSSM(
            feature_dim=embed_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            anchor_dim=8,
            mode=state_mode)

        # mu_p must participate in the task readout, not only in KL.
        self.prior_readout = nn.Linear(hidden_dim + latent_dim, embed_dims)
        self.prior_box_head = nn.Linear(embed_dims, 8)
        self.prior_cls_head = nn.Linear(embed_dims, num_classes)
        nn.init.zeros_(self.prior_box_head.weight)
        nn.init.zeros_(self.prior_box_head.bias)
        nn.init.constant_(
            self.prior_cls_head.bias, math.log(0.01 / 0.99))
        self.local_decoder = ObjectLocalDecoder(
            feature_dim=embed_dims,
            rank=decoder_rank,
            resolution=decoder_resolution)

        self.decoder_resolution = int(decoder_resolution)
        self.support_scale = float(support_scale)
        self.posterior_loss_weight = float(posterior_loss_weight)
        self.occupancy_loss_weight = float(occupancy_loss_weight)
        self.prior_loss_weight = float(prior_loss_weight)
        self.prior_delta_scale = float(prior_delta_scale)

    @staticmethod
    def _posterior_anchor_base(anchors, prior_anchors):
        """Keep prior-anchor values while isolating the prior-delta gradient.

        Posterior query losses must remain differentiable through the cached
        anchor/state path, but they must not train ``prior_box_head`` through
        the shared prior anchor.  The zero residual has exact forward value and
        preserves BPTT to ``anchors`` (including ``init_anchors``); only the
        prior-delta branch is stopped.
        """
        return prior_anchors.detach() + (anchors - anchors.detach())

    def _history_mask(self, batch_size, state, valid_mask):
        """Return the slots that ``_prepare_queries`` placed as history.

        ``_prepare_queries`` compacts the valid cached slots into the first
        ``c = count(state['valid'])`` positions.  It does not copy the original
        ``[B, M]`` validity vector into the first ``M`` queries.  Birth queries
        therefore never become history merely because a cache slot was valid at
        another position.
        """
        device = self.init_anchors.device
        if state is None:
            counts = torch.zeros(
                batch_size, dtype=torch.long, device=device)
        else:
            state_valid = torch.as_tensor(
                state['valid'], dtype=torch.bool, device=device)
            if state_valid.shape != (batch_size, self.num_memory):
                raise ValueError('state valid must have shape [B, M]')
            counts = state_valid.sum(dim=1).clamp(max=self.num_memory)
        query_index = torch.arange(
            self.num_queries, device=device, dtype=torch.long)
        history_mask = query_index.unsqueeze(0) < counts.unsqueeze(1)
        return history_mask & valid_mask.unsqueeze(1), counts

    def forward_frame(self, observation, state=None,
                      valid_mask=None, deterministic=None):
        """Run one frame while preserving the cached query-bank lifecycle.

        Ground truth is intentionally absent from this signature.  Matching and
        all geometry supervision happen only in :meth:`loss_aux`.
        """
        if not isinstance(observation, dict):
            raise TypeError('observation must be a dict')
        batch_size = self._infer_batch_size(observation)
        device = self.init_anchors.device
        if valid_mask is None:
            valid_mask = torch.ones(
                batch_size, dtype=torch.bool, device=device)
        else:
            valid_mask = torch.as_tensor(
                valid_mask, dtype=torch.bool, device=device)
            if valid_mask.shape != (batch_size,):
                raise ValueError('valid_mask must have shape [B]')

        (anchors, cached_features, h, z, confidence, slot_id,
         next_id_after_birth, invalid_memory) = self._prepare_queries(
             batch_size, state, device)
        history_mask, history_counts = self._history_mask(
            batch_size, state, valid_mask)
        query_valid_mask = valid_mask.unsqueeze(1).expand(
            batch_size, self.num_queries)

        # This is the only time advance for this frame.  The current observation
        # is not read until the shared prior has been built.
        prior = self.state_module.predict(
            h, z, self._normalize_anchor(anchors))
        prior_features = self.prior_readout(torch.cat(
            [prior['h'], prior['mu_p']], dim=-1))
        prior_delta = self.prior_box_head(prior_features)
        prior_anchors = self._apply_anchor_delta(
            anchors, prior_delta, self.prior_delta_scale)
        prior_cls_scores = self.prior_cls_head(prior_features)

        # Keep the cached query feature as the base.  Predicted state/readout
        # features may add to it, but cannot replace the cache itself.
        features = cached_features + prior['feature'] + prior_features
        # Posterior query losses should not train the shared prior-delta head
        # through their refined anchors.  prior_anchors above remains the
        # differentiable path for the prior box/cls/occupancy supervision.
        anchors = self._posterior_anchor_base(anchors, prior_anchors)

        all_cls_scores = []
        all_anchors = []
        for layer_idx in range(len(self.content_attn)):
            position = self.position_encoder(
                self._normalize_anchor(anchors))
            content_attended = self.content_attn[layer_idx](
                features, features, features, need_weights=False)[0]
            position_attended = self.position_attn[layer_idx](
                position, position, position, need_weights=False)[0]
            features = self.content_norm[layer_idx](
                features + content_attended)
            position = self.position_norm[layer_idx](
                position + position_attended)
            instance_features = features + position

            observation_features = self.aggregation(
                instance_features, anchors, observation)
            posterior = self.state_module.update(
                prior,
                observation_features,
                deterministic=deterministic)
            features = posterior['feature']
            delta = self.refine_anchor[layer_idx](features + position)
            anchors = self._apply_anchor_delta(anchors, delta, 0.01)
            features = self.ffn_norm[layer_idx](
                features + self.ffn[layer_idx](features))

            all_cls_scores.append(self.cls_head(features))
            all_anchors.append(anchors)

        # Only the final posterior contributes KL.  Earlier layers are decoder
        # iterations against the same prior, not independent time steps.
        last_kl = posterior['kl']
        kl_loss = self._reduce_kl(
            last_kl, batch_size, valid_mask, features)
        kl_raw = posterior.get('kl_raw', last_kl.detach()).detach()
        kl_per_dim = posterior.get('kl_per_dim')
        if kl_per_dim is not None:
            kl_per_dim = kl_per_dim.detach()

        final_features = features
        decoded = self.local_decoder(final_features)
        prior_decoded = self.local_decoder(prior_features)

        confidence = torch.sigmoid(all_cls_scores[-1]).amax(dim=-1)
        fields = {
            'anchor': all_anchors[-1],
            'feature': final_features,
            'h': posterior['h'],
            'z': posterior['z'],
            'confidence': confidence,
            'slot_id': slot_id,
        }
        next_state = self._select_memory(
            fields,
            confidence,
            valid_mask,
            invalid_memory,
            next_id_after_birth)

        prediction = {
            'all_cls_scores': all_cls_scores,
            'all_anchors': all_anchors,
            'state': next_state,
            'kl_loss': kl_loss,
            'final_features': final_features,
            'prior_features': prior_features,
            'prior_anchors': prior_anchors,
            'prior_cls_scores': prior_cls_scores,
            'history_mask': history_mask,
            'query_valid_mask': query_valid_mask,
            'history_counts': history_counts,
            'kl_raw': kl_raw,
            'decoded': decoded,
            'prior_decoded': prior_decoded,
        }
        for key in ('kl_dyn', 'kl_rep', 'free_nats_fraction',
                    'posterior_std_mean'):
            if key in posterior:
                prediction[key] = posterior[key].detach()
        if kl_per_dim is not None:
            prediction['kl_per_dim'] = kl_per_dim
        return prediction

    def _final_matching(self, prediction, gt_bboxes_3d, gt_labels_3d):
        """Match final posterior queries to GT for loss-only geometry targets."""
        all_cls_scores = prediction['all_cls_scores']
        all_anchors = prediction['all_anchors']
        batch_size = all_cls_scores[0].shape[0]
        if not isinstance(gt_bboxes_3d, (list, tuple)):
            gt_bboxes_3d = [gt_bboxes_3d]
        if not isinstance(gt_labels_3d, (list, tuple)):
            gt_labels_3d = [gt_labels_3d]
        if len(gt_bboxes_3d) != batch_size or len(gt_labels_3d) != batch_size:
            raise ValueError('GT batch size does not match prediction')

        matched_gt_anchors = torch.zeros_like(all_anchors[-1])
        positive_mask = torch.zeros(
            all_anchors[-1].shape[:2],
            dtype=torch.bool,
            device=all_anchors[-1].device)
        image_rows = []
        image_cols = []
        query_valid_mask = prediction['query_valid_mask'].bool()
        for batch_idx in range(batch_size):
            if not query_valid_mask[batch_idx].any():
                image_rows.append(torch.empty(
                    0, dtype=torch.long,
                    device=all_anchors[-1].device))
                image_cols.append(torch.empty(
                    0, dtype=torch.long,
                    device=all_anchors[-1].device))
                continue
            gt_anchors = self._boxes_to_anchors(
                gt_bboxes_3d[batch_idx]).to(all_anchors[-1].device)
            gt_labels = gt_labels_3d[batch_idx].to(
                device=all_anchors[-1].device, dtype=torch.long)
            rows, cols = self._match_batch(
                all_anchors[-1][batch_idx],
                all_cls_scores[-1][batch_idx],
                gt_anchors,
                gt_labels)
            if rows.numel():
                matched_gt_anchors[batch_idx, rows] = gt_anchors[cols]
                positive_mask[batch_idx, rows] = True
            image_rows.append(rows)
            image_cols.append(cols)
        return matched_gt_anchors, positive_mask, image_rows, image_cols

    @staticmethod
    def _strict_differentiable_zero(reference):
        return reference.sum() * 0.0

    def loss_aux(self, prediction, gt_boxes, gt_labels):
        """Compute posterior and history-only prior auxiliary losses.

        Returns one MMDetection-style dictionary.  Entries whose names contain
        ``loss`` are differentiable training losses.  All other entries are
        detached diagnostics; their names deliberately contain no ``loss``
        substring so the runner stores them as metrics rather than optimising
        them.

        Without GT tracking identities, a posterior match only assigns the
        current frame's GT to a query.  It does not establish physical object
        identity across frames.
        """
        prediction_keys = ('all_cls_scores', 'all_anchors', 'history_mask',
                           'query_valid_mask', 'prior_anchors',
                           'prior_cls_scores', 'prior_decoded', 'decoded')
        missing = [key for key in prediction_keys if key not in prediction]
        if missing:
            raise KeyError('prediction missing fields: {}'.format(missing))

        if not isinstance(gt_boxes, (list, tuple)):
            gt_boxes = [gt_boxes]
        if not isinstance(gt_labels, (list, tuple)):
            gt_labels = [gt_labels]
        batch_size = prediction['all_cls_scores'][0].shape[0]
        if len(gt_boxes) != batch_size or len(gt_labels) != batch_size:
            raise ValueError('GT batch size does not match prediction')

        query_valid_mask = prediction['query_valid_mask'].bool()
        valid_batch = query_valid_mask.any(dim=1)
        zero_base = prediction['final_features'].sum() * 0.0
        if valid_batch.any():
            filtered_prediction = {
                'all_cls_scores': [
                    scores[valid_batch]
                    for scores in prediction['all_cls_scores']],
                'all_anchors': [
                    anchors[valid_batch]
                    for anchors in prediction['all_anchors']],
                'kl_loss': prediction['kl_loss'],
            }
            filtered_gt = [
                gt_boxes[index] for index in range(batch_size)
                if valid_batch[index]]
            filtered_labels = [
                gt_labels[index] for index in range(batch_size)
                if valid_batch[index]]
            posterior_losses = super().loss(
                filtered_prediction, filtered_gt, filtered_labels)
        else:
            posterior_losses = {}
            num_layers = len(prediction['all_cls_scores'])
            for layer_index in range(num_layers):
                prefix = '' if layer_index == num_layers - 1 else (
                    'd{}.'.format(layer_index))
                posterior_losses[prefix + 'loss_cls'] = zero_base
                posterior_losses[prefix + 'loss_bbox'] = zero_base
        losses = {}
        for name, value in posterior_losses.items():
            if name == 'loss_kl':
                continue
            losses[name] = value * self.posterior_loss_weight

        last_kl = prediction['kl_loss']
        losses['loss_kl'] = last_kl * self.kl_weight

        (matched_gt_anchors, positive_mask, image_rows,
         image_cols) = self._final_matching(
             prediction, gt_boxes, gt_labels)
        history_mask = prediction['history_mask'].bool()
        positive_mask = positive_mask & query_valid_mask
        history_valid = history_mask & query_valid_mask
        history_positive = positive_mask & history_mask

        final_anchors = prediction['all_anchors'][-1]
        posterior_targets = occupancy_targets(
            final_anchors,
            matched_gt_anchors,
            positive_mask,
            resolution=self.decoder_resolution,
            support_scale=self.support_scale)
        posterior_occupancy = balanced_occupancy_loss(
            prediction['decoded']['occupancy_logits'],
            posterior_targets,
            positive_mask,
            valid_mask=query_valid_mask)
        losses['loss_posterior_occupancy'] = (
            posterior_occupancy * self.occupancy_loss_weight)

        prior_anchors = prediction['prior_anchors']
        prior_cls_scores = prediction['prior_cls_scores']
        if history_positive.any():
            prediction_norm = self._normalize_anchor(
                prior_anchors[history_positive])
            target_norm = self._normalize_anchor(
                matched_gt_anchors[history_positive])
            prior_count = history_positive.sum().clamp(min=1)
            prior_box = (prediction_norm - target_norm).abs().sum() / prior_count
        else:
            prior_box = self._strict_differentiable_zero(prior_anchors)
        losses['loss_prior_box'] = prior_box * self.prior_loss_weight

        if history_valid.any():
            prior_cls_targets = prior_cls_scores.new_zeros(
                prior_cls_scores.shape)
            if history_positive.any():
                # The assignment is current-frame supervision only.  It does
                # not claim that a cached slot is the same physical object.
                for batch_idx, (rows, cols) in enumerate(
                        zip(image_rows, image_cols)):
                    for query_index, gt_index in zip(rows, cols):
                        if not history_valid[batch_idx, query_index]:
                            continue
                        label = gt_labels[batch_idx][gt_index].to(
                            device=prior_cls_scores.device,
                            dtype=torch.long)
                        prior_cls_targets[
                            batch_idx, query_index, label] = 1.0
            prior_cls_element = self._sigmoid_focal_loss(
                prior_cls_scores, prior_cls_targets)
            prior_cls_element = prior_cls_element * history_valid[..., None]
            prior_count = history_positive.sum().clamp(min=1)
            prior_cls = prior_cls_element.sum() / prior_count
        else:
            prior_cls = self._strict_differentiable_zero(prior_cls_scores)
        losses['loss_prior_cls'] = prior_cls * self.prior_loss_weight

        if history_valid.any():
            prior_targets = occupancy_targets(
                prior_anchors,
                matched_gt_anchors,
                history_positive,
                resolution=self.decoder_resolution,
                support_scale=self.support_scale)
            prior_occupancy = balanced_occupancy_loss(
                prediction['prior_decoded']['occupancy_logits'],
                prior_targets,
                history_positive,
                valid_mask=history_valid)
        else:
            prior_occupancy = self._strict_differentiable_zero(
                prediction['prior_decoded']['occupancy_logits'])
        losses['loss_prior_occupancy'] = (
            prior_occupancy * self.occupancy_loss_weight)

        positive_count = positive_mask.sum()
        history_positive_count = history_positive.sum()
        if positive_count.item() > 0:
            history_fraction = (
                history_positive_count.to(dtype=final_anchors.dtype)
                / positive_count.to(dtype=final_anchors.dtype))
        else:
            history_fraction = final_anchors.new_zeros(())

        count_dtype = final_anchors.dtype
        losses['posterior_match_count'] = positive_count.detach().to(
            dtype=count_dtype)
        losses['prior_positive_count'] = history_positive_count.detach().to(
            dtype=count_dtype)
        losses['history_query_count'] = history_valid.sum().detach().to(
            dtype=count_dtype)
        losses['valid_query_count'] = query_valid_mask.sum().detach().to(
            dtype=count_dtype)
        losses['history_match_fraction'] = history_fraction.detach()
        return losses

    def loss(self, prediction, gt_bboxes_3d, gt_labels_3d):
        """Compatibility wrapper for callers that only need the loss dict."""
        return self.loss_aux(prediction, gt_bboxes_3d, gt_labels_3d)

    def get_bboxes(self, prediction, img_metas, rescale=False):
        """The query bank is not a final dense detection consumer."""
        del prediction, img_metas, rescale
        raise NotImplementedError(
            'ObjectBEVQueryBank does not produce final detections; consume '
            'decoded/all_anchors in the separate dense detector')


__all__ = ['ObjectBEVQueryBank']
