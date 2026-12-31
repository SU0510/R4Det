import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from mmcv.ops import ModulatedDeformConv2d
from mmcv.runner import BaseModule, auto_fp16
from mmcv.cnn import ConvModule, xavier_init

from mmdet3d.models.builder import FUSION_LAYERS
from me_rssm.future_write import (
    FutureWriteHead,
    combine_future_write_edges,
    future_write_loss,
    sample_object_states,
)


def _bound_logstd_upper_soft(logstd, max_value=0.0, beta=10.0):
    """Smooth upper logstd bound with nonzero gradient at the cap.

    Approximates ``logstd`` for values well below ``max_value`` and approaches
    ``max_value`` asymptotically above it, so std<=exp(max_value) remains
    enforced. Unlike a hard clamp, the derivative at the boundary is sigmoid
    (0.5 at max_value) instead of zero, without the unbounded gradient of a
    straight-through estimator that previously destabilized calibration.
    """
    return max_value - F.softplus(beta * (max_value - logstd)) / beta


def _snapshot_rng():
    state = [torch.get_rng_state()]
    if torch.cuda.is_initialized():
        state.extend(torch.cuda.get_rng_state_all())
    return state


def _restore_rng(state):
    torch.set_rng_state(state[0])
    if torch.cuda.is_initialized() and len(state) > 1:
        torch.cuda.set_rng_state_all(state[1:])


def _snapshot_bn(module):
    """Object-identity snapshot of every BN buffer under ``module``.

    Stores the LIVE buffer tensors themselves (Python references keep them
    alive), NOT clones: `_swap_bn_restore_objects` must reinstate the exact
    original objects so that after a checkpoint reentry both the content AND
    the version counter of the live buffers equal the forward-time state
    (n3-v3 prereg gate G4, docs/n3v3_prereg_20261204.md section 4; the
    previous clone-based snapshot silently replaced the live buffers with
    backward-time clones -- content survived, object identity and the live
    version counter did not).
    """
    state = []
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            state.append((child, child.running_mean,
                          child.running_var, child.num_batches_tracked))
    return state


def _restore_bn(state):
    for child, running_mean, running_var, num_batches_tracked in state:
        child.running_mean.copy_(running_mean)
        child.running_var.copy_(running_var)
        child.num_batches_tracked.copy_(num_batches_tracked)


def _swap_bn_to_clones(module):
    """Replace live BN buffers with fresh clones (2026-11-29).

    The recompute inside `_FutureStateCheckpoint.backward` runs BN forwards
    whose in-place running-stat updates bump the version counter of the live
    buffer tensors. If the surrounding graph (current-frame losses) saved
    those same buffer tensors, autograd's version check then rejects the
    backward. Recomputing against clones keeps every saved tensor untouched;
    `_swap_bn_restore_objects` puts the original objects back afterwards, so
    both content and version counter are exactly the forward-time state.
    """
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.running_mean = child.running_mean.detach().clone()
            child.running_var = child.running_var.detach().clone()
            child.num_batches_tracked = child.num_batches_tracked.detach().clone()


def _swap_bn_restore_objects(module, state):
    for child, running_mean, running_var, num_batches_tracked in state:
        child.running_mean = running_mean
        child.running_var = running_var
        child.num_batches_tracked = num_batches_tracked


def _is_stateful_buffer_name(attr_name):
    """True for every training-mutated statistics buffer (n3v4 audit)."""
    return (attr_name.startswith('running')
            or attr_name == 'num_batches_tracked')


def _swap_stateful_to_clones(module):
    """Swap EVERY stateful buffer under ``module`` for a fresh clone.

    n3v4 BN-closure fix (prereg docs/n3v4_bnclosure_prereg_20261206.md
    section 2: the ONLY variable vs n3v3 is zero stateful-statistics
    pollution during write-branch computation).  This is the G4
    object-swap pattern (`_swap_bn_to_clones`) generalized from the 4
    `_BatchNorm` modules to EVERY ``running_*`` / ``num_batches_tracked``
    buffer of ANY module: mutations made during the wrapped computation
    land on the clones, and `_swap_stateful_restore_objects` reinstates
    the ORIGINAL objects afterwards, so content AND version counter AND
    object identity of the live buffers are exactly the pre-call state.
    The 2026-12-06 exhaustive audit (12 batches x 24 write calls, zero-loss
    edge batches included) proved the reentry forward mutates exactly the
    4 fusion BN2d modules x {running_mean, running_var,
    num_batches_tracked}; the capture is deliberately a superset so a
    future non-BN stateful module cannot reopen the leak silently.
    """
    pairs = []
    for mod in module.modules():
        for attr, buf in list(mod._buffers.items()):
            if buf is not None and _is_stateful_buffer_name(attr):
                pairs.append((mod, attr, buf))
                mod._buffers[attr] = buf.detach().clone()
    return pairs


def _swap_stateful_restore_objects(pairs):
    """Reinstate the original buffer objects captured by the entry swap."""
    for mod, attr, buf in pairs:
        mod._buffers[attr] = buf


class _FutureStateCheckpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fusion, feat, h_state, z_state, velocity,
                use_posterior, deterministic, frame_targets, state_fresh,
                sample_valid, dummy):
        ctx.fusion = fusion
        B = int(feat.shape[0])
        if sample_valid is None:
            valid = None
        else:
            valid = sample_valid.to(device=feat.device,
                                    dtype=torch.bool).reshape(-1)
            if valid.numel() != B:
                raise ValueError(
                    'sample_valid must have one entry per batch sample: '
                    f'{tuple(valid.shape)} vs {B}')
            if bool(valid.all()):
                valid = None
            elif not bool(valid.any()):
                raise ValueError('sample_valid has no valid samples')
        ctx.sample_valid = valid

        def _sel(x):
            if x is None or valid is None:
                return x
            return x[valid]
        # Recompute leaves: detached copies of the incoming tensors.  In
        # the BPTT folded window h_state/z_state arrive LIVE (the previous
        # folded frame's in-graph outputs); the recompute graph must treat
        # them as leaves and deliver their gradients back through this
        # Function's backward (k=2 state chain).  feat stays gradient-free
        # by fw-family discipline (the write graph is
        # {align->transition->encoder->posterior}; the backbone never
        # receives write/state gradients).
        feat_in = feat.detach()
        # The recompute leaves must REQUIRE GRAD for the state chain to
        # carry gradient through this Function (a plain detached leaf is a
        # constant -- the k=2 chain would silently die here).  Burn-in
        # inputs are already grad-free, so their contract is unchanged.
        h_in = h_state.detach().requires_grad_(h_state.requires_grad)
        z_in = z_state.detach().requires_grad_(z_state.requires_grad)
        # frame_targets: (occ, vel, z, rcs, mask) raw-radar BEV targets for
        # THIS frame (vel/z/rcs/mask None when posterior recon is off).
        t_occ = t_vel = t_z = t_rcs = t_mask = None
        if frame_targets is not None:
            t_occ, t_vel, t_z, t_rcs, t_mask = frame_targets
        ctx.save_for_backward(feat_in, h_in, z_in,
                              t_occ, t_vel, t_z, t_rcs, t_mask)
        ctx.velocity = velocity
        ctx.use_posterior = use_posterior
        ctx.deterministic = deterministic
        ctx.state_fresh = state_fresh
        ctx.forward_rng = _snapshot_rng()
        with torch.no_grad():
            (h_t, z_t, h_aligned, z_aligned,
             mu_q, logstd_q, mu_p, logstd_p) = fusion._future_state_path(
                feat_in, h_in, z_in, velocity,
                use_posterior, deterministic, want_latents=True,
                state_fresh=state_fresh)
            # Per-frame losses (§333 DreamerV1 alignment): REAL scalar values
            # computed in forward; their gradients are manufactured in
            # backward() through the recompute, so the outer graph sees the
            # true loss value while the state chain carries the gradient.
            kl_val, kl_stats = fusion.kl_loss(
                _sel(mu_q), _sel(logstd_q), _sel(mu_p), _sel(logstd_p))
            kl_val = kl_val * fusion.kl_scale
            fusion._hist_frame_kl_stats = kl_stats
            fc_val = None
            post_val = None
            prior_val = None
            if t_occ is not None and not state_fresh:
                # predict THIS frame's occupancy from the raw h_{t-1}
                # (pre-alignment) -- same 1-step prediction gap as the
                # current-frame forecast. Optional previous-z input supplies
                # the observed state at t=0, where the fresh h0 is only the
                # zero-state transition fixed point and carries no observation.
                pred_occ = fusion.occ_pred_head(
                    fusion._forecast_input(h_in, z_in))
                fc_val = fusion.forecast_loss(
                    _sel(pred_occ), _sel(t_occ))
            if t_vel is not None:
                # per-frame posterior recon (§333 补遗 6, user ruling): the
                # posterior (h_t, z_t) of EVERY folded frame gets its own
                # raw-radar anchor -- head sharing alone does not anchor each
                # frame's posterior state. Computed at t=0 too (no h_{t-1}
                # needed, unlike the forecast).
                _p_logits = fusion.posterior_occ_head(
                    torch.cat([h_t, z_t], dim=1))
                post_val = fusion.posterior_occ_loss(
                    _sel(_p_logits), _sel(t_occ), _sel(t_vel),
                    _sel(t_z), _sel(t_rcs), _sel(t_mask))
                if getattr(fusion, 'prior_occ_cfg', None) is not None:
                    # Outer _FutureStateCheckpoint already restores RNG and
                    # protects BN; avoid a nested prior-occ checkpoint that
                    # would recompute this head a second time in backward.
                    _pr_logits = fusion._prior_occ_logits_impl(
                        h_t, mu_p, logstd_p, deterministic)
                    prior_val = fusion.prior_occ_loss(
                        _sel(_pr_logits), _sel(t_occ), _sel(t_vel),
                        _sel(t_z), _sel(t_rcs), _sel(t_mask),
                        logstd_p=_sel(logstd_p), logstd_q=_sel(logstd_q))
        ctx.mark_non_differentiable(h_aligned, z_aligned)
        kl_out = kl_val + dummy * 0.0
        fc_out = (fc_val + dummy * 0.0) if fc_val is not None else None
        post_out = (post_val + dummy * 0.0) if post_val is not None else None
        prior_out = (prior_val + dummy * 0.0) if prior_val is not None else None
        return (h_t, z_t, h_aligned, z_aligned, kl_out, fc_out, post_out,
                prior_out)

    @staticmethod
    def backward(ctx, grad_h, grad_z, grad_h_aligned, grad_z_aligned,
                 grad_kl, grad_fc, grad_post, grad_prior):
        if not any(p.requires_grad for p in ctx.fusion.parameters()):
            return (None, None, None, None, None, None, None, None,
                    None, None, None)
        valid = ctx.sample_valid

        def _sel(x):
            if x is None or valid is None:
                return x
            return x[valid]

        (feat, h_state, z_state,
         t_occ, t_vel, t_z, t_rcs, t_mask) = ctx.saved_tensors
        # Content+object snapshot: `_swap_bn_to_clones` swaps in fresh buffer
        # objects so the recompute's in-place running-stat updates bump only
        # clones, and `_swap_bn_restore_objects` reinstates the original
        # tensors -- content AND version counter identical to the moment the
        # surrounding graph saved them (2026-11-29; `copy_`-based restore
        # bumped versions and broke the joint backward, see §253.4).
        bn_saved = _snapshot_bn(ctx.fusion)
        rng_state = _snapshot_rng()
        try:
            _restore_rng(ctx.forward_rng)
            _swap_bn_to_clones(ctx.fusion)
            with torch.enable_grad():
                (h_t, z_t, _, _,
                 mu_q, logstd_q, mu_p, logstd_p) = \
                    ctx.fusion._future_state_path(
                        feat, h_state, z_state, ctx.velocity,
                        ctx.use_posterior, ctx.deterministic,
                        want_latents=True, state_fresh=ctx.state_fresh)
                kl, _ = ctx.fusion.kl_loss(
                    _sel(mu_q), _sel(logstd_q), _sel(mu_p),
                    _sel(logstd_p))
                kl = kl * ctx.fusion.kl_scale
                outputs, gradients = [h_t, z_t, kl], [grad_h, grad_z, grad_kl]
                if (t_occ is not None and not ctx.state_fresh
                        and grad_fc is not None):
                    pred_occ = ctx.fusion.occ_pred_head(
                        ctx.fusion._forecast_input(h_state, z_state))
                    fc = ctx.fusion.forecast_loss(
                        _sel(pred_occ), _sel(t_occ))
                    outputs.append(fc)
                    gradients.append(grad_fc)
                if t_vel is not None and grad_post is not None:
                    _p_logits = ctx.fusion.posterior_occ_head(
                        torch.cat([h_t, z_t], dim=1))
                    post = ctx.fusion.posterior_occ_loss(
                        _sel(_p_logits), _sel(t_occ), _sel(t_vel),
                        _sel(t_z), _sel(t_rcs), _sel(t_mask))
                    outputs.append(post)
                    gradients.append(grad_post)
                if (t_vel is not None and grad_prior is not None
                        and getattr(ctx.fusion, 'prior_occ_cfg', None)
                        is not None):
                    _pr_logits = ctx.fusion._prior_occ_logits_impl(
                        h_t, mu_p, logstd_p, ctx.deterministic)
                    prior = ctx.fusion.prior_occ_loss(
                        _sel(_pr_logits), _sel(t_occ), _sel(t_vel),
                        _sel(t_z), _sel(t_rcs), _sel(t_mask),
                        logstd_p=_sel(logstd_p), logstd_q=_sel(logstd_q))
                    outputs.append(prior)
                    gradients.append(grad_prior)
                # filter None grads: the fw write paths consume ONLY h_t/z_t
                # (kl_out/fc_out/post_out unused -> their grads arrive None);
                # autograd.backward must not receive None entries
                pairs = [(o, g) for o, g in zip(outputs, gradients)
                         if g is not None and o.requires_grad]
                if pairs:
                    torch.autograd.backward([o for o, _ in pairs],
                                            [g for _, g in pairs])
        finally:
            _restore_rng(rng_state)
            _swap_bn_restore_objects(ctx.fusion, bn_saved)
        # h_state/z_state gradients route back to the Function's inputs:
        # in the burn-in path those inputs are detached copies (the grads
        # land on tensors nobody consumes -- burn-in behavior unchanged),
        # in the BPTT folded window they are the live tensors and the
        # gradient continues through the previous frame's checkpoint.
        h_grad = h_state.grad if h_state.grad is not None else None
        z_grad = z_state.grad if z_state.grad is not None else None
        return (None, None, h_grad, z_grad, None, None, None, None,
                None, None, None)


class _HistoryResidualCheckpoint(torch.autograd.Function):
    """Checkpointed strict history/prior residual (bptt2-style wheel).

    Forward runs the strict branch under no_grad and retains only the output
    residual; backward recomputes the branch under enable_grad so parameter
    gradients accumulate into p.grad exactly like _FutureStateCheckpoint.
    This keeps the detection head's extra history branch from holding a
    second full activation graph in a bs2 training step.
    """

    @staticmethod
    def forward(ctx, fusion, h_prev, z_prev, dummy):
        ctx.fusion = fusion
        h_in = h_prev.detach().requires_grad_(h_prev.requires_grad)
        z_in = z_prev.detach().requires_grad_(z_prev.requires_grad)
        ctx.save_for_backward(h_in, z_in)
        with torch.no_grad():
            residual = fusion._strict_history_residual_impl(h_in, z_in)
        return residual

    @staticmethod
    def backward(ctx, grad_residual):
        if not any(p.requires_grad for p in ctx.fusion.parameters()):
            return None, None, None, None
        h_in, z_in = ctx.saved_tensors
        with torch.enable_grad():
            residual = ctx.fusion._strict_history_residual_impl(h_in, z_in)
            if residual.requires_grad:
                torch.autograd.backward(residual, grad_residual)
        h_grad = h_in.grad if h_in.requires_grad else None
        z_grad = z_in.grad if z_in.requires_grad else None
        return None, h_grad, z_grad, None


class _PriorOccLogitsCheckpoint(torch.autograd.Function):
    """Checkpoint the prior occupancy head without changing its semantics.

    The prior decoder can optionally consume a sampled prior latent
    (``use_prior_sample``) and is conditioned on h_t, mu_p and logstd_p.  At
    bs2 its forward activations add enough retained memory to push the
    full detector over 24 GB.  Forward runs under no_grad and backward
    recomputes the exact same branch (with RNG restored for the sample and
    BN buffers swapped to clones so running stats are updated only once).
    """

    @staticmethod
    def forward(ctx, fusion, h_t, mu_p, logstd_p, deterministic):
        ctx.fusion = fusion
        h_in = h_t.detach().requires_grad_(h_t.requires_grad)
        mu_in = mu_p.detach().requires_grad_(mu_p.requires_grad)
        log_in = logstd_p.detach().requires_grad_(logstd_p.requires_grad)
        ctx.save_for_backward(h_in, mu_in, log_in)
        ctx.deterministic = deterministic
        ctx.forward_rng = _snapshot_rng()
        with torch.no_grad():
            logits = fusion._prior_occ_logits_impl(
                h_in, mu_in, log_in, deterministic)
        return logits

    @staticmethod
    def backward(ctx, grad_logits):
        if not any(p.requires_grad for p in ctx.fusion.parameters()):
            return None, None, None, None, None
        if grad_logits is None:
            return None, None, None, None, None
        h_in, mu_in, log_in = ctx.saved_tensors
        bn_saved = _snapshot_bn(ctx.fusion)
        rng_state = _snapshot_rng()
        try:
            _restore_rng(ctx.forward_rng)
            _swap_bn_to_clones(ctx.fusion)
            with torch.enable_grad():
                logits = ctx.fusion._prior_occ_logits_impl(
                    h_in, mu_in, log_in, ctx.deterministic)
                if logits.requires_grad:
                    torch.autograd.backward(logits, grad_logits)
        finally:
            _restore_rng(rng_state)
            _swap_bn_restore_objects(ctx.fusion, bn_saved)
        h_grad = h_in.grad if h_in.requires_grad else None
        mu_grad = mu_in.grad if mu_in.requires_grad else None
        log_grad = log_in.grad if log_in.requires_grad else None
        return None, h_grad, mu_grad, log_grad, None


class _StrictHistoryH1Checkpoint(torch.autograd.Function):
    """Checkpoint combined strict-history H1 supervision.

    Forward runs the strict transition + prior_occ + feature-space H1
    supervision under no_grad and keeps only the two scalar loss values.
    Backward recomputes the same branch with RNG restored and BN buffers
    swapped to clones, matching _PriorOccLogitsCheckpoint semantics.  This
    removes the full H1 activation graph from the detector's peak-memory
    phase; it is required because the H1 feature loss otherwise keeps full
    BEV-resolution feature maps alive until backward and pushes the
    bs2 detector over 24 GB at data-dependent high-memory batches.
    """

    @staticmethod
    def forward(ctx, fusion, h_prev, z_prev, target_radar, z_post,
                raw_w, feat_w):
        ctx.fusion = fusion
        ctx.raw_w = float(raw_w)
        ctx.feat_w = float(feat_w)
        h_in = h_prev.detach().requires_grad_(h_prev.requires_grad)
        z_in = z_prev.detach().requires_grad_(z_prev.requires_grad)
        z_post_in = z_post.detach() if z_post is not None else None
        ctx.target_radar = target_radar
        ctx.z_post = z_post_in
        ctx.save_for_backward(h_in, z_in)
        ctx.forward_rng = _snapshot_rng()
        try:
            with torch.no_grad():
                raw_loss, feat_loss = \
                    fusion._strict_history_h1_total_loss_impl(
                        h_in, z_in, target_radar, z_post_in,
                        ctx.raw_w, ctx.feat_w, prior_head_checkpoint=False)
                if raw_loss is None:
                    raw_loss = h_in.new_zeros(())
                if feat_loss is None:
                    feat_loss = h_in.new_zeros(())
        finally:
            # H1 samples its own prior latent; do not shift the main RSSM
            # posterior/prior stochastic stream (deterministic seed parity).
            _restore_rng(ctx.forward_rng)
        return raw_loss, feat_loss

    @staticmethod
    def backward(ctx, grad_raw, grad_feat):
        if not any(p.requires_grad for p in ctx.fusion.parameters()):
            return (None, None, None, None, None, None, None)
        h_in, z_in = ctx.saved_tensors
        bn_saved = _snapshot_bn(ctx.fusion)
        rng_state = _snapshot_rng()
        try:
            _restore_rng(ctx.forward_rng)
            _swap_bn_to_clones(ctx.fusion)
            with torch.enable_grad():
                raw_loss, feat_loss = \
                    ctx.fusion._strict_history_h1_total_loss_impl(
                        h_in, z_in, ctx.target_radar, ctx.z_post,
                        ctx.raw_w, ctx.feat_w, prior_head_checkpoint=False)
                losses = []
                grads = []
                if (ctx.raw_w > 0.0 and raw_loss is not None
                        and raw_loss.requires_grad and grad_raw is not None):
                    losses.append(raw_loss)
                    grads.append(grad_raw)
                if (ctx.feat_w > 0.0 and feat_loss is not None
                        and feat_loss.requires_grad and grad_feat is not None):
                    losses.append(feat_loss)
                    grads.append(grad_feat)
                if losses:
                    torch.autograd.backward(losses, grads)
        finally:
            _restore_rng(rng_state)
            _swap_bn_restore_objects(ctx.fusion, bn_saved)
        h_grad = h_in.grad if h_in.requires_grad else None
        z_grad = z_in.grad if z_in.requires_grad else None
        return None, h_grad, z_grad, None, None, None, None


class ConvGRUCell(nn.Module):
    """Convolutional GRU cell for 2D feature maps.

    Standard GRU equations adapted for spatial (B, C, H, W) tensors.
    Input x = [z_{t-1}, action_t], hidden state h = h_{t-1}.

        r_t = σ(conv_r([x, h]))          # reset gate
        u_t = σ(conv_u([x, h]))          # update gate
        h̃_t = tanh(conv_h([x, r_t*h]))  # candidate
        h_t = (1 - u_t)*h + u_t*h̃_t     # output
    """

    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2

        self.reset_conv = nn.Conv2d(
            input_dim + hidden_dim, hidden_dim,
            kernel_size, padding=padding
        )

        self.update_conv = nn.Conv2d(
            input_dim + hidden_dim, hidden_dim,
            kernel_size, padding=padding
        )

        self.candidate_conv = nn.Conv2d(
            input_dim + hidden_dim, hidden_dim,
            kernel_size, padding=padding
        )

    def forward(self, x, h):
        """
        Args:
            x: Input tensor (B, input_dim, H, W) — concat of [z_{t-1}, action].
            h: Hidden state (B, hidden_dim, H, W) — h_{t-1}.
        Returns:
            h_new: (B, hidden_dim, H, W)
        """
        combined = torch.cat([x, h], dim=1)

        r = torch.sigmoid(self.reset_conv(combined))
        u = torch.sigmoid(self.update_conv(combined))

        combined_c = torch.cat([x, r * h], dim=1)
        h_candidate = torch.tanh(self.candidate_conv(combined_c))

        h_new = (1.0 - u) * h + u * h_candidate
        return h_new


@FUSION_LAYERS.register_module()
class BEVRSSMTemporalFusion(BaseModule):
    """RSSM for BEV temporal fusion — per-frame recurrent processing (filtering mode).

    Each forward call processes ONE frame. The model maintains internal
    deterministic state h and stochastic state z across calls:

        h_t = ConvGRU(h_{t-1}, z_{t-1}, action)    ← recurrent transition
        prior:     p(z_t | h_t)                     ← KL regularizer only
        posterior: q(z_t | h_t, encoder(feat))      ← used for both train & inference
        KL = KL(q || p)
        output = output_proj(z_t) + feat

    h_0 is initialized to zeros (NOT from any observation).

    By default, both training and validation use the posterior mean mu_q
    deterministically (use_posterior=True, deterministic=True). The prior
    only serves as a KL regularizer — it is never used as the detection
    feature source at inference time.

    Args:
        in_channels (int): Input BEV feature channels.
        out_channels (int): Output BEV feature channels.
        kernel_size (int): Conv kernel size for GRU cell.
        latent_dim (int | None): Stochastic state dim (defaults to in_channels).
        h_dim (int | None): Deterministic state dim (defaults to out_channels).
        hidden_dim (int): Encoder hidden dimension.
        action_dim (int): Action (velocity) dimension.
        kl_scale (float): KL loss weight.
        free_nats (float): Free-bits threshold for KL (0 = disabled).
        min_std (float): Minimum std for logstd constraint.
        init_std (float): Initial std for prior/posterior logstd layers.
        norm_cfg (dict): Normalization config.
        act_cfg (dict): Activation config.
        init_cfg (dict): Init config.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        latent_dim=None,
        hidden_dim=64,
        action_dim=2,
        kl_scale=1.0,
        free_nats=0.0,
        kl_beta_dyn=None,
        kl_beta_rep=None,
        min_std=0.1,
        init_std=0.2,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        init_cfg=None,
        h_dim=None
    ):
        super().__init__(init_cfg)

        if in_channels != out_channels:
            out_channels = in_channels

        if latent_dim is None:
            latent_dim = in_channels
        if h_dim is None:
            h_dim = out_channels

        self.channels = out_channels
        self.h_dim = h_dim
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.kernel_size = kernel_size
        self.kl_scale = kl_scale
        self.free_nats = free_nats
        # Optional Dreamer-style split KL (stop-grad prior branch + smaller
        # posterior-representation branch). None keeps the legacy single-branch
        # KL bit-identical for every existing arm.
        self.kl_beta_dyn = (None if kl_beta_dyn is None
                            else float(kl_beta_dyn))
        self.kl_beta_rep = (None if kl_beta_rep is None
                            else float(kl_beta_rep))
        self.kl_balance_enabled = (self.kl_beta_dyn is not None
                                   or self.kl_beta_rep is not None)
        self.min_std = min_std
        self.min_logstd = math.log(min_std)
        self.init_std = init_std
        # StageB prior calibration defaults (used by MotionAlignedRSSMFusion
        # configs; harmless for legacy arms).
        self.prior_logstd_calib_weight = 0.0
        self.prior_logstd_calib_target = 0.05
        self.prior_logstd_calib_beta = 10.0

        ################################################
        # Encoder: observation → latent_dim
        ################################################
        self.encoder = nn.Sequential(
            ConvModule(
                in_channels,
                hidden_dim,
                3,
                padding=1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg
            ),
            ConvModule(
                hidden_dim,
                latent_dim,
                3,
                padding=1,
                norm_cfg=norm_cfg,
                act_cfg=None
            )
        )

        # Build-time switch: action_dim <= 0 disables the velocity branch
        # entirely (no extra channels, no zero-input in the graph). Set
        # action_dim>0 AND pass velocity in forward to re-enable. The action
        # code paths below are preserved for that future use.
        self.use_action = action_dim > 0

        ################################################
        # ConvGRU: h_{t-1} + z_{t-1} [+ action] → h_t
        ################################################
        gru_input_dim = latent_dim + (action_dim if self.use_action else 0)
        self.transition = ConvGRUCell(
            input_dim=gru_input_dim,
            hidden_dim=h_dim,
            kernel_size=kernel_size
        )

        ################################################
        # Prior: p(z | h)
        ################################################
        self.prior_mu = nn.Conv2d(
            h_dim,
            latent_dim,
            3,
            padding=1
        )
        self.prior_logstd = nn.Conv2d(
            h_dim,
            latent_dim,
            3,
            padding=1
        )

        ################################################
        # Posterior: q(z | h, e)
        ################################################
        self.posterior_mu = nn.Conv2d(
            h_dim + latent_dim,
            latent_dim,
            3,
            padding=1
        )
        self.posterior_logstd = nn.Conv2d(
            h_dim + latent_dim,
            latent_dim,
            3,
            padding=1
        )

        ################################################
        # Decoder: h + z → in_channels (reconstruct feat)
        ################################################
        self.decoder = nn.Sequential(
            ConvModule(
                h_dim + latent_dim,
                hidden_dim,
                3,
                padding=1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg
            ),
            ConvModule(
                hidden_dim,
                in_channels,
                3,
                padding=1,
                norm_cfg=norm_cfg,
                act_cfg=None
            )
        )

        ################################################
        # Output: z_t → out_channels
        # z_t already fuses temporal context (h_t) + current observation (e_t)
        # via the posterior q(z | h_t, e_t), so we project z_t directly.
        # Xavier-init (see init_weights); residual `+ feat` in forward keeps
        # output ≈ feat at the start while letting z_t contribute from step 1.
        ################################################
        self.output_proj = nn.Conv2d(
            latent_dim,
            out_channels,
            3,
            padding=1
        )

        # Internal recurrent state (per-batch, maintained across forward calls)
        self.h_state = None
        self.z_state = None

        self.init_weights()

    def _logstd_bias_value(self):
        """Compute bias for logstd layers so initial std ≈ init_std.

        Under the softplus constraint:
            logstd = min_logstd + softplus(raw_logstd - min_logstd)

        At init, raw_logstd = bias (weights are zero). Solving:
            bias = min_logstd + log(init_std / min_std - 1)

        For init_std=0.2, min_std=0.1: bias = log(0.1) ≈ -2.303, giving std ≈ 0.2.
        Requires init_std > min_std.
        """
        assert self.init_std > self.min_std, \
            f"init_std ({self.init_std}) must be > min_std ({self.min_std})"
        return self.min_logstd + math.log(self.init_std / self.min_std - 1.0)

    def init_weights(self):
        """Initialize weights with Xavier, then override logstd bias.

        output_proj is Xavier-initialized (Group 1 below) — NOT zero-init —
        so z_t contributes to the output from step 1. The residual `+ feat`
        in forward keeps output ≈ feat when z_t is small, but the projection
        is no longer frozen at zero, so the RSSM branch starts learning
        immediately instead of being gated off at init.
        """
        super().init_weights()

        # Group 1: Xavier init for mu/logstd/output layers
        for m in [self.prior_mu, self.prior_logstd,
                  self.posterior_mu, self.posterior_logstd,
                  self.output_proj]:
            if hasattr(m, 'weight'):
                xavier_init(m, distribution='uniform')

        # Group 2: Xavier init for ConvGRU layers
        for m in [self.transition.reset_conv,
                  self.transition.update_conv,
                  self.transition.candidate_conv]:
            if hasattr(m, 'weight'):
                xavier_init(m, distribution='uniform')
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.uniform_(m.bias, -0.1, 0.1)

        # Override: init prior/posterior logstd bias for controlled initial std
        bias_val = self._logstd_bias_value()
        nn.init.constant_(self.prior_logstd.bias, bias_val)
        nn.init.constant_(self.posterior_logstd.bias, bias_val)

    def reset_state(self):
        """Reset internal recurrent state (call at sequence boundaries)."""
        self.h_state = None
        self.z_state = None

    def reset_for_samples(self, mask):
        """Zero out internal state for specific samples (e.g. invalid prev frames).

        Args:
            mask: (B,) bool tensor, True = samples to reset.
        """
        if self.h_state is not None and mask.any():
            keep = ~mask
            self.h_state = torch.where(
                keep[:, None, None, None], self.h_state,
                torch.zeros_like(self.h_state))
            self.z_state = torch.where(
                keep[:, None, None, None], self.z_state,
                torch.zeros_like(self.z_state))

    def _constrained_logstd(self, logstd):
        """Constrain logstd to [min_logstd, 0] using a soft lower bound."""
        logstd = self.min_logstd + F.softplus(logstd - self.min_logstd)
        # Upper bound: std ≤ 1.0 to prevent variance explosion; the smooth
        # bound keeps boundary gradients alive (hard clamp zeroed ~89% prior
        # logstd) without STE instability.
        return _bound_logstd_upper_soft(logstd, max_value=0.0)

    @staticmethod
    def _parse_reliability_range_cfg(cfg, prefix):
        center = cfg.get('reliability_center_logstd', None)
        if center is not None:
            center = float(center)
            if not math.isfinite(center):
                raise ValueError(
                    f'{prefix}.reliability_center_logstd must be finite, '
                    f'got {center!r}')
        temperature = float(cfg.get('reliability_temperature', 1.0))
        if (not math.isfinite(temperature)) or temperature <= 0.0:
            raise ValueError(
                f'{prefix}.reliability_temperature must be finite and > 0, '
                f'got {temperature!r}')
        target_mean = cfg.get('reliability_target_mean', None)
        if target_mean is not None:
            target_mean = float(target_mean)
            if (not math.isfinite(target_mean)) or target_mean <= 0.0:
                raise ValueError(
                    f'{prefix}.reliability_target_mean must be finite and > 0, '
                    f'got {target_mean!r}')
        return center, temperature, target_mean

    def _prior_logstd_reliability(self, constrained_logstd,
                                  center_logstd=None,
                                  temperature=1.0,
                                  reduce_channels=False,
                                  target_mean=None):
        """Map constrained prior logstd to reliability.

        With ``center_logstd=None`` this preserves the legacy mapping:
        per-channel ``sigmoid(-logstd)`` and per-cell
        ``1 / (1 + exp(mean_logstd))``. Setting ``center_logstd`` enables a
        centered, temperature-scaled sigmoid
        ``sigmoid((center_logstd - logstd) / temperature)`` so reliability
        keeps a useful dynamic range instead of saturating near 0.5.
        """
        if reduce_channels:
            constrained_logstd = constrained_logstd.mean(dim=1, keepdim=True)
        if center_logstd is None:
            if reduce_channels:
                constrained_logstd = constrained_logstd.clamp(
                    min=-6.0, max=0.0)
            reliability = torch.sigmoid(-constrained_logstd)
        else:
            reliability = torch.sigmoid(
                (float(center_logstd) - constrained_logstd) /
                float(temperature))
        if target_mean is not None:
            target_mean = float(target_mean)
            if (not math.isfinite(target_mean)) or target_mean <= 0.0:
                raise ValueError(
                    'reliability_target_mean must be finite and > 0, '
                    f'got {target_mean!r}')
            dims = tuple(range(1, reliability.ndim))
            mean = reliability.mean(dim=dims, keepdim=True)
            reliability = reliability * (
                target_mean / mean.clamp_min(1e-6).detach())
        return reliability

    def sample(self, mu, logstd):
        """Sample from distribution with smooth minimum std constraint."""
        logstd = self._constrained_logstd(logstd)
        std = torch.exp(logstd)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _prior_occ_features(self, h_t, mu_p, logstd_p):
        if self.prior_occ_use_logstd:
            return torch.cat([h_t, mu_p, logstd_p], dim=1)
        return torch.cat([h_t, mu_p], dim=1)

    def _prior_occ_latent(self, mu_p, logstd_p, deterministic):
        if self.prior_occ_use_prior_sample and not deterministic:
            logstd = self._constrained_logstd(logstd_p)
            std = torch.exp(logstd)
            return torch.randn_like(std).mul_(std).add_(mu_p)
        return mu_p

    def _prior_occ_logits_impl(self, h_t, mu_p, logstd_p, deterministic):
        """Build 4-channel prior occupancy logits.

        With ``separate_continuous_head=True`` the occupancy channel keeps
        prior_logstd as input, while velocity/z/RCS use only [h_t, mu_p] so
        logstd does not couple into continuous radar channels.
        """
        latent = self._prior_occ_latent(mu_p, logstd_p, deterministic)
        if getattr(self, 'prior_occ_separate_cont', False):
            occ_logits = self.prior_occ_head(
                self._prior_occ_features(h_t, latent, logstd_p))[:, :1]
            cont_logits = self.prior_occ_cont_head(
                torch.cat([h_t, latent], dim=1))
            return torch.cat([occ_logits, cont_logits], dim=1)
        return self.prior_occ_head(
            self._prior_occ_features(h_t, latent, logstd_p))

    def _prior_occ_logits(self, h_t, mu_p, logstd_p, deterministic):
        if getattr(self, 'prior_occ_checkpoint', False):
            return _PriorOccLogitsCheckpoint.apply(
                self, h_t, mu_p, logstd_p, deterministic)
        return self._prior_occ_logits_impl(
            h_t, mu_p, logstd_p, deterministic)

    def kl_loss(self, mu_q, logstd_q, mu_p, logstd_p):
        """KL divergence with minimum variance, free-bits, and debug statistics.

        Returns:
            kl_mean: Averaged KL loss (after free-bits clamp).
            stats: dict of detached scalar tensors for logging.
        """
        with torch.no_grad():
            _raw_prior_logstd = logstd_p.detach().float()
            _raw_prior_logstd_mean = _raw_prior_logstd.mean()
            _raw_prior_logstd_gt0 = (
                _raw_prior_logstd > 0.0).float().mean()
            _raw_prior_logstd_gt_target = (
                _raw_prior_logstd > float(getattr(
                    self, 'prior_logstd_calib_target', 0.05))
            ).float().mean()
        # Smooth lower bound on logstd
        logstd_q = self.min_logstd + F.softplus(logstd_q - self.min_logstd)
        logstd_p = self.min_logstd + F.softplus(logstd_p - self.min_logstd)
        # Upper bound: std ≤ 1.0 to prevent variance explosion; smooth
        # upper bound keeps boundary gradients alive.
        logstd_q = _bound_logstd_upper_soft(logstd_q, max_value=0.0)
        logstd_p = _bound_logstd_upper_soft(logstd_p, max_value=0.0)

        var_q = torch.exp(2.0 * logstd_q)
        var_p = torch.exp(2.0 * logstd_p)
        std_q = torch.exp(logstd_q)
        std_p = torch.exp(logstd_p)

        # Per-element KL (before free-bits clamp)
        kl_raw = (
            logstd_p - logstd_q
            + (var_q + (mu_q - mu_p) ** 2) / (2.0 * var_p)
            - 0.5
        )

        # Free-bits: clamp per-element KL to at least `free_nats`.
        # Optional Dreamer-style split: L_dyn = KL(sg(q) || p) sends the
        # clamped KL gradient to prior only; L_rep = KL(q || sg(p)) sends a
        # (typically much smaller) share to posterior.  Both branches use the
        # same per-element free-nats floor; the numeric floor stays in nats.
        if self.kl_balance_enabled:
            beta_dyn = (1.0 if self.kl_beta_dyn is None
                        else self.kl_beta_dyn)
            beta_rep = (0.0 if self.kl_beta_rep is None
                        else self.kl_beta_rep)

            def _kl_elem(mq, lq, mp, lp):
                vq = torch.exp(2.0 * lq)
                vp = torch.exp(2.0 * lp)
                return (lp - lq + (vq + (mq - mp) ** 2) / (2.0 * vp)
                        - 0.5)

            kl_dyn = _kl_elem(mu_q.detach(), logstd_q.detach(),
                              mu_p, logstd_p)
            kl_rep = _kl_elem(mu_q, logstd_q,
                              mu_p.detach(), logstd_p.detach())
            if self.free_nats > 0:
                kl_dyn_clamped = torch.clamp(kl_dyn, min=self.free_nats)
                kl_rep_clamped = torch.clamp(kl_rep, min=self.free_nats)
            else:
                kl_dyn_clamped = kl_dyn
                kl_rep_clamped = kl_rep
            kl_clamped = (beta_dyn * kl_dyn_clamped
                          + beta_rep * kl_rep_clamped)
            _zeros = torch.zeros((), device=kl_raw.device)
            stats = dict(
                stat_kl_raw_mean=kl_raw.mean().detach(),
                stat_kl_effective_mean=kl_clamped.mean().detach(),
                stat_clamped_ratio=(
                    (kl_raw < self.free_nats).float().mean().detach()
                    if self.free_nats > 0 else _zeros),
                stat_mu_diff_sq=(mu_q - mu_p).square().mean().detach(),
                stat_posterior_std=std_q.mean().detach(),
                stat_prior_std=std_p.mean().detach(),
                stat_arch_prior_logstd_raw_mean=_raw_prior_logstd_mean,
                stat_arch_prior_logstd_raw_gt0_ratio=(
                    _raw_prior_logstd_gt0),
                stat_arch_prior_logstd_raw_gt_target_ratio=(
                    _raw_prior_logstd_gt_target),
                stat_kl_dyn_mean=kl_dyn_clamped.mean().detach(),
                stat_kl_rep_mean=kl_rep_clamped.mean().detach(),
                stat_kl_dyn_raw_mean=kl_dyn.mean().detach(),
                stat_kl_rep_raw_mean=kl_rep.mean().detach(),
                stat_kl_dyn_clamped_ratio=(
                    (kl_dyn < self.free_nats).float().mean().detach()
                    if self.free_nats > 0 else _zeros),
                stat_kl_rep_clamped_ratio=(
                    (kl_rep < self.free_nats).float().mean().detach()
                    if self.free_nats > 0 else _zeros),
            )
        else:
            if self.free_nats > 0:
                kl_clamped = torch.clamp(kl_raw, min=self.free_nats)
            else:
                kl_clamped = kl_raw

            # Debug statistics (all detached — no graph retained)
            stats = dict(
                stat_kl_raw_mean=kl_raw.mean().detach(),
                stat_kl_effective_mean=kl_clamped.mean().detach(),
                stat_clamped_ratio=(kl_raw < self.free_nats).float().mean().detach() if self.free_nats > 0 else
                    torch.zeros((), device=kl_raw.device),
                stat_mu_diff_sq=(mu_q - mu_p).square().mean().detach(),
                stat_posterior_std=std_q.mean().detach(),
                stat_prior_std=std_p.mean().detach(),
                stat_arch_prior_logstd_raw_mean=_raw_prior_logstd_mean,
                stat_arch_prior_logstd_raw_gt0_ratio=(
                    _raw_prior_logstd_gt0),
                stat_arch_prior_logstd_raw_gt_target_ratio=(
                    _raw_prior_logstd_gt_target),
            )

        # Keep a differentiable per-sample view for the folded-history loss.
        # The current-frame API still returns the batch scalar unchanged.
        kl_per_sample = kl_clamped.flatten(1).mean(dim=1)
        self._last_kl_per_sample = kl_per_sample
        return kl_per_sample.mean(), stats

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True):
        """Process ONE frame through the RSSM.

        Uses internal h_{t-1}, z_{t-1} from the previous call.
        Stores h_t, z_t for the next call.

        Args:
            feat: Current BEV feature (B, C, H, W).
            velocity: Ego-motion (B, action_dim). Defaults to zeros.
            use_posterior (bool): If True, use q(z|h,encoder(feat)).
                If False, use p(z|h). Default: True (filtering mode).
            deterministic (bool): If True, use the distribution mean (mu).
                If False, sample with noise. Default: True.
            detach_state (bool): If True, detach h/z before storing as the
                internal state for the next call. Set False only inside a
                code span that will fold the sequence, then reset the state
                or detach it at the fold boundary.

        Returns:
            output: Fused BEV feature (B, out_channels, H, W).
            reconstruction: Reconstructed feat (B, in_channels, H, W).
            kl: KL divergence loss (scalar).
            h_t: Deterministic state (B, h_dim, H, W).
            z_t: Stochastic state (B, latent_dim, H, W).
            stats: dict of debug statistics (detached scalars).
        """
        B, C, H, W = feat.shape

        ################################################
        # Velocity / action (skipped when use_action is False — keeps the
        # branch out of the graph without deleting the code).
        ################################################
        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat.device
                )
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W
            )
        else:
            velocity_map = None

        ################################################
        # Initialize state if first call
        # h_0 = zeros — NOT derived from any observation!
        ################################################
        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.h_dim, H, W)
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = torch.zeros(
                B, self.h_dim, H, W,
                device=feat.device, dtype=feat.dtype
            )
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W,
                device=feat.device, dtype=feat.dtype
            )

        ################################################
        # 1. Deterministic transition: h_t = ConvGRU(h_{t-1}, z_{t-1} [, action])
        ################################################
        if self.use_action:
            x = torch.cat([self.z_state, velocity_map], dim=1)
        else:
            x = self.z_state
        h_t = self.transition(x, self.h_state)

        ################################################
        # 2. Prior: p(z_t | h_t)
        ################################################
        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)

        ################################################
        # 3. Encode observation: e_t = encoder(feat)
        ################################################
        e_t = self.encoder(feat)

        ################################################
        # 4. Posterior: q(z_t | h_t, e_t)
        ################################################
        mu_q = self.posterior_mu(torch.cat([h_t, e_t], dim=1))
        logstd_q = self.posterior_logstd(torch.cat([h_t, e_t], dim=1))

        ################################################
        # 5. Select z_t based on use_posterior / deterministic
        ################################################
        if use_posterior:
            if deterministic:
                z_t = mu_q
            else:
                z_t = self.sample(mu_q, logstd_q)
        else:
            if deterministic:
                z_t = mu_p
            else:
                z_t = self.sample(mu_p, logstd_p)

        ################################################
        # 6. KL divergence (with debug statistics)
        ################################################
        kl, stats = self.kl_loss(mu_q, logstd_q, mu_p, logstd_p)

        ################################################
        # 7. Reconstruction: decoder(h_t, z_t) → feat
        ################################################
        reconstruction = self.decoder(
            torch.cat([h_t, z_t], dim=1)
        )

        ################################################
        # 8. Output: z_t → out_channels → residual to feat
        ################################################
        output = self.output_proj(z_t)
        output = output + feat  # residual: preserves original BEV features

        ################################################
        # 9. Store state for next frame. By default detach, otherwise the
        # state is kept in the graph for a bounded BPTT window.
        ################################################
        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        latent_loss = kl * self.kl_scale
        # Keep the exact per-sample value that produced index 2.  The folded
        # history path averages only valid batch members; using the raw KL
        # here would silently drop kl_scale (and any subclass-specific terms).
        self._last_latent_loss_per_sample = (
            self._last_kl_per_sample * self.kl_scale)
        return (output, reconstruction, latent_loss, h_t, z_t, stats)

class _ReliabilityGate(nn.Module):
    """Single-channel per-cell gate from normalized evidence + 2 stats."""

    def __init__(self, channels, out_channels=1):
        super().__init__()
        self.s_conv = nn.Conv2d(channels, out_channels, 1)
        # bias=False: one bias total, matching the original combined
        # Conv2d(channels+2, out_channels, 1) parameterization.
        self.stat_conv = nn.Conv2d(2, out_channels, 1, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.s_conv.weight)
        nn.init.zeros_(self.s_conv.bias)
        nn.init.zeros_(self.stat_conv.weight)

    def forward(self, s_norm, reliability, consistency):
        return (self.s_conv(s_norm) +
                self.stat_conv(torch.cat([reliability, consistency], dim=1)))


@FUSION_LAYERS.register_module()
class MotionAlignedRSSMFusion(BEVRSSMTemporalFusion):
    """RSSM with motion-aware deformable alignment of historical states.

    Before the ConvGRU transition, h_{t-1} and z_{t-1} are warped via
    ModulatedDeformConv2d using offsets/masks predicted from
    concat(feat_cur, h_{t-1}) and concat(feat_cur, z_{t-1}) respectively.

    This compensates for object motion between frames — without alignment,
    the GRU consumes spatially misaligned state at each pixel, injecting
    noise into the reset/update gates.

    Inherits all RSSM components (encoder, ConvGRU, prior, posterior,
    decoder, output_proj, KL loss, state management) from
    BEVRSSMTemporalFusion. Only the transition step is modified.

    Args:
        align_kernel_size (int): Kernel size for deformable alignment conv.
        align_deform_groups (int): Deformable groups.
        align_z_state (bool): Whether to also align z_state (default True).
        h_dim (int | None): Deterministic state width (defaults to out_channels).
        (All other args inherited from BEVRSSMTemporalFusion.)

    Invalid history frames are excluded from the per-frame checkpoint losses
    via ``sample_valid``.
    """

    accepts_sample_valid = True

    @property
    def accepts_need_output(self):
        return type(self).forward is MotionAlignedRSSMFusion.forward

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        latent_dim=None,
        hidden_dim=64,
        action_dim=2,
        kl_scale=1.0,
        free_nats=0.0,
        kl_beta_dyn=None,
        kl_beta_rep=None,
        min_std=0.1,
        init_std=0.2,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        align_offset_mode='current_and_state',
        align_mode='deform',
        publish_aligned_states=False,
        init_cfg=None,
        h_dim=None,
        future_write=None,
        forecast_occ=None,
        posterior_occ=None,
        prior_occ=None,
        history_consumer=None,
        aligned_prior_consumer=None
    ):
        self.history_consumer_cfg = (
            dict(history_consumer) if history_consumer else None)
        self.aligned_prior_consumer_cfg = (
            dict(aligned_prior_consumer) if aligned_prior_consumer else None)
        self.aligned_prior_consumer_enabled = bool(
            self.aligned_prior_consumer_cfg is not None
            and self.aligned_prior_consumer_cfg.get('enabled', False))
        self.aligned_prior_consumer_mode = str(
            (self.aligned_prior_consumer_cfg or {}).get('mode',
                                                       'bev_residual')).lower()
        self.aligned_prior_consistency_mode = str(
            (self.aligned_prior_consumer_cfg or {}).get(
                'consistency_mode', 'mu_q')).lower()
        if self.aligned_prior_consistency_mode not in ('mu_q', 'none', 'ones'):
            raise ValueError(
                'aligned_prior_consumer.consistency_mode must be '
                '"mu_q", "none" or "ones", got '
                f'{self.aligned_prior_consistency_mode!r}')
        self.aligned_prior_readout = None
        self.aligned_prior_gate = None
        self._last_aligned_prior_mu = None
        self._last_aligned_prior_logstd = None
        self._last_aligned_post_mu = None
        self._last_aligned_post_logstd = None
        self._last_aligned_prior_stats = None
        self.history_reliability_center_logstd = None
        self.history_reliability_temperature = 1.0
        self.history_reliability_target_mean = None
        self.aligned_prior_reliability_center_logstd = None
        self.aligned_prior_reliability_temperature = 1.0
        self.aligned_prior_reliability_target_mean = None
        self.history_consumer_enabled = bool(
            self.history_consumer_cfg is not None
            and self.history_consumer_cfg.get('enabled', False))
        self.history_gate = None
        self._last_history_consumer_stats = None
        self.future_write_cfg = dict(future_write) if future_write else None
        self.accepts_future_write = self.future_write_cfg is not None
        # The write path honours detach_state=False (BPTT folded-window
        # live-graph branch); R4Det.py's former `bptt_steps != 0` hard gate
        # is lifted only for fusions declaring this.
        self.accepts_future_write_bptt = self.future_write_cfg is not None
        self.future_write_head = None
        self.pending_future_write_loss = None
        self.pending_future_write_stats = None
        # Set alignment attrs BEFORE super().__init__() because it calls
        # init_weights() → _init_alignment_weights() which reads these.
        self.align_kernel_size = align_kernel_size
        self.align_deform_groups = align_deform_groups
        self.align_z_state = align_z_state
        self.align_offset_mode = str(align_offset_mode).lower()
        self.align_mode = str(align_mode).lower()
        if self.align_offset_mode not in ('current_and_state', 'state_only'):
            raise ValueError(
                'align_offset_mode must be "current_and_state" or '
                f'"state_only", got {self.align_offset_mode!r}')
        if self.align_mode not in ('deform', 'identity'):
            raise ValueError(
                'align_mode must be "deform" or "identity", got '
                f'{self.align_mode!r}')
        # SGCB hook: when True, forward() stores detached copies of the
        # deformable-aligned h/z states on ``self._sgcb_aligned`` for the
        # detector's SGCBAnchor3DHead context injection. Default False keeps
        # the module bit-identical to the pre-hook behaviour.
        self.publish_aligned_states = publish_aligned_states
        self._sgcb_aligned = None

        # Parent sets up: encoder, transition, prior, posterior, decoder,
        # output_proj, state attributes, and calls init_weights().
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            kl_scale=kl_scale,
            free_nats=free_nats,
            kl_beta_dyn=kl_beta_dyn,
            kl_beta_rep=kl_beta_rep,
            min_std=min_std,
            init_std=init_std,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            init_cfg=init_cfg,
            h_dim=h_dim
        )

        # ---- option-b grounded occupancy forecasting ----------------------
        # docs/rssm_predictive_pretrain_spec.md: predict the CURRENT frame's
        # raw-radar BEV occupancy from the PREVIOUS deterministic state
        # h_{t-1} (NO current observation) -- a genuine 1-step prediction gap
        # that the dead copy-recon (posterior sees its own target) lacks.
        # Under bptt2 the gradient flows through the transition rollout, so the
        # dynamics are trained by grounded prediction -- something the
        # stateless official GRU (zero history gradient) cannot do at all.
        # The head reads self.h_state BEFORE alignment/transition touch it
        # (alignment uses the current feat -> would leak); see forward().
        self.forecast_cfg = dict(forecast_occ) if forecast_occ else None
        self._pred_occ = None
        self.strict_history_h1_weight = 0.0
        self.strict_history_h1_feature_weight = 0.0
        self.strict_history_h1_checkpoint = True
        self.strict_history_h1_detach_output_proj = False
        self.strict_history_h1_detach_prior_heads = False
        self.strict_history_h1_prior_head_grad_scale = 0.0
        self.strict_history_h1_use_posterior_mu = True
        self.strict_history_h1_warmup_iters = 0
        self._strict_history_h1_calls = 0
        if self.forecast_cfg is not None:
            self.forecast_loss_weight = float(
                self.forecast_cfg.get('loss_weight', 1.0))
            self.forecast_fg_alpha = float(
                self.forecast_cfg.get('fg_alpha', 5.0))
            self.forecast_use_prev_z = bool(
                self.forecast_cfg.get('use_prev_z', False))
            # Optional multi-step strict-prior rollout supervision (H2/H3).
            # The exact rollout semantics match probe_prior_rollout: pure
            # transition + prior_mu with zero action, NO current-frame
            # feature/alignment/encoder.  Only horizons with a real future
            # target inside the current sequence window are applied by R4Det.
            _rollout_horizons = self.forecast_cfg.get(
                'rollout_horizons', ()) or ()
            if isinstance(_rollout_horizons, int):
                _rollout_horizons = (_rollout_horizons,)
            self.forecast_rollout_horizons = tuple(sorted({
                int(h) for h in _rollout_horizons if int(h) >= 2}))
            self.forecast_rollout_loss_weight = float(
                self.forecast_cfg.get('rollout_loss_weight', 0.0))
            # Exact detection-path H1 strict-history supervision: observed
            # t-1 state -> one zero-action strict transition -> prior_mu/logstd
            # -> prior_occ 4-ch target at current t.  Separate from H2/H3,
            # whose first anchor is t-2.
            self.strict_history_h1_weight = float(
                self.forecast_cfg.get('strict_history_h1_weight', 0.0))
            if self.strict_history_h1_weight < 0.0:
                raise ValueError(
                    'forecast_occ.strict_history_h1_weight must be >= 0')
            # Optional feature-space H1 target: same strict t-1 transition
            # path, but supervise output_proj(mu_p) against the current
            # posterior feature residual (stop-grad teacher), normalized the
            # same way StageB history_consumer consumes it.
            self.strict_history_h1_feature_weight = float(
                self.forecast_cfg.get(
                    'strict_history_h1_feature_weight', 0.0))
            if self.strict_history_h1_feature_weight < 0.0:
                raise ValueError(
                    'forecast_occ.strict_history_h1_feature_weight must be >= 0')
            self.strict_history_h1_checkpoint = bool(
                self.forecast_cfg.get('strict_history_h1_checkpoint', True))
            self.strict_history_h1_detach_output_proj = bool(
                self.forecast_cfg.get(
                    'strict_history_h1_detach_output_proj', False))
            self.strict_history_h1_detach_prior_heads = bool(
                self.forecast_cfg.get(
                    'strict_history_h1_detach_prior_heads', False))
            self.strict_history_h1_prior_head_grad_scale = float(
                self.forecast_cfg.get(
                    'strict_history_h1_prior_head_grad_scale', 0.0))
            if not (0.0 <= self.strict_history_h1_prior_head_grad_scale <= 1.0):
                raise ValueError(
                    'strict_history_h1_prior_head_grad_scale must be in [0, 1]')
            self.strict_history_h1_use_posterior_mu = bool(
                self.forecast_cfg.get(
                    'strict_history_h1_use_posterior_mu', True))
            self.strict_history_h1_warmup_iters = int(
                self.forecast_cfg.get(
                    'strict_history_h1_warmup_iters', 0))
            if self.strict_history_h1_warmup_iters < 0:
                raise ValueError(
                    'forecast_occ.strict_history_h1_warmup_iters must be >= 0')
            _fc_in_ch = self.h_dim + (
                self.latent_dim if self.forecast_use_prev_z else 0)
            _fc_hidden = int(self.forecast_cfg.get('head_hidden_dim', 64))
            self.occ_pred_head = nn.Sequential(
                ConvModule(_fc_in_ch, _fc_hidden, 3, padding=1,
                           norm_cfg=norm_cfg, act_cfg=act_cfg),
                nn.Conv2d(_fc_hidden, 1, 3, padding=1),
            )
            # zero-init the output bias so the initial logit is neutral (0.5)
            nn.init.zeros_(self.occ_pred_head[-1].bias)

        # ---- grounded posterior reconstruction (§333 补遗 6, user ruling) --
        # decode the CURRENT frame's raw-radar BEV statistics from
        # (h_t, z_t): 4 channels = [occupancy logit, Doppler velocity, z
        # height, intensity/RCS]. Gives the posterior a DYNAMICS anchor
        # (velocity) and geometric anchors, so its variance is trained by a
        # task, not only by the KL match. Raw-sensor targets (GT-free, same
        # projection family as the forecast) -- NOT learned features, so the
        # dead copy-recon failure mode does not apply. Occupied cells only
        # ~0.24% -> the continuous channels are masked-L1 on occupied cells.
        self.posterior_occ_cfg = dict(posterior_occ) if posterior_occ else None
        self._post_recon_logits = None
        if self.posterior_occ_cfg is not None:
            self.posterior_occ_loss_weight = float(
                self.posterior_occ_cfg.get('loss_weight', 1.0))
            self.posterior_occ_fg_alpha = float(
                self.posterior_occ_cfg.get('fg_alpha',
                                           self.forecast_fg_alpha
                                           if self.forecast_cfg is not None
                                           else 5.0))
            self.posterior_vel_scale = float(
                self.posterior_occ_cfg.get('vel_scale', 20.0))
            self.posterior_rcs_scale = float(
                self.posterior_occ_cfg.get('rcs_scale', 1.0))
            self.posterior_vel_weight = float(
                self.posterior_occ_cfg.get('vel_weight', 1.0))
            self.posterior_z_weight = float(
                self.posterior_occ_cfg.get('z_weight', 1.0))
            self.posterior_rcs_weight = float(
                self.posterior_occ_cfg.get('rcs_weight', 1.0))
            # Separate occupancy-channel weight; posterior_occ_loss_weight
            # scales the whole 4-channel block.  Default 1.0 preserves all
            # pre-2026-12-18 configs exactly.
            self.posterior_occ_weight = float(
                self.posterior_occ_cfg.get('occ_weight', 1.0))
            # Normalisation denominator for vel/z/rcs masked L1:
            #   'occupied' (legacy): divide by mask.sum() -> mean per
            #       occupied cell; sparse masks (~0.9% of BEV) amplify the
            #       per-cell gradient ~1/occ_frac (~109x) vs a global mean.
            #   'global': divide by total BEV elements -> gradient density
            #       matches global BCE; recalibrate channel weights.
            self.posterior_masked_l1_norm = str(
                self.posterior_occ_cfg.get('masked_l1_norm',
                                           'occupied')).lower()
            if self.posterior_masked_l1_norm not in (
                    'occupied', 'global'):
                raise ValueError(
                    'posterior_occ.masked_l1_norm must be '
                    "'occupied' or 'global', got "
                    f'{self.posterior_masked_l1_norm!r}')
            _po_hidden = int(self.posterior_occ_cfg.get('head_hidden_dim', 64))
            self.posterior_occ_head = nn.Sequential(
                ConvModule(self.h_dim + self.latent_dim, _po_hidden, 3,
                           padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                nn.Conv2d(_po_hidden, 4, 3, padding=1),
            )
            nn.init.zeros_(self.posterior_occ_head[-1].bias)

        # ---- grounded prior reconstruction --------------------------------
        # Strictly history-conditioned auxiliary target for the prior
        # (h_t, mu_p), NEVER the posterior/encoder or current-frame feature.
        # Only allowed when alignment is leak-free for the state path
        # (state_only or identity); otherwise the prior would inherit current
        # observation dependency through the aligned state.
        self.prior_occ_cfg = dict(prior_occ) if prior_occ else None
        self.prior_occ_use_logstd = False
        self.prior_occ_use_prior_sample = False
        self.prior_occ_separate_cont = False
        self.prior_occ_checkpoint = False
        self.prior_std_calib_weight = 0.0
        self.prior_logstd_calib_weight = 0.0
        self.prior_logstd_calib_target = 0.05
        self.prior_logstd_calib_beta = 10.0
        self.prior_mu_align_weight = 0.0
        self._last_prior_mu_align_loss = None
        self._prior_recon_logits = None
        self._prior_recon_logstd = None
        self._prior_recon_logstd_calib = None
        self._posterior_recon_logstd = None
        self._hist_frame_prior = None
        if self.prior_occ_cfg is not None:
            self.prior_occ_use_logstd = bool(
                self.prior_occ_cfg.get('use_logstd', False))
            self.prior_occ_use_prior_sample = bool(
                self.prior_occ_cfg.get('use_prior_sample', False))
            self.prior_occ_separate_cont = bool(
                self.prior_occ_cfg.get('separate_continuous_head', False))
            self.prior_occ_checkpoint = bool(
                self.prior_occ_cfg.get('checkpoint', False))
            self.prior_std_calib_weight = float(
                self.prior_occ_cfg.get('prior_std_weight', 0.0))
            self.prior_logstd_calib_weight = float(
                self.prior_occ_cfg.get(
                    'prior_logstd_calib_weight', 0.0))
            self.prior_logstd_calib_target = float(
                self.prior_occ_cfg.get(
                    'prior_logstd_calib_target', 0.05))
            self.prior_logstd_calib_beta = float(
                self.prior_occ_cfg.get(
                    'prior_logstd_calib_beta', 10.0))
            self.prior_mu_align_weight = float(
                self.prior_occ_cfg.get('prior_mu_align_weight', 0.0))
            if self.prior_mu_align_weight < 0.0:
                raise ValueError(
                    'prior_occ.prior_mu_align_weight must be >= 0')
            if not (self.align_offset_mode == 'state_only'
                    or self.align_mode == 'identity'):
                raise ValueError(
                    'prior_occ requires leak-free history alignment '
                    "(align_offset_mode='state_only' or align_mode='identity'), "
                    f'got align_offset_mode={self.align_offset_mode!r}, '
                    f'align_mode={self.align_mode!r}')
            self.prior_occ_loss_weight = float(
                self.prior_occ_cfg.get('loss_weight', 1.0))
            self.prior_occ_fg_alpha = float(
                self.prior_occ_cfg.get('fg_alpha',
                                       self.posterior_occ_fg_alpha
                                       if self.posterior_occ_cfg is not None
                                       else 5.0))
            self.prior_vel_scale = float(
                self.prior_occ_cfg.get(
                    'vel_scale',
                    getattr(self, 'posterior_vel_scale', 20.0)))
            self.prior_rcs_scale = float(
                self.prior_occ_cfg.get(
                    'rcs_scale',
                    getattr(self, 'posterior_rcs_scale', 1.0)))
            self.prior_vel_weight = float(
                self.prior_occ_cfg.get('vel_weight', 1.0))
            self.prior_z_weight = float(
                self.prior_occ_cfg.get('z_weight', 1.0))
            self.prior_rcs_weight = float(
                self.prior_occ_cfg.get('rcs_weight', 1.0))
            self.prior_occ_weight = float(
                self.prior_occ_cfg.get('occ_weight', 1.0))
            self.prior_masked_l1_norm = str(
                self.prior_occ_cfg.get('masked_l1_norm',
                                       'global')).lower()
            if self.prior_masked_l1_norm not in ('occupied', 'global'):
                raise ValueError(
                    'prior_occ.masked_l1_norm must be '
                    "'occupied' or 'global', got "
                    f'{self.prior_masked_l1_norm!r}')
            _pr_hidden = int(self.prior_occ_cfg.get('head_hidden_dim', 64))
            _pr_in_ch = self.h_dim + self.latent_dim
            if self.prior_occ_use_logstd:
                _pr_in_ch += self.latent_dim
            self.prior_occ_head = nn.Sequential(
                ConvModule(_pr_in_ch, _pr_hidden, 3,
                           padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                nn.Conv2d(_pr_hidden, 4, 3, padding=1),
            )
            nn.init.zeros_(self.prior_occ_head[-1].bias)
            if self.prior_occ_separate_cont:
                self.prior_occ_cont_head = nn.Sequential(
                    ConvModule(self.h_dim + self.latent_dim, _pr_hidden, 3,
                               padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg),
                    nn.Conv2d(_pr_hidden, 3, 3, padding=1),
                )
                nn.init.zeros_(self.prior_occ_cont_head[-1].bias)

        k2 = align_kernel_size * align_kernel_size
        align_offset_channels = 3 * align_deform_groups * k2

        # Alignment for h_state: feat + h_state → offsets + mask → warp h_state
        self.align_h_offset_mask = nn.Conv2d(
            in_channels + self.h_dim,
            align_offset_channels,
            kernel_size=align_kernel_size,
            padding=align_kernel_size // 2,
        )
        self.align_h_deform_conv = ModulatedDeformConv2d(
            in_channels=self.h_dim,
            out_channels=self.h_dim,
            kernel_size=align_kernel_size,
            padding=align_kernel_size // 2,
            deform_groups=align_deform_groups,
            bias=False,
        )

        # Alignment for z_state
        if align_z_state:
            self.align_z_offset_mask = nn.Conv2d(
                in_channels + latent_dim,
                align_offset_channels,
                kernel_size=align_kernel_size,
                padding=align_kernel_size // 2,
            )
            self.align_z_deform_conv = ModulatedDeformConv2d(
                in_channels=latent_dim,
                out_channels=latent_dim,
                kernel_size=align_kernel_size,
                padding=align_kernel_size // 2,
                deform_groups=align_deform_groups,
                bias=False,
            )

        # Re-init: parent init_weights() already ran, overlay alignment zero-init
        self._init_alignment_weights()

        # ---- strict history-only / prior consumer ------------------------
        # Opt-in readout branch: h_prev/z_prev (before current-frame
        # alignment/posterior) -> transition -> prior_mu -> output_proj.
        # It deliberately takes no current-frame feature content and uses
        # own per-channel spatial-RMS normalization + a zero-init 1x1 gate.
        if self.history_consumer_enabled:
            cfg = self.history_consumer_cfg
            self.history_norm_mode = str(
                cfg.get('norm', 'channel_rms')).lower()
            if self.history_norm_mode not in (
                    'channel_rms', 'cell_rms', 'none'):
                raise ValueError(
                    'history_consumer.norm must be "channel_rms", '
                    f'"cell_rms" or "none", got {self.history_norm_mode!r}')
            self.history_norm_eps = float(cfg.get('norm_eps', 1e-6))
            self.history_gate_activation = str(
                cfg.get('gate_activation', 'tanh')).lower()
            if self.history_gate_activation not in ('tanh', 'linear'):
                raise ValueError(
                    'history_consumer.gate_activation must be "tanh" or '
                    f'"linear", got {self.history_gate_activation!r}')
            self.history_gate_scale = float(cfg.get('gate_scale', 1.0))
            self.history_consumer_checkpoint = bool(
                cfg.get('checkpoint', True))
            self.history_reliability_mode = str(
                cfg.get('reliability_mode', 'none')).lower()
            if self.history_reliability_mode not in (
                    'none', 'prior_logstd'):
                raise ValueError(
                    'history_consumer.reliability_mode must be "none" or '
                    '"prior_logstd", got '
                    f'{self.history_reliability_mode!r}')
            (self.history_reliability_center_logstd,
             self.history_reliability_temperature,
             self.history_reliability_target_mean) = (
                 self._parse_reliability_range_cfg(
                     cfg, 'history_consumer'))
            self.history_gate = nn.Conv2d(
                self.channels, self.channels, 1, bias=True)
            nn.init.zeros_(self.history_gate.weight)
            nn.init.zeros_(self.history_gate.bias)

        # ---- aligned-prior consumer (architecture comparison A1/A2) -------
        # Reuses the normal forward's motion-aligned prior distribution
        # (mu_p/logstd_p) instead of recomputing a strict raw prior.  The
        # readout is a separate conv (initialised from output_proj to avoid
        # a dead zero-input gate), followed by a reliability-aware zero-init
        # gate for A1 (BEV residual) or a raw evidence map for A2 (SGCB
        # readout head).  Current-frame posterior/feat path is unchanged.
        if self.aligned_prior_consumer_enabled:
            if self.aligned_prior_consumer_mode not in (
                    'bev_residual', 'sgcb_readout'):
                raise ValueError(
                    'aligned_prior_consumer.mode must be bev_residual or '
                    f'sgcb_readout, got {self.aligned_prior_consumer_mode!r}')
            cfg = self.aligned_prior_consumer_cfg
            self.aligned_prior_norm_mode = str(
                cfg.get('norm', 'channel_rms')).lower()
            if self.aligned_prior_norm_mode not in ('channel_rms', 'none'):
                raise ValueError(
                    'aligned_prior_consumer.norm must be channel_rms or none')
            self.aligned_prior_norm_eps = float(cfg.get('norm_eps', 1e-6))
            self.aligned_prior_gate_activation = str(
                cfg.get('gate_activation', 'tanh')).lower()
            if self.aligned_prior_gate_activation not in ('tanh', 'linear'):
                raise ValueError(
                    'aligned_prior_consumer.gate_activation must be tanh '
                    'or linear')
            self.aligned_prior_gate_scale = float(
                cfg.get('gate_scale', 1.0))
            (self.aligned_prior_reliability_center_logstd,
             self.aligned_prior_reliability_temperature,
             self.aligned_prior_reliability_target_mean) = (
                 self._parse_reliability_range_cfg(
                     cfg, 'aligned_prior_consumer'))
            self.aligned_prior_readout = nn.Conv2d(
                self.latent_dim, self.channels, 3, padding=1)
            self.aligned_prior_gate = _ReliabilityGate(self.channels, self.channels)
            # Copy output_proj only after checkpoint loading (lazy first
            # forward), so ep3's loaded weights seed the readout identically
            # across architecture arms; resumed checkpoints keep their own
            # trained readout weights.
            self._aligned_prior_readout_ready = False
            self._aligned_prior_readout_loaded = False

        if self.future_write_cfg is not None:
            cfg = self.future_write_cfg
            self.future_write_head_hidden = int(cfg.get('head_hidden_dim', 128))
            self.future_write_loss_weight = float(cfg.get('loss_weight', 0.1))
            self.future_write_context_radius = int(cfg.get('context_radius', 1))
            # v2a (neg denoise) switch; the v2c displacement regression is
            # REMOVED in n3-v3 (prereg docs/n3v3_prereg_20261204.md section 2
            # item 3: delete direction/residual regression code paths).
            self.future_write_neg_filter = bool(cfg.get('neg_filter', False))
            self.future_write_boundary_margin = float(
                cfg.get('boundary_margin', 3.0))
            # fwv1-h2 (docs/fw_h2_prereg_20261206.md section 2): edge layout
            # 'same_target' builds E1 = t-1->t and E2 = t-2->t (both target
            # frame t) with weights w1:w2 = e1_weight:e2_weight = 2:1; the
            # default 'consecutive' keeps the n3v3 old/recent layout.  E2 is
            # the only edge with per-class negative balancing.
            self.future_write_edge_layout = str(
                cfg.get('edge_layout', 'consecutive'))
            if self.future_write_edge_layout not in (
                    'consecutive', 'same_target'):
                raise ValueError(
                    'future_write edge_layout must be "consecutive" or '
                    f'"same_target", got {self.future_write_edge_layout!r}')
            self.future_write_e1_weight = float(cfg.get('e1_weight', 2.0))
            self.future_write_e2_weight = float(cfg.get('e2_weight', 1.0))
            if self.future_write_edge_layout == 'same_target' and (
                    self.future_write_e1_weight <= 0
                    or self.future_write_e2_weight <= 0):
                raise ValueError(
                    'future_write same_target edge weights must be positive')
            self.future_write_e2_neg_class_balance = bool(
                cfg.get('e2_neg_class_balance', False))
            # fw v2 component B (docs/fw_v2_design_20261210.md section 3):
            # class-gradient guard -- per-class no-harm cap on the measured
            # gradient shares of the write loss w.r.t. the shared write-graph
            # parameters.  When enabled it REPLACES loss-level
            # neg_class_balance (loss.share != gradient damage, section 296
            # #6; the section-1.4b amplification mechanism).  Measurement =
            # detached mini-pass through _future_state_path every
            # measure_every write iterations (no checkpoint wall, no
            # p.grad pollution, BN clone-swap protected).
            from me_rssm.fw_guard import ClassGradientGuard
            guard_cfg = cfg.get('class_grad_guard', None)
            self.fw_class_grad_guard = None
            if guard_cfg is not None and \
                    bool(guard_cfg.get('enabled', False)):
                band = guard_cfg.get('det_band', None)
                self.fw_class_grad_guard = ClassGradientGuard(
                    num_classes=int(guard_cfg.get('num_classes', 4)),
                    mode=str(guard_cfg.get('mode', 'share_cap')),
                    share_max=float(guard_cfg.get('share_max', 0.4)),
                    amp_kappa=float(guard_cfg.get('amp_kappa', 2.0)),
                    tau=float(guard_cfg.get('tau', 0.1)),
                    det_band=((float(band[0]), float(band[1])) if band
                              else (1.0 / 17.0, 1.0 / 13.0)),
                    w_min=float(guard_cfg.get('w_min', 0.05)),
                    ema_gamma=float(guard_cfg.get('ema_gamma', 0.9)),
                    measure_every=int(guard_cfg.get('measure_every', 1500)),
                    warmup_iters=int(guard_cfg.get('warmup_iters', 500)))
            # fw v2 component A: E2 weight ramp scale, written each epoch by
            # FWE2CurriculumHook (mmdet3d/core/hook/fw_curriculum_hook.py);
            # 1.0 = the static config weight (no curriculum).
            self.fw_e2_weight_scale = 1.0
            # fw v2 component D2 (probe GO #12): miss-weighted existence
            # rows -- positive rows tilted toward the det head's own hard
            # pool (docs/fw_v2_design_20261210.md section 3).  The
            # difficulty head (the detector's pts_bbox_head) is injected
            # by R4Det after build; until then D2 stays dormant (uniform
            # weights), so fusion-only unit smoke never needs it.
            from me_rssm.fw_miss_weight import MissWeight
            mw_cfg = cfg.get('miss_weight', None)
            self.fw_miss_weight = None
            self.fw_difficulty_head = None
            if mw_cfg is not None and bool(mw_cfg.get('enabled', False)):
                self.fw_miss_weight = MissWeight(
                    enabled=True,
                    tilt=float(mw_cfg.get('tilt', 0.5)),
                    w_lo=float(mw_cfg.get('w_lo', 0.5)),
                    w_hi=float(mw_cfg.get('w_hi', 2.0)),
                    num_classes=int(mw_cfg.get('num_classes', 4)))
            # guard measurement inputs (detached snapshots of the most
            # recent write call; see _fw_guard_measure)
            self._fw_last = None
            if self.future_write_head_hidden <= 0 or self.future_write_loss_weight < 0:
                raise ValueError('future_write hidden dim/loss weight are invalid')
            with torch.random.fork_rng(devices=[]):
                self.future_write_head = FutureWriteHead(
                    self.h_dim + self.latent_dim,
                    hidden_dim=self.future_write_head_hidden)
        # n3-v3 bilateral accumulation: one (loss, weight, available, name,
        # stats) record per history edge; combined by
        # pop_pending_future_write() at the current frame.
        self.pending_future_write_edges = []

    def _init_alignment_weights(self):
        """Initialize alignment as an identity warp at the start of training.

        Zero offsets keep every sampling point at its input pixel.  The mask
        bias is deliberately *unsaturated*: at zero it produces sigmoid(0)=.5,
        and the centre deformable-convolution tap is initialized to 2 so the
        product is still the identity.  A large positive bias would make the
        modulation branch exactly one at initialization but would also zero
        its gradient.  Zero-padded border pixels are the only positions that
        cannot be exactly preserved by this convolution.
        """
        for prefix in ['align_h_', 'align_z_']:
            if not self.align_z_state and prefix == 'align_z_':
                continue
            offset_mask = getattr(self, f'{prefix}offset_mask', None)
            deform_conv = getattr(self, f'{prefix}deform_conv', None)
            if offset_mask is not None:
                nn.init.constant_(offset_mask.weight, 0)
                nn.init.constant_(offset_mask.bias, 0)
            if deform_conv is not None:
                nn.init.constant_(deform_conv.weight, 0)
                centre = self.align_kernel_size // 2
                for channel in range(min(
                        deform_conv.in_channels,
                        deform_conv.out_channels)):
                    deform_conv.weight.data[channel, channel, centre, centre] = 2.0

    def init_weights(self):
        """Override: parent init + zero-init for alignment layers."""
        super().init_weights()
        self._init_alignment_weights()
        if self.future_write_head is not None:
            self.future_write_head.reset_parameters()
        if getattr(self, 'history_gate', None) is not None:
            nn.init.zeros_(self.history_gate.weight)
            nn.init.zeros_(self.history_gate.bias)
        if getattr(self, 'aligned_prior_gate', None) is not None:
            self.aligned_prior_gate.reset_parameters()
        if getattr(self, 'aligned_prior_readout', None) is not None:
            self._aligned_prior_readout_ready = False
            self._aligned_prior_readout_loaded = False

    def reset_state(self):
        super().reset_state()
        self.pending_future_write_loss = None
        self.pending_future_write_stats = None
        self.pending_future_write_edges = []
        self._last_history_consumer_stats = None
        self._last_aligned_prior_mu = None
        self._last_aligned_prior_logstd = None
        self._last_aligned_post_mu = None
        self._last_aligned_post_logstd = None
        self._last_aligned_prior_stats = None
        self._last_prior_mu_align_loss = None

    def strict_history_residual(self, h_prev, z_prev, ref_feat):
        """Strict history-only/prior readout for the detection head.

        Uses only the pre-current h/z state (identity transition, no
        current-feat alignment, no encoder, no posterior).  Returns a
        normalized residual to add to the current fused BEV feature, or None
        when the history state is unavailable.  The zero-init gate keeps the
        first forward bit-identical to the pre-consumer model; its parameter
        gradient is non-zero, so the branch opens after the first optimizer
        step.

        checkpoint=True (default) runs the branch through
        _HistoryResidualCheckpoint: forward keeps only the residual output and
        backward recomputes the branch for parameter/state gradients, like
        the bptt2/fwbptt2 wheel.
        """
        if not self.history_consumer_enabled:
            return None
        if h_prev is None or z_prev is None:
            return None
        B, C, H, W = ref_feat.shape
        if (tuple(h_prev.shape) != (B, self.h_dim, H, W)
                or tuple(z_prev.shape) != (B, self.latent_dim, H, W)):
            return None
        h_prev = h_prev.to(device=ref_feat.device, dtype=ref_feat.dtype)
        z_prev = z_prev.to(device=ref_feat.device, dtype=ref_feat.dtype)
        if self.history_consumer_checkpoint:
            dummy = h_prev.new_zeros((), requires_grad=True)
            return _HistoryResidualCheckpoint.apply(
                self, h_prev, z_prev, dummy)
        return self._strict_history_residual_impl(h_prev, z_prev)

    def _strict_history_residual_impl(self, h_prev, z_prev):
        """Pure strict history/prior readout (direct or checkpoint recompute)."""
        B, _, H, W = h_prev.shape
        if self.use_action:
            vel = torch.zeros(
                B, self.action_dim, device=h_prev.device,
                dtype=h_prev.dtype)
            vel_map = vel[:, :, None, None].expand(B, self.action_dim, H, W)
            x = torch.cat([z_prev, vel_map], dim=1)
        else:
            x = z_prev
        h_next = self.transition(x, h_prev)
        mu_p = self.prior_mu(h_next)
        s_raw = self.output_proj(mu_p)
        if self.history_norm_mode == 'channel_rms':
            rms = s_raw.pow(2).mean(dim=(2, 3), keepdim=True).sqrt()
            s_norm = s_raw / rms.clamp_min(self.history_norm_eps)
        elif self.history_norm_mode == 'cell_rms':
            # Normalize across feature channels at each BEV cell.  Channel-
            # RMS only fixes the global direction scale and still leaves
            # per-cell norm outliers that make gate*evidence residual RMS
            # depend on a few hot cells (v9 probe residual/ref ~.18 with
            # gate active only ~3%).  Cell-RMS bounds each cell's evidence
            # while preserving its channel direction.
            rms = s_raw.pow(2).mean(dim=1, keepdim=True).sqrt()
            s_norm = s_raw / rms.clamp_min(self.history_norm_eps)
        else:
            s_norm = s_raw
        channel_reliability = None
        if self.history_reliability_mode == 'prior_logstd':
            if (not hasattr(self, 'prior_logstd')
                    or self.prior_logstd is None):
                raise RuntimeError(
                    'history_consumer.reliability_mode=prior_logstd '
                    'requires prior_logstd head')
            logstd_p = self.prior_logstd(h_next)
            channel_reliability = self._prior_logstd_reliability(
                self._constrained_logstd(logstd_p),
                center_logstd=self.history_reliability_center_logstd,
                temperature=self.history_reliability_temperature,
                target_mean=self.history_reliability_target_mean)
            if channel_reliability.shape[1] != s_norm.shape[1]:
                channel_reliability = channel_reliability.mean(
                    dim=1, keepdim=True).expand(
                    -1, s_norm.shape[1], -1, -1)
            s_evidence = s_norm * channel_reliability
        else:
            s_evidence = s_norm
        # Keep the gate input on history-only normalized evidence; reliability
        # modulates the residual only, avoiding double attenuation of gate
        # activation after prior_logstd reliability is enabled.
        gate_logits = self.history_gate(s_norm) * self.history_gate_scale
        if self.history_gate_activation == 'tanh':
            gate = torch.tanh(gate_logits)
        else:
            gate = gate_logits
        residual = gate * s_evidence
        if self.training:
            with torch.no_grad():
                _gate_abs = gate.detach().float().abs()
                _hist_stats = {
                    's_raw_norm': s_raw.detach().float().pow(2).sum().sqrt(),
                    's_norm_norm': s_norm.detach().float().pow(2).sum().sqrt(),
                    's_evidence_norm': (
                        s_evidence.detach().float().pow(2).sum().sqrt()),
                    'gate_abs_mean': _gate_abs.mean(),
                    'gate_abs_max': _gate_abs.max(),
                    'gate_saturated_ratio': (_gate_abs > 0.9).float().mean(),
                    'gate_active_ratio': (_gate_abs > 0.1).float().mean(),
                    'residual_norm': (
                        residual.detach().float().pow(2).sum().sqrt()),
                }
                if channel_reliability is not None:
                    _rel = channel_reliability.detach().float()
                    _hist_stats.update({
                        'reliability_mean': _rel.mean(),
                        'reliability_min': _rel.min(),
                        'reliability_max': _rel.max(),
                    })
                self._last_history_consumer_stats = _hist_stats
        else:
            self._last_history_consumer_stats = None
        return residual

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if (prefix + 'aligned_prior_readout.weight') in state_dict:
            self._aligned_prior_readout_loaded = True
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def _ensure_aligned_prior_readout(self):
        if self.aligned_prior_readout is None:
            return
        if (self._aligned_prior_readout_loaded or
                self._aligned_prior_readout_ready):
            return
        with torch.no_grad():
            if (self.aligned_prior_readout.weight.shape ==
                    self.output_proj.weight.shape):
                self.aligned_prior_readout.weight.copy_(
                    self.output_proj.weight)
                if (self.aligned_prior_readout.bias is not None and
                        self.output_proj.bias is not None):
                    self.aligned_prior_readout.bias.copy_(
                        self.output_proj.bias)
            elif (self.output_proj.weight.ndim == 4 and
                  self.aligned_prior_readout.weight.ndim == 4 and
                  self.output_proj.weight.shape[:2] ==
                  self.aligned_prior_readout.weight.shape[:2]):
                # 3x3 output_proj -> 1x1 readout: use its center tap.
                _kh, _kw = self.output_proj.weight.shape[2:]
                _center = self.output_proj.weight[
                    ..., _kh // 2, _kw // 2]
                if _center.shape == self.aligned_prior_readout.weight.shape[:2]:
                    self.aligned_prior_readout.weight.copy_(
                        _center.unsqueeze(-1).unsqueeze(-1))
                    if (self.aligned_prior_readout.bias is not None and
                            self.output_proj.bias is not None):
                        self.aligned_prior_readout.bias.copy_(
                            self.output_proj.bias)
        self._aligned_prior_readout_ready = True

    def _aligned_prior_bev_residual_impl(self, mu_p, logstd_p, mu_q):
        self._ensure_aligned_prior_readout()
        s_raw = self.aligned_prior_readout(mu_p)
        if self.aligned_prior_norm_mode == 'channel_rms':
            rms = s_raw.pow(2).mean(dim=(2, 3), keepdim=True).sqrt()
            s_norm = s_raw / rms.clamp_min(self.aligned_prior_norm_eps)
        else:
            s_norm = s_raw
        if logstd_p is not None:
            constrained_logstd = self._constrained_logstd(logstd_p)
            reliability = self._prior_logstd_reliability(
                constrained_logstd,
                center_logstd=(
                    self.aligned_prior_reliability_center_logstd),
                temperature=self.aligned_prior_reliability_temperature,
                reduce_channels=True,
                target_mean=self.aligned_prior_reliability_target_mean)
        else:
            reliability = s_norm.new_ones(
                (s_norm.shape[0], 1, s_norm.shape[2], s_norm.shape[3]))
        if (self.aligned_prior_consistency_mode == 'mu_q'
                and mu_q is not None):
            diff = (mu_q - mu_p).pow(2).mean(dim=1, keepdim=True).sqrt()
            consistency = torch.exp(-diff)
        else:
            consistency = s_norm.new_ones(
                (s_norm.shape[0], 1, s_norm.shape[2], s_norm.shape[3]))
        gate_logits = self.aligned_prior_gate(
            s_norm, reliability, consistency) * self.aligned_prior_gate_scale
        if self.aligned_prior_gate_activation == 'tanh':
            gate = torch.tanh(gate_logits)
        else:
            gate = gate_logits
        residual = gate * s_norm
        if self.training:
            with torch.no_grad():
                _gate_abs = gate.detach().float().abs()
                self._last_aligned_prior_stats = {
                    's_raw_norm': s_raw.detach().float().pow(2).sum().sqrt(),
                    's_norm_norm': s_norm.detach().float().pow(2).sum().sqrt(),
                    'reliability_mean': reliability.detach().float().mean(),
                    'reliability_std': reliability.detach().float().std(),
                    'reliability_max': reliability.detach().float().max(),
                    'consistency_mean': consistency.detach().float().mean(),
                    'gate_abs_mean': _gate_abs.mean(),
                    'gate_abs_max': _gate_abs.max(),
                    'gate_saturated_ratio': (_gate_abs > 0.9).float().mean(),
                    'gate_active_ratio': (_gate_abs > 0.1).float().mean(),
                    'residual_norm': (
                        residual.detach().float().pow(2).sum().sqrt()),
                }
        return residual

    def _aligned_prior_sgcb_evidence_impl(self, mu_p, logstd_p, mu_q):
        self._ensure_aligned_prior_readout()
        s_raw = self.aligned_prior_readout(mu_p)
        if self.aligned_prior_norm_mode == 'channel_rms':
            rms = s_raw.pow(2).mean(dim=(2, 3), keepdim=True).sqrt()
            s_norm = s_raw / rms.clamp_min(self.aligned_prior_norm_eps)
        else:
            s_norm = s_raw
        if logstd_p is not None:
            constrained_logstd = self._constrained_logstd(logstd_p)
            # Per-channel confidence keeps the uncertainty signal in every
            # channel instead of collapsing it to a 256-channel mean, which
            # made prior_logstd detection gradients ~1e-6.
            channel_reliability = self._prior_logstd_reliability(
                constrained_logstd,
                center_logstd=(
                    self.aligned_prior_reliability_center_logstd),
                temperature=self.aligned_prior_reliability_temperature,
                target_mean=self.aligned_prior_reliability_target_mean)
            if channel_reliability.shape[1] != s_norm.shape[1]:
                # latent_dim and out_channels can differ in small/legacy
                # test configs; broadcast the mean confidence per cell.
                channel_reliability = channel_reliability.mean(
                    dim=1, keepdim=True)
            reliability = self._prior_logstd_reliability(
                constrained_logstd,
                center_logstd=(
                    self.aligned_prior_reliability_center_logstd),
                temperature=self.aligned_prior_reliability_temperature,
                reduce_channels=True,
                target_mean=self.aligned_prior_reliability_target_mean)
            s_evidence = s_norm * channel_reliability
        else:
            channel_reliability = s_norm.new_ones_like(s_norm)
            reliability = s_norm.new_ones(
                (s_norm.shape[0], 1, s_norm.shape[2], s_norm.shape[3]))
            s_evidence = s_norm
        if (self.aligned_prior_consistency_mode == 'mu_q'
                and mu_q is not None):
            diff = (mu_q - mu_p).pow(2).mean(dim=1, keepdim=True).sqrt()
            consistency = torch.exp(-diff)
        else:
            consistency = s_norm.new_ones(
                (s_norm.shape[0], 1, s_norm.shape[2], s_norm.shape[3]))
        # sgcb_readout uses reliability-weighted raw evidence. The previous
        # unconstrained _ReliabilityGate tanh multiplier saturated during
        # training (77-85% by epoch 2-3), suppressing aligned-prior evidence.
        # Bypass the gate here; keep _ReliabilityGate for bev_residual only.
        s_gated = s_evidence
        gate_in = torch.cat([s_gated, reliability, consistency], dim=1)
        if self.training:
            with torch.no_grad():
                self._last_aligned_prior_stats = {
                    's_raw_norm': s_raw.detach().float().pow(2).sum().sqrt(),
                    's_norm_norm': s_norm.detach().float().pow(2).sum().sqrt(),
                    's_raw_rms': (
                        s_raw.detach().float().pow(2).mean().sqrt()),
                    's_norm_rms': (
                        s_norm.detach().float().pow(2).mean().sqrt()),
                    'reliability_mean': reliability.detach().float().mean(),
                    'reliability_min': reliability.detach().float().min(),
                    'reliability_std': reliability.detach().float().std(),
                    'reliability_max': reliability.detach().float().max(),
                    'consistency_mean': consistency.detach().float().mean(),
                    'consistency_min': consistency.detach().float().min(),
                    'gate_abs_mean': s_raw.detach().new_zeros(()),
                    'gate_saturated_ratio': s_raw.detach().new_zeros(()),
                    'gate_active_ratio': s_raw.detach().new_zeros(()),
                }
        return gate_in

    def aligned_prior_output(self):
        """Reliability-aware readout of the normal forward's aligned prior.

        Returns:
          * bev_residual: residual map (B, C, H, W) to add to current BEV
            feature (A1);
          * sgcb_readout: evidence map (B, C+2, H, W) for the SGCB/box-head
            prior readout (A2): [channel-RMS prior readout, reliability,
            posterior-prior consistency].
        Returns None when no current-frame prior is available.
        """
        if not self.aligned_prior_consumer_enabled:
            return None
        if self._last_aligned_prior_mu is None:
            return None
        mu_p = self._last_aligned_prior_mu
        logstd_p = self._last_aligned_prior_logstd
        mu_q = self._last_aligned_post_mu
        if self.aligned_prior_consumer_mode == 'sgcb_readout':
            use_ckpt = bool((self.aligned_prior_consumer_cfg or {}).get(
                'checkpoint', False))
            if use_ckpt and logstd_p is not None and mu_q is not None:
                import torch.utils.checkpoint as cp
                return cp.checkpoint(
                    self._aligned_prior_sgcb_evidence_impl,
                    mu_p, logstd_p, mu_q, use_reentrant=False)
            return self._aligned_prior_sgcb_evidence_impl(
                mu_p, logstd_p, mu_q)
        use_ckpt = bool((self.aligned_prior_consumer_cfg or {}).get(
            'checkpoint', False))
        if use_ckpt and logstd_p is not None and mu_q is not None:
            import torch.utils.checkpoint as cp
            return cp.checkpoint(
                self._aligned_prior_bev_residual_impl,
                mu_p, logstd_p, mu_q, use_reentrant=False)
        return self._aligned_prior_bev_residual_impl(mu_p, logstd_p, mu_q)

    def _deform_align(self, state, feat, offset_mask_conv, deform_conv):
        """Align a state tensor to the current frame via deformable convolution.

        Args:
            state: (B, C, H, W) historical state to warp.
            feat: (B, in_channels, H, W) current BEV feature (reference).
            offset_mask_conv: Conv2d to predict offsets and mask.
            deform_conv: ModulatedDeformConv2d to apply the warp.

        Returns:
            aligned: (B, C, H, W) warped state.
        """
        if self.align_mode == 'identity':
            return state
        if self.align_offset_mode == 'state_only':
            align_feat = torch.zeros_like(feat)
        else:
            align_feat = feat
        concat = torch.cat([align_feat, state], dim=1)
        offset_and_mask = offset_mask_conv(concat)
        k2 = self.align_kernel_size * self.align_kernel_size
        o1 = 2 * self.align_deform_groups * k2
        offset = offset_and_mask[:, :o1, :, :]
        mask = offset_and_mask[:, o1:, :, :].sigmoid()
        return deform_conv(state, offset, mask)

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True,
                future_write_target=None, forecast_target=None,
                frame_targets=None, sample_valid=None, need_output=True):
        """Process ONE frame through the motion-aligned RSSM.

        Same interface as BEVRSSMTemporalFusion.forward().
        The only difference: h_{t-1} and z_{t-1} are deformably aligned
        to the current feat before the ConvGRU transition.

        frame_targets / forecast_target: raw-radar BEV targets for THIS
        frame -- only consumed by the checkpointed bptt2 history path
        (detach_state=False, forecast_cfg on) to attach the per-frame
        forecast + posterior-recon losses (§333 DreamerV1 alignment +
        补遗 6). frame_targets is the full (occ, vel, z, rcs, mask) tuple;
        forecast_target is the occupancy-only legacy form (configs without
        posterior recon). Ignored everywhere else.

        Returns:
            output, reconstruction, kl, h_t, z_t, stats
        """
        if future_write_target is not None:
            return self._forward_future_write(
                feat, velocity, use_posterior, deterministic,
                detach_state, future_write_target)
        B, C, H, W = feat.shape
        # drop the previous step's graph-carrying stash BEFORE anything else
        # (the checkpoint history path returns early -- without this clear a
        # stale posterior-recon graph would be held across the whole window)
        self._post_recon_logits = None
        self._prior_recon_logits = None
        self._prior_recon_logstd = None
        self._prior_recon_logstd_calib = None
        self._posterior_recon_logstd = None
        self._hist_frame_prior = None
        self._last_aligned_prior_mu = None
        self._last_aligned_prior_logstd = None
        self._last_aligned_post_mu = None
        self._last_aligned_post_logstd = None
        self._last_aligned_prior_stats = None
        self._last_prior_mu_align_loss = None
        # Training-only auxiliary heads/losses are dead in deterministic
        # inference. Keep them only when training, or when a non-deterministic
        # caller would consume prior sampling RNG (preserving RNG stream).
        _aux_enabled = bool(
            self.training
            or (not deterministic
                and self.prior_occ_cfg is not None
                and getattr(self, 'prior_occ_use_prior_sample', False)))

        # ---- velocity (skipped when use_action is False) ---------------
        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(B, self.action_dim, H, W)
        else:
            velocity_map = None

        # ---- state init -------------------------------------------------
        _fresh_state = self.h_state is None
        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.h_dim, H, W)
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = torch.zeros(
                B, self.h_dim, H, W, device=feat.device, dtype=feat.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W, device=feat.device, dtype=feat.dtype)

        # ---- option-b grounded forecast (predict CURRENT frame from h_{t-1})
        # Read h_state BEFORE the alignment/transition below touch it: the
        # deformable alignment warps h_{t-1} using the current feat, so
        # predicting from the post-alignment h_t would leak the current frame
        # and re-create the dead copy-recon. From the raw previous state the
        # prediction gap is clean. Frame 0 (fresh, zero state) has no history
        # to predict from -> skip (None).
        self._pred_occ = None
        if (_aux_enabled and self.forecast_cfg is not None
                and not _fresh_state and detach_state):
            self._pred_occ = self.occ_pred_head(
                self._forecast_input(self.h_state, self.z_state))

        # ---- option-b fw-off bptt2 history frame: checkpoint the state segment
        # Mirror the fw write-target branch's memory discipline (this file,
        # _forward_future_write_impl ~1257): backbone feat detached, the RSSM
        # state segment (align->transition->encoder->posterior->z) recomputed in
        # backward via _FutureStateCheckpoint -- the fwbptt2 wheel that ran bptt2
        # at bs2 (the un-checkpointed 3-frame window OOMs, 2026-12-11 smoke).
        # detach_state=False marks a bptt2 folded-history frame; its state chain
        # stays LIVE so the current-frame forecast gradient traverses the rollout
        # and trains transition/prior dynamics (the GRU's no_grad history cannot).
        # Since §333 补遗 5 (DreamerV1 alignment) this frame ALSO carries its own
        # per-frame KL + forecast: the Function computes real scalar values in
        # forward (occ target arrives via forecast_target) and manufactures their
        # gradients in backward; R4Det collects them from the _hist_frame_* stash.
        if self.forecast_cfg is not None and not detach_state:
            # clear the per-sample per-frame KL views BEFORE the call so a
            # stale value from the previous frame can never leak into the
            # history-loss collection in R4Det (the checkpoint path does not
            # refresh them)
            self._last_kl_per_sample = None
            self._last_latent_loss_per_sample = None
            with torch.enable_grad():
                _targets = frame_targets if frame_targets is not None else \
                    (forecast_target, None, None, None, None)
                h_t, z_t, _h_al, _z_al, _kl_t, _fc_t, _post_t, _prior_t = \
                    _FutureStateCheckpoint.apply(
                        self, feat.detach(), self.h_state, self.z_state,
                        velocity, use_posterior, deterministic,
                        _targets, _fresh_state, sample_valid,
                        feat.new_zeros((), requires_grad=True))
            # side channel for R4Det's per-frame history collection
            self._hist_frame_kl = _kl_t
            self._hist_frame_forecast = _fc_t
            self._hist_frame_post = _post_t
            self._hist_frame_prior = _prior_t
            self.h_state = h_t
            self.z_state = z_t
            output = (self.output_proj(z_t) + feat) if need_output else None
            return (output, None, None, h_t, z_t, None)

        # ---- motion-aware alignment of historical state ----------------
        if _fresh_state:
            # The freshly initialised h/z states are zero and both deform
            # convs have bias=False, so align(zero, feat) is exactly zero.
            h_aligned = self.h_state
            z_aligned = self.z_state
        else:
            h_aligned = self._deform_align(
                self.h_state, feat,
                self.align_h_offset_mask, self.align_h_deform_conv)
            if self.align_z_state:
                z_aligned = self._deform_align(
                    self.z_state, feat,
                    self.align_z_offset_mask, self.align_z_deform_conv)
            else:
                z_aligned = self.z_state
        # SGCB publish hook: detached aligned states for the detector's box
        # head. Pure side channel; the RSSM computation below is unchanged.
        if self.publish_aligned_states:
            self._sgcb_aligned = (h_aligned.detach(), z_aligned.detach())

        # ---- 1. Deterministic transition (uses aligned states) ---------
        if self.use_action:
            x = torch.cat([z_aligned, velocity_map], dim=1)
        else:
            x = z_aligned
        h_t = self.transition(x, h_aligned)

        # ---- 2. Prior ---------------------------------------------------
        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)
        if _aux_enabled and self.prior_occ_cfg is not None:
            self._prior_recon_logits = self._prior_occ_logits(
                h_t, mu_p, logstd_p, deterministic)
            self._prior_recon_logstd = logstd_p
            # One-sided calibration still needs the shared h_t graph:
            # detaching h_t prevented the 500-iter upper-tail calibration
            # from moving the prior (v5 preflight raw>target stayed .77).
            # The strict upper-tail hinge itself keeps below-target channels
            # gradient-free; only the above-target tail trains the trunk.
            self._prior_recon_logstd_calib = logstd_p

        # ---- 3. Encode observation --------------------------------------
        e_t = self.encoder(feat)


        # ---- 4. Posterior -----------------------------------------------
        # Reuse one cat only when autograd saves conv inputs: under no_grad
        # (eval / history rollout) two sequential cats are already freed
        # before the next, and keeping them separate preserves bit-exact
        # inference numerics (shared input can steer cuDNN workspace/engine
        # selection).
        if torch.is_grad_enabled():
            posterior_input = torch.cat([h_t, e_t], dim=1)
            mu_q = self.posterior_mu(posterior_input)
            logstd_q = self.posterior_logstd(posterior_input)
        else:
            mu_q = self.posterior_mu(torch.cat([h_t, e_t], dim=1))
            logstd_q = self.posterior_logstd(torch.cat([h_t, e_t], dim=1))
        if _aux_enabled and self.prior_occ_cfg is not None:
            self._posterior_recon_logstd = logstd_q
        if self.aligned_prior_consumer_enabled:
            self._last_aligned_prior_mu = mu_p
            self._last_aligned_prior_logstd = logstd_p
            self._last_aligned_post_mu = mu_q
            self._last_aligned_post_logstd = logstd_q

        # ---- 5. Select z_t ----------------------------------------------
        if use_posterior:
            z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)
        else:
            z_t = mu_p if deterministic else self.sample(mu_p, logstd_p)

        # ---- 6. KL divergence -------------------------------------------
        # Current-frame loss uses the same validity contract as folded
        # history: rows whose last history frame is invalid must not train
        # the RSSM auxiliaries through a reset/unreliable state.
        _current_valid = None
        if sample_valid is not None:
            _current_valid = sample_valid.to(
                device=mu_q.device, dtype=torch.bool).reshape(-1)
            if _current_valid.numel() != mu_q.shape[0]:
                raise ValueError(
                    'sample_valid must have one entry per batch sample: '
                    f'{tuple(_current_valid.shape)} vs {mu_q.shape[0]}')
            if bool(_current_valid.all()):
                _current_valid = None
        if not _aux_enabled:
            kl = mu_q.new_zeros(())
            stats = None
            self._last_kl_per_sample = None
            self._last_latent_loss_per_sample = None
        elif _current_valid is None:
            kl, stats = self.kl_loss(mu_q, logstd_q, mu_p, logstd_p)
        elif bool(_current_valid.any()):
            kl, stats = self.kl_loss(
                mu_q[_current_valid], logstd_q[_current_valid],
                mu_p[_current_valid], logstd_p[_current_valid])
        else:
            kl_full, stats = self.kl_loss(
                mu_q, logstd_q, mu_p, logstd_p)
            kl = kl_full * 0.0

        if _aux_enabled and self.prior_mu_align_weight > 0.0:
            if _current_valid is None:
                _mu_align = self.prior_mu_align_loss(mu_q, mu_p)
            elif bool(_current_valid.any()):
                _mu_align = self.prior_mu_align_loss(
                    mu_q[_current_valid], mu_p[_current_valid])
            else:
                _mu_align = mu_p.sum() * 0.0
            self._last_prior_mu_align_loss = (
                _mu_align * self.prior_mu_align_weight)

        # ---- 7. Reconstruction ------------------------------------------
        # option-b Stage A: the copy-recon is DEAD (posterior sees its own
        # target -> ~0.00138; spec §2.3 removes it). Skip the decoder so the
        # forecast is the active RSSM signal and the dead head costs no memory.
        if self.forecast_cfg is not None or not _aux_enabled:
            reconstruction = None
        else:
            reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))
        # grounded posterior recon (§333 补遗 6): 4ch raw-radar decode from
        # (h_t, z_t) -- current frame only (history frames carry their
        # per-frame forecast instead). Stashed for R4Det, which owns the
        # raw-radar target construction (same projection as the forecast).
        self._post_recon_logits = None
        if _aux_enabled and self.posterior_occ_cfg is not None:
            self._post_recon_logits = self.posterior_occ_head(
                torch.cat([h_t, z_t], dim=1))

        # ---- 8. Output --------------------------------------------------
        output = (self.output_proj(z_t) + feat) if need_output else None

        # ---- 9. Store state for next frame -------------------------------
        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        latent_loss = kl * self.kl_scale
        if _aux_enabled and self._last_kl_per_sample is not None:
            self._last_latent_loss_per_sample = (
                self._last_kl_per_sample * self.kl_scale)
        else:
            self._last_latent_loss_per_sample = None
        return (output, reconstruction, latent_loss, h_t, z_t, stats)

    def _forecast_input(self, h_state, z_state):
        """Causal previous-state input for the forecast head.

        Legacy arms read only h_{t-1}; ``use_prev_z=True`` concatenates the
        previous posterior state z_{t-1}. Both are previous-frame states,
        never current frame feat.
        """
        if getattr(self, 'forecast_use_prev_z', False):
            return torch.cat([h_state, z_state], dim=1)
        return h_state


    def forecast_loss(self, pred_occ, target):
        """option-b grounded occupancy forecast loss (foreground-weighted BCE).

        pred_occ: (B,1,H,W) logits from occ_pred_head(h_{t-1}) -- predicts the
        CURRENT frame's radar BEV occupancy from the previous state only.
        target: (B,1,H,W) {0,1} GT-free occupancy projected from raw radar.
        Radar occupancy is sparse, so occupied cells are up-weighted by
        fg_alpha to stop the loss being dominated by empty background.
        """
        weight = torch.where(
            target > 0.5,
            torch.full_like(target, self.forecast_fg_alpha),
            torch.ones_like(target))
        loss = F.binary_cross_entropy_with_logits(
            pred_occ, target, weight=weight, reduction='mean')
        return loss * self.forecast_loss_weight

    def strict_prior_rollout(self, h_state, z_state, steps):
        """Closed-loop strict-prior state rollout (H2/H3 target state).

        Matches probe_within_window_openloop.roll_strict exactly:
            h_{t+1} = transition(cat(z_t, zero_action), h_t)
            z_{t+1} = prior_mu(h_{t+1})
        It deliberately does NOT use _deform_align, encoder, posterior, or
        the current-frame feat/observation.  ``steps`` is the number of
        strict transitions to apply; for a horizon-h forecast from an
        observed anchor state, R4Det calls steps = h - 1 (the forecast head
        itself supplies the final one-step gap).
        """
        h = h_state
        z = z_state
        for _ in range(int(steps)):
            if self.use_action:
                B, _, H, W = h.shape
                vel = h.new_zeros((B, self.action_dim, 1, 1)).expand(
                    B, self.action_dim, H, W)
                x = torch.cat((z, vel), dim=1)
            else:
                x = z
            h = self.transition(x, h)
            # Deterministic prior mean; never sample in the rollout target.
            z = self.prior_mu(h)
        return h, z

    def forecast_rollout_loss(self, h_anchor, z_anchor, horizon, target_occ,
                              valid_mask=None, target_radar=None):
        """Multi-step strict-prior rollout loss from a detached past state.

        Two grounded targets are supported:
          * occupancy forecast head (existing H2/H3 open-loop signal);
          * the actual ``prior_occ`` four-channel head (occ/vel/z/RCS) and
            prior logstd, which is the state StageB's history/prior consumer
            actually reads.  Supplying target_radar makes the rollout train
            the consumed prior path rather than only an unused forecast head.
        """
        if self.forecast_rollout_loss_weight <= 0.0:
            raise RuntimeError(
                'forecast_rollout_loss called without rollout_loss_weight')
        horizon = int(horizon)
        if horizon < 2:
            raise ValueError(
                f'rollout horizon must be >= 2, got {horizon}')
        if valid_mask is not None:
            valid = valid_mask.to(
                device=h_anchor.device, dtype=torch.bool).reshape(-1)
            if valid.numel() != h_anchor.shape[0]:
                raise ValueError(
                    'rollout valid_mask must have one entry per sample: '
                    f'{tuple(valid.shape)} vs {h_anchor.shape[0]}')
            if not bool(valid.any()):
                return h_anchor.new_zeros(())
            if not bool(valid.all()):
                h_anchor = h_anchor[valid]
                z_anchor = z_anchor[valid]
                target_occ = target_occ[valid]
                if target_radar is not None:
                    target_radar = tuple(
                        x[valid] if x is not None else None
                        for x in target_radar)
            valid_mask = None
        h_roll, z_roll = self.strict_prior_rollout(
            h_anchor, z_anchor, horizon - 1)
        pred_occ = self.occ_pred_head(
            self._forecast_input(h_roll, z_roll))
        weight = torch.where(
            target_occ > 0.5,
            torch.full_like(target_occ, self.forecast_fg_alpha),
            torch.ones_like(target_occ))
        loss = F.binary_cross_entropy_with_logits(
            pred_occ, target_occ, weight=weight, reduction='mean')
        if self.prior_occ_cfg is not None and target_radar is not None:
            occ_t, vel_t, z_t, rcs_t, mask_t = target_radar
            mu_p_roll = z_roll
            logstd_p_roll = self.prior_logstd(h_roll)
            # Match normal training prior_occ semantics: with
            # use_prior_sample=True, a non-deterministic forward samples
            # z ~ N(mu_p, logstd_p), so prior_logstd participates in BOTH
            # occupancy and separate continuous heads instead of only
            # conditioning the occupancy head through _prior_occ_features.
            pr_logits = self._prior_occ_logits(
                h_roll, mu_p_roll, logstd_p_roll, not self.training)
            loss = loss + self.prior_occ_loss(
                pr_logits, occ_t, vel_t, z_t, rcs_t, mask_t,
                logstd_p=logstd_p_roll, logstd_q=None)
        return loss * self.forecast_rollout_loss_weight

    def _h1_output_proj(self, x):
        """Apply output_proj for H1; optionally keep its weights fixed.

        H1 shares output_proj with the detection RSSM output.  Letting H1
        gradients update that projection can move the main BEV output and
        the history residual together, so the fixed projection mode keeps
        output_proj on the detection objective while still training
        transition/prior_mu in the detection feature basis.
        """
        proj = self.output_proj
        if (getattr(self, 'strict_history_h1_detach_output_proj', False)
                and isinstance(proj, nn.Conv2d)):
            return F.conv2d(
                x, proj.weight.detach(),
                proj.bias.detach() if proj.bias is not None else None,
                proj.stride, proj.padding, proj.dilation, proj.groups)
        return proj(x)

    def _h1_prior_head(self, head, x):
        """Use a prior head without letting H1 update its shared weights.

        H1 must train the strict-history transition; shared prior heads are
        trained by the main KL/reconstruction objective.  Detached weights
        preserve the gradient to ``x`` (transition state) while removing the
        large H1 prior_mu/prior_logstd parameter gradient seen in the
        r20f05 audit (feature prior_mu 15.33%, raw prior_logstd 6.11% of
        L_det_box at step500).
        """
        if not (getattr(self, 'strict_history_h1_detach_prior_heads', False)
                and isinstance(head, nn.Conv2d)):
            return head(x)
        bias = head.bias
        base = F.conv2d(
            x, head.weight.detach(),
            bias.detach() if bias is not None else None,
            head.stride, head.padding, head.dilation, head.groups)
        scale = float(getattr(
            self, 'strict_history_h1_prior_head_grad_scale', 0.0))
        if scale > 0.0:
            # Straight-through partial weight/bias gradient: forward value
            # stays the detached-weight value, while H1 keeps a bounded share
            # of its prior-head learning signal without allowing prior_mu /
            # prior_logstd to be dominated by H1.
            weighted = F.conv2d(
                x.detach(), head.weight, bias,
                head.stride, head.padding, head.dilation, head.groups)
            base = base + scale * (weighted - weighted.detach())
        return base

    def _strict_history_h1_total_loss_impl(
            self, h_prev, z_prev, target_radar, z_post,
            raw_w, feat_w, prior_head_checkpoint=True):
        h_next, mu_p = self.strict_prior_rollout(h_prev, z_prev, 1)
        if getattr(self, 'strict_history_h1_detach_prior_heads', False):
            mu_p = self._h1_prior_head(self.prior_mu, h_next)
        raw_loss = None
        if raw_w > 0.0:
            logstd_p = self._h1_prior_head(self.prior_logstd, h_next)
            if prior_head_checkpoint:
                pr_logits = self._prior_occ_logits(
                    h_next, mu_p, logstd_p, not self.training)
            else:
                pr_logits = self._prior_occ_logits_impl(
                    h_next, mu_p, logstd_p, not self.training)
            occ_t, vel_t, z_t, rcs_t, mask_t = target_radar
            raw_loss = self.prior_occ_loss(
                pr_logits, occ_t, vel_t, z_t, rcs_t, mask_t,
                logstd_p=logstd_p, logstd_q=None) * raw_w
        feat_loss = None
        if feat_w > 0.0 and z_post is not None:
            s_raw = self._h1_output_proj(mu_p)
            with torch.no_grad():
                t_raw = self._h1_output_proj(z_post.detach())
            t_rms = t_raw.pow(2).mean(
                dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-6)
            t_norm = t_raw / t_rms
            s_rms = s_raw.pow(2).mean(
                dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-6)
            s_norm = s_raw / s_rms
            feat_loss = (s_norm - t_norm).pow(2).mean() * feat_w
        return raw_loss, feat_loss

    def strict_history_h1_total_loss(self, h_prev, z_prev, target_radar,
                                     z_post=None, valid_mask=None):
        """Combined raw-radar + feature-space H1 strict-history supervision.

        One shared strict transition graph feeds both targets:
          * raw-radar 4-channel prior_occ loss (downweighted aux);
          * feature-space output_proj(mu_p) vs stop-grad current posterior
            residual, channel-RMS normalized like StageB history_consumer.
        The strict path never reads current alignment/encoder/posterior; the
        feature teacher is detached and only supplies training supervision.
        """
        raw_w = self.strict_history_h1_weight
        feat_w = self.strict_history_h1_feature_weight
        warmup = int(getattr(self, 'strict_history_h1_warmup_iters', 0))
        if self.training and warmup > 0:
            self._strict_history_h1_calls += 1
            _ramp = min(1.0, float(self._strict_history_h1_calls) /
                        float(warmup))
            raw_w *= _ramp
            feat_w *= _ramp
        if raw_w <= 0.0 and feat_w <= 0.0:
            raise RuntimeError(
                'strict_history_h1_total_loss called with both weights zero')
        if raw_w > 0.0 and self.prior_occ_cfg is None:
            raise RuntimeError(
                'strict_history_h1 raw loss requires prior_occ')
        if h_prev is None or z_prev is None:
            return None, None
        if raw_w > 0.0 and target_radar is None:
            raise ValueError(
                'strict_history_h1 raw loss requires target_radar')
        if valid_mask is not None:
            valid = valid_mask.to(
                device=h_prev.device, dtype=torch.bool).reshape(-1)
            if valid.numel() != h_prev.shape[0]:
                raise ValueError(
                    'strict_history_h1 valid_mask must have one entry per '
                    f'sample: {tuple(valid.shape)} vs {h_prev.shape[0]}')
            if not bool(valid.any()):
                zero = h_prev.new_zeros(())
                return zero, zero
            if not bool(valid.all()):
                h_prev = h_prev[valid]
                z_prev = z_prev[valid]
                if target_radar is not None:
                    target_radar = tuple(
                        x[valid] if x is not None else None
                        for x in target_radar)
                if z_post is not None:
                    z_post = z_post[valid]
        if getattr(self, 'strict_history_h1_checkpoint', False):
            _z_post = z_post.detach() if z_post is not None else None
            raw_loss, feat_loss = _StrictHistoryH1Checkpoint.apply(
                self, h_prev, z_prev, target_radar, _z_post, raw_w, feat_w)
            return (raw_loss if raw_w > 0.0 else None,
                    feat_loss if (feat_w > 0.0 and z_post is not None)
                    else None)
        rng_state = _snapshot_rng()
        try:
            return self._strict_history_h1_total_loss_impl(
                h_prev, z_prev, target_radar, z_post, raw_w, feat_w,
                prior_head_checkpoint=True)
        finally:
            _restore_rng(rng_state)

    def posterior_occ_loss(self, logits, occ, vel, z, rcs, mask):
        """Grounded posterior reconstruction loss (§333 补遗 6, 4-channel).

        logits: (B,4,H,W) = [occ_logit, vel, z, rcs] decodes from (h_t, z_t).
        occ/vel/z/rcs: (B,1,H,W) NORMALIZED raw-radar BEV targets built by
        R4Det._build_radar_bev_targets (vel/vel_scale, z/range-height,
        rcs/rcs_scale). mask: (B,1,H,W) occupied cells.
        occ -> fg-weighted BCE; the continuous channels -> masked L1 over
        occupied cells (background zero-targets must not dominate).
        """
        weight = torch.where(
            occ > 0.5,
            torch.full_like(occ, self.posterior_occ_fg_alpha),
            torch.ones_like(occ))
        l_occ = F.binary_cross_entropy_with_logits(
            logits[:, 0:1], occ, weight=weight, reduction='mean')

        def _masked_l1(pred, tgt):
            diff = (pred - tgt).abs() * mask
            if self.posterior_masked_l1_norm == 'global':
                # Global-grid denominator: same normalisation as the
                # occupancy BCE, so sparse occupied cells do not amplify the
                # gradient by ~1/occ_frac. Channel weights must be calibrated
                # via gradient attribution before use.
                return diff.sum() / diff.numel()
            return diff.sum() / mask.sum().clamp(min=1.0)

        l_vel = _masked_l1(logits[:, 1:2], vel)
        l_z = _masked_l1(logits[:, 2:3], z)
        l_rcs = _masked_l1(logits[:, 3:4], rcs)
        return self.posterior_occ_loss_weight * (
            self.posterior_occ_weight * l_occ
            + self.posterior_vel_weight * l_vel
            + self.posterior_z_weight * l_z
            + self.posterior_rcs_weight * l_rcs)

    def prior_occ_loss(self, logits, occ, vel, z, rcs, mask,
                       logstd_p=None, logstd_q=None):
        """Grounded prior reconstruction: 4ch raw-radar target for mu_p.

        logits: (B,4,H,W) = [occ_logit, vel, z, rcs] decoded from (h_t, mu_p)
        of the leak-free history path. Same target/loss family as posterior
        reconstruction, but with independent weights and head.
        """
        weight = torch.where(
            occ > 0.5,
            torch.full_like(occ, self.prior_occ_fg_alpha),
            torch.ones_like(occ))
        l_occ = F.binary_cross_entropy_with_logits(
            logits[:, 0:1], occ, weight=weight, reduction='mean')

        def _masked_l1(pred, tgt):
            diff = (pred - tgt).abs() * mask
            if self.prior_masked_l1_norm == 'global':
                return diff.sum() / diff.numel()
            return diff.sum() / mask.sum().clamp(min=1.0)

        l_vel = _masked_l1(logits[:, 1:2], vel)
        l_z = _masked_l1(logits[:, 2:3], z)
        l_rcs = _masked_l1(logits[:, 3:4], rcs)
        loss = self.prior_occ_loss_weight * (
            self.prior_occ_weight * l_occ
            + self.prior_vel_weight * l_vel
            + self.prior_z_weight * l_z
            + self.prior_rcs_weight * l_rcs)
        if self.prior_std_calib_weight > 0.0:
            if logstd_p is None or logstd_q is None:
                raise ValueError(
                    'prior_std_weight requires logstd_p and logstd_q')
            lp = self._constrained_logstd(logstd_p)
            lq = self._constrained_logstd(logstd_q.detach())
            loss = loss + self.prior_std_calib_weight * F.smooth_l1_loss(
                lp, lq)
        return loss

    def prior_mu_align_loss(self, mu_q, mu_p):
        """Normalized prior-mean alignment to a stop-grad posterior mean.

        Only ``mu_p`` receives gradient; ``mu_q`` is detached, and neither
        logstd nor variance enters this term.  The denominator is the
        detached posterior mean-square, keeping the term scale-invariant
        without changing its gradient direction.
        """
        target = mu_q.detach().float()
        pred = mu_p.float()
        denom = target.square().mean().clamp_min(1e-6)
        return (pred - target).square().mean() / denom

    def prior_logstd_calib_loss(self, logstd_p):
        """Strict upper-tail raw prior logstd calibration.

        The smooth upper bound alone maps raw logstd > 0 near std~1 where
        d(bound)/d(raw) -> 0. This is a true one-sided hinge: channels at or
        below target receive zero loss/gradient (so already-narrow channels
        are not pushed down), while channels above target are pulled toward
        raw +0.05 (effective std ~0.954 after the bound). The caller passes
        ``prior_logstd(h_t.detach())`` so calibration updates only the
        prior_logstd head and not the shared transition/encoder trunk.
        """
        if logstd_p is None or self.prior_logstd_calib_weight <= 0.0:
            return None
        x = logstd_p - self.prior_logstd_calib_target
        beta = max(self.prior_logstd_calib_beta, 1e-6)
        hinge = F.softplus(beta * x) / beta
        hinge = torch.where(x > 0.0, hinge, torch.zeros_like(hinge))
        return hinge.mean() * self.prior_logstd_calib_weight

    def _future_state_path(self, feat, h_state, z_state, velocity,
                           use_posterior, deterministic, want_latents=False,
                           state_fresh=False):
        B, C, H, W = feat.shape
        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None
        if state_fresh:
            h_aligned = h_state
            z_aligned = z_state
        else:
            h_aligned = self._deform_align(
                h_state, feat, self.align_h_offset_mask,
                self.align_h_deform_conv)
            if self.align_z_state:
                z_aligned = self._deform_align(
                    z_state, feat, self.align_z_offset_mask,
                    self.align_z_deform_conv)
            else:
                z_aligned = z_state
        x = (torch.cat((z_aligned, velocity_map), dim=1)
             if self.use_action else z_aligned)
        h_t = self.transition(x, h_aligned)
        e_t = self.encoder(feat)
        posterior_input = torch.cat((h_t, e_t), dim=1)
        mu_q = self.posterior_mu(posterior_input)
        logstd_q = self.posterior_logstd(posterior_input)
        # Prior heads computed unconditionally: the per-frame history KL
        # (§333 DreamerV1 alignment) needs (mu_p, logstd_p) even when the
        # frame samples from the posterior. No RNG and no in-place state is
        # touched, so existing call sites are numerically unchanged.
        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)
        if use_posterior:
            z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)
        else:
            z_t = mu_p if deterministic else self.sample(mu_p, logstd_p)
        if want_latents:
            return (h_t, z_t, h_aligned, z_aligned,
                    mu_q, logstd_q, mu_p, logstd_p)
        return h_t, z_t, h_aligned, z_aligned

    def _forward_future_write(self, feat, velocity, use_posterior,
                              deterministic, detach_state, target):
        """State-neutral entry: the write branch's computation must leave
        ZERO drift on every stateful buffer (n3v4 BN-closure fix, prereg
        docs/n3v4_bnclosure_prereg_20261206.md section 2 -- the ONLY
        variable vs n3v3).

        Mechanism: G4-style object swap generalized to all stateful
        buffers (`_swap_stateful_to_clones`).  The reentry forward's
        in-place running-stat updates land on fresh clones; the ORIGINAL
        buffer objects are reinstated on exit, so content AND version
        counter AND object identity equal the pre-call state exactly.

        Why not BN eval-mode freeze: eval mode would CHANGE the reentry
        forward math itself (batch stats -> running stats), altering
        h_t/z_t, the write head input and its gradients -- a behavioural
        change far beyond statistics closure.  The object swap keeps every
        forward value bit-identical (batch stats still used) and discards
        only the running-stat side effect.  The backward recompute keeps
        its own swap mechanism (`_swap_bn_to_clones`), measured zero-
        residue on all 24 backward windows of the 2026-12-06 audit (W2),
        so the backward phase is untouched.

        Write calls only happen on burn-in/history frames before the
        current-frame graph exists, and nothing in the write loss graph
        saves a running buffer (the write loss flows through h_t/z_t --
        checkpoint outputs with no BN buffers -- into the LayerNorm write
        head), so the swap cannot interact with autograd's version check
        (the §253.4 class of failure lives in the BACKWARD recompute,
        which keeps its own object-swap mechanism).
        """
        swapped = _swap_stateful_to_clones(self)
        try:
            return self._forward_future_write_impl(
                feat, velocity, use_posterior, deterministic,
                detach_state, target)
        finally:
            _swap_stateful_restore_objects(swapped)

    def _forward_future_write_impl(self, feat, velocity, use_posterior,
                                   deterministic, detach_state, target):
        if not self.training:
            raise RuntimeError('future_write_target is training-only')
        if self.future_write_head is None:
            raise RuntimeError('future_write_target requires future_write config')
        B, C, H, W = feat.shape
        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.h_dim, H, W)
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = torch.zeros(
                B, self.h_dim, H, W, device=feat.device, dtype=feat.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W,
                device=feat.device, dtype=feat.dtype)
        # n3-v3: the target is one EDGE (built independently per history
        # pair) carrying its own name and prereg weight (n3v3 consecutive:
        # old 1 / recent 2; fwv1-h2 same_target: e1 2 / e2 1).  Joint
        # combination happens in pop_pending_future_write.
        edge_name = str(target.get('edge_name', 'recent'))
        edge_weight = float(target.get('edge_weight', 1.0))

        with torch.enable_grad():
            if detach_state:
                # Burn-in path (external no_grad in R4Det.py): the
                # reentrant checkpoint builds the write graph on detached
                # inputs.  Its backward returns NO input gradients by
                # contract, so it cannot carry a live temporal chain.
                dummy = feat.new_zeros((), requires_grad=True)
                h_t, z_t, h_aligned, z_aligned, _, _, _, _ = \
                    _FutureStateCheckpoint.apply(
                        self, feat.detach(), self.h_state.detach(),
                        self.z_state.detach(), velocity, use_posterior,
                        deterministic, None, False, None, dummy)
            else:
                # BPTT folded-window path (R4Det.py folded loop passes
                # rssm_detach_state=False): the incoming state is LIVE
                # (the previous folded frame's in-graph output), so the
                # checkpoint is applied on the live state tensors and its
                # backward delivers gradients into the k-depth chain.
                # feat follows the fw-family discipline (detached -- the
                # backbone never receives write/state gradients).  The
                # checkpoint keeps the segment activation-free in forward
                # (two folded segments + the current frame must coexist in
                # 23.5 GB; the un-checkpointed variant OOM'd, 2026-12-11
                # smoke).
                h_t, z_t, h_aligned, z_aligned, _, _, _, _ = \
                    _FutureStateCheckpoint.apply(
                        self, feat.detach(), self.h_state, self.z_state,
                        velocity, use_posterior, deterministic,
                        None, False, None,
                        feat.new_zeros((), requires_grad=True))
            state_rows, valid = sample_object_states(
                h_t, z_t, target, target['point_cloud_range'],
                context_radius=self.future_write_context_radius)
            logits = self.future_write_head(state_rows)
            # fwv1-h2: only the E2 edge applies per-class negative balancing
            # (h2 negatives are ~67% Car, section 277); E1 keeps the exact
            # fwv1 loss contract.  fw v2: an active class-gradient guard
            # REPLACES loss-level balancing with per-class row weights
            # (measured, no-harm cap).
            use_cls_balance = (
                edge_name == 'e2' and self.future_write_e2_neg_class_balance)
            class_element_weights = None
            guard = getattr(self, 'fw_class_grad_guard', None)
            if guard is not None and guard.active() and \
                    target.get('labels_cls') is not None:
                class_element_weights = guard.row_weights(
                    target['labels_cls'], device=logits.device)
            # fw v2 component D2: per-row miss weighting of the positive
            # rows (difficulty from the det head's own conv_cls on this
            # frame's feature).  Multiplies the guard's per-class weights
            # -- the two act on orthogonal axes (class x row difficulty).
            mw = getattr(self, 'fw_miss_weight', None)
            if mw is not None and target.get('labels_cls') is not None:
                diff_head = getattr(self, 'fw_difficulty_head', None)
                scores = None
                if diff_head is not None:
                    scores = mw.difficulty(diff_head, feat, target)
                d2_rows = mw.row_weights(
                    scores, target['labels'], valid)
                if class_element_weights is not None:
                    class_element_weights = class_element_weights * d2_rows
                else:
                    class_element_weights = d2_rows
                stats_d2 = dict(
                    d2_w_mean=logits.new_tensor(mw.last_mean),
                    d2_w_max=logits.new_tensor(mw.last_max),
                    d2_fallback=logits.new_tensor(
                        1.0 if mw.last_fallback else 0.0))
            loss, stats = future_write_loss(
                logits, target['labels'], valid,
                loss_weight=self.future_write_loss_weight,
                class_ids=target.get('labels_cls'),
                neg_class_balance=use_cls_balance,
                class_element_weights=class_element_weights)
            # unprefixed per-edge keys; pop_pending_future_write adds the
            # stat_future_write_{edge}_ prefix and the joint aggregates.
            stats['candidates'] = target.get(
                'num_candidates', loss.new_zeros(()))
            stats['radar_zero'] = target.get(
                'num_radar_zero', loss.new_zeros(()))
            stats['neg_raw'] = target.get(
                'num_neg_raw', loss.new_zeros(())).float()
            stats['neg_filtered'] = target.get(
                'num_neg_filtered', loss.new_zeros(())).float()
            # Per-class KEPT-negative counts (G5/G6 supply reading; fixed
            # key set over the 4 TJ4D classes so log_vars stay stable).
            neg_cls_counts = target.get('neg_cls_counts') or {}
            for class_id in range(4):
                count = neg_cls_counts.get(class_id)
                if count is None:
                    stats[f'neg_cls_{class_id}'] = loss.new_zeros(()).float()
                else:
                    stats[f'neg_cls_{class_id}'] = (
                        count.float().detach()
                        if torch.is_tensor(count) else
                        loss.new_tensor(float(count)))
            if mw is not None and target.get('labels_cls') is not None:
                stats.update(stats_d2)
            edge_available = bool(stats['available'].item() > 0.5)
            # fw v2 guard: snapshot detached measurement inputs for the
            # next mini-pass (see _fw_guard_measure).  target tensors are
            # build-time GT inputs without grad; only feat/h/z need detach.
            if self.fw_class_grad_guard is not None:
                self._fw_last = dict(
                    feat=feat.detach(),
                    h=self.h_state.detach(),
                    z=self.z_state.detach(),
                    velocity=velocity,
                    target=target)

        # Preserve the baseline decoder BN update without retaining its graph.
        with torch.no_grad():
            self.decoder(torch.cat((h_t.detach(), z_t.detach()), dim=1))

        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            # BPTT folded window: keep the state in the graph so the next
            # frame's transition consumes it live (mirrors the non-write
            # path's detach_state=False branch).
            self.h_state = h_t
            self.z_state = z_t
        if self.publish_aligned_states:
            self._sgcb_aligned = (h_aligned.detach(), z_aligned.detach())
        self.pending_future_write_edges.append(dict(
            loss=loss, weight=edge_weight, available=edge_available,
            name=edge_name, stats=stats))
        self.pending_future_write_loss = loss
        self.pending_future_write_stats = stats
        if detach_state:
            return feat, None, None, h_t.detach(), z_t.detach(), stats
        return feat, None, None, h_t, z_t, stats

    def _fw_guard_measure(self):
        """fw v2 component B measurement: per-class write-gradient norms
        w.r.t. the shared write-graph parameters, via a DETACHED mini-pass
        through ``_future_state_path`` on the most recent write call's
        inputs.

        Why a mini-pass (not the live graph): the live write branch sits
        behind the reentrant checkpoint, whose saved tensors are
        single-use -- any backward here would consume the training
        backward.  The mini-pass builds a fresh non-checkpointed graph on
        detached inputs (identical math), runs under enable_grad, uses
        autograd.grad (p.grad untouched), and protects BN running stats
        with the same clone-swap the checkpoint itself uses.
        """
        import torch
        from me_rssm.future_write import (
            future_write_class_partials, sample_object_states)
        guard = self.fw_class_grad_guard
        last = getattr(self, '_fw_last', None)
        if guard is None or last is None:
            return
        target = last['target']
        cid = target.get('labels_cls')
        if cid is None or int(cid.reshape(-1).numel()) == 0:
            return
        bn_saved = _snapshot_bn(self)
        try:
            _swap_bn_to_clones(self)
            with torch.enable_grad():
                h_t, z_t, _, _ = self._future_state_path(
                    last['feat'], last['h'], last['z'], last['velocity'],
                    True, True)
                rows, valid = sample_object_states(
                    h_t, z_t, target, target['point_cloud_range'],
                    self.future_write_context_radius)
                logits = self.future_write_head(rows)
                # D2 rows belong to the PLANT (the loss definition the
                # guard controls); the guard's own class weights are the
                # CONTROLLER and must not observe themselves.
                d2_element = None
                mw = getattr(self, 'fw_miss_weight', None)
                if mw is not None:
                    diff_head = getattr(self, 'fw_difficulty_head', None)
                    scores = None
                    if diff_head is not None:
                        scores = mw.difficulty(diff_head, last['feat'],
                                               target)
                    d2_element = mw.row_weights(
                        scores, target['labels'], valid)
                partials, joint = future_write_class_partials(
                    logits, target['labels'], valid,
                    loss_weight=self.future_write_loss_weight,
                    class_ids=cid,
                    neg_class_balance=(
                        target.get('edge_name') == 'e2' and
                        self.future_write_e2_neg_class_balance),
                    class_element_weights=d2_element)
            if not torch.is_tensor(joint) or not joint.requires_grad or \
                    float(joint.detach()) == 0.0:
                return
            shared = [p for n, p in self.named_parameters()
                      if p.requires_grad and 'future_write_head' not in n]
            norms = [0.0] * guard.num_classes
            loss_shares = [None] * guard.num_classes
            for c, lc in partials.items():
                g = torch.autograd.grad(
                    lc, shared, retain_graph=True, allow_unused=True)
                parts = [x.reshape(-1) for x in g if x is not None]
                norms[int(c)] = float(
                    torch.cat(parts, 0).norm()) if parts else 0.0
                loss_shares[int(c)] = float(lc.detach())
            guard.observe(guard.iters, norms, loss_shares)
        finally:
            _swap_bn_restore_objects(self, bn_saved)

    def pop_pending_future_write(self):
        """Combine accumulated edge losses with normalized edge weights.

        Weights come from each edge's prereg: n3v3 consecutive old:recent =
        1:2; fwv1-h2 same_target e1:e2 = 2:1 (h1 >= h2, section 277).  An
        edge contributes zero when its batch holds no both-class labels
        (v1 rule); joint stats aggregate the per-edge float counts.  The
        joint diagnostic key is 'stat_future_write_bce' -- never a 'loss'
        substring, which _parse_losses_fused would sum into the total.
        """
        edges = self.pending_future_write_edges
        self.pending_future_write_edges = []
        self.pending_future_write_loss = None
        self.pending_future_write_stats = None
        # fw v2 component B: one write iteration observed; measure on the
        # guard's schedule (after pop, so the mini-pass never touches the
        # live checkpointed graph)
        guard = getattr(self, 'fw_class_grad_guard', None)
        if guard is not None:
            guard.iters += 1
            if guard.should_measure(guard.iters):
                try:
                    self._fw_guard_measure()
                except Exception as exc:  # guard must never break training
                    import mmcv
                    mmcv.print_log(f'[fw_guard] measurement failed, '
                                   f'skipped: {exc}', 'mmdet', level='WARNING')
        if not edges:
            return None, None
        zero = sum(parameter.sum()
                   for parameter in self.future_write_head.parameters()) * 0.0
        joint = combine_future_write_edges(
            [record['loss'] for record in edges],
            [record['weight'] for record in edges],
            [record['available'] for record in edges])
        if joint is None:
            joint = zero
        valid_edges = float(sum(
            1.0 for record in edges if record['available']))
        stats = {
            'stat_future_write_bce': joint.detach(),
            'stat_future_write_valid_edges': joint.new_tensor(valid_edges),
        }
        for agg in ('pos', 'neg', 'neg_raw', 'neg_filtered'):
            stats[f'stat_future_write_{agg}'] = sum(
                (record['stats'][agg].detach() for record in edges), zero)
        # mirror combine_future_write_edges: zero-weight edges (curriculum
        # ep0-4 sets e2_weight=0) must not enter the averaging denominator
        weights_avail = [
            (record['weight'], record['stats']['pos_weight'].detach())
            for record in edges
            if record['available'] and float(record['weight']) > 0.0]
        if weights_avail:
            denom = sum(weight for weight, _ in weights_avail)
            stats['stat_future_write_pos_weight'] = sum(
                (weight / denom) * value
                for weight, value in weights_avail)
        else:
            stats['stat_future_write_pos_weight'] = zero
        for record in edges:
            for key, value in record['stats'].items():
                stats[f"stat_future_write_{record['name']}_{key}"] = \
                    value.detach()
        return joint, stats


@FUSION_LAYERS.register_module()
class BufferedPredictiveRSSMFusion(MotionAlignedRSSMFusion):
    """Mainline RSSM + cross-frame residual-target prediction (v2 design).

    Fixes all three confounds of the predictor's three prior failures
    (docs/training_runs_full.md §208/§208.8, §180, inline-pred 2026-11-07):

    1. Dead gradient under BPTT0 (§208.8): the cross-frame ``_pred_buffer``
       mechanism only works if the buffered ``e_hat`` carries a computation
       graph. The detector's burn-in loop wraps history frames in
       ``torch.no_grad()``; this class therefore consumes a ``feat`` that may
       be detached and re-enables grad internally for its own modules only
       (``forward(..., keep_pred_grad=True)`` set by the detector on the LAST
       burn-in frame). Backbone/LACA stay outside the graph: only the fusion
       sub-modules' activations are retained (~0.8-1.4 GB at 256ch).
    2. Causal leak (inline run, §8.2 of the inline prereg): with the target
       on the SAME frame, the deform-align that computes h_t sees the target
       frame's feat and a copy solution exists. Here the prediction made at
       frame t is scored at frame t+1 — ``feat_{t+1}`` does not exist when
       h_t is computed, so the copy shortcut is physically unavailable.
    3. Common-mode shortcut (§180): e_{t+1} is ~82% sample-independent smooth
       common map, so regressing it directly is trivially fittable. The
       target is the RESIDUAL ``e_{t+1} - align_z(e_t)``: the current
       encoding warped by the model's own alignment conv, so the common map
       cancels and only the innovation must be predicted. The predictor
       input stays ``cat([h_t, mu_p])`` (history-only), and the aligned
       current encoding is additionally fed as a skip input so the head can
       reconstruct the absolute map if useful — but the loss only scores
       the residual.

    KL is exactly the parent MotionAlignedRSSMFusion recipe (per-element
    free_nats, no balancing). ``publish_aligned_states`` passes through for
    the SGCB head. The prediction loss is NOT gated by kl_scale (active
    from step 1, same convention as the balanced variant).
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        latent_dim=None,
        hidden_dim=64,
        action_dim=2,
        kl_scale=1.0,
        free_nats=1.0,
        min_std=0.1,
        init_std=0.2,
        pred_weight=1.0,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        publish_aligned_states=False,
        init_cfg=None
    ):
        self.pred_weight = pred_weight
        # Index 2 of forward() is ``kl_scale * KL + pred_weight * pred``.
        self.rssm_index2_loss_key = 'loss_rssm_latent'
        self.accepts_sample_valid = True
        # Declares the keep_pred_grad contract to the detector (see
        # R4Det.extract_feat): the fusion may be called under no_grad with
        # keep_pred_grad=True on the last burn-in frame.
        self.accepts_keep_pred_grad = True
        # Cross-frame prediction buffer: holds e_hat_t WITH its graph when the
        # detector flagged the source frame (keep_pred_grad=True), otherwise
        # None/plain tensor (no loss is produced from a graph-less buffer).
        self._pred_buffer = None
        self._pred_buffer_valid = None

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            kl_scale=kl_scale,
            free_nats=free_nats,
            min_std=min_std,
            init_std=init_std,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            publish_aligned_states=publish_aligned_states,
            init_cfg=init_cfg,
        )

        # Predictor: built AFTER super().__init__() to preserve the RNG
        # stream (same convention as the balanced/inline variants).
        # Input: h_t (channels) + mu_p (latent_dim) + align_z(e_t)
        # (latent_dim, the skip). Output: the predicted residual on e.
        pred_in = self.channels + 2 * self.latent_dim
        self.next_frame_predictor = nn.Sequential(
            ConvModule(
                pred_in, hidden_dim, 3, padding=1,
                norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(
                hidden_dim, self.latent_dim, 3, padding=1,
                act_cfg=None),
        )
        xavier_init(self.next_frame_predictor[-1], distribution='uniform')

    # ------------------------------------------------------------------
    # buffer lifecycle
    # ------------------------------------------------------------------
    def reset_state(self):
        super().reset_state()
        self._pred_buffer = None
        self._pred_buffer_valid = None

    def reset_for_samples(self, mask):
        super().reset_for_samples(mask)
        if self._pred_buffer_valid is not None:
            mask = mask.to(
                device=self._pred_buffer_valid.device, dtype=torch.bool)
            self._pred_buffer_valid = self._pred_buffer_valid & ~mask

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True, sample_valid=None,
                keep_pred_grad=False):
        """Same interface as MotionAlignedRSSMFusion.forward() plus
        ``keep_pred_grad`` (see class docstring, point 1).

        With keep_pred_grad=True the whole frame forward runs strictly
        under no_grad (zero activation retention); the prediction path is
        then rebuilt inside ``_forward_impl`` under ``torch.enable_grad``
        wrapped in ``torch.utils.checkpoint``, so only the detached state
        inputs are retained between forward and backward (~0.5 GB at
        256ch x 216x248 B=2) and the align/transition/prior/predictor
        activations are recomputed at backward time.

        Returns:
            output, reconstruction, latent_loss, h_t, z_t, stats
        """
        if keep_pred_grad and self.training and self.pred_weight > 0:
            with torch.no_grad():
                return self._forward_impl(
                    feat, velocity, use_posterior, deterministic,
                    detach_state, sample_valid, True)
        return self._forward_impl(
            feat, velocity, use_posterior, deterministic, detach_state,
            sample_valid, False)

    def _prediction_path(self, h_s, z_s, f, e_al_d, velocity_map):
        """Live-graph prediction sub-path, executed under checkpoint.

        Recomputes h-alignment / z-alignment / transition / prior from the
        detached state inputs and runs the predictor. The aligned current
        encoding enters as a DETACHED value precomputed by the main pass
        (`e_aligned_for_target` — identical convs on identical inputs), so
        the encoder/alignment are not recomputed at backward time and the
        encoder BN avoids a redundant update; only the temporal path
        (align/transition/prior/predictor) carries gradient.
        """
        h_al = self._deform_align(
            h_s, f, self.align_h_offset_mask, self.align_h_deform_conv)
        if self.align_z_state:
            z_al = self._deform_align(
                z_s, f, self.align_z_offset_mask, self.align_z_deform_conv)
        else:
            z_al = z_s
        if self.use_action:
            x = torch.cat([z_al, velocity_map], dim=1)
        else:
            x = z_al
        h_t2 = self.transition(x, h_al)
        mu_p2 = self.prior_mu(h_t2)
        return self.next_frame_predictor(
            torch.cat([h_t2, mu_p2, e_al_d.detach()], dim=1))

    def _forward_impl(self, feat, velocity=None, use_posterior=True,
                      deterministic=True, detach_state=True,
                      sample_valid=None, keep_pred_grad=False):
        B, C, H, W = feat.shape
        # Under a no_grad burn-in call with keep_pred_grad, the input feat
        # arrives without a graph; detach is a no-op there but makes the
        # boundary explicit (backbone never enters the fusion graph).
        feat_in = feat.detach() if keep_pred_grad else feat

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat_in.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        # ---- state init (clear prediction buffer on new sequence) ------
        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.channels, H, W)
                or self.h_state.device != feat_in.device
                or self.h_state.dtype != feat_in.dtype):
            self.h_state = torch.zeros(
                B, self.channels, H, W,
                device=feat_in.device, dtype=feat_in.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W,
                device=feat_in.device, dtype=feat_in.dtype)
            self._pred_buffer = None
            self._pred_buffer_valid = None

        if sample_valid is None:
            sample_valid = feat_in.new_ones(B, dtype=torch.bool)
        else:
            if sample_valid.shape != (B,):
                raise ValueError(
                    'sample_valid must have one entry per batch sample: '
                    f'{tuple(sample_valid.shape)} vs {(B,)}')
            sample_valid = sample_valid.to(
                device=feat_in.device, dtype=torch.bool)

        # ---- motion-aware alignment of historical state ----------------
        h_aligned = self._deform_align(
            self.h_state, feat_in,
            self.align_h_offset_mask, self.align_h_deform_conv)
        if self.align_z_state:
            z_aligned = self._deform_align(
                self.z_state, feat_in,
                self.align_z_offset_mask, self.align_z_deform_conv)
        else:
            z_aligned = self.z_state
        if self.publish_aligned_states:
            self._sgcb_aligned = (h_aligned.detach(), z_aligned.detach())

        # ---- 1. Deterministic transition (uses aligned states) ---------
        if self.use_action:
            x = torch.cat([z_aligned, velocity_map], dim=1)
        else:
            x = z_aligned
        h_t = self.transition(x, h_aligned)

        # ---- 2. Prior ---------------------------------------------------
        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)

        # ---- 3. Encode observation --------------------------------------
        e_t = self.encoder(feat_in)

        # ---- 4. Posterior -----------------------------------------------
        mu_q = self.posterior_mu(torch.cat([h_t, e_t], dim=1))
        logstd_q = self.posterior_logstd(torch.cat([h_t, e_t], dim=1))

        # ---- 5. Select z_t ----------------------------------------------
        if use_posterior:
            z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)
        else:
            z_t = mu_p if deterministic else self.sample(mu_p, logstd_p)

        # ---- 6. KL (mainline per-element free-bits, inherited) ----------
        kl_loss, stats = self.kl_loss(mu_q, logstd_q, mu_p, logstd_p)

        # ---- 7. Cross-frame residual prediction (training only) --------
        # Score the PREVIOUS frame's buffered prediction against this
        # frame's residual target, then buffer this frame's prediction.
        pred_loss = feat_in.new_zeros(())
        pred_loss_per_sample = feat_in.new_zeros(B)
        residual_target = None
        if self.training and self.pred_weight > 0:
            # Residual target: e_t warped by the model's own z-alignment
            # (common map cancels; only innovation remains). Detached: the
            # target must not back-prop into the encoder/alignment of the
            # CURRENT frame — only the buffered prediction is trainable.
            e_aligned_for_target = self._deform_align(
                e_t, feat_in,
                self.align_z_offset_mask, self.align_z_deform_conv)
            residual_target = (e_t - e_aligned_for_target).detach()
            if (self._pred_buffer is not None
                    and self._pred_buffer.requires_grad):
                # Only a graph-ful buffer (built on the keep_pred_grad
                # frame) carries a trainable path; scoring a graph-less
                # buffer would produce an unused constant.
                paired_valid = sample_valid
                if self._pred_buffer_valid is not None:
                    paired_valid = paired_valid & self._pred_buffer_valid
                pred_raw = F.smooth_l1_loss(
                    self._pred_buffer, residual_target, reduction='none')
                pred_raw = pred_raw.flatten(1).mean(dim=1)
                pred_loss_per_sample = torch.where(
                    paired_valid, pred_raw, torch.zeros_like(pred_raw))
                if sample_valid.any():
                    pred_loss = pred_loss_per_sample[sample_valid].mean()
            # Buffer the new prediction. On the keep_pred_grad frame the
            # live-graph path runs under activation checkpointing from the
            # detached state inputs: between forward and backward only the
            # state/feat/target-skip inputs are retained; the align/
            # transition/prior/predictor activations are recomputed at
            # backward time. The skip value reuses the main pass's
            # e_aligned_for_target (identical convs, no recompute).
            if keep_pred_grad:
                with torch.enable_grad():
                    e_hat = torch.utils.checkpoint.checkpoint(
                        self._prediction_path,
                        self.h_state.detach(), self.z_state.detach(),
                        feat_in.detach(), e_aligned_for_target.detach(),
                        velocity_map,
                        use_reentrant=False)
            else:
                e_hat = self.next_frame_predictor(torch.cat(
                    [h_t, mu_p, e_aligned_for_target.detach()], dim=1))
            self._pred_buffer = e_hat
            self._pred_buffer_valid = sample_valid.clone()
        else:
            self._pred_buffer = None
            self._pred_buffer_valid = None

        stats['stat_pred_loss'] = pred_loss.detach()
        stats['stat_kl_scaled_mean'] = kl_loss.detach() * self.kl_scale
        stats['stat_pred_weighted_mean'] = (
            pred_loss.detach() * self.pred_weight)

        # ---- 8. Reconstruction ------------------------------------------
        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))

        # ---- 9. Output --------------------------------------------------
        output = self.output_proj(z_t)
        output = output + feat_in

        # ---- 10. Store state --------------------------------------------
        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        # kl_scale gates the KL (KLScaleSchedulerHook ramps 0->1 by ep8);
        # the prediction loss is NOT gated — active from step 1.
        latent_loss = kl_loss * self.kl_scale + self.pred_weight * pred_loss
        self._last_latent_loss_per_sample = (
            self._last_kl_per_sample * self.kl_scale
            + self.pred_weight * pred_loss_per_sample)

        return output, reconstruction, latent_loss, h_t, z_t, stats


@FUSION_LAYERS.register_module()
class CanvasDynamicsRSSMFusion(MotionAlignedRSSMFusion):
    """Motion-aligned RSSM + additive low-resolution dynamics canvas.

    Prereg (frozen): docs/canvas_dynamics_prereg_20261109.md. The dense
    MotionAligned path (deformable alignment, transition, prior, posterior,
    per-element-free-bits KL, decoder, output_proj + feat residual, state
    carry, publish_aligned_states) is reproduced ONE-TO-ONE below; with
    ``canvas_channels=0`` (the default) no canvas submodule exists and
    forward() delegates to the parent, so the canvas-off behaviour is
    bit-identical to ``MotionAlignedRSSMFusion``.

    With the canvas enabled, a stride-``canvas_stride`` canvas of
    ``canvas_channels`` channels (h_c, z_c) runs BESIDE the dense path:

    1. obs_summary = ConvStride2(e_t.detach()) — the canvas consumes the
       DETACHED encoding, so the encoder/backbone receive zero gradient
       from the whole canvas branch (prereg §3.1).
    2. obs-blind evolution: h_c^pre = CanvasCellH(align_canvas(z_c^{t-1}),
       h_c^{t-1}); the canvas align offset conv sees ONLY the canvas state
       (feat/e conditioning structurally excluded, prereg §3.2).
    3. Assimilation: z_c^t ~ posterior_canvas(cat[h_c^pre, obs_summary])
       with the mainline ``kl_loss`` reused on the canvas dims (per-element
       free_nats, kl_scale, min_std/init_std); h_c^post =
       CanvasCellA(obs_summary, h_c^pre).
    4. Same-frame predictor (no cross-frame buffer): e_c =
       predictor_canvas(cat[h_c^pre, mu_p_canvas(h_c^pre)]) is scored
       against the detached canvas residual
       r_c = obs_summary - align_canvas(obs_summary)
       (smooth_l1, per-sample mean, masked by ``sample_valid``). On the
       keep_pred_grad frame the whole forward runs under no_grad and the
       prediction path is rebuilt in-graph under torch.utils.checkpoint
       from the DETACHED canvas entry states (bufpred 9d818c6 pattern: the
       detached target is the reused main-pass tensor; the canvas predictor
       has no observation skip input by design). A live-graph frame scores
       its own same-frame prediction in-graph (this is what keeps
       ``stat_pred_loss`` non-zero at the current frame under BPTT0); a
       graph-less burn-in frame still runs the predictor (BN statistics
       parity) but scores nothing — pred_loss stays exactly 0.
    5. Write-back: out = out_dense + g * up_bilinear(lowpass_fixed(z_c^post))
       with a zero-initialised learnable gate g in R^canvas_channels and a
       FIXED depthwise Gaussian low-pass (register_buffer, sigma =
       kernel/3.6, normalised at build time). The add node does NOT detach
       feat (the detection gradient through the residual is the mainline
       path itself); z_c/g are not detached.
    6. invalid frames (sample_valid): canvas states do not update for
       invalid samples; an all-invalid sequence skips the write-back
       entirely (output = the dense parent output — explicit skip, no
       zero-content argument).
    7. publish_canvas_ctx=True publishes h_c^post.detach() as
       ``_sgcb_canvas`` for the detector's SGCB context injection
       (``set_sgcb_ctx(canvas_ctx=...)`` channel).

    Detector contract markers mirror BufferedPredictiveRSSMFusion: index 2
    is ``kl_scale * KL + pred_weight * pred`` (``rssm_index2_loss_key``),
    and ``accepts_sample_valid`` / ``accepts_keep_pred_grad`` are declared
    only when the canvas is ON (canvas-off keeps the exact parent
    contract).
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        latent_dim=None,
        hidden_dim=64,
        action_dim=2,
        kl_scale=1.0,
        free_nats=0.0,
        min_std=0.1,
        init_std=0.2,
        canvas_channels=0,
        canvas_stride=2,
        pred_weight=1.0,
        lowpass_kernel=9,
        publish_canvas_ctx=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        publish_aligned_states=False,
        init_cfg=None
    ):
        # canvas_channels <= 0 disables the canvas entirely: no canvas
        # submodule is built and forward() delegates to the parent
        # (bit-identical to MotionAlignedRSSMFusion). The run config turns
        # the canvas on explicitly (canvas_channels=128, stride 2).
        self.canvas_channels = int(canvas_channels)
        self.canvas_stride = int(canvas_stride)
        self.pred_weight = pred_weight
        self.lowpass_kernel = int(lowpass_kernel)
        self.publish_canvas_ctx = publish_canvas_ctx
        self._sgcb_canvas = None
        self.h_c_state = None
        self.z_c_state = None
        # Detector contracts (same markers as BufferedPredictiveRSSMFusion):
        # index 2 of forward() is kl_scale*KL + pred_weight*pred; the
        # sample-validity / keep_pred_grad kwargs are accepted only when the
        # canvas is ON so the canvas-off path keeps the parent signature.
        self.rssm_index2_loss_key = 'loss_rssm_latent'
        self.accepts_sample_valid = self.canvas_channels > 0
        self.accepts_keep_pred_grad = self.canvas_channels > 0

        # Parent builds the full dense path (encoder, transition, prior,
        # posterior, decoder, output_proj, alignment) and calls
        # init_weights(); canvas modules are built AFTER super().__init__()
        # to preserve the RNG stream of the dense path (same convention as
        # the balanced/inline/buffered predictor variants) — a same-seed
        # MotionAlignedRSSMFusion carries identical dense weights.
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            kl_scale=kl_scale,
            free_nats=free_nats,
            min_std=min_std,
            init_std=init_std,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            publish_aligned_states=publish_aligned_states,
            init_cfg=init_cfg,
        )

        if self.canvas_channels == 0:
            return

        # ------------------------------------------------------------------
        # Canvas submodules. Fixed build order (RNG-stream documentation):
        # obs_summary -> cell_history -> cell_assim -> canvas align ->
        # canvas prior/posterior -> predictor (pred_weight>0 only) ->
        # gate/lowpass.
        # ------------------------------------------------------------------
        # 1. observation summary: stride-2 conv on the DETACHED encoding.
        #    norm/act follow the parent cfg.
        self.canvas_obs_summary = ConvModule(
            self.latent_dim,
            self.canvas_channels,
            3,
            stride=self.canvas_stride,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
        # 2./3. two INDEPENDENT ConvGRU cells: state evolution (history) and
        # assimilation (same-frame observation update).
        self.canvas_cell_history = ConvGRUCell(
            input_dim=self.canvas_channels,
            hidden_dim=self.canvas_channels,
            kernel_size=kernel_size,
        )
        self.canvas_cell_assim = ConvGRUCell(
            input_dim=self.canvas_channels,
            hidden_dim=self.canvas_channels,
            kernel_size=kernel_size,
        )
        # align_canvas: the offset conv input is the canvas state ONLY
        # (obs-blind — feat/e conditioning is structurally impossible here).
        k2 = align_kernel_size * align_kernel_size
        canvas_offset_channels = 3 * align_deform_groups * k2
        self.canvas_align_offset_mask = nn.Conv2d(
            self.canvas_channels,
            canvas_offset_channels,
            kernel_size=align_kernel_size,
            padding=align_kernel_size // 2,
        )
        self.canvas_align_deform_conv = ModulatedDeformConv2d(
            in_channels=self.canvas_channels,
            out_channels=self.canvas_channels,
            kernel_size=align_kernel_size,
            padding=align_kernel_size // 2,
            deform_groups=align_deform_groups,
            bias=False,
        )
        # Canvas prior / posterior heads (mainline conv layout on the
        # canvas dims; logstd bias override in _init_canvas_weights).
        self.canvas_prior_mu = nn.Conv2d(
            self.canvas_channels, self.canvas_channels, 3, padding=1)
        self.canvas_prior_logstd = nn.Conv2d(
            self.canvas_channels, self.canvas_channels, 3, padding=1)
        self.canvas_posterior_mu = nn.Conv2d(
            2 * self.canvas_channels, self.canvas_channels, 3, padding=1)
        self.canvas_posterior_logstd = nn.Conv2d(
            2 * self.canvas_channels, self.canvas_channels, 3, padding=1)
        # Same-frame canvas-residual predictor, built only when used
        # (pred_weight > 0), AFTER the canvas state modules — RNG order.
        if self.pred_weight > 0:
            pred_in = 2 * self.canvas_channels
            self.canvas_predictor = nn.Sequential(
                ConvModule(
                    pred_in, hidden_dim, 3, padding=1,
                    norm_cfg=norm_cfg, act_cfg=act_cfg),
                ConvModule(
                    hidden_dim, self.canvas_channels, 3, padding=1,
                    act_cfg=None),
            )
            xavier_init(self.canvas_predictor[-1], distribution='uniform')
        # Additive write-back: zero-initialised per-channel gate (identity
        # at init — same precedent as the zero-init alignment warp) and the
        # FIXED depthwise Gaussian low-pass (buffer, not trained).
        self.canvas_gate = nn.Parameter(torch.zeros(self.canvas_channels))
        self.register_buffer(
            'canvas_lowpass_kernel',
            self._make_lowpass_kernel(
                self.lowpass_kernel, self.canvas_channels))
        # Overlay canvas init on top of the already-run parent init
        # (same pattern as MotionAlignedRSSMFusion._init_alignment_weights).
        self._init_canvas_weights()

    @staticmethod
    def _make_lowpass_kernel(kernel_size, channels):
        """Normalised 2D Gaussian depthwise kernel (C, 1, K, K), sigma = K/3.6."""
        sigma = kernel_size / 3.6
        ax = torch.arange(kernel_size, dtype=torch.float32)
        ax = ax - (kernel_size - 1) / 2.0
        g1d = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
        g2d = torch.outer(g1d, g1d)
        g2d = g2d / g2d.sum()
        return g2d.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)

    def _init_canvas_weights(self):
        """Canvas-side init: xavier heads, identity align warp, logstd bias.

        Mirrors the parent's dense init conventions (BEVRSSMTemporalFusion.
        init_weights + MotionAlignedRSSMFusion._init_alignment_weights) on
        the canvas modules. No-op when the canvas is disabled.
        """
        if getattr(self, 'canvas_prior_mu', None) is None:
            return
        for m in [self.canvas_prior_mu, self.canvas_prior_logstd,
                  self.canvas_posterior_mu, self.canvas_posterior_logstd]:
            if hasattr(m, 'weight'):
                xavier_init(m, distribution='uniform')
        for cell in [self.canvas_cell_history, self.canvas_cell_assim]:
            for conv in [cell.reset_conv, cell.update_conv,
                         cell.candidate_conv]:
                if hasattr(conv, 'weight'):
                    xavier_init(conv, distribution='uniform')
                if hasattr(conv, 'bias') and conv.bias is not None:
                    nn.init.uniform_(conv.bias, -0.1, 0.1)
        # identity warp at init: zero offsets keep every sampling point at
        # its input pixel; unsaturated mask (sigmoid(0)=.5) x centre tap 2
        # reproduces the parent alignment's identity convention.
        nn.init.constant_(self.canvas_align_offset_mask.weight, 0)
        nn.init.constant_(self.canvas_align_offset_mask.bias, 0)
        nn.init.constant_(self.canvas_align_deform_conv.weight, 0)
        centre = self.align_kernel_size // 2
        for channel in range(min(
                self.canvas_align_deform_conv.in_channels,
                self.canvas_align_deform_conv.out_channels)):
            self.canvas_align_deform_conv.weight.data[
                channel, channel, centre, centre] = 2.0
        # Canvas logstd bias: initial std = init_std (mainline convention).
        bias_val = self._logstd_bias_value()
        nn.init.constant_(self.canvas_prior_logstd.bias, bias_val)
        nn.init.constant_(self.canvas_posterior_logstd.bias, bias_val)

    def init_weights(self):
        """Parent init + canvas overlay (no-op while canvas modules are absent)."""
        super().init_weights()
        self._init_canvas_weights()

    def reset_state(self):
        """Reset recurrent state (dense via parent + canvas states)."""
        super().reset_state()
        self.h_c_state = None
        self.z_c_state = None

    def reset_for_samples(self, mask):
        """Zero the canvas state of specific samples (parent convention)."""
        super().reset_for_samples(mask)
        if self.canvas_channels == 0:
            return
        if self.h_c_state is not None and mask.any():
            keep = ~mask.to(
                device=self.h_c_state.device, dtype=torch.bool)
            keep = keep[:, None, None, None]
            self.h_c_state = torch.where(
                keep, self.h_c_state, torch.zeros_like(self.h_c_state))
            self.z_c_state = torch.where(
                keep, self.z_c_state, torch.zeros_like(self.z_c_state))

    # ------------------------------------------------------------------
    # canvas building blocks
    # ------------------------------------------------------------------
    def _canvas_align(self, state):
        """Deformable alignment of a canvas state, obs-blind by construction.

        Same warp template as the parent ``_deform_align`` except that the
        offset/mask conv consumes ONLY the canvas state — feat/e cannot
        condition the offsets (prereg §3.2 hard constraint).
        """
        offset_and_mask = self.canvas_align_offset_mask(state)
        k2 = self.align_kernel_size * self.align_kernel_size
        o1 = 2 * self.align_deform_groups * k2
        offset = offset_and_mask[:, :o1, :, :]
        mask = offset_and_mask[:, o1:, :, :].sigmoid()
        return self.canvas_align_deform_conv(state, offset, mask)

    def _canvas_prediction_path(self, h_c_prev, z_c_prev):
        """In-graph obs-blind prediction sub-path, executed under checkpoint.

        Recomputes canvas alignment / history cell / prior from the
        DETACHED canvas entry states and runs the predictor. No observation
        enters this path (input = cat[h_c^pre, mu_p(h_c^pre)]), so the
        predictor is blind to the scored frame by construction.
        """
        z_c_al = self._canvas_align(z_c_prev)
        h_c_pre = self.canvas_cell_history(z_c_al, h_c_prev)
        mu_p_c = self.canvas_prior_mu(h_c_pre)
        return self.canvas_predictor(torch.cat([h_c_pre, mu_p_c], dim=1))

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True, sample_valid=None,
                keep_pred_grad=False):
        """MotionAligned forward + additive canvas branch.

        With ``keep_pred_grad=True`` (detector sets it on the LAST burn-in
        frame) the whole frame runs under no_grad and the canvas prediction
        path is rebuilt in-graph inside ``_forward_impl`` under
        ``torch.utils.checkpoint`` (bufpred memory pattern).

        Returns:
            output, reconstruction, latent_loss, h_t, z_t, stats
        """
        if self.canvas_channels == 0:
            # Canvas OFF: exact parent code path. The detector never passes
            # sample_valid/keep_pred_grad here (accepts_* markers False),
            # matching MotionAlignedRSSMFusion's signature.
            return super().forward(
                feat, velocity, use_posterior, deterministic, detach_state)
        if keep_pred_grad and self.training and self.pred_weight > 0:
            with torch.no_grad():
                return self._forward_impl(
                    feat, velocity, use_posterior, deterministic,
                    detach_state, sample_valid, True)
        return self._forward_impl(
            feat, velocity, use_posterior, deterministic, detach_state,
            sample_valid, False)

    def _forward_impl(self, feat, velocity=None, use_posterior=True,
                      deterministic=True, detach_state=True,
                      sample_valid=None, keep_pred_grad=False):
        # Steps 0-6 and 7-9 below are the parent MotionAlignedRSSMFusion
        # forward verbatim (same ops, same order); the canvas branch only
        # ADDS computations between step 6 and step 7 and an additive term
        # at step 8, so the dense path stays bit-identical.
        B, C, H, W = feat.shape
        # Under a no_grad burn-in call with keep_pred_grad the input feat
        # arrives without a graph; detach is a no-op there but makes the
        # boundary explicit (bufpred convention).
        feat_in = feat.detach() if keep_pred_grad else feat

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat_in.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        # ---- dense state init -------------------------------------------
        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.channels, H, W)
                or self.h_state.device != feat_in.device
                or self.h_state.dtype != feat_in.dtype):
            self.h_state = torch.zeros(
                B, self.channels, H, W,
                device=feat_in.device, dtype=feat_in.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W,
                device=feat_in.device, dtype=feat_in.dtype)

        if sample_valid is None:
            sample_valid = feat_in.new_ones(B, dtype=torch.bool)
        else:
            if sample_valid.shape != (B,):
                raise ValueError(
                    'sample_valid must have one entry per batch sample: '
                    f'{tuple(sample_valid.shape)} vs {(B,)}')
            sample_valid = sample_valid.to(
                device=feat_in.device, dtype=torch.bool)

        # ---- motion-aware alignment of historical state (parent) --------
        h_aligned = self._deform_align(
            self.h_state, feat_in,
            self.align_h_offset_mask, self.align_h_deform_conv)
        if self.align_z_state:
            z_aligned = self._deform_align(
                self.z_state, feat_in,
                self.align_z_offset_mask, self.align_z_deform_conv)
        else:
            z_aligned = self.z_state
        if self.publish_aligned_states:
            self._sgcb_aligned = (h_aligned.detach(), z_aligned.detach())

        # ---- 1. dense transition -----------------------------------------
        if self.use_action:
            x = torch.cat([z_aligned, velocity_map], dim=1)
        else:
            x = z_aligned
        h_t = self.transition(x, h_aligned)

        # ---- 2. dense prior -----------------------------------------------
        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)

        # ---- 3. encode observation ----------------------------------------
        e_t = self.encoder(feat_in)

        # ---- 4. dense posterior -------------------------------------------
        mu_q = self.posterior_mu(torch.cat([h_t, e_t], dim=1))
        logstd_q = self.posterior_logstd(torch.cat([h_t, e_t], dim=1))

        # ---- 5. select z_t -------------------------------------------------
        if use_posterior:
            z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)
        else:
            z_t = mu_p if deterministic else self.sample(mu_p, logstd_p)

        # ---- 6. dense KL ----------------------------------------------------
        kl_dense, stats = self.kl_loss(mu_q, logstd_q, mu_p, logstd_p)
        # Capture the DENSE per-sample view BEFORE the canvas kl_loss call
        # below overwrites self._last_kl_per_sample.
        kl_dense_per_sample = self._last_kl_per_sample

        # ==================================================================
        # canvas branch (additive; consumes e_t.detach() / canvas states
        # only — encoder gradient from the canvas is structurally zero)
        # ==================================================================
        obs_summary = self.canvas_obs_summary(e_t.detach())
        B_c, C_c, Hc, Wc = obs_summary.shape

        # ---- canvas state init --------------------------------------------
        if (self.h_c_state is None
                or tuple(self.h_c_state.shape) != (B_c, C_c, Hc, Wc)
                or self.h_c_state.device != obs_summary.device
                or self.h_c_state.dtype != obs_summary.dtype):
            self.h_c_state = torch.zeros(
                B_c, C_c, Hc, Wc,
                device=obs_summary.device, dtype=obs_summary.dtype)
            self.z_c_state = torch.zeros(
                B_c, C_c, Hc, Wc,
                device=obs_summary.device, dtype=obs_summary.dtype)

        # ---- obs-blind state evolution (align offset from canvas only) ----
        z_c_aligned = self._canvas_align(self.z_c_state)
        h_c_pre = self.canvas_cell_history(z_c_aligned, self.h_c_state)

        # ---- canvas prior ---------------------------------------------------
        mu_p_c = self.canvas_prior_mu(h_c_pre)
        logstd_p_c = self.canvas_prior_logstd(h_c_pre)

        # ---- canvas posterior (assimilation) --------------------------------
        mu_q_c = self.canvas_posterior_mu(
            torch.cat([h_c_pre, obs_summary], dim=1))
        logstd_q_c = self.canvas_posterior_logstd(
            torch.cat([h_c_pre, obs_summary], dim=1))

        # ---- select z_c (parent sample semantics; sample_valid masks the
        #      STATE update below, matching the reset_for_samples convention)
        if use_posterior:
            z_c_post = (mu_q_c if deterministic
                        else self.sample(mu_q_c, logstd_q_c))
        else:
            z_c_post = (mu_p_c if deterministic
                        else self.sample(mu_p_c, logstd_p_c))

        # ---- canvas KL: mainline kl_loss reused on the canvas dims ---------
        kl_canvas, canvas_stats = self.kl_loss(
            mu_q_c, logstd_q_c, mu_p_c, logstd_p_c)
        for key, value in canvas_stats.items():
            stats['stat_canvas_' + key[len('stat_'):]] = value

        # ---- invalid frames: canvas state does not update -------------------
        valid = sample_valid.view(-1, 1, 1, 1)
        h_c_post = self.canvas_cell_assim(obs_summary, h_c_pre)
        h_c_post = torch.where(valid, h_c_post, self.h_c_state)
        z_c_post = torch.where(valid, z_c_post, self.z_c_state)

        # ---- same-frame canvas-residual prediction (training only) ----------
        pred_loss = obs_summary.new_zeros(())
        pred_loss_per_sample = obs_summary.new_zeros(B_c)
        if self.training and self.pred_weight > 0:
            # Residual target: the current canvas summary warped by the
            # model's own canvas alignment (common map cancels). Detached —
            # the target never back-props into the current frame's
            # obs_summary/alignment (bufpred target convention). This is
            # also the reused main-pass tensor for the checkpointed path.
            obs_summary_aligned = self._canvas_align(obs_summary)
            residual_target = (obs_summary - obs_summary_aligned).detach()
            if keep_pred_grad:
                # Whole frame under no_grad: rebuild the obs-blind
                # prediction path AND its same-frame score in-graph from
                # the DETACHED canvas entry states (the smooth_l1 must sit
                # inside enable_grad too, or the loss would be a
                # graph-less constant). Between forward and backward only
                # the state inputs are retained; align/cell/prior/predictor
                # activations are recomputed at backward time. (The
                # predictor BN re-updates its running stats on the
                # recompute — accepted checkpoint+BN precedent, bufpred.)
                with torch.enable_grad():
                    e_c = torch.utils.checkpoint.checkpoint(
                        self._canvas_prediction_path,
                        self.h_c_state.detach(), self.z_c_state.detach(),
                        use_reentrant=False)
                    pred_raw = F.smooth_l1_loss(
                        e_c, residual_target, reduction='none')
                    pred_raw = pred_raw.flatten(1).mean(dim=1)
                    pred_loss_per_sample = torch.where(
                        sample_valid, pred_raw, torch.zeros_like(pred_raw))
                    if sample_valid.any():
                        pred_loss = pred_loss_per_sample[sample_valid].mean()
            elif torch.is_grad_enabled():
                # Live-graph frame (current frame / BPTT fold frame): the
                # same-frame prediction is scored IN-GRAPH. h_c^pre derives
                # from the detached canvas entry states only, so the
                # gradient reaches exclusively canvas modules and
                # stat_pred_loss stays non-zero at the current frame.
                pred_raw = F.smooth_l1_loss(
                    self.canvas_predictor(
                        torch.cat([h_c_pre, mu_p_c], dim=1)),
                    residual_target, reduction='none')
                pred_raw = pred_raw.flatten(1).mean(dim=1)
                pred_loss_per_sample = torch.where(
                    sample_valid, pred_raw, torch.zeros_like(pred_raw))
                if sample_valid.any():
                    pred_loss = pred_loss_per_sample[sample_valid].mean()
            else:
                # Graph-less burn-in frame: the predictor still runs (BN
                # statistics parity with the live frames) but nothing
                # gradient-bearing is scored — pred_loss stays exactly 0
                # (bufpred convention for graph-less buffers).
                with torch.no_grad():
                    self.canvas_predictor(
                        torch.cat([h_c_pre, mu_p_c], dim=1))

        stats['stat_pred_loss'] = pred_loss.detach()
        stats['stat_kl_scaled_mean'] = (
            (kl_dense + kl_canvas).detach() * self.kl_scale)
        stats['stat_pred_weighted_mean'] = (
            pred_loss.detach() * self.pred_weight)

        # ---- write-back: fixed low-pass + bilinear upsample + zero-init gate
        # Source = h_c^post (M3's explicit consumer statement: "供写回和
        # SGCB 上下文消费"). z_c^post keeps the KL branch only. This also
        # gives cell_assim its sole in-graph gradient consumer (BPTT0:
        # state carry and ctx publish are detached), so every canvas param
        # trains and find_unused_parameters=False stays viable.
        canvas_writeback = None
        if sample_valid.any():
            lowpassed = F.conv2d(
                h_c_post, self.canvas_lowpass_kernel,
                padding=self.lowpass_kernel // 2, groups=self.canvas_channels)
            gated = self.canvas_gate.view(1, -1, 1, 1) * F.interpolate(
                lowpassed, size=(H, W), mode='bilinear',
                align_corners=False)
            if self.channels == self.canvas_channels:
                canvas_writeback = gated
            else:
                # SPEC GAP (ruled by the coordinator, prereg addendum 1):
                # the frozen canvas is 128ch while the dense output is
                # 256ch, so the gated field cannot broadcast literally.
                # No learnable layer is allowed ("可学习仅 g"), so the
                # gated field is shared across the
                # out_channels/canvas_channels channel groups (canvas
                # channel k drives output channels k, k+128, ...). Every
                # frozen quantity is preserved (128ch canvas, g in R^128
                # zero-init, fixed low-pass, band-limited field, g=0
                # identity).
                assert self.channels % self.canvas_channels == 0, (
                    'canvas write-back needs out_channels divisible by '
                    'canvas_channels')
                canvas_writeback = gated.repeat(
                    1, self.channels // self.canvas_channels, 1, 1)

        # ---- publish canvas ctx (SGCB channel, mirrors _sgcb_aligned) -------
        if self.publish_canvas_ctx:
            self._sgcb_canvas = h_c_post.detach()

        # ---- store canvas state (carry semantics = parent detach_state) -----
        if detach_state:
            self.h_c_state = h_c_post.detach()
            self.z_c_state = z_c_post.detach()
        else:
            self.h_c_state = h_c_post
            self.z_c_state = z_c_post
        # ==================================================================

        # ---- 7. reconstruction (parent, verbatim) ---------------------------
        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))

        # ---- 8. output: parent residual + additive canvas write-back --------
        output = self.output_proj(z_t)
        output = output + feat_in
        if canvas_writeback is not None:
            output = output + canvas_writeback

        # ---- 9. store dense state (parent, verbatim) -------------------------
        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        # kl_scale gates BOTH KLs (dense + canvas share the ramp);
        # the prediction loss is NOT gated — active from step 1.
        # On the keep_pred_grad frame the composition MUST run under
        # enable_grad: the ambient no_grad would strip the graph from the
        # freshly rebuilt prediction term (ops under no_grad never produce
        # requires-grad results), killing the checkpointed gradient path.
        if keep_pred_grad and self.training and self.pred_weight > 0:
            with torch.enable_grad():
                latent_loss = (
                    (kl_dense + kl_canvas) * self.kl_scale
                    + self.pred_weight * pred_loss)
                self._last_latent_loss_per_sample = (
                    (kl_dense_per_sample + self._last_kl_per_sample)
                    * self.kl_scale
                    + self.pred_weight * pred_loss_per_sample)
        else:
            latent_loss = (
                (kl_dense + kl_canvas) * self.kl_scale
                + self.pred_weight * pred_loss)
            self._last_latent_loss_per_sample = (
                (kl_dense_per_sample + self._last_kl_per_sample) * self.kl_scale
                + self.pred_weight * pred_loss_per_sample)

        return output, reconstruction, latent_loss, h_t, z_t, stats


@FUSION_LAYERS.register_module()
class DeterministicMotionAlignedLatentFusion(MotionAlignedRSSMFusion):
    """Motion-aligned recurrent fusion with a deterministic latent state.

    Keeps the same recurrent backbone as MotionAlignedRSSMFusion (h/z state,
    deformable h/z alignment, encoder, ConvGRU transition, posterior_mu,
    decoder/reconstruction branch, and output_proj + residual feat).
    Removes the stochastic components: prior_mu, prior_logstd,
    posterior_logstd, sampling, and the KL loss. Training and inference always
    use z_t = posterior_mu([h_t, e_t]).
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        latent_dim=None,
        hidden_dim=128,
        action_dim=0,
        posterior_noise_std=0.0,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        init_cfg=None
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            kl_scale=1.0,
            free_nats=0.0,
            min_std=0.1,
            init_std=0.2,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            init_cfg=init_cfg
        )
        self.posterior_noise_std = posterior_noise_std

        # Unregister the stochastic branches. The parent constructor created
        # them in the standard RSSM layout; this class never touches them.
        self.prior_mu = None
        self.prior_logstd = None
        self.posterior_logstd = None

    def init_weights(self):
        """Init shared recurrent modules once, then only alignment on rebuilds.

        The parent constructor calls this method before the stochastic
        branches are unregistered. `build_model` calls it again after the
        removal, so the second pass must not touch the now-None prior layers.
        """
        if self.prior_mu is not None:
            super().init_weights()
        else:
            self._init_alignment_weights()

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True):
        B, C, H, W = feat.shape

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.h_dim, H, W)
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = torch.zeros(
                B, self.h_dim, H, W, device=feat.device, dtype=feat.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W, device=feat.device, dtype=feat.dtype)

        h_aligned = self._deform_align(
            self.h_state, feat,
            self.align_h_offset_mask, self.align_h_deform_conv)
        if self.align_z_state:
            z_aligned = self._deform_align(
                self.z_state, feat,
                self.align_z_offset_mask, self.align_z_deform_conv)
        else:
            z_aligned = self.z_state

        if self.use_action:
            x = torch.cat([z_aligned, velocity_map], dim=1)
        else:
            x = z_aligned
        h_t = self.transition(x, h_aligned)

        e_t = self.encoder(feat)
        z_mu = self.posterior_mu(torch.cat([h_t, e_t], dim=1))
        if not deterministic and self.posterior_noise_std > 0:
            z_t = z_mu + self.posterior_noise_std * torch.randn_like(z_mu)
        else:
            z_t = z_mu

        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))
        output = self.output_proj(z_t)
        output = output + feat

        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        return output, reconstruction, None, h_t, z_t, None


@FUSION_LAYERS.register_module()
class FixedNoisePosteriorLatentFusion(DeterministicMotionAlignedLatentFusion):
    """Posterior fusion with fixed Gaussian noise during training.

    Keeps the recurrent backbone (h/z state, deformable alignment, encoder,
    ConvGRU transition, posterior_mu, decoder/reconstruction, and output_proj +
    residual feat) and removes prior/prior_logstd/posterior_logstd/sampling/KL.
    Training draws z_t = posterior_mu + posterior_noise_std * N(0, I);
    inference uses z_t = posterior_mu.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('posterior_noise_std', 0.1)
        super().__init__(*args, **kwargs)


@FUSION_LAYERS.register_module()
class PosteriorOnlyLearnableStdLatentFusion(MotionAlignedRSSMFusion):
    """Posterior-only latent fusion with a learnable conditional std.

    Keeps the same recurrent backbone as Deterministic/FixedNoise (h/z state,
    deformable h/z alignment, encoder, ConvGRU transition, posterior_mu,
    decoder/reconstruction, and output_proj + residual feat) while removing
    prior_mu, prior_logstd, and the KL loss. Training samples
    z_t = posterior_mu + eps * posterior_std; inference uses z_t = posterior_mu.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        latent_dim=None,
        hidden_dim=128,
        action_dim=0,
        min_std=0.1,
        init_std=0.2,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        init_cfg=None
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            kl_scale=1.0,
            free_nats=0.0,
            min_std=min_std,
            init_std=init_std,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            init_cfg=init_cfg
        )

        # Unregister the prior-only branches. posterior_logstd is kept and
        # remains initialized by the same parent path as Deterministic/FixedNoise.
        self.prior_mu = None
        self.prior_logstd = None

    def init_weights(self):
        """First pass initializes the full parent; later rebuilds only alignment."""
        if self.prior_mu is not None:
            super().init_weights()
        else:
            self._init_alignment_weights()

    def _posterior_std_stats(self, logstd, max_samples=65536):
        """Estimate posterior std statistics from a deterministic subsample."""
        with torch.no_grad():
            flat = logstd.detach().flatten()

            if flat.numel() > max_samples:
                step = (flat.numel() + max_samples - 1) // max_samples
                flat = flat[::step][:max_samples]

            std = torch.exp(self._constrained_logstd(flat.float()))
            quantiles = torch.quantile(
                std,
                std.new_tensor([0.1, 0.5, 0.9]),
            )

            std_mean = std.mean()
            return dict(
                stat_posterior_std=std_mean,
                stat_posterior_std_mean=std_mean,
                stat_posterior_std_std=std.std(),
                stat_posterior_std_p10=quantiles[0],
                stat_posterior_std_p50=quantiles[1],
                stat_posterior_std_p90=quantiles[2],
            )

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True):
        B, C, H, W = feat.shape

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.h_dim, H, W)
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = torch.zeros(
                B, self.h_dim, H, W, device=feat.device, dtype=feat.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W, device=feat.device, dtype=feat.dtype)

        h_aligned = self._deform_align(
            self.h_state, feat,
            self.align_h_offset_mask, self.align_h_deform_conv)
        if self.align_z_state:
            z_aligned = self._deform_align(
                self.z_state, feat,
                self.align_z_offset_mask, self.align_z_deform_conv)
        else:
            z_aligned = self.z_state

        if self.use_action:
            x = torch.cat([z_aligned, velocity_map], dim=1)
        else:
            x = z_aligned
        h_t = self.transition(x, h_aligned)

        e_t = self.encoder(feat)
        mu_q = self.posterior_mu(torch.cat([h_t, e_t], dim=1))
        logstd_q = self.posterior_logstd(torch.cat([h_t, e_t], dim=1))
        z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)
        stats = self._posterior_std_stats(logstd_q)

        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))
        output = self.output_proj(z_t)
        output = output + feat

        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        return output, reconstruction, None, h_t, z_t, stats


@FUSION_LAYERS.register_module()
class LowDimFutureConsistentLatentFusion(BaseModule):
    """Low-dimensional latent fusion with an exclusive next-frame task.

    The previous full-resolution RSSM used a pixel-wise 256-channel posterior
    that could be reconstructed from ``feat``/``h_t``.  Counterfactual
    diagnostics showed that replacing ``z_t`` with another sample's posterior
    mean changed the 3D-head output by only a few percent.

    This variant removes that redundancy:

    1. z is pooled to a small spatial grid (or a global vector);
    2. z modulates the recurrent state with residual FiLM plus a gate;
    3. during training z must predict the raw next-frame BEV feature.

    Two elements of the standard RSSM layout are required for z to stay
    informative and are kept here:

    * ``p(z_t | h_t)`` and ``q(z_t | h_t, e_t)``: the prior is a prediction
      from the deterministic state, the posterior corrects it with the current
      observation. Conditioning on ``z_prev`` instead would make the
      recurrence a pure z -> z chain and take ``h_t`` off the latent path.
    * an observation likelihood: ``decoder(h_t, z_t)`` reconstructs a pooled,
      normalized view of the current BEV feature. This is the only term that
      anchors ``z_t`` to the current observation; without it, free-bits can
      clamp the whole KL term and leave z with no gradient that requires it to
      carry observation information.

    The reconstruction is folded into the primary objective at index 2 with
    ``recon_loss_weight`` (index 1 stays ``None`` so the detector's legacy
    reconstruction path is untouched); ``stat_recon_mse`` exposes it for
    logging.

    The detector-facing six-tuple and state-reset interface are unchanged.
    """

    def __init__(
        self,
        in_channels,
        out_channels=None,
        latent_dim=32,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=0.0,
        min_std=0.1,
        init_std=0.2,
        latent_pool='adaptive',
        latent_size=(16, 16),
        predict_future_channels=None,
        future_loss_weight=0.1,
        recon_loss_weight=0.1,
        discr_loss_weight=0.0,
        discr_margin=0.2,
        recon_target_mode='current',
        recon_input_mode='state_latent',
        direct_correction_readout=False,
        readout_mode='film',
        posterior_obs_mode='l2',
        posterior_obs_scale=0.1,
        z_proj_init='small',
        posterior_struct='standard',
        obs_pred_loss_weight=0.05,
        z_prev_normalize=True,
        latent_object_loss_weight=0.0,
        num_object_classes=4,
        object_head_hidden_dim=64,
        object_min_radius=1,
        modulation_scale=0.1,
        gate_init_bias=-1.0,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        init_cfg=None,
    ):
        super().__init__(init_cfg)

        if out_channels is not None and out_channels != in_channels:
            raise ValueError(
                'LowDimFutureConsistentLatentFusion keeps the BEV channel '
                'count unchanged; use output_proj modulation instead of '
                'changing out_channels.')
        if latent_pool not in ('adaptive', 'global'):
            raise ValueError("latent_pool must be 'adaptive' or 'global'")

        self.channels = in_channels
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.use_action = action_dim > 0
        self.kl_scale = kl_scale
        self.free_nats = free_nats
        self.min_std = min_std
        self.min_logstd = math.log(min_std)
        self.init_std = init_std
        self.latent_pool = latent_pool
        self.latent_size = tuple(latent_size)
        self.predict_future_channels = (
            in_channels if predict_future_channels is None
            else predict_future_channels
        )
        self.future_loss_weight = future_loss_weight
        self.recon_loss_weight = recon_loss_weight
        if discr_loss_weight < 0:
            raise ValueError('discr_loss_weight must be >= 0')
        if discr_margin < 0:
            raise ValueError('discr_margin must be >= 0')
        self.discr_loss_weight = discr_loss_weight
        self.discr_margin = discr_margin
        if recon_target_mode not in ('current', 'temporal_delta'):
            raise ValueError(
                "recon_target_mode must be 'current' or 'temporal_delta'")
        if recon_input_mode not in ('state_latent', 'posterior_correction'):
            raise ValueError(
                "recon_input_mode must be 'state_latent' or "
                "'posterior_correction'")
        self.recon_target_mode = recon_target_mode
        self.recon_input_mode = recon_input_mode
        self.direct_correction_readout = direct_correction_readout
        if readout_mode not in ('film', 'spatial'):
            raise ValueError("readout_mode must be 'film' or 'spatial'")
        if readout_mode == 'spatial' and latent_pool == 'global':
            # The spatial readout exists to stop the correction being crushed
            # into a global vector; a global pool defeats that.
            raise ValueError(
                "readout_mode='spatial' requires latent_pool='adaptive'")
        self.readout_mode = readout_mode
        if posterior_obs_mode not in ('l2', 'scaled_raw'):
            raise ValueError(
                "posterior_obs_mode must be 'l2' or 'scaled_raw'")
        if posterior_obs_scale <= 0:
            raise ValueError('posterior_obs_scale must be > 0')
        self.posterior_obs_mode = posterior_obs_mode
        self.posterior_obs_scale = posterior_obs_scale
        if z_proj_init not in ('small', 'xavier'):
            raise ValueError("z_proj_init must be 'small' or 'xavier'")
        if z_proj_init == 'xavier' and readout_mode != 'spatial':
            raise ValueError(
                "z_proj_init='xavier' requires readout_mode='spatial'")
        self.z_proj_init = z_proj_init
        if posterior_struct not in ('standard', 'innovation'):
            raise ValueError(
                "posterior_struct must be 'standard' or 'innovation'")
        if obs_pred_loss_weight < 0:
            raise ValueError('obs_pred_loss_weight must be >= 0')
        self.posterior_struct = posterior_struct
        self.obs_pred_loss_weight = obs_pred_loss_weight
        if not isinstance(z_prev_normalize, bool):
            raise ValueError('z_prev_normalize must be a bool')
        # Route-B ep6 ablation switch. `normalize` reproduces the route-B and
        # every earlier lowdim run bit-for-bit; `raw` feeds the pooled previous
        # latent to the GRU unnormalized so its magnitude survives the
        # recurrence. Only the scale is at stake: both branches keep the
        # channel-wise direction.
        self.z_prev_normalize = z_prev_normalize
        if latent_object_loss_weight < 0:
            raise ValueError('latent_object_loss_weight must be >= 0')
        if num_object_classes < 1:
            raise ValueError('num_object_classes must be >= 1')
        if object_head_hidden_dim < 1:
            raise ValueError('object_head_hidden_dim must be >= 1')
        if object_min_radius < 0:
            raise ValueError('object_min_radius must be >= 0')
        # Route-C object-centric supervision. The auxiliary head consumes
        # only `posterior_correction`, so it cannot borrow the recurrent state
        # or the pooled observation and call that object evidence. It is
        # built unconditionally so a config can toggle the weight without
        # changing the state-dict layout; inference drops the branch entirely.
        self.latent_object_loss_weight = latent_object_loss_weight
        self.num_object_classes = num_object_classes
        self.object_head_hidden_dim = object_head_hidden_dim
        self.object_min_radius = object_min_radius
        if self.recon_loss_weight > 0 and (
                self.latent_pool == 'global' or min(self.latent_size) < 2):
            # The recon target is standardized across each sample, so a 1x1
            # grid collapses to a constant and would be trivially predictable.
            raise ValueError(
                'reconstruction needs a spatial latent target; use '
                "latent_pool='adaptive' with latent_size >= 2 in both dims")
        self.modulation_scale = modulation_scale
        self.gate_init_bias = gate_init_bias
        self.use_future_consistency = (
            self.predict_future_channels > 0 and self.future_loss_weight > 0)
        # Tells the detector that index 2 of the forward tuple is the complete
        # per-frame objective (KL + future consistency) rather than a bare KL
        # term that still needs the reconstruction loss paired with it.
        self.latent_loss_is_primary = True

        self.encoder = nn.Sequential(
            ConvModule(
                in_channels,
                hidden_dim,
                3,
                padding=1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
            ),
            ConvModule(
                hidden_dim,
                latent_dim,
                3,
                padding=1,
                norm_cfg=None,
                act_cfg=None,
            ),
        )
        self.latent_gru = ConvGRUCell(
            input_dim=latent_dim + (action_dim if self.use_action else 0),
            hidden_dim=latent_dim,
            kernel_size=3,
        )

        self.prior_mu = nn.Conv2d(latent_dim, latent_dim, 3, padding=1)
        self.prior_logstd = nn.Conv2d(latent_dim, latent_dim, 3, padding=1)
        self.posterior_mu = nn.Conv2d(
            2 * latent_dim, latent_dim, 3, padding=1)
        self.posterior_logstd = nn.Conv2d(
            2 * latent_dim, latent_dim, 3, padding=1)
        if self.posterior_struct == 'innovation':
            # Kalman-style predict/correct split: `obs_prior` predicts the
            # observation encoding from the deterministic state alone, and the
            # posterior head is re-interpreted as a *delta* on top of mu_p
            # (see forward). Only trained by the observation-prediction loss.
            self.obs_prior = nn.Conv2d(
                latent_dim, latent_dim, 3, padding=1)
        else:
            self.obs_prior = None

        decoder_in_channels = (
            2 * latent_dim
            if self.recon_input_mode == 'state_latent'
            else latent_dim
        )
        self.decoder = nn.Sequential(
            ConvModule(
                decoder_in_channels,
                hidden_dim,
                3,
                padding=1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
            ),
            nn.Conv2d(hidden_dim, in_channels, 3, padding=1),
        )

        if self.readout_mode == 'spatial':
            # Both streams are projected at the latent grid and only then
            # upsampled, so the correction keeps its 16x16 spatial structure
            # all the way to the detector instead of being average-pooled into
            # a global vector and re-broadcast through a scalar gate.
            self.h_proj = nn.Conv2d(latent_dim, in_channels, 1)
            self.z_proj = nn.Conv2d(latent_dim, in_channels, 1)
            self.film_proj = None
            self.gate_proj = None
            self.output_proj = None
            self.correction_output_proj = None
        else:
            self.h_proj = None
            self.z_proj = None
            self.film_proj = nn.Linear(latent_dim, 2 * latent_dim)
            self.gate_proj = nn.Linear(2 * latent_dim, latent_dim)
            self.output_proj = nn.Conv2d(latent_dim, in_channels, 1)
            self.correction_output_proj = (
                nn.Conv2d(latent_dim, in_channels, 1)
                if self.direct_correction_readout else None
            )

        if self.use_future_consistency:
            self.prior_future = nn.Conv2d(
                latent_dim, 1, 1)
            self.posterior_future = nn.Conv2d(
                latent_dim, 1, 1)
        else:
            self.prior_future = None
            self.posterior_future = None

        # Route-C auxiliary branch: correction -> class center heatmap. Kept
        # off the detection path (the forward output never reads it) so
        # removing it at inference is free.
        self.object_head = nn.Sequential(
            nn.Conv2d(
                latent_dim, object_head_hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(object_head_hidden_dim, num_object_classes, 1),
        )

        if self.latent_pool == 'adaptive':
            self.latent_pool_layer = nn.AdaptiveAvgPool2d(self.latent_size)
        else:
            self.latent_pool_layer = nn.AdaptiveAvgPool2d(1)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        if self.use_future_consistency:
            self.future_target_pool = nn.AdaptiveAvgPool2d(self.latent_size)

        self.h_state = None
        self.z_state = None
        # Prediction made at frame t, consumed at frame t+1 against that
        # frame's BEV. Holding it across the two calls is what makes the
        # exclusive task forward-looking instead of a copy of the input.
        self.pending_future_pred = None
        self.pending_future_valid = None
        self.prev_recon_target = None
        self.prev_recon_valid = None
        # Set by the detector for the current frame only; history frames must
        # not contribute object supervision (their GT is not the prediction
        # target of the current correction).
        self.current_object_target = None
        self.init_weights()

    def init_weights(self):
        super().init_weights()
        xavier_modules = [
            self.prior_mu,
            self.prior_logstd,
            self.posterior_mu,
            self.posterior_logstd,
            self.decoder[0].conv,
            self.decoder[1],
        ]
        if self.readout_mode == 'spatial':
            xavier_modules += [self.h_proj, self.z_proj]
        else:
            xavier_modules += [
                self.film_proj, self.gate_proj, self.output_proj]
        if self.obs_prior is not None:
            xavier_modules.append(self.obs_prior)
        for module in xavier_modules:
            xavier_init(module, distribution='uniform')
        if self.correction_output_proj is not None:
            xavier_init(
                self.correction_output_proj, distribution='uniform')
        for module in (
            self.latent_gru.reset_conv,
            self.latent_gru.update_conv,
            self.latent_gru.candidate_conv,
        ):
            xavier_init(module, distribution='uniform')
            if module.bias is not None:
                nn.init.uniform_(module.bias, -0.1, 0.1)
        bias_value = self.min_logstd + math.log(
            self.init_std / self.min_std - 1.0)
        nn.init.constant_(self.prior_logstd.bias, bias_value)
        nn.init.constant_(self.posterior_logstd.bias, bias_value)
        if self.readout_mode == 'spatial':
            # h_proj stays small so the detection residual starts near
            # identity. z_proj follows `z_proj_init`: 'small' keeps the
            # historical std=0.01, 'xavier' restores the same scale the other
            # 1x1/3x3 projections in this class receive (for a 32->256 1x1
            # this is ~8-10x larger than std=0.01).
            nn.init.normal_(self.h_proj.weight, std=0.01)
            nn.init.zeros_(self.h_proj.bias)
            if self.z_proj_init == 'xavier':
                xavier_init(self.z_proj, distribution='uniform')
                nn.init.zeros_(self.z_proj.bias)
            else:
                nn.init.normal_(self.z_proj.weight, std=0.01)
                nn.init.zeros_(self.z_proj.bias)
        else:
            nn.init.zeros_(self.film_proj.bias)
            nn.init.zeros_(self.gate_proj.bias)
            self.gate_proj.bias.data.fill_(self.gate_init_bias)
            # Keep the detection residual near identity at init, while
            # retaining a non-zero gradient path from the low-dimensional
            # latent.
            nn.init.normal_(self.output_proj.weight, std=0.01)
            nn.init.zeros_(self.output_proj.bias)
            if self.correction_output_proj is not None:
                nn.init.normal_(self.correction_output_proj.weight, std=0.01)
                nn.init.zeros_(self.correction_output_proj.bias)
        if self.use_future_consistency:
            xavier_init(self.prior_future, distribution='uniform')
            xavier_init(self.posterior_future, distribution='uniform')
        # Initialised last so adding the route-C branch does not shift the
        # RNG consumption (and therefore the weights) of any pre-existing
        # module, keeping old checkpoints and ablations bit-comparable.
        xavier_init(self.object_head[0], distribution='uniform')
        xavier_init(self.object_head[2], distribution='uniform')
        # CenterNet init: start at low objectness so the focal term does not
        # open with a huge negative-gradient spike on background pixels.
        nn.init.constant_(self.object_head[2].bias, -2.19)

    def reset_state(self):
        self.h_state = None
        self.z_state = None
        self.pending_future_pred = None
        self.pending_future_valid = None
        self.prev_recon_target = None
        self.prev_recon_valid = None
        self.current_object_target = None

    def set_current_object_target(self, target):
        """Attach the current-frame objectness heatmap for route-C training.

        ``target`` is ``(B, num_object_classes, H, W)`` on any device; it is
        moved to the fusion device at loss time. The detector must call this
        immediately before the current-frame forward and clear it afterwards
        (``reset_state`` also clears it) so history frames never train the
        auxiliary head against the wrong frame's GT.
        """
        if target is None:
            self.current_object_target = None
            return
        if target.dim() != 4:
            raise ValueError(
                'object target must be (B, C, H, W), got shape '
                f'{tuple(target.shape)}')
        if target.shape[1] != self.num_object_classes:
            raise ValueError(
                'object target channel mismatch: expected '
                f'{self.num_object_classes}, got {target.shape[1]}')
        self.current_object_target = target

    def reset_for_samples(self, mask):
        if mask.any() and self.h_state is not None:
            keep = ~mask
            self.h_state = torch.where(
                keep[:, None, None, None], self.h_state,
                torch.zeros_like(self.h_state))
            self.z_state = torch.where(
                keep[:, None, None, None], self.z_state,
                torch.zeros_like(self.z_state))
            if self.pending_future_valid is not None:
                # Invalid samples must be dropped from the next frame's
                # future-consistency mean instead of being scored against a
                # stale target.
                self.pending_future_valid = self.pending_future_valid & keep
            if self.prev_recon_valid is not None:
                self.prev_recon_valid = self.prev_recon_valid & keep

    def _pool_latent(self, value):
        return self.latent_pool_layer(value)

    def _normalized_recon_target(self, feat):
        target = self._pool_latent(feat).detach()
        target_mean = target.mean(dim=(1, 2, 3), keepdim=True)
        target_std = target.std(
            dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
        return (target - target_mean) / target_std

    def _posterior_observation(self, e_pooled_raw):
        """Prepare the observation encoding fed to the posterior.

        ``l2`` is the historical behaviour: per-sample channel-wise L2
        normalization. Its denominator is dominated by the batch-common
        component (measured: 1.90 RMS common vs 0.53 sample-specific), so it
        divides away most of the sample identity along with the scale.

        ``scaled_raw`` applies one global scalar instead. A single shared
        factor rescales the magnitude without touching the relative
        differences between samples, which is what the probes showed is being
        lost.
        """
        if self.posterior_obs_mode == 'scaled_raw':
            return e_pooled_raw * self.posterior_obs_scale
        return F.normalize(e_pooled_raw, dim=1)

    def _constrained_logstd(self, logstd):
        logstd = self.min_logstd + F.softplus(logstd - self.min_logstd)
        return _bound_logstd_upper_soft(logstd, max_value=0.0)

    def _object_heatmap_loss(self, posterior_correction):
        """CenterNet focal loss on the correction-derived class heatmap.

        The head is fed ``posterior_correction`` only: allowing it to see
        ``h_t`` would let the recurrent state solve the target and remove the
        pressure on the correction. Returns ``(loss, recall, num_pos)``; the
        loss is a zero scalar when disabled or when no current-frame target
        was attached so the objective stays exactly unchanged in that case.
        Returns ``(loss, hit1, num_pos, thr50)``, where ``hit1`` is the
        per-occupied-channel argmax hit rate and ``thr50`` is the fraction of
        GT centres whose probability exceeds 0.5.
        """
        zero = torch.zeros(
            (), device=posterior_correction.device,
            dtype=posterior_correction.dtype)
        if (not self.training or self.latent_object_loss_weight <= 0
                or self.current_object_target is None):
            return zero, zero, zero, zero
        target = self.current_object_target.to(
            device=posterior_correction.device, dtype=torch.float32)
        if target.shape[0] != posterior_correction.shape[0]:
            raise ValueError(
                'object target batch mismatch: expected '
                f'{posterior_correction.shape[0]}, got {target.shape[0]}')
        if target.shape[-2:] != posterior_correction.shape[-2:]:
            raise ValueError(
                'object target spatial mismatch: expected '
                f'{tuple(posterior_correction.shape[-2:])}, got '
                f'{tuple(target.shape[-2:])}')
        # The head emits logits and the loss is evaluated in logit space.
        # `logsigmoid` is the numerically stable log(sigmoid(.)), so a
        # saturated logit keeps a finite gradient instead of the flat plateau
        # that probability-space clamping (clamp(p, 1e-4, 1-1e-4)) creates.
        logits = self.object_head(
            posterior_correction.to(torch.float32)).float()
        prob = logits.sigmoid()
        pos = target.eq(1.0).float()
        neg = 1.0 - target
        neg_weights = neg.pow(4)
        pos_loss = -F.logsigmoid(logits) * (1.0 - prob).pow(2) * pos
        neg_loss = (
            -F.logsigmoid(-logits) * prob.pow(2) * neg_weights * neg)
        num_pos = pos.sum()
        # Match the reference CenterNet behaviour: an image with no object
        # must contribute no gradient instead of being normalised by a
        # clamped 1.0 denominator, which would blow the term up ~200x.
        if num_pos.item() == 0:
            return (zero, zero, num_pos.detach(), zero)
        loss = (pos_loss.sum() + neg_loss.sum()) / num_pos
        # A CenterNet head is trained with a Gaussian soft target and is not
        # driven to exceed 0.5 at every centre early in training, so a fixed
        # 0.5 threshold reads 0 for a long time without saying whether the
        # map carries object evidence. Hit@1 is the meaningful diagnostic:
        # in each *occupied* class channel, the argmax cell counts as a hit
        # when it is one of that class's GT centres. Background-only classes
        # are excluded, otherwise their arbitrary uniform argmax would be
        # scored against every centre. The 0.5 threshold is reported too.
        flat = prob.flatten(2)
        peak_idx = flat.argmax(dim=2)
        peak = torch.zeros_like(flat).scatter_(
            2, peak_idx[:, :, None], 1.0).view_as(prob)
        hits = (peak * pos).sum()
        occupied = (pos.sum(dim=(2, 3)) > 0).sum().clamp_min(1.0)
        recall = hits / occupied
        thr_hits = ((prob > 0.5) & pos.bool()).sum().float() / num_pos
        return (
            loss.to(posterior_correction.dtype),
            recall.detach().to(posterior_correction.dtype),
            num_pos.detach().to(posterior_correction.dtype),
            thr_hits.detach().to(posterior_correction.dtype),
        )

    def sample(self, mu, logstd):
        logstd = self._constrained_logstd(logstd)
        std = torch.exp(logstd)
        return mu + std * torch.randn_like(std)

    def kl_loss(self, mu_q, logstd_q, mu_p, logstd_p):
        logstd_q = self._constrained_logstd(logstd_q)
        logstd_p = self._constrained_logstd(logstd_p)
        var_q = torch.exp(2.0 * logstd_q)
        var_p = torch.exp(2.0 * logstd_p)
        kl_raw = (
            logstd_p - logstd_q
            + (var_q + (mu_q - mu_p).square()) / (2.0 * var_p)
            - 0.5
        )
        if self.free_nats > 0:
            kl_effective = torch.clamp(kl_raw, min=self.free_nats)
        else:
            kl_effective = kl_raw
        stats = dict(
            stat_kl_raw_mean=kl_raw.mean().detach(),
            stat_kl_effective_mean=kl_effective.mean().detach(),
            stat_clamped_ratio=(
                (kl_raw < self.free_nats).float().mean().detach()
                if self.free_nats > 0 else torch.zeros((), device=kl_raw.device)
            ),
            stat_mu_diff_sq=(mu_q - mu_p).square().mean().detach(),
            stat_posterior_std=torch.exp(logstd_q).mean().detach(),
            stat_prior_std=torch.exp(logstd_p).mean().detach(),
        )
        # kl_effective is already a per-element mean over
        # (batch, latent_dim, latent_h, latent_w); do NOT divide by the
        # element count again.
        return kl_effective.mean(), stats

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True):
        B, C, H, W = feat.shape
        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        expected_state_shape = (B, self.latent_dim, *self.latent_size)
        if (self.h_state is None
                or tuple(self.h_state.shape) != expected_state_shape
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = torch.zeros(
                B, self.latent_dim, *self.latent_size,
                device=feat.device, dtype=feat.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, *self.latent_size,
                device=feat.device, dtype=feat.dtype)

        pooled_z = self._pool_latent(self.z_state)
        if self.z_prev_normalize:
            z_prev = F.normalize(pooled_z, dim=1)
        else:
            z_prev = pooled_z
        if self.use_action:
            x = torch.cat([z_prev, velocity_map], dim=1)
        else:
            x = z_prev
        h_t = self._pool_latent(self.h_state)
        h_t = self.latent_gru(x, h_t)

        e_t = self.encoder(feat)
        e_pooled = self._posterior_observation(self._pool_latent(e_t))
        # Standard RSSM: the prior predicts from the deterministic state and
        # the posterior corrects it with the observation encoding.
        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)
        delta_mu = None
        obs_pred = torch.zeros((), device=feat.device, dtype=feat.dtype)
        innovation_sq = torch.zeros((), device=feat.device, dtype=feat.dtype)
        if self.posterior_struct == 'innovation':
            # Kalman-style predict/correct. `obs_prior` predicts the current
            # observation encoding from h_t alone and is trained *only* by the
            # observation-prediction term below. stopgrad on e_hat_t keeps it
            # out of every other gradient path, so the posterior sees purely
            # the part of the observation that h_t could not predict.
            e_hat_t = self.obs_prior(h_t)
            obs_pred = F.smooth_l1_loss(e_hat_t, e_pooled.detach())
            innovation = e_pooled - e_hat_t.detach()
            innovation_sq = innovation.square().mean().detach()
            posterior_input = torch.cat([h_t, innovation], dim=1)
            # The posterior head is re-interpreted as a delta on top of the
            # prior mean, so the correction is the model's own prediction
            # rather than the difference of two batch-common vectors.
            delta_mu = self.posterior_mu(posterior_input)
            mu_q = mu_p + delta_mu
        else:
            posterior_input = torch.cat([h_t, e_pooled], dim=1)
            mu_q = self.posterior_mu(posterior_input)
        logstd_q = self.posterior_logstd(posterior_input)

        if use_posterior:
            z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)
        else:
            z_t = mu_p if deterministic else self.sample(mu_p, logstd_p)
        if use_posterior:
            posterior_correction = (
                delta_mu if delta_mu is not None
                else mu_q - mu_p.detach())
        else:
            posterior_correction = torch.zeros_like(mu_p)

        kl, stats = self.kl_loss(mu_q, logstd_q, mu_p, logstd_p)

        target = self._normalized_recon_target(feat)
        decoder_input = (
            torch.cat([h_t, z_t], dim=1)
            if self.recon_input_mode == 'state_latent'
            else posterior_correction
        )
        reconstruction = self.decoder(decoder_input)
        recon_loss = torch.zeros(
            (), device=feat.device, dtype=feat.dtype)
        has_recon_target = False
        recon_valid_frac = torch.zeros(
            (), device=feat.device, dtype=feat.dtype)
        delta_rms = torch.zeros(
            (), device=feat.device, dtype=feat.dtype)
        discr_loss = torch.zeros(
            (), device=feat.device, dtype=feat.dtype)
        discr_positive = torch.zeros(
            (), device=feat.device, dtype=feat.dtype)
        discr_negative = torch.zeros(
            (), device=feat.device, dtype=feat.dtype)
        if self.recon_target_mode == 'current':
            recon_loss = F.mse_loss(reconstruction, target)
            has_recon_target = True
            recon_valid_frac = torch.ones_like(recon_valid_frac)
        elif self.prev_recon_target is not None:
            valid = self.prev_recon_valid
            if valid is None:
                valid = torch.ones(
                    B, dtype=torch.bool, device=feat.device)
            if valid.any():
                delta_target = target - self.prev_recon_target
                delta_rms = delta_target.square().mean().sqrt().detach()
                delta_mean = delta_target.mean(
                    dim=(1, 2, 3), keepdim=True)
                delta_std = delta_target.std(
                    dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
                delta_target = (delta_target - delta_mean) / delta_std
                valid_map = valid[:, None, None, None].to(
                    target.dtype).expand_as(target)
                denom = valid_map.sum().clamp_min(1.0)
                recon_loss = (
                    (reconstruction - delta_target).square() *
                    valid_map
                ).sum() / denom
                has_recon_target = True
                recon_valid_frac = valid.float().mean().detach()

                # Discrimination: this target must be reconstructed better by
                # its own correction than by another sample's. Without it, a
                # near-common correction can satisfy the reconstruction term
                # (measured: swapping samples moved recon by -0.09%..+9.07%),
                # so the objective never asks z_t to identify its own sample.
                if (self.discr_loss_weight > 0 and B >= 2
                        and valid.sum() >= 2):
                    rolled_valid = torch.roll(valid, 1, dims=0)
                    pair_valid = valid & rolled_valid
                    if pair_valid.any():
                        correction_roll = torch.roll(
                            posterior_correction, 1, dims=0)
                        recon_roll = self.decoder(correction_roll)
                        pair_map = pair_valid[:, None, None, None].to(
                            target.dtype).expand_as(target)
                        pair_denom = pair_map.sum().clamp_min(1.0)
                        discr_positive = (
                            (reconstruction - delta_target).square()
                            * pair_map
                        ).sum() / pair_denom
                        discr_negative = (
                            (recon_roll - delta_target).square()
                            * pair_map
                        ).sum() / pair_denom
                        discr_loss = F.relu(
                            self.discr_margin
                            + discr_positive
                            - discr_negative).mean()
        if self.recon_target_mode == 'temporal_delta':
            self.prev_recon_target = target
            self.prev_recon_valid = torch.ones(
                B, dtype=torch.bool, device=feat.device)
        stats['stat_recon_mse'] = recon_loss.detach()
        stats['stat_recon_valid_frac'] = recon_valid_frac
        stats['stat_recon_delta_rms'] = delta_rms
        stats['stat_obs_pred'] = obs_pred.detach()
        stats['stat_innovation_sq'] = innovation_sq
        stats['stat_correction_sq'] = posterior_correction.square().mean(
        ).detach()
        stats['stat_discr_positive'] = discr_positive.detach()
        stats['stat_discr_negative'] = discr_negative.detach()
        stats['stat_discr_gap'] = (
            discr_negative - discr_positive).detach()

        future_loss = torch.zeros((), device=feat.device, dtype=feat.dtype)
        has_future_target = False
        if self.training and self.use_future_consistency:
            # Predict the NEXT frame's BEV from the latent of the CURRENT
            # frame. Consuming the stored prediction one frame later is what
            # keeps the task forward-looking; scoring z_t against the frame it
            # was just encoded from would be trivially solvable from e_t.
            z_t_future_input = F.normalize(z_t, dim=1)
            mu_p_future_input = F.normalize(mu_p, dim=1)
            posterior_future_pred = self.posterior_future(z_t_future_input)
            prior_future_pred = self.prior_future(mu_p_future_input)

            if self.pending_future_pred is not None:
                valid = self.pending_future_valid
                if valid is None:
                    valid = torch.ones(
                        feat.shape[0], dtype=torch.bool, device=feat.device)
                if valid.any():
                    target = feat.detach()
                    target = target.square().mean(dim=1, keepdim=True).sqrt()
                    target = self.future_target_pool(target)
                    target_mean = target.mean(dim=(2, 3), keepdim=True)
                    target_std = target.std(
                        dim=(2, 3), keepdim=True).clamp_min(1e-4)
                    target = (target - target_mean) / target_std
                    pending_post, pending_prior = self.pending_future_pred
                    # Broadcast to the target's full shape before summing:
                    # `valid[:, None, None, None]` is (B, 1, 1, 1), so summing
                    # it directly would count samples instead of
                    # (sample, spatial) elements and inflate the mean by the
                    # number of latent cells.
                    valid_map = valid[:, None, None, None].to(
                        target.dtype).expand_as(target)
                    denom = valid_map.sum().clamp_min(1.0)
                    future_loss = (
                        ((pending_post - target).square() * valid_map).sum()
                        + ((pending_prior - target).square() * valid_map).sum()
                    ) / (2.0 * denom)
                    has_future_target = True

            self.pending_future_pred = (
                posterior_future_pred, prior_future_pred)
            self.pending_future_valid = torch.ones(
                feat.shape[0], dtype=torch.bool, device=feat.device)
        else:
            self.pending_future_pred = None
            self.pending_future_valid = None

        if self.readout_mode == 'spatial':
            # Both streams stay on the latent grid, so a sample-specific
            # correction reaches the detector as a spatial residual instead of
            # being pooled into a global vector and squashed through a gate.
            latent_residual = (
                self.h_proj(h_t) + self.z_proj(posterior_correction))
        else:
            z_global = self.global_pool(z_t).flatten(1)
            h_global = self.global_pool(h_t).flatten(1)
            film = self.film_proj(z_global)
            gamma = 1.0 + self.modulation_scale * torch.tanh(
                film[:, :self.latent_dim])
            beta = film[:, self.latent_dim:]
            gate = torch.sigmoid(self.gate_proj(
                torch.cat([z_global, h_global], dim=1)))
            h_modulated = (
                gamma[:, :, None, None] * h_t + beta[:, :, None, None])
            h_gated = (1.0 - gate[:, :, None, None]) * h_t + \
                gate[:, :, None, None] * h_modulated
            latent_residual = self.output_proj(h_gated)
            if self.correction_output_proj is not None:
                latent_residual = \
                    latent_residual + self.correction_output_proj(
                        posterior_correction)
        if latent_residual.shape[-2:] != feat.shape[-2:]:
            latent_residual = F.interpolate(
                latent_residual,
                size=feat.shape[-2:],
                mode='bilinear',
                align_corners=False)
        output = feat + latent_residual

        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        latent_loss = kl * self.kl_scale
        if self.obs_pred_loss_weight > 0 and self.posterior_struct == 'innovation':
            latent_loss = latent_loss + self.obs_pred_loss_weight * obs_pred
        (object_hm_loss, object_hm_recall, object_hm_num_pos,
         object_hm_thr50) = (
            self._object_heatmap_loss(posterior_correction))
        if self.latent_object_loss_weight > 0:
            latent_loss = (
                latent_loss
                + self.latent_object_loss_weight * object_hm_loss)
        if self.recon_loss_weight > 0 and has_recon_target:
            latent_loss = latent_loss + self.recon_loss_weight * recon_loss
        if (self.discr_loss_weight > 0 and has_recon_target
                and self.recon_target_mode == 'temporal_delta'):
            latent_loss = latent_loss + self.discr_loss_weight * discr_loss
        if has_future_target:
            latent_loss = latent_loss + self.future_loss_weight * future_loss
        # NOTE: the key must not contain the substring 'loss'. mmdet's
        # _parse_losses() sums every log_var whose name contains 'loss' into
        # the reported total, so a 'stat_*loss*' name would silently inflate
        # (or, for negative values, deflate) the training loss. Keep this as a
        # pure diagnostic.
        stats['stat_future_mse'] = future_loss.detach()
        # Name deliberately avoids the substring 'loss': mmdet's
        # _parse_losses() would otherwise fold this diagnostic into the
        # reported total.
        stats['stat_object_hm'] = object_hm_loss.detach()
        stats['stat_object_hm_recall'] = object_hm_recall
        stats['stat_object_hm_pos'] = object_hm_num_pos
        stats['stat_object_hm_thr50'] = object_hm_thr50
        # Index 1 stays None: the reconstruction here is pooled/normalized and
        # its MSE is already folded into index 2 with recon_loss_weight, so
        # the detector's legacy full-resolution recon path must not double-count
        # it (nor compare a 16x16 map against the full BEV grid).
        return output, None, latent_loss, h_t, z_t, stats


@FUSION_LAYERS.register_module()
class MotionAlignedInnovationRSSMFusion(MotionAlignedRSSMFusion):
    """Full-resolution motion-aligned RSSM with an innovation-conditioned posterior.

    This is the main-line successor to route B. Route B's innovation posterior
    was validated on the *low-dim* (16x16x32) family, where it fixed the
    predict/correct semantics but could not recover AP: route C ended at
    ep8-12 35.0289 versus the no2d_igdr baseline 38.8906 (-3.8617). The
    low-dim replacement had also removed three main-line capabilities at once
    (deformable motion alignment, native 216x248 resolution, and the
    full-resolution readout), so that gap cannot be attributed to the
    posterior alone.

    This class keeps the entire MotionAlignedRSSMFusion backbone intact --
    encoder, ConvGRU `transition`, deformable h/z alignment, prior, logstd
    heads, decoder, output_proj residual readout, state management, and the
    legacy KL + reconstruction losses -- and changes only how the posterior
    mean is produced:

        standard:   mu_q = posterior_mu([h_t, e_t])
        innovation: e_hat = obs_prior(h_t)
                    innovation = e_t - stopgrad(e_hat)
                    delta = posterior_mu([h_t, innovation])
                    mu_q = mu_p + delta

    `obs_prior` is trained only by the observation-prediction term
    (smooth L1 against a stop-gradient of the encoder output), so the
    posterior conditions on the part of the current observation that the
    recurrent state could not already predict. `delta` is the model's own
    correction rather than the difference of two batch-common vectors.

    Every added parameter is created after `super().__init__()`, so all
    pre-existing modules keep their initialization RNG order and existing
    checkpoints remain bitwise loadable for the shared keys.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        latent_dim=None,
        hidden_dim=64,
        action_dim=2,
        kl_scale=1.0,
        free_nats=0.0,
        min_std=0.1,
        init_std=0.2,
        obs_pred_loss_weight=0.05,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        init_cfg=None
    ):
        if obs_pred_loss_weight < 0:
            raise ValueError('obs_pred_loss_weight must be >= 0')
        self.obs_pred_loss_weight = obs_pred_loss_weight
        self.posterior_struct = 'innovation'

        # Parent builds encoder / transition / prior / posterior / decoder /
        # output_proj / alignment and runs init_weights().
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            kl_scale=kl_scale,
            free_nats=free_nats,
            min_std=min_std,
            init_std=init_std,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            init_cfg=init_cfg,
        )

        # Added AFTER the parent's init_weights(): obs_prior must not perturb
        # the RNG stream consumed by the inherited modules.
        self.obs_prior = nn.Conv2d(
            out_channels, self.latent_dim, 3, padding=1)
        xavier_init(self.obs_prior, distribution='uniform')

    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True):
        """Same interface as MotionAlignedRSSMFusion.forward().

        Returns:
            output, reconstruction, latent_loss, h_t, z_t, stats
        """
        B, C, H, W = feat.shape

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.h_dim, H, W)
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = torch.zeros(
                B, self.h_dim, H, W, device=feat.device, dtype=feat.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W, device=feat.device, dtype=feat.dtype)

        # ---- motion-aware alignment of historical state ----------------
        h_aligned = self._deform_align(
            self.h_state, feat,
            self.align_h_offset_mask, self.align_h_deform_conv)
        if self.align_z_state:
            z_aligned = self._deform_align(
                self.z_state, feat,
                self.align_z_offset_mask, self.align_z_deform_conv)
        else:
            z_aligned = self.z_state

        # ---- deterministic transition -----------------------------------
        if self.use_action:
            x = torch.cat([z_aligned, velocity_map], dim=1)
        else:
            x = z_aligned
        h_t = self.transition(x, h_aligned)

        # ---- prior ------------------------------------------------------
        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)

        # ---- observation encoding (native resolution) -------------------
        e_t = self.encoder(feat)

        # ---- innovation-conditioned posterior ---------------------------
        e_hat_t = self.obs_prior(h_t)
        obs_pred = F.smooth_l1_loss(e_hat_t, e_t.detach())
        innovation = e_t - e_hat_t.detach()
        posterior_input = torch.cat([h_t, innovation], dim=1)
        delta_mu = self.posterior_mu(posterior_input)
        mu_q = mu_p + delta_mu
        logstd_q = self.posterior_logstd(posterior_input)

        # ---- select z_t -------------------------------------------------
        if use_posterior:
            z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)
        else:
            z_t = mu_p if deterministic else self.sample(mu_p, logstd_p)

        # ---- KL ---------------------------------------------------------
        kl, stats = self.kl_loss(mu_q, logstd_q, mu_p, logstd_p)

        # ---- reconstruction ---------------------------------------------
        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))

        # ---- output -----------------------------------------------------
        output = self.output_proj(z_t)
        output = output + feat

        # ---- state ------------------------------------------------------
        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        latent_loss = kl * self.kl_scale
        if self.obs_pred_loss_weight > 0:
            latent_loss = latent_loss + self.obs_pred_loss_weight * obs_pred

        stats['stat_obs_pred'] = obs_pred.detach()
        stats['stat_innovation_sq'] = innovation.square().mean().detach()

        # The detector consumes index 1 as a full-resolution reconstruction
        # for its own MSE term; keep it so the legacy recon path keeps working
        # exactly as for MotionAlignedRSSMFusion.
        return output, reconstruction, latent_loss, h_t, z_t, stats


@FUSION_LAYERS.register_module()
class BalancedPredictiveRSSMFusion(MotionAlignedRSSMFusion):
    """Motion-aligned RSSM with KL balancing, per-cell free-bits, and
    next-frame prediction supervision on the prior.

    Three changes over MotionAlignedRSSMFusion:
    1. KL balancing (Dreamer): L_dyn = KL(sg(q)||p) + L_rep = KL(q||sg(p)),
       beta_dyn=1.0 / beta_rep=0.1. Prior gets dedicated "learn dynamics"
       gradient; posterior gets reduced "representation" gradient.
    2. Per-cell free-bits: sum KL over latent channels per spatial cell,
       clamp per-cell sum at free_nats_per_cell (~1.0 nat/cell). Far fewer
       elements zeroed than per-element clamp(min=1.0) (99.8% -> mostly active).
    3. Next-frame prediction: predictor g(h_t, mu_p) -> e_hat_{t+1}, loss
       smooth_l1(e_hat_{t+1}, sg(e_{t+1})). Directly trains prior to forecast
       the next-frame observation encoding. Prediction loss is NOT gated
       by kl_scale (only the balanced KL is), so the prediction signal
       is active from step 1 while KL ramps up via KLScaleSchedulerHook.

    All new parameters are built after super().__init__() to preserve
    the RNG stream of inherited modules. Existing checkpoints remain
    bitwise loadable for shared keys.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        latent_dim=None,
        hidden_dim=64,
        action_dim=2,
        kl_scale=1.0,
        free_nats=0.0,
        min_std=0.1,
        init_std=0.2,
        beta_dyn=1.0,
        beta_rep=0.1,
        free_nats_per_cell=1.0,
        pred_weight=1.0,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        init_cfg=None
    ):
        self.beta_dyn = beta_dyn
        self.beta_rep = beta_rep
        self.free_nats_per_cell = free_nats_per_cell
        self.pred_weight = pred_weight
        # Index 2 of forward() is not a bare KL term: it is
        # ``kl_scale * KL + pred_weight * prediction``. The detector uses
        # this marker to log the combined objective truthfully while still
        # adding the separate reconstruction loss to the total.
        self.rssm_index2_loss_key = 'loss_rssm_latent'
        self._pred_buffer = None
        self._pred_buffer_valid = None
        # Opt in to the detector's per-sample validity mask.  History frames
        # with an invalid observation must not supervise the next prediction.
        self.accepts_sample_valid = True

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            kl_scale=kl_scale,
            free_nats=free_nats,
            min_std=min_std,
            init_std=init_std,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            init_cfg=init_cfg,
        )

        # Predictor: built AFTER super().__init__() to preserve RNG.
        # g(h_t, mu_p) -> e_hat_{t+1} (matches encoder output shape)
        pred_in = self.channels + self.latent_dim
        self.next_frame_predictor = nn.Sequential(
            ConvModule(
                pred_in, hidden_dim, 3, padding=1,
                norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(
                hidden_dim, self.latent_dim, 3, padding=1,
                norm_cfg=norm_cfg, act_cfg=None),
        )
        xavier_init(self.next_frame_predictor[-1], distribution='uniform')

    def kl_loss(self, mu_q, logstd_q, mu_p, logstd_p, sample_valid=None):
        """KL balancing (L_dyn + L_rep) with per-cell free-bits.

        ``sample_valid`` is shared with the folded-history loss.  Invalid
        placeholder rows must not contribute to the scalar objective or to
        any detached diagnostic; otherwise the logged KL and clamping ratio
        describe a different population than the one being optimized.
        """
        logstd_q = self.min_logstd + F.softplus(logstd_q - self.min_logstd)
        logstd_p = self.min_logstd + F.softplus(logstd_p - self.min_logstd)
        logstd_q = _bound_logstd_upper_soft(logstd_q, max_value=0.0)
        logstd_p = _bound_logstd_upper_soft(logstd_p, max_value=0.0)

        if sample_valid is None:
            sample_valid = mu_q.new_ones(mu_q.shape[0], dtype=torch.bool)
        else:
            if sample_valid.shape != (mu_q.shape[0],):
                raise ValueError(
                    'sample_valid must have one entry per batch sample: '
                    f'{tuple(sample_valid.shape)} vs {(mu_q.shape[0],)}')
            sample_valid = sample_valid.to(
                device=mu_q.device, dtype=torch.bool)

        def masked_mean(value):
            if not bool(sample_valid.any()):
                return value.new_zeros(())
            return value[sample_valid].mean()

        def kl_elementwise(mu_q_, logstd_q_, mu_p_, logstd_p_):
            var_q_ = torch.exp(2.0 * logstd_q_)
            var_p_ = torch.exp(2.0 * logstd_p_)
            return (logstd_p_ - logstd_q_
                    + (var_q_ + (mu_q_ - mu_p_) ** 2) / (2.0 * var_p_)
                    - 0.5)

        fnc = self.free_nats_per_cell

        # L_dyn = KL(sg(q) || p) — gradient to prior only
        kl_dyn = kl_elementwise(
            mu_q.detach(), logstd_q.detach(), mu_p, logstd_p)
        kl_dyn_cell = kl_dyn.sum(dim=1)  # (B, H, W) — sum over latent channels
        if fnc > 0:
            kl_dyn_cell = torch.clamp(kl_dyn_cell, min=fnc)
        # Divide by latent_dim: per-cell sum (~3328 nats) -> per-element
        # average (~13), comparable scale to the old per-element scheme.
        kl_dyn_per_sample = kl_dyn_cell.flatten(1).mean(dim=1) / self.latent_dim
        kl_dyn_loss = masked_mean(kl_dyn_per_sample)

        # L_rep = KL(q || sg(p)) — gradient to posterior only
        kl_rep = kl_elementwise(
            mu_q, logstd_q, mu_p.detach(), logstd_p.detach())
        kl_rep_cell = kl_rep.sum(dim=1)  # (B, H, W)
        if fnc > 0:
            kl_rep_cell = torch.clamp(kl_rep_cell, min=fnc)
        kl_rep_per_sample = kl_rep_cell.flatten(1).mean(dim=1) / self.latent_dim
        kl_rep_loss = masked_mean(kl_rep_per_sample)

        kl_per_sample = (
            self.beta_dyn * kl_dyn_per_sample
            + self.beta_rep * kl_rep_per_sample)
        self._last_kl_per_sample = kl_per_sample
        kl_total = masked_mean(kl_per_sample)

        # Stats (all detached — no graph retained)
        kl_raw = kl_elementwise(mu_q, logstd_q, mu_p, logstd_p)
        kl_raw_cell = kl_raw.sum(dim=1)
        std_q = torch.exp(logstd_q)
        std_p = torch.exp(logstd_p)
        stats = dict(
            stat_kl_raw_mean=masked_mean(kl_raw).detach(),
            stat_kl_effective_mean=kl_total.detach(),
            stat_clamped_ratio=(
                masked_mean((kl_raw_cell < fnc).float()).detach()
                if fnc > 0 else torch.zeros((), device=kl_raw.device)),
            stat_mu_diff_sq=masked_mean(
                (mu_q - mu_p).square()).detach(),
            stat_posterior_std=masked_mean(std_q).detach(),
            stat_prior_std=masked_mean(std_p).detach(),
            stat_kl_dyn_mean=kl_dyn_loss.detach(),
            stat_kl_rep_mean=kl_rep_loss.detach(),
        )
        return kl_total, stats

    def reset_state(self):
        super().reset_state()
        self._pred_buffer = None
        self._pred_buffer_valid = None

    def reset_for_samples(self, mask):
        super().reset_for_samples(mask)
        if self._pred_buffer_valid is not None:
            mask = mask.to(
                device=self._pred_buffer_valid.device, dtype=torch.bool)
            self._pred_buffer_valid = self._pred_buffer_valid & ~mask

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True, sample_valid=None):
        """Same interface as MotionAlignedRSSMFusion.forward().

        Returns:
            output, reconstruction, latent_loss, h_t, z_t, stats
        """
        B, C, H, W = feat.shape

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        # ---- state init (clear prediction buffer on new sequence) ------
        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.h_dim, H, W)
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = torch.zeros(
                B, self.h_dim, H, W,
                device=feat.device, dtype=feat.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W,
                device=feat.device, dtype=feat.dtype)
            self._pred_buffer = None
            self._pred_buffer_valid = None

        if sample_valid is None:
            sample_valid = feat.new_ones(B, dtype=torch.bool)
        else:
            if sample_valid.shape != (B,):
                raise ValueError(
                    'sample_valid must have one entry per batch sample: '
                    f'{tuple(sample_valid.shape)} vs {(B,)}')
            sample_valid = sample_valid.to(
                device=feat.device, dtype=torch.bool)

        # ---- motion-aware alignment --------------------------------------
        h_aligned = self._deform_align(
            self.h_state, feat,
            self.align_h_offset_mask, self.align_h_deform_conv)
        if self.align_z_state:
            z_aligned = self._deform_align(
                self.z_state, feat,
                self.align_z_offset_mask, self.align_z_deform_conv)
        else:
            z_aligned = self.z_state

        # ---- 1. transition -----------------------------------------------
        if self.use_action:
            x = torch.cat([z_aligned, velocity_map], dim=1)
        else:
            x = z_aligned
        h_t = self.transition(x, h_aligned)

        # ---- 2. prior ----------------------------------------------------
        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)

        # ---- 3. encode observation ---------------------------------------
        e_t = self.encoder(feat)

        # ---- 4. posterior ------------------------------------------------
        mu_q = self.posterior_mu(torch.cat([h_t, e_t], dim=1))
        logstd_q = self.posterior_logstd(torch.cat([h_t, e_t], dim=1))

        # ---- 5. select z_t -----------------------------------------------
        if use_posterior:
            z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)
        else:
            z_t = mu_p if deterministic else self.sample(mu_p, logstd_p)

        # ---- 6. KL (balanced + per-cell free-bits) -----------------------
        kl_loss, stats = self.kl_loss(
            mu_q, logstd_q, mu_p, logstd_p, sample_valid=sample_valid)

        # ---- 7. Next-frame prediction supervision (training only) -------
        pred_loss = feat.new_zeros(())
        pred_loss_per_sample = feat.new_zeros(B)
        if self.training and self.pred_weight > 0:
            # Predict next frame's observation from current (h_t, mu_p)
            e_hat_next = self.next_frame_predictor(
                torch.cat([h_t, mu_p], dim=1))
            # If previous frame left a prediction, score it only where both
            # the source frame and the current target frame are valid.
            if self._pred_buffer is not None:
                paired_valid = sample_valid
                if self._pred_buffer_valid is not None:
                    paired_valid = paired_valid & self._pred_buffer_valid
                pred_raw = F.smooth_l1_loss(
                    self._pred_buffer, e_t.detach(), reduction='none')
                pred_raw = pred_raw.flatten(1).mean(dim=1)
                pred_loss_per_sample = torch.where(
                    paired_valid, pred_raw,
                    torch.zeros_like(pred_raw))
                # Treat a valid frame with no usable predecessor as a zero
                # contribution, but keep invalid samples out of the mean.
                if sample_valid.any():
                    pred_loss = pred_loss_per_sample[sample_valid].mean()
            # Store current prediction for next frame (keep graph)
            self._pred_buffer = e_hat_next
            self._pred_buffer_valid = sample_valid.clone()
        else:
            self._pred_buffer = None
            self._pred_buffer_valid = None

        stats['stat_pred_loss'] = pred_loss.detach()
        # Exact decomposition of the combined index-2 objective:
        # loss_rssm_latent = stat_kl_scaled_mean + stat_pred_weighted_mean.
        # Both components use the same valid-sample population as the folded
        # history loss; otherwise diagnostics silently include placeholders
        # that the optimized objective excludes.
        stats['stat_kl_scaled_mean'] = kl_loss.detach() * self.kl_scale
        stats['stat_kl_effective_mean'] = kl_loss.detach()
        stats['stat_pred_weighted_mean'] = (
            pred_loss.detach() * self.pred_weight)

        # ---- 8. Reconstruction -------------------------------------------
        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))

        # ---- 9. Output ---------------------------------------------------
        output = self.output_proj(z_t)
        output = output + feat

        # ---- 10. Store state ---------------------------------------------
        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        # kl_scale gates the balanced KL (ramped by KLScaleSchedulerHook);
        # prediction loss is NOT gated — active from step 1.
        latent_loss = kl_loss * self.kl_scale
        if self.pred_weight > 0:
            latent_loss = latent_loss + self.pred_weight * pred_loss
        self._last_latent_loss_per_sample = (
            self._last_kl_per_sample * self.kl_scale
            + self.pred_weight * pred_loss_per_sample)

        return output, reconstruction, latent_loss, h_t, z_t, stats
