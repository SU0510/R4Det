"""CPU reference implementation of the DFA3D depth-weighted multi-scale
3D deformable attention (2026-12-05, C11 ECE probe support).

The snapshot code (/data/lurui/source/r4det_laca_sgcb_20261105) has no CPU
path for DFA3D: ``deformable_cross_attention.py`` line ~406 dispatches to
``MultiScale3DDeformableAttnFunction_fp32`` (CUDA ext) and the else-branch is
commented out. This module re-implements the exact forward math of the two
CUDA kernels in pure torch so the model can run end-to-end on CPU:

  1. cpu_ms_depth_score_sample (ms_depth_score_sample_cuda_kernel.cuh):
     for each (b,q,head,level,point): trilinear over (h,w,d) with NO h/w
     interpolation, only depth interpolation, evaluated at the 4 bilinear
     (h,w) corners of the 2D sample location:
       ds[k] = dpt[corner_k, d_low] * (1-ld) + dpt[corner_k, d_high] * ld
     corner order in the output: [lt, rt, rb, lb] (val[0..3] of the kernel:
     val[2] = (h_high,w_high) = right-bottom, val[3] = left-bottom).
     Contributions are zero when the respective (h,w,d) cell is out of
     bounds; the whole point is zero if h_im/w_im/d_im outside its axis.

  2. cpu_wms_deform_attn (wms_deformable_im2col_gpu_kernel):
     out[b,q,m,:] = sum_{l,p} attn_w[l,p] * sum_corner w2d_corner *
                    ds_corner * value[corner_k]
     with the kernel's corner->ds index mapping:
       lt -> ds[0] (w = hh*hw), rt -> ds[1] (hh*lw),
       rb -> ds[2] (lh*lw), lb -> ds[3] (lh*hw).
     Point skipped (contributes 0) if h_im/w_im outside (-1,H)/(-1,W);
     each corner contributes only if its cell is in bounds.

Fidelity note: identical arithmetic to the CUDA kernels in float32;
summation order differs (CPU torch ops), expected deviation O(1e-6)
relative -- irrelevant for calibration statistics. NOT bit-exact; do not
use for bit-contract checks.

Usage (CPU-only probe):
    import c11_cpu_dfa3d_ref_20261205 as dfa3d_cpu
    dfa3d_cpu.install()   # AFTER model build, BEFORE forward
"""
import torch


def cpu_ms_depth_score_sample(value_dpt_dist, spatial_shapes_3D,
                              level_start_index, sampling_locations):
    """Torch port of ms_depth_score_sample_im2col_gpu_kernel.

    value_dpt_dist (B,N,M,D) contiguous; spatial_shapes_3D (L,3);
    level_start_index (L,); sampling_locations (B,Q,M,L,P,3) = (w,h,d).
    returns depth_score (B,Q,M,L,P,4) with corner order [lt, rt, rb, lb].
    """
    v = value_dpt_dist.contiguous()
    B, N, M, D = v.shape
    v_flat = v.reshape(B, -1)
    L = spatial_shapes_3D.shape[0]
    Bq, Q, M2, L2, P, three = sampling_locations.shape
    assert three == 3 and L2 == L and M2 == M
    out = v.new_zeros(B, Q, M, L, P, 4)
    m_ar = torch.arange(M, device=v.device)
    for l in range(L):
        H = int(spatial_shapes_3D[l, 0])
        W = int(spatial_shapes_3D[l, 1])
        Dd = int(spatial_shapes_3D[l, 2])
        assert Dd == D, 'kernel assumes per-level depth == D'
        base = int(level_start_index[l])
        loc = sampling_locations[:, :, :, l]            # (B,Q,M,P,3)
        h_im = loc[..., 1] * H - 0.5
        w_im = loc[..., 0] * W - 0.5
        d_im = loc[..., 2] * Dd - 0.5
        inside = (h_im > -1) & (w_im > -1) & (d_im > -1) \
            & (h_im < H) & (w_im < W) & (d_im < Dd)
        h_low = h_im.floor().long()
        w_low = w_im.floor().long()
        d_low = d_im.floor().long()
        ld = d_im - d_low.to(d_im.dtype)
        hd = 1.0 - ld
        d_high = d_low + 1
        h_high = h_low + 1
        w_high = w_low + 1
        d_low_c = d_low.clamp(0, D - 1)
        d_high_c = d_high.clamp(0, D - 1)
        d_low_ok = (d_low >= 0)                          # (B,Q,M,P)
        d_high_ok = (d_high <= D - 1)
        corners = ((h_low, w_low, 0), (h_low, w_high, 1),
                   (h_high, w_high, 2), (h_high, w_low, 3))
        md = m_ar.view(1, 1, M, 1, 1) * D               # (1,1,M,1,1)
        for h_c, w_c, k in corners:
            h_ok = (h_c >= 0) & (h_c <= H - 1)
            w_ok = (w_c >= 0) & (w_c <= W - 1)
            ok = inside & h_ok & w_ok                   # (B,Q,M,P)
            key = base + h_c.clamp(0, H - 1) * W + w_c.clamp(0, W - 1)
            idx_low = (key.unsqueeze(-1) * (M * D) + md +
                       d_low_c.unsqueeze(-1)).reshape(B, -1)
            idx_high = (key.unsqueeze(-1) * (M * D) + md +
                        d_high_c.unsqueeze(-1)).reshape(B, -1)
            v1 = v_flat.gather(1, idx_low).reshape(B, Q, M, P)
            v2 = v_flat.gather(1, idx_high).reshape(B, Q, M, P)
            # kernel: val[k] += v(d_low)*hd + v(d_high)*ld, each term only
            # if its own (h,w,d) cell is in bounds
            term_low = v1 * hd * (ok & d_low_ok).to(v.dtype)
            term_high = v2 * ld * (ok & d_high_ok).to(v.dtype)
            out[:, :, :, l, :, k] = term_low + term_high
    return out


def cpu_wms_deform_attn(value, spatial_shapes, level_start_index,
                        sampling_locations_2d, attention_weights,
                        depth_score):
    """Torch port of wms_deformable_im2col_gpu_kernel.

    value (B,N,M,C); spatial_shapes (L,2); sampling_locations_2d
    (B,Q,M,L,P,2) = (loc_w, loc_h); attention_weights (B,Q,M,L,P);
    depth_score (B,Q,M,L,P,4) corner order [lt, rt, rb, lb].
    returns output (B,Q,M*C).
    """
    v = value.contiguous()
    B, N, M, C = v.shape
    v_flat = v.reshape(B, -1)
    L = spatial_shapes.shape[0]
    Bq, Q, M2, L2, P, two = sampling_locations_2d.shape
    assert two == 2 and M2 == M and L2 == L
    out = v.new_zeros(B, Q, M, C)
    c_ar = torch.arange(C, device=v.device)
    m_ar = torch.arange(M, device=v.device)
    Q_CHUNK = 4096
    for q0 in range(0, Q, Q_CHUNK):
        q1 = min(q0 + Q_CHUNK, Q)
        out_q = v.new_zeros(B, q1 - q0, M, C)
        for l in range(L):
            H = int(spatial_shapes[l, 0])
            W = int(spatial_shapes[l, 1])
            base = int(level_start_index[l])
            loc = sampling_locations_2d[:, q0:q1, :, l]   # (B,qc,M,P,2)
            h_im = loc[..., 1] * H - 0.5
            w_im = loc[..., 0] * W - 0.5
            inside = (h_im > -1) & (w_im > -1) & (h_im < H) & (w_im < W)
            h_low = h_im.floor().long()
            w_low = w_im.floor().long()
            lh = h_im - h_low.to(h_im.dtype)
            lw = w_im - w_low.to(w_im.dtype)
            hh = 1.0 - lh
            hw = 1.0 - lw
            h_high = h_low + 1
            w_high = w_low + 1
            ds = depth_score[:, q0:q1, :, l]              # (B,qc,M,P,4)
            aw = attention_weights[:, q0:q1, :, l]        # (B,qc,M,P)
            corners = (
                (h_low, w_low, hh, hw, 0),                # lt
                (h_low, w_high, hh, lw, 1),               # rt
                (h_high, w_high, lh, lw, 2),              # rb
                (h_high, w_low, lh, hw, 3),               # lb
            )
            acc = v.new_zeros(B, q1 - q0, M, P, C)
            mc = m_ar.view(1, 1, M, 1, 1) * C
            cc = c_ar.view(1, 1, 1, 1, C)
            for h_c, w_c, a, b, k in corners:
                h_ok = (h_c >= 0) & (h_c <= H - 1)
                w_ok = (w_c >= 0) & (w_c <= W - 1)
                ok = (inside & h_ok & w_ok).unsqueeze(-1)   # (B,qc,M,P,1)
                key = base + h_c.clamp(0, H - 1) * W + w_c.clamp(0, W - 1)
                idx = (key.unsqueeze(-1) * (M * C) + mc + cc) \
                    .expand(B, q1 - q0, M, P, C).reshape(B, -1)
                vc = v_flat.gather(1, idx).reshape(B, q1 - q0, M, P, C)
                ds_k = ds[..., k].unsqueeze(-1)            # (B,qc,M,P,1)
                w2d = (a * b).unsqueeze(-1)                # (B,qc,M,P,1)
                acc = acc + torch.where(ok, (w2d * ds_k) * vc,
                                        torch.zeros_like(vc))
            # kernel: col += bilinear_sum * weight, per point
            out_q = out_q + (acc * aw.unsqueeze(-1)).sum(dim=3)
        out[:, q0:q1] = out_q
    return out.reshape(B, Q, M * C)


class _CPUDFA3D:
    """Drop-in shim for MultiScale3DDeformableAttnFunction_fp32/fp16."""

    @staticmethod
    def apply(value, value_dpt_dist, spatial_shapes_3D, level_start_index,
              sampling_locations, attention_weights, im2col_step=64):
        with torch.no_grad():
            depth_score = cpu_ms_depth_score_sample(
                value_dpt_dist.float(), spatial_shapes_3D, level_start_index,
                sampling_locations.float())
            output = cpu_wms_deform_attn(
                value.float(), spatial_shapes_3D[..., :2].contiguous(),
                level_start_index, sampling_locations[..., :2].contiguous(),
                attention_weights.float(), depth_score)
        return output, depth_score


def install():
    """Patch the snapshot module namespace so the DFA3D attention runs on
    CPU. Call AFTER model build (imports need cuda.is_available() True) and
    BEFORE any forward pass.

    Two patches are needed:
      1. the class references -> _CPUDFA3D (pure-torch shim, same
         apply() signature);
      2. the dispatch guard in the attention forward itself: the original
         line is ``if torch.cuda.is_available() and value.is_cuda:`` and
         there is NO else branch (depth_score stays unbound on CPU ->
         UnboundLocalError, verified in the C3 smoke). The guard is
         rewritten to ``if True:`` on the class whose forward references
         the 3D functions, so the (patched) call always executes.
    """
    import importlib
    import inspect
    import textwrap
    import types
    mod = importlib.import_module(
        'mmdet3d.models.img2bev.backward_projection.transformer_utils'
        '.deformable_cross_attention')
    mod.MultiScale3DDeformableAttnFunction_fp32 = _CPUDFA3D
    mod.MultiScale3DDeformableAttnFunction_fp16 = _CPUDFA3D
    GUARD = 'if torch.cuda.is_available() and value.is_cuda:'
    patched = []
    for cname, cobj in list(vars(mod).items()):
        if not inspect.isclass(cobj) or not hasattr(cobj, 'forward'):
            continue
        try:
            src = inspect.getsource(cobj.forward)
        except (OSError, TypeError):
            continue
        if 'MultiScale3DDeformableAttnFunction' not in src or \
                GUARD not in src:
            continue
        new_src = textwrap.dedent(src).replace(GUARD, 'if True:')
        code = compile(new_src, f'<cpu_shim_{cname}_forward>', 'exec')
        ns = {}
        exec(code, vars(mod), ns)  # module globals (torch, F, ...) available
        cobj.forward = ns['forward']
        patched.append(cname)
    assert patched, 'no DFA3D attention forward found to patch'
    return mod, patched
