# EID arm (prereg docs/eid_prereg_20261117_DRAFT.md, G1).
#
# Base: writeback_concat 3-GPU (ep12-16 44.7836, peak 46.3681@ep13,
# section 222.4). Unique variable: EID on (echo-identity field +
# identity aux head + contrastive cls readout), wired via the EIDManager
# detector hook. Everything else inherits verbatim: BPTT0, 18e cosine,
# 3-GPU bs2xGA2 = effective batch 12, seed 0.
#
# Frozen constants (prereg SS5): tau_static=1.0, lam=0.8, s0=0.1,
# w_ident=0.1, delta_t=0.0945 (lookup median). G0 decides whether the
# aux head ships (B_ALIVE) or is dropped (B_DEAD).
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_writeback_concat.py'

model = dict(
    eid=dict(
        enable=True,
        pc_range=[0.0, -40.0, -3.0, 70.4, 40.0, 1.0],
        latent_channels=256,
        cls_channels=32,
        tau_static=1.0,
        lam=0.8,
        s0=0.1,
        w_ident=0.1,
        enable_aux=True,      # G0 verdict may set this False at launch
        enable_readout=True,
        delta_t=0.0945,
    ),
)
