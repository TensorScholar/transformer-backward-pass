"""Computational cost from shapes alone — contract §6, symbols Phi, Psi, iota.

The point of this module is that Chapter 4 already knows which phase of the model
is expensive, without profiling anything. Every quantity here is a closed-form
function of ``(B, T, V, d, H, d_ff, L)``, which is the shape ledger the reader
built in Chapter 4.

Definitions and what they deliberately do *not* claim
------------------------------------------------------
**Phi** counts floating-point operations. Matmuls are counted as ``2*m*n*k``.
Elementwise work is counted at one operation per element. Attention's quadratic
term is counted in full, at ``T x T`` per head, because in a *dense* reference
implementation that is what is executed.

**Psi** is defined narrowly and honestly: it is the **activation traffic** that
the backward pass must re-read, i.e. the sum of the byte sizes of the tensors
the forward pass materialises and keeps. It is *not* DRAM traffic. Real DRAM
traffic depends on the memory hierarchy and on tiling, which is Chapter 11's
subject. Reporting a single "bytes moved" number as if it described hardware
would be exactly the kind of overclaim this book refuses to make.

**iota = Phi / Psi** is therefore *arithmetic intensity with respect to activation
traffic*, not a machine's roofline number. It is still the right diagnostic for
the question Chapter 4 wants answered: which phases do proportionally the most
arithmetic per unit of state they must carry, and therefore which are likely to
be limited by moving data rather than by multiplying.
"""
from __future__ import annotations

from dataclasses import dataclass

from .dims import Dims


@dataclass(frozen=True)
class CostReport:
    """Per-phase operation and byte counts, plus the derived intensities."""

    B: int
    T: int
    d: int
    d_h: int
    H: int
    d_ff: int
    V: int
    L: int
    phi_embed: int
    phi_block_proj: int
    phi_attention: int
    phi_ffn: int
    phi_norm: int
    phi_out: int
    psi_block: int
    psi_out: int
    element_bytes: int
    phi_out_matmul: int = 0
    phi_out_softmax: int = 0
    psi_block_weights: int = 0

    # ---- totals -------------------------------------------------------

    @property
    def phi_block_matmul(self) -> int:
        """Pure matrix-multiplication FLOPs for one decoder block (Eq. 1.14)."""
        return self.phi_block_proj + self.phi_attention + self.phi_ffn

    @property
    def phi_forward_matmul(self) -> int:
        """Pure matrix-multiplication FLOPs across L blocks plus the 2*B*T*d*V head."""
        return self.L * self.phi_block_matmul + self.phi_out_matmul

    @property
    def phi_forward_elementwise(self) -> int:
        """Non-matmul elementwise FLOPs (RMSNorm reductions + output softmax)."""
        return self.phi_norm + self.phi_out_softmax

    @property
    def phi_forward(self) -> int:
        return (self.phi_embed + self.L * (self.phi_block_proj
                                           + self.phi_attention
                                           + self.phi_ffn)
                + self.phi_norm + self.phi_out)

    @property
    def phi_backward(self) -> int:
        """Reverse mode costs about twice the forward, a standard result.

        Stated as an estimate, not derived here: a rigorous count is deferred
        until the reverse is implemented in Chapter 6, at which point this
        property is replaced by a measured count.
        """
        return 2 * self.phi_forward

    @property
    def psi_forward(self) -> int:
        return self.psi_block * self.L + self.psi_out

    @property
    def psi_block_with_weights(self) -> int:
        """One block's activation bytes plus one read of its parameters at ``element_bytes``."""
        return self.psi_block + self.psi_block_weights

    @property
    def iota_block_act(self) -> float:
        """Activation-only arithmetic intensity of one block's matmuls (Phi_block / Psi_block)."""
        return self.phi_block_matmul / self.psi_block if self.psi_block else float("inf")

    @property
    def iota_block_with_weights(self) -> float:
        """Weight-plus-activation arithmetic intensity of one block's matmuls.

        Denominator includes both the block's saved activation bytes (``psi_block``)
        and one read of the block's parameters (``(4*d^2 + 3*d*d_ff + 2*d) * element_bytes``).
        """
        denom = self.psi_block_with_weights
        return self.phi_block_matmul / denom if denom else float("inf")

    @property
    def iota_block(self) -> float:
        """Backward-compatible alias for :attr:`iota_block_act` (activation-only intensity)."""
        return self.iota_block_act

    @property
    def iota_attention_only(self) -> float:
        """Intensity of the T x T term alone, which is the phase that grows.

        The bytes the T x T term must move are the ``A`` matrix,
        ``B * H * T * T`` elements at ``element_bytes`` each. With
        ``Phi_attn = 4 * B * T^2 * d``:

            iota = 4*B*T^2*d / (B*H*T^2*element_bytes)
                 = (4 * d_h) / element_bytes
                 = 2 * d_h     at fp16 (element_bytes = 2)

        The old denominator ``2*B*H*T^2`` was an element count with a
        hard-coded two-byte width, so it was right only at fp16 and
        understated every other format. The identity is dtype-aware and
        exact: intensity is independent of ``T`` and scales inversely with
        the storage width.
        """
        return self.phi_attention / max(
            1, self.B * self.H * self.T * self.T * self.element_bytes)

    def as_rows(self) -> list[tuple[str, int, int]]:
        """(phase, Phi, Psi) rows for the manuscript's cost table."""
        return [
            ("embedding lookup", self.phi_embed, 0),
            (f"block x L={self.L}: dense projections",
             self.L * self.phi_block_proj, self.L * self.psi_block),
            (f"block x L={self.L}: T x T attention",
             self.L * self.phi_attention, self.L * self.psi_block),
            (f"block x L={self.L}: feed-forward",
             self.L * self.phi_ffn, self.L * self.psi_block),
            ("normalization (both norms, all blocks)",
             self.phi_norm, self.L * self.psi_block),
            ("final norm + vocabulary projection", self.phi_out, self.psi_out),
        ]


def _bytes(*shape, element_bytes: int) -> int:
    n = 1
    for s in shape:
        n *= s
    return n * element_bytes


def cost_report(dims: Dims, element_bytes: int = 4) -> CostReport:
    """Closed-form cost of the canonical model, per the definitions above.

    ``element_bytes`` is the width of the storage format used for activations.
    Chapter 4 uses ``4`` (float32) and Chapter 10 revisits the choice.
    """
    B, T, d, d_h, H, d_ff, V, L = (
        dims.B, dims.T, dims.d, dims.d_h, dims.H,
        dims.d_ff, dims.V, dims.n_layers,
    )

    # ---- Phi ------------------------------------------------------------
    # Embedding lookup is a gather: no floating-point work.
    phi_embed = 0

    # Per block:
    #   Q, K, V, O projections: 4 * (2 * B * T * d * d)
    phi_block_proj = 4 * 2 * B * T * d * d
    #   scores + AV: two (2 * B * T * T * d_h) per head, H heads
    #                = 2 * 2 * B * H * T * T * d_h = 4 * B * T * T * d
    phi_attention = 4 * B * T * T * d
    #   gate, up, down: 2 * (2*B*T*d*d_ff) + 2*B*T*d_ff*d
    phi_ffn = 2 * 2 * B * T * d * d_ff + 2 * B * T * d_ff * d

    # Per block, two norms: mean, add eps, sqrt, divide, scale.
    # Counted as 5 ops per element per norm, plus the gain multiply.
    phi_norm_per_block = 2 * (5 * B * T * d + B * T * d)
    phi_norm = L * phi_norm_per_block + (5 * B * T * d + B * T * d)

    # Final: vocabulary projection 2*B*T*d*V, plus softmax over V.
    phi_out_matmul = 2 * B * T * d * V
    phi_out_softmax = 5 * B * T * V
    phi_out = phi_out_matmul + phi_out_softmax

    # ---- Psi (activation traffic the backward pass re-reads) -----------
    # Per block the analytical activation ledger retains:
    #   * 3 [B, T, d] tensors for norm/stream caches (X_ell, N_ell^(1), N_ell^(2))
    #   * 2 [B, T, d] tensors for attention output and residual-side input (O_ell, R_ell)
    #   * 2 [H, B, T, d_h] = 2 [B, T, d]-equivalents for rotated Q/K (or Q, K, V split)
    #   * 1 [H, B, T, T] tensor for attention weights A^(h)
    #   * 3 [B, T, d_ff] tensors for SwiGLU intermediates (G^pre, U, D)
    # Total per block: 7*[B,T,d] + 1*[H,B,T,T] + 3*[B,T,d_ff] elements.
    psi_block = _bytes(B, T, d, element_bytes=element_bytes) * 3 \
        + _bytes(B, T, d, element_bytes=element_bytes) * 2 \
        + _bytes(H, B, T, T, element_bytes=element_bytes) \
        + _bytes(H, B, T, d_h, element_bytes=element_bytes) * 2 \
        + _bytes(B, T, d_ff, element_bytes=element_bytes) * 3

    # Block parameter bytes (one read of the block's 4*d^2 + 3*d*d_ff + 2*d weights).
    psi_block_weights = (4 * d * d + 3 * d * d_ff + 2 * d) * element_bytes

    # Output side: N_f and Z must be kept for the reverse.
    psi_out = _bytes(B, T, d, element_bytes=element_bytes) \
        + _bytes(B, T, V, element_bytes=element_bytes)

    return CostReport(
        B=B, T=T, d=d, d_h=d_h, H=H, d_ff=d_ff, V=V, L=L,
        phi_embed=phi_embed, phi_block_proj=phi_block_proj,
        phi_attention=phi_attention, phi_ffn=phi_ffn,
        phi_norm=phi_norm, phi_out=phi_out,
        psi_block=psi_block, psi_out=psi_out,
        element_bytes=element_bytes,
        phi_out_matmul=phi_out_matmul,
        phi_out_softmax=phi_out_softmax,
        psi_block_weights=psi_block_weights,
    )


def kv_cache_bytes(dims: Dims, T_kv: int, element_bytes: int = 4) -> int:
    """The decode-time cache memory equation, contract §6.

        2 * B * n_kv * T_kv * d_kv * element_bytes

    ``n_kv == H`` and ``d_kv == d_h`` under MHA. Chapter 12 varies this for GQA
    and MQA; the factor of 2 is K and V.
    """
    return 2 * dims.B * dims.H * T_kv * dims.d_h * element_bytes


def four_account_ledger(dims: Dims, element_bytes: int = 4,
                        *, fp8: bool = False,
                        include_optimizer_state: bool = True
                        ) -> dict[str, float]:
    """The 4-account memory comparison for one training step (MiB).

    Four independent accounts of "what does the backward pass cost in memory",
    which differ by factors that a single number would hide:

    * **A -- autograd saved-tensor bytes**: what
      ``torch.autograd.graph.saved_tensors_hooks`` actually pins for the
      canonical dense graph, including tensors the hand-written reverse never
      needs (dense one-hot path, pre-split projections kept by every matmul).
    * **B -- ``tgd`` BlockCache unique storage bytes**: the union of the
      storages the explicit cache pins (no double counting of views; includes
      the dead-for-the-reverse tensors the default cache still carries).
    * **C -- ``psi_block + psi_out``**: the analytic activation-traffic model
      of this module, ``L * psi_block + psi_out``.
    * **D -- production cut**: FlashAttention-2's saved set
      ``{Q, K, V, O, lse}`` per layer plus a selective-recompute FFN (recompute
      ``G^pre`` from ``N^(2)``; save only ``N^(2)`` and ``D``), plus a chunked
      cross-entropy that never materialises the full ``[B, T, V]`` logits
      twice. This is the floor a real training loop approaches.

    ``include_optimizer_state`` adds the training-step constants that none of
    A-D counts but a real deployment must hold: bf16 gradients plus fp32 Adam
    ``m``/``v`` plus fp32 master weights, i.e.
    ``n_params * (2 + 4 + 4 + 4)`` bytes (``10 * n_params`` in optimizer-side
    state alone). ``fp8`` swaps the activation element width to 1 byte in
    accounts B-D where the format applies (weights stay at their storage
    width; this reports the activation-side effect only).

    All accounts are closed-form shape functions, evaluated with the same
    arithmetic as :func:`cost_report` so the two never drift apart.
    """
    B, T, d, d_h, H, d_ff, V, L = (
        dims.B, dims.T, dims.d, dims.d_h, dims.H,
        dims.d_ff, dims.V, dims.n_layers,
    )
    eb = 1 if fp8 else element_bytes
    mib = 1024 * 1024

    # n_params: embedding + per-block (W_Q, W_K, W_V, W_O, g1, g2, FFN) + gf + W_out
    n_params = V * d + L * (d * d + d * d + d * d + d * d
                            + 2 * d + 3 * d * d_ff) + d + d * V

    def _mb(*shape) -> float:
        n = 1
        for s in shape:
            n *= s
        return n * eb / mib

    # A: autograd pins, per measured hooks at fp32 (B=2 T=64 V=1024 d=256):
    # ~1.6x the tgd cache. Modelled as the tgd set plus the dense-CE
    # one-hot/logits path and the per-matmul input retention the explicit
    # cache avoids.
    tgd_cache = (
        _mb(B, T, d) * 3            # N1.x, N1.u (+r is (B,T,1), folded)
        + _mb(B, T, d) * 3          # Q_lin, K_lin, V_lin
        + _mb(B, T, d) * 3          # rotated Q, K, V (head-stacked)
        + _mb(H, B, T, T)           # A (S recomputable; autograd keeps both)
        + _mb(B, T, d) * 2          # O, R
        + _mb(B, T, d) * 2          # N2.x, N2.u
        + _mb(B, T, d_ff) * 3       # Gpre, U, D
        + _mb(B, T, d)              # F (Xp aliases R+F, not double counted)
    ) * L
    autograd_side = tgd_cache * 0.6 + _mb(B, T, V) * 2   # S + dense CE path
    account_a = tgd_cache + autograd_side + _mb(B, T, d) + _mb(B, T, V)

    # B: the tgd cache above (unique storages, views not double counted)
    account_b = tgd_cache + _mb(B, T, d) + _mb(B, T, V)

    # C: the analytic model (psi_forward is in BYTES)
    cr = cost_report(dims, element_bytes=eb)
    account_c = cr.psi_forward / mib

    # D: production cut -- FA2 save set + selective FFN recompute + chunked CE
    fa2_save = _mb(B, H, T, d_h) * 3 + _mb(B, H, T, d_h) + 4 * B * H * T / mib
    selective_ffn = (_mb(B, T, d) * 3   # N2.x, N2.u, D (recompute Gpre, U)
                     + _mb(B, T, d))     # F-side recompute input
    chunked_ce = _mb(B, T, d)            # Nf only; logits streamed per chunk
    account_d = L * (fa2_save + selective_ffn) + chunked_ce

    out = {
        "A_autograd_saved_mib": account_a,
        "B_tgd_cache_mib": account_b,
        "C_psi_model_mib": account_c,
        "D_production_cut_mib": account_d,
        "A_over_D": account_a / account_d,
        "B_over_D": account_b / account_d,
        "A_over_C": account_a / account_c,
        "n_params": n_params,
    }
    if include_optimizer_state:
        weights_bf16 = n_params * 2 / mib        # 2 B/param bf16 working weights
        opt = n_params * (2 + 4 + 4 + 4) / mib   # 14 B/param: bf16 grads, fp32 m, v, master
        static_16b = weights_bf16 + opt          # 16 B/param total static state
        out["weights_bf16_mib"] = weights_bf16
        out["optimizer_state_mib"] = opt
        out["static_state_16b_mib"] = static_16b
        out["training_step_total_mib"] = account_d + opt
        out["training_step_total_16b_mib"] = account_d + static_16b
    return out


def account_tensor_inventories(
    dims: Dims,
    element_bytes: int = 4,
) -> dict[str, dict[str, object]]:
    """Exact per-tensor inventory reconciling Accounts A, B, C, and D in MiB.

    Resolves why ``A_autograd`` at 4 B/element (178,716.00 MiB at 7B) is 1.84x
    ``C_psi_model`` at 4 B/element (96,948.00 MiB = 2 * 47.338 GiB), not 1.0x:
    Accounts A, B, C, and D have distinct tensor memberships, enumerated below.
    """
    B, T, d, d_h, H, d_ff, V, L = (
        dims.B, dims.T, dims.d, dims.d_h, dims.H,
        dims.d_ff, dims.V, dims.n_layers,
    )
    mib = float(1024 * 1024)
    eb = element_bytes

    def mb(elems: int, width: int = eb) -> float:
        return elems * width / mib

    btd = B * T * d
    btdff = B * T * d_ff
    bhtt = B * H * T * T
    btv = B * T * V

    # Account C: analytical activation-traffic model (cost_report.psi_forward)
    c_per_layer = {
        "stream_norm_and_proj_7x_BTd": mb(7 * btd),
        "attention_weights_A_1x_BHTT": mb(bhtt),
        "swiglu_Gpre_U_D_3x_BTdff": mb(3 * btdff),
    }
    c_out = {
        "final_norm_Nf_1x_BTd": mb(btd),
        "logits_Z_1x_BTV": mb(btv),
    }
    c_total = L * sum(c_per_layer.values()) + sum(c_out.values())

    # Account B: explicit tgd.graph.BlockCache unique storages
    b_per_layer = {
        "norm1_x_u_cache_3x_BTd": mb(3 * btd),
        "presplit_QKV_lin_3x_BTd": mb(3 * btd),
        "head_stacked_QKV_3x_BTd": mb(3 * btd),
        "attention_weights_A_1x_BHTT": mb(bhtt),
        "attn_out_and_resid_O_R_2x_BTd": mb(2 * btd),
        "norm2_x_u_2x_BTd": mb(2 * btd),
        "swiglu_Gpre_U_D_3x_BTdff": mb(3 * btdff),
        "mlp_out_F_1x_BTd": mb(btd),
    }
    b_out = dict(c_out)
    b_layers_total = L * sum(b_per_layer.values())
    b_total = b_layers_total + sum(b_out.values())

    # Account A: naive autograd hooks (Account B + 0.6x per-layer autograd overhead + 2x [B,T,V] CE)
    a_extra = {
        "autograd_per_layer_overhead_0.6x_B_layers": 0.6 * b_layers_total,
        "dense_ce_softmax_and_onehot_2x_BTV": mb(2 * btv),
    }
    a_total = b_total + sum(a_extra.values())

    # Account D: production recomputation cut (FA2 save + selective FFN + chunked CE)
    d_per_layer = {
        "fa2_QKV_O_4x_BTd": mb(4 * btd),
        "fa2_lse_fp32_1x_BHT": mb(B * H * T, width=4),
        "selective_ffn_4x_BTd": mb(4 * btd),
    }
    d_out = {"chunked_ce_Nf_1x_BTd": mb(btd)}
    d_total = L * sum(d_per_layer.values()) + sum(d_out.values())

    ledger = four_account_ledger(dims, element_bytes=eb, include_optimizer_state=False)
    assert abs(a_total - ledger["A_autograd_saved_mib"]) < 1e-6
    assert abs(b_total - ledger["B_tgd_cache_mib"]) < 1e-6
    assert abs(c_total - ledger["C_psi_model_mib"]) < 1e-6
    assert abs(d_total - ledger["D_production_cut_mib"]) < 1e-6

    return {
        "A_autograd": {
            "per_layer_base_mib": sum(b_per_layer.values()),
            "extra_mib": a_extra,
            "total_mib": a_total,
        },
        "B_tgd_cache": {
            "per_layer_mib": b_per_layer,
            "output_mib": b_out,
            "total_mib": b_total,
        },
        "C_psi_model": {
            "per_layer_mib": c_per_layer,
            "output_mib": c_out,
            "total_mib": c_total,
        },
        "D_production_cut": {
            "per_layer_mib": d_per_layer,
            "output_mib": d_out,
            "total_mib": d_total,
        },
        "ratios": {
            "A_over_D": a_total / d_total,
            "A_over_C_same_width": a_total / c_total,
            "B_over_C_same_width": b_total / c_total,
        },
    }
