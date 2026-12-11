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


def autograd_saved_bytes_analytic(
    dims: Dims,
    element_bytes: int = 4,
    *,
    bf16_norm_promote: bool | None = None,
) -> dict[str, object]:
    """Exact unique-storage activation bytes pinned by PyTorch autograd hooks.

    Closed-form byte inventory of every non-parameter storage saved by
    ``torch.autograd.graph.saved_tensors_hooks`` during
    :func:`tgd.graph.model_forward` on the canonical Pre-RMSNorm decoder:

    Per decoder block (``L`` blocks):
      * ``4 x [B, T, d]`` norm inputs & unit vectors (``X_ell, u^(1), R_ell, u^(2)``)
        at ``norm_eb`` (promoted to ``float32`` in ``tgd.rmsnorm`` when ``eb == 2``)
      * ``6 x [B, T, d]`` matmul/attention operands (``N^(1), Q, K, V, O, N^(2)``) at ``eb``
      * ``4 x [B, T, d_ff]`` SwiGLU tensors (``G^pre, U, G, D``) at ``eb``
      * ``1 x [H, B, T, T]`` softmax probabilities ``A`` at ``eb``
        (``SoftmaxBackward0`` saves ``A`` only, not pre-softmax scores ``S``)
      * ``2 x [B, T, 1]`` RMS denominators (``r^(1), r^(2)``) at ``norm_eb``
      * ``2 x [T, d]`` per-head RoPE ``cos``/``sin`` tables (``4*H`` tensors of
        ``(T, d_h/2)`` in ``tgd.graph.block_forward``) at ``rope_eb``
      * plus ``2 x [d]`` ``fp32`` gain copies when ``bf16_norm_promote`` is active

    Output / embedding side:
      * ``2 x [B, T, d]`` final-norm input & unit vector (``X_L, u_f``) at ``norm_eb``
      * ``1 x [B, T, d]`` final-norm output ``N_f`` (input to ``W_out``) at ``eb``
      * ``1 x [B, T, 1]`` final-norm denominator ``r_f`` at ``norm_eb``
      * ``1 x [B, T, V]`` ``log_p`` (saved by ``LogSoftmaxBackward0``) at ``eb``
      * ``2 x [B, T]`` ``int64`` index tensors (input tokens ``x`` and targets ``y``, 8 B/el)
      * plus ``1 x [d]`` ``fp32`` gain copy when ``bf16_norm_promote`` is active

    Verified against live :func:`measure_autograd_saved_tensors` execution to
    exact 0-byte discrepancy across shapes and dtypes (``fp32``, ``bf16``, ``fp64``).
    """
    B, T, d, H, d_ff, V, L = (
        dims.B, dims.T, dims.d, dims.H, dims.d_ff, dims.V, dims.n_layers,
    )
    eb = int(element_bytes)
    promote = (eb == 2) if bf16_norm_promote is None else bool(bf16_norm_promote)
    norm_eb = 4 if promote else eb
    rope_eb = 4 if promote else eb

    btd = B * T * d
    btdff = B * T * d_ff
    bhtt = B * H * T * T
    btv = B * T * V
    bt = B * T

    per_layer_bytes: dict[str, int] = {
        "norm_inputs_and_unit_vecs_4x_BTd": 4 * btd * norm_eb,
        "matmul_and_attn_operands_6x_BTd": 6 * btd * eb,
        "swiglu_Gpre_U_G_D_4x_BTdff": 4 * btdff * eb,
        "attention_probs_A_1x_BHTT": bhtt * eb,
        "rmsnorm_denominators_r1_r2_2x_BT1": 2 * bt * norm_eb,
        "rope_per_head_cos_sin_2x_Td": 2 * T * d * rope_eb,
    }
    if promote:
        per_layer_bytes["rmsnorm_promoted_gains_2x_d"] = 2 * d * 4

    output_bytes: dict[str, int] = {
        "final_norm_X_L_u_f_2x_BTd": 2 * btd * norm_eb,
        "final_norm_Nf_1x_BTd": btd * eb,
        "final_norm_r_f_1x_BT1": bt * norm_eb,
        "log_softmax_logp_1x_BTV": btv * eb,
        "token_and_target_ids_2x_BT_int64": 2 * bt * 8,
    }
    if promote:
        output_bytes["final_norm_promoted_gain_1x_d"] = d * 4

    layer_sum = sum(per_layer_bytes.values())
    out_sum = sum(output_bytes.values())
    total_bytes = L * layer_sum + out_sum
    return {
        "per_layer_bytes": per_layer_bytes,
        "output_bytes": output_bytes,
        "per_layer_total_bytes": layer_sum,
        "output_total_bytes": out_sum,
        "total_bytes": total_bytes,
        "element_bytes": eb,
        "norm_element_bytes": norm_eb,
        "rope_element_bytes": rope_eb,
        "bf16_norm_promote": promote,
    }


def measure_autograd_saved_tensors(
    dims: Dims,
    *,
    dtype=None,
    seed: int = 11,
    run_backward: bool = True,
) -> dict[str, object]:
    """Instrument a live canonical forward/backward pass with ``saved_tensors_hooks``.

    Runs :func:`tgd.graph.model_forward` under
    ``torch.autograd.graph.saved_tensors_hooks``, deduplicates every saved
    tensor by ``untyped_storage().data_ptr()``, excludes parameter storages,
    sums unique ``untyped_storage().nbytes()``, and reconciles the measured
    byte total against :func:`autograd_saved_bytes_analytic`.
    """
    import torch
    from .graph import BlockParams, model_forward

    dt = torch.float32 if dtype is None else dtype
    eb = torch.tensor([], dtype=dt).element_size()
    promote = dt in (torch.float16, torch.bfloat16)

    g = torch.Generator().manual_seed(seed)

    def _p(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=g, dtype=dt) * 0.02).requires_grad_(True)

    E = _p(dims.V, dims.d)
    blocks = [
        BlockParams(
            g1=torch.ones(dims.d, dtype=dt, requires_grad=True),
            W_Q=_p(dims.d, dims.d),
            W_K=_p(dims.d, dims.d),
            W_V=_p(dims.d, dims.d),
            W_O=_p(dims.d, dims.d),
            g2=torch.ones(dims.d, dtype=dt, requires_grad=True),
            W_g=_p(dims.d, dims.d_ff),
            W_u=_p(dims.d, dims.d_ff),
            W_d=_p(dims.d_ff, dims.d),
        )
        for _ in range(dims.L)
    ]
    gf = torch.ones(dims.d, dtype=dt, requires_grad=True)
    W_out = _p(dims.d, dims.V)

    param_ptrs: set[int] = {
        E.untyped_storage().data_ptr(),
        gf.untyped_storage().data_ptr(),
        W_out.untyped_storage().data_ptr(),
    }
    for blk in blocks:
        for t in blk:
            param_ptrs.add(t.untyped_storage().data_ptr())

    x = torch.randint(0, dims.V, (dims.B, dims.T), generator=g)
    y = torch.randint(0, dims.V, (dims.B, dims.T), generator=g)

    saved_refs: list[torch.Tensor] = []

    def _pack(t: torch.Tensor) -> torch.Tensor:
        saved_refs.append(t)
        return t

    def _unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        loss, _ = model_forward(E, x, blocks, gf, W_out, dims, y=y)

    # Holding saved_refs keeps every storage live so data_ptr uniquely identifies storages.
    uniq_act: dict[int, tuple[int, tuple[int, ...], str]] = {}
    uniq_param: dict[int, int] = {}
    for t in saved_refs:
        st = t.untyped_storage()
        ptr = st.data_ptr()
        nb = int(st.nbytes())
        if ptr in param_ptrs:
            uniq_param[ptr] = nb
        elif ptr not in uniq_act:
            uniq_act[ptr] = (nb, tuple(t.shape), str(t.dtype))

    if run_backward:
        loss.backward()

    by_shape_dtype: dict[tuple[tuple[int, ...], str, int], int] = {}
    for nb, sh, dt_str in uniq_act.values():
        key = (sh, dt_str, nb)
        by_shape_dtype[key] = by_shape_dtype.get(key, 0) + 1

    measured_bytes = sum(v[0] for v in uniq_act.values())
    analytic = autograd_saved_bytes_analytic(
        dims, element_bytes=eb, bf16_norm_promote=promote
    )
    analytic_bytes = int(analytic["total_bytes"])
    byte_diff = measured_bytes - analytic_bytes
    mib = float(1024 * 1024)
    return {
        "dtype": str(dt),
        "element_bytes": eb,
        "seed": seed,
        "hook_call_count": len(saved_refs),
        "unique_activation_storages": len(uniq_act),
        "unique_param_storages": len(uniq_param),
        "measured_activation_bytes": measured_bytes,
        "measured_activation_mib": measured_bytes / mib,
        "analytic_activation_bytes": analytic_bytes,
        "analytic_activation_mib": analytic_bytes / mib,
        "byte_diff": byte_diff,
        "by_shape_dtype": by_shape_dtype,
        "loss": float(loss.detach().item()),
    }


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
        """(phase, Phi, Psi) rows for the cost-model table."""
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

    * **A -- autograd saved-tensor bytes**: exact unique-storage byte sum pinned
      by ``torch.autograd.graph.saved_tensors_hooks`` on the canonical
      :func:`tgd.graph.model_forward` graph (see
      :func:`autograd_saved_bytes_analytic` and
      :func:`measure_autograd_saved_tensors`). Verified to 0-byte discrepancy
      against live PyTorch execution across shapes and dtypes.
    * **B -- ``tgd`` BlockCache unique storage bytes**: the union of the
      storages the explicit cache pins (no double counting of views; includes
      the dead-for-the-reverse tensors the default cache still carries).
    * **C -- ``psi_block + psi_out``**: the analytic activation-traffic model
      of this module, ``L * psi_block + psi_out``.
    * **D -- production cut**: FlashAttention-2's saved set
      ``{Q, K, V, O, lse}`` per layer plus four ``[B, T, d]`` block/norm
      boundary tensors (``X_ell`` [``N1.x``], ``N1.u``, ``R_ell`` [``N2.x``],
      and ``N2.u``; recomputing ``G^pre, U, G, D`` of shape ``[B, T, d_ff]``
      on the fly from ``N^(2) = N2.u * g^(2)``, zero ``[B, T, d_ff]`` saved),
      plus a chunked cross-entropy that saves only ``N_f`` (``[B, T, d]``) and
      never materialises the full ``[B, T, V]`` logits twice. This is the floor
      a real training loop approaches.

    ``include_optimizer_state`` adds the training-step static state under a
    consistent precision policy matching ``element_bytes``:

    * **Mixed-precision bf16/fp32 (``element_bytes == 2``)**:
      ``2 B/param`` bf16 working weights + ``14 B/param`` optimizer-side state
      (``2 B`` bf16 grads + ``4 B`` fp32 master + ``4 B`` fp32 Adam ``m`` +
      ``4 B`` fp32 Adam ``v``) = ``16 B/param`` static state, combined with
      ``bf16`` activations (``fp32`` ``lse``).
    * **Pure fp32 (``element_bytes == 4``)**:
      ``4 B/param`` fp32 weights + ``12 B/param`` optimizer-side state
      (``4 B`` fp32 grads + ``4 B`` fp32 Adam ``m`` + ``4 B`` fp32 Adam ``v``)
      = ``16 B/param`` static state, combined with ``fp32`` activations.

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

    # A: exact unique-storage activation bytes from torch.autograd.graph.saved_tensors_hooks
    # on tgd.graph.model_forward (replaces prior synthetic 0.6x multiplier).
    a_info = autograd_saved_bytes_analytic(dims, element_bytes=eb, bf16_norm_promote=(eb == 2))
    account_a = int(a_info["total_bytes"]) / mib

    # B: explicit tgd BlockCache analytical inventory (unique storages, views not double counted)
    tgd_cache = (
        _mb(B, T, d) * 3            # N1.x, N1.u (+r is (B,T,1), folded)
        + _mb(B, T, d) * 3          # Q_lin, K_lin, V_lin
        + _mb(B, T, d) * 3          # rotated Q, K, V (head-stacked)
        + _mb(H, B, T, T)           # A
        + _mb(B, T, d) * 2          # O, R
        + _mb(B, T, d) * 2          # N2.x, N2.u
        + _mb(B, T, d_ff) * 3       # Gpre, U, D
        + _mb(B, T, d)              # F (Xp aliases R+F, not double counted)
    ) * L
    account_b = tgd_cache + _mb(B, T, d) + _mb(B, T, V)

    # C: the analytic model (psi_forward is in BYTES)
    cr = cost_report(dims, element_bytes=eb)
    account_c = cr.psi_forward / mib

    # D: production cut -- FA2 save set + selective boundary/FFN recompute + chunked CE
    # Per layer, outside {Q, K, V, O, lse}, retain strictly four [B, T, d] tensors:
    # N1.x (= X_ell), N1.u, N2.x (= R_ell), N2.u (recomputing [B, T, d_ff] SwiGLU
    # tensors G^pre, U, G, D on the fly from N^(2) = N2.u * g^(2); tiny [B, T, 1]
    # denominators r^(1), r^(2) are recomputed or folded). Zero [B, T, d_ff] saved.
    fa2_save = _mb(B, H, T, d_h) * 3 + _mb(B, H, T, d_h) + 4 * B * H * T / mib
    selective_ffn = _mb(B, T, d) * 4     # N1.x (= X_ell), N1.u, N2.x (= R_ell), N2.u
    chunked_ce = _mb(B, T, d)            # Nf only; logits streamed per chunk
    account_d = L * (fa2_save + selective_ffn) + chunked_ce
    # Optional Ch. 12 F2 repair delta: promoting saved O from 2B to 4B adds L*B*T*d*(4-eb) B
    fp32_o_delta_mib = (L * B * T * d * max(0, 4 - eb)) / mib
    account_d_fp32_o = account_d + fp32_o_delta_mib

    out: dict[str, object] = {
        "A_autograd_saved_mib": account_a,
        "B_tgd_cache_mib": account_b,
        "C_psi_model_mib": account_c,
        "D_production_cut_mib": account_d,
        "D_prod_with_fp32_O_mib": account_d_fp32_o,
        "A_over_D": account_a / account_d,
        "B_over_D": account_b / account_d,
        "A_over_C": account_a / account_c,
        "n_params": n_params,
        "element_bytes": eb,
    }
    if include_optimizer_state:
        if eb == 4:
            # Pure fp32: 4 B weights + 12 B (fp32 grad + fp32 m + fp32 v) = 16 B/param
            weights_active = n_params * 4 / mib
            opt_consistent = n_params * (4 + 4 + 4) / mib
            policy = "fp32_pure_16b"
        else:
            # Mixed bf16/fp32 (or fp8 activations with bf16 working weights):
            # 2 B bf16 weights + 14 B (bf16 grad + fp32 master + fp32 m + fp32 v) = 16 B/param
            weights_active = n_params * 2 / mib
            opt_consistent = n_params * (2 + 4 + 4 + 4) / mib
            policy = "bf16_mixed_16b"
        weights_bf16 = n_params * 2 / mib
        opt_14b = n_params * (2 + 4 + 4 + 4) / mib
        static_16b = n_params * 16 / mib
        out["precision_policy"] = policy
        out["weights_mib"] = weights_active
        out["weights_bf16_mib"] = weights_bf16
        out["optimizer_state_mib"] = opt_consistent
        out["optimizer_state_14b_mixed_mib"] = opt_14b
        out["static_state_16b_mib"] = static_16b
        out["training_step_total_mib"] = account_d + opt_consistent
        out["training_step_total_16b_mib"] = account_d + static_16b
        out["training_step_total_16b_fp32_O_mib"] = account_d_fp32_o + static_16b
    return out


def account_tensor_inventories(
    dims: Dims,
    element_bytes: int = 4,
) -> dict[str, dict[str, object]]:
    """Exact per-tensor inventory reconciling Accounts A, B, C, and D in MiB.

    Account A enumerates the exact non-parameter unique storages saved by
    ``torch.autograd.graph.saved_tensors_hooks`` on
    :func:`tgd.graph.model_forward` (verified to 0-byte error by
    :func:`measure_autograd_saved_tensors`). Accounts B, C, and D enumerate
    their respective tensor memberships at the same ``element_bytes``.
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

    # Account B: explicit tgd.graph.BlockCache analytical storage inventory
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

    # Account A: exact torch.autograd.graph.saved_tensors_hooks inventory
    a_info = autograd_saved_bytes_analytic(dims, element_bytes=eb, bf16_norm_promote=(eb == 2))
    a_per_layer = {k: v / mib for k, v in a_info["per_layer_bytes"].items()}  # type: ignore[union-attr]
    a_out = {k: v / mib for k, v in a_info["output_bytes"].items()}           # type: ignore[union-attr]
    a_total = int(a_info["total_bytes"]) / mib

    # Account D: production recomputation cut (FA2 save + 4x[B,T,d] boundary/FFN + chunked CE)
    d_per_layer = {
        "fa2_QKV_O_4x_BTd": mb(4 * btd),
        "fa2_lse_fp32_1x_BHT": mb(B * H * T, width=4),
        "selective_ffn_boundary_4x_BTd": mb(4 * btd),
    }
    d_out = {"chunked_ce_Nf_1x_BTd": mb(btd)}
    d_total = L * sum(d_per_layer.values()) + sum(d_out.values())

    ledger = four_account_ledger(dims, element_bytes=eb, include_optimizer_state=False)
    assert abs(a_total - float(ledger["A_autograd_saved_mib"])) < 1e-6
    assert abs(b_total - float(ledger["B_tgd_cache_mib"])) < 1e-6
    assert abs(c_total - float(ledger["C_psi_model_mib"])) < 1e-6
    assert abs(d_total - float(ledger["D_production_cut_mib"])) < 1e-6

    return {
        "A_autograd": {
            "per_layer_mib": a_per_layer,
            "output_mib": a_out,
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
