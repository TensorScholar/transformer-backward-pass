"""Chapter 12 verification -- tiling, byte counts, and tiled GQA backpropagation.

Turns every claim into an assertion:

  1. matmul_tiled (3D M, N, K tiling) equals matmul_naive, elementwise;
  2. the ANALYTIC byte model matches an instrumented execution of the real
     loops -- so the numbers quoted in the chapter are counted, not asserted;
  3. the tiled/naive HBM reduction approaches T and matches it at scale,
     with bounded 2*T^2*e SRAM tile working set;
  4. online_softmax equals standard_attention, and its returned log-sum-exp is
     exact against a float64 reference (including -inf masked-block guards);
  5. online_softmax is CORRECT WITHOUT RESCALING ONLY BY ACCIDENT -- the
     un-rescaled variant is shown to be wrong, because that rescaling is the
     whole trick and an unchecked implementation of it fails silently;
  6. the N^2 cliff at N=8192, d=128, float16 (single-read vs tile-streamed).

Usage:  python ch12_kernels_verify.py [--reduced-canonical]
Marker: CH12_KERNELS_VERIFY_PASSED

``--reduced-canonical`` (or the environment variable
``TBP_REDUCED_CANONICAL=1``) skips only the full canonical ``T=4096,
d=2048`` blocks, whose fp64 dense references allocate multi-GB score
tensors and need a >8 GB host. Every sweep, contract, mutation control,
instrumented-accounting and SRAM check still runs at its full shape; the
skipped blocks are reported as such. The default is the full suite, which
is what the committed ``ch12_kernels_verify_output_v1.0.txt`` records.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
for _p in (_HERE.parent, _HERE.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                                  # noqa: E402
import torch                                                        # noqa: E402

from tgd import kernels as KN                                       # noqa: E402

FAILURES: list[str] = []

#: Skip only the multi-GB canonical T=4096 d=2048 blocks (fp64 dense
#: references need >8 GB RAM). Selected by --reduced-canonical or
#: TBP_REDUCED_CANONICAL=1; every other check runs at full shape.
REDUCED_CANONICAL = ("--reduced-canonical" in sys.argv
                     or os.environ.get("TBP_REDUCED_CANONICAL") == "1")
FULL_CANONICAL = not REDUCED_CANONICAL


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"  ok    {msg}")
    else:
        print(f"  FAIL  {msg}")
        FAILURES.append(msg)
    assert cond, msg


def main() -> None:
    print("=" * 78)
    print("Chapter 12 -- Memory-Access Contracts, Tiling, and Tiled GQA Backpropagation")
    print(f"Environment: Python {sys.version.split()[0]} | torch {torch.__version__} | numpy {np.__version__} | mode={'reduced-canonical' if REDUCED_CANONICAL else 'full-canonical'}")
    print("Seeds: matmul=0, online_softmax=1 (20-seed spread 0..19), mask=17, R1=101, R2=303, F1-F3/swamp=505, peaked=777")
    print(KN.COUNTING_MODEL)
    print("=" * 78)

    # ---- 1 & 2. equivalence and the analytic byte model ------------------
    print("\n[1] tiled matmul == naive matmul, and both are byte-counted")
    for (M, K, N, T) in ((64, 64, 64, 16), (96, 48, 32, 16), (64, 64, 64, 8)):
        rng = np.random.default_rng(0)
        A = rng.standard_normal((M, K))
        B = rng.standard_normal((K, N))
        t0 = time.perf_counter()
        Cn, bn = KN.matmul_naive(A, B, element_bytes=2)
        tn = time.perf_counter() - t0
        t0 = time.perf_counter()
        Ct, bt = KN.matmul_tiled(A, B, T, element_bytes=2)
        tt = time.perf_counter() - t0
        err = float(np.abs(Cn - Ct).max())
        print(f"    {M}x{K}x{N} T={T}: naive {tn:.2f}s {bn}")
        print(f"    {'':{len(f'{M}x{K}x{N} T={T}')}} tiled {tt:.2f}s {bt}")
        check(err < 1e-9,
              f"{M}x{K}x{N} T={T}: outputs agree to {err:.2e}")

        # the analytic model must reproduce the instrumented count exactly
        pred_n = (2 * M * N * K + M * N) * 2
        pred_t = (2 * M * N * K // T + M * N) * 2
        pred_sram_peak = KN.gemm_tile_sram_bytes(T, element_bytes=2, num_stages=1)
        pred_sram_wr = (2 * M * N * K // T) * 2
        pred_sram_rd = (2 * M * N * K) * 2
        check(bn.vram_total == pred_n,
              f"{M}x{K}x{N}: instrumented naive HBM {bn.vram_total} B == "
              f"analytic e*(2*M*N*K + M*N) = {pred_n} B")
        check(bt.vram_total == pred_t,
              f"{M}x{K}x{N} T={T}: instrumented tiled HBM {bt.vram_total} B "
              f"== analytic e*(2*M*N*K/T + M*N) = {pred_t} B")
        check(bt.sram_peak_bytes == pred_sram_peak
              and bt.sram_write == pred_sram_wr
              and bt.sram_read == pred_sram_rd,
              f"{M}x{K}x{N} T={T}: 3D (M,N,K) SRAM peak={bt.sram_peak_bytes} B "
              f"(2*T^2*e), write={bt.sram_write} B, read={bt.sram_read} B")

    # ---- 3. the reduction factor, at scale -------------------------------
    print("\n[2] the HBM reduction factor and 3D SRAM footprint, analytically")
    M = K = N = 1024
    print(f"    {'tile':>5} {'SRAM KiB':>9} {'K/T':>5} {'naive HBM':>13} {'tiled HBM':>13} "
          f"{'reduction':>10} {'T':>5} {'naive iota':>11} {'tiled iota':>11}")
    for T in (8, 16, 32, 64, 128):
        r = KN.tiling_reduction(M, K, N, T, element_bytes=2)
        print(f"    {T:>5} {r['sram_tile_kib']:>8.2f} {r['k_steps']:>5} "
              f"{r['naive_vram_bytes'] / 1e6:>11.1f} MB "
              f"{r['tiled_vram_bytes'] / 1e6:>11.3f} MB "
              f"{r['reduction']:>9.2f}x {r['predicted_reduction']:>5.0f} "
              f"{r['naive_intensity']:>11.4f} {r['tiled_intensity']:>11.2f}")
        check(abs(r["reduction"] / r["predicted_reduction"] - 1) < 0.1,
              f"T={T}: reduction {r['reduction']:.2f}x is within 10% of the "
              f"predicted T = {r['predicted_reduction']:.0f}x")
    r32 = KN.tiling_reduction(M, K, N, 32, element_bytes=2)
    r128 = KN.tiling_reduction(M, K, N, 128, element_bytes=2)
    r256 = KN.tiling_reduction(M, K, N, 256, element_bytes=2)
    check(r32["reduction"] > 25,
          f"at 1024^3 with 32x32 tiles the reduction is "
          f"{r32['reduction']:.2f}x")
    check(r32["naive_intensity"] < 1.0,
          f"and the naive kernel's arithmetic intensity is "
          f"{r32['naive_intensity']:.4f} FLOP/B -- below 1, so it is "
          f"memory-bound by Chapter 9's criterion")
    check(r128["sram_tile_kib"] == 64.0 and r128["k_steps"] == 8
          and r128["macs_per_k_tile"] == 128 ** 3
          and r128["macs_per_output_tile"] == 128 * 128 * 1024
          and r256["sram_tile_kib"] == 256.0,
          f"3D (M,N,K) tiling SRAM footprint: T=128 uses {r128['sram_tile_kib']:.1f} KiB "
          f"(2*T^2*e, <= H100 227 KiB; double-buffered 128 KiB <= 227 KiB; K/T={r128['k_steps']} "
          f"steps of T^3 MACs), whereas T=256 requires {r256['sram_tile_kib']:.1f} KiB > 227 KiB")

    # ---- 4 & 5. the online softmax, and why the rescaling is the trick ----
    print("\n[3] online softmax == standard attention")
    for (N, d, blk) in ((32, 8, 8), (64, 16, 16), (48, 8, 32)):
        rng = np.random.default_rng(1)
        Q = rng.standard_normal((N, d)) * 2.0
        Kk = rng.standard_normal((N, d)) * 2.0
        V = rng.standard_normal((N, d))
        O_ref, _ = KN.standard_attention(Q, Kk, V)
        O_on, lse = KN.online_softmax(Q, Kk, V, block=blk)
        err = float(np.abs(O_ref - O_on).max())
        # exact reference log-sum-exp in float64 (scaled by 1/sqrt(d_h))
        S = (Q @ Kk.T) / math.sqrt(d)
        m = S.max(axis=-1, keepdims=True)
        lse_ref = (m[:, 0] + np.log(np.exp(S - m).sum(axis=-1)))
        lse_err = float(np.abs(lse - lse_ref).max())
        print(f"    N={N} d={d} block={blk}: max |O difference| = {err:.3e}, "
              f"max |lse difference| = {lse_err:.3e}")
        check(err < 1e-12,
              f"N={N} block={blk}: online softmax reproduces standard "
              f"attention to {err:.2e}")
        check(lse_err < 1e-12,
              f"N={N} block={blk}: the returned log-sum-exp is exact "
              f"({lse_err:.2e}) -- this is what a real kernel carries")

    # Masked-block -inf safety (leading masked block, B_q > B_kv causal diagonal, all-masked row)
    rng_m = np.random.default_rng(17)
    N_m, d_m = 32, 8
    Qm = rng_m.standard_normal((N_m, d_m))
    Km = rng_m.standard_normal((N_m, d_m))
    Vm = rng_m.standard_normal((N_m, d_m))
    # Case A: causal mask with B_q=16 > B_kv=8 (early rows see all -inf on later blocks)
    causal_mask = np.where(np.tril(np.ones((N_m, N_m), dtype=bool)), 0.0, -np.inf)
    O_cm_ref, _ = KN.standard_attention(Qm, Km, Vm, mask=causal_mask)
    O_cm_on, lse_cm = KN.online_softmax(Qm, Km, Vm, block=8, mask=causal_mask)
    cm_err = float(np.abs(O_cm_ref - O_cm_on).max())
    check(np.all(np.isfinite(O_cm_on)) and cm_err < 1e-12,
          f"masked online_softmax (causal B_q>B_kv): finite and exact to {cm_err:.2e}")
    # Case B: leading masked block (first 8 keys masked for all rows) + fully masked row 0
    lead_mask = np.zeros((N_m, N_m), dtype=float)
    lead_mask[:, :8] = -np.inf
    lead_mask[0, :] = -np.inf
    O_lm_ref_full, _ = KN.standard_attention(Qm, Km, Vm, mask=lead_mask)
    O_lm_on, lse_lm = KN.online_softmax(Qm, Km, Vm, block=8, mask=lead_mask)
    lm_err = float(np.abs(O_lm_ref_full - O_lm_on).max())
    check(np.all(np.isfinite(O_lm_ref_full)) and np.all(np.isfinite(O_lm_on))
          and float(np.abs(O_lm_on[0]).max()) == 0.0
          and lse_lm[0] == -np.inf and lm_err < 1e-12,
          f"masked online_softmax (leading -inf block + all-masked row): zero NaNs, "
          f"valid rows exact to {lm_err:.2e}")

    # ---- the failure mode this chapter is about ---------------------------
    print("\n[4] the same routine WITHOUT rescaling is silently wrong")
    N, d, blk = 64, 16, 16
    rng = np.random.default_rng(1)
    Q = rng.standard_normal((N, d)) * 2.0
    Kk = rng.standard_normal((N, d)) * 2.0
    V = rng.standard_normal((N, d))
    O_ref, _ = KN.standard_attention(Q, Kk, V)

    # a plausible-looking bug: accumulate Z without rescaling when the block max
    # rises, i.e. sum exp terms expressed in inconsistent units
    m_run = np.full(N, -np.inf)
    l_run = np.zeros(N)
    acc = np.zeros((N, d))
    for s0 in range(0, N, blk):
        s1 = min(s0 + blk, N)
        Sb = (Q @ Kk[s0:s1].T) / math.sqrt(d)
        m_blk = Sb.max(axis=-1)
        m_new = np.maximum(m_run, m_blk)
        alpha = np.exp(m_run - m_new)
        # BUG: l_run is not rescaled by alpha
        l_run = l_run + np.exp(Sb - m_new[:, None]).sum(axis=-1)
        Pb = np.exp(Sb - m_new[:, None])
        acc = acc * alpha[:, None] + Pb @ V[s0:s1]
        m_run = m_new
    O_bad = acc / l_run[:, None]
    err_bad = float(np.abs(O_ref - O_bad).max())
    rel_bad = float(np.abs(O_ref - O_bad).max() / np.abs(O_ref).max())
    O_ok, _ = KN.online_softmax(Q, Kk, V, block=blk)
    err_ok = float(np.abs(O_ref - O_ok).max())
    # 20-seed dispersion check (seeds 0..19) for unrescaled online softmax
    spread_rels: list[float] = []
    for seed_i in range(20):
        rng_i = np.random.default_rng(seed_i)
        Qi = rng_i.standard_normal((N, d)) * 2.0
        Ki = rng_i.standard_normal((N, d)) * 2.0
        Vi = rng_i.standard_normal((N, d))
        Or, _ = KN.standard_attention(Qi, Ki, Vi)
        mr = np.full(N, -np.inf)
        lr = np.zeros(N)
        ac = np.zeros((N, d))
        for s0 in range(0, N, blk):
            s1 = min(s0 + blk, N)
            Sbi = (Qi @ Ki[s0:s1].T) / math.sqrt(d)
            mn = np.maximum(mr, Sbi.max(axis=-1))
            al = np.exp(mr - mn)
            Pbi = np.exp(Sbi - mn[:, None])
            lr = lr + Pbi.sum(axis=-1)
            ac = ac * al[:, None] + Pbi @ Vi[s0:s1]
            mr = mn
        Ob = ac / lr[:, None]
        spread_rels.append(float(np.abs(Or - Ob).max() / np.abs(Or).max()))
    sp_min, sp_med, sp_max = min(spread_rels), float(np.median(spread_rels)), max(spread_rels)
    print(f"    correct   (seed=1): max |difference| = {err_ok:.3e}")
    print(f"    unrescaled(seed=1): max |difference| = {err_bad:.3e} "
          f"({rel_bad:.1%} relative, metric=max|err|/max|O|)")
    print(f"    unrescaled 20-seed range (seeds 0..19): "
          f"min={sp_min:.1%}, median={sp_med:.1%}, max={sp_max:.1%}")
    check(rel_bad > 0.05 and sp_min > 0.20,
          f"dropping the rescale gives {rel_bad:.1%} error at seed=1 "
          f"(20-seed range {sp_min:.1%}..{sp_max:.1%}, median {sp_med:.1%}) -- "
          f"finite, plausible, and not an error")
    check(err_ok < 1e-12, "and the rescaled version is exact")

    # ---- 6. the N^2 cliff ------------------------------------------------
    print("\n[5] the N^2 cliff at N=8192, d=128, float16 (single-read vs tile-streamed)")
    N, d, e = 8192, 128, 2
    mib = float(1024 * 1024)
    std = KN.attention_bytes_standard(N, d, e)
    std_fb = KN.attention_bytes_standard_fwd_bwd(N, d, e)
    for blk in (64, 128, 256):
        fl = KN.attention_bytes_flash(N, d, blk, e)
        print(f"    block={blk:>4}: standard {std['total'] / mib:7.2f} MiB   "
              f"fused(1-read) {fl['total'] / mib:6.2f} MiB   "
              f"saved {(1 - fl['total'] / std['total']) * 100:6.2f}%   "
              f"ratio {std['total'] / fl['total']:6.1f}x")
    fl128 = KN.attention_bytes_flash(N, d, 128, e)
    ratio = std["total"] / fl128["total"]
    print(f"    one N x N score matrix is "
          f"{std['score_matrix_bytes'] / mib:.1f} MiB ({std['score_matrix_bytes'] / 1e6:.1f} MB) in float16")
    print(f"    idealized single-read forward: standard {std['total'] / mib:.2f} MiB vs "
          f"fused {fl128['total'] / mib:.2f} MiB ({ratio:.1f}x)")
    check(std["score_matrix_bytes"] == 128 * 1024 * 1024,
          f"the score matrix alone is {std['score_matrix_bytes'] / mib:.1f} MiB "
          f"(128.0 MiB for 1 head; 4.0 GiB across 32 heads)")
    check(abs(ratio - 65.0) < 0.05,
          f"idealized single-read forward fusion ratio is {ratio:.1f}x at N=8192 (520 vs 8 MiB)")

    # Matched forward+backward idealized single-read comparison (eliminates apples-to-oranges 520/22)
    fb_std_min_mib = std_fb["total_min"] / mib
    fb_std_full_mib = std_fb["total_full"] / mib
    fb_fl_mib = fl128["idealized_fwd_bwd_single_read_total"] / mib
    fb_ratio_min = std_fb["total_min"] / fl128["idealized_fwd_bwd_single_read_total"]
    fb_ratio_full = std_fb["total_full"] / fl128["idealized_fwd_bwd_single_read_total"]
    print(f"    matched idealized fwd+bwd (1-read): standard {fb_std_min_mib:.1f} MiB (min) / "
          f"{fb_std_full_mib:.1f} MiB (full) vs fused {fb_fl_mib:.2f} MiB "
          f"({fb_ratio_min:.1f}x / {fb_ratio_full:.1f}x)")
    check(fb_std_min_mib == 920.0 and fb_std_full_mib == 1176.0
          and abs(fb_fl_mib - 24.0625) < 1e-6 and fb_ratio_full > 48.0,
          f"matched idealized fwd+bwd ratio is {fb_ratio_min:.1f}x (min, 920.0 MiB) to "
          f"{fb_ratio_full:.1f}x (full unfused, 1,176.0 MiB) vs {fb_fl_mib:.2f} MiB fused")

    # Uncached tile-streamed causal forward traffic (honest boundary-crossing model)
    st32 = KN.attention_bytes_flash_streamed(N, d, B_q=32, B_kv=128, element_bytes=e, causal=True)
    st128 = KN.attention_bytes_flash_streamed(N, d, B_q=128, B_kv=128, element_bytes=e, causal=True)
    _cg = KN.CANONICAL_GQA_REGIME
    gqa_st = KN.attention_bytes_flash_streamed(
        _cg.T, _cg.d_h, B_q=_cg.B_q, B_kv=_cg.B_kv, element_bytes=e,
        B=_cg.B, H_q=_cg.H_q, H_kv=_cg.H_kv, causal=True,
    )
    print(f"    uncached tile-streamed causal fwd (N=8192, d=128, G=1): "
          f"B_q=32 -> {st32['streamed_total_bytes'] / mib:.2f} MiB "
          f"(vs {st32['unfused_total_bytes'] / mib:.1f} MiB unfused, "
          f"4*B_q/d_h={st32['asymptotic_ratio']:.2f}x); "
          f"B_q=128 -> {st128['streamed_total_bytes'] / mib:.2f} MiB "
          f"({st128['unfused_over_streamed']:.2f}x)")
    print(f"    uncached tile-streamed causal fwd (canonical GQA B={_cg.B},H_q={_cg.H_q},"
          f"H_kv={_cg.H_kv},T={_cg.T},B_q={_cg.B_q}): "
          f"{gqa_st['streamed_total_bytes'] / mib:.1f} MiB vs "
          f"{gqa_st['unfused_total_bytes'] / mib:.1f} MiB unfused "
          f"({gqa_st['unfused_over_streamed']:.2f}x)")
    check(abs(st32["streamed_total_bytes"] / mib - 524.0) < 1e-6
          and abs(st128["streamed_total_bytes"] / mib - 134.0) < 1e-6,
          f"uncached tile-streamed causal fwd: B_q=32 moves 524.0 MiB (win is O(T^2) memory "
          f"elimination, not traffic reduction, since 4*B_q/d_h=1.0); B_q=128 drops to 134.0 MiB (3.88x)")
    check(abs(gqa_st["streamed_total_bytes"] / mib - 1120.0) < 1e-6
          and abs(gqa_st["unfused_total_bytes"] / mib - 4176.0) < 1e-6,
          f"canonical GQA (G=4, B_q=32) uncached streamed fwd is 1,120.0 MiB vs 4,176.0 MiB "
          f"unfused (3.73x traffic reduction via GQA head sharing)")

    # scaling in N: standard is quadratic, fused is linear
    print("\n[6] how the two scale with context length (d=128, float16)")
    print(f"    {'N':>7} {'standard GB':>13} {'fused MB':>11} {'ratio':>10} "
          f"{'std / N':>10}")
    for Ns in (1024, 2048, 4096, 8192, 16384, 32768):
        s_ = KN.attention_bytes_standard(Ns, d, e)
        f_ = KN.attention_bytes_flash(Ns, d, 128, e)
        print(f"    {Ns:>7} {s_['total'] / 1e9:>12.2f} G "
              f"{f_['total'] / 1e6:>10.2f} M "
              f"{s_['total'] / f_['total']:>9.1f}x "
              f"{s_['total'] / Ns / 1e3:>9.2f} k")
    ratios = [KN.attention_bytes_standard(Ns, d, e)["total"]
              / KN.attention_bytes_flash(Ns, d, 128, e)["total"]
              for Ns in (1024, 2048, 4096, 8192, 16384, 32768)]
    check(all(b > a for a, b in zip(ratios, ratios[1:])),
          f"the saving GROWS with context length ({ratios[0]:.1f}x -> "
          f"{ratios[-1]:.1f}x), because fused traffic is linear in T and standard "
          f"traffic is quadratic")
    big = KN.attention_bytes_standard(32768, d, e)["total"]
    check(big > 8e9,
          f"at N=32768 standard attention moves {big / 1e9:.1f} GB of scores "
          f"for a single layer -- it does not fit in an 80 GB card alongside "
          f"the model")

    # ---- 7. device context: published HBM/SM specs + estimated SRAM BW ---
    print("\n[7] what those bytes cost: published HBM/SM specs + estimated on-chip SRAM BW")
    print("    (SRAM BW is an architectural estimate: 128 B/clk/SM * SMs * clock; not a datasheet line)")
    print(f"    {'device':<14} {'HBM':>8} {'HBM BW':>10} {'SM/blk':>11} {'SMs':>4} "
          f"{'SRAM BW(est)':>13} {'BW ratio':>9} {'HBM/SM':>11} {'HBM/chip':>10}")
    for name, d_ in KN.DEVICES.items():
        if d_.sram_tb_s == 0:
            print(f"    {name:<14} {d_.vram_gb:>4.0f} GiB {d_.vram_tb_s:>7.3f} TB/s"
                  f" {'--':>11} {'--':>4} {'--':>13} {'--':>9} {'--':>11} {'--':>10}")
            continue
        sm_blk = f"{d_.sram_kb:.0f}/{d_.sram_block_kb:.0f}KiB"
        print(f"    {name:<14} {d_.vram_gb:>4.0f} GiB {d_.vram_tb_s:>7.3f} TB/s"
              f" {sm_blk:>11} {d_.sm_count:>4d} {d_.sram_tb_s:>8.2f} TB/s"
              f" {d_.bandwidth_ratio:>8.2f}x {d_.capacity_ratio_per_sm:>10,.0f}x"
              f" {d_.capacity_ratio_chip:>9,.0f}x")
    h = KN.DEVICES["H100 SXM"]
    a = KN.DEVICES["A100 80GB"]
    ap = KN.DEVICES["A100 80GB PCIe"]
    check(h.bandwidth_ratio > 5 and abs(h.sram_tb_s - 30.92) < 1e-6
          and abs(h.sram_tb_s_from_clock - 30.91968) < 1e-4
          and abs(h.sram_tb_s_boost_ceiling - 33.45408) < 1e-4
          and abs(a.vram_tb_s - 2.039) < 1e-6
          and abs(a.bandwidth_ratio - 19.5 / 2.039) < 1e-6
          and abs(ap.vram_tb_s - 1.935) < 1e-6,
          f"Estimated SRAM/HBM BW ratios (128 B/clk/SM * SMs * clock): "
          f"H100 SXM {h.bandwidth_ratio:.2f}x ({h.sram_tb_s:.2f}/{h.vram_tb_s:.2f} TB/s @ {h.sram_clock_ghz:.3f} GHz FA3; "
          f"boost {h.sram_boost_clock_ghz:.3f} GHz ceiling {h.sram_tb_s_boost_ceiling:.2f} TB/s = {h.sram_tb_s_boost_ceiling / h.vram_tb_s:.2f}x), "
          f"A100 80GB SXM {a.bandwidth_ratio:.2f}x ({a.sram_tb_s:.1f}/{a.vram_tb_s:.3f} TB/s @ 1.410 GHz), "
          f"A100 80GB PCIe {ap.bandwidth_ratio:.2f}x ({ap.sram_tb_s:.1f}/{ap.vram_tb_s:.3f} TB/s)")
    check(abs(h.capacity_ratio_per_sm - h.vram_bytes / h.sram_per_sm_bytes) < 1e-6
          and abs(h.capacity_ratio_chip - h.vram_bytes / h.sram_chip_bytes) < 1e-6
          and 367_000 < h.capacity_ratio_per_sm < 369_000
          and 2_780 < h.capacity_ratio_chip < 2_795,
          f"H100 SXM unit-consistent capacity ratios: {h.capacity_ratio_per_sm:,.1f}x per-SM "
          f"({h.vram_gb:.0f} GiB vs {h.sram_kb:.0f} KiB) and {h.capacity_ratio_chip:,.1f}x "
          f"chip-aggregate ({h.sm_count}*{h.sram_kb:.0f} = {h.sram_chip_kib:,.0f} KiB)")
    check(abs(a.capacity_ratio_per_sm - a.vram_bytes / a.sram_per_sm_bytes) < 1e-6
          and abs(a.capacity_ratio_chip - a.vram_bytes / a.sram_chip_bytes) < 1e-6
          and 511_000 < a.capacity_ratio_per_sm < 512_000
          and 4_730 < a.capacity_ratio_chip < 4_745,
          f"A100 80GB SXM unit-consistent capacity ratios: {a.capacity_ratio_per_sm:,.1f}x per-SM "
          f"({a.vram_gb:.0f} GiB vs {a.sram_kb:.0f} KiB) and {a.capacity_ratio_chip:,.1f}x "
          f"chip-aggregate ({a.sm_count}*{a.sram_kb:.0f} = {a.sram_chip_kib:,.0f} KiB)")

    # ---- 8. time estimates, explicitly labelled -------------------------
    print("\n[8] bandwidth-limited time estimates at H100 & A100 80GB SXM specs (arithmetic only)")
    fl128 = KN.attention_bytes_flash(N, d, 128, e)
    t_std = std["total"] / (h.vram_tb_s * 1e12)
    t_fl = fl128["total"] / (h.vram_tb_s * 1e12)
    t_std_a = std["total"] / (a.vram_tb_s * 1e12)
    t_fl_a = fl128["total"] / (a.vram_tb_s * 1e12)
    print(f"    H100 SXM (3.350 TB/s)  : standard {t_std * 1e3:.3f} ms   "
          f"fused(1-read) {t_fl * 1e6:.2f} us")
    print(f"    A100 80GB SXM (2.039)  : standard {t_std_a * 1e3:.3f} ms   "
          f"fused(1-read) {t_fl_a * 1e6:.2f} us")
    check(t_std > t_fl * 50 and abs(t_std_a * 1e3 - 0.2674) < 1e-3,
          f"idealized single-read memory time drops by {t_std / t_fl:.1f}x "
          f"(H100: {t_std * 1e3:.3f} ms -> {t_fl * 1e6:.2f} us; "
          f"A100 80GB SXM: {t_std_a * 1e3:.3f} ms -> {t_fl_a * 1e6:.2f} us); "
          f"bandwidth estimates only, excluding arithmetic and launch overhead")

    # ---- 9. R1 (dense fp64 autograd) & R3 (tiled fp64 fwd+bwd) -----------
    print("\n[9] R1 & R3 -- tiled GQA online-softmax forward+backward (fp64, seed=101)")
    r1_r3 = KN.verify_r1_and_r3(run_full_canonical_4096=FULL_CANONICAL)
    for k in ("O", "lse", "Q_bar", "K_bar", "V_bar"):
        sw_abs = r1_r3[f"sweep_worst_{k}_max_abs"]
        sw_rel = r1_r3[f"sweep_worst_{k}_rel_norm"]
        assert sw_abs < 1e-13 and sw_rel < 1e-13
        if FULL_CANONICAL:
            c_abs = r1_r3[f"canonical_4096_{k}_max_abs"]
            c_rel = r1_r3[f"canonical_4096_{k}_rel_norm"]
            assert c_abs < 1e-12 and c_rel < 1e-13
            check(
                sw_abs < 1e-13 and c_abs < 1e-12,
                f"R3 vs R1 {k:5s}: sweep max_abs={sw_abs:.3e} (rel={sw_rel:.3e}), "
                f"canonical T=4096 max_abs={c_abs:.3e} (rel={c_rel:.3e})",
            )
        else:
            check(True, f"R3 vs R1 {k:5s}: sweep max_abs={sw_abs:.3e} "
                  f"(rel={sw_rel:.3e}) [canonical T=4096 skipped: "
                  "reduced-canonical mode]")

    # ---- 10. R2 (dense fp64 GQA with explicit hand-written group sum) ----
    print("\n[10] R2 -- dense fp64 GQA with explicit hand-written group sum (seed=303)")
    r2_res = KN.verify_r2(run_full_canonical_4096=FULL_CANONICAL)
    r2_mg_abs = float(r2_res["r2_mono_vs_grp_max_abs"])
    r2_gs_abs = float(r2_res["r2_group_sum_max_abs"])
    assert r2_mg_abs <= 1e-13 and r2_gs_abs <= 1e-13
    check(
        r2_mg_abs <= 1e-13 and r2_gs_abs <= 1e-13,
        f"R2 monolithic vs grouped fp64 equivalence: mono_vs_grp max_abs={r2_mg_abs:.3e}, "
        f"group_sum max_abs={r2_gs_abs:.3e}",
    )
    ek_sum = r2_res["worst_per_head_summand_K_bar_abs"]
    ev_sum = r2_res["worst_per_head_summand_V_bar_abs"]
    assert ek_sum < 1e-14 and ev_sum < 1e-14
    check(
        ek_sum < 1e-14 and ev_sum < 1e-14,
        f"R2 explicit group-sum summands vs isolated single-head autograd: "
        f"K_bar={ek_sum:.3e}, V_bar={ev_sum:.3e}",
    )
    err_last = r2_res["broken_merge_last_head_K_bar_rel"]
    err_avg = r2_res["broken_merge_averaged_K_bar_rel"]
    assert err_last > 0.5 and err_avg > 0.5
    check(
        err_last > 0.5 and err_avg > 0.5,
        f"R2 broken group-merge controls caught: last-head-only={err_last:.3e}, "
        f"averaged={err_avg:.3e}",
    )
    for k in ("O", "lse", "Q_bar", "K_bar", "V_bar"):
        s21_abs = r2_res[f"sweep_r2_vs_r1_{k}_max_abs"]
        s32_abs = r2_res[f"sweep_r3_vs_r2_{k}_max_abs"]
        assert s21_abs < 1e-13 and s32_abs < 1e-13
        if FULL_CANONICAL:
            c21_abs = r2_res[f"canonical_4096_r2_vs_r1_{k}_max_abs"]
            c32_abs = r2_res[f"canonical_4096_r3_vs_r2_{k}_max_abs"]
            assert c21_abs < 1e-12 and c32_abs < 1e-12
            check(
                s21_abs < 1e-13 and s32_abs < 1e-13 and c21_abs < 1e-12 and c32_abs < 1e-12,
                f"R2 3-way {k:5s}: sweep(R2-R1={s21_abs:.3e}, R3-R2={s32_abs:.3e}), "
                f"T=4096(R2-R1={c21_abs:.3e}, R3-R2={c32_abs:.3e})",
            )
        else:
            check(True, f"R2 3-way {k:5s}: sweep(R2-R1={s21_abs:.3e}, "
                  f"R3-R2={s32_abs:.3e}) [canonical T=4096 skipped]")

    # ---- 11. Mixed-Precision fp32-Operand Reference (fp16/fp32, 112.5 MiB) -
    print("\n[11] fp32-Operand Reference (fp16 Q/K/V, fp32 P/dS/O/lse/accum, 112.5 MiB save set)")
    prod_res = KN.verify_production_object(run_full_canonical_4096=FULL_CANONICAL)
    save_mib = prod_res["canonical_4096_save_set_mib"]
    assert save_mib == 112.5
    check(
        save_mib == 112.5,
        f"Canonical T=4096 save set {save_mib:.1f} MiB "
        f"(Q=32, K=8, V=8 in fp16; O=64, lse=0.5 in fp32)",
    )
    pk_dq = prod_res["peaked_softmax_dQ_rel_norm"]
    pk_dk = prod_res["peaked_softmax_dK_rel_norm"]
    pk_dv = prod_res["peaked_softmax_dV_rel_norm"]
    assert pk_dq < 1e-5 and pk_dk < 1e-5 and pk_dv < 1e-5
    check(
        pk_dq < 1e-5 and pk_dk < 1e-5 and pk_dv < 1e-5,
        f"Peaked-softmax stress regime rel_norm vs R1: "
        f"dQ={pk_dq:.3e}, dK={pk_dk:.3e}, dV={pk_dv:.3e}",
    )
    for k in ("O", "lse", "Q_bar", "K_bar", "V_bar"):
        sw_abs = prod_res[f"sweep_prod_vs_r1_{k}_max_abs"]
        sw_rel = prod_res[f"sweep_prod_vs_r1_{k}_rel_norm"]
        if k == "O":
            assert sw_abs < 2e-3 and sw_rel < 5e-4
        else:
            assert sw_abs < 5e-5 and sw_rel < 5e-6
        if FULL_CANONICAL:
            c_abs = prod_res[f"canonical_4096_prod_vs_r1_{k}_max_abs"]
            c_rel = prod_res[f"canonical_4096_prod_vs_r1_{k}_rel_norm"]
            if k == "O":
                assert c_abs < 2e-3 and c_rel < 5e-4
                ok = sw_abs < 2e-3 and sw_rel < 5e-4 and c_abs < 2e-3 and c_rel < 5e-4
            else:
                assert c_abs < 5e-5 and c_rel < 5e-6
                ok = sw_abs < 5e-5 and sw_rel < 5e-6 and c_abs < 5e-5 and c_rel < 5e-6
            check(
                ok,
                f"Production vs R1 {k:5s}: sweep max_abs={sw_abs:.3e} (rel={sw_rel:.3e}), "
                f"T=4096 max_abs={c_abs:.3e} (rel={c_rel:.3e})",
            )
        else:
            check(True, f"Production vs R1 {k:5s}: sweep max_abs={sw_abs:.3e} "
                  f"(rel={sw_rel:.3e}) [canonical T=4096 skipped]")

    # ---- 12. F1, F2, F3 Single-Field Fault Mutants & FA2-Faithful Baseline -
    print("\n[12] F1, F2, F3 single-field mutations, FA2-faithful baseline & Tri-Contract Matrix (seeds 505/777)")
    s5 = KN.verify_step5_mutants_and_blind_spots(run_full_canonical_4096=FULL_CANONICAL)

    f1_dk = float(s5["f1_multi_tile_gqa_dK_rel"])
    f1_dv = float(s5["f1_multi_tile_gqa_dV_rel"])
    f1_fp64 = float(s5["f1_fp64_dK_rel"])
    f1_tile = float(s5["f1_tile_only_mha_dK_rel"])
    f1_grp = float(s5["f1_group_only_1tile_dK_rel"])
    assert f1_dk > 0.80 and f1_dv > 0.80 and f1_fp64 > 0.80
    assert f1_tile > 0.50 and f1_grp > 0.50
    check(
        f1_dk > 0.80 and f1_tile > 0.50 and f1_grp > 0.50,
        f"F1 (kv_grad_reduction='overwrite_assign', seed=505): G=4,N_q=4 dK={f1_dk:.3e}, dV={f1_dv:.3e}, "
        f"fp64={f1_fp64:.3e} (tile-only G=1,N_q=4={f1_tile:.3e}, group-only G=4,N_q=1={f1_grp:.3e})",
    )

    f2_diff_dq = float(s5["f2_diffuse_dQ_rel"])
    f2_pk_dq = float(s5["f2_peaked_dQ_rel"])
    f2_pk_dk = float(s5["f2_peaked_dK_rel"])
    f2_pk_dv = float(s5["f2_peaked_dV_rel"])
    prod_pk_dq = float(s5["prod_peaked_dQ_rel"])
    f2_save_mib = float(s5["canonical_4096_f2_save_mib"])
    f2_delta_mib = float(s5["canonical_4096_f2_repair_delta_mib"])
    assert f2_save_mib == 80.5 and f2_delta_mib == 32.0
    assert f2_diff_dq < 1e-4 and f2_pk_dq > 500.0 * prod_pk_dq and f2_pk_dv < 1e-5
    check(
        f2_save_mib == 80.5 and f2_delta_mib == 32.0 and f2_pk_dq > 500.0 * prod_pk_dq,
        f"F2 vs fp32-operand ref (save_O=fp16, {f2_save_mib:.1f} MiB, repair +{f2_delta_mib:.1f} MiB, seed=777): "
        f"diffuse dQ={f2_diff_dq:.3e} (<1e-4 bar), peaked dQ={f2_pk_dq:.3e} vs ref "
        f"{prod_pk_dq:.3e} ({f2_pk_dq / prod_pk_dq:.1f}x worse), dV={f2_pk_dv:.3e}",
    )

    fa2_cmp = KN.verify_fa2_faithful_f2_comparison()
    check(
        fa2_cmp["peaked_voff10_fa2_fp16_ratio"] > 4.0 and fa2_cmp["peaked_voff10_fa2_bf16_ratio"] > 4.0,
        f"F2 vs FA2-faithful baseline (P,dS rounded to fp16/bf16 before GEMMs): "
        f"diffuse {fa2_cmp['diffuse_fa2_fp16_ratio']:.2f}x (fp16) / {fa2_cmp['diffuse_fa2_bf16_ratio']:.2f}x (bf16); "
        f"peaked no-offset {fa2_cmp['peaked_nooff_fa2_fp16_ratio']:.2f}x (fp16) / {fa2_cmp['peaked_nooff_fa2_bf16_ratio']:.2f}x (bf16); "
        f"peaked+V10 {fa2_cmp['peaked_voff10_fa2_fp16_ratio']:.2f}x (fp16: {fa2_cmp['peaked_voff10_fa2_fp16_o16_dQ']:.3e} vs {fa2_cmp['peaked_voff10_fa2_fp16_o32_dQ']:.3e}) / "
        f"{fa2_cmp['peaked_voff10_fa2_bf16_ratio']:.2f}x (bf16: {fa2_cmp['peaked_voff10_fa2_bf16_obf_dQ']:.3e} vs {fa2_cmp['peaked_voff10_fa2_bf16_o32_dQ']:.3e})",
    )

    f3_spill_diff = float(s5["f3_retained_vs_spilled_fp32_max_abs"])
    prod_dk_s = float(s5["prod_diffuse_dK_rel"])
    f3_dk_s = float(s5["f3_diffuse_dK_rel"])
    f3_swamp_dv = float(s5["f3_swamp_tail_dV_rel"])
    sram_128 = float(s5["sram_prod_bkv128_kib"])
    sram_f3_128 = float(s5["sram_f3_bkv128_kib"])
    sram_192 = float(s5["sram_prod_bkv192_kib"])
    sram_f3_192 = float(s5["sram_f3_bkv192_kib"])
    sram_256 = float(s5["sram_prod_bkv256_kib"])
    f1_c_num_diff = float(s5["f1_c_num_diff_grad_rel"])
    f1_c_num_pk = float(s5["f1_c_num_peaked_grad_rel"])
    f1_c_num_sw = float(s5["f1_c_num_swamp_tail_rel"])
    assert f3_spill_diff == 0.0 and f3_dk_s > 500.0 * prod_dk_s and f3_swamp_dv > 0.90
    assert (sram_128, sram_f3_128, sram_192, sram_f3_192, sram_256) == (192.0, 128.0, 288.0, 192.0, 384.0)
    assert f1_c_num_diff < 1e-6 and f1_c_num_pk < 1e-5 and f1_c_num_sw < 1e-5
    check(
        f1_c_num_diff < 1e-6 and f1_c_num_pk < 1e-5 and f1_c_num_sw < 1e-5,
        f"Tri-contract C_num witness (variant mixed-precision vs own fp64, seed=505/777): "
        f"F1 passes C_num (diff={f1_c_num_diff:.2e}, peak={f1_c_num_pk:.2e}, "
        f"swamp={f1_c_num_sw:.2e}) while failing C_adj ({f1_fp64:.3e})",
    )
    rf128_fp32 = KN.register_resident_kv_accum_model(KN.CANONICAL_GQA_REGIME, KN.FP32_OPERAND_REFERENCE_SCHEDULE)
    rf192_f3 = KN.register_resident_kv_accum_model(
        KN.ScheduleConfig(B=2, T=4096, d=2048, H_q=16, H_kv=4, B_q=32, B_kv=192), KN.F3_SCHEDULE
    )
    rf256_fp32 = KN.register_resident_kv_accum_model(
        KN.ScheduleConfig(B=2, T=4096, d=2048, H_q=16, H_kv=4, B_q=32, B_kv=256), KN.FP32_OPERAND_REFERENCE_SCHEDULE
    )
    check(
        f3_spill_diff == 0.0 and f3_dk_s > 500.0 * prod_dk_s and f3_swamp_dv > 0.90
        and rf128_fp32["kv_accum_rf_kib"] == 128.0 and rf192_f3["kv_accum_rf_kib"] == 96.0
        and (not rf256_fp32["rf_kv_fits_aggregate"]),
        f"F3 3-way control (kv_grad_accum=fp16, seed=505): retained==spilled_fp32 (0.0), "
        f"diffuse dK={f3_dk_s:.4e} vs {prod_dk_s:.4e} ({f3_dk_s / prod_dk_s:.1f}x, ~1,700x), "
        f"swamp tail dV={f3_swamp_dv:.4f}; KV-outer SRAM B_kv=128:{sram_128:.0f}KiB "
        f"(F3:{sram_f3_128:.0f}KiB<=163KiB A100), B_kv=192:{sram_192:.0f}KiB>227KiB "
        f"(F3:{sram_f3_192:.0f}KiB<=227KiB H100), B_kv=256:{sram_256:.0f}KiB; "
        f"RF-resident acc_dk/dv (256 thr): fp32@128={rf128_fp32['kv_accum_regs_per_thread']:.0f} regs/thr, "
        f"F3@192={rf192_f3['kv_accum_regs_per_thread']:.0f} regs/thr ({rf192_f3['smem_1stage_after_rf_kib']:.0f}/{rf192_f3['smem_2stage_after_rf_kib']:.0f} KiB SMEM), "
        f"fp32@256={rf256_fp32['kv_accum_regs_per_thread']:.0f}>255 regs/thr (overflows SM RF)",
    )

    # ---- 13. R4 & R5 Reference Implementations & Feasible Tile Sweep -------
    print("\n[13] R4 (Permuted Q-outer / KV-inner), R5 (Spilled fp32) & SRAM-Feasible Tile Sweep")
    s6 = KN.verify_r4_and_r5(run_full_canonical_4096=FULL_CANONICAL)

    r4_step4_diff = float(s6["r4_prod_vs_step4_max_abs"])
    r5_step4_diff = float(s6["r5_prod_vs_step4_max_abs"])
    dual_dq = float(s6["canonical_dual_q_overwrite_dQ_rel"])
    c_steps = int(s6["canonical_4096_causal_tile_steps"])
    r4_q_wr = float(s6["canonical_4096_r4_q_bar_write_mib"])
    r4_kv_rmw = float(s6["canonical_4096_r4_kv_bar_rmw_mib"])
    r4_sram = float(s6["canonical_4096_r4_bwd_sram_kib"])
    r5_sp_rd = float(s6["canonical_4096_r5_kv_spill_read_mib"])
    r5_sp_wr = float(s6["canonical_4096_r5_kv_spill_write_mib"])
    r5_q_rmw = float(s6["canonical_4096_r5_q_bar_rmw_mib"])
    r5_sram = float(s6["canonical_4096_r5_bwd_sram_kib"])

    assert r4_step4_diff <= 1e-6 and r5_step4_diff == 0.0
    assert dual_dq > 0.35
    assert c_steps == 2112
    assert r4_q_wr == 64.0 and r4_kv_rmw == 4224.0 and r4_sram == 160.0
    assert r5_sp_rd == 2112.0 and r5_sp_wr == 2112.0 and r5_q_rmw == 2112.0 and r5_sram == 64.0

    for k in ("O", "lse", "Q_bar", "K_bar", "V_bar"):
        sw_abs = float(s6[f"sweep_r4_fp64_vs_r1_{k}_max_abs"])
        sw_rel = float(s6[f"sweep_r4_fp64_vs_r1_{k}_rel_norm"])
        assert sw_abs < 1e-13 and sw_rel < 1e-13
        if FULL_CANONICAL:
            c_abs = float(s6[f"canonical_4096_r4_fp64_vs_r1_{k}_max_abs"])
            c_rel = float(s6[f"canonical_4096_r4_fp64_vs_r1_{k}_rel_norm"])
            assert c_abs < 1e-12 and c_rel < 1e-13
            check(
                sw_abs < 1e-13 and c_abs < 1e-12,
                f"R4(fp64) vs R1 {k:5s}: sweep max_abs={sw_abs:.3e} (rel={sw_rel:.3e}), "
                f"T=4096 max_abs={c_abs:.3e} (rel={c_rel:.3e})",
            )
        else:
            check(True, f"R4(fp64) vs R1 {k:5s}: sweep max_abs={sw_abs:.3e} "
                  f"(rel={sw_rel:.3e}) [canonical T=4096 skipped]")

    check(
        r4_step4_diff <= 1e-6 and dual_dq > 0.35 and r4_q_wr == 64.0 and r4_kv_rmw == 4224.0,
        f"R4(Q-outer / KV-inner, honest RMW): matches Production (max_abs={r4_step4_diff:.2e}), "
        f"canonical dual Q-overwrite dQ_rel={dual_dq:.3e}; T=4096 Q_bar write={r4_q_wr:.1f} MiB, "
        f"mandatory KV_bar RMW={r4_kv_rmw:.1f} MiB, SRAM={r4_sram:.1f} KiB ({c_steps} causal steps)",
    )
    check(
        r5_step4_diff == 0.0 and r5_sp_rd == 2112.0 and r5_sp_wr == 2112.0 and r5_sram == 64.0,
        f"R5(KV-outer, spill_kv_accum_to_hbm=True): bitwise==Ref (diff={r5_step4_diff:.1e}), "
        f"SRAM={r5_sram:.1f} KiB, T=4096 KV spill R/W={r5_sp_rd:.1f}/{r5_sp_wr:.1f} MiB "
        f"+ Q_bar RMW={r5_q_rmw:.1f} MiB ({c_steps} causal steps)",
    )

    tile_sw = KN.sweep_sram_feasible_tiles()
    kv_b = tile_sw["kv_outer"]["best_launchable"]
    r4g_b = tile_sw["r4_group_shared"]["best_launchable"]
    r4s_b = tile_sw["r4_single_head"]["best_launchable"]
    r4s_128 = tile_sw["r4_single_128_128"]
    r4s_f = tile_sw["r4_single_head"]["frozen_tile"]
    check(
        kv_b["bwd_hbm_mib"] == 3889.0 and r4s_b["bwd_hbm_mib"] == 4607.0
        and r4s_128["bwd_hbm_mib"] == 5504.5 and r4g_b["bwd_hbm_mib"] == 5384.5
        and r4s_f["bwd_hbm_mib"] == 21344.5
        and r4s_b["fwd_hbm_read_mib"] == 908.5
        and r4s_128["fwd_hbm_read_mib"] == 1088.0
        and r4s_f["fwd_hbm_read_mib"] == 4256.0
        and r4g_b["fwd_hbm_read_mib"] == 1064.0,
        f"SRAM-feasible tile sweep (H100 <= 227 KiB/block, mult-32 grid): "
        f"KV-outer best ({kv_b['B_q']},{kv_b['B_kv']})={kv_b['bwd_hbm_mib']:.1f} MiB vs "
        f"R4 1-hd best ({r4s_b['B_q']},{r4s_b['B_kv']})={r4s_b['bwd_hbm_mib']:.1f} MiB "
        f"({tile_sw['ratio_r4_single_best_over_kv_best']:.2f}x, pers={r4s_b['persistent_kib']:.0f}KiB), "
        f"R4 1-hd pow2 (128,128)={r4s_128['bwd_hbm_mib']:.1f} MiB ({tile_sw['ratio_r4_single_128_over_kv_best']:.2f}x), "
        f"R4 grp best ({r4g_b['B_q']},{r4g_b['B_kv']})={r4g_b['bwd_hbm_mib']:.1f} MiB ({tile_sw['ratio_r4_group_best_over_kv_best']:.2f}x); "
        f"frozen-tile naive R4 1-hd (32,128)={r4s_f['bwd_hbm_mib']:.1f} MiB ({tile_sw['ratio_r4_single_frozen_over_kv_best']:.2f}x)",
    )

    # ---- 14. Instrumented Accounting Layer ---------------------------------
    print("\n[14] Instrumented Accounting Layer (analytic == runtime counters)")
    s7 = KN.verify_step7_instrumented_accounting(run_full_canonical_4096=FULL_CANONICAL)

    sv_s4_tot = float(s7["save_step4_total_mib"])
    sv_s4_16 = float(s7["save_step4_fp16_mib"])
    sv_s4_32 = float(s7["save_step4_fp32_mib"])
    sv_f2_tot = float(s7["save_f2_total_mib"])
    sv_f2_16 = float(s7["save_f2_fp16_mib"])
    sv_f2_32 = float(s7["save_f2_fp32_mib"])
    sv_mat_tot = float(s7["save_mat_kv_total_mib"])
    sv_dense_tot = float(s7["save_dense_scores_total_mib"])
    sv_fp64_tot = float(s7["save_fp64_total_mib"])
    assert (sv_s4_tot, sv_s4_16, sv_s4_32) == (112.5, 48.0, 64.5)
    assert (sv_f2_tot, sv_f2_16, sv_f2_32) == (80.5, 80.0, 0.5)
    assert sv_mat_tot == 160.5 and sv_dense_tot == 1136.5 and sv_fp64_tot == 321.0
    check(
        sv_s4_tot == 112.5 and sv_f2_tot == 80.5 and sv_mat_tot == 160.5 and sv_dense_tot == 1136.5,
        f"SaveSet per-dtype accounting (counter==analytic): Step4={sv_s4_tot:.1f} MiB "
        f"({sv_s4_16:.1f} fp16 + {sv_s4_32:.1f} fp32), F2={sv_f2_tot:.1f} MiB "
        f"({sv_f2_16:.1f} fp16 + {sv_f2_32:.1f} fp32), MatKV={sv_mat_tot:.1f} MiB, "
        f"DenseScores={sv_dense_tot:.1f} MiB, fp64={sv_fp64_tot:.1f} MiB",
    )

    sr_s4_128 = float(s7["sram_step4_bkv128_kib"])
    sr_s4_pk = float(s7["sram_step4_bkv128_peak_kib"])
    sr_s4_db = float(s7["sram_step4_bkv128_db_kib"])
    sr_s4_192 = float(s7["sram_step4_bkv192_kib"])
    sr_s4_256 = float(s7["sram_step4_bkv256_kib"])
    sr_f3_128 = float(s7["sram_f3_bkv128_kib"])
    sr_f3_192 = float(s7["sram_f3_bkv192_kib"])
    sr_f3_256 = float(s7["sram_f3_bkv256_kib"])
    sr_r5_128 = float(s7["sram_r5_bkv128_kib"])
    sr_r4_128 = float(s7["sram_r4_bkv128_kib"])
    sr_r4_pk = float(s7["sram_r4_bkv128_peak_kib"])
    sr_r4_db = float(s7["sram_r4_bkv128_db_kib"])
    sr_r4_s_128 = float(s7["sram_r4_single_bkv128_kib"])
    sr_r4_s_db = float(s7["sram_r4_single_bkv128_db_kib"])
    sr_f3_192_pk = float(s7["sram_f3_bkv192_peak_kib"])
    sr_f3_192_db = float(s7["sram_f3_bkv192_db_kib"])
    assert (sr_s4_128, sr_s4_pk, sr_s4_db, sr_s4_192, sr_s4_256) == (192.0, 264.0, 288.0, 288.0, 384.0)
    assert (sr_f3_128, sr_f3_192, sr_f3_192_pk, sr_f3_192_db, sr_f3_256, sr_r5_128) == (
        128.0, 192.0, 280.0, 304.0, 256.0, 64.0
    )
    assert (sr_r4_128, sr_r4_pk, sr_r4_db, sr_r4_s_128, sr_r4_s_db) == (
        160.0, 384.0, 448.0, 40.0, 328.0
    )
    check(
        sr_s4_128 == 192.0 and sr_s4_db == 288.0 and sr_s4_256 == 384.0
        and sr_f3_192 == 192.0 and sr_r5_128 == 64.0
        and sr_r4_128 == 160.0 and sr_r4_s_128 == 40.0
        and s7["sram_f3_bkv128_peak_kib"] == 200.0
        and s7["sram_f3_bkv128_launch"] == "SMEM-only"
        and s7["sram_f3_bkv192_launch"] == "RF-split"
        and s7["sram_f3_bkv192_rf_kv_kib"] == 96.0
        and s7["sram_f3_bkv192_rf_split_1stage_kib"] == 184.0
        and s7["sram_f3_bkv192_rf_split_2stage_kib"] == 208.0
        and s7["exact_max_bkv_fp32_h100"] == 151
        and s7["exact_max_bkv_f3_h100"] == 227,
        f"Per-block SRAM coexistence & launch (vs H100 227 KiB / A100 163 KiB): "
        f"Ref(128)={sr_s4_128:.0f}KiB ({s7['sram_step4_bkv128_launch']}; 1-stg {sr_s4_pk:.0f}KiB, 2-stg {sr_s4_db:.0f}KiB), "
        f"F3(128)={sr_f3_128:.0f}KiB ({s7['sram_f3_bkv128_launch']}; 1-stg {s7['sram_f3_bkv128_peak_kib']:.0f}KiB<=227KiB), "
        f"F3(192)={sr_f3_192:.0f}KiB ({s7['sram_f3_bkv192_launch']}; 1-stg {sr_f3_192_pk:.0f}KiB; 96KiB RF -> 184/208KiB SMEM), "
        f"exact key caps H100={s7['exact_max_bkv_fp32_h100']}(fp32)/{s7['exact_max_bkv_f3_h100']}(F3), "
        f"A100={s7['exact_max_bkv_fp32_a100']}(fp32)/{s7['exact_max_bkv_f3_a100']}(F3); "
        f"R5={sr_r5_128:.0f}KiB, R4(grp/1-hd)={sr_r4_128:.0f}/{sr_r4_s_128:.0f}KiB",
    )

    tr_s4 = float(s7["canonical_4096_step4_bwd_hbm_total_mib"])
    tr_f2 = float(s7["canonical_4096_f2_bwd_hbm_total_mib"])
    tr_f2_fw = float(s7["canonical_4096_f2_fwd_write_mib"])
    tr_s4_fw = float(s7["canonical_4096_step4_fwd_write_mib"])
    tr_f3 = float(s7["canonical_4096_f3_bwd_hbm_total_mib"])
    tr_f3_192 = float(s7["canonical_4096_f3_bkv192_bwd_hbm_total_mib"])
    tr_ot = float(s7["canonical_4096_overtiled_bwd_hbm_total_mib"])
    tr_mk = float(s7["canonical_4096_matkv_bwd_hbm_total_mib"])
    tr_r4 = float(s7["canonical_4096_r4_bwd_hbm_total_mib"])
    tr_r4_s = float(s7["canonical_4096_r4_single_bwd_hbm_total_mib"])
    tr_r5 = float(s7["canonical_4096_r5_bwd_hbm_total_mib"])
    pk_tiled = float(s7["canonical_4096_hbm_peak_tiled_mib"])
    pk_dense = float(s7["canonical_4096_hbm_peak_dense_mib"])
    assert (tr_s4_fw, tr_f2_fw) == (96.5, 32.5)
    assert (tr_s4, tr_f2, tr_f3, tr_f3_192, tr_ot, tr_mk, tr_r4, tr_r4_s, tr_r5) == (
        3889.0, 3857.0, 3873.0, 2674.171875, 2089.0, 3937.0, 5504.5, 21344.5, 8081.0
    )
    assert (pk_tiled, pk_dense) == (272.5, 8464.5)
    check(
        tr_s4 == 3889.0 and tr_f2_fw == 32.5 and tr_r4 == 5504.5
        and tr_r4_s == 21344.5 and tr_r5 == 8081.0 and pk_tiled == 272.5,
        f"Canonical T=4096 HBM traffic (counter==analytic, zero uncharged spills): "
        f"fwd-write Prod={tr_s4_fw:.1f} vs F2={tr_f2_fw:.1f} MiB (true O_out reuse); "
        f"bwd Prod={tr_s4:.1f}, F2={tr_f2:.1f}, F3={tr_f3:.1f}, F3@192={tr_f3_192:.2f} (N_kv=22), "
        f"OverTiled(256)={tr_ot:.1f}, MatKV={tr_mk:.1f}, "
        f"R4(grp)={tr_r4:.1f}, R4(1-hd)={tr_r4_s:.1f}, R5={tr_r5:.1f} MiB; "
        f"HBM peak-live tiled={pk_tiled:.1f} MiB vs dense(4 fp32 score mats)={pk_dense:.1f} MiB",
    )

    # ---- 15. Parametric Sweeps with Interior Crossings (F1, F2, F3) --------
    print("\n[15] Parametric Sweeps with Interior Crossings (F1, F2, F3)")
    s8 = KN.verify_step8_parametric_sweeps()
    s8_f1 = s8["f1"]
    s8_f2 = s8["f2"]
    s8_f3 = s8["f3"]

    g_curve = list(s8_f1["g_curve_dK_rel"])
    nq_curve = list(s8_f1["nq_curve_dK_rel"])
    diag_curve = list(s8_f1["diag_curve_dK_rel"])
    idx_g_25 = int(s8_f1["idx_g_tau_025"])
    idx_g_55 = int(s8_f1["idx_g_tau_055"])
    idx_nq_25 = int(s8_f1["idx_nq_tau_025"])
    idx_nq_55 = int(s8_f1["idx_nq_tau_055"])
    idx_dg_70 = int(s8_f1["idx_diag_tau_070"])
    max_s4_f1 = float(s8_f1["max_step4_dK_rel"])
    assert 0 < idx_g_25 < idx_g_55 < len(g_curve) - 1
    assert 0 < idx_nq_25 < idx_nq_55 < len(nq_curve) - 1
    assert 0 < idx_dg_70 < len(diag_curve) - 1 and max_s4_f1 < 5e-6
    check(
        g_curve[0] < 1e-6 and g_curve[-1] > 0.65 and nq_curve[-1] > 0.75 and diag_curve[-1] > 0.90
        and abs(g_curve[2] - f1_grp) < 1e-12 and abs(diag_curve[2] - f1_dk) < 1e-12,
        f"F1 (G x N_q) sweep (Fig. 12.1 == witness at G=4: N_q=1 {g_curve[2]:.4f}, N_q=4 {diag_curve[2]:.4f}): "
        f"(G=1,N_q=1)={g_curve[0]:.2e} (bitwise==Ref), "
        f"G-curve={[round(x, 3) for x in g_curve]} (interior idx@0.25={idx_g_25}, idx@0.55={idx_g_55}), "
        f"N_q-curve={[round(x, 3) for x in nq_curve]} (interior idx@0.25={idx_nq_25}, idx@0.55={idx_nq_55}), "
        f"diag={[round(x, 3) for x in diag_curve]} (interior idx@0.70={idx_dg_70})",
    )

    f2_dq_c = list(s8_f2["f2_dQ_rel_curve"])
    f2_dk_c = list(s8_f2["f2_dK_rel_curve"])
    s4_dq_c = list(s8_f2["step4_dQ_rel_curve"])
    idx_dq_2e4 = int(s8_f2["idx_dQ_tau_2e4"])
    idx_dq_1e3 = int(s8_f2["idx_dQ_tau_1e3"])
    idx_dk_2e4 = int(s8_f2["idx_dK_tau_2e4"])
    idx_dk_1e3 = int(s8_f2["idx_dK_tau_1e3"])
    assert 0 < idx_dq_2e4 < idx_dq_1e3 < len(f2_dq_c)
    assert 0 < idx_dk_2e4 < idx_dk_1e3 < len(f2_dk_c)
    assert max(s4_dq_c) < 1e-5
    check(
        f2_dq_c[0] < 1e-4 and f2_dq_c[-1] > 3e-3 and max(s4_dq_c) < 1e-5,
        f"F2 peakedness (beta) sweep: dQ_rel={f2_dq_c[0]:.2e}->{f2_dq_c[-1]:.2e} "
        f"(interior idx@2e-4={idx_dq_2e4}, idx@1e-3={idx_dq_1e3}), "
        f"dK_rel={f2_dk_c[0]:.2e}->{f2_dk_c[-1]:.2e} "
        f"(interior idx@2e-4={idx_dk_2e4}, idx@1e-3={idx_dk_1e3}), "
        f"Step4 max dQ_rel={max(s4_dq_c):.2e}",
    )

    sram_s4_c = list(s8_f3["sram_step4_curve_kib"])
    sram_f3_c = list(s8_f3["sram_f3_curve_kib"])
    sram_r5_c = list(s8_f3["sram_r5_curve_kib"])
    idx_s4_h100 = int(s8_f3["idx_s4_h100"])
    idx_f3_h100 = int(s8_f3["idx_f3_h100"])
    f3_tail_dv = list(s8_f3["f3_tail_dV_rel_curve"])
    f3_tail_dk = list(s8_f3["f3_tail_dK_rel_curve"])
    s4_tail_dv = list(s8_f3["step4_tail_dV_rel_curve"])
    idx_sw_002 = int(s8_f3["idx_swamp_tau_002"])
    idx_sw_050 = int(s8_f3["idx_swamp_tau_050"])
    f3_nq_dv = list(s8_f3["f3_nq_dV_rel_curve"])
    idx_nq_f3 = int(s8_f3["idx_nq_f3_tau_14e4"])
    assert 0 < idx_s4_h100 < idx_f3_h100 < len(sram_s4_c)
    assert 0 < idx_sw_002 < idx_sw_050 < len(f3_tail_dv)
    assert 0 < idx_nq_f3 < len(f3_nq_dv)
    # F2 decoupled 2D grid: ||O|| offset drives F2's dQ at FIXED diffuse rows
    # (peakedness held at mean max_p ~ 0.150), the scale-invariance control
    # stays flat, and sharper rows only amplify. This is the mechanism claim
    # of §11.6: Delta = dO.O is corrupted by the fp16 save of O, so output
    # magnitude is the primary driver and peakedness the amplifier.
    g2 = s8["f2_decoupled_grid"]
    gdq = [list(row) for row in g2["f2_dQ_rel_grid"]]
    check(
        g2["diffuse_dQ_crosses_1e3"] and g2["peakedness_amplifies_everywhere"]
        and g2["scale_control_spread"] < 3.0
        and g2["amplification_factor"] > 50.0,
        f"F2 decoupled grid: at fixed diffuse rows (max_p={g2['mean_max_p_grid'][0][0]:.3f}) "
        f"||O||-offset drives dQ {g2['diffuse_floor_dQ']:.1e} -> "
        f"{g2['diffuse_end_dQ']:.1e} ({g2['amplification_factor']:.0f}x), "
        f"crossing 1e-3 at idx={g2['idx_dQ_tau_1e3_diffuse']}; V-scaling control "
        f"spread {g2['scale_control_spread']:.2f} (scale-invariant, as required); "
        f"peaked rows amplify at every offset "
        f"(beta=3 vs beta=1: {gdq[1][3]:.1e} vs {gdq[0][3]:.1e} at offset 4)",
    )
    check(
        idx_s4_h100 == 3 and idx_f3_h100 == 4 and f3_tail_dv[-1] > 0.90 and max(s4_tail_dv) < 5.5e-3,
        f"F3 SRAM & absorption sweeps: SRAM Step4={sram_s4_c} KiB (H100 idx={idx_s4_h100}) vs "
        f"F3={sram_f3_c} KiB (H100 idx={idx_f3_h100}) vs R5={sram_r5_c} KiB; "
        f"tail-alpha dV_rel={f3_tail_dv[0]:.2e}->{f3_tail_dv[-1]:.2e} "
        f"(idx@0.02={idx_sw_002}, idx@0.50={idx_sw_050}, dK_end={f3_tail_dk[-1]:.2e}, "
        f"Step4_max={max(s4_tail_dv):.2e} < 5.5e-3 portable bound); "
        f"N_q dV idx@1.4e-4={idx_nq_f3}",
    )

    print("\n" + "=" * 78)
    if FAILURES:
        print(f"CH12 FAILED: {len(FAILURES)} problem(s)")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("CH12_KERNELS_VERIFY_PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()