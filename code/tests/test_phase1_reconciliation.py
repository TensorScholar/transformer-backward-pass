"""Phase 1 reconciliation regression suite.

Verifies every numerical, accounting, hardware-ledger, and edge-case repair
mandated by the independent peer-review audit reports across Chapters 1, 9,
and 11 (`code/tgd/costs.py` and `code/tgd/kernels.py`).
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

_CODE = Path(__file__).resolve().parents[1]
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

from tgd import costs as C
from tgd import kernels as K
from tgd.model import Dims


# ---------------------------------------------------------------------------
# Chapter 1: costs.py accounting reconciliation
# ---------------------------------------------------------------------------

def test_ch01_7b_intensity_act_vs_weights_and_flops_breakdown() -> None:
    d7 = Dims(B=1, T=4096, V=32000, d=4096, H=32, d_ff=11008, n_layers=32)
    r2 = C.cost_report(d7, element_bytes=2)
    mib = 1024.0 ** 2

    # Separate activation-only vs weight-plus-activation intensity at 2 B/element
    assert math.isclose(r2.psi_block / mib, 1506.0, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(r2.psi_block_weights / mib, 386.015625, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(r2.psi_block_with_weights / mib, 1892.015625, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(r2.iota_block_act, 1223.90, abs_tol=0.01)
    assert math.isclose(r2.iota_block_with_weights, 974.20, abs_tol=0.01)

    # Exact FLOP reconciliation: matmul + elementwise == total
    assert r2.phi_forward == r2.phi_forward_matmul + r2.phi_forward_elementwise
    assert r2.phi_out_matmul == 2 * d7.B * d7.T * d7.d * d7.V
    assert math.isclose(r2.phi_forward_matmul / 1e12, 62.92127, abs_tol=1e-4)
    assert math.isclose(r2.phi_forward / 1e12, 62.92847, abs_tol=1e-4)


def test_ch01_125m_flops_and_four_account_inventories() -> None:
    d125 = Dims(B=4, T=2048, V=32000, d=768, H=12, d_ff=2048, n_layers=12)
    d7 = Dims(B=1, T=4096, V=32000, d=4096, H=32, d_ff=11008, n_layers=32)

    r125 = C.cost_report(d125, element_bytes=2)
    assert r125.phi_forward == 2_414_952_316_928
    assert r125.phi_forward_matmul == 2_412_697_878_528
    assert r125.phi_forward_elementwise == 2_254_438_400

    # Four-account ledger and exact per-tensor inventory reconciliation
    for dims, exp_a_over_c in ((d125, 1.9167), (d7, 1.8434)):
        led = C.four_account_ledger(dims, element_bytes=4, include_optimizer_state=True)
        inv = C.account_tensor_inventories(dims, element_bytes=4)
        assert math.isclose(led["A_over_C"], exp_a_over_c, abs_tol=1e-3)
        assert math.isclose(inv["A_autograd"]["total_mib"], led["A_autograd_saved_mib"], abs_tol=1e-9)
        assert math.isclose(inv["B_tgd_cache"]["total_mib"], led["B_tgd_cache_mib"], abs_tol=1e-9)
        assert math.isclose(inv["C_psi_model"]["total_mib"], led["C_psi_model_mib"], abs_tol=1e-9)
        assert math.isclose(inv["D_production_cut"]["total_mib"], led["D_production_cut_mib"], abs_tol=1e-9)

    # 7B 80 GiB single-device fit check: static (16 B/param) + D_prod > 80 GiB
    led7 = C.four_account_ledger(d7, element_bytes=4, include_optimizer_state=True)
    static_gib = led7["static_state_16b_mib"] / 1024.0
    d_prod_gib = led7["D_production_cut_mib"] / 1024.0
    total_gib = led7["training_step_total_16b_mib"] / 1024.0
    assert math.isclose(static_gib, 100.41, abs_tol=0.02)
    assert math.isclose(d_prod_gib, 16.08, abs_tol=0.02)
    assert math.isclose(total_gib, 116.49, abs_tol=0.02)
    assert total_gib > 80.0


# ---------------------------------------------------------------------------
# Chapter 11: hardware specifications, online softmax, traffic, and contracts
# ---------------------------------------------------------------------------

def test_ch11_a100_80gb_specs_and_bandwidth_ratios() -> None:
    a_sxm = K.DEVICES["A100 80GB"]
    a_pcie = K.DEVICES["A100 80GB PCIe"]
    h_sxm = K.DEVICES["H100 SXM"]

    assert a_sxm.vram_tb_s == 2.039
    assert math.isclose(a_sxm.bandwidth_ratio, 19.5 / 2.039, rel_tol=1e-9)
    assert math.isclose(a_sxm.bandwidth_ratio, 9.5635, abs_tol=1e-3)

    assert a_pcie.vram_tb_s == 1.935
    assert math.isclose(a_pcie.bandwidth_ratio, 19.5 / 1.935, rel_tol=1e-9)
    assert math.isclose(a_pcie.bandwidth_ratio, 10.0775, abs_tol=1e-3)

    assert h_sxm.vram_tb_s == 3.35
    assert math.isclose(h_sxm.bandwidth_ratio, 33.0 / 3.35, rel_tol=1e-9)


def test_ch11_online_softmax_masked_block_safety() -> None:
    rng = np.random.default_rng(42)
    N, d = 32, 8
    Q = rng.standard_normal((N, d))
    Kk = rng.standard_normal((N, d))
    V = rng.standard_normal((N, d))

    # 1. Causal mask with B_q > B_kv (early rows encounter fully masked later blocks)
    mask_causal = np.where(np.tril(np.ones((N, N), dtype=bool)), 0.0, -np.inf)
    O_on, lse_on = K.online_softmax(Q, Kk, V, block=8, mask=mask_causal)
    S = Q @ Kk.T + mask_causal
    m = S.max(axis=-1, keepdims=True)
    O_ref = (np.exp(S - m) / np.exp(S - m).sum(axis=-1, keepdims=True)) @ V
    assert np.all(np.isfinite(O_on)) and np.all(np.isfinite(lse_on))
    assert float(np.abs(O_on - O_ref).max()) < 1e-12

    # 2. Leading fully-masked block + an entirely masked row
    mask_lead = np.zeros((N, N), dtype=float)
    mask_lead[:, :8] = -np.inf
    mask_lead[0, :] = -np.inf
    O_lm, lse_lm = K.online_softmax(Q, Kk, V, block=8, mask=mask_lead)
    assert np.all(np.isfinite(O_lm))
    assert float(np.abs(O_lm[0]).max()) == 0.0
    assert lse_lm[0] == -np.inf


def test_ch11_single_read_vs_streamed_traffic_and_256gib_arithmetic() -> None:
    mib = 1024.0 ** 2
    std_8k = K.attention_bytes_standard(8192, 128, 2)
    fl_8k = K.attention_bytes_flash(8192, 128, 128, 2)
    std_fb_8k = K.attention_bytes_standard_fwd_bwd(8192, 128, 2)

    # Idealized single-read forward: 520 vs 8 MiB = 65.0x
    assert std_8k["total"] / mib == 520.0
    assert fl_8k["total"] / mib == 8.0
    assert math.isclose(std_8k["total"] / fl_8k["total"], 65.0, abs_tol=1e-9)

    # Matched fwd+bwd idealized single-read (no apples-to-oranges 520/22)
    assert std_fb_8k["total_min"] / mib == 920.0
    assert std_fb_8k["total_full"] / mib == 1176.0
    assert fl_8k["idealized_fwd_bwd_single_read_total"] / mib == 24.0625

    # Uncached tile-streamed causal forward: 4*B_q/d_h law
    st32 = K.attention_bytes_flash_streamed(8192, 128, B_q=32, B_kv=128, element_bytes=2, causal=True)
    st128 = K.attention_bytes_flash_streamed(8192, 128, B_q=128, B_kv=128, element_bytes=2, causal=True)
    assert st32["streamed_total_bytes"] / mib == 524.0
    assert st32["asymptotic_ratio"] == 1.0
    assert st128["streamed_total_bytes"] / mib == 134.0

    # Canonical GQA (B=2, H_q=16, H_kv=4, T=4096, B_q=32, B_kv=128): 1,120 vs 4,176 MiB (3.73x)
    cg = K.CANONICAL_GQA_REGIME
    gqa = K.attention_bytes_flash_streamed(
        cg.T, cg.d_h, B_q=cg.B_q, B_kv=cg.B_kv, element_bytes=2,
        B=cg.B, H_q=cg.H_q, H_kv=cg.H_kv, causal=True,
    )
    assert gqa["streamed_total_bytes"] / mib == 1120.0
    assert gqa["unfused_total_bytes"] / mib == 4176.0
    assert math.isclose(gqa["unfused_over_streamed"], 4176.0 / 1120.0, rel_tol=1e-9)

    # Single layer x 32 heads x 32768^2 fp16 arithmetic: 4 x 64 GiB = 256 GiB (+ 1 GiB Q/K/V/O = 257 GiB)
    gib = 1024.0 ** 3
    one_matrix_gib = (32 * 32768 * 32768 * 2) / gib
    assert one_matrix_gib == 64.0
    assert 4 * one_matrix_gib == 256.0
    qkv_o_32k_gib = (32 * 4 * 32768 * 128 * 2) / gib
    assert qkv_o_32k_gib == 1.0
    assert 4 * one_matrix_gib + qkv_o_32k_gib == 257.0


def test_ch11_r4_f2_f3_bkv192_and_three_contract_reconciliation() -> None:
    mib = 1024.0 ** 2
    cg = K.CANONICAL_GQA_REGIME
    cg192 = replace(cg, B_kv=192)

    # F2 true O_out reuse: 32.5 MiB forward write vs 96.5 MiB Production
    tr_prod = K.analytic_hbm_traffic(cg, K.PRODUCTION_SCHEDULE)
    tr_f2 = K.analytic_hbm_traffic(cg, K.F2_SCHEDULE)
    assert tr_prod.fwd_hbm_write_bytes / mib == 96.5
    assert tr_f2.fwd_hbm_write_bytes / mib == 32.5
    assert tr_prod.bwd_hbm_total_bytes / mib == 3889.0
    assert tr_f2.bwd_hbm_total_bytes / mib == 3857.0

    # R4 group-shared (160 KiB, 5,504.5 MiB) vs single-head (40 KiB, 21,344.5 MiB)
    sr_r4_grp = K.analytic_sram_coexistence(cg, K.PRODUCTION_SCHEDULE, bwd_schedule="q_outer_kv_inner", q_outer_group_shared=True)
    sr_r4_1hd = K.analytic_sram_coexistence(cg, K.PRODUCTION_SCHEDULE, bwd_schedule="q_outer_kv_inner", q_outer_group_shared=False)
    tr_r4_grp = K.analytic_hbm_traffic(cg, K.PRODUCTION_SCHEDULE, bwd_schedule="q_outer_kv_inner", q_outer_group_shared=True)
    tr_r4_1hd = K.analytic_hbm_traffic(cg, K.PRODUCTION_SCHEDULE, bwd_schedule="q_outer_kv_inner", q_outer_group_shared=False)
    assert (sr_r4_grp.persistent_resident_kib, sr_r4_grp.inner_step_coexistence_peak_kib, sr_r4_grp.double_buffer_coexistence_peak_kib) == (160.0, 368.0, 432.0)
    assert (sr_r4_1hd.persistent_resident_kib, sr_r4_1hd.inner_step_coexistence_peak_kib, sr_r4_1hd.double_buffer_coexistence_peak_kib) == (40.0, 248.0, 312.0)
    assert tr_r4_grp.bwd_hbm_total_bytes / mib == 5504.5
    assert tr_r4_1hd.bwd_hbm_total_bytes / mib == 21344.5

    # F3 at B_kv=192 partial-tile convention: N_kv=22 (21x192 + 64 tail), 1430 causal steps
    tr_f3_192 = K.analytic_hbm_traffic(cg192, K.F3_SCHEDULE)
    sr_f3_192 = K.analytic_sram_coexistence(cg192, K.F3_SCHEDULE)
    assert tr_f3_192.bwd_causal_tile_steps == 1430
    assert tr_f3_192.fwd_hbm_read_bytes / mib == 1103.5
    assert tr_f3_192.bwd_hbm_total_bytes / mib == 2674.171875
    assert sr_f3_192.persistent_resident_kib == 192.0
    assert sr_f3_192.inner_step_coexistence_peak_kib == 256.0
    assert sr_f3_192.double_buffer_coexistence_peak_kib == 280.0

    # Unified canonical witness & three-contract verdicts
    bs = K.verify_pairwise_blind_spots()
    assert bs["Production"].c_adj and bs["Production"].c_num and bs["Production"].c_mem
    assert (not bs["F1"].c_adj) and bs["F1"].c_num and bs["F1"].c_mem
    assert bs["F2"].c_adj and (not bs["F2"].c_num) and bs["F2"].c_mem
    assert bs["F3"].c_adj and (not bs["F3"].c_num) and bs["F3"].c_mem
    assert bs["MaterializedKV"].c_adj and bs["MaterializedKV"].c_num and (not bs["MaterializedKV"].c_mem)
    assert bs["R4_QOuter"].c_adj and bs["R4_QOuter"].c_num and (not bs["R4_QOuter"].c_mem)
    assert bs["R4_QOuter_SingleHead"].c_adj and bs["R4_QOuter_SingleHead"].c_num and (not bs["R4_QOuter_SingleHead"].c_mem)

    # Unified F1/F2/F3 witness values match across three-contract table & sweeps
    assert math.isclose(bs["F2"].num_diffuse_max_grad_rel_err, 6.895e-5, rel_tol=1e-2)
    assert math.isclose(bs["F2"].num_peaked_max_grad_rel_err, 3.753e-3, rel_tol=1e-2)
    assert math.isclose(bs["F3"].num_swamp_tail_rel_err, 0.9296, rel_tol=1e-3)


def test_ch11_strict_interior_crossing_helper() -> None:
    # Endpoint crossing at index len(values)-1 MUST fail strict interiority
    with pytest.raises(AssertionError):
        K._assert_interior_crossing([0.0, 0.416, 0.580, 0.705], 0.65, label="endpoint")
    # Crossing at index 2 of 4 points IS strictly interior (0 < 2 < 3)
    assert K._assert_interior_crossing([0.0, 0.416, 0.580, 0.705], 0.55, label="interior") == 2
