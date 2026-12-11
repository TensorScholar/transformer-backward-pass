"""Reconciliation regression suite.

Verifies the numerical, accounting, hardware-ledger, and edge-case contracts
across Chapters 1, 9, and 11 (`code/tgd/costs.py` and `code/tgd/kernels.py`),
plus the public companion gate contract.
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

    # Four-account ledger and exact hook-backed per-tensor inventory reconciliation
    for dims, exp_a_over_c_4b, exp_a_over_c_2b in (
        (d125, 1.1253, 1.2177),
        (d7, 1.1637, 1.2918),
    ):
        for eb, exp_ratio in ((4, exp_a_over_c_4b), (2, exp_a_over_c_2b)):
            led = C.four_account_ledger(dims, element_bytes=eb, include_optimizer_state=True)
            inv = C.account_tensor_inventories(dims, element_bytes=eb)
            assert math.isclose(led["A_over_C"], exp_ratio, abs_tol=1e-3)
            assert math.isclose(inv["A_autograd"]["total_mib"], led["A_autograd_saved_mib"], abs_tol=1e-9)
            assert math.isclose(inv["B_tgd_cache"]["total_mib"], led["B_tgd_cache_mib"], abs_tol=1e-9)
            assert math.isclose(inv["C_psi_model"]["total_mib"], led["C_psi_model_mib"], abs_tol=1e-9)
            assert math.isclose(inv["D_production_cut"]["total_mib"], led["D_production_cut_mib"], abs_tol=1e-9)

    # 7B 80 GiB single-device fit check under BOTH consistent precision policies:
    #   bf16 mixed (16 B/param static + bf16 D_prod) = 100.41 + 8.05 = 108.46 GiB > 80 GiB
    #   fp32 pure  (16 B/param static + fp32 D_prod) = 100.41 + 16.08 = 116.49 GiB > 80 GiB
    led7_2 = C.four_account_ledger(d7, element_bytes=2, include_optimizer_state=True)
    led7_4 = C.four_account_ledger(d7, element_bytes=4, include_optimizer_state=True)
    assert led7_2["precision_policy"] == "bf16_mixed_16b"
    assert led7_4["precision_policy"] == "fp32_pure_16b"
    assert math.isclose(led7_2["static_state_16b_mib"] / 1024.0, 100.41, abs_tol=0.02)
    assert math.isclose(led7_2["D_production_cut_mib"] / 1024.0, 8.05, abs_tol=0.02)
    assert math.isclose(led7_2["training_step_total_16b_mib"] / 1024.0, 108.46, abs_tol=0.02)
    assert math.isclose(led7_2["training_step_total_16b_fp32_O_mib"] / 1024.0, 109.46, abs_tol=0.02)
    assert math.isclose(led7_4["D_production_cut_mib"] / 1024.0, 16.08, abs_tol=0.02)
    assert math.isclose(led7_4["training_step_total_16b_mib"] / 1024.0, 116.49, abs_tol=0.02)
    assert led7_2["training_step_total_16b_mib"] / 1024.0 > 80.0
    assert led7_4["training_step_total_16b_mib"] / 1024.0 > 80.0


def test_ch01_saved_tensors_hooks_zero_byte_error() -> None:
    """Verify live torch.autograd.graph.saved_tensors_hooks matches analytic formula to 0 bytes."""
    shapes = (
        Dims(B=2, T=16, V=64, d=32, H=4, d_ff=80, n_layers=1),
        Dims(B=2, T=16, V=64, d=32, H=4, d_ff=80, n_layers=2),
        Dims(B=1, T=32, V=128, d=48, H=6, d_ff=112, n_layers=2),
    )
    for dims in shapes:
        for dt in (torch.float32, torch.bfloat16, torch.float64):
            res = C.measure_autograd_saved_tensors(dims, dtype=dt, seed=11)
            assert res["byte_diff"] == 0, f"hook mismatch for {dims} {dt}: {res}"
            assert res["measured_activation_bytes"] == res["analytic_activation_bytes"]
            assert res["unique_activation_storages"] > 0


def test_ch01_account_d_strict_btd_dimensionality() -> None:
    """Verify Account D contains strictly [B,T,d] (+ fp32 lse) and zero [B,T,d_ff]."""
    mib = 1024.0 ** 2
    for dims, expected_mib in (
        (Dims(B=4, T=2048, V=32000, d=768, H=12, d_ff=2048, n_layers=12), 2332.50),
        (Dims(B=1, T=4096, V=32000, d=4096, H=32, d_ff=11008, n_layers=32), 16464.00),
    ):
        led = C.four_account_ledger(dims, element_bytes=4, include_optimizer_state=False)
        inv = C.account_tensor_inventories(dims, element_bytes=4)
        btd_bytes = dims.B * dims.T * dims.d * 4
        bht_lse_bytes = dims.B * dims.H * dims.T * 4
        per_layer_bytes = 8 * btd_bytes + bht_lse_bytes
        exact_total_mib = (dims.L * per_layer_bytes + btd_bytes) / mib
        assert math.isclose(led["D_production_cut_mib"], expected_mib, rel_tol=0, abs_tol=1e-9)
        assert math.isclose(led["D_production_cut_mib"], exact_total_mib, rel_tol=0, abs_tol=1e-9)
        assert math.isclose(inv["D_production_cut"]["total_mib"], exact_total_mib, rel_tol=0, abs_tol=1e-9)

        # Changing d_ff leaves D_prod invariant (zero [B,T,d_ff] tensors saved),
        # while A, B, C all strictly increase by the SwiGLU [B,T,d_ff] delta.
        wider_ffn = replace(dims, d_ff=dims.d_ff * 2)
        led_w = C.four_account_ledger(wider_ffn, element_bytes=4, include_optimizer_state=False)
        assert led_w["D_production_cut_mib"] == led["D_production_cut_mib"]
        assert led_w["C_psi_model_mib"] > led["C_psi_model_mib"]
        assert led_w["B_tgd_cache_mib"] > led["B_tgd_cache_mib"]
        assert led_w["A_autograd_saved_mib"] > led["A_autograd_saved_mib"]


# ---------------------------------------------------------------------------
# Chapter 11: hardware specifications, online softmax, traffic, and contracts
# ---------------------------------------------------------------------------

def test_ch11_a100_80gb_specs_and_bandwidth_ratios() -> None:
    a_sxm = K.DEVICES["A100 80GB"]
    a_pcie = K.DEVICES["A100 80GB PCIe"]
    h_sxm = K.DEVICES["H100 SXM"]

    assert a_sxm.vram_tb_s == 2.039
    assert a_sxm.sram_kb == 164.0 and a_sxm.sram_block_kb == 163.0
    assert math.isclose(a_sxm.bandwidth_ratio, 19.5 / 2.039, rel_tol=1e-9)
    assert math.isclose(a_sxm.bandwidth_ratio, 9.5635, abs_tol=1e-3)

    assert a_pcie.vram_tb_s == 1.935
    assert a_pcie.sram_kb == 164.0 and a_pcie.sram_block_kb == 163.0
    assert math.isclose(a_pcie.bandwidth_ratio, 19.5 / 1.935, rel_tol=1e-9)
    assert math.isclose(a_pcie.bandwidth_ratio, 10.0775, abs_tol=1e-3)

    assert h_sxm.vram_tb_s == 3.35
    assert h_sxm.sram_kb == 228.0 and h_sxm.sram_block_kb == 227.0
    assert h_sxm.sram_tb_s == 30.92
    assert math.isclose(h_sxm.sram_tb_s_from_clock, 30.91968, abs_tol=1e-4)
    assert math.isclose(h_sxm.sram_tb_s_boost_ceiling, 33.45408, abs_tol=1e-4)
    assert math.isclose(h_sxm.bandwidth_ratio, 30.92 / 3.35, rel_tol=1e-9)


def test_ch11_online_softmax_masked_block_safety() -> None:
    rng = np.random.default_rng(42)
    N, d = 32, 8
    Q = rng.standard_normal((N, d))
    Kk = rng.standard_normal((N, d))
    V = rng.standard_normal((N, d))

    # 0. Unmasked dense parity with Contract C2 1/sqrt(d_h) scaling (< 1e-14)
    O_std, _ = K.standard_attention(Q, Kk, V)
    O_on0, lse_on0 = K.online_softmax(Q, Kk, V, block=8)
    assert float(np.abs(O_std - O_on0).max()) < 1e-14
    S0 = (Q @ Kk.T) / math.sqrt(d)
    m0 = S0.max(axis=-1, keepdims=True)
    lse_ref0 = m0[:, 0] + np.log(np.exp(S0 - m0).sum(axis=-1))
    assert float(np.abs(lse_on0 - lse_ref0).max()) < 1e-14

    # 1. Causal mask with B_q > B_kv (early rows encounter fully masked later blocks)
    mask_causal = np.where(np.tril(np.ones((N, N), dtype=bool)), 0.0, -np.inf)
    O_std_cm, _ = K.standard_attention(Q, Kk, V, mask=mask_causal)
    O_on, lse_on = K.online_softmax(Q, Kk, V, block=8, mask=mask_causal)
    S = (Q @ Kk.T) / math.sqrt(d) + mask_causal
    m = S.max(axis=-1, keepdims=True)
    O_ref = (np.exp(S - m) / np.exp(S - m).sum(axis=-1, keepdims=True)) @ V
    assert np.all(np.isfinite(O_on)) and np.all(np.isfinite(lse_on))
    assert float(np.abs(O_on - O_ref).max()) < 1e-14
    assert float(np.abs(O_std_cm - O_on).max()) < 1e-14

    # 2. Leading fully-masked block + an entirely masked row (zero NaNs in both)
    mask_lead = np.zeros((N, N), dtype=float)
    mask_lead[:, :8] = -np.inf
    mask_lead[0, :] = -np.inf
    O_std_lm, P_std_lm = K.standard_attention(Q, Kk, V, mask=mask_lead)
    O_lm, lse_lm = K.online_softmax(Q, Kk, V, block=8, mask=mask_lead)
    assert np.all(np.isfinite(O_std_lm)) and np.all(np.isfinite(P_std_lm))
    assert np.all(np.isfinite(O_lm))
    assert float(np.abs(O_std_lm[0]).max()) == 0.0
    assert float(np.abs(O_lm[0]).max()) == 0.0
    assert lse_lm[0] == -np.inf
    assert float(np.abs(O_std_lm - O_lm).max()) < 1e-14


def test_ch12_f2_lattice_snap_limit_behavior() -> None:
    """Verify Ch. 12 L320 snap-limit behavior for eps in {1e-5, 1e-6, 1e-8}."""
    def run_snap(V_16: torch.Tensor, O_bar_32: torch.Tensor, probs_fn):
        results = {}
        V_64 = V_16.to(torch.float64)
        O_bar_64 = O_bar_32.to(torch.float64)
        P_bar = O_bar_64 @ V_64.T
        for eps in (1e-5, 1e-6, 1e-8):
            P_64 = probs_fn(eps)
            O_64 = P_64 @ V_64
            O_16 = O_64.to(torch.float16)
            Delta_64 = torch.dot(O_bar_64, O_64)
            Delta_16 = torch.dot(O_bar_64, O_16.to(torch.float64))
            S_true = P_64 * (P_bar - Delta_64)
            S_f2 = P_64 * (P_bar - Delta_16)
            results[eps] = {
                "snapped": torch.equal(O_16, V_16[0]),
                "peak_rel": float(abs(S_f2[0] - S_true[0]) / abs(S_true[0])),
                "row_abs": float((S_f2 - S_true).norm()),
                "row_rel": float((S_f2 - S_true).norm() / S_true.norm()),
            }
        return results

    # 2-key: once snapped, peak_rel = 1.0 and row_rel -> 1/sqrt(2)
    r2 = run_snap(
        torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float16),
        torch.tensor([1.0, 2.0, 0.0, 0.0], dtype=torch.float32),
        lambda e: torch.tensor([1.0 - e, e], dtype=torch.float64),
    )
    assert r2[1e-8]["snapped"]
    assert math.isclose(r2[1e-8]["peak_rel"], 1.0, abs_tol=1e-12)
    assert math.isclose(r2[1e-8]["row_rel"], 1.0 / math.sqrt(2.0), rel_tol=1e-7)
    assert r2[1e-8]["row_abs"] < r2[1e-6]["row_abs"] < r2[1e-5]["row_abs"]

    # Symmetric 4-key: once snapped, peak_rel = 1.0 and row_rel -> sqrt(3)/2
    r4 = run_snap(
        torch.eye(4, dtype=torch.float16),
        torch.tensor([1.0, 2.0, 2.0, 2.0], dtype=torch.float32),
        lambda e: torch.tensor([1.0 - e, e / 3.0, e / 3.0, e / 3.0], dtype=torch.float64),
    )
    assert r4[1e-8]["snapped"]
    assert math.isclose(r4[1e-8]["peak_rel"], 1.0, abs_tol=1e-12)
    assert math.isclose(r4[1e-8]["row_rel"], math.sqrt(3.0) / 2.0, rel_tol=1e-7)

    # 3-key with heavy opposing off-peak adjoint mass: peak_rel = 1.0 yet row_rel << 1
    r3 = run_snap(
        torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float16),
        torch.tensor([1.0, 100.0, -97.0, 0.0], dtype=torch.float32),
        lambda e: torch.tensor([1.0 - e, 0.5 * e, 0.5 * e], dtype=torch.float64),
    )
    assert r3[1e-8]["snapped"]
    assert math.isclose(r3[1e-8]["peak_rel"], 1.0, abs_tol=1e-12)
    assert r3[1e-8]["row_rel"] < 0.01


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
    assert (sr_r4_grp.persistent_resident_kib, sr_r4_grp.inner_step_coexistence_peak_kib, sr_r4_grp.double_buffer_coexistence_peak_kib) == (160.0, 384.0, 448.0)
    assert (sr_r4_1hd.persistent_resident_kib, sr_r4_1hd.inner_step_coexistence_peak_kib, sr_r4_1hd.double_buffer_coexistence_peak_kib) == (40.0, 264.0, 328.0)
    assert tr_r4_grp.fwd_hbm_read_bytes / mib == 1088.0
    assert tr_r4_1hd.fwd_hbm_read_bytes / mib == 4256.0
    assert tr_r4_grp.bwd_hbm_total_bytes / mib == 5504.5
    assert tr_r4_1hd.bwd_hbm_total_bytes / mib == 21344.5

    # F3 at B_kv=192 partial-tile convention: N_kv=22 (21x192 + 64 tail), 1430 causal steps
    tr_f3_192 = K.analytic_hbm_traffic(cg192, K.F3_SCHEDULE)
    sr_f3_192 = K.analytic_sram_coexistence(cg192, K.F3_SCHEDULE)
    assert tr_f3_192.bwd_causal_tile_steps == 1430
    assert tr_f3_192.fwd_hbm_read_bytes / mib == 1103.5
    assert tr_f3_192.bwd_hbm_total_bytes / mib == 2674.171875
    assert sr_f3_192.persistent_resident_kib == 192.0
    assert sr_f3_192.inner_step_coexistence_peak_kib == 280.0
    assert sr_f3_192.double_buffer_coexistence_peak_kib == 304.0

    # Unified canonical witness & three-contract verdicts
    bs = K.verify_pairwise_blind_spots()
    assert bs["Production"].c_adj and bs["Production"].c_num and bs["Production"].c_mem
    assert (not bs["F1"].c_adj) and bs["F1"].c_num and bs["F1"].c_mem
    assert bs["F2"].c_adj and (not bs["F2"].c_num) and bs["F2"].c_mem
    assert bs["F3"].c_adj and (not bs["F3"].c_num) and bs["F3"].c_mem
    assert bs["MaterializedKV"].c_adj and bs["MaterializedKV"].c_num and (not bs["MaterializedKV"].c_mem)
    assert bs["R4_QOuter"].c_adj and bs["R4_QOuter"].c_num and (not bs["R4_QOuter"].c_mem)
    assert bs["R4_QOuter_SingleHead"].c_adj and bs["R4_QOuter_SingleHead"].c_num and (not bs["R4_QOuter_SingleHead"].c_mem)

    # Unified F1/F2/F3 witness values (version-stable tolerances across torch>=2.10,<2.16)
    assert 5.0e-5 <= bs["F2"].num_diffuse_max_grad_rel_err <= 9.0e-5
    assert 3.0e-3 <= bs["F2"].num_peaked_max_grad_rel_err <= 4.5e-3
    assert 0.90 <= bs["F3"].num_swamp_tail_rel_err <= 0.95

    # Two-part persistent / launch labels under H100 227 KiB per-block cap
    assert bs["Production"].c_mem_two_part == "PASS / RF-split"
    assert bs["F3"].c_mem_two_part == "PASS / SMEM-only"
    assert bs["F3_Bkv192"].c_mem_two_part == "PASS / RF-split"
    assert bs["OverTiled_Bkv256"].c_mem_two_part == "FAIL / none"


def test_ch11_strict_interior_crossing_helper() -> None:
    # Endpoint crossing at index len(values)-1 MUST fail strict interiority
    with pytest.raises(AssertionError):
        K._assert_interior_crossing([0.0, 0.416, 0.580, 0.705], 0.65, label="endpoint")
    # Crossing at index 2 of 4 points IS strictly interior (0 < 2 < 3)
    assert K._assert_interior_crossing([0.0, 0.416, 0.580, 0.705], 0.55, label="interior") == 2


def test_ch12_227kib_launch_status_and_exact_key_limits() -> None:
    c = K.CANONICAL_GQA_REGIME
    assert K.exact_max_bkv_persistent(c, K.FP32_OPERAND_REFERENCE_SCHEDULE, sram_block_kb=227.0) == 151
    assert K.exact_max_bkv_persistent(c, K.F3_SCHEDULE, sram_block_kb=227.0) == 227
    assert K.exact_max_bkv_persistent(c, K.FP32_OPERAND_REFERENCE_SCHEDULE, sram_block_kb=163.0) == 108
    assert K.exact_max_bkv_persistent(c, K.F3_SCHEDULE, sram_block_kb=163.0) == 163

    f3_128 = K.analytic_sram_coexistence(c, K.F3_SCHEDULE)
    f3_192 = K.analytic_sram_coexistence(replace(c, B_kv=192), K.F3_SCHEDULE)
    assert f3_128.inner_step_coexistence_peak_kib == 200.0
    assert f3_128.double_buffer_coexistence_peak_kib == 224.0
    assert f3_128.launch_status_h100 == "SMEM-only"
    assert f3_192.rf_kv_accum_kib == 96.0
    assert f3_192.rf_split_1stage_smem_kib == 184.0
    assert f3_192.rf_split_2stage_smem_kib == 208.0
    assert f3_192.launch_status_h100 == "RF-split"


def test_ch12_fa2_faithful_baseline_and_f3_register_model() -> None:
    assert K.FP32_OPERAND_REFERENCE_SCHEDULE == K.PRODUCTION_SCHEDULE
    cmp_res = K.verify_fa2_faithful_f2_comparison()
    assert cmp_res["peaked_voff10_fp32op_ratio"] > 500.0
    assert 1.0 <= cmp_res["diffuse_fa2_fp16_ratio"] <= 2.0
    assert 4.0 <= cmp_res["peaked_voff10_fa2_fp16_ratio"] <= 12.0
    assert 4.0 <= cmp_res["peaked_voff10_fa2_bf16_ratio"] <= 12.0

    c = K.CANONICAL_GQA_REGIME
    m128 = K.register_resident_kv_accum_model(c, K.FP32_OPERAND_REFERENCE_SCHEDULE)
    m256 = K.register_resident_kv_accum_model(replace(c, B_kv=256), K.FP32_OPERAND_REFERENCE_SCHEDULE)
    m256_f3 = K.register_resident_kv_accum_model(replace(c, B_kv=256), K.F3_SCHEDULE)
    assert m128["kv_accum_regs_per_thread"] == 128.0 and m128["rf_kv_fits_per_thread"]
    assert m256["kv_accum_regs_per_thread"] == 256.0 and (not m256["rf_kv_fits_per_thread"])
    assert m256_f3["kv_accum_regs_per_thread"] == 128.0 and m256_f3["rf_kv_fits_per_thread"]


def test_ch12_sram_feasible_tile_sweep() -> None:
    sw = K.sweep_sram_feasible_tiles()
    assert sw["kv_outer"]["best_launchable"]["bwd_hbm_mib"] == 3889.0
    assert sw["r4_single_head"]["best_launchable"]["bwd_hbm_mib"] == 4607.0
    assert sw["r4_single_head"]["best_launchable"]["fwd_hbm_read_mib"] == 908.5
    assert sw["r4_single_128_128"]["bwd_hbm_mib"] == 5504.5
    assert sw["r4_single_128_128"]["fwd_hbm_read_mib"] == 1088.0
    assert sw["r4_group_shared"]["best_launchable"]["bwd_hbm_mib"] == 5384.5
    assert sw["r4_group_shared"]["best_launchable"]["fwd_hbm_read_mib"] == 1064.0
    assert sw["r4_group_shared"]["frozen_tile"]["fwd_hbm_read_mib"] == 1088.0
    assert sw["r4_single_head"]["frozen_tile"]["bwd_hbm_mib"] == 21344.5
    assert sw["r4_single_head"]["frozen_tile"]["fwd_hbm_read_mib"] == 4256.0
    assert 1.15 <= sw["ratio_r4_single_best_over_kv_best"] <= 1.25


def test_public_companion_gate_uses_public_artifacts(tmp_path: Path) -> None:
    """The shared gate validates declared public artifacts and rejects gaps."""
    from tgd.gates import GateConfig, run_gates

    shared = tmp_path / "code" / "tgd"
    shared.mkdir(parents=True)
    (shared / "__init__.py").write_text("")
    (shared / "model.py").write_text("# shared public implementation\n")

    chapter = tmp_path / "code" / "ch01"
    chapter.mkdir()
    script = chapter / "verify.py"
    script.write_text("from tgd import model\n")
    output = chapter / "verify_output.txt"
    output.write_text(
        "  ok    check 1\n"
        "  ok    mutation detected\n"
        "CH01_CANONICAL_FORWARD_PASSED\n"
    )

    cfg = GateConfig(
        root=tmp_path,
        chapter="Chapter 1 -- public companion fixture",
        script="code/ch01/verify.py",
        captured_output="code/ch01/verify_output.txt",
        marker="CH01_CANONICAL_FORWARD_PASSED",
        shared_modules=("model.py",),
    )
    assert run_gates(cfg) == 0

    incomplete = GateConfig(
        root=tmp_path / "missing",
        chapter="Chapter 1 -- incomplete public fixture",
        script="code/ch01/verify.py",
        captured_output="code/ch01/verify_output.txt",
        marker="CH01_CANONICAL_FORWARD_PASSED",
    )
    assert run_gates(incomplete) == 1
