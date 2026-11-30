"""Master Reproducible Benchmark Suite for Passive Varactor-RIS IMD3 Study.

Runs 6 exact-HB-verified experiments (n_harm=9, grid_n=25, frequency-aware
channels, exact conversion-matrix pumped probe with conjugate image, passive
baseband bias-tee impedance Z_bias(df), receiver ACS blocker leakage, fail-closed
evaluation, and 8-sc / 32-sc full-passband 64-QAM OFDM HB validation with
paired bootstrap CIs and sampled vs. certified continuous-time bounds).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.circuit import (
    PRESETS,
    VaractorCellSpec,
    build_hb_lut,
    solve_hb_ofdm_symbol,
    solve_hb_two_tone,
    volterra_imd3_kernel,
)
from src.channel import (
    incident_wave_phasor,
    make_blocker_coexistence_scenario,
    make_self_imd3_scenario,
    make_victim_nulling_scenario,
    outgoing_rx_factor,
    spherical_to_cartesian,
)
from src.solvers import (
    ArrayEvalResult,
    enforce_reverse_safe_hb,
    evaluate_exact_hb,
    sindr_at_acs_db,
    solve_amplitude_aware_linear,
    solve_amplitude_aware_safe,
    solve_bias_backoff_heuristic,
    solve_common_phase_opt,
    solve_hb_lut_nonlinear_opt,
    solve_linear_acs_safe,
    solve_linear_phase,
    solve_linear_phase_safe,
    solve_volterra_safe,
    solve_volterra_spatial_nulling,
)


def make_v_grid(cell: VaractorCellSpec, n_low: int = 55, n_high: int = 25) -> np.ndarray:
    v_split = min(6.0, 0.5 * cell.V_max)
    return np.unique(
        np.concatenate([
            np.linspace(cell.V_min, v_split, n_low),
            np.linspace(v_split, cell.V_max, n_high),
        ])
    )


def paired_bootstrap_ci(
    stat_fn, *arrays: np.ndarray, n_boot: int = 5000, seed: int = 20261126
) -> dict[str, float]:
    """Paired bootstrap 95% percentile CI recomputing `stat_fn` on every resample."""
    arrs = [np.asarray(a) for a in arrays]
    n = len(arrs[0])
    point = float(stat_fn(*arrs))
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_boot, n))
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ib = idx_mat[b]
        vals[b] = float(stat_fn(*[a[ib] for a in arrs]))
    return {
        "point": point,
        "ci95_lo": float(np.percentile(vals, 2.5)),
        "ci95_hi": float(np.percentile(vals, 97.5)),
    }


def summarize_eval(res: ArrayEvalResult) -> dict:
    d = {
        "method": res.method,
        "p_sig_dbm": round(res.p_sig_dbm, 3),
        "p_imd_dbm": round(res.p_imd_dbm, 3),
        "snr_lin_db": round(res.snr_lin_db, 3),
        "sdr_db": round(res.sdr_db, 3),
        "sindr_db": round(res.sindr_db, 3),
        "min_vc_total": round(res.min_vc_total, 4),
        "min_vc_sampled": round(res.min_vc_sampled, 4),
        "max_passivity_ratio": round(res.max_passivity_ratio, 6),
        "n_hb_failures": int(res.n_hb_failures),
    }
    if res.p_blk_lin_w > 0.0 or res.p_img_w > 0.0:
        d.update({
            "p_img_dbm": round(float(10.0 * np.log10(max(res.p_img_w, 1e-30) * 1e3)), 3),
            "max_conj_to_probe_ratio": float(f"{res.max_conj_to_probe_ratio:.3e}"),
            "p_blk_lin_dbm": round(float(10.0 * np.log10(max(res.p_blk_lin_w, 1e-30) * 1e3)), 3),
            "p_blk_acs_dbm": round(float(10.0 * np.log10(max(res.p_blk_acs_w, 1e-30) * 1e3)), 3),
            "sindr_acs27_db": round(sindr_at_acs_db(res, 27.0), 3),
            "sindr_acs33_db": round(sindr_at_acs_db(res, 33.0), 3),
            "sindr_acs40_db": round(sindr_at_acs_db(res, 40.0), 3),
            "sindr_acs45_db": round(sindr_at_acs_db(res, 45.0), 3),
            "sindr_acs_inf_db": round(sindr_at_acs_db(res, np.inf), 3),
        })
    return d


# ---------------------------------------------------------------------------
# Worker helpers for Windows ProcessPoolExecutor (must stay top-level)
# ---------------------------------------------------------------------------
_W_CTX: dict = {}


def _worker_init(ctx: dict | None = None):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    if ctx is not None:
        _W_CTX.clear()
        _W_CTX.update(ctx)


def _mc_seed_worker(args: tuple) -> dict:
    (
        seed_idx, des_th, des_ph, ue_th, ue_ph, blk_th, blk_ph, d_blk, rand_t0
    ) = args
    cell = _W_CTX["cell"]
    V_grid = _W_CTX["V_grid"]
    lut = _W_CTX["lut"]
    acs_db = _W_CTX["acs_db"]

    sc_m = make_blocker_coexistence_scenario(
        cell,
        Nx=16,
        Ny=16,
        d_des=110.0,
        des_theta_deg=des_th,
        des_phi_deg=des_ph,
        eirp_des_dbm=36.0,
        d_blk=d_blk,
        blk_theta_deg=blk_th,
        blk_phi_deg=blk_ph,
        eirp_blk_total_dbm=36.0,
        d_ue=55.0,
        ue_theta_deg=ue_th,
        ue_phi_deg=ue_ph,
        df_hz=25.0e6,
        f1_hz=2.425e9,
        acs_db=acs_db,
    )
    hb_stats: dict = {}
    sols = {
        "linear_rand_t0": solve_linear_phase(sc_m, V_grid, theta0=rand_t0),
        "linear_safe": solve_linear_phase_safe(sc_m, lut, theta0=rand_t0, V_margin=0.05),
        "amp_safe": solve_amplitude_aware_safe(sc_m, lut, V_margin=0.05),
        "bias_backoff_4v": solve_bias_backoff_heuristic(sc_m, V_grid, V_floor=4.0, theta0=rand_t0),
        "common_phase_opt": solve_common_phase_opt(sc_m, V_grid, n_theta0=72, hb_lut=lut, V_margin=0.05)[0],
        "linear_acs_safe": solve_linear_acs_safe(sc_m, lut, V_margin=0.05),
        "volterra_safe": solve_volterra_safe(sc_m, lut, mode="sindr", V_margin=0.05),
        "hb_lut_sindr": solve_hb_lut_nonlinear_opt(sc_m, lut, mode="sindr", V_margin=0.05, stats=hb_stats),
    }
    evals = {}
    for k, vb in sols.items():
        ev = evaluate_exact_hb(sc_m, vb, k)
        evals[k] = {
            "p_sig_w": ev.p_sig_w,
            "p_imd_w": ev.p_imd_w,
            "p_img_w": ev.p_img_w,
            "p_blk_lin_w": ev.p_blk_lin_w,
            "p_noise_w": ev.p_noise_w,
            "sindr_db": ev.sindr_db,
            "p_imd_dbm": ev.p_imd_dbm,
            "snr_lin_db": ev.snr_lin_db,
            "min_vc_total": ev.min_vc_total,
            "min_vc_sampled": ev.min_vc_sampled,
            "max_passivity_ratio": ev.max_passivity_ratio,
        }
    return {"seed_idx": seed_idx, "evals": evals, "hb_stats": hb_stats}


def _tol_draw_worker(args: tuple) -> float:
    sigma_c, sigma_r, draw_seed = args
    sc = _W_CTX["sc"]
    v_hb = _W_CTX["v_hb"]
    rng = np.random.default_rng(draw_seed)
    c_mult = np.clip(1.0 + rng.normal(0.0, sigma_c, size=sc.n_elem), 0.5, 1.5)
    r_mult = np.clip(1.0 + rng.normal(0.0, sigma_r, size=sc.n_elem), 0.5, 1.5)
    ph_imd = sc.imd_drive_phase_factor
    imd_sum = 0.0j
    for n in range(sc.n_elem):
        c_n = replace(sc.cell, Cj0=sc.cell.Cj0 * float(c_mult[n]), R_eff=sc.cell.R_eff * float(r_mult[n]))
        hb = solve_hb_two_tone(c_n, float(v_hb[n]), abs(sc.A_nl[n]), df_hz=sc.df_hz, n_harm=9, grid_n=25)
        imd_sum += sc.h_vic[n] * hb.vref_imd * ph_imd[n]
    return float(10.0 * np.log10(max(abs(imd_sum) ** 2, 1e-30) * 1e3))


def _exp6_geom_worker(args: tuple) -> dict:
    idx, g_params = args
    cell = _W_CTX["cell"]
    V_grid = _W_CTX["V_grid"]
    lut_true = _W_CTX["lut_true"]
    dac_bits = _W_CTX["dac_bits"]
    dac_luts = _W_CTX["dac_luts"]
    angle_errs = _W_CTX["angle_errs"]

    sc_g = make_blocker_coexistence_scenario(
        cell,
        Nx=16,
        Ny=16,
        d_des=110.0,
        des_theta_deg=g_params["des_th"],
        des_phi_deg=g_params["des_ph"],
        eirp_des_dbm=36.0,
        d_blk=g_params["d_blk"],
        blk_theta_deg=g_params["blk_th"],
        blk_phi_deg=g_params["blk_ph"],
        eirp_blk_total_dbm=36.0,
        d_ue=55.0,
        ue_theta_deg=g_params["ue_th"],
        ue_phi_deg=g_params["ue_ph"],
        df_hz=25.0e6,
        f1_hz=2.425e9,
        acs_db=45.0,
    )
    v_hb_cont = solve_hb_lut_nonlinear_opt(sc_g, lut_true, mode="sindr", V_margin=0.05)

    dac_res = {}
    for b in dac_bits:
        lut_b = dac_luts[b]
        lvls = lut_b.V_grid
        v_t0_dir, _, _ = solve_common_phase_opt(sc_g, lvls, n_theta0=72, hb_lut=lut_b, V_margin=0.05)
        v_hb_dir = solve_hb_lut_nonlinear_opt(sc_g, lut_b, mode="sindr", V_margin=0.05)
        v_hb_postq = enforce_reverse_safe_hb(
            sc_g, lvls[np.argmin(np.abs(v_hb_cont[:, None] - lvls[None, :]), axis=1)], lvls, V_min_req=0.05
        )
        rt = evaluate_exact_hb(sc_g, v_t0_dir, f"t0_{b}b")
        rh_d = evaluate_exact_hb(sc_g, v_hb_dir, f"hb_dir_{b}b")
        rh_q = evaluate_exact_hb(sc_g, v_hb_postq, f"hb_q_{b}b")
        dac_res[b] = {
            "t0": (rt.sindr_db, rt.min_vc_total),
            "vol_direct": (eval_vol_d := evaluate_exact_hb(sc_g, solve_volterra_safe(sc_g, lut_b, mode="sindr", V_margin=0.05), f"vol_dir_{b}b")).sindr_db,
            "hb_direct": (rh_d.sindr_db, rh_d.min_vc_total),
            "hb_postq": (rh_q.sindr_db, rh_q.min_vc_total),
        }
        dac_res[b]["vol_direct"] = (eval_vol_d.sindr_db, eval_vol_d.min_vc_total)

    csi_res = {}
    r_as_true = evaluate_exact_hb(sc_g, solve_amplitude_aware_safe(sc_g, lut_true, V_margin=0.05), "as")
    for dth in angle_errs:
        sc_est = make_blocker_coexistence_scenario(
            cell,
            Nx=16,
            Ny=16,
            d_des=110.0,
            des_theta_deg=g_params["des_th"],
            des_phi_deg=g_params["des_ph"],
            eirp_des_dbm=36.0,
            d_blk=g_params["d_blk"],
            blk_theta_deg=g_params["blk_th"] + dth,
            blk_phi_deg=g_params["blk_ph"],
            eirp_blk_total_dbm=36.0,
            d_ue=55.0,
            ue_theta_deg=g_params["ue_th"],
            ue_phi_deg=g_params["ue_ph"],
            df_hz=25.0e6,
            f1_hz=2.425e9,
            acs_db=45.0,
        )
        vt_est, _, _ = solve_common_phase_opt(sc_est, V_grid, n_theta0=72, hb_lut=lut_true, V_margin=0.05)
        vv_est = solve_volterra_safe(sc_est, lut_true, mode="sindr", V_margin=0.05)
        vh_est = solve_hb_lut_nonlinear_opt(sc_est, lut_true, mode="sindr", V_margin=0.05)
        rt = evaluate_exact_hb(sc_g, vt_est, f"t0_err{dth}")
        rv = evaluate_exact_hb(sc_g, vv_est, f"vol_err{dth}")
        rh = evaluate_exact_hb(sc_g, vh_est, f"hb_err{dth}")
        csi_res[dth] = {"as": r_as_true.sindr_db, "t0": rt.sindr_db, "vol": rv.sindr_db, "hb": rh.sindr_db}

    return {"idx": idx, "dac": dac_res, "csi": csi_res}


def _exp3c_preset_worker(args: tuple) -> tuple[str, list[dict]]:
    pkey, blk_eirps = args
    pcell = PRESETS[pkey]
    pVg = make_v_grid(pcell)
    f1_p = pcell.freq_hz + 25.0e6
    sc_hi = make_blocker_coexistence_scenario(
        pcell, Nx=16, Ny=16, d_des=90.0, eirp_des_dbm=36.0, d_blk=1.0, eirp_blk_total_dbm=40.0,
        d_ue=45.0, df_hz=25.0e6, f1_hz=f1_p, acs_db=45.0,
    )
    sc_lo = make_blocker_coexistence_scenario(
        pcell, Nx=16, Ny=16, d_des=90.0, eirp_des_dbm=36.0, d_blk=1.0, eirp_blk_total_dbm=24.0,
        d_ue=45.0, df_hz=25.0e6, f1_hz=f1_p, acs_db=45.0,
    )
    lut_var = build_hb_lut(
        pcell, float(np.min(np.abs(sc_lo.A_nl))), float(np.max(np.abs(sc_hi.A_nl))),
        n_A=16, V_grid=pVg, df_hz=25.0e6, f1_hz=f1_p,
    )
    rows = []
    for be in blk_eirps:
        sc_p = make_blocker_coexistence_scenario(
            pcell, Nx=16, Ny=16, d_des=90.0, eirp_des_dbm=36.0, d_blk=1.0, eirp_blk_total_dbm=be,
            d_ue=45.0, df_hz=25.0e6, f1_hz=f1_p, acs_db=45.0,
        )
        _, _, t0_info = solve_common_phase_opt(sc_p, pVg, n_theta0=36, hb_lut=lut_var, V_margin=0.05)
        t0_wor = float(t0_info["t0_grid"][int(np.argmin(t0_info["curve_sindr_db"]))])
        r_ls = evaluate_exact_hb(sc_p, solve_linear_phase_safe(sc_p, lut_var, theta0=t0_wor, V_margin=0.05), "lin_safe_wor")
        r_as = evaluate_exact_hb(sc_p, solve_amplitude_aware_safe(sc_p, lut_var, V_margin=0.05), "amp_safe")
        r_t0_p = evaluate_exact_hb(sc_p, solve_common_phase_opt(sc_p, pVg, n_theta0=72, hb_lut=lut_var, V_margin=0.05)[0], "t0")
        r_lacs_p = evaluate_exact_hb(sc_p, solve_linear_acs_safe(sc_p, lut_var, V_margin=0.05), "lin_acs")
        r_vol_p = evaluate_exact_hb(sc_p, solve_volterra_safe(sc_p, lut_var, mode="sindr", V_margin=0.05), "vol_acs")
        r_hb_p = evaluate_exact_hb(sc_p, solve_hb_lut_nonlinear_opt(sc_p, lut_var, mode="sindr", V_margin=0.05), "hb")
        rows.append({
            "eirp_blk_dbm": be,
            "lin_safe_worst_sindr_db": round(r_ls.sindr_db, 2),
            "amp_safe_sindr_db": round(r_as.sindr_db, 2),
            "theta0_sindr_db": round(r_t0_p.sindr_db, 2),
            "lin_acs_safe_sindr_db": round(r_lacs_p.sindr_db, 2),
            "volterra_safe_sindr_db": round(r_vol_p.sindr_db, 2),
            "hb_lut_sindr_db": round(r_hb_p.sindr_db, 2),
            "hb_lut_imd_dbm": round(r_hb_p.p_imd_dbm, 2),
            "amp_safe_imd_dbm": round(r_as.p_imd_dbm, 2),
            "hb_lut_min_vc": round(r_hb_p.min_vc_total, 4),
        })
    return pkey, rows


def _ofdm_self_batch_worker(args: tuple) -> list[dict]:
    v_vec, inc_scale, syms_subset, sym_start_idx = args
    cell = _W_CTX["cell"]
    sc_offsets = _W_CTX["sc_offsets"]
    df_sc = _W_CTX["df_sc"]
    n_fft = _W_CTX["n_fft"]
    mixing_halfwidth = _W_CTX["mixing_halfwidth"]
    n_harm_band = _W_CTX.get("n_harm_band", 3)
    amp_scale = _W_CTX["amp_scale"]
    inc_phase_mat = _W_CTX["inc_phase_mat"]  # shape (n_sc, n_elem)
    A_nl_abs = _W_CTX["A_nl_abs"]            # shape (n_elem,)
    h_band = _W_CTX["h_band"]                # shape (n_band, n_elem)
    in_idx = _W_CTX["in_idx"]
    adj_mask = _W_CTX["adj_mask"]
    n_elem = len(A_nl_abs)

    out_rows = []
    for local_i, sym in enumerate(syms_subset):
        sym_idx = sym_start_idx + local_i
        rx_band = None
        offs_ref = None
        min_v_cert = 1e9
        min_v_samp = 1e9
        max_pass = 0.0
        n_samp_neg = 0
        n_cert_neg = 0
        worst_case = None
        for n in range(n_elem):
            sc_ph = sym * (amp_scale * inc_scale * A_nl_abs[n] * inc_phase_mat[:, n])
            res = solve_hb_ofdm_symbol(
                cell, float(v_vec[n]), sc_offsets, sc_ph, df_sc=df_sc, n_fft=n_fft,
                n_harm_band=n_harm_band, mixing_halfwidth=mixing_halfwidth,
            )
            if offs_ref is None:
                offs_ref = res["offsets"]
                rx_band = np.zeros_like(res["vref_f1_band"])
            rx_band += h_band[:, n] * res["vref_f1_band"]
            if res["min_vc_total"] < min_v_cert:
                min_v_cert = float(res["min_vc_total"])
                worst_case = (float(v_vec[n]), sc_ph.copy())
            min_v_samp = min(min_v_samp, float(res["min_vc_sampled"]))
            if res["min_vc_sampled"] < 0.0:
                n_samp_neg += 1
            if res["min_vc_total"] < 0.0:
                n_cert_neg += 1
            max_pass = max(max_pass, float(res["passivity_ratio"]))
        out_rows.append({
            "sym_idx": sym_idx,
            "offs_ref": offs_ref,
            "rx_in": rx_band[in_idx],
            "adj_w": float(np.sum(np.abs(rx_band[adj_mask]) ** 2)),
            "psd_w": np.abs(rx_band) ** 2,
            "min_v_cert": min_v_cert,
            "min_v_samp": min_v_samp,
            "max_pass": max_pass,
            "n_samp_neg": n_samp_neg,
            "n_cert_neg": n_cert_neg,
            "worst_case": worst_case,
        })
    return out_rows


def _ofdm_blk_batch_worker(args: tuple) -> list[dict]:
    v_vec, syms_subset = args
    cell = _W_CTX["cell"]
    blk_offsets = _W_CTX["blk_offsets"]
    des_band_offs = _W_CTX["des_band_offs"]
    df_sc = _W_CTX["df_sc"]
    amp_scale = _W_CTX["amp_scale"]
    blk_phase_mat = _W_CTX["blk_phase_mat"]  # shape (8, n_elem)
    A_nl_abs = _W_CTX["A_nl_abs"]
    A_des_k = _W_CTX["A_des_k"]
    h_des_k = _W_CTX["h_des_k"]
    h_blk_ue_k = _W_CTX["h_blk_ue_k"]
    n_elem = len(A_nl_abs)

    rows = []
    for sym in syms_subset:
        rx_leak = np.zeros(len(des_band_offs), dtype=complex)
        rx_sig = np.zeros(len(des_band_offs), dtype=complex)
        rx_img = np.zeros(len(des_band_offs), dtype=complex)
        rx_blk_lin = np.zeros(len(blk_offsets), dtype=complex)
        min_v_cert, min_v_samp = 1e9, 1e9
        max_pass_b = 0.0
        max_conj_rat = 0.0
        worst_case_b = None
        des_idx = blk_idx = None
        for n in range(n_elem):
            sc_ph = sym * (amp_scale * A_nl_abs[n] * blk_phase_mat[:, n])
            res = solve_hb_ofdm_symbol(
                cell, float(v_vec[n]), blk_offsets, sc_ph, df_sc=df_sc, n_fft=4096,
                n_harm_band=3, probe_offsets=des_band_offs,
            )
            if des_idx is None:
                offs_r = res["offsets"]
                des_idx = np.array([int(np.where(offs_r == k)[0][0]) for k in des_band_offs])
                blk_idx = np.array([int(np.where(offs_r == k)[0][0]) for k in blk_offsets])
            rx_leak += h_des_k[:, n] * res["vref_f1_band"][des_idx]
            rx_blk_lin += h_blk_ue_k[:, n] * res["vref_f1_band"][blk_idx]
            rx_sig += h_des_k[:, n] * res["probe_gammas"] * A_des_k[:, n]
            rx_img += h_des_k[:, n] * res["probe_conj_gammas"] * np.conj(A_des_k[:, n])
            max_conj_rat = max(
                max_conj_rat,
                float(np.max(np.abs(res["probe_conj_gammas"]) / np.maximum(np.abs(res["probe_gammas"]), 1e-30))),
            )
            if res["min_vc_total"] < min_v_cert:
                min_v_cert = float(res["min_vc_total"])
                worst_case_b = (float(v_vec[n]), sc_ph.copy())
            min_v_samp = min(min_v_samp, float(res["min_vc_sampled"]))
            max_pass_b = max(max_pass_b, float(res["passivity_ratio"]))
        rows.append({
            "p_inb": float(np.sum(np.abs(rx_leak) ** 2)),
            "p_sig": float(np.sum(np.abs(rx_sig) ** 2)),
            "p_img": float(np.sum(np.abs(rx_img) ** 2)),
            "p_blk_lin": float(np.sum(np.abs(rx_blk_lin) ** 2)),
            "min_v_cert": min_v_cert,
            "min_v_samp": min_v_samp,
            "max_pass_b": max_pass_b,
            "max_conj_rat": max_conj_rat,
            "worst_case_b": worst_case_b,
        })
    return rows


# ---------------------------------------------------------------------------
# Exp 1: Unit-Cell Physics, Topology, M4 Baseband Impedance, M8 Image Probe
# ---------------------------------------------------------------------------
def run_exp1_unit_cell(curves: dict) -> dict:
    print("\n[Exp 1] Unit-Cell Physics, 3-Node Topology, M4 Baseband Impedance & M8 Probe...")
    out = {}
    for key in ("abeywickrama_2p4g", "smv1231_2p4g", "smv2019_3p5g"):
        cell = PRESETS[key]
        Vs = np.linspace(cell.V_min, cell.V_max, 300)
        f1_adj = cell.freq_hz + 25.0e6
        G, a3, Hv, a3_dir, a3_21, _ = volterra_imd3_kernel(
            cell, Vs, df_hz=25.0e6, f1_hz=f1_adj, return_components=True
        )
        G_2m, a3_2m, _ = volterra_imd3_kernel(cell, Vs, df_hz=2.0e6)

        v_checks = np.linspace(cell.V_min + 0.3, cell.V_max * 0.9, 8)
        rel_errs = []
        rel_errs_2m = []
        max_pass = 0.0
        hb_a3_mags = []
        for vc in v_checks:
            _, a3_v, _ = volterra_imd3_kernel(cell, float(vc), df_hz=25.0e6, f1_hz=f1_adj)
            hb = solve_hb_two_tone(cell, float(vc), 5e-3, df_hz=25.0e6, f1_hz=f1_adj, n_harm=9, grid_n=25)
            rel_errs.append(float(abs(a3_v - hb.a3_eff) / max(abs(hb.a3_eff), 1e-25)))
            max_pass = max(max_pass, hb.passivity_ratio)
            hb_a3_mags.append(float(abs(hb.a3_eff)))

            _, a3_v2, _ = volterra_imd3_kernel(cell, float(vc), df_hz=2.0e6)
            hb2 = solve_hb_two_tone(cell, float(vc), 5e-3, df_hz=2.0e6, n_harm=9, grid_n=25)
            rel_errs_2m.append(float(abs(a3_v2 - hb2.a3_eff) / max(abs(hb2.a3_eff), 1e-25)))
            max_pass = max(max_pass, hb2.passivity_ratio)

        span_deg = float(np.degrees(np.ptp(np.unwrap(np.angle(G)))))
        dr_db = float(20.0 * np.log10(np.max(np.abs(a3)) / np.min(np.abs(a3))))
        imax = int(np.argmax(np.abs(a3)))
        imin = int(np.argmin(np.abs(a3)))
        diff_ang = np.degrees(np.angle(a3 * np.conj(G)))

        # Minor #11: Strict interior local minimum definition for 2nd-harmonic cancellation notch
        notch_ratio = np.abs(a3) / (np.abs(a3_dir) + 1e-30)
        interior_min_idx = [
            i for i in range(1, len(Vs) - 1)
            if (notch_ratio[i] < notch_ratio[i - 1])
            and (notch_ratio[i] < notch_ratio[i + 1])
            and (notch_ratio[i] < 0.9)
        ]
        if interior_min_idx:
            i_notch = int(min(interior_min_idx, key=lambda idx: notch_ratio[idx]))
            notch_v = round(float(Vs[i_notch]), 3)
            notch_db = round(float(20.0 * np.log10(max(notch_ratio[i_notch], 1e-12))), 2)
        else:
            notch_v = None
            notch_db = None

        curves[f"exp1_{key}_V"] = Vs
        curves[f"exp1_{key}_G"] = G
        curves[f"exp1_{key}_a3"] = a3
        curves[f"exp1_{key}_a3_dir"] = a3_dir
        curves[f"exp1_{key}_a3_21"] = a3_21
        curves[f"exp1_{key}_Hv"] = Hv
        curves[f"exp1_{key}_v_checks"] = v_checks
        curves[f"exp1_{key}_hb_a3_mags"] = np.array(hb_a3_mags)

        out[key] = {
            "name": cell.name,
            "topology": cell.topology,
            "freq_ghz": cell.freq_hz / 1e9,
            "phase_span_deg": round(span_deg, 2),
            "gamma_min": round(float(np.min(np.abs(G))), 4),
            "gamma_max": round(float(np.max(np.abs(G))), 4),
            "a3_max_v_bias": round(float(Vs[imax]), 3),
            "a3_max_mag": float(np.abs(a3[imax])),
            "a3_min_v_bias": round(float(Vs[imin]), 3),
            "a3_min_mag": float(np.abs(a3[imin])),
            "imd3_dynamic_range_db": round(dr_db, 2),
            "imd3_dynamic_range_df2mhz_db": round(float(20.0 * np.log10(np.max(np.abs(a3_2m)) / np.min(np.abs(a3_2m)))), 2),
            "max_volterra_hb_rel_err": float(max(rel_errs)),
            "max_volterra_hb_rel_err_df2mhz": float(max(rel_errs_2m)),
            "max_passivity_ratio": round(max_pass, 8),
            "ang_a3_minus_G_deg_range": [round(float(diff_ang.min()), 1), round(float(diff_ang.max()), 1)],
            "second_harmonic_interior_notch_v": notch_v,
            "second_harmonic_interior_notch_db": notch_db,
        }
        print(
            f"  {cell.name:44s}: span={span_deg:5.1f} deg, DR={dr_db:5.1f} dB, "
            f"max_rel_err={max(rel_errs):.2e}, interior_notch={notch_db} dB @ {notch_v}V"
        )

    # Minor #12: Full bias-sweep package-topology error (max, median, and 1.5 V)
    smv_3n = PRESETS["smv1231_2p4g"]
    smv_2n = replace(smv_3n, topology="lumped_2node")
    Vs_smv = np.linspace(smv_3n.V_min, smv_3n.V_max, 300)
    _, a3_3_all, _ = volterra_imd3_kernel(smv_3n, Vs_smv, df_hz=25.0e6, f1_hz=2.425e9)
    _, a3_2_all, _ = volterra_imd3_kernel(smv_2n, Vs_smv, df_hz=25.0e6, f1_hz=2.425e9)
    delta_db_all = 20.0 * np.log10(np.abs(a3_3_all) / np.abs(a3_2_all))
    rel_c_all = np.abs(a3_2_all - a3_3_all) / np.abs(a3_3_all)
    g3_15, a3_3_15, _ = volterra_imd3_kernel(smv_3n, 1.5, df_hz=25.0e6, f1_hz=2.425e9)
    g2_15, a3_2_15, _ = volterra_imd3_kernel(smv_2n, 1.5, df_hz=25.0e6, f1_hz=2.425e9)
    out["smv1231_topology_comparison"] = {
        "at_1p5v_gamma_3node_abs": round(float(abs(g3_15)), 5),
        "at_1p5v_gamma_2node_abs": round(float(abs(g2_15)), 5),
        "at_1p5v_a3_3node_abs": round(float(abs(a3_3_15)), 6),
        "at_1p5v_a3_2node_abs": round(float(abs(a3_2_15)), 6),
        "at_1p5v_rel_complex_a3_err": round(float(abs(a3_2_15 - a3_3_15) / abs(a3_3_15)), 5),
        "at_1p5v_imd3_power_delta_db": round(float(20.0 * np.log10(abs(a3_3_15) / abs(a3_2_15))), 3),
        "max_abs_imd3_delta_across_bias_db": round(float(np.max(np.abs(delta_db_all))), 3),
        "median_abs_imd3_delta_across_bias_db": round(float(np.median(np.abs(delta_db_all))), 3),
        "max_rel_complex_err_across_bias": round(float(np.max(rel_c_all)), 5),
        "median_rel_complex_err_across_bias": round(float(np.median(rel_c_all)), 5),
    }

    # M4: Baseband bias-feed impedance sensitivity (0 Ohm to 10 kOhm @ df = 25 MHz)
    rb_vals = [0.0, 50.0, 500.0, 1000.0, 5000.0, 10000.0]
    m4_summary = {}
    for key in ("smv1231_2p4g", "abeywickrama_2p4g"):
        base_cell = PRESETS[key]
        Vs_m4 = np.linspace(base_cell.V_min, base_cell.V_max, 300)
        f1_adj = base_cell.freq_hz + 25.0e6
        _, a3_ref, _ = volterra_imd3_kernel(base_cell, Vs_m4, df_hz=25.0e6, f1_hz=f1_adj)
        if key == "smv1231_2p4g":
            curves["exp1_m4_smv1231_V"] = Vs_m4
        rows_m4 = []
        max_pass_m4 = 0.0
        for rb in rb_vals:
            c_rb = replace(base_cell, R_bias=rb, C_bp=0.5e-12)
            _, a3_rb, _ = volterra_imd3_kernel(c_rb, Vs_m4, df_hz=25.0e6, f1_hz=f1_adj)
            for v_chk in (1.5, 4.0):
                hb_rb = solve_hb_two_tone(c_rb, v_chk, 0.35, df_hz=25.0e6, f1_hz=f1_adj, n_harm=9, grid_n=25)
                max_pass_m4 = max(max_pass_m4, hb_rb.passivity_ratio)
            shift_db = 20.0 * np.log10(np.abs(a3_rb) / np.abs(a3_ref))
            rows_m4.append({
                "r_bias_ohm": rb,
                "max_pos_shift_db": round(float(np.max(shift_db)), 3),
                "min_neg_shift_db": round(float(np.min(shift_db)), 3),
                "median_abs_shift_db": round(float(np.median(np.abs(shift_db))), 4),
            })
            if key == "smv1231_2p4g" and rb in (0.0, 50.0, 1000.0, 10000.0):
                tag = {0.0: "0", 50.0: "50", 1000.0: "1k", 10000.0: "10k"}[rb]
                curves[f"exp1_m4_smv1231_rbias_{tag}_a3"] = a3_rb
        m4_summary[key] = {"rows": rows_m4, "max_hb_passivity_ratio": round(max_pass_m4, 8)}
        print(f"  [M4 Bias-Tee {key:18s}] 1kOhm max shift={rows_m4[3]['min_neg_shift_db']:+.2f}/{rows_m4[3]['max_pos_shift_db']:+.2f} dB, 10kOhm={rows_m4[5]['min_neg_shift_db']:+.2f}/{rows_m4[5]['max_pos_shift_db']:+.2f} dB (pass={max_pass_m4:.6f})")
    out["baseband_bias_impedance_sweep"] = m4_summary

    # M8: Pumped conjugate-image conversion ratio |Gamma'| / |Gamma_probe|
    m8_summary = {}
    for key in ("smv1231_2p4g", "abeywickrama_2p4g"):
        cell = PRESETS[key]
        f1_adj = cell.freq_hz + 25.0e6
        best_ratio = 0.0
        best_loc = {}
        for V in (1.0, 2.0, 3.0, 5.0, 10.0):
            for A in (0.2, 0.4, 0.6):
                hb = solve_hb_two_tone(cell, V, A, df_hz=25.0e6, f1_hz=f1_adj, n_harm=9, grid_n=25, compute_probe=True)
                if hb.min_vc_total >= 0.05:
                    rat = float(abs(hb.Gamma_probe_conj_imd) / max(abs(hb.Gamma_probe_imd), 1e-30))
                    if rat > best_ratio:
                        best_ratio = rat
                        best_loc = {"V": V, "A": A, "min_vc_total": round(hb.min_vc_total, 4)}
        m8_summary[key] = {
            "max_conj_to_probe_ratio": round(best_ratio, 6),
            "max_conj_to_probe_db": round(float(20.0 * np.log10(max(best_ratio, 1e-12))), 2),
            "at": best_loc,
        }
        print(f"  [M8 Conj Probe {key:18s}] max |Gamma'|/|Gamma| = {best_ratio:.5f} ({m8_summary[key]['max_conj_to_probe_db']:+.1f} dB)")
    out["conjugate_probe_diagnostic"] = m8_summary
    return out


# ---------------------------------------------------------------------------
# Exp 2: Regime I Self-IMD3 on Datasheet SMV1231-2.4G (+ Equal-RX + Modeled ref)
# ---------------------------------------------------------------------------
def run_exp2_self_imd3(curves: dict) -> dict:
    print("\n[Exp 2] Regime I: Near-BS Self-IMD3 on SMV1231-2.4G (M2 Safe Baselines & Equal-RX Check)...")
    cell = PRESETS["smv1231_2p4g"]
    V_grid = make_v_grid(cell)
    sc = make_self_imd3_scenario(cell, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0, d_ue=30.0)
    lut = build_hb_lut(
        cell, float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl))), n_A=10, V_grid=V_grid
    )

    t0_12 = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    lin_12 = [evaluate_exact_hb(sc, solve_linear_phase(sc, V_grid, theta0=float(t)), f"lin_{i}") for i, t in enumerate(t0_12)]
    r_lin = lin_12[0]
    r_lin_med = sorted(lin_12, key=lambda x: x.sdr_db)[len(lin_12) // 2]

    r_lin_safe = evaluate_exact_hb(sc, solve_linear_phase_safe(sc, lut, theta0=0.0, V_margin=0.05), "Linear-Safe")
    r_amp = evaluate_exact_hb(sc, solve_amplitude_aware_linear(sc, V_grid), "Amplitude-Aware Linear")
    v_amp_safe = solve_amplitude_aware_safe(sc, lut, V_margin=0.05)
    r_amp_safe = evaluate_exact_hb(sc, v_amp_safe, "Amp-Aware-Safe")
    r_bk4 = evaluate_exact_hb(sc, solve_bias_backoff_heuristic(sc, V_grid, V_floor=4.0), "Bias-Backoff (V>=4V)")
    v_t0, _, _ = solve_common_phase_opt(sc, V_grid, n_theta0=72, hb_lut=lut, V_margin=0.05)
    r_t0 = evaluate_exact_hb(sc, v_t0, "Common-Phase Opt (HB-safe)")
    r_vol_safe_ref = evaluate_exact_hb(
        sc, solve_volterra_safe(sc, lut, mode="lagrangian", lam_imd=900.0, V_margin=0.05), "Volterra-Safe (lam=900)"
    )

    lams = [0.0, 40.0, 150.0, 450.0, 900.0, 2000.0, 5000.0]
    pareto_vol_safe = []
    pareto_vol_unsafe = []
    pareto_hblut = []
    r_hb900 = None
    for lam in lams:
        v_vu = solve_volterra_spatial_nulling(sc, V_grid, mode="lagrangian", lam_imd=lam)
        pareto_vol_unsafe.append({"lam": lam, **summarize_eval(evaluate_exact_hb(sc, v_vu, f"Volterra-Unsafe (lam={lam})"))})

        v_vs = solve_volterra_safe(sc, lut, mode="lagrangian", lam_imd=lam, V_margin=0.05)
        pareto_vol_safe.append({"lam": lam, **summarize_eval(evaluate_exact_hb(sc, v_vs, f"Volterra-Safe (lam={lam})"))})

        v_hb = solve_hb_lut_nonlinear_opt(sc, lut, mode="lagrangian", lam_imd=lam, V_margin=0.05)
        r_hb = evaluate_exact_hb(sc, v_hb, f"HB-LUT (lam={lam})")
        pareto_hblut.append({"lam": lam, **summarize_eval(r_hb)})
        if lam == 900.0:
            r_hb900 = r_hb

    # Equal-RX-power comparison against Amp-Aware-Safe (back off BS EIRP so P_sig matches HB-LUT lam=900)
    delta_db = r_hb900.p_sig_dbm - r_amp_safe.p_sig_dbm
    sc_eq = make_self_imd3_scenario(cell, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0 + delta_db, d_ue=30.0)
    r_eq = evaluate_exact_hb(sc_eq, v_amp_safe, "Amp-Aware-Safe (Equal-RX)")
    # One-step exact refinement so |P_sig_eq - P_sig_hb900| < 0.05 dB
    corr_db = r_hb900.p_sig_dbm - r_eq.p_sig_dbm
    sc_eq = make_self_imd3_scenario(cell, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0 + delta_db + corr_db, d_ue=30.0)
    r_eq = evaluate_exact_hb(sc_eq, v_amp_safe, "Amp-Aware-Safe (Equal-RX)")
    print(
        f"  [SMV1231 43dBm] LinSafe={r_lin_safe.p_sig_dbm:.2f}/{r_lin_safe.sdr_db:.2f} | "
        f"AmpSafe={r_amp_safe.p_sig_dbm:.2f}/{r_amp_safe.sdr_db:.2f} | "
        f"AmpSafeEq={r_eq.p_sig_dbm:.2f}/{r_eq.sdr_db:.2f} | "
        f"HB900={r_hb900.p_sig_dbm:.2f}/{r_hb900.sdr_db:.2f} | Backoff4V={r_bk4.p_sig_dbm:.2f}/{r_bk4.sdr_db:.2f}"
    )

    curves["exp2_pareto_vol_sig_dbm"] = np.array([p["p_sig_dbm"] for p in pareto_vol_safe])
    curves["exp2_pareto_vol_sdr_db"] = np.array([p["sdr_db"] for p in pareto_vol_safe])
    curves["exp2_pareto_vol_minv"] = np.array([p["min_vc_total"] for p in pareto_vol_safe])
    curves["exp2_pareto_hb_sig_dbm"] = np.array([p["p_sig_dbm"] for p in pareto_hblut])
    curves["exp2_pareto_hb_sdr_db"] = np.array([p["sdr_db"] for p in pareto_hblut])
    curves["exp2_pareto_hb_minv"] = np.array([p["min_vc_total"] for p in pareto_hblut])

    eirps = [33.0, 36.0, 39.0, 41.0, 43.0, 45.0]
    eirp_sweep = []
    for eirp in eirps:
        sc_e = make_self_imd3_scenario(cell, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=eirp, d_ue=30.0)
        lut_e = build_hb_lut(
            cell, float(np.min(np.abs(sc_e.A_nl))), float(np.max(np.abs(sc_e.A_nl))), n_A=8, V_grid=V_grid
        )
        rl = evaluate_exact_hb(sc_e, solve_linear_phase(sc_e, V_grid, theta0=0.0), "Linear")
        rls = evaluate_exact_hb(sc_e, solve_linear_phase_safe(sc_e, lut_e, theta0=0.0, V_margin=0.05), "Linear-Safe")
        ras = evaluate_exact_hb(sc_e, solve_amplitude_aware_safe(sc_e, lut_e, V_margin=0.05), "Amp-Safe")
        rvs = evaluate_exact_hb(
            sc_e, solve_volterra_safe(sc_e, lut_e, mode="lagrangian", lam_imd=900.0, V_margin=0.05), "Volterra-Safe"
        )
        rh = evaluate_exact_hb(
            sc_e, solve_hb_lut_nonlinear_opt(sc_e, lut_e, mode="lagrangian", lam_imd=900.0, V_margin=0.05), "HB-LUT"
        )
        eirp_sweep.append({
            "eirp_dbm": eirp,
            "linear": summarize_eval(rl),
            "linear_safe": summarize_eval(rls),
            "amp_safe": summarize_eval(ras),
            "volterra_safe_lam900": summarize_eval(rvs),
            "hb_lut_lam900": summarize_eval(rh),
        })

    # Compact secondary reference on Modeled-2.4G
    c_mod = PRESETS["abeywickrama_2p4g"]
    Vg_m = make_v_grid(c_mod)
    sc_m = make_self_imd3_scenario(c_mod, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0, d_ue=30.0)
    lut_m = build_hb_lut(c_mod, float(np.min(np.abs(sc_m.A_nl))), float(np.max(np.abs(sc_m.A_nl))), n_A=10, V_grid=Vg_m)
    v_m_as = solve_amplitude_aware_safe(sc_m, lut_m, V_margin=0.05)
    r_m_lin = evaluate_exact_hb(sc_m, solve_linear_phase(sc_m, Vg_m), "Linear")
    r_m_ls = evaluate_exact_hb(sc_m, solve_linear_phase_safe(sc_m, lut_m, V_margin=0.05), "Linear-Safe")
    r_m_as = evaluate_exact_hb(sc_m, v_m_as, "Amp-Safe")
    r_m_bk = evaluate_exact_hb(sc_m, solve_bias_backoff_heuristic(sc_m, Vg_m, V_floor=4.0), "Backoff-4V")
    r_m_hb = evaluate_exact_hb(sc_m, solve_hb_lut_nonlinear_opt(sc_m, lut_m, mode="lagrangian", lam_imd=150.0, V_margin=0.05), "HB-LUT (lam=150)")
    d_m_eq = r_m_hb.p_sig_dbm - r_m_as.p_sig_dbm
    sc_m_eq = make_self_imd3_scenario(c_mod, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0 + d_m_eq, d_ue=30.0)
    r_m_eq = evaluate_exact_hb(sc_m_eq, v_m_as, "Amp-Safe (Equal-RX)")

    return {
        "primary_preset": "smv1231_2p4g",
        "hero_baselines": {
            "linear_phase": summarize_eval(r_lin),
            "linear_phase_12t0_median": summarize_eval(r_lin_med),
            "linear_safe": summarize_eval(r_lin_safe),
            "amplitude_aware_linear": summarize_eval(r_amp),
            "amp_safe": summarize_eval(r_amp_safe),
            "amp_safe_equal_rx": summarize_eval(r_eq),
            "bias_backoff_4v": summarize_eval(r_bk4),
            "common_phase_opt": summarize_eval(r_t0),
            "volterra_safe_lam900": summarize_eval(r_vol_safe_ref),
            "hb_lut_lam900": summarize_eval(r_hb900),
        },
        "pareto_volterra_safe": pareto_vol_safe,
        "pareto_volterra_unsafe": pareto_vol_unsafe,
        "pareto_hb_lut": pareto_hblut,
        "eirp_sweep": eirp_sweep,
        "modeled_2p4g_reference": {
            "linear": summarize_eval(r_m_lin),
            "linear_safe": summarize_eval(r_m_ls),
            "amp_safe": summarize_eval(r_m_as),
            "amp_safe_equal_rx": summarize_eval(r_m_eq),
            "bias_backoff_4v": summarize_eval(r_m_bk),
            "hb_lut_lam150": summarize_eval(r_m_hb),
        },
    }


# ---------------------------------------------------------------------------
# Exp 3: Regime II Adjacent-Channel Blocker Coexistence (f1=2.425G, df=25M, ACS=45/33, 100-seed MC)
# ---------------------------------------------------------------------------
def run_exp3_blocker_coexistence(curves: dict) -> dict:
    print("\n[Exp 3] Regime II: True Adjacent-Channel Blocker (f1=2.425G, df=25M, ACS, 100-Seed MC on SMV1231)...")
    cell = PRESETS["smv1231_2p4g"]
    V_grid = make_v_grid(cell)

    sc = make_blocker_coexistence_scenario(
        cell, Nx=16, Ny=16, d_des=110.0, eirp_des_dbm=36.0, d_blk=1.1, eirp_blk_total_dbm=36.0,
        d_ue=55.0, df_hz=25.0e6, f1_hz=2.425e9, acs_db=45.0,
    )
    lut = build_hb_lut(
        cell, float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl))),
        n_A=10, V_grid=V_grid, df_hz=sc.df_hz, f1_hz=sc.freq_nl1_hz,
    )

    t0_sweep_grid = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    t0_sig, t0_imd, t0_sindr, t0_safe_sindr = [], [], [], []
    for t0 in t0_sweep_grid:
        ru = evaluate_exact_hb(sc, solve_linear_phase(sc, V_grid, theta0=float(t0)), "t0_u")
        rs = evaluate_exact_hb(sc, solve_linear_phase_safe(sc, lut, theta0=float(t0), V_margin=0.05), "t0_s")
        t0_sig.append(ru.p_sig_dbm)
        t0_imd.append(ru.p_imd_dbm)
        t0_sindr.append(ru.sindr_db)
        t0_safe_sindr.append(rs.sindr_db)
    t0_sig = np.array(t0_sig)
    t0_imd = np.array(t0_imd)
    t0_sindr = np.array(t0_sindr)
    t0_safe_sindr = np.array(t0_safe_sindr)
    curves["exp3_t0_deg"] = np.degrees(t0_sweep_grid)
    curves["exp3_t0_sig_dbm"] = t0_sig
    curves["exp3_t0_imd_dbm"] = t0_imd
    curves["exp3_t0_sindr_db"] = t0_sindr
    curves["exp3_t0_safe_sindr_db"] = t0_safe_sindr

    worst_t0 = float(t0_sweep_grid[int(np.argmin(t0_sindr))])
    med_t0 = float(t0_sweep_grid[int(np.argsort(t0_sindr)[len(t0_sindr) // 2])])
    worst_t0_safe = float(t0_sweep_grid[int(np.argmin(t0_safe_sindr))])

    r_worst = evaluate_exact_hb(sc, solve_linear_phase(sc, V_grid, theta0=worst_t0), "Linear-Phase (worst theta0)")
    r_med = evaluate_exact_hb(sc, solve_linear_phase(sc, V_grid, theta0=med_t0), "Linear-Phase (median theta0)")
    r_lin_safe = evaluate_exact_hb(sc, solve_linear_phase_safe(sc, lut, theta0=worst_t0_safe, V_margin=0.05), "Linear-Safe (worst)")
    r_amp_safe = evaluate_exact_hb(sc, solve_amplitude_aware_safe(sc, lut, V_margin=0.05), "Amp-Aware-Safe")
    r_bk4 = evaluate_exact_hb(sc, solve_bias_backoff_heuristic(sc, V_grid, V_floor=4.0, theta0=worst_t0), "Bias-Backoff (V>=4V)")
    r_t0_opt = evaluate_exact_hb(sc, solve_common_phase_opt(sc, V_grid, n_theta0=144, hb_lut=lut, V_margin=0.05)[0], "Common-Phase Opt (theta0*)")
    r_lin_acs = evaluate_exact_hb(sc, solve_linear_acs_safe(sc, lut, V_margin=0.05), "Linear-ACS-Safe (ACS=45)")
    r_vol_safe = evaluate_exact_hb(sc, solve_volterra_safe(sc, lut, mode="sindr", V_margin=0.05), "Volterra-ACS-Safe (ACS=45)")
    r_hb = evaluate_exact_hb(sc, solve_hb_lut_nonlinear_opt(sc, lut, mode="sindr", V_margin=0.05), "Proposed HB-LUT (ACS=45)")
    r_hb_deep = evaluate_exact_hb(
        sc, solve_hb_lut_nonlinear_opt(sc, lut, mode="constrained_null", max_linear_loss_db=0.15, V_margin=0.05),
        "HB-LUT Deep Null (<=0.15dB)",
    )

    # Parametric ACS = 33 dB (TS 138 101-1 >=3.3 GHz UE table; <2.7 GHz 20 MHz is 27 dB below)
    sc_33 = replace(sc, acs_db=33.0)
    r_as_33 = evaluate_exact_hb(sc_33, solve_amplitude_aware_safe(sc_33, lut, V_margin=0.05), "Amp-Aware-Safe (ACS=33)")
    r_t0_33 = evaluate_exact_hb(sc_33, solve_common_phase_opt(sc_33, V_grid, n_theta0=144, hb_lut=lut, V_margin=0.05)[0], "Common-Phase (ACS=33)")
    r_lacs_33 = evaluate_exact_hb(sc_33, solve_linear_acs_safe(sc_33, lut, V_margin=0.05), "Linear-ACS-Safe (ACS=33)")
    r_vol_33 = evaluate_exact_hb(sc_33, solve_volterra_safe(sc_33, lut, mode="sindr", V_margin=0.05), "Volterra-ACS-Safe (ACS=33)")
    r_hb_33 = evaluate_exact_hb(sc_33, solve_hb_lut_nonlinear_opt(sc_33, lut, mode="sindr", V_margin=0.05), "HB-LUT (ACS=33)")

    # Simplified flat-filter ACS = 27 dB (<2.7 GHz, 20 MHz UE ACS per ETSI TS 138 101-1 sec. 7.5.1)
    sc_27 = replace(sc, acs_db=27.0)
    r_as_27 = evaluate_exact_hb(sc_27, solve_amplitude_aware_safe(sc_27, lut, V_margin=0.05), "Amp-Aware-Safe (ACS=27)")
    r_t0_27 = evaluate_exact_hb(sc_27, solve_common_phase_opt(sc_27, V_grid, n_theta0=144, hb_lut=lut, V_margin=0.05)[0], "Common-Phase (ACS=27)")
    r_lacs_27 = evaluate_exact_hb(sc_27, solve_linear_acs_safe(sc_27, lut, V_margin=0.05), "Linear-ACS-Safe (ACS=27)")
    r_vol_27 = evaluate_exact_hb(sc_27, solve_volterra_safe(sc_27, lut, mode="sindr", V_margin=0.05), "Volterra-ACS-Safe (ACS=27)")
    r_hb_27 = evaluate_exact_hb(sc_27, solve_hb_lut_nonlinear_opt(sc_27, lut, mode="sindr", V_margin=0.05), "HB-LUT (ACS=27)")

    print(
        f"  Hero SMV1231 (df=25M): AmpSafe={r_amp_safe.sindr_db:.2f} | LinACS(45)={r_lin_acs.sindr_db:.2f} | "
        f"VolACS(45)={r_vol_safe.sindr_db:.2f} | HBLUT(45)={r_hb.sindr_db:.2f} | "
        f"[ACS=33] Vol={r_vol_33.sindr_db:.2f} vs HB={r_hb_33.sindr_db:.2f} | "
        f"[ACS=27] Vol={r_vol_27.sindr_db:.2f} vs HB={r_hb_27.sindr_db:.2f} dB"
    )

    # Secondary Modeled-2.4G Hero Reference
    cm = PRESETS["abeywickrama_2p4g"]
    Vgm = make_v_grid(cm)
    scm = make_blocker_coexistence_scenario(cm, Nx=16, Ny=16, d_des=110.0, eirp_des_dbm=36.0, d_blk=1.1, eirp_blk_total_dbm=36.0, d_ue=55.0, df_hz=25e6, f1_hz=2.425e9, acs_db=45.0)
    lutm = build_hb_lut(cm, float(np.min(np.abs(scm.A_nl))), float(np.max(np.abs(scm.A_nl))), n_A=10, V_grid=Vgm, df_hz=25e6, f1_hz=2.425e9)
    rm_as = evaluate_exact_hb(scm, solve_amplitude_aware_safe(scm, lutm, V_margin=0.05), "Modeled-AmpSafe")
    rm_t0 = evaluate_exact_hb(scm, solve_common_phase_opt(scm, Vgm, n_theta0=144, hb_lut=lutm, V_margin=0.05)[0], "Modeled-t0*")
    rm_hb = evaluate_exact_hb(scm, solve_hb_lut_nonlinear_opt(scm, lutm, mode="sindr", V_margin=0.05), "Modeled-HBLUT")

    # 3b. 100-seed Randomized Monte Carlo on SMV1231-2.4G (Parallel ProcessPoolExecutor)
    lut_global = build_hb_lut(
        cell, 0.12, 2.2, n_A=20, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9
    )
    rng = np.random.default_rng(20261126)
    n_seeds = 100
    tasks = [
        (
            i,
            float(rng.uniform(-45.0, -10.0)),
            float(rng.uniform(-40.0, 40.0)),
            float(rng.uniform(10.0, 45.0)),
            float(rng.uniform(-40.0, 40.0)),
            float(rng.uniform(-35.0, 35.0)),
            float(rng.uniform(-40.0, 40.0)),
            float(rng.uniform(0.75, 1.8)),
            float(rng.uniform(0.0, 2.0 * np.pi)),
        )
        for i in range(n_seeds)
    ]
    n_workers = min(8, os.cpu_count() or 4)
    ctx_mc = {"cell": cell, "V_grid": V_grid, "lut": lut_global, "acs_db": 45.0}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(ctx_mc,)) as pool:
        seed_out = list(pool.map(_mc_seed_worker, tasks))
    seed_out.sort(key=lambda x: x["seed_idx"])

    mc_keys = [
        "linear_rand_t0", "linear_safe", "amp_safe", "bias_backoff_4v",
        "common_phase_opt", "linear_acs_safe", "volterra_safe", "hb_lut_sindr",
    ]
    mc_sindr = {k: np.array([row["evals"][k]["sindr_db"] for row in seed_out]) for k in mc_keys}
    mc_imd = {k: np.array([row["evals"][k]["p_imd_dbm"] for row in seed_out]) for k in mc_keys}
    mc_minv = {k: np.array([row["evals"][k]["min_vc_total"] for row in seed_out]) for k in mc_keys}
    mc_minsamp = {k: np.array([row["evals"][k]["min_vc_sampled"] for row in seed_out]) for k in mc_keys}
    mc_amp_snr = np.array([row["evals"]["amp_safe"]["snr_lin_db"] for row in seed_out])
    mc_max_pass = max(row["evals"][k]["max_passivity_ratio"] for row in seed_out for k in mc_keys)

    def _sindr_for_acs(k_name: str, acs: float) -> np.ndarray:
        vals = []
        p_acs_factor = 0.0 if not np.isfinite(acs) else 10.0 ** (-acs / 10.0)
        for row in seed_out:
            e = row["evals"][k_name]
            denom = e["p_noise_w"] + e["p_imd_w"] + e["p_img_w"] + e["p_blk_lin_w"] * p_acs_factor
            vals.append(10.0 * np.log10(max(e["p_sig_w"], 1e-30) / denom))
        return np.array(vals)

    # Matched paired bootstrap CIs on paired gains & method percentiles
    mc_summary: dict = {
        "n_seeds": n_seeds,
        "primary_preset": "smv1231_2p4g",
        "df_hz": 25.0e6,
        "f1_hz": 2.425e9,
        "acs_db": 45.0,
        "amp_safe_snr_median_db": round(float(np.median(mc_amp_snr)), 2),
        "max_passivity_ratio": round(float(mc_max_pass), 6),
        "paired_gains_db": {
            "hb_lut_minus_amp_safe_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["hb_lut_sindr"], mc_sindr["amp_safe"]),
            "hb_lut_minus_amp_safe_p10": paired_bootstrap_ci(lambda a, b: np.percentile(a - b, 10), mc_sindr["hb_lut_sindr"], mc_sindr["amp_safe"]),
            "hb_lut_minus_linear_safe_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["hb_lut_sindr"], mc_sindr["linear_safe"]),
            "hb_lut_minus_linear_acs_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["hb_lut_sindr"], mc_sindr["linear_acs_safe"]),
            "hb_lut_minus_volterra_safe_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["hb_lut_sindr"], mc_sindr["volterra_safe"]),
            "volterra_safe_minus_linear_acs_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["volterra_safe"], mc_sindr["linear_acs_safe"]),
            "hb_lut_minus_backoff_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["hb_lut_sindr"], mc_sindr["bias_backoff_4v"]),
            "hb_lut_minus_linear_rand_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["hb_lut_sindr"], mc_sindr["linear_rand_t0"]),
            "theta0_minus_linear_safe_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["common_phase_opt"], mc_sindr["linear_safe"]),
            "theta0_minus_amp_safe_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["common_phase_opt"], mc_sindr["amp_safe"]),
            "theta0_minus_linear_rand_median": paired_bootstrap_ci(lambda a, b: np.median(a - b), mc_sindr["common_phase_opt"], mc_sindr["linear_rand_t0"]),
            "hb_lut_p10_minus_amp_safe_p10": paired_bootstrap_ci(lambda a, b: np.percentile(a, 10) - np.percentile(b, 10), mc_sindr["hb_lut_sindr"], mc_sindr["amp_safe"]),
            "hb_lut_p10_minus_linear_safe_p10": paired_bootstrap_ci(lambda a, b: np.percentile(a, 10) - np.percentile(b, 10), mc_sindr["hb_lut_sindr"], mc_sindr["linear_safe"]),
        },
        "acs_sensitivity_medians": {
            f"acs_{'inf' if not np.isfinite(a) else int(a)}": {
                k: round(float(np.median(_sindr_for_acs(k, a))), 2)
                for k in (
                    "linear_safe", "amp_safe", "bias_backoff_4v", "common_phase_opt",
                    "linear_acs_safe", "volterra_safe", "hb_lut_sindr",
                )
            }
            for a in (27.0, 33.0, 40.0, 45.0, np.inf)
        },
        "runtime_and_termination_stats": {
            "init_ms_median": round(float(np.median([r["hb_stats"]["init_ms"] for r in seed_out])), 2),
            "coord_ms_median": round(float(np.median([r["hb_stats"]["coord_ms"] for r in seed_out])), 2),
            "alg2_proj_ms_median": round(float(np.median([r["hb_stats"]["alg2_proj_ms"] for r in seed_out])), 2),
            "total_ms_median": round(float(np.median([r["hb_stats"]["total_ms"] for r in seed_out])), 2),
            "total_ms_p90": round(float(np.percentile([r["hb_stats"]["total_ms"] for r in seed_out], 90)), 2),
            "passes_used_median": float(np.median([r["hb_stats"]["passes_used"] for r in seed_out])),
            "hit_pmax_fraction": round(float(np.mean([1.0 if r["hb_stats"]["hit_pmax"] else 0.0 for r in seed_out])), 4),
        },
    }
    print(f"  [100-Seed MC, SMV1231-2.4G, df=25MHz, ACS=45dB] AmpSafe SNR med={mc_summary['amp_safe_snr_median_db']:.1f} dB:")
    for k in mc_keys:
        arr_s = mc_sindr[k]
        arr_i = mc_imd[k]
        curves[f"exp3_mc_sindr_{k}"] = arr_s
        curves[f"exp3_mc_imd_{k}"] = arr_i
        mc_summary[k] = {
            "sindr_p10": paired_bootstrap_ci(lambda x: np.percentile(x, 10), arr_s),
            "sindr_median": paired_bootstrap_ci(np.median, arr_s),
            "sindr_mean": paired_bootstrap_ci(np.mean, arr_s),
            "sindr_p90_db": round(float(np.percentile(arr_s, 90)), 2),
            "imd_median_dbm": round(float(np.median(arr_i)), 2),
            "min_vc_worst_cert_v": round(float(np.min(mc_minv[k])), 4),
            "min_vc_worst_sampled_v": round(float(np.min(mc_minsamp[k])), 4),
        }
        print(
            f"    {k:18s}: p10={mc_summary[k]['sindr_p10']['point']:5.2f}, med={mc_summary[k]['sindr_median']['point']:5.2f}, "
            f"mean={mc_summary[k]['sindr_mean']['point']:5.2f} dB | IMD3 med={mc_summary[k]['imd_median_dbm']:+6.1f} dBm | minV={mc_summary[k]['min_vc_worst_cert_v']:+.3f}V"
        )

    # 3c. Blocker Power Sweep across 3 Presets at df = 25 MHz, ACS = 45 dB (parallel across presets)
    blk_eirps = [24.0, 28.0, 32.0, 36.0, 40.0]
    varactor_sweep = {}
    presets_3c = ("smv1231_2p4g", "abeywickrama_2p4g", "smv2019_3p5g")
    with ProcessPoolExecutor(max_workers=3, initializer=_worker_init) as pool3c:
        for pkey, rows in pool3c.map(_exp3c_preset_worker, [(pk, blk_eirps) for pk in presets_3c]):
            varactor_sweep[pkey] = rows
            curves[f"exp3_vsweep_{pkey}_eirp"] = np.array(blk_eirps)
            curves[f"exp3_vsweep_{pkey}_lin_wor"] = np.array([r["lin_safe_worst_sindr_db"] for r in rows])
            curves[f"exp3_vsweep_{pkey}_amp_safe"] = np.array([r["amp_safe_sindr_db"] for r in rows])
            curves[f"exp3_vsweep_{pkey}_t0"] = np.array([r["theta0_sindr_db"] for r in rows])
            curves[f"exp3_vsweep_{pkey}_lin_acs"] = np.array([r["lin_acs_safe_sindr_db"] for r in rows])
            curves[f"exp3_vsweep_{pkey}_vol"] = np.array([r["volterra_safe_sindr_db"] for r in rows])
            curves[f"exp3_vsweep_{pkey}_hb"] = np.array([r["hb_lut_sindr_db"] for r in rows])

    return {
        "hero": {
            "linear_worst_t0": summarize_eval(r_worst),
            "linear_median_t0": summarize_eval(r_med),
            "linear_safe_worst": summarize_eval(r_lin_safe),
            "amp_safe": summarize_eval(r_amp_safe),
            "bias_backoff_4v": summarize_eval(r_bk4),
            "common_phase_opt": summarize_eval(r_t0_opt),
            "linear_acs_safe": summarize_eval(r_lin_acs),
            "volterra_safe": summarize_eval(r_vol_safe),
            "hb_lut_sindr": summarize_eval(r_hb),
            "hb_lut_deep_null": summarize_eval(r_hb_deep),
            "theta0_sweep_imd_range_db": round(float(t0_imd.max() - t0_imd.min()), 2),
            "theta0_sweep_sig_range_db": round(float(t0_sig.max() - t0_sig.min()), 2),
            "acs33_parametric_comparison": {
                "amp_safe": summarize_eval(r_as_33),
                "common_phase_opt": summarize_eval(r_t0_33),
                "linear_acs_safe": summarize_eval(r_lacs_33),
                "volterra_safe": summarize_eval(r_vol_33),
                "hb_lut_acs33": summarize_eval(r_hb_33),
            },
            "acs27_20mhz_sensitivity": {
                "amp_safe": summarize_eval(r_as_27),
                "common_phase_opt": summarize_eval(r_t0_27),
                "linear_acs_safe": summarize_eval(r_lacs_27),
                "volterra_safe": summarize_eval(r_vol_27),
                "hb_lut_acs27": summarize_eval(r_hb_27),
            },
            "modeled_2p4g_hero": {
                "amp_safe": summarize_eval(rm_as),
                "common_phase_opt": summarize_eval(rm_t0),
                "hb_lut_sindr": summarize_eval(rm_hb),
            },
        },
        "monte_carlo_100seeds": mc_summary,
        "multi_varactor_blocker_sweep": varactor_sweep,
    }


# ---------------------------------------------------------------------------
# Exp 4: Regime III Victim Spatial Nulling + M5 Tolerance MC + Minor #13 Ablation
# ---------------------------------------------------------------------------
def run_exp4_victim_pattern(curves: dict) -> dict:
    print("\n[Exp 4] Regime III: Victim Spatial Nulling on SMV1231-2.4G (M5 Tolerance MC & Minor #13 Phase Ablation)...")
    cell = PRESETS["smv1231_2p4g"]
    V_grid = make_v_grid(cell)
    sc = make_victim_nulling_scenario(
        cell, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0, d_ue=30.0, ue_theta_deg=25.0, ue_phi_deg=0.0,
        d_vic=20.0, vic_theta_deg=-20.0, vic_phi_deg=0.0,
    )
    lut = build_hb_lut(
        cell, float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl))), n_A=10, V_grid=V_grid
    )

    t0_12 = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    lin_12 = [evaluate_exact_hb(sc, solve_linear_phase(sc, V_grid, theta0=float(t)), f"lin_{i}") for i, t in enumerate(t0_12)]
    r_lin = lin_12[0]
    r_lin_med = sorted(lin_12, key=lambda x: x.p_imd_dbm)[len(lin_12) // 2]

    v_lin_safe = solve_linear_phase_safe(sc, lut, theta0=0.0, V_margin=0.05)
    v_amp_safe = solve_amplitude_aware_safe(sc, lut, V_margin=0.05)
    v_vol_safe = solve_volterra_safe(sc, lut, mode="constrained_null", max_linear_loss_db=0.25, V_margin=0.05)
    v_hb = solve_hb_lut_nonlinear_opt(sc, lut, mode="constrained_null", max_linear_loss_db=0.25, V_margin=0.05)

    r_lin_safe = evaluate_exact_hb(sc, v_lin_safe, "Linear-Safe")
    r_amp_safe = evaluate_exact_hb(sc, v_amp_safe, "Amp-Aware-Safe")
    r_vol_safe = evaluate_exact_hb(sc, v_vol_safe, "Volterra-Safe Null")
    r_hb = evaluate_exact_hb(sc, v_hb, "HB-LUT Null (order 9)")

    conv_table = []
    for nh, gn in [(9, 25), (11, 29), (13, 33), (15, 37)]:
        rc = evaluate_exact_hb(sc, v_hb, f"HB-LUT Null (order {nh})", n_harm=nh, grid_n=gn)
        conv_table.append({
            "n_harm": nh,
            "grid_n": gn,
            "p_imd_dbm": round(rc.p_imd_dbm, 4),
            "p_sig_dbm": round(rc.p_sig_dbm, 4),
            "min_vc_total": round(rc.min_vc_total, 5),
        })
    r_hb_conv = [c_row for c_row in conv_table if c_row["n_harm"] == 13][0]

    # M5: Element component-tolerance MC (sigma_C = 2%, 5%, 10% with sigma_R = 5%, 30 draws each)
    n_workers = min(8, os.cpu_count() or 4)
    ctx_tol = {"sc": sc, "v_hb": v_hb}
    tol_results = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(ctx_tol,)) as pool:
        for idx_s, sig_c in enumerate((0.02, 0.05, 0.10)):
            draws = list(pool.map(_tol_draw_worker, [(sig_c, 0.05, 9000 + idx_s * 100 + j) for j in range(30)]))
            arr = np.array(draws)
            key_s = f"sigmaC_{int(round(sig_c * 100))}pct"
            tol_results[key_s] = {
                "sigma_c": sig_c,
                "sigma_r": 0.05,
                "n_draws": 30,
                "median_imd_dbm": round(float(np.median(arr)), 2),
                "p90_imd_dbm": round(float(np.percentile(arr, 90)), 2),
                "worst_imd_dbm": round(float(np.max(arr)), 2),
                "median_suppression_vs_ampsafe_db": round(float(r_amp_safe.p_imd_dbm - np.median(arr)), 2),
            }
            print(f"  [M5 Tolerance sigmaC={int(sig_c*100):2d}%] Victim IMD3 med={tol_results[key_s]['median_imd_dbm']:+.2f} dBm (supp vs AmpSafe {tol_results[key_s]['median_suppression_vs_ampsafe_db']:+.1f} dB)")
    curves["exp4_tol_5pct_med_dbm"] = np.array([tol_results["sigmaC_5pct"]["median_imd_dbm"]])

    # M5: Victim angle & distance error sensitivity + full radiation pattern
    def reflected_vectors_hb(v_vec):
        vref_lin = np.zeros(sc.n_elem, dtype=complex)
        vref_imd = np.zeros(sc.n_elem, dtype=complex)
        ph_imd = sc.imd_drive_phase_factor
        for n in range(sc.n_elem):
            hb = solve_hb_two_tone(cell, float(v_vec[n]), abs(sc.A_nl[n]), df_hz=sc.df_hz, n_harm=9, grid_n=25)
            vref_lin[n] = hb.Gamma * sc.A_nl[n]
            vref_imd[n] = hb.vref_imd * ph_imd[n]
        return vref_lin, vref_imd

    lin_f1, lin_imd = reflected_vectors_hb(v_lin_safe)
    hb_f1, hb_imd = reflected_vectors_hb(v_hb)

    thetas = np.linspace(-65.0, 65.0, 261)
    pat_lin_f1, pat_lin_imd, pat_hb_f1, pat_hb_imd = [], [], [], []
    for th in thetas:
        rx_p = spherical_to_cartesian(20.0, float(th), 0.0)
        h_f1 = outgoing_rx_factor(sc.pos, rx_p, cell, freq_hz=sc.freq_des_hz)
        h_im = outgoing_rx_factor(sc.pos, rx_p, cell, freq_hz=sc.freq_imd_hz)
        pat_lin_f1.append(10.0 * np.log10(max(abs(np.sum(h_f1 * lin_f1)) ** 2, 1e-30) * 1e3))
        pat_lin_imd.append(10.0 * np.log10(max(abs(np.sum(h_im * lin_imd)) ** 2, 1e-30) * 1e3))
        pat_hb_f1.append(10.0 * np.log10(max(abs(np.sum(h_f1 * hb_f1)) ** 2, 1e-30) * 1e3))
        pat_hb_imd.append(10.0 * np.log10(max(abs(np.sum(h_im * hb_imd)) ** 2, 1e-30) * 1e3))

    curves["exp4_thetas"] = thetas
    curves["exp4_lin_f1_dbm"] = np.array(pat_lin_f1)
    curves["exp4_lin_imd_dbm"] = np.array(pat_lin_imd)
    curves["exp4_hb_f1_dbm"] = np.array(pat_hb_f1)
    curves["exp4_hb_imd_dbm"] = np.array(pat_hb_imd)

    vic_angle_mismatch = []
    for dth in (0.0, 0.25, 0.5, 1.0, 2.0, 3.0):
        rx_p = spherical_to_cartesian(20.0, -20.0 + dth, 0.0)
        h_im = outgoing_rx_factor(sc.pos, rx_p, cell, freq_hz=sc.freq_imd_hz)
        p_i = 10.0 * np.log10(max(abs(np.sum(h_im * hb_imd)) ** 2, 1e-30) * 1e3)
        vic_angle_mismatch.append({"dtheta_deg": dth, "hb_imd_dbm": round(float(p_i), 2)})

    vic_dist_mismatch = []
    for dd in (0.0, -2.0, -1.0, 1.0, 2.0, 4.0):
        rx_p = spherical_to_cartesian(20.0 + dd, -20.0, 0.0)
        h_im = outgoing_rx_factor(sc.pos, rx_p, cell, freq_hz=sc.freq_imd_hz)
        p_i = 10.0 * np.log10(max(abs(np.sum(h_im * hb_imd)) ** 2, 1e-30) * 1e3)
        vic_dist_mismatch.append({"ddist_m": dd, "hb_imd_dbm": round(float(p_i), 2)})

    # Minor #13: Quantify single-carrier-phase surrogate ablation
    h_vic_carrier = outgoing_rx_factor(sc.pos, spherical_to_cartesian(20.0, -20.0, 0.0), cell, freq_hz=sc.freq_des_hz)
    sc_no_freq_phase = replace(sc, A_nl2=sc.A_nl, h_vic=h_vic_carrier)
    v_hb_carrier_phase = solve_hb_lut_nonlinear_opt(sc_no_freq_phase, lut, mode="constrained_null", max_linear_loss_db=0.25, V_margin=0.05)
    r_hb_carrier_phase = evaluate_exact_hb(sc, v_hb_carrier_phase, "Carrier-Phase-Ablation")

    # Secondary Modeled-2.4G victim nulling summary
    cm = PRESETS["abeywickrama_2p4g"]
    Vgm = make_v_grid(cm)
    scm = make_victim_nulling_scenario(cm, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0, d_ue=30.0, ue_theta_deg=25.0, ue_phi_deg=0.0, d_vic=20.0, vic_theta_deg=-20.0, vic_phi_deg=0.0)
    lutm = build_hb_lut(cm, float(np.min(np.abs(scm.A_nl))), float(np.max(np.abs(scm.A_nl))), n_A=10, V_grid=Vgm)
    rm_as = evaluate_exact_hb(scm, solve_amplitude_aware_safe(scm, lutm, V_margin=0.05), "Mod-AmpSafe")
    rm_hb = evaluate_exact_hb(scm, solve_hb_lut_nonlinear_opt(scm, lutm, mode="constrained_null", max_linear_loss_db=0.25, V_margin=0.05), "Mod-HBLUT")

    print(
        f"  [SMV1231 Victim @ -20deg] AmpSafe={r_amp_safe.p_imd_dbm:+.2f}dBm | HB-LUT(ord13)={r_hb_conv['p_imd_dbm']:+.2f}dBm "
        f"| CarrierPhaseAblation={r_hb_carrier_phase.p_imd_dbm:+.2f}dBm (+{r_hb_carrier_phase.p_imd_dbm - r_hb.p_imd_dbm:.1f} dB degradation!)"
    )
    return {
        "primary_preset": "smv1231_2p4g",
        "linear": summarize_eval(r_lin),
        "linear_12t0_median": summarize_eval(r_lin_med),
        "linear_safe": summarize_eval(r_lin_safe),
        "amp_safe": summarize_eval(r_amp_safe),
        "volterra_safe_null": summarize_eval(r_vol_safe),
        "hb_lut_null": summarize_eval(r_hb),
        "hb_lut_null_order_convergence": conv_table,
        "victim_suppression_vs_ampsafe_ord13_db": round(r_amp_safe.p_imd_dbm - r_hb_conv["p_imd_dbm"], 2),
        "victim_suppression_vs_linsafe_ord13_db": round(r_lin_safe.p_imd_dbm - r_hb_conv["p_imd_dbm"], 2),
        "component_tolerance_mc": tol_results,
        "victim_angle_mismatch": vic_angle_mismatch,
        "victim_distance_mismatch": vic_dist_mismatch,
        "single_carrier_phase_ablation": {
            **summarize_eval(r_hb_carrier_phase),
            "degradation_vs_freq_aware_db": round(r_hb_carrier_phase.p_imd_dbm - r_hb.p_imd_dbm, 2),
        },
        "modeled_2p4g_reference": {
            "amp_safe": summarize_eval(rm_as),
            "hb_lut_null": summarize_eval(rm_hb),
        },
    }


# ---------------------------------------------------------------------------
# Exp 5: Full-Passband 64-QAM OFDM (PAPR CCDF, 5A Self, 5B Adj Blocker, 5C 32-sc)
# ---------------------------------------------------------------------------
def _papr_ccdf_diagnostic(n_sc_list=(8, 32), n_syms: int = 10000, seed: int = 5555) -> dict:
    rng = np.random.default_rng(seed)
    qam_levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=float)
    qam_norm = np.sqrt(np.mean(qam_levels ** 2) * 2.0)
    out = {}
    for n_sc in n_sc_list:
        n_over = max(256, 16 * n_sc)
        papr_db = np.empty(n_syms, dtype=float)
        half = n_sc // 2
        offs = np.concatenate([np.arange(-half, 0), np.arange(1, half + 1)])
        bins = offs % n_over
        for s in range(n_syms):
            sym = (rng.choice(qam_levels, size=n_sc) + 1j * rng.choice(qam_levels, size=n_sc)) / qam_norm
            spec = np.zeros(n_over, dtype=complex)
            spec[bins] = sym
            xt = np.fft.ifft(spec) * n_over
            p_inst = np.abs(xt) ** 2
            papr_db[s] = 10.0 * np.log10(float(np.max(p_inst) / np.mean(p_inst)))
        out[f"n_sc_{n_sc}"] = {
            "n_symbols": n_syms,
            "p90_db": round(float(np.percentile(papr_db, 90)), 2),
            "p99_db": round(float(np.percentile(papr_db, 99)), 2),
            "p99_9_db": round(float(np.percentile(papr_db, 99.9)), 2),
            "prob_exceed_6p02db": round(float(np.mean(papr_db > 6.0206)), 5),
            "prob_exceed_8p0db": round(float(np.mean(papr_db > 8.0)), 5),
            "prob_exceed_10p0db": round(float(np.mean(papr_db > 10.0)), 5),
        }
    return out


def _cfr_clip_symbol(
    sym: np.ndarray,
    sc_offsets: np.ndarray,
    papr_lin_cap: float = 4.0,
    n_over: int = 4096,
    max_iter: int = 100,
) -> tuple[np.ndarray, float]:
    """Iterative clipping-and-filtering (ICF) converging peak <= papr_lin_cap, verified at 65,536 pts."""
    bins = sc_offsets % n_over
    cur = np.asarray(sym, dtype=complex).copy()
    target_clip = papr_lin_cap * 0.985  # headroom for out-of-band filter regrowth
    for _ in range(max_iter):
        spec = np.zeros(n_over, dtype=complex)
        spec[bins] = cur
        xt = np.fft.ifft(spec) * n_over
        mag2 = np.abs(xt) ** 2
        p_mean = float(np.mean(mag2))
        if float(np.max(mag2)) <= papr_lin_cap * 0.998 * p_mean:
            break
        cap = np.sqrt(target_clip * p_mean)
        mag = np.sqrt(mag2)
        scale = np.minimum(1.0, cap / np.maximum(mag, 1e-30))
        spec_c = np.fft.fft(xt * scale) / n_over
        cur = spec_c[bins]
    n_ver = 65536
    spec_v = np.zeros(n_ver, dtype=complex)
    spec_v[sc_offsets % n_ver] = cur
    xv = np.fft.ifft(spec_v) * n_ver
    mag2_v = np.abs(xv) ** 2
    papr_65k_db = float(10.0 * np.log10(np.max(mag2_v) / max(float(np.mean(mag2_v)), 1e-30)))
    return cur, papr_65k_db


def _run_self_ofdm_case(
    cell: VaractorCellSpec,
    sc_ofdm,
    v_vecs: list[tuple[str, np.ndarray, float]],
    sc_offsets: np.ndarray,
    df_sc: float,
    n_fft: int,
    mixing_halfwidth: int | None,
    pilot_syms: list[np.ndarray],
    eval_syms: list[np.ndarray],
    cfr_clip_cap: float | None = None,
    n_harm_band: int = 3,
) -> dict:
    bs_pos = np.array(sc_ofdm.meta["bs_pos"])
    ue_pos = np.array(sc_ofdm.meta["ue_pos"])
    amp_scale = np.sqrt(2.0 / len(sc_offsets))
    inc_phase_mat = np.array([
        (lambda v: v / np.abs(v))(incident_wave_phasor(sc_ofdm.pos, bs_pos, 0.0, cell, freq_hz=cell.freq_hz + int(k) * df_sc))
        for k in sc_offsets
    ])  # shape (n_sc, n_elem)

    tx_pil_orig = np.array(pilot_syms)
    tx_ev_orig = np.array(eval_syms)
    cfr_meta: dict | None = None
    if cfr_clip_cap is None:
        p_syms_use = pilot_syms
        e_syms_use = eval_syms
    else:
        p_clip = [_cfr_clip_symbol(s, sc_offsets, papr_lin_cap=cfr_clip_cap) for s in pilot_syms]
        e_clip = [_cfr_clip_symbol(s, sc_offsets, papr_lin_cap=cfr_clip_cap) for s in eval_syms]
        p_syms_use = [x[0] for x in p_clip]
        e_syms_use = [x[0] for x in e_clip]
        papr_65k_all = [x[1] for x in p_clip] + [x[1] for x in e_clip]
        target_db = float(10.0 * np.log10(cfr_clip_cap))
        tx_ev_tx_arr = np.array(e_syms_use)
        cfr_meta = {
            "cfr_method": "iterative_clipping_filtering",
            "cfr_target_papr_db": round(target_db, 4),
            "cfr_n_over": 4096,
            "cfr_n_verify": 65536,
            "cfr_max_papr_65k_db": round(float(max(papr_65k_all)), 4),
            "cfr_n_exceed_target": int(sum(1 for p in papr_65k_all if p > target_db)),
            "cfr_tx_rms_delta_db": round(
                float(10.0 * np.log10(np.mean(np.abs(tx_ev_tx_arr) ** 2) / np.mean(np.abs(tx_ev_orig) ** 2))), 4
            ),
            "cfr_intrinsic_evm_pct": round(
                100.0 * float(np.sqrt(np.sum(np.abs(tx_ev_tx_arr - tx_ev_orig) ** 2) / np.sum(np.abs(tx_ev_orig) ** 2))),
                4,
            ),
        }

    adj_lo = int(np.max(np.abs(sc_offsets))) + 1
    adj_hi = 3 * int(np.max(np.abs(sc_offsets)))

    # Probe grid offsets, fail-closed coverage check (P3), and precompute outgoing h_band once
    probe_res = solve_hb_ofdm_symbol(
        cell, float(v_vecs[0][1][1][0]), sc_offsets, p_syms_use[0] * (amp_scale * abs(sc_ofdm.A_nl[0])),
        df_sc=df_sc, n_fft=n_fft, n_harm_band=n_harm_band, mixing_halfwidth=mixing_halfwidth,
    )
    offs_ref = probe_res["offsets"]
    if int(np.min(offs_ref)) > -adj_hi or int(np.max(offs_ref)) < adj_hi:
        raise ValueError(
            f"Retained fundamental spectrum [{int(offs_ref[0])}, {int(offs_ref[-1])}] "
            f"does not cover declared adjacent band +-{adj_hi}"
        )
    h_band = np.array([
        outgoing_rx_factor(sc_ofdm.pos, ue_pos, cell, freq_hz=cell.freq_hz + int(k) * df_sc)
        for k in offs_ref
    ])
    in_idx = np.array([int(np.where(offs_ref == k)[0][0]) for k in sc_offsets])
    adj_mask = (np.abs(offs_ref) >= adj_lo) & (np.abs(offs_ref) <= adj_hi)

    n_workers = min(8, os.cpu_count() or 4)
    ctx_ofdm = {
        "cell": cell,
        "sc_offsets": sc_offsets,
        "df_sc": df_sc,
        "n_fft": n_fft,
        "mixing_halfwidth": mixing_halfwidth,
        "n_harm_band": n_harm_band,
        "amp_scale": amp_scale,
        "inc_phase_mat": inc_phase_mat,
        "A_nl_abs": np.abs(sc_ofdm.A_nl),
        "h_band": h_band,
        "in_idx": in_idx,
        "adj_mask": adj_mask,
    }
    m_c = int(round(cell.freq_hz / df_sc))
    max_off = int(np.max(np.abs(sc_offsets)))
    n_wide = 1 << int(np.ceil(np.log2(max(16384, 2 * 6 * (m_c + max_off) + 256))))
    hw_wide = max(32, adj_hi + 4, 0 if mixing_halfwidth is None else mixing_halfwidth)

    results = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(ctx_ofdm,)) as pool:
        def run_batch(v_vec, inc_scale, syms):
            chunk_sz = max(1, (len(syms) + n_workers - 1) // n_workers)
            chunks = [(v_vec, inc_scale, syms[i:i + chunk_sz], i) for i in range(0, len(syms), chunk_sz)]
            rows = []
            for part in pool.map(_ofdm_self_batch_worker, chunks):
                rows.extend(part)
            rows.sort(key=lambda r: r["sym_idx"])
            rx_arr = np.array([r["rx_in"] for r in rows])
            adj_arr = np.array([r["adj_w"] for r in rows])
            psd_mean = np.mean([r["psd_w"] for r in rows], axis=0)
            return rx_arr, adj_arr, psd_mean, rows

        for key_out, (label, v_vec, inc_scale) in v_vecs:
            tx_pil_tx = np.array(p_syms_use)
            rx_pil, _, _, rows_p = run_batch(v_vec, inc_scale, p_syms_use)

            tx_ev_tx = np.array(e_syms_use)
            rx_ev, adj_ev, psd_ev, rows_e = run_batch(v_vec, inc_scale, e_syms_use)

            # End-to-end equalizer & EVM relative to original unclipped 64-QAM symbols (P2)
            h_eq_e2e = np.sum(np.conj(tx_pil_orig) * rx_pil, axis=0) / np.sum(np.abs(tx_pil_orig) ** 2, axis=0)
            rx_eq_e2e = rx_ev / h_eq_e2e[None, :]
            err_e2e_sym = np.mean(np.abs(rx_eq_e2e - tx_ev_orig) ** 2, axis=1)
            ref_e2e_sym = np.mean(np.abs(tx_ev_orig) ** 2, axis=1)
            evm_symavg_ci = paired_bootstrap_ci(lambda e, r: 100.0 * float(np.sqrt(np.mean(e / r))), err_e2e_sym, ref_e2e_sym)
            evm_pooled_ci = paired_bootstrap_ci(lambda e, r: 100.0 * float(np.sqrt(np.sum(e) / np.sum(r))), err_e2e_sym, ref_e2e_sym)

            # Residual nonlinear-circuit EVM relative to transmitted (possibly clipped) tones
            if cfr_clip_cap is not None:
                h_eq_res = np.sum(np.conj(tx_pil_tx) * rx_pil, axis=0) / np.sum(np.abs(tx_pil_tx) ** 2, axis=0)
                rx_eq_res = rx_ev / h_eq_res[None, :]
                err_res_sym = np.mean(np.abs(rx_eq_res - tx_ev_tx) ** 2, axis=1)
                ref_res_sym = np.mean(np.abs(tx_ev_tx) ** 2, axis=1)
                res_evm_symavg_ci = paired_bootstrap_ci(lambda e, r: 100.0 * float(np.sqrt(np.mean(e / r))), err_res_sym, ref_res_sym)
                res_evm_pooled_ci = paired_bootstrap_ci(lambda e, r: 100.0 * float(np.sqrt(np.sum(e) / np.sum(r))), err_res_sym, ref_res_sym)

            all_rows = rows_p + rows_e
            min_v_cert = min(r["min_v_cert"] for r in all_rows)
            min_v_samp = min(r["min_v_samp"] for r in all_rows)
            max_pass = max(r["max_pass"] for r in all_rows)
            n_samp_neg = sum(r["n_samp_neg"] for r in rows_e)
            n_cert_neg = sum(r["n_cert_neg"] for r in rows_e)
            worst_row = min(all_rows, key=lambda r: r["min_v_cert"])
            worst_case = worst_row["worst_case"]

            inband_sym = np.sum(np.abs(rx_ev) ** 2, axis=1)
            aclr_ci = paired_bootstrap_ci(lambda a, ib: 10.0 * float(np.log10(np.mean(a) / np.mean(ib))), adj_ev, inband_sym)
            p_rx_dbm = 10.0 * np.log10(max(float(np.mean(inband_sym)), 1e-30) * 1e3)

            wv_wide = solve_hb_ofdm_symbol(
                cell, worst_case[0], sc_offsets, worst_case[1], df_sc=df_sc,
                n_fft=n_wide, n_harm_band=5, mixing_halfwidth=hw_wide,
            )
            extra_cfr_str = (
                f" (resEVM={res_evm_pooled_ci['point']:.2f}%, maxPAPR={cfr_meta['cfr_max_papr_65k_db']:.2f}dB)"
                if cfr_clip_cap is not None
                else ""
            )
            print(
                f"    {label:28s}: RX={p_rx_dbm:+6.2f} dBm | E2E_EVM={evm_pooled_ci['point']:5.2f}% [{evm_pooled_ci['ci95_lo']:.2f},{evm_pooled_ci['ci95_hi']:.2f}]{extra_cfr_str} "
                f"| ACLR={aclr_ci['point']:+6.2f} dB | minV(s/c)={min_v_samp:+.4f}/{min_v_cert:+.4f}V (wide5={wv_wide['min_vc_sampled']:+.4f}/{wv_wide['min_vc_total']:+.4f}V)"
            )
            row_dict = {
                "label": label,
                "p_rx_dbm": round(float(p_rx_dbm), 2),
                "evm_symavg_pct": evm_symavg_ci,
                "evm_pooled_pct": evm_pooled_ci,
                "evm_db": round(float(20.0 * np.log10(max(evm_pooled_ci["point"] / 100.0, 1e-12))), 2),
                "aclr_db": aclr_ci,
                "min_vc_sampled": round(min_v_samp, 5),
                "min_vc_total": round(min_v_cert, 5),
                "min_vc_sampled_wide5": round(float(wv_wide["min_vc_sampled"]), 5),
                "min_vc_total_wide5": round(float(wv_wide["min_vc_total"]), 5),
                "n_heldout_elem_sym_evals": int(len(e_syms_use) * sc_ofdm.n_elem),
                "n_sampled_negative_witnesses": int(n_samp_neg),
                "n_uncertified_lower_bounds": int(n_cert_neg),
                "max_passivity_ratio": round(max_pass, 6),
                "_offsets": offs_ref,
                "_psd_w": psd_ev,
                "_rx_eq": rx_eq_e2e.ravel(),
                "_tx_ref": tx_ev_orig.ravel(),
            }
            if cfr_clip_cap is not None:
                row_dict["residual_circuit_evm_symavg_pct"] = res_evm_symavg_ci
                row_dict["residual_circuit_evm_pooled_pct"] = res_evm_pooled_ci
                row_dict["cfr_diagnostics"] = cfr_meta
            results[key_out] = row_dict
    return results


def run_exp5_ofdm_passband_validation(curves: dict) -> dict:
    print("\n[Exp 5] Independent Full-Passband 64-QAM OFDM HB Validation (N1-N4, M1-M3, M9)...")
    rng = np.random.default_rng(7777)
    sc_offsets = np.array([-4, -3, -2, -1, 1, 2, 3, 4], dtype=int)
    qam_levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=float)
    qam_norm = np.sqrt(np.mean(qam_levels ** 2) * 2.0)

    def gen_syms(n_s, n_sc=8):
        return [(rng.choice(qam_levels, size=n_sc) + 1j * rng.choice(qam_levels, size=n_sc)) / qam_norm for _ in range(n_s)]

    papr_ccdf = _papr_ccdf_diagnostic()
    print(f"  [PAPR CCDF] 8-sc p99={papr_ccdf['n_sc_8']['p99_db']}dB P(>6dB)={papr_ccdf['n_sc_8']['prob_exceed_6p02db']:.3f} | 32-sc p99={papr_ccdf['n_sc_32']['p99_db']}dB")

    pilot_syms = gen_syms(16, 8)
    eval_syms = gen_syms(32, 8)

    # --- 5A (Primary active-cancellation comparison): Modeled-2.4G at d_bs = 3.5 m ---
    print("  [5A-Modeled-2.4G Self-OFDM d_bs=3.5m, 16-Pilot + 32-HeldOut, 2.0x PAPR]:")
    c_mod = PRESETS["abeywickrama_2p4g"]
    Vg_m = make_v_grid(c_mod)
    sc_5a = make_self_imd3_scenario(c_mod, Nx=8, Ny=8, d_bs=3.5, eirp_total_dbm=43.0, d_ue=25.0)
    A_safe_5a = np.abs(sc_5a.A_nl) * 2.0
    lut_5a = build_hb_lut(
        c_mod, float(np.min(np.abs(sc_5a.A_nl))) * 0.65, float(np.max(A_safe_5a)) * 1.05, n_A=12, V_grid=Vg_m
    )
    v_lin = solve_linear_phase(sc_5a, Vg_m, theta0=0.0)
    v_ls = solve_linear_phase_safe(sc_5a, lut_5a, theta0=0.0, V_margin=0.05, A_safety_abs=A_safe_5a)
    v_as = solve_amplitude_aware_safe(sc_5a, lut_5a, V_margin=0.05, A_safety_abs=A_safe_5a)
    v_bk4 = solve_bias_backoff_heuristic(sc_5a, Vg_m, V_floor=4.0, theta0=0.0)
    v_t0, _, _ = solve_common_phase_opt(sc_5a, Vg_m, n_theta0=72, hb_lut=lut_5a, V_margin=0.05, A_safety_abs=A_safe_5a)
    v_hb = solve_hb_lut_nonlinear_opt(sc_5a, lut_5a, mode="lagrangian", lam_imd=4000.0, V_margin=0.05, A_safety_abs=A_safe_5a)

    # First evaluate Amp-Aware-Safe and HB-LUT to calibrate Equal-RX-Power scale
    res_init = _run_self_ofdm_case(
        c_mod, sc_5a,
        [("amp_safe", ("Amp-Aware-Safe", v_as, 1.0)), ("hb_lut_opt", ("HB-LUT (lam=4000)", v_hb, 1.0))],
        sc_offsets, 5.0e6, 4096, None, pilot_syms, eval_syms,
    )
    eq_scale = 10.0 ** ((res_init["hb_lut_opt"]["p_rx_dbm"] - res_init["amp_safe"]["p_rx_dbm"]) / 20.0)
    res_other = _run_self_ofdm_case(
        c_mod, sc_5a,
        [
            ("linear", ("Linear-Phase (unsafe)", v_lin, 1.0)),
            ("linear_safe", ("Linear-Safe", v_ls, 1.0)),
            ("amp_safe_equal_rx", ("Amp-Aware-Safe (Equal-RX)", v_as, eq_scale)),
            ("bias_backoff_4v", ("Bias-Backoff (V>=4V)", v_bk4, 1.0)),
            ("common_phase_opt", ("Common-Phase Opt (theta0*)", v_t0, 1.0)),
        ],
        sc_offsets, 5.0e6, 4096, None, pilot_syms, eval_syms,
    )
    res_5a_mod = {**res_init, **res_other}

    curves["exp5_offsets"] = res_5a_mod["linear"]["_offsets"]
    curves["exp5_psd_lin_dbm"] = 10.0 * np.log10(np.maximum(res_5a_mod["linear"]["_psd_w"], 1e-30) * 1e3)
    curves["exp5_psd_as_dbm"] = 10.0 * np.log10(np.maximum(res_5a_mod["amp_safe"]["_psd_w"], 1e-30) * 1e3)
    curves["exp5_psd_eqrx_dbm"] = 10.0 * np.log10(np.maximum(res_5a_mod["amp_safe_equal_rx"]["_psd_w"], 1e-30) * 1e3)
    curves["exp5_psd_hb_dbm"] = 10.0 * np.log10(np.maximum(res_5a_mod["hb_lut_opt"]["_psd_w"], 1e-30) * 1e3)
    curves["exp5_const_tx"] = res_5a_mod["linear"]["_tx_ref"]
    curves["exp5_const_lin"] = res_5a_mod["linear"]["_rx_eq"]
    curves["exp5_const_as"] = res_5a_mod["amp_safe_equal_rx"]["_rx_eq"]
    curves["exp5_const_hb"] = res_5a_mod["hb_lut_opt"]["_rx_eq"]

    print("  [5A-ICF 6.02 dB Clipped OFDM (P1 verified <=6.0206 dB @ 65k pts; P2 E2E vs Residual EVM)]:")
    res_5a_cfr = _run_self_ofdm_case(
        c_mod, sc_5a,
        [
            ("amp_safe_cfr", ("Amp-Safe (ICF 6dB)", v_as, 1.0)),
            ("amp_safe_equal_rx_cfr", ("Amp-Safe Equal-RX (ICF 6dB)", v_as, eq_scale)),
            ("hb_lut_cfr", ("HB-LUT Opt (ICF 6dB)", v_hb, 1.0)),
        ],
        sc_offsets, 5.0e6, 4096, None, pilot_syms, eval_syms, cfr_clip_cap=4.0,
    )

    # --- 5A Datasheet SMV1231-2.4G Reference (d_bs = 2.0 m) ---
    print("  [5A-SMV1231-2.4G Datasheet Self-OFDM d_bs=2.0m]:")
    c_smv = PRESETS["smv1231_2p4g"]
    Vg_s = make_v_grid(c_smv)
    sc_smv5a = make_self_imd3_scenario(c_smv, Nx=8, Ny=8, d_bs=2.0, eirp_total_dbm=43.0, d_ue=25.0)
    As_smv5a = np.abs(sc_smv5a.A_nl) * 2.0
    lut_smv5a = build_hb_lut(
        c_smv, float(np.min(np.abs(sc_smv5a.A_nl))) * 0.85, float(np.max(As_smv5a)) * 1.05, n_A=10, V_grid=Vg_s
    )
    vs_lin = solve_linear_phase(sc_smv5a, Vg_s, theta0=0.0)
    vs_as = solve_amplitude_aware_safe(sc_smv5a, lut_smv5a, V_margin=0.05, A_safety_abs=As_smv5a)
    vs_bk = solve_bias_backoff_heuristic(sc_smv5a, Vg_s, V_floor=4.0, theta0=0.0)
    vs_hb = solve_hb_lut_nonlinear_opt(sc_smv5a, lut_smv5a, mode="lagrangian", lam_imd=4000.0, V_margin=0.05, A_safety_abs=As_smv5a)
    res_5a_smv = _run_self_ofdm_case(
        c_smv, sc_smv5a,
        [
            ("linear", ("SMV1231 Linear (unsafe)", vs_lin, 1.0)),
            ("amp_safe", ("SMV1231 Amp-Safe", vs_as, 1.0)),
            ("bias_backoff_4v", ("SMV1231 Backoff (V>=4V)", vs_bk, 1.0)),
            ("hb_lut_opt", ("SMV1231 HB-LUT", vs_hb, 1.0)),
        ],
        sc_offsets, 5.0e6, 4096, None, pilot_syms, eval_syms,
    )

    # --- 5B Adj-Channel OFDM Blocker on SMV1231-2.4G (40 MHz BW; ACS=23.99/33/45 dB; P4/P5 matched baselines) ---
    acs_24 = 27.0 - 10.0 * np.log10(40.0 / 20.0)  # ETSI TS 138 101-1 <2.7 GHz, 40 MHz simplified filter sensitivity
    print(f"  [5B-SMV1231 Adj-Ch OFDM Blocker (40 MHz BW, f1=2.425G, ACS={acs_24:.2f}/33/45dB; diagonal probe)]:")
    df_sc = 5.0e6
    sc_5b = make_blocker_coexistence_scenario(
        c_smv, Nx=8, Ny=8, d_des=75.0, eirp_des_dbm=36.0, d_blk=1.0, eirp_blk_total_dbm=40.0,
        d_ue=35.0, df_hz=25.0e6, f1_hz=2.425e9, bw_hz=40.0e6, acs_db=33.0,
    )
    As_5b = np.abs(sc_5b.A_nl) * 2.0
    lut_5b = build_hb_lut(
        c_smv, float(np.min(np.abs(sc_5b.A_nl))) * 0.9, float(np.max(As_5b)) * 1.05,
        n_A=12, V_grid=Vg_s, df_hz=25.0e6, f1_hz=2.425e9,
    )
    t0_s = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    vb_lin_w = min([solve_linear_phase(sc_5b, Vg_s, theta0=float(t)) for t in t0_s], key=lambda vb: evaluate_exact_hb(sc_5b, vb).sindr_db)
    vb_lin_s = solve_linear_phase_safe(sc_5b, lut_5b, theta0=0.0, V_margin=0.05, A_safety_abs=As_5b)
    vb_as = solve_amplitude_aware_safe(sc_5b, lut_5b, V_margin=0.05, A_safety_abs=As_5b)
    vb_bk4 = solve_bias_backoff_heuristic(sc_5b, Vg_s, V_floor=4.0, theta0=0.0)
    vb_t0, _, _ = solve_common_phase_opt(sc_5b, Vg_s, n_theta0=72, hb_lut=lut_5b, V_margin=0.05, A_safety_abs=As_5b)
    vb_lacs_33 = solve_linear_acs_safe(sc_5b, lut_5b, V_margin=0.05, A_safety_abs=As_5b)
    vb_vol_33 = solve_volterra_safe(sc_5b, lut_5b, mode="sindr", V_margin=0.05, A_safety_abs=As_5b)
    vb_hb = solve_hb_lut_nonlinear_opt(sc_5b, lut_5b, mode="sindr", V_margin=0.05, A_safety_abs=As_5b)

    sc_5b_24 = replace(sc_5b, acs_db=acs_24)
    vb_lacs_24 = solve_linear_acs_safe(sc_5b_24, lut_5b, V_margin=0.05, A_safety_abs=As_5b)
    vb_vol_24 = solve_volterra_safe(sc_5b_24, lut_5b, mode="sindr", V_margin=0.05, A_safety_abs=As_5b)
    vb_hb_24 = solve_hb_lut_nonlinear_opt(sc_5b_24, lut_5b, mode="sindr", V_margin=0.05, A_safety_abs=As_5b)

    sc_5b_45 = replace(sc_5b, acs_db=45.0)
    vb_vol_45 = solve_volterra_safe(sc_5b_45, lut_5b, mode="sindr", V_margin=0.05, A_safety_abs=As_5b)
    vb_hb_45 = solve_hb_lut_nonlinear_opt(sc_5b_45, lut_5b, mode="sindr", V_margin=0.05, A_safety_abs=As_5b)

    blk_offsets = np.array([5, 6, 7, 8, 9, 10, 11, 12], dtype=int)
    des_band_offs = np.array([-4, -3, -2, -1, 1, 2, 3, 4], dtype=int)  # exact 8 active subcarriers (40 MHz)
    blk_pos = spherical_to_cartesian(1.0, 15.0, 10.0)
    des_pos_b = spherical_to_cartesian(75.0, -30.0, 0.0)
    ue_pos_b = spherical_to_cartesian(35.0, 25.0, -10.0)

    amp_scale_8sc = np.sqrt(2.0 / len(blk_offsets))
    blk_phase_mat = np.array([
        (lambda v: v / np.abs(v))(incident_wave_phasor(sc_5b.pos, blk_pos, 0.0, c_smv, freq_hz=c_smv.freq_hz + int(k) * df_sc))
        for k in blk_offsets
    ])

    eirp_des_sc_dbm = 36.0 - 10.0 * np.log10(len(des_band_offs))
    A_des_k = np.array([
        incident_wave_phasor(sc_5b.pos, des_pos_b, eirp_des_sc_dbm, c_smv, freq_hz=c_smv.freq_hz + int(k) * df_sc)
        for k in des_band_offs
    ])
    h_des_k = np.array([
        outgoing_rx_factor(sc_5b.pos, ue_pos_b, c_smv, freq_hz=c_smv.freq_hz + int(k) * df_sc)
        for k in des_band_offs
    ])
    h_blk_ue_k = np.array([
        outgoing_rx_factor(sc_5b.pos, ue_pos_b, c_smv, freq_hz=c_smv.freq_hz + int(k) * df_sc)
        for k in blk_offsets
    ])

    n_workers_b = min(8, os.cpu_count() or 4)
    ctx_blk = {
        "cell": c_smv,
        "blk_offsets": blk_offsets,
        "des_band_offs": des_band_offs,
        "df_sc": df_sc,
        "amp_scale": amp_scale_8sc,
        "blk_phase_mat": blk_phase_mat,
        "A_nl_abs": np.abs(sc_5b.A_nl),
        "A_des_k": A_des_k,
        "h_des_k": h_des_k,
        "h_blk_ue_k": h_blk_ue_k,
    }
    blk_syms = eval_syms[:16]
    with ProcessPoolExecutor(max_workers=n_workers_b, initializer=_worker_init, initargs=(ctx_blk,)) as pool_b:
        def eval_ofdm_blocker(v_vec, label):
            chunk_sz = max(1, (len(blk_syms) + n_workers_b - 1) // n_workers_b)
            chunks = [(v_vec, blk_syms[i:i + chunk_sz]) for i in range(0, len(blk_syms), chunk_sz)]
            rows = []
            for part in pool_b.map(_ofdm_blk_batch_worker, chunks):
                rows.extend(part)
            a_inb = np.array([r["p_inb"] for r in rows])
            a_sig = np.array([r["p_sig"] for r in rows])
            a_img = np.array([r["p_img"] for r in rows])
            a_blk = np.array([r["p_blk_lin"] for r in rows])
            min_v_cert = min(r["min_v_cert"] for r in rows)
            min_v_samp = min(r["min_v_samp"] for r in rows)
            max_pass_b = max(r["max_pass_b"] for r in rows)
            max_conj_rat = max(r["max_conj_rat"] for r in rows)
            worst_case_b = min(rows, key=lambda r: r["min_v_cert"])["worst_case_b"]

            leak_ci = paired_bootstrap_ci(lambda x: 10.0 * np.log10(max(float(np.mean(x)), 1e-30) * 1e3), a_inb)
            sig_dbm = 10.0 * np.log10(max(float(np.mean(a_sig)), 1e-30) * 1e3)
            img_dbm = 10.0 * np.log10(max(float(np.mean(a_img)), 1e-30) * 1e3)
            blk_dbm = 10.0 * np.log10(max(float(np.mean(a_blk)), 1e-30) * 1e3)

            def sindr_ci_for(acs):
                inv = 0.0 if not np.isfinite(acs) else 10.0 ** (-acs / 10.0)
                return paired_bootstrap_ci(
                    lambda s, i, im, bl: 10.0 * np.log10(np.mean(s) / (sc_5b.noise_w + np.mean(i) + np.mean(im) + inv * np.mean(bl))),
                    a_sig, a_inb, a_img, a_blk,
                )

            s24 = sindr_ci_for(acs_24)
            s33 = sindr_ci_for(33.0)
            s45 = sindr_ci_for(45.0)
            sinf = sindr_ci_for(np.inf)

            wv_wide_b = solve_hb_ofdm_symbol(
                c_smv, worst_case_b[0], blk_offsets, worst_case_b[1], df_sc=df_sc,
                n_fft=16384, n_harm_band=5, mixing_halfwidth=32,
            )
            print(
                f"    {label:24s}: Regrowth={leak_ci['point']:+6.2f} dBm | BlkLin={blk_dbm:+5.1f} dBm "
                f"| SINDR(24/33/45/inf)={s24['point']:5.2f}/{s33['point']:5.2f}/{s45['point']:5.2f}/{sinf['point']:5.2f} dB "
                f"| minV(s/c)={min_v_samp:+.3f}/{min_v_cert:+.3f}V"
            )
            return {
                "label": label,
                "inband_regrowth_dbm": leak_ci,
                "p_sig_dbm": round(float(sig_dbm), 2),
                "p_img_dbm": round(float(img_dbm), 2),
                "p_blk_lin_dbm": round(float(blk_dbm), 2),
                "max_conj_to_probe_ratio": float(f"{max_conj_rat:.3e}"),
                "sindr_acs24_db": s24,
                "sindr_acs33_db": s33,
                "sindr_acs45_db": s45,
                "sindr_acs_inf_db": sinf,
                "min_vc_sampled": round(min_v_samp, 5),
                "min_vc_total": round(min_v_cert, 5),
                "min_vc_sampled_wide5": round(float(wv_wide_b["min_vc_sampled"]), 5),
                "min_vc_total_wide5": round(float(wv_wide_b["min_vc_total"]), 5),
                "max_passivity_ratio": round(max_pass_b, 6),
            }

        res_5b = {
            "linear_worst": eval_ofdm_blocker(vb_lin_w, "Linear-Phase (worst)"),
            "linear_safe": eval_ofdm_blocker(vb_lin_s, "Linear-Safe"),
            "amp_safe": eval_ofdm_blocker(vb_as, "Amp-Aware-Safe"),
            "bias_backoff_4v": eval_ofdm_blocker(vb_bk4, "Bias-Backoff (V>=4V)"),
            "common_phase_opt": eval_ofdm_blocker(vb_t0, "Common-Phase Opt"),
            "linear_acs33_safe": eval_ofdm_blocker(vb_lacs_33, "Linear-ACS-Safe (33)"),
            "volterra_acs33_safe": eval_ofdm_blocker(vb_vol_33, "Volterra-ACS-Safe (33)"),
            "hb_lut_opt": eval_ofdm_blocker(vb_hb, "Proposed HB-LUT (ACS33)"),
            "linear_acs24_safe": eval_ofdm_blocker(vb_lacs_24, "Linear-ACS-Safe (24)"),
            "volterra_acs24_safe": eval_ofdm_blocker(vb_vol_24, "Volterra-ACS-Safe (24)"),
            "hb_lut_acs24": eval_ofdm_blocker(vb_hb_24, "Proposed HB-LUT (ACS24)"),
            "volterra_acs45_safe": eval_ofdm_blocker(vb_vol_45, "Volterra-ACS-Safe (45)"),
            "hb_lut_acs45": eval_ofdm_blocker(vb_hb_45, "Proposed HB-LUT (ACS45)"),
        }

    # --- 5C: 32-Subcarrier High-PAPR 64-QAM OFDM (Modeled-2.4G, hw=52 covers full 17<=|off|<=48 adjacent band, P3) ---
    print("  [5C-Modeled-2.4G 32-Subcarrier 64-QAM OFDM (n_fft=16384, hw=52 full AdjBand, 6-Pilot + 12-HeldOut)]:")
    sc32_offs = np.concatenate([np.arange(-16, 0), np.arange(1, 17)]).astype(int)
    pil32 = gen_syms(6, 32)
    ev32 = gen_syms(12, 32)
    res_5c = _run_self_ofdm_case(
        c_mod, sc_5a,
        [
            ("amp_safe", ("32-sc Amp-Safe", v_as, 1.0)),
            ("amp_safe_equal_rx", ("32-sc Amp-Safe Equal-RX", v_as, eq_scale)),
            ("hb_lut_opt", ("32-sc HB-LUT Opt", v_hb, 1.0)),
        ],
        sc32_offs, 1.25e6, 16384, 52, pil32, ev32,
    )
    res_5c_cfr = _run_self_ofdm_case(
        c_mod, sc_5a,
        [("hb_lut_cfr", ("32-sc HB-LUT (ICF 6dB)", v_hb, 1.0))],
        sc32_offs, 1.25e6, 16384, 52, pil32, ev32, cfr_clip_cap=4.0,
    )
    # P3 Full-Array Mixing-Support (hw=64, h=3) & Harmonic-Order (hw=52, h=5) Convergence Check
    res_5c_hw64 = _run_self_ofdm_case(
        c_mod, sc_5a, [("hb_lut_hw64", ("32-sc HB-LUT (hw=64, h=3)", v_hb, 1.0))],
        sc32_offs, 1.25e6, 16384, 64, pil32, ev32, n_harm_band=3,
    )["hb_lut_hw64"]
    res_5c_h5 = _run_self_ofdm_case(
        c_mod, sc_5a, [("hb_lut_h5", ("32-sc HB-LUT (hw=52, h=5)", v_hb, 1.0))],
        sc32_offs, 1.25e6, 32768, 52, pil32, ev32, n_harm_band=5,
    )["hb_lut_h5"]
    conv_32sc = {
        "aclr_hw52_h3_db": round(res_5c["hb_lut_opt"]["aclr_db"]["point"], 4),
        "aclr_hw64_h3_db": round(res_5c_hw64["aclr_db"]["point"], 4),
        "aclr_hw52_h5_db": round(res_5c_h5["aclr_db"]["point"], 4),
        "evm_hw52_h3_pct": round(res_5c["hb_lut_opt"]["evm_pooled_pct"]["point"], 4),
        "evm_hw64_h3_pct": round(res_5c_hw64["evm_pooled_pct"]["point"], 4),
        "evm_hw52_h5_pct": round(res_5c_h5["evm_pooled_pct"]["point"], 4),
        "aclr_delta_hw52_to_hw64_db": round(abs(res_5c_hw64["aclr_db"]["point"] - res_5c["hb_lut_opt"]["aclr_db"]["point"]), 5),
        "aclr_delta_h3_to_h5_db": round(abs(res_5c_h5["aclr_db"]["point"] - res_5c["hb_lut_opt"]["aclr_db"]["point"]), 5),
    }

    def strip_priv(d):
        return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in d.items()}

    return {
        "papr_ccdf_10k_symbols": papr_ccdf,
        "self_ofdm_modeled_2p4g_d3p5": strip_priv(res_5a_mod),
        "self_ofdm_modeled_2p4g_icf_6db": strip_priv(res_5a_cfr),
        "self_ofdm_smv1231_d2p0": strip_priv(res_5a_smv),
        "blocker_ofdm_smv1231_bw40mhz": res_5b,
        "self_ofdm_32sc_modeled_2p4g": strip_priv({**res_5c, **res_5c_cfr}),
        "self_ofdm_32sc_convergence_check": conv_32sc,
    }


# ---------------------------------------------------------------------------
# Exp 6: Multi-Geometry Direct-DAC, Multi-Geometry Angle CSI & M4 Array Sweep
# ---------------------------------------------------------------------------
def run_exp6_adversarial_robustness(curves: dict) -> dict:
    print("\n[Exp 6] Hardware Robustness: 10-Geom Direct 4-8b DAC, 10-Geom CSI & M4 Array Bias-Tee (SMV1231-2.4G)...")
    cell = PRESETS["smv1231_2p4g"]
    V_grid = make_v_grid(cell)

    lut_true = build_hb_lut(
        cell, 0.12, 2.2, n_A=16, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9
    )
    dac_bits = (4, 5, 6, 7, 8)
    dac_luts = {}
    for b in dac_bits:
        lvls = np.linspace(cell.V_min, cell.V_max, 2 ** b)
        dac_luts[b] = build_hb_lut(
            cell, 0.12, 2.2, n_A=12, V_grid=lvls, df_hz=25.0e6, f1_hz=2.425e9
        )

    angle_errs = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0)
    rng = np.random.default_rng(20261127)
    n_geoms = 10
    geom_tasks = []
    for i in range(n_geoms):
        geom_tasks.append((
            i,
            {
                "des_th": float(rng.uniform(-45.0, -10.0)),
                "des_ph": float(rng.uniform(-35.0, 35.0)),
                "ue_th": float(rng.uniform(10.0, 45.0)),
                "ue_ph": float(rng.uniform(-35.0, 35.0)),
                "blk_th": float(rng.uniform(-35.0, 35.0)),
                "blk_ph": float(rng.uniform(-35.0, 35.0)),
                "d_blk": float(rng.uniform(0.85, 1.5)),
            },
        ))

    n_workers = min(8, os.cpu_count() or 4)
    ctx_6 = {
        "cell": cell, "V_grid": V_grid, "lut_true": lut_true,
        "dac_bits": dac_bits, "dac_luts": dac_luts, "angle_errs": angle_errs,
    }
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(ctx_6,)) as pool:
        geom_out = list(pool.map(_exp6_geom_worker, geom_tasks))
    geom_out.sort(key=lambda x: x["idx"])

    dac_rows = []
    for b in dac_bits:
        t0_s = np.array([g["dac"][b]["t0"][0] for g in geom_out])
        vol_d_s = np.array([g["dac"][b]["vol_direct"][0] for g in geom_out])
        hb_d_s = np.array([g["dac"][b]["hb_direct"][0] for g in geom_out])
        hb_q_s = np.array([g["dac"][b]["hb_postq"][0] for g in geom_out])
        min_v_d = float(min(g["dac"][b]["hb_direct"][1] for g in geom_out))
        dac_rows.append({
            "bits": b,
            "theta0_direct_med_db": round(float(np.median(t0_s)), 2),
            "theta0_direct_p10_db": round(float(np.percentile(t0_s, 10)), 2),
            "vol_direct_med_db": round(float(np.median(vol_d_s)), 2),
            "vol_direct_p10_db": round(float(np.percentile(vol_d_s, 10)), 2),
            "hb_direct_med_db": round(float(np.median(hb_d_s)), 2),
            "hb_direct_p25_db": round(float(np.percentile(hb_d_s, 25)), 2),
            "hb_direct_p75_db": round(float(np.percentile(hb_d_s, 75)), 2),
            "hb_direct_p10_db": round(float(np.percentile(hb_d_s, 10)), 2),
            "hb_postq_med_db": round(float(np.median(hb_q_s)), 2),
            "hb_postq_p10_db": round(float(np.percentile(hb_q_s, 10)), 2),
            "hb_direct_worst_min_vc": round(min_v_d, 4),
        })
        print(
            f"  [10-Geom DAC {b}-bit] theta0*={dac_rows[-1]['theta0_direct_med_db']:5.2f} | "
            f"Vol-ACS={dac_rows[-1]['vol_direct_med_db']:5.2f} | HB-Direct={dac_rows[-1]['hb_direct_med_db']:5.2f} (p10={dac_rows[-1]['hb_direct_p10_db']:5.2f}) | "
            f"HB-PostQ={dac_rows[-1]['hb_postq_med_db']:5.2f} dB"
        )

    csi_rows = []
    for dth in angle_errs:
        as_s = np.array([g["csi"][dth]["as"] for g in geom_out])
        t0_s = np.array([g["csi"][dth]["t0"] for g in geom_out])
        vol_s = np.array([g["csi"][dth]["vol"] for g in geom_out])
        hb_s = np.array([g["csi"][dth]["hb"] for g in geom_out])
        csi_rows.append({
            "angle_err_deg": dth,
            "amp_safe_med_db": round(float(np.median(as_s)), 2),
            "theta0_med_db": round(float(np.median(t0_s)), 2),
            "vol_med_db": round(float(np.median(vol_s)), 2),
            "hb_med_db": round(float(np.median(hb_s)), 2),
            "hb_p25_db": round(float(np.percentile(hb_s, 25)), 2),
            "hb_p75_db": round(float(np.percentile(hb_s, 75)), 2),
            "hb_p10_db": round(float(np.percentile(hb_s, 10)), 2),
        })
        print(
            f"  [10-Geom Angle Err {dth:3.1f} deg] AmpSafe={csi_rows[-1]['amp_safe_med_db']:5.2f} | "
            f"theta0*={csi_rows[-1]['theta0_med_db']:5.2f} | Vol-ACS={csi_rows[-1]['vol_med_db']:5.2f} | "
            f"HB-LUT med={csi_rows[-1]['hb_med_db']:5.2f} (p10={csi_rows[-1]['hb_p10_db']:5.2f}) dB"
        )

    curves["exp6_dac_bits"] = np.array([r["bits"] for r in dac_rows])
    curves["exp6_dac_t0_med"] = np.array([r["theta0_direct_med_db"] for r in dac_rows])
    curves["exp6_dac_vol_direct_med"] = np.array([r["vol_direct_med_db"] for r in dac_rows])
    curves["exp6_dac_hb_direct_med"] = np.array([r["hb_direct_med_db"] for r in dac_rows])
    curves["exp6_dac_hb_direct_p25"] = np.array([r["hb_direct_p25_db"] for r in dac_rows])
    curves["exp6_dac_hb_direct_p75"] = np.array([r["hb_direct_p75_db"] for r in dac_rows])
    curves["exp6_dac_hb_postq_med"] = np.array([r["hb_postq_med_db"] for r in dac_rows])

    curves["exp6_csi_err_deg"] = np.array([r["angle_err_deg"] for r in csi_rows])
    curves["exp6_csi_as_med"] = np.array([r["amp_safe_med_db"] for r in csi_rows])
    curves["exp6_csi_t0_med"] = np.array([r["theta0_med_db"] for r in csi_rows])
    curves["exp6_csi_vol_med"] = np.array([r["vol_med_db"] for r in csi_rows])
    curves["exp6_csi_hb_med"] = np.array([r["hb_med_db"] for r in csi_rows])
    curves["exp6_csi_hb_p25"] = np.array([r["hb_p25_db"] for r in csi_rows])
    curves["exp6_csi_hb_p75"] = np.array([r["hb_p75_db"] for r in csi_rows])

    # M4: Hero Regime II Array sensitivity to Bias-Tee Resistance R_bias
    sc_m4_0 = make_blocker_coexistence_scenario(
        cell, Nx=16, Ny=16, d_des=110.0, eirp_des_dbm=36.0, d_blk=1.1, eirp_blk_total_dbm=36.0,
        d_ue=55.0, df_hz=25.0e6, f1_hz=2.425e9, acs_db=45.0,
    )
    v_hb_uncomp = solve_hb_lut_nonlinear_opt(sc_m4_0, lut_true, mode="sindr", V_margin=0.05)
    m4_array_rows = []
    for rb in (0.0, 50.0, 1000.0, 10000.0):
        c_rb = replace(cell, R_bias=rb, C_bp=0.5e-12)
        sc_rb = make_blocker_coexistence_scenario(
            c_rb, Nx=16, Ny=16, d_des=110.0, eirp_des_dbm=36.0, d_blk=1.1, eirp_blk_total_dbm=36.0,
            d_ue=55.0, df_hz=25.0e6, f1_hz=2.425e9, acs_db=45.0,
        )
        r_uncomp = evaluate_exact_hb(sc_rb, v_hb_uncomp, f"uncomp_rb{int(rb)}")
        if rb == 0.0:
            r_comp = r_uncomp
        else:
            lut_rb = build_hb_lut(
                c_rb, float(np.min(np.abs(sc_rb.A_nl))), float(np.max(np.abs(sc_rb.A_nl))),
                n_A=10, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9,
            )
            v_rb_comp = solve_hb_lut_nonlinear_opt(sc_rb, lut_rb, mode="sindr", V_margin=0.05)
            r_comp = evaluate_exact_hb(sc_rb, v_rb_comp, f"comp_rb{int(rb)}")
        m4_array_rows.append({
            "r_bias_ohm": rb,
            "uncomp_sindr_db": round(r_uncomp.sindr_db, 2),
            "uncomp_imd_dbm": round(r_uncomp.p_imd_dbm, 2),
            "comp_sindr_db": round(r_comp.sindr_db, 2),
            "comp_imd_dbm": round(r_comp.p_imd_dbm, 2),
            "comp_min_vc": round(r_comp.min_vc_total, 4),
        })
        print(
            f"  [M4 Array R_bias={rb:7.1f} Ohm] Uncomp: SINDR={r_uncomp.sindr_db:.2f} (IMD={r_uncomp.p_imd_dbm:+.1f}) | "
            f"Compensated: SINDR={r_comp.sindr_db:.2f} (IMD={r_comp.p_imd_dbm:+.1f})"
        )

    return {
        "primary_preset": "smv1231_2p4g",
        "n_geometries": n_geoms,
        "dac_quantization_multi_geom": dac_rows,
        "blocker_angle_mismatch_multi_geom": csi_rows,
        "m4_array_bias_impedance_sensitivity": m4_array_rows,
    }


def main():
    t_start = time.time()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    curves: dict[str, np.ndarray] = {}

    results = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hb_solver_config": {
            "n_harm": 9,
            "grid_n": 25,
            "oversampled_min_grid": 127,
            "continuous_bound": "exact_fourier_lipschitz",
        },
        "exp1_unit_cell": run_exp1_unit_cell(curves),
        "exp2_self_imd3": run_exp2_self_imd3(curves),
        "exp3_blocker_coexistence": run_exp3_blocker_coexistence(curves),
        "exp4_victim_pattern": run_exp4_victim_pattern(curves),
        "exp5_ofdm_passband": run_exp5_ofdm_passband_validation(curves),
        "exp6_robustness": run_exp6_adversarial_robustness(curves),
    }
    results["elapsed_sec"] = round(time.time() - t_start, 2)

    json_path = os.path.join(ROOT, "results", "benchmark_results.json")
    npz_path = os.path.join(ROOT, "results", "curves.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    np.savez(npz_path, **curves)
    print(f"\nDONE in {results['elapsed_sec']}s! Saved {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
