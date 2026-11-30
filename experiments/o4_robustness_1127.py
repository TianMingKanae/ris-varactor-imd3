"""O4 11-27 robustness supplement (does not modify run_all.py or the frozen results).

Closes experiment gaps found in the O4 pre-submission audit:
  e1  Regime III tolerance with EQUAL evaluation: every method (Linear-Safe,
      Amp-Safe, Volterra-Safe Null, HB-LUT Null) is evaluated on the SAME
      100 component draws per spread (run_all.py perturbed only HB-LUT, 30 draws).
  e2  Regime II (headline) component tolerance: the 100 exp3 MC geometries,
      10 shared draws per spread, Amp-Safe / theta0* / Volterra-ACS / HB-LUT.
  e3  Blocker-angle CSI on a finer grid (adds 1.25/1.5/1.75 deg) and 30
      geometries (the first 10 are exp6's geometries).
  e4  Single-process design runtime of every Regime II method (same machine).
  e5  Regime I over 30 random geometries (Equal-RX Amp-Safe, Volterra-Safe, HB-LUT).
  e6  Regime III: nominal 0.05 V mask vs sigma-matched tolerance-aware (TA) mask, 100 shared draws.
  e7  Regime II: nominal vs TA mask, exp3 geometries 0..29 x 8 shared draws (replaces e2, whose
      100-geometry pool run died with BrokenProcessPool and produced no output; e7 writes one file
      per geometry under results/o4_e7_parts/ and resumes).
  e8  Regime I hero: nominal vs TA mask under spreads;  e8b: TA mask with Equal-RX Amp-Safe.
  e3b CSI errors 2.5/3/4/6 deg on the e3 geometries.
Figure: experiments/o4_make_robustness_fig.py -> figures/fig6_o4_tolerance_csi_robustness.{pdf,png}.
Full reproduction order: e1 e3 e3b e5 e6 e7 e8 e8b, then e4 alone (single-process timing).

Designs always use the NOMINAL cell and LUT (the controller does not know the
per-element spread); evaluation uses the perturbed per-element cells with the
same 2D HB (K_h = 9, N_g = 25) as evaluate_exact_hb.

Usage: python -B experiments/o4_robustness_1127.py e1 [e2 e3 e4 e5]
Writes results/o4_robustness_1127_<exp>.json (one file per experiment).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.circuit import PRESETS, build_hb_lut, solve_hb_two_tone  # noqa: E402
from src.channel import (  # noqa: E402
    make_blocker_coexistence_scenario,
    make_self_imd3_scenario,
    make_victim_nulling_scenario,
)
from src.solvers import (  # noqa: E402
    evaluate_exact_hb,
    solve_amplitude_aware_safe,
    solve_common_phase_opt,
    solve_hb_lut_nonlinear_opt,
    solve_linear_acs_safe,
    solve_linear_phase_safe,
    solve_volterra_safe,
)
from experiments.run_all import make_v_grid, paired_bootstrap_ci, _worker_init, _W_CTX  # noqa: E402

N_WORKERS = int(os.environ.get("O4_WORKERS", "14"))
SIGMA_R = 0.05
CELL = PRESETS["smv1231_2p4g"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def perturbed_cells(cell, n_elem: int, sigma_c: float, sigma_r: float, seed: int):
    """Same draw model as run_all._tol_draw_worker (clipped Gaussian on Cj0 and R_eff)."""
    rng = np.random.default_rng(seed)
    c_mult = np.clip(1.0 + rng.normal(0.0, sigma_c, size=n_elem), 0.5, 1.5)
    r_mult = np.clip(1.0 + rng.normal(0.0, sigma_r, size=n_elem), 0.5, 1.5)
    return [replace(cell, Cj0=cell.Cj0 * float(c_mult[n]), R_eff=cell.R_eff * float(r_mult[n])) for n in range(n_elem)]


def eval_cells(sc, v_bias, cells) -> dict:
    """evaluate_exact_hb with a per-element cell list (identical sums and formulas)."""
    is_blk = sc.regime == "blocker_coexistence"
    has_blk = is_blk and (sc.h_ue_blk1 is not None) and (sc.h_ue_blk2 is not None)
    ph = sc.imd_drive_phase_factor
    sig = imd = img = b1 = b2 = 0.0j
    min_vc = min_samp = 1e9
    for n in range(sc.n_elem):
        hb = solve_hb_two_tone(
            cells[n], float(v_bias[n]), abs(sc.A_nl[n]), df_hz=sc.df_hz, f1_hz=sc.freq_nl1_hz,
            n_harm=9, grid_n=25, compute_probe=is_blk,
        )
        imd += sc.h_vic[n] * hb.vref_imd * ph[n]
        if is_blk:
            sig += sc.h_des[n] * hb.Gamma_probe_imd * sc.A_des[n]
            img += sc.h_des[n] * hb.Gamma_probe_conj_imd * (ph[n] ** 2) * np.conj(sc.A_des[n])
            if has_blk:
                b1 += sc.h_ue_blk1[n] * hb.Gamma * sc.A_nl[n]
                b2 += sc.h_ue_blk2[n] * hb.Gamma_f2 * sc.A_nl2[n]
        else:
            sig += sc.h_des[n] * hb.Gamma * sc.A_des[n]
        min_vc = min(min_vc, hb.min_vc_total)
        min_samp = min(min_samp, hb.min_vc_sampled)
    p_sig, p_imd, p_img = abs(sig) ** 2, abs(imd) ** 2, abs(img) ** 2
    p_blk = abs(b1) ** 2 + abs(b2) ** 2 if has_blk else 0.0
    p_acs = p_blk * 10.0 ** (-sc.acs_db / 10.0) if (has_blk and np.isfinite(sc.acs_db)) else 0.0
    dbm = lambda w: float(10.0 * np.log10(max(w, 1e-30) * 1e3))  # noqa: E731
    return {
        "p_sig_dbm": dbm(p_sig),
        "p_imd_dbm": dbm(p_imd),
        "sdr_db": float(10.0 * np.log10(max(p_sig, 1e-30) / max(p_imd, 1e-30))),
        "sindr_db": float(10.0 * np.log10(max(p_sig, 1e-30) / (sc.noise_w + p_imd + p_img + p_acs))),
        "min_vc_total": float(min_vc),
        "min_vc_sampled": float(min_samp),
    }


def nominal_cells(sc):
    return [sc.cell] * sc.n_elem


def boot_median_diff(a, b, seed=20261127):
    return paired_bootstrap_ci(lambda x, y: np.median(x - y), np.asarray(a), np.asarray(b), seed=seed)


def r2(x):
    return round(float(x), 2)


def save(name: str, obj: dict):
    path = os.path.join(ROOT, "results", f"o4_robustness_1127_{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# e1: Regime III equal-evaluator tolerance
# ---------------------------------------------------------------------------
E1_METHODS = ("linear_safe", "amp_safe", "volterra_null", "hb_lut_null")


def _e1_worker(args):
    sigma_c, seed = args
    sc = _W_CTX["sc"]
    cells = perturbed_cells(sc.cell, sc.n_elem, sigma_c, SIGMA_R, seed)
    return {m: eval_cells(sc, _W_CTX["designs"][m], cells) for m in E1_METHODS}


def run_e1(n_draws=100):
    print("[e1] Regime III equal-evaluator tolerance ...")
    V_grid = make_v_grid(CELL)
    sc = make_victim_nulling_scenario(
        CELL, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0, d_ue=30.0, ue_theta_deg=25.0, ue_phi_deg=0.0,
        d_vic=20.0, vic_theta_deg=-20.0, vic_phi_deg=0.0,
    )
    lut = build_hb_lut(CELL, float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl))), n_A=10, V_grid=V_grid)
    designs = {
        "linear_safe": solve_linear_phase_safe(sc, lut, theta0=0.0, V_margin=0.05),
        "amp_safe": solve_amplitude_aware_safe(sc, lut, V_margin=0.05),
        "volterra_null": solve_volterra_safe(sc, lut, mode="constrained_null", max_linear_loss_db=0.25, V_margin=0.05),
        "hb_lut_null": solve_hb_lut_nonlinear_opt(sc, lut, mode="constrained_null", max_linear_loss_db=0.25, V_margin=0.05),
    }
    nominal = {m: eval_cells(sc, designs[m], nominal_cells(sc)) for m in E1_METHODS}
    ref = {m: evaluate_exact_hb(sc, designs[m], m) for m in E1_METHODS}
    for m in E1_METHODS:
        print(f"  nominal {m:14s} IMD={nominal[m]['p_imd_dbm']:+8.2f} (run_all evaluator {ref[m].p_imd_dbm:+8.2f}) "
              f"UE={nominal[m]['p_sig_dbm']:+7.2f} dBm")
    out = {
        "scenario": "exp4 victim nulling, SMV1231-2.4G, identical designs to run_all.run_exp4_victim_pattern",
        "sigma_r": SIGMA_R, "n_draws": n_draws, "draw_seed_base": 31000,
        "nominal": {m: {k: round(v, 4) for k, v in nominal[m].items()} for m in E1_METHODS},
        "nominal_run_all_evaluator_imd_dbm": {m: round(ref[m].p_imd_dbm, 4) for m in E1_METHODS},
        "spreads": {},
    }
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init,
                             initargs=({"sc": sc, "designs": designs},)) as pool:
        for i_s, sig_c in enumerate((0.02, 0.05, 0.10)):
            tasks = [(sig_c, 31000 + 1000 * i_s + j) for j in range(n_draws)]
            rows = list(pool.map(_e1_worker, tasks))
            imd = {m: np.array([r[m]["p_imd_dbm"] for r in rows]) for m in E1_METHODS}
            sig = {m: np.array([r[m]["p_sig_dbm"] for r in rows]) for m in E1_METHODS}
            msamp = {m: np.array([r[m]["min_vc_sampled"] for r in rows]) for m in E1_METHODS}
            key = f"sigmaC_{int(round(sig_c * 100))}pct"
            out["spreads"][key] = {
                "sigma_c": sig_c,
                "per_method": {
                    m: {
                        "imd_median_dbm": r2(np.median(imd[m])),
                        "imd_p90_dbm": r2(np.percentile(imd[m], 90)),
                        "imd_worst_dbm": r2(np.max(imd[m])),
                        "ue_median_dbm": r2(np.median(sig[m])),
                        "min_vc_sampled_worst_v": round(float(np.min(msamp[m])), 4),
                        "frac_draws_negative_sampled": round(float(np.mean(msamp[m] < 0.0)), 4),
                    } for m in E1_METHODS
                },
                # Suppression = baseline IMD - HB IMD on the SAME draw (positive = HB better)
                "paired_suppression_db": {
                    "hb_vs_amp_safe": boot_median_diff(imd["amp_safe"], imd["hb_lut_null"]),
                    "hb_vs_volterra_null": boot_median_diff(imd["volterra_null"], imd["hb_lut_null"]),
                    "hb_vs_linear_safe": boot_median_diff(imd["linear_safe"], imd["hb_lut_null"]),
                    "volterra_vs_amp_safe": boot_median_diff(imd["amp_safe"], imd["volterra_null"]),
                },
                "frac_draws_hb_better_than_amp_safe": round(float(np.mean(imd["hb_lut_null"] < imd["amp_safe"])), 4),
            }
            ps = out["spreads"][key]["per_method"]
            print(f"  sigmaC={sig_c:.2f}: IMD med  Amp={ps['amp_safe']['imd_median_dbm']:+.2f}  "
                  f"Vol={ps['volterra_null']['imd_median_dbm']:+.2f}  HB={ps['hb_lut_null']['imd_median_dbm']:+.2f}  | "
                  f"paired HB vs Amp {out['spreads'][key]['paired_suppression_db']['hb_vs_amp_safe']['point']:+.2f} dB")
    save("e1", out)


# ---------------------------------------------------------------------------
# e2: Regime II component tolerance on the 100 exp3 MC geometries
# ---------------------------------------------------------------------------
E2_METHODS = ("amp_safe", "common_phase_opt", "volterra_safe", "hb_lut_sindr")
E2_SIGMAS = (0.02, 0.05, 0.10)


def exp3_geometries(n=100):
    """Exactly the geometry stream of run_all.run_exp3_blocker_coexistence (seed 20261126)."""
    rng = np.random.default_rng(20261126)
    rows = []
    for i in range(n):
        vals = [float(rng.uniform(-45.0, -10.0)), float(rng.uniform(-40.0, 40.0)), float(rng.uniform(10.0, 45.0)),
                float(rng.uniform(-40.0, 40.0)), float(rng.uniform(-35.0, 35.0)), float(rng.uniform(-40.0, 40.0)),
                float(rng.uniform(0.75, 1.8)), float(rng.uniform(0.0, 2.0 * np.pi))]
        rows.append((i, *vals))
    return rows


def blocker_sc(cell, des_th, des_ph, ue_th, ue_ph, blk_th, blk_ph, d_blk, acs_db=45.0):
    return make_blocker_coexistence_scenario(
        cell, Nx=16, Ny=16, d_des=110.0, des_theta_deg=des_th, des_phi_deg=des_ph, eirp_des_dbm=36.0,
        d_blk=d_blk, blk_theta_deg=blk_th, blk_phi_deg=blk_ph, eirp_blk_total_dbm=36.0,
        d_ue=55.0, ue_theta_deg=ue_th, ue_phi_deg=ue_ph, df_hz=25.0e6, f1_hz=2.425e9, acs_db=acs_db,
    )


def _e2_worker(args):
    idx, des_th, des_ph, ue_th, ue_ph, blk_th, blk_ph, d_blk, _rand_t0 = args
    lut, V_grid, n_draws = _W_CTX["lut"], _W_CTX["V_grid"], _W_CTX["n_draws"]
    sc = blocker_sc(CELL, des_th, des_ph, ue_th, ue_ph, blk_th, blk_ph, d_blk)
    designs = {
        "amp_safe": solve_amplitude_aware_safe(sc, lut, V_margin=0.05),
        "common_phase_opt": solve_common_phase_opt(sc, V_grid, n_theta0=72, hb_lut=lut, V_margin=0.05)[0],
        "volterra_safe": solve_volterra_safe(sc, lut, mode="sindr", V_margin=0.05),
        "hb_lut_sindr": solve_hb_lut_nonlinear_opt(sc, lut, mode="sindr", V_margin=0.05),
    }
    res = {"idx": idx, "nominal": {m: eval_cells(sc, designs[m], nominal_cells(sc)) for m in E2_METHODS}, "draws": {}}
    for i_s, sig_c in enumerate(E2_SIGMAS):
        rows = []
        for j in range(n_draws):
            cells = perturbed_cells(CELL, sc.n_elem, sig_c, SIGMA_R, 52000 + 10000 * i_s + 100 * idx + j)
            rows.append({m: eval_cells(sc, designs[m], cells) for m in E2_METHODS})
        res["draws"][sig_c] = rows
    return res


def run_e2(n_geoms=100, n_draws=10):
    print(f"[e2] Regime II tolerance on {n_geoms} exp3 geometries x {n_draws} draws ...")
    V_grid = make_v_grid(CELL)
    lut = build_hb_lut(CELL, 0.12, 2.2, n_A=20, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9)
    geoms = exp3_geometries(100)[:n_geoms]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init,
                             initargs=({"lut": lut, "V_grid": V_grid, "n_draws": n_draws},)) as pool:
        out_rows = list(pool.map(_e2_worker, geoms))
    out_rows.sort(key=lambda r: r["idx"])
    nom = {m: np.array([r["nominal"][m]["sindr_db"] for r in out_rows]) for m in E2_METHODS}
    out = {
        "scenario": "exp3 Regime II MC geometries (seed 20261126), SMV1231-2.4G, ACS=45 dB, LUT n_A=20 as run_all",
        "n_geometries": n_geoms, "n_draws_per_geometry": n_draws, "sigma_r": SIGMA_R,
        "elapsed_s": round(time.time() - t0, 1),
        "nominal": {
            "median_sindr_db": {m: r2(np.median(nom[m])) for m in E2_METHODS},
            "hb_minus_amp_median": boot_median_diff(nom["hb_lut_sindr"], nom["amp_safe"]),
            "hb_minus_volterra_median": boot_median_diff(nom["hb_lut_sindr"], nom["volterra_safe"]),
            "volterra_minus_amp_median": boot_median_diff(nom["volterra_safe"], nom["amp_safe"]),
        },
        "spreads": {},
    }
    rng_b = np.random.default_rng(20261128)
    for sig_c in E2_SIGMAS:
        # per-geometry medians over draws (cluster level), then paired stats across geometries
        g_med = {m: np.array([np.median([d[m]["sindr_db"] for d in r["draws"][sig_c]]) for r in out_rows]) for m in E2_METHODS}
        allv = {m: np.array([d[m]["sindr_db"] for r in out_rows for d in r["draws"][sig_c]]) for m in E2_METHODS}
        msamp = {m: np.array([d[m]["min_vc_sampled"] for r in out_rows for d in r["draws"][sig_c]]) for m in E2_METHODS}
        # cluster bootstrap of the pooled paired median (resample geometries)
        diffs_g = [np.array([d["hb_lut_sindr"]["sindr_db"] - d["amp_safe"]["sindr_db"] for d in r["draws"][sig_c]]) for r in out_rows]
        boots = []
        for _ in range(2000):
            pick = rng_b.integers(0, n_geoms, n_geoms)
            boots.append(np.median(np.concatenate([diffs_g[k] for k in pick])))
        key = f"sigmaC_{int(round(sig_c * 100))}pct"
        out["spreads"][key] = {
            "sigma_c": sig_c,
            "pooled_median_sindr_db": {m: r2(np.median(allv[m])) for m in E2_METHODS},
            "pooled_p10_sindr_db": {m: r2(np.percentile(allv[m], 10)) for m in E2_METHODS},
            "hb_minus_amp_geom_median": boot_median_diff(g_med["hb_lut_sindr"], g_med["amp_safe"]),
            "hb_minus_volterra_geom_median": boot_median_diff(g_med["hb_lut_sindr"], g_med["volterra_safe"]),
            "volterra_minus_amp_geom_median": boot_median_diff(g_med["volterra_safe"], g_med["amp_safe"]),
            "hb_minus_amp_pooled_median_cluster_ci": {
                "point": float(np.median(np.concatenate(diffs_g))),
                "ci95_lo": float(np.percentile(boots, 2.5)), "ci95_hi": float(np.percentile(boots, 97.5)),
            },
            "hb_loss_vs_own_nominal_median_db": r2(np.median(g_med["hb_lut_sindr"] - nom["hb_lut_sindr"])),
            "amp_loss_vs_own_nominal_median_db": r2(np.median(g_med["amp_safe"] - nom["amp_safe"])),
            "frac_geoms_hb_better_than_amp": round(float(np.mean(g_med["hb_lut_sindr"] > g_med["amp_safe"])), 3),
            "min_vc_sampled_worst_v": {m: round(float(np.min(msamp[m])), 4) for m in E2_METHODS},
            "frac_draws_negative_sampled": {m: round(float(np.mean(msamp[m] < 0.0)), 4) for m in E2_METHODS},
        }
        s = out["spreads"][key]
        print(f"  sigmaC={sig_c:.2f}: pooled med Amp={s['pooled_median_sindr_db']['amp_safe']:.2f} "
              f"Vol={s['pooled_median_sindr_db']['volterra_safe']:.2f} HB={s['pooled_median_sindr_db']['hb_lut_sindr']:.2f} | "
              f"HB-Amp geom-med {s['hb_minus_amp_geom_median']['point']:+.2f} "
              f"[{s['hb_minus_amp_geom_median']['ci95_lo']:+.2f},{s['hb_minus_amp_geom_median']['ci95_hi']:+.2f}]")
    np.savez(os.path.join(ROOT, "results", "o4_robustness_1127_e2_raw.npz"),
             **{f"nom_{m}": nom[m] for m in E2_METHODS},
             **{f"s{int(round(s*100))}_{m}": np.array([[d[m]["sindr_db"] for d in r["draws"][s]] for r in out_rows])
                for s in E2_SIGMAS for m in E2_METHODS})
    save("e2", out)


# ---------------------------------------------------------------------------
# e3: blocker-angle CSI, fine grid, 30 geometries (first 10 = exp6)
# ---------------------------------------------------------------------------
E3_ERRS = (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0)


def exp6_geometries(n=30):
    rng = np.random.default_rng(20261127)
    rows = []
    for i in range(n):
        rows.append((i, {
            "des_th": float(rng.uniform(-45.0, -10.0)), "des_ph": float(rng.uniform(-35.0, 35.0)),
            "ue_th": float(rng.uniform(10.0, 45.0)), "ue_ph": float(rng.uniform(-35.0, 35.0)),
            "blk_th": float(rng.uniform(-35.0, 35.0)), "blk_ph": float(rng.uniform(-35.0, 35.0)),
            "d_blk": float(rng.uniform(0.85, 1.5)),
        }))
    return rows


def _e3_worker(args):
    idx, g, errs = args
    lut, V_grid = _W_CTX["lut"], _W_CTX["V_grid"]
    mk = lambda dth: blocker_sc(CELL, g["des_th"], g["des_ph"], g["ue_th"], g["ue_ph"], g["blk_th"] + dth, g["blk_ph"], g["d_blk"])  # noqa: E731
    sc_true = mk(0.0)
    r_as = evaluate_exact_hb(sc_true, solve_amplitude_aware_safe(sc_true, lut, V_margin=0.05), "as").sindr_db
    out = {"idx": idx, "as": r_as, "err": {}}
    for dth in errs:
        sc_est = mk(dth)
        vt = solve_common_phase_opt(sc_est, V_grid, n_theta0=72, hb_lut=lut, V_margin=0.05)[0]
        vv = solve_volterra_safe(sc_est, lut, mode="sindr", V_margin=0.05)
        vh = solve_hb_lut_nonlinear_opt(sc_est, lut, mode="sindr", V_margin=0.05)
        out["err"][dth] = {
            "t0": evaluate_exact_hb(sc_true, vt, "t0").sindr_db,
            "vol": evaluate_exact_hb(sc_true, vv, "vol").sindr_db,
            "hb": evaluate_exact_hb(sc_true, vh, "hb").sindr_db,
        }
    return out


def run_e3(n_geoms=30, errs=E3_ERRS, name="e3"):
    print(f"[{name}] Blocker-angle CSI on {n_geoms} geometries, errors {errs} ...")
    V_grid = make_v_grid(CELL)
    lut = build_hb_lut(CELL, 0.12, 2.2, n_A=16, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9)  # as exp6 lut_true
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init,
                             initargs=({"lut": lut, "V_grid": V_grid},)) as pool:
        rows = list(pool.map(_e3_worker, [(i, g, errs) for i, g in exp6_geometries(n_geoms)]))
    rows.sort(key=lambda r: r["idx"])

    def table(sub):
        as_ = np.array([r["as"] for r in sub])
        tab = []
        for dth in errs:
            hb = np.array([r["err"][dth]["hb"] for r in sub])
            vol = np.array([r["err"][dth]["vol"] for r in sub])
            t0 = np.array([r["err"][dth]["t0"] for r in sub])
            tab.append({
                "angle_err_deg": dth, "amp_safe_med_db": r2(np.median(as_)), "hb_med_db": r2(np.median(hb)),
                "vol_med_db": r2(np.median(vol)), "theta0_med_db": r2(np.median(t0)),
                "hb_minus_amp_paired_median": boot_median_diff(hb, as_),
                "vol_minus_amp_paired_median": boot_median_diff(vol, as_),
                "frac_geoms_hb_better_than_amp": round(float(np.mean(hb > as_)), 3),
            })
        return tab

    def crossing(tab, key):
        xs = [t["angle_err_deg"] for t in tab]
        ys = [t[key]["point"] for t in tab]
        for k in range(1, len(xs)):
            if ys[k - 1] > 0 >= ys[k]:
                return round(xs[k - 1] + (xs[k] - xs[k - 1]) * ys[k - 1] / (ys[k - 1] - ys[k]), 3)
        return None

    t10, t30 = table(rows[:10]), table(rows)
    out = {
        "scenario": "exp6 CSI geometries (seed 20261127); first 10 identical to run_all exp6; LUT n_A=16",
        "angle_errs_deg": list(errs),
        "first10_geoms": t10, "all_geoms": t30, "n_geometries": n_geoms,
        "paired_crossover_deg_first10_hb": crossing(t10, "hb_minus_amp_paired_median"),
        "paired_crossover_deg_all_hb": crossing(t30, "hb_minus_amp_paired_median"),
        "paired_crossover_deg_all_vol": crossing(t30, "vol_minus_amp_paired_median"),
    }
    for t in t30:
        print(f"  err={t['angle_err_deg']:4.2f}: Amp={t['amp_safe_med_db']:.2f} HB={t['hb_med_db']:.2f} "
              f"Vol={t['vol_med_db']:.2f} | HB-Amp paired {t['hb_minus_amp_paired_median']['point']:+.2f}")
    print(f"  crossover (paired, 30 geoms) HB={out['paired_crossover_deg_all_hb']}  Vol={out['paired_crossover_deg_all_vol']}")
    save(name, out)


# ---------------------------------------------------------------------------
# e4: single-process runtime of every Regime II design method
# ---------------------------------------------------------------------------
def run_e4(n_geoms=20):
    print(f"[e4] Single-process design runtime on {n_geoms} exp3 geometries ...")
    V_grid = make_v_grid(CELL)
    lut = build_hb_lut(CELL, 0.12, 2.2, n_A=20, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9)
    meth = {
        "amp_safe": lambda sc: solve_amplitude_aware_safe(sc, lut, V_margin=0.05),
        "common_phase_opt": lambda sc: solve_common_phase_opt(sc, V_grid, n_theta0=72, hb_lut=lut, V_margin=0.05)[0],
        "linear_acs_safe": lambda sc: solve_linear_acs_safe(sc, lut, V_margin=0.05),
        "volterra_safe": lambda sc: solve_volterra_safe(sc, lut, mode="sindr", V_margin=0.05),
        "hb_lut_sindr": lambda sc: solve_hb_lut_nonlinear_opt(sc, lut, mode="sindr", V_margin=0.05),
    }
    times = {m: [] for m in meth}
    for g in exp3_geometries(100)[:n_geoms]:
        sc = blocker_sc(CELL, *g[1:8])
        for m, fn in meth.items():
            t = time.perf_counter()
            fn(sc)
            times[m].append(1e3 * (time.perf_counter() - t))
    out = {"n_geometries": n_geoms, "note": "single process, 1 BLAS thread, wall clock ms, LUT built once (excluded)",
           "median_ms": {m: r2(np.median(v)) for m, v in times.items()},
           "p90_ms": {m: r2(np.percentile(v, 90)) for m, v in times.items()}}
    print("  median ms:", out["median_ms"])
    save("e4", out)


# ---------------------------------------------------------------------------
# e5: Regime I over 30 random geometries
# ---------------------------------------------------------------------------
def _e5_worker(args):
    idx, g = args
    V_grid = make_v_grid(CELL)
    mk = lambda eirp: make_self_imd3_scenario(  # noqa: E731
        CELL, Nx=16, Ny=16, d_bs=g["d_bs"], bs_theta_deg=g["bs_th"], bs_phi_deg=g["bs_ph"],
        eirp_total_dbm=eirp, d_ue=30.0, ue_theta_deg=g["ue_th"], ue_phi_deg=g["ue_ph"])
    sc = mk(43.0)
    lut = build_hb_lut(CELL, float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl))), n_A=10, V_grid=V_grid)
    v_as = solve_amplitude_aware_safe(sc, lut, V_margin=0.05)
    r_as = evaluate_exact_hb(sc, v_as, "as")
    r_vol = evaluate_exact_hb(sc, solve_volterra_safe(sc, lut, mode="lagrangian", lam_imd=900.0, V_margin=0.05), "vol")
    r_hb = evaluate_exact_hb(sc, solve_hb_lut_nonlinear_opt(sc, lut, mode="lagrangian", lam_imd=900.0, V_margin=0.05), "hb")
    # Equal-RX Amp-Safe: same two-step EIRP back-off as run_all.run_exp2_self_imd3
    d = r_hb.p_sig_dbm - r_as.p_sig_dbm
    r_eq = evaluate_exact_hb(mk(43.0 + d), v_as, "as_eq")
    r_eq = evaluate_exact_hb(mk(43.0 + d + (r_hb.p_sig_dbm - r_eq.p_sig_dbm)), v_as, "as_eq")
    f = lambda r: {"sdr_db": r.sdr_db, "p_sig_dbm": r.p_sig_dbm, "min_vc_total": r.min_vc_total, "min_vc_sampled": r.min_vc_sampled}  # noqa: E731
    return {"idx": idx, "g": g, "amp_safe": f(r_as), "amp_safe_equal_rx": f(r_eq), "volterra_safe": f(r_vol), "hb_lut": f(r_hb)}


def run_e5(n_geoms=30):
    print(f"[e5] Regime I over {n_geoms} random geometries ...")
    rng = np.random.default_rng(20261129)
    geoms = []
    for i in range(n_geoms):
        geoms.append((i, {"d_bs": float(rng.uniform(1.2, 2.0)), "bs_th": float(rng.uniform(-30.0, 30.0)),
                          "bs_ph": float(rng.uniform(-30.0, 30.0)), "ue_th": float(rng.uniform(10.0, 50.0)),
                          "ue_ph": float(rng.uniform(-30.0, 30.0))}))
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as pool:
        rows = list(pool.map(_e5_worker, geoms))
    rows.sort(key=lambda r: r["idx"])
    a = lambda m, k: np.array([r[m][k] for r in rows])  # noqa: E731
    eq_mis = np.abs(a("amp_safe_equal_rx", "p_sig_dbm") - a("hb_lut", "p_sig_dbm"))
    out = {
        "scenario": "Regime I, SMV1231-2.4G, 43 dBm total, d_UE=30 m, random BS/UE angles, d_BS in [1.2,2.0] m, lam=900",
        "n_geometries": n_geoms,
        "median_sdr_db": {m: r2(np.median(a(m, "sdr_db"))) for m in ("amp_safe", "amp_safe_equal_rx", "volterra_safe", "hb_lut")},
        "hb_minus_amp_equal_rx_sdr": boot_median_diff(a("hb_lut", "sdr_db"), a("amp_safe_equal_rx", "sdr_db")),
        "hb_minus_volterra_sdr": boot_median_diff(a("hb_lut", "sdr_db"), a("volterra_safe", "sdr_db")),
        "hb_minus_volterra_psig_db_median": r2(np.median(a("hb_lut", "p_sig_dbm") - a("volterra_safe", "p_sig_dbm"))),
        "hb_minus_amp_psig_db_median": r2(np.median(a("hb_lut", "p_sig_dbm") - a("amp_safe", "p_sig_dbm"))),
        "frac_geoms_hb_better_than_amp_equal_rx": round(float(np.mean(a("hb_lut", "sdr_db") > a("amp_safe_equal_rx", "sdr_db"))), 3),
        "equal_rx_max_mismatch_db": round(float(np.max(eq_mis)), 4),
        "min_vc_sampled_worst_v": {m: round(float(np.min(a(m, "min_vc_sampled"))), 4) for m in ("amp_safe_equal_rx", "volterra_safe", "hb_lut")},
        "min_vc_total_worst_v": {m: round(float(np.min(a(m, "min_vc_total"))), 4) for m in ("amp_safe_equal_rx", "volterra_safe", "hb_lut")},
        "rows": rows,
    }
    print(f"  median SDR {out['median_sdr_db']} | HB-AmpEq {out['hb_minus_amp_equal_rx_sdr']['point']:+.2f} "
          f"[{out['hb_minus_amp_equal_rx_sdr']['ci95_lo']:+.2f},{out['hb_minus_amp_equal_rx_sdr']['ci95_hi']:+.2f}] "
          f"HB-Vol {out['hb_minus_volterra_sdr']['point']:+.2f}  eq mismatch {out['equal_rx_max_mismatch_db']}")
    save("e5", out)


# ---------------------------------------------------------------------------
# Tolerance-aware (corner-robust) safety mask, shared by every method
# ---------------------------------------------------------------------------
def _corner_lut_worker(args):
    c_mult, r_mult, A_min, A_max, n_A, V_grid, df_hz, f1_hz = args
    cell_c = replace(CELL, Cj0=CELL.Cj0 * c_mult, R_eff=CELL.R_eff * r_mult)
    lut_c = build_hb_lut(cell_c, A_min, A_max, n_A=n_A, V_grid=V_grid, df_hz=df_hz, f1_hz=f1_hz, compute_probe=False)
    return lut_c.Vmin_grid, lut_c.valid_grid


def robust_lut(lut_nom, A_min, A_max, n_A, V_grid, df_hz, f1_hz, sigma_c, sigma_r=SIGMA_R, k=3.0, pool=None):
    """Nominal LUT whose V_min table is the minimum over Cj0 x {1, 1 +/- k/2 s, 1 +/- k s} and R x {1 +/- k s_R}.

    Every solver reads its reverse-bias mask from Vmin_grid, so all methods share the same robust mask;
    the Gamma / IMD3 / probe tables stay nominal (the controller still models the nominal cell).
    """
    corners = [(1.0 + a * k * sigma_c, 1.0 + b * k * sigma_r)
               for a in (-1.0, -0.5, 0.0, 0.5, 1.0) for b in (-1.0, 1.0)]
    tasks = [(c, r, A_min, A_max, n_A, V_grid, df_hz, f1_hz) for c, r in corners]
    outs = list(pool.map(_corner_lut_worker, tasks)) if pool is not None else [_corner_lut_worker(t) for t in tasks]
    vmin = np.minimum.reduce([lut_nom.Vmin_grid] + [o[0] for o in outs])
    valid = np.logical_and.reduce([lut_nom.valid_grid] + [o[1] for o in outs])
    return replace(lut_nom, Vmin_grid=vmin, valid_grid=valid)


# ---------------------------------------------------------------------------
# e6: Regime III nominal mask vs sigma-matched robust mask, equal evaluation
# ---------------------------------------------------------------------------
def _e6_worker(args):
    sigma_c, seed, tag = args
    sc = _W_CTX["sc"]
    cells = perturbed_cells(sc.cell, sc.n_elem, sigma_c, SIGMA_R, seed)
    return {m: eval_cells(sc, v, cells) for m, v in _W_CTX["designs"][tag].items()}


def run_e6(n_draws=100, sigmas=(0.02, 0.05)):
    print("[e6] Regime III: nominal vs tolerance-aware mask ...")
    V_grid = make_v_grid(CELL)
    sc = make_victim_nulling_scenario(
        CELL, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0, d_ue=30.0, ue_theta_deg=25.0, ue_phi_deg=0.0,
        d_vic=20.0, vic_theta_deg=-20.0, vic_phi_deg=0.0,
    )
    a_lo, a_hi = float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl)))
    lut = build_hb_lut(CELL, a_lo, a_hi, n_A=10, V_grid=V_grid)

    def designs_for(l):
        return {
            "amp_safe": solve_amplitude_aware_safe(sc, l, V_margin=0.05),
            "volterra_null": solve_volterra_safe(sc, l, mode="constrained_null", max_linear_loss_db=0.25, V_margin=0.05),
            "hb_lut_null": solve_hb_lut_nonlinear_opt(sc, l, mode="constrained_null", max_linear_loss_db=0.25, V_margin=0.05),
        }

    out = {"scenario": "exp4 victim nulling, SMV1231-2.4G", "n_draws": n_draws, "sigma_r": SIGMA_R,
           "robust_mask": "V_min table = min over Cj0 x {1, 1+-1.5s, 1+-3s}, R x {1+-3 s_R}", "cases": {}}
    designs = {"nominal_mask": designs_for(lut)}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as pool:
        for s in sigmas:
            designs[f"robust_{int(round(s * 100))}"] = designs_for(robust_lut(lut, a_lo, a_hi, 10, V_grid, 2.0e6, None, s, pool=pool))
    nominal_eval = {tag: {m: eval_cells(sc, v, nominal_cells(sc)) for m, v in d.items()} for tag, d in designs.items()}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init,
                             initargs=({"sc": sc, "designs": designs},)) as pool:
        for i_s, s in enumerate(sigmas):
            for tag in ("nominal_mask", f"robust_{int(round(s * 100))}"):
                rows = list(pool.map(_e6_worker, [(s, 61000 + 1000 * i_s + j, tag) for j in range(n_draws)]))
                imd = {m: np.array([r[m]["p_imd_dbm"] for r in rows]) for m in rows[0]}
                ue = {m: np.array([r[m]["p_sig_dbm"] for r in rows]) for m in rows[0]}
                ms = {m: np.array([r[m]["min_vc_sampled"] for r in rows]) for m in rows[0]}
                key = f"sigmaC_{int(round(s * 100))}pct__{tag}"
                out["cases"][key] = {
                    "nominal_cell": {m: {"imd_dbm": r2(nominal_eval[tag][m]["p_imd_dbm"]), "ue_dbm": r2(nominal_eval[tag][m]["p_sig_dbm"]),
                                         "min_vc_sampled": round(nominal_eval[tag][m]["min_vc_sampled"], 4)} for m in imd},
                    "imd_median_dbm": {m: r2(np.median(imd[m])) for m in imd},
                    "imd_p90_dbm": {m: r2(np.percentile(imd[m], 90)) for m in imd},
                    "ue_median_dbm": {m: r2(np.median(ue[m])) for m in imd},
                    "frac_draws_negative_sampled": {m: round(float(np.mean(ms[m] < 0.0)), 4) for m in imd},
                    "min_vc_sampled_worst_v": {m: round(float(np.min(ms[m])), 4) for m in imd},
                    "hb_vs_amp_paired_suppression": boot_median_diff(imd["amp_safe"], imd["hb_lut_null"]),
                    "hb_vs_volterra_paired_suppression": boot_median_diff(imd["volterra_null"], imd["hb_lut_null"]),
                    "volterra_vs_amp_paired_suppression": boot_median_diff(imd["amp_safe"], imd["volterra_null"]),
                }
                c = out["cases"][key]
                print(f"  {key}: IMD med {c['imd_median_dbm']} | neg frac {c['frac_draws_negative_sampled']} | "
                      f"HB vs Amp {c['hb_vs_amp_paired_suppression']['point']:+.2f} | nominal-cell {c['nominal_cell']}")
    save("e6", out)


# ---------------------------------------------------------------------------
# e7: Regime II nominal mask vs sigma-matched robust mask (reduced e2; one geometry per task)
# ---------------------------------------------------------------------------
E7_METHODS = ("amp_safe", "volterra_safe", "hb_lut_sindr")


def _e7_worker(args):
    import faulthandler
    faulthandler.enable(open(os.path.join(ROOT, "results", f"o4_e7_fault_{os.getpid()}.txt"), "a"))
    idx, geom, n_draws, sigmas = args
    luts = _W_CTX["luts"]
    sc = blocker_sc(CELL, *geom)
    out = {"idx": idx, "cases": {}, "error": None}
    try:
        designs = {}
        for tag, l in luts.items():
            designs[tag] = {
                "amp_safe": solve_amplitude_aware_safe(sc, l, V_margin=0.05),
                "volterra_safe": solve_volterra_safe(sc, l, mode="sindr", V_margin=0.05),
                "hb_lut_sindr": solve_hb_lut_nonlinear_opt(sc, l, mode="sindr", V_margin=0.05),
            }
        out["nominal_cell"] = {tag: {m: eval_cells(sc, v, nominal_cells(sc)) for m, v in d.items()} for tag, d in designs.items()}
        for i_s, s in enumerate(sigmas):
            for tag in ("nominal_mask", f"robust_{int(round(s * 100))}"):
                rows = []
                for j in range(n_draws):
                    cells = perturbed_cells(CELL, sc.n_elem, s, SIGMA_R, 72000 + 10000 * i_s + 100 * idx + j)
                    rows.append({m: eval_cells(sc, v, cells) for m, v in designs[tag].items()})
                out["cases"][f"{s}|{tag}"] = rows
    except Exception as exc:  # recorded, never silently dropped
        out["error"] = f"{type(exc).__name__}: {exc}"
    path = os.path.join(ROOT, "results", "o4_e7_parts", f"g{idx:03d}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return idx, out["error"]


def run_e7(n_geoms=30, n_draws=8, sigmas=(0.02, 0.05)):
    print(f"[e7] Regime II nominal vs robust mask: {n_geoms} geometries x {n_draws} draws ...")
    os.makedirs(os.path.join(ROOT, "results", "o4_e7_parts"), exist_ok=True)
    V_grid = make_v_grid(CELL)
    lut = build_hb_lut(CELL, 0.12, 2.2, n_A=20, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9)
    luts = {"nominal_mask": lut}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as pool:
        for s in sigmas:
            luts[f"robust_{int(round(s * 100))}"] = robust_lut(lut, 0.12, 2.2, 20, V_grid, 25.0e6, 2.425e9, s, pool=pool)
    geoms = [(g[0], g[1:8]) for g in exp3_geometries(100)[:n_geoms]]
    done = {int(f[1:4]) for f in os.listdir(os.path.join(ROOT, "results", "o4_e7_parts")) if f.startswith("g")}
    todo = [(i, g, n_draws, sigmas) for i, g in geoms if i not in done]
    print(f"  {len(done)} geometries already done, {len(todo)} to run")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init, initargs=({"luts": luts},)) as pool:
        for idx, err in pool.map(_e7_worker, todo):
            print(f"  geom {idx:3d} {'ERROR ' + err if err else 'ok'}  t={time.time() - t0:.0f}s", flush=True)
    summarize_e7(n_geoms, sigmas)


def summarize_e7(n_geoms=30, sigmas=(0.02, 0.05)):
    parts = []
    for i in range(n_geoms):
        p = os.path.join(ROOT, "results", "o4_e7_parts", f"g{i:03d}.json")
        if os.path.exists(p):
            parts.append(json.load(open(p, encoding="utf-8")))
    ok = [p for p in parts if p["error"] is None]
    out = {"scenario": "exp3 Regime II geometries 0..n-1 (seed 20261126), SMV1231-2.4G, ACS=45 dB",
           "n_geometries_ok": len(ok), "errors": {p["idx"]: p["error"] for p in parts if p["error"]},
           "robust_mask": "V_min table = min over Cj0 x {1, 1+-1.5s, 1+-3s}, R x {1+-3 s_R}", "nominal_cell": {}, "cases": {}}
    for tag in ok[0]["nominal_cell"]:
        sv = {m: np.array([p["nominal_cell"][tag][m]["sindr_db"] for p in ok]) for m in E7_METHODS}
        out["nominal_cell"][tag] = {
            "median_sindr_db": {m: r2(np.median(sv[m])) for m in E7_METHODS},
            "hb_minus_amp": boot_median_diff(sv["hb_lut_sindr"], sv["amp_safe"]),
            "hb_minus_volterra": boot_median_diff(sv["hb_lut_sindr"], sv["volterra_safe"]),
            "min_vc_sampled_worst_v": {m: round(float(min(p["nominal_cell"][tag][m]["min_vc_sampled"] for p in ok)), 4) for m in E7_METHODS},
        }
    for key in ok[0]["cases"]:
        g_med = {m: np.array([np.median([d[m]["sindr_db"] for d in p["cases"][key]]) for p in ok]) for m in E7_METHODS}
        ms = {m: np.array([d[m]["min_vc_sampled"] for p in ok for d in p["cases"][key]]) for m in E7_METHODS}
        allv = {m: np.array([d[m]["sindr_db"] for p in ok for d in p["cases"][key]]) for m in E7_METHODS}
        out["cases"][key] = {
            "pooled_median_sindr_db": {m: r2(np.median(allv[m])) for m in E7_METHODS},
            "hb_minus_amp_geom_median": boot_median_diff(g_med["hb_lut_sindr"], g_med["amp_safe"]),
            "hb_minus_volterra_geom_median": boot_median_diff(g_med["hb_lut_sindr"], g_med["volterra_safe"]),
            "volterra_minus_amp_geom_median": boot_median_diff(g_med["volterra_safe"], g_med["amp_safe"]),
            "frac_draws_negative_sampled": {m: round(float(np.mean(ms[m] < 0.0)), 4) for m in E7_METHODS},
            "min_vc_sampled_worst_v": {m: round(float(np.min(ms[m])), 4) for m in E7_METHODS},
        }
        c = out["cases"][key]
        print(f"  {key}: med {c['pooled_median_sindr_db']} | HB-Amp {c['hb_minus_amp_geom_median']['point']:+.2f} "
              f"[{c['hb_minus_amp_geom_median']['ci95_lo']:+.2f},{c['hb_minus_amp_geom_median']['ci95_hi']:+.2f}] | neg {c['frac_draws_negative_sampled']}")
    save("e7", out)


# ---------------------------------------------------------------------------
# e8: Regime I hero geometry, nominal vs robust mask under spreads
# ---------------------------------------------------------------------------
def run_e8(n_draws=100, sigmas=(0.02, 0.05)):
    print("[e8] Regime I hero: nominal vs tolerance-aware mask ...")
    V_grid = make_v_grid(CELL)
    sc = make_self_imd3_scenario(CELL, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=43.0, d_ue=30.0)
    a_lo, a_hi = float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl)))
    lut = build_hb_lut(CELL, a_lo, a_hi, n_A=10, V_grid=V_grid)

    def designs_for(l):
        return {
            "amp_safe": solve_amplitude_aware_safe(sc, l, V_margin=0.05),
            "volterra_safe": solve_volterra_safe(sc, l, mode="lagrangian", lam_imd=900.0, V_margin=0.05),
            "hb_lut": solve_hb_lut_nonlinear_opt(sc, l, mode="lagrangian", lam_imd=900.0, V_margin=0.05),
        }

    designs = {"nominal_mask": designs_for(lut)}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as pool:
        for s in sigmas:
            designs[f"robust_{int(round(s * 100))}"] = designs_for(robust_lut(lut, a_lo, a_hi, 10, V_grid, 2.0e6, None, s, pool=pool))
    out = {"scenario": "exp2 Regime I hero, SMV1231-2.4G, 43 dBm, lam=900", "n_draws": n_draws, "sigma_r": SIGMA_R,
           "nominal_cell": {tag: {m: {k: round(v, 3) for k, v in eval_cells(sc, vb, nominal_cells(sc)).items()} for m, vb in d.items()}
                            for tag, d in designs.items()},
           "cases": {}}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init,
                             initargs=({"sc": sc, "designs": designs},)) as pool:
        for i_s, s in enumerate(sigmas):
            for tag in ("nominal_mask", f"robust_{int(round(s * 100))}"):
                rows = list(pool.map(_e6_worker, [(s, 81000 + 1000 * i_s + j, tag) for j in range(n_draws)]))
                sdr = {m: np.array([r[m]["sdr_db"] for r in rows]) for m in rows[0]}
                sig = {m: np.array([r[m]["p_sig_dbm"] for r in rows]) for m in rows[0]}
                ms = {m: np.array([r[m]["min_vc_sampled"] for r in rows]) for m in rows[0]}
                key = f"sigmaC_{int(round(s * 100))}pct__{tag}"
                out["cases"][key] = {
                    "sdr_median_db": {m: r2(np.median(sdr[m])) for m in sdr},
                    "p_sig_median_dbm": {m: r2(np.median(sig[m])) for m in sdr},
                    "frac_draws_negative_sampled": {m: round(float(np.mean(ms[m] < 0.0)), 4) for m in sdr},
                    "min_vc_sampled_worst_v": {m: round(float(np.min(ms[m])), 4) for m in sdr},
                    "hb_minus_amp_sdr": boot_median_diff(sdr["hb_lut"], sdr["amp_safe"]),
                    "hb_minus_volterra_sdr": boot_median_diff(sdr["hb_lut"], sdr["volterra_safe"]),
                }
                c = out["cases"][key]
                print(f"  {key}: SDR {c['sdr_median_db']} Psig {c['p_sig_median_dbm']} neg {c['frac_draws_negative_sampled']}")
    print("  nominal-cell:", {t: {m: (v["sdr_db"], v["p_sig_dbm"], v["min_vc_sampled"]) for m, v in d.items()} for t, d in out["nominal_cell"].items()})
    save("e8", out)


def _e8b_worker(args):
    sigma_c, seed = args
    sc, sc_eq, d = _W_CTX["sc"], _W_CTX["sc_eq"], _W_CTX["designs"]
    cells = perturbed_cells(sc.cell, sc.n_elem, sigma_c, SIGMA_R, seed)
    return {"hb_lut": eval_cells(sc, d["hb_lut"], cells), "amp_safe_equal_rx": eval_cells(sc_eq, d["amp_safe"], cells)}


def run_e8b(n_draws=100, sigmas=(0.02, 0.05)):
    """Regime I hero with the sigma-matched robust mask: HB-LUT vs Equal-RX Amp-Safe on the same draws (e8 seeds)."""
    print("[e8b] Regime I hero, robust mask, Equal-RX ...")
    V_grid = make_v_grid(CELL)
    mk = lambda eirp: make_self_imd3_scenario(CELL, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=eirp, d_ue=30.0)  # noqa: E731
    sc = mk(43.0)
    a_lo, a_hi = float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl)))
    lut = build_hb_lut(CELL, a_lo, a_hi, n_A=10, V_grid=V_grid)
    out = {"scenario": "Regime I hero, robust mask, Amp-Safe at backed-off EIRP so nominal-cell P_sig equals HB-LUT",
           "n_draws": n_draws, "cases": {}}
    for i_s, s in enumerate(sigmas):
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as pool:
            lr = robust_lut(lut, a_lo, a_hi, 10, V_grid, 2.0e6, None, s, pool=pool)
        d = {"amp_safe": solve_amplitude_aware_safe(sc, lr, V_margin=0.05),
             "hb_lut": solve_hb_lut_nonlinear_opt(sc, lr, mode="lagrangian", lam_imd=900.0, V_margin=0.05)}
        r_hb = evaluate_exact_hb(sc, d["hb_lut"], "hb")
        r_as = evaluate_exact_hb(sc, d["amp_safe"], "as")
        delta = r_hb.p_sig_dbm - r_as.p_sig_dbm
        r_eq = evaluate_exact_hb(mk(43.0 + delta), d["amp_safe"], "as_eq")
        eirp_eq = 43.0 + delta + (r_hb.p_sig_dbm - r_eq.p_sig_dbm)
        sc_eq = mk(eirp_eq)
        r_eq = evaluate_exact_hb(sc_eq, d["amp_safe"], "as_eq")
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init,
                                 initargs=({"sc": sc, "sc_eq": sc_eq, "designs": d},)) as pool:
            rows = list(pool.map(_e8b_worker, [(s, 81000 + 1000 * i_s + j) for j in range(n_draws)]))
        sdr = {m: np.array([r[m]["sdr_db"] for r in rows]) for m in rows[0]}
        sig = {m: np.array([r[m]["p_sig_dbm"] for r in rows]) for m in rows[0]}
        ms = {m: np.array([r[m]["min_vc_sampled"] for r in rows]) for m in rows[0]}
        key = f"sigmaC_{int(round(s * 100))}pct__robust_{int(round(s * 100))}"
        out["cases"][key] = {
            "eirp_equal_rx_dbm": round(eirp_eq, 3),
            "nominal_cell": {"hb_sdr": r2(r_hb.sdr_db), "hb_psig": r2(r_hb.p_sig_dbm), "amp_eq_sdr": r2(r_eq.sdr_db), "amp_eq_psig": r2(r_eq.p_sig_dbm)},
            "sdr_median_db": {m: r2(np.median(sdr[m])) for m in sdr},
            "p_sig_median_dbm": {m: r2(np.median(sig[m])) for m in sdr},
            "frac_draws_negative_sampled": {m: round(float(np.mean(ms[m] < 0.0)), 4) for m in sdr},
            "hb_minus_amp_equal_rx_sdr": boot_median_diff(sdr["hb_lut"], sdr["amp_safe_equal_rx"]),
        }
        c = out["cases"][key]
        print(f"  {key}: nominal {c['nominal_cell']} | spread SDR {c['sdr_median_db']} Psig {c['p_sig_median_dbm']} "
              f"| HB-AmpEq {c['hb_minus_amp_equal_rx_sdr']['point']:+.2f} neg {c['frac_draws_negative_sampled']}")
    save("e8b", out)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["e1", "e3", "e3b", "e5", "e6", "e7", "e8", "e8b", "e4"]
    fns = {"e1": run_e1, "e2": run_e2, "e3": run_e3, "e4": run_e4, "e5": run_e5, "e6": run_e6, "e7": run_e7,
           "e7sum": summarize_e7, "e8": run_e8, "e8b": run_e8b,
           "e3b": lambda: run_e3(30, (2.5, 3.0, 4.0, 6.0), "e3b")}
    for t in todo:
        t_s = time.time()
        fns[t]()
        print(f"[{t}] done in {time.time() - t_s:.1f}s", flush=True)
