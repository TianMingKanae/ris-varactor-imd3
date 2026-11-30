"""A3 additive raw-evidence companion for O4 11-27 robustness supplement.

Addresses Codex-C bounded review findings C1-C4 without modifying any frozen
results, src/, tests/, run_all.py, o4_robustness_1127.py, or O4's existing JSONs.

Usage:
  python -B -u -X utf8 ^
    experiments/a3_robustness_1127_raw.py e7audit e1 e6 e8 e8b e3_e3b
  python -B -u -X utf8 ^
    experiments/a3_robustness_1127_raw.py e4
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.circuit import build_hb_lut, solve_hb_two_tone  # noqa: E402
from src.channel import make_self_imd3_scenario, make_victim_nulling_scenario  # noqa: E402
from src.solvers import (  # noqa: E402
    _combined_safe_lut_tables,
    evaluate_exact_hb,
    solve_amplitude_aware_safe,
    solve_common_phase_opt,
    solve_hb_lut_nonlinear_opt,
    solve_linear_acs_safe,
    solve_linear_phase_safe,
    solve_volterra_safe,
)
from experiments.run_all import _worker_init, _W_CTX, make_v_grid  # noqa: E402
from experiments.o4_robustness_1127 import (  # noqa: E402
    CELL,
    E1_METHODS,
    E3_ERRS,
    E7_METHODS,
    SIGMA_R,
    blocker_sc,
    boot_median_diff,
    exp3_geometries,
    exp6_geometries,
    nominal_cells,
    perturbed_cells,
    r2,
    robust_lut,
)

RAW_DIR = os.path.join(ROOT, "results", "a3_robustness_1127_raw")
N_WORKERS = int(os.environ.get("O4_WORKERS", "12"))
ALL_CSI_ERRS = tuple(sorted(set(E3_ERRS) | {2.5, 3.0, 4.0, 6.0}))


def ensure_raw_dir() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)


def save_raw_json(filename: str, obj: dict) -> str:
    ensure_raw_dir()
    path = os.path.join(RAW_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    print(f"  saved {os.path.relpath(path, ROOT)}")
    return path


def load_o4_json(name: str) -> dict:
    path = os.path.join(ROOT, "results", f"o4_robustness_1127_{name}.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def eval_cells_full(sc, v_bias: np.ndarray, cells, fail_closed: bool = True) -> dict:
    """evaluate_exact_hb over per-element cells, recording passivity & residual diagnostics."""
    is_blk = sc.regime == "blocker_coexistence"
    has_blk = is_blk and (sc.h_ue_blk1 is not None) and (sc.h_ue_blk2 is not None)
    ph = sc.imd_drive_phase_factor
    sig = imd = img = b1 = b2 = 0.0j
    min_vc = min_samp = 1e9
    max_pass = 0.0
    max_res = 0.0
    n_fail = 0
    for n in range(sc.n_elem):
        v_n = float(v_bias[n])
        a_nl = abs(sc.A_nl[n])
        try:
            hb = solve_hb_two_tone(
                cells[n],
                v_n,
                a_nl,
                df_hz=sc.df_hz,
                f1_hz=sc.freq_nl1_hz,
                n_harm=9,
                grid_n=25,
                compute_probe=is_blk,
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
            min_vc = min(min_vc, float(hb.min_vc_total))
            min_samp = min(min_samp, float(hb.min_vc_sampled))
            max_pass = max(max_pass, float(hb.passivity_ratio))
            max_res = max(max_res, float(hb.residual))
        except Exception as exc:
            n_fail += 1
            if fail_closed:
                raise RuntimeError(
                    f"HB failed (fail-closed) at elem={n}, V={v_n:.4f}V, |A|={a_nl:.4f}V: {exc}"
                ) from exc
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
        "max_passivity_ratio": float(max_pass),
        "max_residual": float(max_res),
        "n_hb_failures": int(n_fail),
    }


def check_mask_membership(sc, lut, v_bias: np.ndarray, V_margin: float = 0.05) -> dict:
    """Check if every chosen bias lies on an admitted safe_mask grid node of lut."""
    _, _, safe_mask = _combined_safe_lut_tables(sc, lut, V_margin=V_margin)
    v_grid = lut.V_grid
    outside = []
    for n in range(sc.n_elem):
        vn = float(v_bias[n])
        k = int(np.argmin(np.abs(v_grid - vn)))
        if abs(float(v_grid[k]) - vn) > 1e-9 or not bool(safe_mask[n, k]):
            outside.append({"elem": n, "v_bias": vn, "nearest_grid": float(v_grid[k]), "mask_at_nearest": bool(safe_mask[n, k])})
    return {
        "n_elem": int(sc.n_elem),
        "n_outside_mask": int(len(outside)),
        "all_in_mask": bool(len(outside) == 0),
        "outside_details": outside,
    }


def voltage_margin_summary(rows_for_method: list[dict], margin: float = 0.05) -> dict:
    """Compute both sampled and certified voltage violation counts/fractions and solver diagnostics."""
    samp = np.array([r["min_vc_sampled"] for r in rows_for_method], dtype=float)
    cert = np.array([r["min_vc_total"] for r in rows_for_method], dtype=float)
    out = {
        "n_total": int(len(rows_for_method)),
        "n_sampled_neg": int(np.sum(samp < 0.0)),
        "frac_sampled_neg": float(np.mean(samp < 0.0)),
        "n_cert_neg": int(np.sum(cert < 0.0)),
        "frac_cert_neg": float(np.mean(cert < 0.0)),
        "n_sampled_lt_margin": int(np.sum(samp < margin)),
        "frac_sampled_lt_margin": float(np.mean(samp < margin)),
        "n_cert_lt_margin": int(np.sum(cert < margin)),
        "frac_cert_lt_margin": float(np.mean(cert < margin)),
        "min_vc_sampled_worst_v": float(np.min(samp)),
        "min_vc_total_worst_v": float(np.min(cert)),
    }
    if "max_passivity_ratio" in rows_for_method[0]:
        out["max_passivity_ratio"] = float(max(r["max_passivity_ratio"] for r in rows_for_method))
    if "max_residual" in rows_for_method[0]:
        out["max_residual"] = float(max(r["max_residual"] for r in rows_for_method))
    if "n_hb_failures" in rows_for_method[0]:
        out["total_hb_failures"] = int(sum(r["n_hb_failures"] for r in rows_for_method))
    return out


# ---------------------------------------------------------------------------
# e7audit: read-only audit of existing results/o4_e7_parts/g000..g029.json
# ---------------------------------------------------------------------------
def run_e7audit(n_geoms: int = 30, margin: float = 0.05) -> None:
    print("[e7audit] Auditing results/o4_e7_parts/g000..g029.json ...")
    parts = [json.load(open(os.path.join(ROOT, "results", "o4_e7_parts", f"g{i:03d}.json"), encoding="utf-8")) for i in range(n_geoms)]
    o4_e7 = load_o4_json("e7")
    max_diff = 0.0

    nom_summary = {}
    for tag in parts[0]["nominal_cell"]:
        nom_summary[tag] = {}
        sv = {m: np.array([p["nominal_cell"][tag][m]["sindr_db"] for p in parts]) for m in E7_METHODS}
        for m in E7_METHODS:
            rows_m = [p["nominal_cell"][tag][m] for p in parts]
            nom_summary[tag][m] = voltage_margin_summary(rows_m, margin=margin)
            max_diff = max(max_diff, abs(r2(np.median(sv[m])) - o4_e7["nominal_cell"][tag]["median_sindr_db"][m]))
        for cname, a_k, b_k in (("hb_minus_amp", "hb_lut_sindr", "amp_safe"), ("hb_minus_volterra", "hb_lut_sindr", "volterra_safe")):
            ci = boot_median_diff(sv[a_k], sv[b_k])
            nom_summary[tag][cname] = ci
            for k in ("point", "ci95_lo", "ci95_hi"):
                max_diff = max(max_diff, abs(ci[k] - o4_e7["nominal_cell"][tag][cname][k]))

    case_summary = {}
    for case_key in parts[0]["cases"]:
        case_summary[case_key] = {"per_method_voltage": {}, "paired_boot": {}}
        g_med = {m: np.array([np.median([d[m]["sindr_db"] for d in p["cases"][case_key]]) for p in parts]) for m in E7_METHODS}
        for m in E7_METHODS:
            flat_rows = []
            for p in parts:
                for draw_idx, d in enumerate(p["cases"][case_key]):
                    flat_rows.append((p["idx"], draw_idx, d[m]))
            v_sum = voltage_margin_summary([x[2] for x in flat_rows], margin=margin)
            worst_cert_item = min(flat_rows, key=lambda x: x[2]["min_vc_total"])
            worst_samp_item = min(flat_rows, key=lambda x: x[2]["min_vc_sampled"])
            v_sum["worst_cert_draw"] = {
                "geom_idx": worst_cert_item[0],
                "draw_idx": worst_cert_item[1],
                "min_vc_total": worst_cert_item[2]["min_vc_total"],
                "min_vc_sampled": worst_cert_item[2]["min_vc_sampled"],
            }
            v_sum["worst_sampled_draw"] = {
                "geom_idx": worst_samp_item[0],
                "draw_idx": worst_samp_item[1],
                "min_vc_total": worst_samp_item[2]["min_vc_total"],
                "min_vc_sampled": worst_samp_item[2]["min_vc_sampled"],
            }
            case_summary[case_key]["per_method_voltage"][m] = v_sum
        for cname, a_k, b_k in (
            ("hb_minus_amp_geom_median", "hb_lut_sindr", "amp_safe"),
            ("hb_minus_volterra_geom_median", "hb_lut_sindr", "volterra_safe"),
            ("volterra_minus_amp_geom_median", "volterra_safe", "amp_safe"),
        ):
            ci = boot_median_diff(g_med[a_k], g_med[b_k])
            case_summary[case_key]["paired_boot"][cname] = ci
            for k in ("point", "ci95_lo", "ci95_hi"):
                max_diff = max(max_diff, abs(ci[k] - o4_e7["cases"][case_key][cname][k]))

    assert max_diff <= 1e-12, f"e7 audit mismatch: {max_diff}"
    out = {
        "source": "results/o4_e7_parts/g000..g029.json (30 geometries x 8 shared draws = 240 draws/case)",
        "margin_v": margin,
        "parity_max_abs_err_vs_o4_e7": float(max_diff),
        "nominal_cell_30geoms": nom_summary,
        "cases": case_summary,
    }
    print(f"  e7 parity max_abs_err = {max_diff:.3e}")
    save_raw_json("e7_audit.json", out)


# ---------------------------------------------------------------------------
# e1: Regime III equal-evaluator tolerance (with full per-draw rows & voltage)
# ---------------------------------------------------------------------------
def _e1_worker_full(args):
    sigma_c, seed, draw_idx = args
    sc = _W_CTX["sc"]
    cells = perturbed_cells(sc.cell, sc.n_elem, sigma_c, SIGMA_R, seed)
    return {
        "draw_idx": draw_idx,
        "seed": seed,
        "metrics": {m: eval_cells_full(sc, _W_CTX["designs"][m], cells) for m in E1_METHODS},
    }


def run_e1_raw(n_draws: int = 100) -> None:
    print("[e1_raw] Regime III equal-evaluator raw draws & diagnostics ...")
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
    mask_check = {m: check_mask_membership(sc, lut, v, V_margin=0.05) for m, v in designs.items()}
    nominal = {m: eval_cells_full(sc, designs[m], nominal_cells(sc)) for m in E1_METHODS}
    o4_e1 = load_o4_json("e1")
    max_diff = 0.0
    for m in E1_METHODS:
        for k in ("p_sig_dbm", "p_imd_dbm", "sdr_db", "sindr_db", "min_vc_total", "min_vc_sampled"):
            max_diff = max(max_diff, abs(round(nominal[m][k], 4) - o4_e1["nominal"][m][k]))

    spreads = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init, initargs=({"sc": sc, "designs": designs},)) as pool:
        for i_s, sig_c in enumerate((0.02, 0.05, 0.10)):
            tasks = [(sig_c, 31000 + 1000 * i_s + j, j) for j in range(n_draws)]
            rows = list(pool.map(_e1_worker_full, tasks))
            imd = {m: np.array([r["metrics"][m]["p_imd_dbm"] for r in rows]) for m in E1_METHODS}
            paired = {
                "hb_vs_amp_safe": boot_median_diff(imd["amp_safe"], imd["hb_lut_null"]),
                "hb_vs_volterra_null": boot_median_diff(imd["volterra_null"], imd["hb_lut_null"]),
                "hb_vs_linear_safe": boot_median_diff(imd["linear_safe"], imd["hb_lut_null"]),
                "volterra_vs_amp_safe": boot_median_diff(imd["amp_safe"], imd["volterra_null"]),
            }
            key = f"sigmaC_{int(round(sig_c * 100))}pct"
            for cname, ci in paired.items():
                for k in ("point", "ci95_lo", "ci95_hi"):
                    max_diff = max(max_diff, abs(ci[k] - o4_e1["spreads"][key]["paired_suppression_db"][cname][k]))
            for m in E1_METHODS:
                max_diff = max(max_diff, abs(r2(np.median(imd[m])) - o4_e1["spreads"][key]["per_method"][m]["imd_median_dbm"]))
            spreads[key] = {
                "sigma_c": sig_c,
                "voltage_summary": {m: voltage_margin_summary([r["metrics"][m] for r in rows]) for m in E1_METHODS},
                "paired_suppression_db": paired,
                "rows": rows,
            }

    assert max_diff <= 1e-12, f"e1 raw parity mismatch: {max_diff}"
    print(f"  e1 parity max_abs_err = {max_diff:.3e}")
    save_raw_json(
        "e1_raw.json",
        {
            "scenario": o4_e1["scenario"],
            "sigma_r": SIGMA_R,
            "n_draws": n_draws,
            "draw_seed_base": 31000,
            "parity_max_abs_err_vs_o4_e1": float(max_diff),
            "mask_membership": mask_check,
            "designs_v_bias": {m: [float(x) for x in designs[m]] for m in E1_METHODS},
            "nominal": nominal,
            "spreads": spreads,
        },
    )


# ---------------------------------------------------------------------------
# e6: Regime III nominal vs TA mask (full per-draw rows & diagnostics)
# ---------------------------------------------------------------------------
def _e6_worker_full(args):
    sigma_c, seed, tag, draw_idx = args
    sc = _W_CTX["sc"]
    cells = perturbed_cells(sc.cell, sc.n_elem, sigma_c, SIGMA_R, seed)
    return {
        "draw_idx": draw_idx,
        "seed": seed,
        "sigma_c": sigma_c,
        "mask_tag": tag,
        "metrics": {m: eval_cells_full(sc, v, cells) for m, v in _W_CTX["designs"][tag].items()},
    }


def run_e6_raw(n_draws: int = 100, sigmas=(0.02, 0.05)) -> None:
    print("[e6_raw] Regime III nominal vs TA mask raw draws & diagnostics ...")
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

    luts = {"nominal_mask": lut}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as pool:
        for s in sigmas:
            luts[f"robust_{int(round(s * 100))}"] = robust_lut(lut, a_lo, a_hi, 10, V_grid, 2.0e6, None, s, pool=pool)
    designs = {tag: designs_for(l) for tag, l in luts.items()}
    mask_check = {tag: {m: check_mask_membership(sc, luts[tag], v, V_margin=0.05) for m, v in d.items()} for tag, d in designs.items()}
    nom_eval = {tag: {m: eval_cells_full(sc, v, nominal_cells(sc)) for m, v in d.items()} for tag, d in designs.items()}

    o4_e6 = load_o4_json("e6")
    max_diff = 0.0
    cases = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init, initargs=({"sc": sc, "designs": designs},)) as pool:
        for i_s, s in enumerate(sigmas):
            for tag in ("nominal_mask", f"robust_{int(round(s * 100))}"):
                tasks = [(s, 61000 + 1000 * i_s + j, tag, j) for j in range(n_draws)]
                rows = list(pool.map(_e6_worker_full, tasks))
                methods = list(rows[0]["metrics"].keys())
                imd = {m: np.array([r["metrics"][m]["p_imd_dbm"] for r in rows]) for m in methods}
                ue = {m: np.array([r["metrics"][m]["p_sig_dbm"] for r in rows]) for m in methods}
                paired = {
                    "hb_vs_amp_paired_suppression": boot_median_diff(imd["amp_safe"], imd["hb_lut_null"]),
                    "hb_vs_volterra_paired_suppression": boot_median_diff(imd["volterra_null"], imd["hb_lut_null"]),
                    "volterra_vs_amp_paired_suppression": boot_median_diff(imd["amp_safe"], imd["volterra_null"]),
                }
                key = f"sigmaC_{int(round(s * 100))}pct__{tag}"
                for cname, ci in paired.items():
                    for k in ("point", "ci95_lo", "ci95_hi"):
                        max_diff = max(max_diff, abs(ci[k] - o4_e6["cases"][key][cname][k]))
                for m in methods:
                    max_diff = max(max_diff, abs(r2(np.median(imd[m])) - o4_e6["cases"][key]["imd_median_dbm"][m]))
                cases[key] = {
                    "nominal_cell": nom_eval[tag],
                    "imd_median_dbm": {m: float(np.median(imd[m])) for m in methods},
                    "imd_p90_dbm": {m: float(np.percentile(imd[m], 90)) for m in methods},
                    "ue_median_dbm": {m: float(np.median(ue[m])) for m in methods},
                    "voltage_summary": {m: voltage_margin_summary([r["metrics"][m] for r in rows]) for m in methods},
                    **paired,
                    "rows": rows,
                }

    assert max_diff <= 1e-12, f"e6 raw parity mismatch: {max_diff}"
    print(f"  e6 parity max_abs_err = {max_diff:.3e}")
    save_raw_json(
        "e6_raw.json",
        {
            "scenario": o4_e6["scenario"],
            "n_draws": n_draws,
            "sigma_r": SIGMA_R,
            "parity_max_abs_err_vs_o4_e6": float(max_diff),
            "mask_membership": mask_check,
            "designs_v_bias": {tag: {m: [float(x) for x in v] for m, v in d.items()} for tag, d in designs.items()},
            "cases": cases,
        },
    )


# ---------------------------------------------------------------------------
# e8 & e8b: Regime I hero nominal vs TA mask + Equal-RX (full per-draw rows)
# ---------------------------------------------------------------------------
def run_e8_raw(n_draws: int = 100, sigmas=(0.02, 0.05)) -> None:
    print("[e8_raw] Regime I hero nominal vs TA mask raw draws & diagnostics ...")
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

    luts = {"nominal_mask": lut}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as pool:
        for s in sigmas:
            luts[f"robust_{int(round(s * 100))}"] = robust_lut(lut, a_lo, a_hi, 10, V_grid, 2.0e6, None, s, pool=pool)
    designs = {tag: designs_for(l) for tag, l in luts.items()}
    mask_check = {tag: {m: check_mask_membership(sc, luts[tag], v, V_margin=0.05) for m, v in d.items()} for tag, d in designs.items()}
    nom_eval = {tag: {m: eval_cells_full(sc, v, nominal_cells(sc)) for m, v in d.items()} for tag, d in designs.items()}

    o4_e8 = load_o4_json("e8")
    max_diff = 0.0
    cases = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init, initargs=({"sc": sc, "designs": designs},)) as pool:
        for i_s, s in enumerate(sigmas):
            for tag in ("nominal_mask", f"robust_{int(round(s * 100))}"):
                tasks = [(s, 81000 + 1000 * i_s + j, tag, j) for j in range(n_draws)]
                rows = list(pool.map(_e6_worker_full, tasks))
                methods = list(rows[0]["metrics"].keys())
                sdr = {m: np.array([r["metrics"][m]["sdr_db"] for r in rows]) for m in methods}
                sig = {m: np.array([r["metrics"][m]["p_sig_dbm"] for r in rows]) for m in methods}
                paired = {
                    "hb_minus_amp_sdr": boot_median_diff(sdr["hb_lut"], sdr["amp_safe"]),
                    "hb_minus_volterra_sdr": boot_median_diff(sdr["hb_lut"], sdr["volterra_safe"]),
                }
                key = f"sigmaC_{int(round(s * 100))}pct__{tag}"
                for cname, ci in paired.items():
                    for k in ("point", "ci95_lo", "ci95_hi"):
                        max_diff = max(max_diff, abs(ci[k] - o4_e8["cases"][key][cname][k]))
                for m in methods:
                    max_diff = max(max_diff, abs(r2(np.median(sdr[m])) - o4_e8["cases"][key]["sdr_median_db"][m]))
                cases[key] = {
                    "sdr_median_db": {m: float(np.median(sdr[m])) for m in methods},
                    "p_sig_median_dbm": {m: float(np.median(sig[m])) for m in methods},
                    "voltage_summary": {m: voltage_margin_summary([r["metrics"][m] for r in rows]) for m in methods},
                    **paired,
                    "rows": rows,
                }

    assert max_diff <= 1e-12, f"e8 raw parity mismatch: {max_diff}"
    print(f"  e8 parity max_abs_err = {max_diff:.3e}")
    save_raw_json(
        "e8_raw.json",
        {
            "scenario": o4_e8["scenario"],
            "n_draws": n_draws,
            "sigma_r": SIGMA_R,
            "parity_max_abs_err_vs_o4_e8": float(max_diff),
            "mask_membership": mask_check,
            "designs_v_bias": {tag: {m: [float(x) for x in v] for m, v in d.items()} for tag, d in designs.items()},
            "nominal_cell": nom_eval,
            "cases": cases,
        },
    )


def _e8b_worker_full(args):
    sigma_c, seed, draw_idx = args
    sc, sc_eq, d = _W_CTX["sc"], _W_CTX["sc_eq"], _W_CTX["designs"]
    cells = perturbed_cells(sc.cell, sc.n_elem, sigma_c, SIGMA_R, seed)
    return {
        "draw_idx": draw_idx,
        "seed": seed,
        "metrics": {
            "hb_lut": eval_cells_full(sc, d["hb_lut"], cells),
            "amp_safe_equal_rx": eval_cells_full(sc_eq, d["amp_safe"], cells),
        },
    }


def run_e8b_raw(n_draws: int = 100, sigmas=(0.02, 0.05)) -> None:
    print("[e8b_raw] Regime I hero TA mask Equal-RX raw draws & diagnostics ...")
    V_grid = make_v_grid(CELL)
    mk = lambda eirp: make_self_imd3_scenario(CELL, Nx=16, Ny=16, d_bs=1.5, eirp_total_dbm=eirp, d_ue=30.0)  # noqa: E731
    sc = mk(43.0)
    a_lo, a_hi = float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl)))
    lut = build_hb_lut(CELL, a_lo, a_hi, n_A=10, V_grid=V_grid)
    o4_e8b = load_o4_json("e8b")
    max_diff = 0.0
    cases = {}
    for i_s, s in enumerate(sigmas):
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as pool:
            lr = robust_lut(lut, a_lo, a_hi, 10, V_grid, 2.0e6, None, s, pool=pool)
        d = {
            "amp_safe": solve_amplitude_aware_safe(sc, lr, V_margin=0.05),
            "hb_lut": solve_hb_lut_nonlinear_opt(sc, lr, mode="lagrangian", lam_imd=900.0, V_margin=0.05),
        }
        mask_check = {m: check_mask_membership(sc, lr, v, V_margin=0.05) for m, v in d.items()}
        r_hb = evaluate_exact_hb(sc, d["hb_lut"], "hb")
        r_as = evaluate_exact_hb(sc, d["amp_safe"], "as")
        delta = r_hb.p_sig_dbm - r_as.p_sig_dbm
        r_eq = evaluate_exact_hb(mk(43.0 + delta), d["amp_safe"], "as_eq")
        eirp_eq = 43.0 + delta + (r_hb.p_sig_dbm - r_eq.p_sig_dbm)
        sc_eq = mk(eirp_eq)
        r_eq = evaluate_exact_hb(sc_eq, d["amp_safe"], "as_eq")
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init, initargs=({"sc": sc, "sc_eq": sc_eq, "designs": d},)) as pool:
            rows = list(pool.map(_e8b_worker_full, [(s, 81000 + 1000 * i_s + j, j) for j in range(n_draws)]))
        sdr = {m: np.array([r["metrics"][m]["sdr_db"] for r in rows]) for m in ("hb_lut", "amp_safe_equal_rx")}
        sig = {m: np.array([r["metrics"][m]["p_sig_dbm"] for r in rows]) for m in ("hb_lut", "amp_safe_equal_rx")}
        ci = boot_median_diff(sdr["hb_lut"], sdr["amp_safe_equal_rx"])
        key = f"sigmaC_{int(round(s * 100))}pct__robust_{int(round(s * 100))}"
        for k in ("point", "ci95_lo", "ci95_hi"):
            max_diff = max(max_diff, abs(ci[k] - o4_e8b["cases"][key]["hb_minus_amp_equal_rx_sdr"][k]))
        for m in ("hb_lut", "amp_safe_equal_rx"):
            max_diff = max(max_diff, abs(r2(np.median(sdr[m])) - o4_e8b["cases"][key]["sdr_median_db"][m]))
        cases[key] = {
            "eirp_equal_rx_dbm": float(eirp_eq),
            "mask_membership": mask_check,
            "designs_v_bias": {m: [float(x) for x in v] for m, v in d.items()},
            "nominal_cell": {
                "hb_lut": {
                    "sdr_db": r_hb.sdr_db, "p_sig_dbm": r_hb.p_sig_dbm,
                    "min_vc_total": r_hb.min_vc_total, "min_vc_sampled": r_hb.min_vc_sampled,
                    "max_passivity_ratio": r_hb.max_passivity_ratio, "n_hb_failures": r_hb.n_hb_failures,
                },
                "amp_safe_equal_rx": {
                    "sdr_db": r_eq.sdr_db, "p_sig_dbm": r_eq.p_sig_dbm,
                    "min_vc_total": r_eq.min_vc_total, "min_vc_sampled": r_eq.min_vc_sampled,
                    "max_passivity_ratio": r_eq.max_passivity_ratio, "n_hb_failures": r_eq.n_hb_failures,
                },
            },
            "sdr_median_db": {m: float(np.median(sdr[m])) for m in ("hb_lut", "amp_safe_equal_rx")},
            "p_sig_median_dbm": {m: float(np.median(sig[m])) for m in ("hb_lut", "amp_safe_equal_rx")},
            "voltage_summary": {m: voltage_margin_summary([r["metrics"][m] for r in rows]) for m in ("hb_lut", "amp_safe_equal_rx")},
            "hb_minus_amp_equal_rx_sdr": ci,
            "rows": rows,
        }

    assert max_diff <= 1e-12, f"e8b raw parity mismatch: {max_diff}"
    print(f"  e8b parity max_abs_err = {max_diff:.3e}")
    save_raw_json(
        "e8b_raw.json",
        {
            "scenario": o4_e8b["scenario"],
            "n_draws": n_draws,
            "sigma_r": SIGMA_R,
            "parity_max_abs_err_vs_o4_e8b": float(max_diff),
            "cases": cases,
        },
    )


# ---------------------------------------------------------------------------
# e3 + e3b: Blocker-angle CSI full 11-angle per-geometry raw metrics + designs
# ---------------------------------------------------------------------------
def _e3_all_worker(args):
    idx, g, errs = args
    lut, V_grid = _W_CTX["lut"], _W_CTX["V_grid"]
    mk = lambda dth: blocker_sc(CELL, g["des_th"], g["des_ph"], g["ue_th"], g["ue_ph"], g["blk_th"] + dth, g["blk_ph"], g["d_blk"])  # noqa: E731
    sc_true = mk(0.0)
    v_as = solve_amplitude_aware_safe(sc_true, lut, V_margin=0.05)
    r_as = evaluate_exact_hb(sc_true, v_as, "as")
    ext = lambda r: {  # noqa: E731
        "sindr_db": float(r.sindr_db),
        "p_sig_dbm": float(r.p_sig_dbm),
        "p_imd_dbm": float(r.p_imd_dbm),
        "sdr_db": float(r.sdr_db),
        "min_vc_total": float(r.min_vc_total),
        "min_vc_sampled": float(r.min_vc_sampled),
        "max_passivity_ratio": float(r.max_passivity_ratio),
        "n_hb_failures": int(r.n_hb_failures),
    }
    err_metrics = {}
    designs = {f"g{idx:02d}_as": v_as.astype(float)}
    for dth in errs:
        sc_est = mk(dth)
        vt = solve_common_phase_opt(sc_est, V_grid, n_theta0=72, hb_lut=lut, V_margin=0.05)[0]
        vv = solve_volterra_safe(sc_est, lut, mode="sindr", V_margin=0.05)
        vh = solve_hb_lut_nonlinear_opt(sc_est, lut, mode="sindr", V_margin=0.05)
        err_metrics[f"{dth:g}"] = {
            "t0": ext(evaluate_exact_hb(sc_true, vt, "t0")),
            "vol": ext(evaluate_exact_hb(sc_true, vv, "vol")),
            "hb": ext(evaluate_exact_hb(sc_true, vh, "hb")),
        }
        designs[f"g{idx:02d}_e{dth:g}_t0"] = vt.astype(float)
        designs[f"g{idx:02d}_e{dth:g}_vol"] = vv.astype(float)
        designs[f"g{idx:02d}_e{dth:g}_hb"] = vh.astype(float)
    return {"idx": idx, "geom": g, "amp_safe": ext(r_as), "err": err_metrics}, designs


def run_e3_e3b_raw(n_geoms: int = 30) -> None:
    print(f"[e3_e3b_raw] All {len(ALL_CSI_ERRS)} positive CSI shifts x {n_geoms} geometries ...")
    V_grid = make_v_grid(CELL)
    lut = build_hb_lut(CELL, 0.12, 2.2, n_A=16, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9)
    geoms = exp6_geometries(n_geoms)
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init, initargs=({"lut": lut, "V_grid": V_grid},)) as pool:
        results = list(pool.map(_e3_all_worker, [(i, g, ALL_CSI_ERRS) for i, g in geoms]))
    results.sort(key=lambda item: item[0]["idx"])
    rows = [item[0] for item in results]
    all_designs = {}
    for _, d in results:
        all_designs.update(d)

    ensure_raw_dir()
    npz_path = os.path.join(RAW_DIR, "e3_e3b_designs.npz")
    np.savez_compressed(npz_path, **all_designs)
    print(f"  saved {os.path.relpath(npz_path, ROOT)} ({len(all_designs)} v_bias vectors)")

    o4_e3 = load_o4_json("e3")
    o4_e3b = load_o4_json("e3b")
    o4_lookup = {row["angle_err_deg"]: row for row in o4_e3["all_geoms"] + o4_e3b["all_geoms"]}

    as_sindr = np.array([r["amp_safe"]["sindr_db"] for r in rows])
    safety_by_angle = {}
    summary_all_geoms = []
    max_diff = 0.0
    for dth in ALL_CSI_ERRS:
        dk = f"{dth:g}"
        hb_sindr = np.array([r["err"][dk]["hb"]["sindr_db"] for r in rows])
        vol_sindr = np.array([r["err"][dk]["vol"]["sindr_db"] for r in rows])
        t0_sindr = np.array([r["err"][dk]["t0"]["sindr_db"] for r in rows])
        ci_hb = boot_median_diff(hb_sindr, as_sindr)
        ci_vol = boot_median_diff(vol_sindr, as_sindr)
        o4_row = o4_lookup[dth]
        for k in ("point", "ci95_lo", "ci95_hi"):
            max_diff = max(max_diff, abs(ci_hb[k] - o4_row["hb_minus_amp_paired_median"][k]))
            max_diff = max(max_diff, abs(ci_vol[k] - o4_row["vol_minus_amp_paired_median"][k]))
        max_diff = max(
            max_diff,
            abs(r2(np.median(as_sindr)) - o4_row["amp_safe_med_db"]),
            abs(r2(np.median(hb_sindr)) - o4_row["hb_med_db"]),
            abs(r2(np.median(vol_sindr)) - o4_row["vol_med_db"]),
            abs(r2(np.median(t0_sindr)) - o4_row["theta0_med_db"]),
        )
        safety_by_angle[dk] = {
            "angle_err_deg": float(dth),
            "amp_safe_true_ch": voltage_margin_summary([r["amp_safe"] for r in rows]),
            "t0_true_ch": voltage_margin_summary([r["err"][dk]["t0"] for r in rows]),
            "vol_true_ch": voltage_margin_summary([r["err"][dk]["vol"] for r in rows]),
            "hb_true_ch": voltage_margin_summary([r["err"][dk]["hb"] for r in rows]),
        }
        summary_all_geoms.append({
            "angle_err_deg": float(dth),
            "amp_safe_med_db": r2(np.median(as_sindr)),
            "hb_med_db": r2(np.median(hb_sindr)),
            "vol_med_db": r2(np.median(vol_sindr)),
            "theta0_med_db": r2(np.median(t0_sindr)),
            "hb_minus_amp_paired_median": ci_hb,
            "vol_minus_amp_paired_median": ci_vol,
        })

    assert max_diff <= 1e-12, f"e3/e3b raw parity mismatch: {max_diff}"
    print(f"  e3/e3b parity max_abs_err = {max_diff:.3e}")
    save_raw_json(
        "e3_e3b_raw.json",
        {
            "scenario": "exp6 CSI geometries (seed 20261127), signed positive shifts +Delta_theta_blk, LUT n_A=16, true-channel evaluate_exact_hb",
            "n_geometries": n_geoms,
            "angle_errs_deg": [float(x) for x in ALL_CSI_ERRS],
            "designs_npz": "results/a3_robustness_1127_raw/e3_e3b_designs.npz",
            "parity_max_abs_err_vs_o4_e3_e3b": float(max_diff),
            "safety_by_angle": safety_by_angle,
            "summary_all_geoms": summary_all_geoms,
            "rows": rows,
        },
    )


# ---------------------------------------------------------------------------
# e4: Single-process raw runtime + LUT/TA build times (run alone!)
# ---------------------------------------------------------------------------
def run_e4_raw(n_geoms: int = 20) -> None:
    print(f"[e4_raw] Single-process raw runtime ({n_geoms} exp3 geoms) + LUT/TA build timing ...")
    V_grid = make_v_grid(CELL)
    t_lut0 = time.perf_counter()
    lut = build_hb_lut(CELL, 0.12, 2.2, n_A=20, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9)
    lut_nominal_ms = 1e3 * (time.perf_counter() - t_lut0)

    t_ta0 = time.perf_counter()
    _ = robust_lut(lut, 0.12, 2.2, 20, V_grid, 25.0e6, 2.425e9, 0.05, pool=None)
    lut_ta_10corners_single_proc_ms = 1e3 * (time.perf_counter() - t_ta0)

    meth = {
        "amp_safe": lambda sc: solve_amplitude_aware_safe(sc, lut, V_margin=0.05),
        "common_phase_opt": lambda sc: solve_common_phase_opt(sc, V_grid, n_theta0=72, hb_lut=lut, V_margin=0.05)[0],
        "linear_acs_safe": lambda sc: solve_linear_acs_safe(sc, lut, V_margin=0.05),
        "volterra_safe": lambda sc: solve_volterra_safe(sc, lut, mode="sindr", V_margin=0.05),
        "hb_lut_sindr": lambda sc: solve_hb_lut_nonlinear_opt(sc, lut, mode="sindr", V_margin=0.05),
    }
    times = {m: [] for m in meth}
    geoms = exp3_geometries(100)[:n_geoms]
    geom_indices = [g[0] for g in geoms]
    for g in geoms:
        sc = blocker_sc(CELL, *g[1:8])
        for m, fn in meth.items():
            t = time.perf_counter()
            fn(sc)
            times[m].append(float(1e3 * (time.perf_counter() - t)))

    out = {
        "n_geometries": n_geoms,
        "geometry_indices": geom_indices,
        "note": "Single process, 1 BLAS thread; wall-clock timings are machine/workload-specific. LUT/TA build reported separately.",
        "environment": {
            "python_version": sys.version,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "blas_env": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        },
        "lut_prep_single_process_ms": {
            "nominal_lut_nA20_ms": float(lut_nominal_ms),
            "robust_lut_10corners_additional_ms": float(lut_ta_10corners_single_proc_ms),
            "combined_nominal_plus_ta_ms": float(lut_nominal_ms + lut_ta_10corners_single_proc_ms),
        },
        "per_geometry_ms": times,
        "median_ms": {m: r2(np.median(v)) for m, v in times.items()},
        "p90_ms": {m: r2(np.percentile(v, 90)) for m, v in times.items()},
        "min_ms": {m: r2(np.min(v)) for m, v in times.items()},
        "max_ms": {m: r2(np.max(v)) for m, v in times.items()},
    }
    print(f"  nominal LUT n_A=20: {lut_nominal_ms:.1f} ms | +10-corner TA (1-proc): {lut_ta_10corners_single_proc_ms:.1f} ms")
    print("  per-design median ms:", out["median_ms"])
    save_raw_json("e4_raw.json", out)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["e7audit", "e1", "e6", "e8", "e8b", "e3_e3b"]
    fns = {
        "e7audit": run_e7audit,
        "e1": run_e1_raw,
        "e6": run_e6_raw,
        "e8": run_e8_raw,
        "e8b": run_e8b_raw,
        "e3_e3b": run_e3_e3b_raw,
        "e4": run_e4_raw,
    }
    for t in todo:
        t0 = time.time()
        fns[t]()
        print(f"[{t}] done in {time.time() - t0:.1f}s", flush=True)
