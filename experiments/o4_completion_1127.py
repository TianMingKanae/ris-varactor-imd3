"""O4 11-27 completion batch after C PASS of the robustness supplement (thread 1127-o4-robustness).

Closes the remaining single-geometry / one-sided gaps that a TVT reviewer would hit:
  e9  Regime III (victim null) over 30 random geometries: nominal mask vs sigma-matched TA screen,
      sigma_C in {2, 5}%, 8 shared draws per geometry (same structure as e7).
  e10 Regime I (self-IMD3) over the 30 e5 geometries: nominal mask vs TA screen, Equal-RX Amp-Safe
      calibrated at the nominal cell for every mask, 8 shared draws per geometry.
  e11 Blocker-angle CSI with NEGATIVE shifts -Delta_theta_blk on the 30 exp6 geometries
      (A3's _e3_all_worker, unchanged, so the estimand matches e3/e3b raw exactly).

Raw rows are kept from the start (C4): every per-draw metric from eval_cells_full (sampled and certified
junction voltage, passivity, residual, HB failures), every design vector, mask membership of every design,
seeds and geometry identifiers. One JSON per geometry under results/o4_completion_1127/{e9,e10}/gNNN.json
(resumable), aggregates in results/o4_completion_1127/{e9,e10,e11}_summary.json.

Per-geometry LUTs (n_A=10 over the scenario's own |A_nl| range), exactly as run_all exp2/exp4 and e5/e6/e8.
TA screen = robust_lut (10 Cj0 x R_eff corners + nominal, min-reduced V_min), an empirical discrete screen,
not a continuous worst-case envelope (C2).

Run:  O4_WORKERS=13 python -B -u -X utf8 experiments/o4_completion_1127.py e9 e10 e11
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.circuit import build_hb_lut  # noqa: E402
from src.channel import make_self_imd3_scenario, make_victim_nulling_scenario  # noqa: E402
from src.solvers import (  # noqa: E402
    solve_amplitude_aware_safe,
    solve_hb_lut_nonlinear_opt,
    solve_volterra_safe,
)
from experiments.run_all import _worker_init, _W_CTX, make_v_grid  # noqa: E402
from experiments.o4_robustness_1127 import (  # noqa: E402
    CELL, SIGMA_R, N_WORKERS, boot_median_diff, exp6_geometries, perturbed_cells, r2, robust_lut,
)
from experiments.a3_robustness_1127_raw import (  # noqa: E402
    _e3_all_worker, check_mask_membership, eval_cells_full, voltage_margin_summary,
)

OUT = os.path.join(ROOT, "results", "o4_completion_1127")
SIGMAS = (0.02, 0.05)
N_DRAWS = 8
MARGIN = 0.05


def _nominal_cells(sc):
    return [CELL] * sc.n_elem


def _tag(s):
    return f"robust_{int(round(s * 100))}"


def _save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def _luts_for(sc, V_grid):
    a_lo, a_hi = float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl)))
    lut = build_hb_lut(CELL, a_lo, a_hi, n_A=10, V_grid=V_grid)
    luts = {"nominal_mask": lut}
    for s in SIGMAS:
        luts[_tag(s)] = robust_lut(lut, a_lo, a_hi, 10, V_grid, 2.0e6, None, s, pool=None)
    return luts


def _draw_cases(sc_by_method, designs, idx, seed_base):
    """Shared draws: every method of a case sees the same perturbed cells."""
    cases = {}
    for i_s, s in enumerate(SIGMAS):
        for tag in ("nominal_mask", _tag(s)):
            rows = []
            for j in range(N_DRAWS):
                seed = seed_base + 10000 * i_s + 100 * idx + j
                n_elem = next(iter(sc_by_method.values())).n_elem
                cells = perturbed_cells(CELL, n_elem, s, SIGMA_R, seed)
                rows.append({"seed": seed, **{m: eval_cells_full(sc_by_method[m], v, cells) for m, v in designs[tag].items()}})
            cases[f"{s}|{tag}"] = rows
    return cases


# ---------------------------------------------------------------------------
# e9: Regime III over 30 geometries
# ---------------------------------------------------------------------------
def e9_geometries(n=30):
    rng = np.random.default_rng(20261130)
    out = []
    for i in range(n):
        out.append((i, {"d_bs": float(rng.uniform(1.2, 2.0)),
                        "ue_th": float(rng.uniform(10.0, 45.0)), "ue_ph": float(rng.uniform(-30.0, 30.0)),
                        "vic_th": float(rng.uniform(-45.0, -10.0)), "vic_ph": float(rng.uniform(-30.0, 30.0)),
                        "d_vic": float(rng.uniform(10.0, 40.0))}))
    return out


def _e9_worker(args):
    idx, g = args
    path = os.path.join(OUT, "e9", f"g{idx:03d}.json")
    out = {"idx": idx, "geom": g, "error": None}
    t0 = time.time()
    try:
        V_grid = make_v_grid(CELL)
        sc = make_victim_nulling_scenario(CELL, Nx=16, Ny=16, d_bs=g["d_bs"], eirp_total_dbm=43.0, d_ue=30.0,
                                          ue_theta_deg=g["ue_th"], ue_phi_deg=g["ue_ph"], d_vic=g["d_vic"],
                                          vic_theta_deg=g["vic_th"], vic_phi_deg=g["vic_ph"])
        luts = _luts_for(sc, V_grid)
        designs = {tag: {
            "amp_safe": solve_amplitude_aware_safe(sc, l, V_margin=MARGIN),
            "volterra_null": solve_volterra_safe(sc, l, mode="constrained_null", max_linear_loss_db=0.25, V_margin=MARGIN),
            "hb_lut_null": solve_hb_lut_nonlinear_opt(sc, l, mode="constrained_null", max_linear_loss_db=0.25, V_margin=MARGIN),
        } for tag, l in luts.items()}
        out["designs"] = {tag: {m: np.asarray(v, float).tolist() for m, v in d.items()} for tag, d in designs.items()}
        out["mask_membership"] = {tag: {m: check_mask_membership(sc, luts[tag], v, V_margin=MARGIN)["n_outside_mask"]
                                        for m, v in d.items()} for tag, d in designs.items()}
        out["nominal_cell"] = {tag: {m: eval_cells_full(sc, v, _nominal_cells(sc)) for m, v in d.items()}
                               for tag, d in designs.items()}
        out["cases"] = _draw_cases({m: sc for m in designs["nominal_mask"]}, designs, idx, 91000)
    except Exception as exc:  # recorded, never dropped
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["seconds"] = round(time.time() - t0, 1)
    _save(path, out)
    return idx, out["error"], out["seconds"]


# ---------------------------------------------------------------------------
# e10: Regime I over the 30 e5 geometries, Equal-RX Amp-Safe per mask
# ---------------------------------------------------------------------------
def e10_geometries(n=30):
    rng = np.random.default_rng(20261129)  # identical to run_e5
    out = []
    for i in range(n):
        out.append((i, {"d_bs": float(rng.uniform(1.2, 2.0)), "bs_th": float(rng.uniform(-30.0, 30.0)),
                        "bs_ph": float(rng.uniform(-30.0, 30.0)), "ue_th": float(rng.uniform(10.0, 50.0)),
                        "ue_ph": float(rng.uniform(-30.0, 30.0))}))
    return out


def _e10_worker(args):
    idx, g = args
    path = os.path.join(OUT, "e10", f"g{idx:03d}.json")
    out = {"idx": idx, "geom": g, "error": None}
    t0 = time.time()
    try:
        V_grid = make_v_grid(CELL)
        mk = lambda eirp: make_self_imd3_scenario(  # noqa: E731
            CELL, Nx=16, Ny=16, d_bs=g["d_bs"], bs_theta_deg=g["bs_th"], bs_phi_deg=g["bs_ph"],
            eirp_total_dbm=eirp, d_ue=30.0, ue_theta_deg=g["ue_th"], ue_phi_deg=g["ue_ph"])
        sc = mk(43.0)
        luts = _luts_for(sc, V_grid)
        designs, eq_eirp, sc_eq = {}, {}, {}
        for tag, l in luts.items():
            v_as = solve_amplitude_aware_safe(sc, l, V_margin=MARGIN)
            v_vol = solve_volterra_safe(sc, l, mode="lagrangian", lam_imd=900.0, V_margin=MARGIN)
            v_hb = solve_hb_lut_nonlinear_opt(sc, l, mode="lagrangian", lam_imd=900.0, V_margin=MARGIN)
            # Equal-RX Amp-Safe, calibrated at the nominal cell (two-step EIRP back-off as run_e5 / exp2)
            p_hb = eval_cells_full(sc, v_hb, _nominal_cells(sc))["p_sig_dbm"]
            p_as = eval_cells_full(sc, v_as, _nominal_cells(sc))["p_sig_dbm"]
            e1 = 43.0 + (p_hb - p_as)
            p_eq = eval_cells_full(mk(e1), v_as, _nominal_cells(sc))["p_sig_dbm"]
            e2 = e1 + (p_hb - p_eq)
            eq_eirp[tag] = e2
            sc_eq[tag] = mk(e2)
            designs[tag] = {"amp_safe": v_as, "amp_safe_equal_rx": v_as, "volterra_safe": v_vol, "hb_lut": v_hb}
        out["equal_rx_eirp_dbm"] = eq_eirp
        out["designs"] = {tag: {m: np.asarray(v, float).tolist() for m, v in d.items() if m != "amp_safe_equal_rx"}
                          for tag, d in designs.items()}
        out["mask_membership"] = {tag: {m: check_mask_membership(sc, luts[tag], v, V_margin=MARGIN)["n_outside_mask"]
                                        for m, v in d.items() if m != "amp_safe_equal_rx"} for tag, d in designs.items()}
        out["nominal_cell"] = {}
        for tag, d in designs.items():
            scm = {"amp_safe": sc, "amp_safe_equal_rx": sc_eq[tag], "volterra_safe": sc, "hb_lut": sc}
            out["nominal_cell"][tag] = {m: eval_cells_full(scm[m], v, _nominal_cells(sc)) for m, v in d.items()}
        cases = {}
        for i_s, s in enumerate(SIGMAS):
            for tag in ("nominal_mask", _tag(s)):
                scm = {"amp_safe": sc, "amp_safe_equal_rx": sc_eq[tag], "volterra_safe": sc, "hb_lut": sc}
                rows = []
                for j in range(N_DRAWS):
                    seed = 101000 + 10000 * i_s + 100 * idx + j
                    cells = perturbed_cells(CELL, sc.n_elem, s, SIGMA_R, seed)
                    rows.append({"seed": seed, **{m: eval_cells_full(scm[m], v, cells) for m, v in designs[tag].items()}})
                cases[f"{s}|{tag}"] = rows
        out["cases"] = cases
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["seconds"] = round(time.time() - t0, 1)
    _save(path, out)
    return idx, out["error"], out["seconds"]


def _run_parts(name, geoms, worker):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    done = set()
    for f in os.listdir(d):
        if f.startswith("g") and f.endswith(".json"):
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                if json.load(fh).get("error") is None:
                    done.add(int(f[1:4]))
    todo = [x for x in geoms if x[0] not in done]
    print(f"[{name}] {len(done)} geometries done, {len(todo)} to run", flush=True)
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as pool:
            for idx, err, sec in pool.map(worker, todo):
                print(f"  {name} g{idx:03d} {'ERROR ' + err if err else 'ok'} ({sec}s)  t={time.time() - t0:.0f}s", flush=True)


def _load_parts(name, n):
    parts = []
    for i in range(n):
        with open(os.path.join(OUT, name, f"g{i:03d}.json"), encoding="utf-8") as f:
            p = json.load(f)
        assert p["error"] is None, (name, i, p["error"])
        parts.append(p)
    return parts


def _diag(parts, case, methods):
    rows = [r for p in parts for r in p["cases"][case]]
    return {m: {"n": len(rows),
                "n_sampled_lt0": int(sum(r[m]["min_vc_sampled"] < 0 for r in rows)),
                "n_cert_lt0": int(sum(r[m]["min_vc_total"] < 0 for r in rows)),
                "n_sampled_lt_margin": int(sum(r[m]["min_vc_sampled"] < MARGIN for r in rows)),
                "n_cert_lt_margin": int(sum(r[m]["min_vc_total"] < MARGIN for r in rows)),
                "worst_sampled_v": round(min(r[m]["min_vc_sampled"] for r in rows), 6),
                "worst_cert_v": round(min(r[m]["min_vc_total"] for r in rows), 6),
                "hb_failures": int(sum(r[m]["n_hb_failures"] for r in rows)),
                "max_passivity_ratio": max(r[m]["max_passivity_ratio"] for r in rows),
                "max_residual": max(r[m]["max_residual"] for r in rows)} for m in methods}


def summarize(name, n, methods, metric, pairs, higher_better=True):
    parts = _load_parts(name, n)
    sgn = 1.0 if higher_better else -1.0
    out = {"experiment": name, "n_geometries": n, "n_draws_per_geometry": N_DRAWS, "sigma_r": SIGMA_R,
           "metric": metric, "pairs": [f"{a}-{b}" for a, b in pairs],
           "note": "per-geometry median over shared draws; paired percentile bootstrap over geometries "
                   "(5000 resamples, seed 20261127); sign convention: positive = first method better",
           "mask_outside_total": {tag: {m: int(sum(p["mask_membership"][tag][m] for p in parts))
                                        for m in parts[0]["mask_membership"][tag]} for tag in parts[0]["mask_membership"]},
           "nominal_cell": {}, "cases": {}}
    for tag in parts[0]["nominal_cell"]:
        vals = {m: np.array([p["nominal_cell"][tag][m][metric] for p in parts]) for m in methods}
        out["nominal_cell"][tag] = {
            "median": {m: r2(np.median(vals[m])) for m in methods},
            "paired": {f"{a}-{b}": boot_median_diff(sgn * vals[a], sgn * vals[b]) for a, b in pairs},
            "worst_cert_v": {m: round(min(p["nominal_cell"][tag][m]["min_vc_total"] for p in parts), 6) for m in methods},
        }
    for case in parts[0]["cases"]:
        g_med = {m: np.array([np.median([r[m][metric] for r in p["cases"][case]]) for p in parts]) for m in methods}
        pooled = {m: r2(np.median([r[m][metric] for p in parts for r in p["cases"][case]])) for m in methods}
        out["cases"][case] = {
            "pooled_median": pooled,
            "paired": {f"{a}-{b}": boot_median_diff(sgn * g_med[a], sgn * g_med[b]) for a, b in pairs},
            "voltage_and_diagnostics": _diag(parts, case, methods),
        }
        if "p_sig_dbm" != metric:
            out["cases"][case]["pooled_median_p_sig_dbm"] = {
                m: r2(np.median([r[m]["p_sig_dbm"] for p in parts for r in p["cases"][case]])) for m in methods}
        c = out["cases"][case]
        print(f"  {name} {case}: med {pooled} | " + " ".join(
            f"{k} {v['point']:+.2f} [{v['ci95_lo']:+.2f},{v['ci95_hi']:+.2f}]" for k, v in c["paired"].items()), flush=True)
        print(f"      sampled<0 {[c['voltage_and_diagnostics'][m]['n_sampled_lt0'] for m in methods]}"
              f" cert<0 {[c['voltage_and_diagnostics'][m]['n_cert_lt0'] for m in methods]}"
              f" /{c['voltage_and_diagnostics'][methods[0]]['n']}", flush=True)
    _save(os.path.join(OUT, f"{name}_summary.json"), out)
    print(f"  saved results/o4_completion_1127/{name}_summary.json", flush=True)


def run_e9(n=30):
    t = time.time()
    _run_parts("e9", e9_geometries(n), _e9_worker)
    # victim IMD3 in dBm: lower is better -> suppression = (b - a) via higher_better=False
    summarize("e9", n, ("amp_safe", "volterra_null", "hb_lut_null"), "p_imd_dbm",
              (("hb_lut_null", "amp_safe"), ("hb_lut_null", "volterra_null"), ("volterra_null", "amp_safe")),
              higher_better=False)
    print(f"[e9] done in {time.time() - t:.1f}s", flush=True)


def run_e10(n=30):
    t = time.time()
    _run_parts("e10", e10_geometries(n), _e10_worker)
    summarize("e10", n, ("amp_safe", "amp_safe_equal_rx", "volterra_safe", "hb_lut"), "sdr_db",
              (("hb_lut", "amp_safe_equal_rx"), ("hb_lut", "volterra_safe"), ("volterra_safe", "amp_safe_equal_rx")))
    print(f"[e10] done in {time.time() - t:.1f}s", flush=True)


E11_ERRS = (0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -4.0, -6.0)


def run_e11(n=30):
    t = time.time()
    print(f"[e11] negative CSI shifts {E11_ERRS} x {n} exp6 geometries ...", flush=True)
    V_grid = make_v_grid(CELL)
    lut = build_hb_lut(CELL, 0.12, 2.2, n_A=16, V_grid=V_grid, df_hz=25.0e6, f1_hz=2.425e9)  # = A3 e3_e3b_raw
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init,
                             initargs=({"lut": lut, "V_grid": V_grid},)) as pool:
        res = list(pool.map(_e3_all_worker, [(i, g, E11_ERRS) for i, g in exp6_geometries(n)]))
    res.sort(key=lambda it: it[0]["idx"])
    rows = [it[0] for it in res]
    designs = {}
    for _, d in res:
        designs.update(d)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "e11_designs.npz"), **designs)
    as_s = np.array([r["amp_safe"]["sindr_db"] for r in rows])
    summ = []
    for dth in E11_ERRS:
        k = f"{dth:g}"
        hb = np.array([r["err"][k]["hb"]["sindr_db"] for r in rows])
        vol = np.array([r["err"][k]["vol"]["sindr_db"] for r in rows])
        t0s = np.array([r["err"][k]["t0"]["sindr_db"] for r in rows])
        row = {"angle_err_deg": dth, "amp_safe_med_db": r2(np.median(as_s)), "hb_med_db": r2(np.median(hb)),
               "vol_med_db": r2(np.median(vol)), "theta0_med_db": r2(np.median(t0s)),
               "hb_minus_amp_paired_median": boot_median_diff(hb, as_s),
               "vol_minus_amp_paired_median": boot_median_diff(vol, as_s),
               "true_ch": {m: voltage_margin_summary([r["err"][k][m] for r in rows]) for m in ("t0", "vol", "hb")}}
        summ.append(row)
        print(f"  err={dth:+.2f}: Amp={row['amp_safe_med_db']} HB={row['hb_med_db']} Vol={row['vol_med_db']} | "
              f"HB-Amp {row['hb_minus_amp_paired_median']['point']:+.2f} "
              f"[{row['hb_minus_amp_paired_median']['ci95_lo']:+.2f},{row['hb_minus_amp_paired_median']['ci95_hi']:+.2f}] "
              f"Vol-Amp {row['vol_minus_amp_paired_median']['point']:+.2f}", flush=True)
    _save(os.path.join(OUT, "e11_summary.json"),
          {"scenario": "exp6 CSI geometries (seed 20261127), NEGATIVE shifts -Delta_theta_blk, LUT n_A=16 (= e3_e3b_raw), "
                       "true-channel evaluate_exact_hb, A3 _e3_all_worker unchanged",
           "n_geometries": n, "angle_errs_deg": list(E11_ERRS), "designs_npz": "results/o4_completion_1127/e11_designs.npz",
           "summary": summ, "rows": rows})
    print(f"[e11] done in {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    fns = {"e9": run_e9, "e10": run_e10, "e11": run_e11}
    for t in (sys.argv[1:] or ["e9", "e10", "e11"]):
        fns[t]()
