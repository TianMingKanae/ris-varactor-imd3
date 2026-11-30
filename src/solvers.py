"""Nonlinear-Aware Bias Optimization & Spatial IMD3 Suppression Solvers.

All reported array metrics are evaluated via exact converged Harmonic Balance
(`evaluate_exact_hb`, default `n_harm=9, grid_n=25`, `fail_closed=True`):
  - Regimes I & III: exact compressed fundamental reflection `hb.Gamma` + exact
    2*f1-f2 IMD3 `hb.vref_imd` with frequency-aware incident/outgoing phases.
  - Regime II (`blocker_coexistence`): exact pumped small-signal Floquet probe
    `hb.Gamma_probe_imd` at `f_des = 2*f1 - f2` linearized around the live
    blocker-pumped waveform (never substituting blocker fundamental `hb.Gamma`).
  - Fail-closed: any HB convergence failure raises `RuntimeError` rather than
    silently substituting Volterra.
  - Final safety projection (`enforce_reverse_safe_hb`): checks every optimized
    or quantized bias vector at full `n_harm=9, grid_n=25` + 2x oversampled
    time grid, bumping any borderline element until `min_vc_total >= 0.0 V`.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np

from .circuit import (
    HBLookupTable,
    linear_transfer,
    solve_hb_two_tone,
    volterra_imd3_kernel,
)
from .channel import RISScenario


@dataclass
class ArrayEvalResult:
    """Exact array-level RF performance verified by full-array Harmonic Balance."""

    method: str
    p_sig_w: float
    p_imd_w: float
    p_noise_w: float
    p_sig_dbm: float
    p_imd_dbm: float
    snr_lin_db: float
    sdr_db: float
    sindr_db: float
    min_vc_total: float
    max_passivity_ratio: float
    n_hb_failures: int
    v_bias: np.ndarray
    min_vc_sampled: float = 0.0
    p_img_w: float = 0.0
    p_blk_lin_w: float = 0.0
    p_blk_acs_w: float = 0.0
    max_conj_to_probe_ratio: float = 0.0


def sindr_at_acs_db(res: ArrayEvalResult, acs_db: float) -> float:
    """Recompute SINDR (dB) from exact recorded powers at an arbitrary receiver ACS (dB)."""
    p_acs = 0.0 if not np.isfinite(acs_db) else res.p_blk_lin_w * (10.0 ** (-acs_db / 10.0))
    return float(10.0 * np.log10(max(res.p_sig_w, 1e-30) / (res.p_noise_w + res.p_imd_w + res.p_img_w + p_acs)))


def evaluate_exact_hb(
    scenario: RISScenario,
    v_bias: np.ndarray,
    method: str = "",
    n_harm: int = 9,
    grid_n: int = 25,
    fail_closed: bool = True,
) -> ArrayEvalResult:
    """Independent exact per-element Harmonic Balance evaluation (fail-closed)."""
    sig_sum = 0.0j
    imd_sum = 0.0j
    img_sum = 0.0j
    blk1_sum = 0.0j
    blk2_sum = 0.0j
    min_vc = 1e9
    min_vc_samp = 1e9
    max_pass = 0.0
    max_conj_ratio = 0.0
    n_fail = 0

    is_blocker = scenario.regime == "blocker_coexistence"
    has_blk_ch = is_blocker and (scenario.h_ue_blk1 is not None) and (scenario.h_ue_blk2 is not None)
    ph_imd = scenario.imd_drive_phase_factor

    for n in range(scenario.n_elem):
        V_n = float(v_bias[n])
        a_nl = abs(scenario.A_nl[n])
        a_des = scenario.A_des[n]
        try:
            hb = solve_hb_two_tone(
                scenario.cell,
                V_n,
                a_nl,
                df_hz=scenario.df_hz,
                f1_hz=scenario.freq_nl1_hz,
                n_harm=n_harm,
                grid_n=grid_n,
                compute_probe=is_blocker,
            )
            imd_sum += scenario.h_vic[n] * hb.vref_imd * ph_imd[n]
            if is_blocker:
                sig_sum += scenario.h_des[n] * hb.Gamma_probe_imd * a_des
                img_sum += scenario.h_des[n] * hb.Gamma_probe_conj_imd * (ph_imd[n] ** 2) * np.conj(a_des)
                max_conj_ratio = max(
                    max_conj_ratio,
                    float(abs(hb.Gamma_probe_conj_imd) / max(abs(hb.Gamma_probe_imd), 1e-30)),
                )
                if has_blk_ch:
                    blk1_sum += scenario.h_ue_blk1[n] * hb.Gamma * scenario.A_nl[n]
                    blk2_sum += scenario.h_ue_blk2[n] * hb.Gamma_f2 * scenario.A_nl2[n]
            else:
                sig_sum += scenario.h_des[n] * hb.Gamma * a_des
            min_vc = min(min_vc, hb.min_vc_total)
            min_vc_samp = min(min_vc_samp, hb.min_vc_sampled)
            max_pass = max(max_pass, hb.passivity_ratio)
        except Exception as exc:
            n_fail += 1
            if fail_closed:
                raise RuntimeError(
                    f"Exact HB failed (fail-closed) at method={method!r}, elem={n}, V={V_n:.3f}V, |A|={a_nl:.4f}V: {exc}"
                ) from exc

    p_sig = float(abs(sig_sum) ** 2)
    p_imd = float(abs(imd_sum) ** 2)
    p_img = float(abs(img_sum) ** 2)
    p_blk_lin = float(abs(blk1_sum) ** 2 + abs(blk2_sum) ** 2) if has_blk_ch else 0.0
    p_blk_acs = (
        0.0 if (not has_blk_ch or not np.isfinite(scenario.acs_db))
        else p_blk_lin * (10.0 ** (-scenario.acs_db / 10.0))
    )
    p_n = scenario.noise_w
    return ArrayEvalResult(
        method=method,
        p_sig_w=p_sig,
        p_imd_w=p_imd,
        p_noise_w=p_n,
        p_sig_dbm=10.0 * np.log10(max(p_sig, 1e-30) * 1e3),
        p_imd_dbm=10.0 * np.log10(max(p_imd, 1e-30) * 1e3),
        snr_lin_db=10.0 * np.log10(max(p_sig, 1e-30) / p_n),
        sdr_db=10.0 * np.log10(max(p_sig, 1e-30) / max(p_imd, 1e-30)),
        sindr_db=10.0 * np.log10(max(p_sig, 1e-30) / (p_n + p_imd + p_img + p_blk_acs)),
        min_vc_total=min_vc,
        max_passivity_ratio=max_pass,
        n_hb_failures=n_fail,
        v_bias=v_bias.copy(),
        min_vc_sampled=min_vc_samp,
        p_img_w=p_img,
        p_blk_lin_w=p_blk_lin,
        p_blk_acs_w=p_blk_acs,
        max_conj_to_probe_ratio=max_conj_ratio,
    )


def enforce_reverse_safe_hb(
    scenario: RISScenario,
    v_bias: np.ndarray,
    V_levels: np.ndarray,
    V_min_req: float = 0.0,
    n_harm: int = 9,
    grid_n: int = 25,
    A_check_abs: np.ndarray | None = None,
) -> np.ndarray:
    """Verify & project every element onto the closest safe bias in V_levels (exact HB)."""
    v_out = v_bias.copy()
    V_sorted = np.sort(np.asarray(V_levels, dtype=float))
    A_use = np.abs(scenario.A_nl) if A_check_abs is None else np.asarray(A_check_abs, dtype=float)
    for n in range(scenario.n_elem):
        a_nl = float(A_use[n])
        v_cur = float(v_out[n])
        ok = False
        try:
            hb = solve_hb_two_tone(
                scenario.cell, v_cur, a_nl, df_hz=scenario.df_hz, f1_hz=scenario.freq_nl1_hz,
                n_harm=n_harm, grid_n=grid_n,
            )
            ok = hb.min_vc_total >= V_min_req
        except Exception:
            ok = False
        if ok:
            continue
        # Search candidate levels sorted by proximity to v_cur
        order = np.argsort(np.abs(V_sorted - v_cur))
        found = False
        for k in order:
            vc = float(V_sorted[k])
            try:
                hb_k = solve_hb_two_tone(
                    scenario.cell, vc, a_nl, df_hz=scenario.df_hz, f1_hz=scenario.freq_nl1_hz,
                    n_harm=n_harm, grid_n=grid_n,
                )
                if hb_k.min_vc_total >= V_min_req:
                    v_out[n] = vc
                    found = True
                    break
            except Exception:
                continue
        if not found:
            raise ValueError(f"No reverse-safe bias >= {V_min_req}V exists for elem {n} (|A|={a_nl:.4f}V)")
    return v_out


def _lookup_closest_phase(target_phases: np.ndarray, ang_table: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    tp = np.mod(target_phases, 2.0 * np.pi)
    ang_2d = ang_table[None, :] if ang_table.ndim == 1 else ang_table
    diff = np.abs(np.angle(np.exp(1j * (tp[:, None] - ang_2d))))
    if mask is not None:
        diff = np.where(mask, diff, 1e9)
    return np.argmin(diff, axis=1)


def solve_linear_phase(
    scenario: RISScenario, V_grid: np.ndarray, theta0: float = 0.0
) -> np.ndarray:
    """Baseline 1: Standard phase-only linear RIS beamforming with fixed common phase theta0."""
    Gs, _, _, _ = linear_transfer(scenario.cell, V_grid, 2.0 * np.pi * scenario.freq_des_hz)
    ang_table = np.mod(np.angle(Gs), 2.0 * np.pi)
    idx = _lookup_closest_phase(scenario.theta_ideal + theta0, ang_table)
    return V_grid[idx]


def solve_amplitude_aware_linear(
    scenario: RISScenario, V_grid: np.ndarray, n_theta0: int = 36
) -> np.ndarray:
    """Baseline 2: Amplitude-phase coupling aware linear RIS (Abeywickrama TCOM 2020)."""
    Gs, _, _, _ = linear_transfer(scenario.cell, V_grid, 2.0 * np.pi * scenario.freq_des_hz)
    s_mat = (scenario.h_des * scenario.A_des)[:, None] * Gs[None, :]
    best_idx = None
    best_p = -1.0
    for t0 in np.linspace(0.0, 2.0 * np.pi, n_theta0, endpoint=False):
        idx = np.argmax(np.real(np.exp(-1j * t0) * s_mat), axis=1)
        p = float(abs(np.sum(s_mat[np.arange(scenario.n_elem), idx])) ** 2)
        if p > best_p:
            best_p = p
            best_idx = idx
    return V_grid[best_idx]


def solve_bias_backoff_heuristic(
    scenario: RISScenario, V_grid: np.ndarray, V_floor: float = 4.0, theta0: float = 0.0
) -> np.ndarray:
    """Baseline 3: Naive bias-backoff heuristic forbidding biases below V_floor."""
    Gs, _, _, _ = linear_transfer(scenario.cell, V_grid, 2.0 * np.pi * scenario.freq_des_hz)
    ang_table = np.mod(np.angle(Gs), 2.0 * np.pi)
    mask = np.broadcast_to((V_grid >= V_floor)[None, :], (scenario.n_elem, len(V_grid)))
    idx = _lookup_closest_phase(scenario.theta_ideal + theta0, ang_table, mask=mask)
    return V_grid[idx]


def solve_common_phase_opt(
    scenario: RISScenario,
    V_grid: np.ndarray,
    n_theta0: int = 180,
    hb_lut: HBLookupTable | None = None,
    V_margin: float = 0.05,
    require_feasible: bool = True,
    A_safety_abs: np.ndarray | None = None,
) -> tuple[np.ndarray, float, dict]:
    """Proposed Method A: 1-Scalar Free Common-Phase Shift theta_0 Optimization.

    When `A_safety_abs` is provided alongside `hb_lut`, reverse-bias safety
    (`safe_mask` and final `enforce_reverse_safe_hb`) is enforced at the peak
    envelope `A_safety_abs` while the beamforming objective is evaluated at the
    actual RMS incident amplitude `|scenario.A_nl|`.
    """
    t0_grid = np.linspace(0.0, 2.0 * np.pi, n_theta0, endpoint=False)
    is_blocker = scenario.regime == "blocker_coexistence"
    ph_imd = scenario.imd_drive_phase_factor

    if hb_lut is not None:
        v_m_lut = (V_margin + 0.005) if V_margin >= 0.0 else V_margin
        G_el, I_el, _, safe_mask = hb_lut.interpolate_for_amplitudes(
            np.abs(scenario.A_nl),
            V_margin=v_m_lut,
            use_probe=is_blocker,
            require_feasible=require_feasible,
        )
        if A_safety_abs is not None:
            _, _, _, safe_mask_peak = hb_lut.interpolate_for_amplitudes(
                np.asarray(A_safety_abs, dtype=float),
                V_margin=v_m_lut,
                use_probe=is_blocker,
                require_feasible=require_feasible,
            )
            safe_mask = safe_mask & safe_mask_peak
            if require_feasible and not np.all(np.any(safe_mask, axis=1)):
                raise ValueError("Infeasible combined RMS + peak-PAPR safety mask")
        V_use = hb_lut.V_grid
        s_mat = (scenario.h_des * scenario.A_des)[:, None] * G_el
        i_mat = (scenario.h_vic * ph_imd)[:, None] * I_el
        ang_el = np.mod(np.angle(G_el), 2.0 * np.pi)
        use_acs = (
            is_blocker
            and np.isfinite(scenario.acs_db)
            and (scenario.h_ue_blk1 is not None)
            and (scenario.h_ue_blk2 is not None)
        )
        if use_acs:
            G1_el, G2_el = hb_lut.interpolate_blocker_gammas(np.abs(scenario.A_nl))
            b1_mat = (scenario.h_ue_blk1 * scenario.A_nl)[:, None] * G1_el
            b2_mat = (scenario.h_ue_blk2 * scenario.A_nl2)[:, None] * G2_el
            acs_inv = 10.0 ** (-scenario.acs_db / 10.0)
        else:
            b1_mat = b2_mat = None
            acs_inv = 0.0
    else:
        Gs, a3s, _ = volterra_imd3_kernel(
            scenario.cell, V_grid, df_hz=scenario.df_hz, f1_hz=scenario.freq_nl1_hz
        )
        V_use = V_grid
        s_mat = (scenario.h_des * scenario.A_des)[:, None] * Gs[None, :]
        i_mat = (scenario.h_vic * (np.abs(scenario.A_nl) ** 2) * np.abs(scenario.A_nl) * ph_imd)[:, None] * a3s[None, :]
        ang_el = np.broadcast_to(np.mod(np.angle(Gs), 2.0 * np.pi)[None, :], (scenario.n_elem, len(V_use)))
        safe_mask = np.ones((scenario.n_elem, len(V_use)), dtype=bool)
        b1_mat = b2_mat = None
        acs_inv = 0.0
        use_acs = False

    best_score = -1e30
    best_t0 = 0.0
    best_idx = None
    curve_sindr = []
    curve_imd_dbm = []

    elem_arange = np.arange(scenario.n_elem)
    for t0 in t0_grid:
        tp = np.mod(scenario.theta_ideal + t0, 2.0 * np.pi)
        diff = np.abs(np.angle(np.exp(1j * (tp[:, None] - ang_el))))
        has_safe = np.any(safe_mask, axis=1)
        diff_safe = np.where(safe_mask | (~has_safe[:, None]), diff, 1e9)
        idx = np.argmin(diff_safe, axis=1)
        p_sig = float(abs(np.sum(s_mat[elem_arange, idx])) ** 2)
        p_imd = float(abs(np.sum(i_mat[elem_arange, idx])) ** 2)
        p_acs = (
            acs_inv * float(abs(np.sum(b1_mat[elem_arange, idx])) ** 2 + abs(np.sum(b2_mat[elem_arange, idx])) ** 2)
            if use_acs
            else 0.0
        )
        if scenario.regime == "victim_nulling":
            score = -p_imd
        else:
            score = p_sig / (scenario.noise_w + p_imd + p_acs)
        curve_sindr.append(10.0 * np.log10(max(p_sig, 1e-30) / (scenario.noise_w + p_imd + p_acs)))
        curve_imd_dbm.append(10.0 * np.log10(max(p_imd, 1e-30) * 1e3))
        if score > best_score:
            best_score = score
            best_t0 = float(t0)
            best_idx = idx.copy()

    v_sel = V_use[best_idx]
    if hb_lut is not None and require_feasible and V_margin >= 0.0:
        v_sel = enforce_reverse_safe_hb(
            scenario, v_sel, V_use, V_min_req=V_margin, A_check_abs=A_safety_abs
        )

    return v_sel, best_t0, {
        "t0_grid": t0_grid,
        "curve_sindr_db": np.array(curve_sindr),
        "curve_imd_dbm": np.array(curve_imd_dbm),
    }


def _combined_safe_lut_tables(
    scenario: RISScenario,
    hb_lut: HBLookupTable,
    V_margin: float = 0.05,
    A_safety_abs: np.ndarray | None = None,
    require_feasible: bool = True,
):
    """Interpolate HB-LUT at RMS |A_nl| and intersect safety mask with peak PAPR envelope."""
    is_blocker = scenario.regime == "blocker_coexistence"
    v_m_lut = (V_margin + 0.005) if V_margin >= 0.0 else V_margin
    G_el, I_el, _, safe_mask = hb_lut.interpolate_for_amplitudes(
        np.abs(scenario.A_nl),
        V_margin=v_m_lut,
        use_probe=is_blocker,
        require_feasible=require_feasible,
    )
    if A_safety_abs is not None:
        _, _, _, safe_mask_peak = hb_lut.interpolate_for_amplitudes(
            np.asarray(A_safety_abs, dtype=float),
            V_margin=v_m_lut,
            use_probe=is_blocker,
            require_feasible=require_feasible,
        )
        safe_mask = safe_mask & safe_mask_peak
        if require_feasible and not np.all(np.any(safe_mask, axis=1)):
            raise ValueError("Infeasible combined RMS + peak-PAPR safety mask")
    return G_el, I_el, safe_mask


def solve_linear_phase_safe(
    scenario: RISScenario,
    hb_lut: HBLookupTable,
    theta0: float = 0.0,
    V_margin: float = 0.05,
    A_safety_abs: np.ndarray | None = None,
) -> np.ndarray:
    """Equally safe Baseline 1b: Linear-phase matching restricted to reverse-safe bias set."""
    G_el, _, safe_mask = _combined_safe_lut_tables(
        scenario, hb_lut, V_margin=V_margin, A_safety_abs=A_safety_abs, require_feasible=True
    )
    ang_el = np.mod(np.angle(G_el), 2.0 * np.pi)
    idx = _lookup_closest_phase(scenario.theta_ideal + theta0, ang_el, mask=safe_mask)
    v_sel = hb_lut.V_grid[idx]
    if V_margin >= 0.0:
        v_sel = enforce_reverse_safe_hb(
            scenario, v_sel, hb_lut.V_grid, V_min_req=V_margin, A_check_abs=A_safety_abs
        )
    return v_sel


def solve_amplitude_aware_safe(
    scenario: RISScenario,
    hb_lut: HBLookupTable,
    n_theta0: int = 72,
    V_margin: float = 0.05,
    A_safety_abs: np.ndarray | None = None,
) -> np.ndarray:
    """Equally safe Baseline 2b: Amplitude-aware desired-power max over safe_mask + Alg. 2."""
    G_el, _, safe_mask = _combined_safe_lut_tables(
        scenario, hb_lut, V_margin=V_margin, A_safety_abs=A_safety_abs, require_feasible=True
    )
    s_mat = (scenario.h_des * scenario.A_des)[:, None] * G_el
    best_idx = None
    best_p = -1.0
    elem_arange = np.arange(scenario.n_elem)
    for t0 in np.linspace(0.0, 2.0 * np.pi, n_theta0, endpoint=False):
        proj = np.where(safe_mask, np.real(np.exp(-1j * t0) * s_mat), -1e30)
        idx = np.argmax(proj, axis=1)
        p = float(abs(np.sum(s_mat[elem_arange, idx])) ** 2)
        if p > best_p:
            best_p = p
            best_idx = idx
    v_sel = hb_lut.V_grid[best_idx]
    if V_margin >= 0.0:
        v_sel = enforce_reverse_safe_hb(
            scenario, v_sel, hb_lut.V_grid, V_min_req=V_margin, A_check_abs=A_safety_abs
        )
    return v_sel


def _coordinate_optimize_nonlinear(
    s_mat: np.ndarray,
    i_mat: np.ndarray,
    safe_mask: np.ndarray,
    init_idx: np.ndarray,
    mode: str,
    noise_w: float,
    lam_imd: float = 0.0,
    sig_floor_w: float = 0.0,
    n_passes: int = 8,
    order_weights: np.ndarray | None = None,
    stats: dict | None = None,
    b1_mat: np.ndarray | None = None,
    b2_mat: np.ndarray | None = None,
    acs_inv: float = 0.0,
) -> np.ndarray:
    """Strict-improvement discrete coordinate ascent/descent over (s_mat, i_mat[, b1_mat, b2_mat]) tables."""
    t_coord0 = time.perf_counter()
    N_el = s_mat.shape[0]
    idx = init_idx.copy()
    elem_arange = np.arange(N_el)

    for n in range(N_el):
        if not safe_mask[n, idx[n]]:
            if not np.any(safe_mask[n]):
                raise ValueError(f"Element {n} has no feasible bias in safe_mask")
            ok = np.where(safe_mask[n])[0]
            idx[n] = ok[int(np.argmax(np.real(np.conj(s_mat[n, idx[n]]) * s_mat[n, ok])))]

    cur_s = complex(np.sum(s_mat[elem_arange, idx]))
    cur_i = complex(np.sum(i_mat[elem_arange, idx]))
    use_acs = (mode == "sindr") and acs_inv > 0.0 and (b1_mat is not None) and (b2_mat is not None)
    cur_b1 = complex(np.sum(b1_mat[elem_arange, idx])) if use_acs else 0.0j
    cur_b2 = complex(np.sum(b2_mat[elem_arange, idx])) if use_acs else 0.0j
    base_order = np.arange(N_el) if order_weights is None else np.argsort(-order_weights)

    passes_used = 0
    total_moves = 0
    changed = 0
    for p in range(n_passes):
        passes_used = p + 1
        changed = 0
        order = base_order if (p % 2 == 0) else base_order[::-1]
        for n in order:
            s_wo = cur_s - s_mat[n, idx[n]]
            i_wo = cur_i - i_mat[n, idx[n]]
            s_try = s_wo + s_mat[n]
            i_try = i_wo + i_mat[n]
            ps = np.abs(s_try) ** 2
            pi = np.abs(i_try) ** 2
            cur_ps = float(abs(cur_s) ** 2)
            cur_pi = float(abs(cur_i) ** 2)

            improved = False
            if mode == "sindr":
                if use_acs:
                    b1_try = (cur_b1 - b1_mat[n, idx[n]]) + b1_mat[n]
                    b2_try = (cur_b2 - b2_mat[n, idx[n]]) + b2_mat[n]
                    p_acs = acs_inv * (np.abs(b1_try) ** 2 + np.abs(b2_try) ** 2)
                    cur_p_acs = acs_inv * float(abs(cur_b1) ** 2 + abs(cur_b2) ** 2)
                else:
                    p_acs = 0.0
                    cur_p_acs = 0.0
                cur_score = cur_ps / (noise_w + cur_pi + cur_p_acs)
                score = np.where(safe_mask[n], ps / (noise_w + pi + p_acs), -np.inf)
                best = int(np.argmax(score))
                improved = bool(best != idx[n] and score[best] > cur_score)
            elif mode == "lagrangian":
                cur_score = cur_ps - lam_imd * cur_pi
                score = np.where(safe_mask[n], ps - lam_imd * pi, -np.inf)
                best = int(np.argmax(score))
                improved = bool(best != idx[n] and score[best] > cur_score)
            elif mode == "constrained_null":
                feas = safe_mask[n] & (ps >= sig_floor_w)
                if np.any(feas):
                    score = np.where(feas, -pi, -np.inf)
                    best = int(np.argmax(score))
                    if cur_ps >= sig_floor_w:
                        improved = bool(best != idx[n] and (-pi[best] > -cur_pi))
                    else:
                        improved = bool(best != idx[n])
                else:
                    score = np.where(safe_mask[n], ps, -np.inf)
                    best = int(np.argmax(score))
                    improved = bool(best != idx[n] and (cur_ps < sig_floor_w) and (ps[best] > cur_ps))
            else:
                raise ValueError(f"Unknown mode: {mode}")

            if improved:
                cur_s = complex(s_try[best])
                cur_i = complex(i_try[best])
                if use_acs:
                    cur_b1 = complex(b1_try[best])
                    cur_b2 = complex(b2_try[best])
                idx[n] = best
                changed += 1
                total_moves += 1
        if changed == 0:
            break

    if stats is not None:
        stats["passes_used"] = passes_used
        stats["hit_pmax"] = bool(passes_used == n_passes and changed > 0)
        stats["total_moves"] = total_moves
        stats["coord_ms"] = (time.perf_counter() - t_coord0) * 1e3
    return idx


def solve_volterra_spatial_nulling(
    scenario: RISScenario,
    V_grid: np.ndarray,
    mode: str = "sindr",
    lam_imd: float = 100.0,
    max_linear_loss_db: float = 0.25,
    n_passes: int = 8,
) -> np.ndarray:
    """Proposed Method B: Closed-Form Volterra-Guided Spatial IMD3 Nulling."""
    Gs, a3s, _ = volterra_imd3_kernel(
        scenario.cell, V_grid, df_hz=scenario.df_hz, f1_hz=scenario.freq_nl1_hz
    )
    ph_imd = scenario.imd_drive_phase_factor
    s_mat = (scenario.h_des * scenario.A_des)[:, None] * Gs[None, :]
    i_mat = (scenario.h_vic * (np.abs(scenario.A_nl) ** 3) * ph_imd)[:, None] * a3s[None, :]
    safe_mask = np.ones((scenario.n_elem, len(V_grid)), dtype=bool)

    v_init, _, _ = solve_common_phase_opt(scenario, V_grid, n_theta0=72, require_feasible=False)
    init_idx = np.array([int(np.argmin(np.abs(V_grid - v))) for v in v_init])
    p_sig_init = float(abs(np.sum(s_mat[np.arange(scenario.n_elem), init_idx])) ** 2)
    sig_floor_w = p_sig_init * (10.0 ** (-max_linear_loss_db / 10.0))

    opt_idx = _coordinate_optimize_nonlinear(
        s_mat=s_mat,
        i_mat=i_mat,
        safe_mask=safe_mask,
        init_idx=init_idx,
        mode=mode,
        noise_w=scenario.noise_w,
        lam_imd=lam_imd,
        sig_floor_w=sig_floor_w,
        n_passes=n_passes,
        order_weights=np.abs(scenario.A_nl) ** 3,
    )
    return V_grid[opt_idx]


def solve_linear_acs_safe(
    scenario: RISScenario,
    hb_lut: HBLookupTable,
    V_margin: float = 0.05,
    n_passes: int = 10,
    A_safety_abs: np.ndarray | None = None,
    stats: dict | None = None,
) -> np.ndarray:
    """Matched finite-ACS Linear-model Baseline: small-signal G(f) + ACS objective + Alg. 2."""
    _, _, safe_mask = _combined_safe_lut_tables(
        scenario, hb_lut, V_margin=V_margin, A_safety_abs=A_safety_abs, require_feasible=True
    )
    V_use = hb_lut.V_grid
    G0, _, _, _ = linear_transfer(scenario.cell, V_use, 2.0 * np.pi * scenario.freq_des_hz)
    s_mat = (scenario.h_des * scenario.A_des)[:, None] * G0[None, :]
    i_mat = np.zeros_like(s_mat)
    ang_table = np.broadcast_to(np.mod(np.angle(G0), 2.0 * np.pi)[None, :], (scenario.n_elem, len(V_use)))

    is_blocker = scenario.regime == "blocker_coexistence"
    use_acs = (
        is_blocker
        and np.isfinite(scenario.acs_db)
        and (scenario.h_ue_blk1 is not None)
        and (scenario.h_ue_blk2 is not None)
    )
    if use_acs:
        G1, _, _, _ = linear_transfer(scenario.cell, V_use, 2.0 * np.pi * scenario.freq_nl1_hz)
        G2, _, _, _ = linear_transfer(scenario.cell, V_use, 2.0 * np.pi * scenario.freq_nl2_hz)
        b1_mat = (scenario.h_ue_blk1 * scenario.A_nl)[:, None] * G1[None, :]
        b2_mat = (scenario.h_ue_blk2 * scenario.A_nl2)[:, None] * G2[None, :]
        acs_inv = 10.0 ** (-scenario.acs_db / 10.0)
    else:
        b1_mat = b2_mat = None
        acs_inv = 0.0

    best_score = -1e30
    init_idx = None
    elem_arange = np.arange(scenario.n_elem)
    for t0 in np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False):
        idx = _lookup_closest_phase(scenario.theta_ideal + t0, ang_table, mask=safe_mask)
        p_sig = float(abs(np.sum(s_mat[elem_arange, idx])) ** 2)
        p_acs = (
            acs_inv * float(abs(np.sum(b1_mat[elem_arange, idx])) ** 2 + abs(np.sum(b2_mat[elem_arange, idx])) ** 2)
            if use_acs
            else 0.0
        )
        score = p_sig / (scenario.noise_w + p_acs)
        if score > best_score:
            best_score = score
            init_idx = idx.copy()

    opt_idx = _coordinate_optimize_nonlinear(
        s_mat=s_mat,
        i_mat=i_mat,
        safe_mask=safe_mask,
        init_idx=init_idx,
        mode="sindr",
        noise_w=scenario.noise_w,
        n_passes=n_passes,
        order_weights=np.abs(scenario.A_nl) ** 3,
        stats=stats,
        b1_mat=b1_mat,
        b2_mat=b2_mat,
        acs_inv=acs_inv,
    )
    v_sel = V_use[opt_idx]
    if V_margin >= 0.0:
        v_sel = enforce_reverse_safe_hb(
            scenario, v_sel, V_use, V_min_req=V_margin, A_check_abs=A_safety_abs
        )
    return v_sel


def solve_volterra_safe(
    scenario: RISScenario,
    hb_lut: HBLookupTable,
    mode: str = "sindr",
    lam_imd: float = 100.0,
    max_linear_loss_db: float = 0.25,
    V_margin: float = 0.05,
    n_passes: int = 10,
    A_safety_abs: np.ndarray | None = None,
    use_acs: bool = True,
    stats: dict | None = None,
) -> np.ndarray:
    """Equally safe Baseline 4b: Volterra-guided opt restricted to identical safe_mask + ACS + Alg. 2."""
    _, _, safe_mask = _combined_safe_lut_tables(
        scenario, hb_lut, V_margin=V_margin, A_safety_abs=A_safety_abs, require_feasible=True
    )
    V_use = hb_lut.V_grid
    G0, _, _, _ = linear_transfer(scenario.cell, V_use, 2.0 * np.pi * scenario.freq_des_hz)
    _, a3s, _ = volterra_imd3_kernel(
        scenario.cell, V_use, df_hz=scenario.df_hz, f1_hz=scenario.freq_nl1_hz
    )
    ph_imd = scenario.imd_drive_phase_factor
    s_mat = (scenario.h_des * scenario.A_des)[:, None] * G0[None, :]
    i_mat = (scenario.h_vic * (np.abs(scenario.A_nl) ** 3) * ph_imd)[:, None] * a3s[None, :]
    ang_table = np.broadcast_to(np.mod(np.angle(G0), 2.0 * np.pi)[None, :], (scenario.n_elem, len(V_use)))

    is_blocker = scenario.regime == "blocker_coexistence"
    do_acs = (
        use_acs
        and is_blocker
        and np.isfinite(scenario.acs_db)
        and (scenario.h_ue_blk1 is not None)
        and (scenario.h_ue_blk2 is not None)
    )
    if do_acs:
        G1, _, _, _ = linear_transfer(scenario.cell, V_use, 2.0 * np.pi * scenario.freq_nl1_hz)
        G2, _, _, _ = linear_transfer(scenario.cell, V_use, 2.0 * np.pi * scenario.freq_nl2_hz)
        b1_mat = (scenario.h_ue_blk1 * scenario.A_nl)[:, None] * G1[None, :]
        b2_mat = (scenario.h_ue_blk2 * scenario.A_nl2)[:, None] * G2[None, :]
        acs_inv = 10.0 ** (-scenario.acs_db / 10.0)
    else:
        b1_mat = b2_mat = None
        acs_inv = 0.0

    best_score = -1e30
    init_idx = None
    elem_arange = np.arange(scenario.n_elem)
    for t0 in np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False):
        idx = _lookup_closest_phase(scenario.theta_ideal + t0, ang_table, mask=safe_mask)
        p_sig = float(abs(np.sum(s_mat[elem_arange, idx])) ** 2)
        p_imd = float(abs(np.sum(i_mat[elem_arange, idx])) ** 2)
        p_acs = (
            acs_inv * float(abs(np.sum(b1_mat[elem_arange, idx])) ** 2 + abs(np.sum(b2_mat[elem_arange, idx])) ** 2)
            if do_acs
            else 0.0
        )
        score = -p_imd if scenario.regime == "victim_nulling" else p_sig / (scenario.noise_w + p_imd + p_acs)
        if score > best_score:
            best_score = score
            init_idx = idx.copy()

    p_sig_init = float(abs(np.sum(s_mat[elem_arange, init_idx])) ** 2)
    sig_floor_w = p_sig_init * (10.0 ** (-max_linear_loss_db / 10.0))
    opt_idx = _coordinate_optimize_nonlinear(
        s_mat=s_mat,
        i_mat=i_mat,
        safe_mask=safe_mask,
        init_idx=init_idx,
        mode=mode,
        noise_w=scenario.noise_w,
        lam_imd=lam_imd,
        sig_floor_w=sig_floor_w,
        n_passes=n_passes,
        order_weights=np.abs(scenario.A_nl) ** 3,
        stats=stats,
        b1_mat=b1_mat,
        b2_mat=b2_mat,
        acs_inv=acs_inv,
    )
    v_sel = V_use[opt_idx]
    if V_margin >= 0.0:
        v_sel = enforce_reverse_safe_hb(
            scenario, v_sel, V_use, V_min_req=V_margin, A_check_abs=A_safety_abs
        )
    return v_sel


def solve_hb_lut_nonlinear_opt(
    scenario: RISScenario,
    hb_lut: HBLookupTable,
    mode: str = "sindr",
    lam_imd: float = 100.0,
    max_linear_loss_db: float = 0.25,
    V_margin: float = 0.05,
    n_passes: int = 10,
    A_safety_abs: np.ndarray | None = None,
    stats: dict | None = None,
) -> np.ndarray:
    """Proposed Method C: Large-Signal HB-LUT Forward-Conduction-Safe Optimizer.

    When `A_safety_abs` is provided, reverse-bias safety (`safe_mask` and final
    `enforce_reverse_safe_hb`) is enforced at the peak PAPR envelope `A_safety_abs`
    while the beamforming objective is optimized at true RMS amplitude `|A_nl|`.
    """
    t_total0 = time.perf_counter()
    ph_imd = scenario.imd_drive_phase_factor
    G_el, I_el, safe_mask = _combined_safe_lut_tables(
        scenario, hb_lut, V_margin=V_margin, A_safety_abs=A_safety_abs, require_feasible=True
    )

    V_use = hb_lut.V_grid
    s_mat = (scenario.h_des * scenario.A_des)[:, None] * G_el
    i_mat = (scenario.h_vic * ph_imd)[:, None] * I_el
    is_blocker = scenario.regime == "blocker_coexistence"
    use_acs = (
        is_blocker
        and np.isfinite(scenario.acs_db)
        and (scenario.h_ue_blk1 is not None)
        and (scenario.h_ue_blk2 is not None)
    )
    if use_acs:
        G1_el, G2_el = hb_lut.interpolate_blocker_gammas(np.abs(scenario.A_nl))
        b1_mat = (scenario.h_ue_blk1 * scenario.A_nl)[:, None] * G1_el
        b2_mat = (scenario.h_ue_blk2 * scenario.A_nl2)[:, None] * G2_el
        acs_inv = 10.0 ** (-scenario.acs_db / 10.0)
    else:
        b1_mat = b2_mat = None
        acs_inv = 0.0

    t_init0 = time.perf_counter()
    v_init, _, _ = solve_common_phase_opt(
        scenario, V_use, n_theta0=72, hb_lut=hb_lut, V_margin=V_margin,
        require_feasible=True, A_safety_abs=A_safety_abs,
    )
    init_ms = (time.perf_counter() - t_init0) * 1e3
    init_idx = np.array([int(np.argmin(np.abs(V_use - v))) for v in v_init])
    p_sig_init = float(abs(np.sum(s_mat[np.arange(scenario.n_elem), init_idx])) ** 2)
    sig_floor_w = p_sig_init * (10.0 ** (-max_linear_loss_db / 10.0))

    coord_stats: dict = {}
    opt_idx = _coordinate_optimize_nonlinear(
        s_mat=s_mat,
        i_mat=i_mat,
        safe_mask=safe_mask,
        init_idx=init_idx,
        mode=mode,
        noise_w=scenario.noise_w,
        lam_imd=lam_imd,
        sig_floor_w=sig_floor_w,
        n_passes=n_passes,
        order_weights=np.abs(scenario.A_nl) ** 3,
        stats=coord_stats,
        b1_mat=b1_mat,
        b2_mat=b2_mat,
        acs_inv=acs_inv,
    )
    v_sel = V_use[opt_idx]
    t_alg20 = time.perf_counter()
    if V_margin >= 0.0:
        v_sel = enforce_reverse_safe_hb(
            scenario, v_sel, V_use, V_min_req=V_margin, A_check_abs=A_safety_abs
        )
    alg2_ms = (time.perf_counter() - t_alg20) * 1e3
    if stats is not None:
        stats.update({
            "init_ms": init_ms,
            **coord_stats,
            "alg2_proj_ms": alg2_ms,
            "total_ms": (time.perf_counter() - t_total0) * 1e3,
        })
    return v_sel
