"""Passive Varactor-Diode RIS Unit-Cell Nonlinear Physics Engine.

Strictly independent physics-first implementation:
  1. Unit-cell presets (supporting both simplified 2-node `lumped_2node` and
     manufacturer Fig. 5 / Fig. 4 3-node `shunt_cp_3node` package topologies):
     - `abeywickrama_2p4g`: Modeled 2.4 GHz reference cell (`lumped_2node`) using
       the parallel RLC topology and L1/L2/Z0/f from Abeywickrama et al. (IEEE
       TCOM 2020) paired with R_eff = 1.0 Ohm and a synthetic hyperabrupt C-V law.
     - `smv1231_2p4g`: 2.4 GHz cell using Skyworks SMV1231 Table 5 parameters
       (Document 200058AB: Cj0=1.88 pF, Vj=10.13 V, M=4.999, Rs=2.50 Ohm,
       Cp=0.44 pF) in the exact manufacturer Fig. 5 3-node package topology
       (`shunt_cp_3node`, Cp shunting Rs + junction behind total L2; charge-only
       reverse-biased model).
     - `smv2019_3p5g`: Synthetic low-loss 3.5 GHz cell borrowing SMV2019
       C-V/Cp parameters (Document 200074T Table 5 & Fig. 4 `shunt_cp_3node`
       layout) with reduced modeled R_eff = 2.0 Ohm (datasheet Rs = 4.8 Ohm
       yields ~85 deg phase span in this unoptimized L1/L2 cell).
  2. Optional passive baseband/DC bias-feed network impedance Z_bias(omega) =
     R_bias || (j*omega*L_bp + 1/(j*omega*C_bp)) resonant short at carrier f0,
     exposing baseband termination sensitivity at difference frequency df.
  3. Exact closed-form 3rd-order Volterra kernel a_3(V) including both direct
     cubic C''(V) and cascaded quadratic C'(V)^2 mixing at 2*w1 and w1 - w2,
     valid for both 2-node and 3-node package topologies and arbitrary f1_hz.
  4. Exact 2D half-spectrum damped Newton-Raphson Harmonic Balance solver
     (default n_harm=9, grid_n=25) with analytic Toeplitz Jacobian, 127x127
     oversampled + exact Fourier Lipschitz continuous-time minimum bound,
     sampled waveform minimum tracking, exact pumped conversion-matrix probe
     (including conjugate image Gamma_probe_conj_imd), and strict energy passivity.
  5. Fast 2D Large-Signal HB Lookup Table (HB-LUT) with strict feasibility
     enforcement (no silent out-of-range fallback).
  6. Exact Full-Passband Multi-Carrier OFDM Harmonic Balance solver supporting
     arbitrary n_harm_band >= 1, configurable mixing_halfwidth, 8x oversampled +
     Fourier Lipschitz continuous-time minimum bound, sampled waveform witness,
     passivity reporting, and batched pumped conversion-matrix probe extraction.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

Z0_FREE_SPACE = 377.0  # Free-space wave impedance (Ohms)
C_LIGHT = 299792458.0  # Speed of light (m/s)


@dataclass(frozen=True)
class VaractorCellSpec:
    """Equivalent RLC + hyperabrupt varactor unit-cell specification."""

    name: str
    freq_hz: float
    L1: float          # Bottom/shunt inductance (H)
    L2: float          # Top/series inductance (H)
    R_eff: float       # Effective series ohmic resistance (Ohms)
    Cj0: float         # Zero-bias junction capacitance (F)
    Vj: float          # Junction built-in / fit potential (V)
    M: float           # Capacitance grading exponent
    Cp: float          # Package parasitic capacitance (F)
    V_min: float = 0.2 # Minimum reverse DC bias (V)
    V_max: float = 20.0
    Z0: float = Z0_FREE_SPACE
    topology: str = "lumped_2node"  # "lumped_2node" | "shunt_cp_3node"
    R_bias: float = 0.0             # Baseband bias-feed resistance (Ohms); 0.0 = ideal short
    C_bp: float = 0.5e-12           # Series-LC bypass trap capacitance tuned to freq_hz

    @property
    def wavelength(self) -> float:
        return C_LIGHT / self.freq_hz

    @property
    def omega0(self) -> float:
        return 2.0 * np.pi * self.freq_hz

    @property
    def element_area(self) -> float:
        return (0.5 * self.wavelength) ** 2

    def C_j(self, v: np.ndarray | float) -> np.ndarray | float:
        """Junction-only capacitance C_j(v) (excludes package Cp)."""
        return self.Cj0 * np.power(1.0 + v / self.Vj, -self.M)

    def C(self, v: np.ndarray | float) -> np.ndarray | float:
        """Total bias-dependent varactor capacitance C_j(v) + Cp."""
        return self.C_j(v) + self.Cp

    def C_nl(self, v: np.ndarray | float) -> np.ndarray | float:
        """Capacitance inside the nonlinear branch (C_j + Cp for 2-node, C_j for 3-node)."""
        if self.topology == "shunt_cp_3node":
            return self.C_j(v)
        return self.C_j(v) + self.Cp

    def dC_dv(self, v: np.ndarray | float) -> np.ndarray | float:
        return -self.Cj0 * (self.M / self.Vj) * np.power(1.0 + v / self.Vj, -self.M - 1.0)

    def d2C_dv2(self, v: np.ndarray | float) -> np.ndarray | float:
        return (
            self.Cj0
            * (self.M * (self.M + 1.0) / (self.Vj ** 2))
            * np.power(1.0 + v / self.Vj, -self.M - 2.0)
        )

    def Q_rel(self, V_bias: float, vc_ac: np.ndarray | float) -> np.ndarray | float:
        """Exact nonlinear charge Q(V_bias + vc_ac) - Q(V_bias) for the nonlinear branch."""
        u0 = 1.0 + V_bias / self.Vj
        u1 = 1.0 + (V_bias + vc_ac) / self.Vj
        if abs(self.M - 1.0) < 1e-9:
            q_j = self.Cj0 * self.Vj * np.log(u1 / u0)
        else:
            p1 = 1.0 - self.M
            q_j = self.Cj0 * (self.Vj / p1) * (np.power(u1, p1) - np.power(u0, p1))
        if self.topology == "shunt_cp_3node":
            return q_j
        return q_j + self.Cp * vc_ac


PRESETS: dict[str, VaractorCellSpec] = {
    # Modeled reference cell: Abeywickrama et al. (IEEE TCOM 2020) L1/L2/Z0/f + synthetic C-V (2-node)
    "abeywickrama_2p4g": VaractorCellSpec(
        name="Modeled-2.4G (TCOM20 RLC + Synth C-V)",
        freq_hz=2.4e9,
        L1=2.5e-9,
        L2=0.7e-9,
        R_eff=1.0,
        Cj0=2.25e-12,
        Vj=1.5,
        M=0.8,
        Cp=0.40e-12,
        V_min=0.2,
        V_max=20.0,
        topology="lumped_2node",
    ),
    # Skyworks SMV1231 Table 5 parameters in exact Fig. 5 3-node Cp-shunt topology (charge-only)
    "smv1231_2p4g": VaractorCellSpec(
        name="SMV1231-2.4G (Skyworks Fig. 5 3-Node)",
        freq_hz=2.4e9,
        L1=2.5e-9,
        L2=0.7e-9,
        R_eff=2.5,
        Cj0=1.88e-12,
        Vj=10.13,
        M=4.999,
        Cp=0.44e-12,
        V_min=0.2,
        V_max=15.0,
        topology="shunt_cp_3node",
    ),
    # Synthetic low-loss 3.5 GHz cell borrowing SMV2019 C-V/Cp & Fig. 4 3-node layout (hypothetical R_eff=2.0)
    "smv2019_3p5g": VaractorCellSpec(
        name="Synthetic-3.5G (Low-Loss 3-Node, R_eff=2.0)",
        freq_hz=3.5e9,
        L1=1.6e-9,
        L2=0.45e-9,
        R_eff=2.0,
        Cj0=2.25e-12,
        Vj=3.5,
        M=1.4,
        Cp=0.07e-12,
        V_min=0.2,
        V_max=20.0,
        topology="shunt_cp_3node",
    ),
}


def _network_coeffs(cell: VaractorCellSpec, W: np.ndarray | float):
    """Exact Thevenin reduction at the nonlinear junction for 2-node or 3-node topology.

    Returns (Z_ext, D_p, Z_rest, L_p, src_fac, alpha_p, beta_p) such that:
      - Harmonic balance equation at each harmonic is: v_j + L_p * Q_nl(v_j) = src_fac * V_inc
      - Port voltage reconstruction is: V_port = alpha_p * v_j + beta_p * (j*W * Q_nl(v_j))
    """
    Z1 = 1j * W * cell.L1
    Z_ext = (cell.Z0 * Z1) / (cell.Z0 + Z1)
    src_port = (2.0 * Z1) / (cell.Z0 + Z1)
    if cell.R_bias > 0.0:
        L_bp = 1.0 / ((cell.omega0 ** 2) * cell.C_bp)
        Z_lc = 1j * W * L_bp + 1.0 / (1j * W * cell.C_bp)
        Z_bias = (cell.R_bias * Z_lc) / (cell.R_bias + Z_lc)
    else:
        Z_bias = 0.0
    R_tot = cell.R_eff + Z_bias

    if cell.topology == "lumped_2node":
        D_p = np.ones_like(W, dtype=complex) if isinstance(W, np.ndarray) else 1.0 + 0.0j
        Z_lr = 1j * W * cell.L2 + R_tot
        Z_rest = Z_lr + Z_ext
        L_p = 1j * W * Z_rest
        src_fac = src_port
        alpha_p = D_p
        beta_p = Z_lr
    elif cell.topology == "shunt_cp_3node":
        Z_left = Z_ext + 1j * W * cell.L2
        D_p = 1.0 + 1j * W * cell.Cp * Z_left
        Z_A = Z_left / D_p
        Z_rest = R_tot + Z_A
        L_p = 1j * W * Z_rest
        src_fac = src_port / D_p
        alpha_p = 1.0 - (W ** 2) * cell.L2 * cell.Cp
        beta_p = R_tot * alpha_p + 1j * W * cell.L2
    else:
        raise ValueError(f"Unknown VaractorCellSpec topology: {cell.topology!r}")
    return Z_ext, D_p, Z_rest, L_p, src_fac, alpha_p, beta_p


def linear_transfer(
    cell: VaractorCellSpec, V_bias: np.ndarray | float, omega: float
) -> tuple[np.ndarray | complex, np.ndarray | complex, np.ndarray | complex, np.ndarray | complex]:
    """Exact linear transfer functions (Gamma, H_v, Z_th, K_nl) at angular frequency omega."""
    C0 = cell.C_nl(V_bias)
    Z_ext, D_p, Z_rest, L_p, src_fac, alpha_p, beta_p = _network_coeffs(cell, omega)
    denom = 1.0 + L_p * C0
    H_v = src_fac / denom
    I_j_per_inc = (1j * omega * C0) * H_v
    Gamma = alpha_p * H_v + beta_p * I_j_per_inc - 1.0
    Z_th = Z_rest / denom
    K_nl = -(Z_ext / D_p) / denom
    return Gamma, H_v, Z_th, K_nl


def volterra_imd3_kernel(
    cell: VaractorCellSpec,
    V_bias: np.ndarray | float,
    df_hz: float = 2.0e6,
    f1_hz: float | None = None,
    return_components: bool = False,
):
    """Closed-form 3rd-order Volterra kernel a_3(V) for IMD3 at 2*f1 - f2."""
    f1 = cell.freq_hz if f1_hz is None else float(f1_hz)
    w1 = 2.0 * np.pi * f1
    w2 = 2.0 * np.pi * (f1 + df_hz)
    w_imd = 2.0 * w1 - w2
    w_21 = 2.0 * w1
    w_dw = w1 - w2

    G1, Hv1, _, _ = linear_transfer(cell, V_bias, w1)
    _, Hv2, _, _ = linear_transfer(cell, V_bias, w2)
    _, _, Zth_21, _ = linear_transfer(cell, V_bias, w_21)
    _, _, Zth_dw, _ = linear_transfer(cell, V_bias, w_dw)
    _, _, _, K_imd = linear_transfer(cell, V_bias, w_imd)

    q2 = 0.5 * cell.dC_dv(V_bias)
    q3 = (1.0 / 6.0) * cell.d2C_dv2(V_bias)

    U_21 = -Zth_21 * (1j * w_21 * (0.5 * q2 * (Hv1 ** 2)))
    U_dw = -Zth_dw * (1j * w_dw * (q2 * Hv1 * np.conj(Hv2)))

    pref = K_imd * (1j * w_imd)
    a3_direct = pref * (0.75 * q3 * (Hv1 ** 2) * np.conj(Hv2))
    a3_casc_21 = pref * (q2 * U_21 * np.conj(Hv2))
    a3_casc_dw = pref * (q2 * U_dw * Hv1)
    a3 = a3_direct + a3_casc_21 + a3_casc_dw

    if return_components:
        return G1, a3, Hv1, a3_direct, a3_casc_21, a3_casc_dw
    return G1, a3, Hv1


@dataclass
class HBTwoToneResult:
    Gamma: complex
    Gamma_probe_imd: complex      # Exact pumped weak-signal direct gain at 2*f1 - f2
    Gamma_probe_conj_imd: complex # Conjugate image conversion at 2*f1 - f2
    vref_imd: complex
    a3_eff: complex
    min_vc_total: float           # Dense oversampled minus exact Fourier-Lipschitz lower bound
    residual: float
    p_inc_w: float
    p_ref_total_w: float
    passivity_ratio: float
    min_vc_sampled: float = 0.0   # Minimum over sampled time/oversampled grids (before Lipschitz subtraction)
    Gamma_f2: complex = 0.0j      # Exact large-signal reflection gain at tone f2 = f1 + df


_HB_GRID_CACHE: dict[tuple, dict] = {}


def _get_hb_grid(
    cell: VaractorCellSpec, df_hz: float, n_harm: int, grid_n: int, f1_hz: float | None = None
) -> dict:
    if abs(df_hz) < 1.0:
        raise ValueError(f"df_hz={df_hz} must be nonzero (>= 1 Hz) for two-tone Harmonic Balance")
    f1 = cell.freq_hz if f1_hz is None else float(f1_hz)
    key = (cell, f1, float(df_hz), n_harm, grid_n)
    cached = _HB_GRID_CACHE.get(key)
    if cached is not None:
        return cached

    w1 = 2.0 * np.pi * f1
    w2 = 2.0 * np.pi * (f1 + df_hz)
    N1 = N2 = grid_n
    if N1 < 2 * n_harm + 3:
        raise ValueError(f"grid_n={grid_n} too small for n_harm={n_harm}; need >= {2 * n_harm + 3}")
    k1_arr = np.fft.fftfreq(N1, d=1.0 / N1).astype(int)
    k2_arr = np.fft.fftfreq(N2, d=1.0 / N2).astype(int)
    K1, K2 = np.meshgrid(k1_arr, k2_arr, indexing="ij")
    W = K1 * w1 + K2 * w2

    pos_mask = ((np.abs(K1) + np.abs(K2)) <= n_harm) & ((K1 > 0) | ((K1 == 0) & (K2 > 0)))
    pos_coords = np.argwhere(pos_mask)
    M = len(pos_coords)
    pos_r = pos_coords[:, 0]
    pos_c = pos_coords[:, 1]
    neg_r = (-pos_r) % N1
    neg_c = (-pos_c) % N2

    W_p = W[pos_r, pos_c]
    _, _, Z_rest_p, L_p, src_fac, alpha_p, beta_p = _network_coeffs(cell, W_p)

    idx_10 = int(np.where((K1[pos_r, pos_c] == 1) & (K2[pos_r, pos_c] == 0))[0][0])
    idx_01 = int(np.where((K1[pos_r, pos_c] == 0) & (K2[pos_r, pos_c] == 1))[0][0])
    idx_imd = int(np.where((K1[pos_r, pos_c] == 2) & (K2[pos_r, pos_c] == -1))[0][0])

    dr = (pos_r[:, None] - pos_r[None, :]) % N1
    dc = (pos_c[:, None] - pos_c[None, :]) % N2
    sr = (pos_r[:, None] - neg_r[None, :]) % N1
    sc = (pos_c[:, None] - neg_c[None, :]) % N2

    # Dense oversampled grid + exact Fourier Lipschitz bound for certified continuous-time minimum (R2)
    N_fine = max(127, 4 * grid_n + 1)
    k1_s = k1_arr[pos_r]
    k2_s = k2_arr[pos_c]
    fine_pos_r = k1_s % N_fine
    fine_pos_c = k2_s % N_fine
    fine_neg_r = (-k1_s) % N_fine
    fine_neg_c = (-k2_s) % N_fine

    cached = dict(
        w1=w1, N1=N1, N2=N2, M=M, pos_r=pos_r, pos_c=pos_c, neg_r=neg_r, neg_c=neg_c,
        W_p=W_p, Z_rest_p=Z_rest_p, L_p=L_p, alpha_p=alpha_p, beta_p=beta_p,
        idx_10=idx_10, idx_01=idx_01, idx_imd=idx_imd,
        dr=dr, dc=dc, sr=sr, sc=sc,
        src_fac=src_fac,
        eye_M=np.eye(M, dtype=complex),
        N_fine=N_fine,
        k1_s=k1_s, k2_s=k2_s,
        fine_pos_r=fine_pos_r, fine_pos_c=fine_pos_c,
        fine_neg_r=fine_neg_r, fine_neg_c=fine_neg_c,
    )
    _HB_GRID_CACHE[key] = cached
    return cached


def solve_hb_two_tone(
    cell: VaractorCellSpec,
    V_bias: float,
    A1: complex | float,
    A2: complex | float | None = None,
    df_hz: float = 2.0e6,
    f1_hz: float | None = None,
    n_harm: int = 9,
    grid_n: int = 25,
    tol: float = 1e-12,
    max_iter: int = 30,
    compute_probe: bool = False,
) -> HBTwoToneResult:
    """Exact 2D half-spectrum damped Newton-Raphson Harmonic Balance solver.

    Solves the exact nonlinear charge-conservation equation across all two-tone
    intermodulation products |k1| + |k2| <= n_harm on an odd grid_n x grid_n
    2D FFT grid (for either 2-node or 3-node package topology). When
    `compute_probe=True`, extracts the exact pumped small-signal Floquet probe
    gain at 2*f1 - f2 from the converged Jacobian.
    """
    if A2 is None:
        A2 = A1
    A1 = complex(A1)
    A2 = complex(A2)
    g = _get_hb_grid(cell, df_hz, n_harm, grid_n, f1_hz=f1_hz)
    N1, N2, M = g["N1"], g["N2"], g["M"]
    pos_r, pos_c, neg_r, neg_c = g["pos_r"], g["pos_c"], g["neg_r"], g["neg_c"]
    W_p, Z_rest_p, L_p = g["W_p"], g["Z_rest_p"], g["L_p"]
    alpha_p, beta_p = g["alpha_p"], g["beta_p"]
    idx_10, idx_01, idx_imd = g["idx_10"], g["idx_01"], g["idx_imd"]
    dr, dc, sr, sc, eye_M = g["dr"], g["dc"], g["sr"], g["sc"], g["eye_M"]

    Vinc_p = np.zeros(M, dtype=complex)
    Vinc_p[idx_10] = 0.5 * A1
    Vinc_p[idx_01] = 0.5 * A2
    S_p = g["src_fac"] * Vinc_p

    v_barrier = -0.94 * cell.Vj
    if V_bias <= v_barrier:
        raise ValueError(f"Bias V={V_bias:.3f}V is at/below forward-conduction barrier {v_barrier:.3f}V")
    spec_buf = np.zeros((N1, N2), dtype=complex)

    def unpack(x_real: np.ndarray):
        z = x_real[:M] + 1j * x_real[M:]
        spec_buf.fill(0.0)
        spec_buf[pos_r, pos_c] = z
        spec_buf[neg_r, neg_c] = np.conj(z)
        vc_t = np.fft.ifft2(spec_buf * (N1 * N2)).real
        return z, vc_t

    def residual(x_real: np.ndarray, S_cur: np.ndarray):
        z, vc_t = unpack(x_real)
        if np.min(V_bias + vc_t) <= v_barrier:
            return None, None, None
        q_t = cell.Q_rel(V_bias, vc_t)
        Qh = np.fft.fft2(q_t) / (N1 * N2)
        rc = z + L_p * Qh[pos_r, pos_c] - S_cur
        return np.concatenate([rc.real, rc.imag]), vc_t, Qh

    def build_jacobian(vc_t: np.ndarray) -> np.ndarray:
        C_hat = np.fft.fft2(cell.C_nl(V_bias + vc_t)) / (N1 * N2)
        A_mat = eye_M + L_p[:, None] * C_hat[dr, dc]
        B_mat = L_p[:, None] * C_hat[sr, sc]
        J = np.empty((2 * M, 2 * M), dtype=float)
        ApB = A_mat + B_mat
        AmB = A_mat - B_mat
        J[:M, :M] = ApB.real
        J[:M, M:] = -AmB.imag
        J[M:, :M] = ApB.imag
        J[M:, M:] = AmB.real
        return J

    def solve_for_source(x_init: np.ndarray, S_cur: np.ndarray, cur_tol: float, cur_max: int):
        x = x_init.copy()
        r, vc_t, Qh = residual(x, S_cur)
        if r is None:
            return None, None, None, None
        for _ in range(cur_max):
            err = float(np.max(np.abs(r)))
            if err < cur_tol:
                return x, r, vc_t, Qh
            J = build_jacobian(vc_t)
            dx = np.linalg.solve(J, -r)
            cur_norm = float(np.linalg.norm(r))
            step = 1.0
            accepted = False
            while step >= 1e-4:
                xn = x + step * dx
                rn, vtn, Qhn = residual(xn, S_cur)
                if rn is not None and float(np.linalg.norm(rn)) < (1.0 - 1e-4 * step) * cur_norm:
                    x, r, vc_t, Qh = xn, rn, vtn, Qhn
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                return None, None, None, None
        return None, None, None, None

    C0 = float(cell.C_nl(V_bias))
    z0 = S_p / (1.0 + L_p * C0)
    x0 = np.concatenate([z0.real, z0.imag])

    sol = solve_for_source(x0, S_p, tol, max_iter)
    if sol[0] is None:
        x = np.zeros(2 * M)
        alpha = 0.0
        d_alpha = 0.2
        while alpha < 1.0 - 1e-12:
            next_alpha = min(1.0, alpha + d_alpha)
            sub_tol = tol if next_alpha >= 1.0 - 1e-12 else 1e-9
            sub = solve_for_source(x, next_alpha * S_p, sub_tol, max_iter)
            if sub[0] is not None:
                x = sub[0]
                alpha = next_alpha
                d_alpha = min(0.35, d_alpha * 1.4)
                sol = sub
            else:
                d_alpha *= 0.5
                if d_alpha < 1e-3:
                    raise ValueError(
                        f"HB forward-conduction / divergence at V={V_bias:.3f}V, |A1|={abs(A1):.4f}V"
                    )

    x_fin, r_fin, vc_t, Qh = sol
    z_fin, vc_t = unpack(x_fin)
    I_j_p = 1j * W_p * Qh[pos_r, pos_c]
    V_port_p = alpha_p * z_fin + beta_p * I_j_p
    V_ref_p = V_port_p - Vinc_p

    vref_f1 = 2.0 * V_ref_p[idx_10]
    vref_f2 = 2.0 * V_ref_p[idx_01]
    vref_imd = 2.0 * V_ref_p[idx_imd]

    # Certified continuous-time lower bound:
    # Every point (phi1, phi2) in [0, 2pi)^2 is within L1-distance <= pi/Nf of a grid point,
    # and |d vc / d phi_i| <= sum_k |2 z_k| |k_i|. Thus min_cont >= min_grid - (pi/Nf)*sum(|2 z_k|(|k1|+|k2|)).
    Nf = g["N_fine"]
    spec_fine = np.zeros((Nf, Nf), dtype=complex)
    spec_fine[g["fine_pos_r"], g["fine_pos_c"]] = z_fin
    spec_fine[g["fine_neg_r"], g["fine_neg_c"]] = np.conj(z_fin)
    vc_fine = np.fft.ifft2(spec_fine * (Nf * Nf)).real
    lipschitz_err = (np.pi / Nf) * float(np.sum(2.0 * np.abs(z_fin) * (np.abs(g["k1_s"]) + np.abs(g["k2_s"]))))
    min_vc_sampled = float(V_bias + min(np.min(vc_t), np.min(vc_fine)))
    min_vc = float(min_vc_sampled - lipschitz_err)

    p_inc = float(np.sum(2.0 * np.abs(Vinc_p) ** 2 / cell.Z0))
    p_ref = float(np.sum(2.0 * np.abs(V_ref_p) ** 2 / cell.Z0))
    denom_a3 = (A1 ** 2) * np.conj(A2)
    a3_eff = vref_imd / denom_a3 if abs(denom_a3) > 1e-30 else 0.0j
    Gamma = vref_f1 / A1 if abs(A1) > 1e-30 else linear_transfer(cell, V_bias, g["w1"])[0]
    f1_val = cell.freq_hz if f1_hz is None else float(f1_hz)
    w2_val = 2.0 * np.pi * (f1_val + df_hz)
    Gamma_f2 = vref_f2 / A2 if abs(A2) > 1e-30 else linear_transfer(cell, V_bias, w2_val)[0]

    Gamma_probe = Gamma
    Gamma_probe_conj = 0.0j
    if compute_probe:
        # Exact analytical conversion-matrix small-signal probe at idx_imd (2*f1 - f2)
        J_fin = build_jacobian(vc_t)
        dVinc_re = np.zeros(M, dtype=complex)
        dVinc_re[idx_imd] = 0.5
        dS_re = g["src_fac"] * dVinc_re

        dVinc_im = np.zeros(M, dtype=complex)
        dVinc_im[idx_imd] = 0.5j
        dS_im = g["src_fac"] * dVinc_im

        rhs_mat = np.column_stack([
            np.concatenate([dS_re.real, dS_re.imag]),
            np.concatenate([dS_im.real, dS_im.imag]),
        ])
        dx_mat = np.linalg.solve(J_fin, rhs_mat)
        dz_re = dx_mat[:M, 0] + 1j * dx_mat[M:, 0]
        dz_im = dx_mat[:M, 1] + 1j * dx_mat[M:, 1]
        dI_re = (dS_re - dz_re) / Z_rest_p
        dI_im = (dS_im - dz_im) / Z_rest_p
        dVref_re = 2.0 * ((alpha_p * dz_re + beta_p * dI_re - dVinc_re)[idx_imd])
        dVref_im = 2.0 * ((alpha_p * dz_im + beta_p * dI_im - dVinc_im)[idx_imd])

        Gamma_probe = 0.5 * (dVref_re - 1j * dVref_im)
        Gamma_probe_conj = 0.5 * (dVref_re + 1j * dVref_im)

    return HBTwoToneResult(
        Gamma=complex(Gamma),
        Gamma_probe_imd=complex(Gamma_probe),
        Gamma_probe_conj_imd=complex(Gamma_probe_conj),
        vref_imd=complex(vref_imd),
        a3_eff=complex(a3_eff),
        min_vc_total=min_vc,
        residual=float(np.max(np.abs(r_fin))),
        p_inc_w=p_inc,
        p_ref_total_w=p_ref,
        passivity_ratio=p_ref / max(p_inc, 1e-30),
        min_vc_sampled=min_vc_sampled,
        Gamma_f2=complex(Gamma_f2),
    )


@dataclass
class HBLookupTable:
    """Precomputed 2D exact large-signal Harmonic Balance lookup table."""

    cell: VaractorCellSpec
    V_grid: np.ndarray     # shape (Nv,)
    A_grid: np.ndarray     # shape (Na,)
    Gamma_grid: np.ndarray # shape (Na, Nv) complex
    Probe_grid: np.ndarray # shape (Na, Nv) complex (pumped weak-probe Gamma at 2*f1-f2)
    IMD3_grid: np.ndarray  # shape (Na, Nv) complex
    Vmin_grid: np.ndarray  # shape (Na, Nv) float
    valid_grid: np.ndarray # shape (Na, Nv) bool
    Gamma_f2_grid: np.ndarray | None = None  # shape (Na, Nv) complex (tone-2 reflection)

    def interpolate_blocker_gammas(self, A_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Linearly interpolate (Gamma_f1, Gamma_f2) along A_grid for ACS blocker leakage evaluation."""
        N_el = len(A_abs)
        Nv = len(self.V_grid)
        G1_el = np.zeros((N_el, Nv), dtype=complex)
        G2_el = np.zeros((N_el, Nv), dtype=complex)
        A_clamped = np.clip(A_abs, self.A_grid[0], self.A_grid[-1])
        hi = np.clip(np.searchsorted(self.A_grid, A_clamped, side="right"), 1, len(self.A_grid) - 1)
        lo = hi - 1
        t = (A_clamped - self.A_grid[lo]) / np.maximum(self.A_grid[hi] - self.A_grid[lo], 1e-30)
        G2_src = self.Gamma_grid if self.Gamma_f2_grid is None else self.Gamma_f2_grid
        for iv in range(Nv):
            both_ok = self.valid_grid[lo, iv] & self.valid_grid[hi, iv]
            G1_el[both_ok, iv] = (
                (1.0 - t[both_ok]) * self.Gamma_grid[lo[both_ok], iv]
                + t[both_ok] * self.Gamma_grid[hi[both_ok], iv]
            )
            G2_el[both_ok, iv] = (
                (1.0 - t[both_ok]) * G2_src[lo[both_ok], iv]
                + t[both_ok] * G2_src[hi[both_ok], iv]
            )
        return G1_el, G2_el

    def interpolate_for_amplitudes(
        self,
        A_abs: np.ndarray,
        V_margin: float = 0.05,
        use_probe: bool = False,
        require_feasible: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate exact HB tables for each element's incident amplitude |A_n|."""
        a_min_obs = float(np.min(A_abs))
        a_max_obs = float(np.max(A_abs))
        if require_feasible and (a_min_obs < self.A_grid[0] * 0.999 or a_max_obs > self.A_grid[-1] * 1.001):
            raise ValueError(
                f"Requested amplitude range [{a_min_obs:.4f}, {a_max_obs:.4f}] V outside HB-LUT "
                f"coverage [{self.A_grid[0]:.4f}, {self.A_grid[-1]:.4f}] V"
            )

        N_el = len(A_abs)
        Nv = len(self.V_grid)
        Gamma_el = np.zeros((N_el, Nv), dtype=complex)
        IMD3_el = np.zeros((N_el, Nv), dtype=complex)
        Vmin_el = np.full((N_el, Nv), -99.0, dtype=float)
        safe_mask = np.zeros((N_el, Nv), dtype=bool)

        A_clamped = np.clip(A_abs, self.A_grid[0], self.A_grid[-1])
        hi = np.clip(np.searchsorted(self.A_grid, A_clamped, side="right"), 1, len(self.A_grid) - 1)
        lo = hi - 1
        t = (A_clamped - self.A_grid[lo]) / np.maximum(self.A_grid[hi] - self.A_grid[lo], 1e-30)

        G_src = self.Probe_grid if use_probe else self.Gamma_grid
        for iv in range(Nv):
            both_ok = self.valid_grid[lo, iv] & self.valid_grid[hi, iv]
            Gamma_el[both_ok, iv] = (
                (1.0 - t[both_ok]) * G_src[lo[both_ok], iv]
                + t[both_ok] * G_src[hi[both_ok], iv]
            )
            IMD3_el[both_ok, iv] = (
                (1.0 - t[both_ok]) * self.IMD3_grid[lo[both_ok], iv]
                + t[both_ok] * self.IMD3_grid[hi[both_ok], iv]
            )
            Vmin_el[both_ok, iv] = (
                (1.0 - t[both_ok]) * self.Vmin_grid[lo[both_ok], iv]
                + t[both_ok] * self.Vmin_grid[hi[both_ok], iv]
            )
            safe_mask[:, iv] = both_ok & (Vmin_el[:, iv] >= V_margin)

        if require_feasible and not np.all(np.any(safe_mask, axis=1)):
            n_infeas = int(np.sum(~np.any(safe_mask, axis=1)))
            raise ValueError(
                f"Infeasible safety request: {n_infeas}/{N_el} elements have no bias satisfying V_min >= {V_margin:.3f}V"
            )
        return Gamma_el, IMD3_el, Vmin_el, safe_mask


def build_hb_lut(
    cell: VaractorCellSpec,
    A_min: float,
    A_max: float,
    n_A: int = 10,
    V_grid: np.ndarray | None = None,
    df_hz: float = 2.0e6,
    f1_hz: float | None = None,
    n_harm: int = 9,
    grid_n: int = 25,
    compute_probe: bool = True,
) -> HBLookupTable:
    """Build exact 2D large-signal HB-LUT over (A_grid, V_grid)."""
    if V_grid is None:
        v_split = min(6.0, 0.5 * cell.V_max)
        V_grid = np.unique(
            np.concatenate([
                np.linspace(cell.V_min, v_split, 55),
                np.linspace(v_split, cell.V_max, 25),
            ])
        )
    A_lo = max(1e-4, A_min * 0.95)
    A_hi = max(A_lo * 1.1, A_max * 1.05)
    A_grid = np.linspace(A_lo, A_hi, n_A)

    Na, Nv = len(A_grid), len(V_grid)
    G_grid = np.zeros((Na, Nv), dtype=complex)
    G2_grid = np.zeros((Na, Nv), dtype=complex)
    P_grid = np.zeros((Na, Nv), dtype=complex)
    I_grid = np.zeros((Na, Nv), dtype=complex)
    Vmin_grid = np.full((Na, Nv), -99.0, dtype=float)
    valid_grid = np.zeros((Na, Nv), dtype=bool)

    for ia, a_val in enumerate(A_grid):
        for iv, v_val in enumerate(V_grid):
            try:
                res = solve_hb_two_tone(
                    cell, float(v_val), float(a_val), df_hz=df_hz, f1_hz=f1_hz,
                    n_harm=n_harm, grid_n=grid_n, compute_probe=compute_probe
                )
                G_grid[ia, iv] = res.Gamma
                G2_grid[ia, iv] = res.Gamma_f2
                P_grid[ia, iv] = res.Gamma_probe_imd
                I_grid[ia, iv] = res.vref_imd
                Vmin_grid[ia, iv] = res.min_vc_total
                valid_grid[ia, iv] = True
            except Exception:
                valid_grid[ia, iv] = False

    return HBLookupTable(
        cell=cell,
        V_grid=V_grid,
        A_grid=A_grid,
        Gamma_grid=G_grid,
        Probe_grid=P_grid,
        IMD3_grid=I_grid,
        Vmin_grid=Vmin_grid,
        valid_grid=valid_grid,
        Gamma_f2_grid=G2_grid,
    )


def solve_hb_ofdm_symbol(
    cell: VaractorCellSpec,
    V_bias: float,
    sc_offsets: np.ndarray,
    sc_phasors: np.ndarray,
    df_sc: float = 5.0e6,
    n_fft: int = 4096,
    n_harm_band: int = 3,
    mixing_halfwidth: int | None = None,
    tol: float = 1e-10,
    max_iter: int = 25,
    probe_offsets: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Exact full-passband multi-carrier OFDM Harmonic Balance for one unit cell.

    Supports arbitrary n_harm_band >= 1 and configurable `mixing_halfwidth`,
    reports a certified continuous-time lower bound on `min_vc_total` (via
    4x oversampled irfft minus Fourier derivative tail bound), computes total
    reflected passivity, and extracts pumped probe gains at `probe_offsets`.
    """
    if n_harm_band < 1:
        raise ValueError("n_harm_band must be >= 1")
    m_c = int(round(cell.freq_hz / df_sc))
    c_off = int(round(0.5 * (int(np.min(sc_offsets)) + int(np.max(sc_offsets)))))
    half_span = max(1, int(np.ceil(0.5 * (int(np.max(sc_offsets)) - int(np.min(sc_offsets))))))
    m_sig = m_c + c_off
    if n_fft <= 2 * (n_harm_band + 1) * max(m_c, m_sig):
        raise ValueError(f"n_fft={n_fft} too small for n_harm_band={n_harm_band}")

    hw = mixing_halfwidth
    w_f1 = max(3 * half_span + 2, abs(c_off) + half_span + 2) if hw is None else max(hw, abs(c_off) + half_span + 2)
    w_bb = (2 * half_span + 1) if hw is None else hw

    bins = list(range(1, w_bb + 1))
    f1_lo = min(m_sig - w_f1, m_c - half_span - 2)
    f1_hi = max(m_sig + w_f1, m_c + half_span + 2)
    if probe_offsets is not None:
        f1_lo = min(f1_lo, m_c + int(np.min(probe_offsets)))
        f1_hi = max(f1_hi, m_c + int(np.max(probe_offsets)))
    bins.extend(range(f1_lo, f1_hi + 1))
    for h in range(2, n_harm_band + 1):
        w_fh = (h * half_span + 2) if hw is None else hw
        bins.extend(range(h * m_sig - w_fh, h * m_sig + w_fh + 1))

    pos_bins = np.array(sorted(set(b for b in bins if 1 <= b < n_fft // 2)), dtype=int)
    M = len(pos_bins)
    W_p = 2.0 * np.pi * df_sc * pos_bins

    _, _, Z_rest_p, L_p, src_fac, alpha_p, beta_p = _network_coeffs(cell, W_p)

    bin_to_idx = {int(b): i for i, b in enumerate(pos_bins)}
    Vinc_p = np.zeros(M, dtype=complex)
    for off, ph in zip(sc_offsets, sc_phasors):
        Vinc_p[bin_to_idx[m_c + int(off)]] = 0.5 * complex(ph)
    S_p = src_fac * Vinc_p

    neg_bins = (-pos_bins) % n_fft
    diff_idx = (pos_bins[:, None] - pos_bins[None, :]) % n_fft
    sum_idx = (pos_bins[:, None] - neg_bins[None, :]) % n_fft

    v_barrier = -0.94 * cell.Vj

    def unpack(x_real: np.ndarray):
        z = x_real[:M] + 1j * x_real[M:]
        spec = np.zeros(n_fft // 2 + 1, dtype=complex)
        spec[pos_bins] = z
        vc_t = np.fft.irfft(spec * n_fft, n=n_fft)
        return z, vc_t

    def eval_res(x_real: np.ndarray, S_cur: np.ndarray):
        z, vc_t = unpack(x_real)
        if np.min(V_bias + vc_t) <= v_barrier:
            return None, None, None
        q_t = cell.Q_rel(V_bias, vc_t)
        Qh = np.fft.rfft(q_t) / n_fft
        rc = z + L_p * Qh[pos_bins] - S_cur
        return np.concatenate([rc.real, rc.imag]), vc_t, Qh

    def build_jac(vck: np.ndarray) -> np.ndarray:
        C_hat_full = np.fft.fft(cell.C_nl(V_bias + vck)) / n_fft
        A_mat = np.eye(M, dtype=complex) + L_p[:, None] * C_hat_full[diff_idx]
        B_mat = L_p[:, None] * C_hat_full[sum_idx]
        ApB = A_mat + B_mat
        AmB = A_mat - B_mat
        J = np.empty((2 * M, 2 * M), dtype=float)
        J[:M, :M] = ApB.real
        J[:M, M:] = -AmB.imag
        J[M:, :M] = ApB.imag
        J[M:, M:] = AmB.real
        return J

    C0 = float(cell.C_nl(V_bias))
    z0 = S_p / (1.0 + L_p * C0)
    x = np.concatenate([z0.real, z0.imag])

    def run_newton(x_init: np.ndarray, S_cur: np.ndarray, cur_tol: float):
        xk = x_init.copy()
        rk, vck, Qhk = eval_res(xk, S_cur)
        if rk is None:
            return None, None, None, None
        for _ in range(max_iter):
            if float(np.max(np.abs(rk))) < cur_tol:
                return xk, rk, vck, Qhk
            J = build_jac(vck)
            dx = np.linalg.solve(J, -rk)
            cur_norm = float(np.linalg.norm(rk))
            step = 1.0
            ok = False
            while step >= 1e-4:
                xn = xk + step * dx
                rn, vtn, Qhn = eval_res(xn, S_cur)
                if rn is not None and float(np.linalg.norm(rn)) < (1.0 - 1e-4 * step) * cur_norm:
                    xk, rk, vck, Qhk = xn, rn, vtn, Qhn
                    ok = True
                    break
                step *= 0.5
            if not ok:
                return None, None, None, None
        return None, None, None, None

    sol = run_newton(x, S_p, tol)
    if sol[0] is None:
        x = np.zeros(2 * M)
        alpha = 0.0
        d_alpha = 0.25
        while alpha < 1.0 - 1e-12:
            next_alpha = min(1.0, alpha + d_alpha)
            sub_tol = tol if next_alpha >= 1.0 - 1e-12 else 1e-8
            sub = run_newton(x, next_alpha * S_p, sub_tol)
            if sub[0] is not None:
                x = sub[0]
                alpha = next_alpha
                d_alpha = min(0.35, d_alpha * 1.4)
                sol = sub
            else:
                d_alpha *= 0.5
                if d_alpha < 1e-3:
                    raise ValueError(f"OFDM HB forward-conduction/divergence at V={V_bias:.2f}V")

    x_fin, r_fin, vc_t, Qh = sol
    z_fin, vc_t = unpack(x_fin)
    I_j_p = 1j * W_p * Qh[pos_bins]
    V_ref_p = alpha_p * z_fin + beta_p * I_j_p - Vinc_p

    p_inc = float(np.sum(2.0 * np.abs(Vinc_p) ** 2 / cell.Z0))
    p_ref = float(np.sum(2.0 * np.abs(V_ref_p) ** 2 / cell.Z0))

    f1_offsets = np.arange(f1_lo - m_c, f1_hi - m_c + 1, dtype=int)
    f1_ref = np.array([2.0 * V_ref_p[bin_to_idx[m_c + int(k)]] for k in f1_offsets], dtype=complex)

    # Certified continuous-time minimum bound via 8x oversampled irfft minus derivative tail bound (R2)
    n_over = 8 * n_fft
    spec_over = np.zeros(n_over // 2 + 1, dtype=complex)
    spec_over[pos_bins] = z_fin
    vc_over = np.fft.irfft(spec_over * n_over, n=n_over)
    lip_ofdm = (np.pi / n_over) * float(np.sum(2.0 * np.abs(z_fin) * pos_bins))
    min_vc_sampled = float(V_bias + min(np.min(vc_t), np.min(vc_over)))

    out: dict[str, np.ndarray | float] = {
        "offsets": f1_offsets,
        "vref_f1_band": f1_ref,
        "min_vc_sampled": min_vc_sampled,
        "min_vc_total": float(min_vc_sampled - lip_ofdm),
        "residual": float(np.max(np.abs(r_fin))),
        "passivity_ratio": p_ref / max(p_inc, 1e-30),
    }

    if probe_offsets is not None:
        J_fin = build_jac(vc_t)
        n_probe = len(probe_offsets)
        probe_gammas = np.zeros(n_probe, dtype=complex)
        probe_conj_gammas = np.zeros(n_probe, dtype=complex)
        rhs_mat = np.empty((2 * M, 2 * n_probe), dtype=float)
        dS_list = []
        for j, koff in enumerate(probe_offsets):
            bi = bin_to_idx[m_c + int(koff)]
            dV_re = np.zeros(M, dtype=complex); dV_re[bi] = 0.5
            dS_re = src_fac * dV_re
            dV_im = np.zeros(M, dtype=complex); dV_im[bi] = 0.5j
            dS_im = src_fac * dV_im
            rhs_mat[:M, 2 * j] = dS_re.real
            rhs_mat[M:, 2 * j] = dS_re.imag
            rhs_mat[:M, 2 * j + 1] = dS_im.real
            rhs_mat[M:, 2 * j + 1] = dS_im.imag
            dS_list.append((bi, dV_re, dS_re, dV_im, dS_im))
        dx_mat = np.linalg.solve(J_fin, rhs_mat)
        for j, (bi, dV_re, dS_re, dV_im, dS_im) in enumerate(dS_list):
            dz_re = dx_mat[:M, 2 * j] + 1j * dx_mat[M:, 2 * j]
            dz_im = dx_mat[:M, 2 * j + 1] + 1j * dx_mat[M:, 2 * j + 1]
            dI_re = (dS_re - dz_re) / Z_rest_p
            dI_im = (dS_im - dz_im) / Z_rest_p
            vref_re = 2.0 * ((alpha_p * dz_re + beta_p * dI_re - dV_re)[bi])
            vref_im = 2.0 * ((alpha_p * dz_im + beta_p * dI_im - dV_im)[bi])
            probe_gammas[j] = 0.5 * (vref_re - 1j * vref_im)
            probe_conj_gammas[j] = 0.5 * (vref_re + 1j * vref_im)
        out["probe_gammas"] = probe_gammas
        out["probe_conj_gammas"] = probe_conj_gammas

    return out
