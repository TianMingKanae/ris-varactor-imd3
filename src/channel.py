"""Friis-Calibrated 3D Near-Field / Far-Field Passive RIS Channel Models.

Assumed scalar aperture model (Tang et al., IEEE TWC 2021, Theorem 1):
  - Physical element area A_el = (lambda_0 / 2)^2 with unit aperture efficiency,
    cosine element pattern, and neglected inter-element mutual coupling.
  - Frequency-aware propagation phase k(f) = 2*pi*f / c for each incident tone
    (f_des, f_nl1, f_nl2) and each outgoing product (f_des, f_imd = 2*f_nl1 - f_nl2)
    so deep spatial nulls are evaluated with exact intermodulation wave phase!
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .circuit import C_LIGHT, VaractorCellSpec


def make_upa_positions(Nx: int, Ny: int, spacing: float) -> np.ndarray:
    """Create (Nx*Ny, 3) UPA coordinates lying in the z=0 plane centered at origin."""
    xs = (np.arange(Nx) - 0.5 * (Nx - 1)) * spacing
    ys = (np.arange(Ny) - 0.5 * (Ny - 1)) * spacing
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), np.zeros(Nx * Ny)], axis=-1)


def spherical_to_cartesian(distance: float, theta_deg: float, phi_deg: float) -> np.ndarray:
    """Convert (r, elevation from +z broadside, azimuth) to 3D Cartesian (z > 0)."""
    th = np.radians(theta_deg)
    ph = np.radians(phi_deg)
    return distance * np.array([
        np.sin(th) * np.cos(ph),
        np.sin(th) * np.sin(ph),
        np.cos(th),
    ])


def incident_wave_phasor(
    pos: np.ndarray,
    tx_pos: np.ndarray,
    eirp_tone_dbm: float,
    cell: VaractorCellSpec,
    freq_hz: float | None = None,
    cos_exp: float = 1.0,
) -> np.ndarray:
    """Incident traveling-wave voltage phasor A_n (V) at exact tone frequency `freq_hz`."""
    f = cell.freq_hz if freq_hz is None else float(freq_hz)
    d = np.linalg.norm(pos - tx_pos[None, :], axis=1)
    cos_in = np.clip(tx_pos[2] / d, 1e-6, 1.0)
    p_eirp_w = 10.0 ** ((eirp_tone_dbm - 30.0) / 10.0)
    p_el_w = p_eirp_w * cell.element_area * (cos_in ** cos_exp) / (4.0 * np.pi * (d ** 2))
    k = 2.0 * np.pi * f / C_LIGHT
    return np.sqrt(2.0 * cell.Z0 * p_el_w) * np.exp(-1j * k * d)


def outgoing_rx_factor(
    pos: np.ndarray,
    rx_pos: np.ndarray,
    cell: VaractorCellSpec,
    freq_hz: float | None = None,
    rx_gain_dbi: float = 0.0,
    cos_exp: float = 1.0,
) -> np.ndarray:
    """Outgoing complex factor h_out,n (sqrt(W)/V) at exact frequency `freq_hz`."""
    f = cell.freq_hz if freq_hz is None else float(freq_hz)
    d = np.linalg.norm(pos - rx_pos[None, :], axis=1)
    cos_out = np.clip(rx_pos[2] / d, 1e-6, 1.0)
    g_rx = 10.0 ** (rx_gain_dbi / 10.0)
    k = 2.0 * np.pi * f / C_LIGHT
    amp = np.sqrt(g_rx * cell.element_area * (cos_out ** cos_exp) / (4.0 * np.pi * (d ** 2))) / np.sqrt(
        2.0 * cell.Z0
    )
    return amp * np.exp(-1j * k * d)


def thermal_noise_watts(bw_hz: float = 20.0e6, nf_db: float = 7.0) -> float:
    """Thermal noise power in Watts (k_B T B NF at 290 K -> -174 dBm/Hz)."""
    n_dbm = -174.0 + 10.0 * np.log10(bw_hz) + nf_db
    return 10.0 ** ((n_dbm - 30.0) / 10.0)


@dataclass
class RISScenario:
    """Unified frequency-aware passive varactor-RIS scenario descriptor."""

    name: str
    regime: str  # "self_imd3" | "blocker_coexistence" | "victim_nulling"
    cell: VaractorCellSpec
    pos: np.ndarray
    A_des: np.ndarray          # Desired-signal incident phasor per element at freq_des_hz (V)
    A_nl: np.ndarray           # Nonlinear-driver tone-1 phasor per element at freq_nl1_hz (V)
    A_nl2: np.ndarray          # Nonlinear-driver tone-2 phasor per element at freq_nl2_hz (V)
    h_des: np.ndarray          # Outgoing channel to desired UE at freq_des_hz
    h_vic: np.ndarray          # Outgoing channel to UE/victim at freq_imd_hz = 2*f1 - f2
    noise_w: float
    freq_des_hz: float
    freq_nl1_hz: float
    freq_nl2_hz: float
    freq_imd_hz: float
    df_hz: float
    meta: dict
    h_ue_blk1: np.ndarray | None = None
    h_ue_blk2: np.ndarray | None = None
    acs_db: float = np.inf

    @property
    def n_elem(self) -> int:
        return len(self.A_des)

    @property
    def theta_ideal(self) -> np.ndarray:
        """Ideal linear reflection phase to coherently combine desired link at UE."""
        return -(np.angle(self.A_des) + np.angle(self.h_des))

    @property
    def imd_drive_phase_factor(self) -> np.ndarray:
        """Exact incident intermodulation phase exp(j*(2*angle(A_nl1) - angle(A_nl2)))."""
        return np.exp(1j * (2.0 * np.angle(self.A_nl) - np.angle(self.A_nl2)))


def make_self_imd3_scenario(
    cell: VaractorCellSpec,
    Nx: int = 16,
    Ny: int = 16,
    d_bs: float = 1.5,
    bs_theta_deg: float = 0.0,
    bs_phi_deg: float = 0.0,
    eirp_total_dbm: float = 43.0,
    d_ue: float = 30.0,
    ue_theta_deg: float = 30.0,
    ue_phi_deg: float = 20.0,
    df_hz: float = 2.0e6,
    bw_hz: float = 20.0e6,
    nf_db: float = 7.0,
) -> RISScenario:
    """Regime I: Near-BS relay RIS suffering self-generated two-tone IMD3 at 2*f1 - f2."""
    pos = make_upa_positions(Nx, Ny, 0.5 * cell.wavelength)
    bs_pos = spherical_to_cartesian(d_bs, bs_theta_deg, bs_phi_deg)
    ue_pos = spherical_to_cartesian(d_ue, ue_theta_deg, ue_phi_deg)
    f1 = cell.freq_hz
    f2 = cell.freq_hz + df_hz
    f_imd = 2.0 * f1 - f2
    eirp_tone_dbm = eirp_total_dbm - 10.0 * np.log10(2.0)
    A1 = incident_wave_phasor(pos, bs_pos, eirp_tone_dbm, cell, freq_hz=f1)
    A2 = incident_wave_phasor(pos, bs_pos, eirp_tone_dbm, cell, freq_hz=f2)
    h_des = outgoing_rx_factor(pos, ue_pos, cell, freq_hz=f1)
    h_imd = outgoing_rx_factor(pos, ue_pos, cell, freq_hz=f_imd)
    return RISScenario(
        name=f"Self-IMD3 ({Nx}x{Ny}, d_BS={d_bs}m, EIRP={eirp_total_dbm}dBm)",
        regime="self_imd3",
        cell=cell,
        pos=pos,
        A_des=A1,
        A_nl=A1,
        A_nl2=A2,
        h_des=h_des,
        h_vic=h_imd,
        noise_w=thermal_noise_watts(bw_hz, nf_db),
        freq_des_hz=f1,
        freq_nl1_hz=f1,
        freq_nl2_hz=f2,
        freq_imd_hz=f_imd,
        df_hz=df_hz,
        meta=dict(d_bs=d_bs, d_ue=d_ue, eirp_total_dbm=eirp_total_dbm, bs_pos=bs_pos.tolist(), ue_pos=ue_pos.tolist()),
    )


def make_blocker_coexistence_scenario(
    cell: VaractorCellSpec,
    Nx: int = 16,
    Ny: int = 16,
    d_des: float = 100.0,
    des_theta_deg: float = -30.0,
    des_phi_deg: float = 0.0,
    eirp_des_dbm: float = 36.0,
    d_blk: float = 1.2,
    blk_theta_deg: float = 15.0,
    blk_phi_deg: float = 10.0,
    eirp_blk_total_dbm: float = 36.0,
    d_ue: float = 50.0,
    ue_theta_deg: float = 25.0,
    ue_phi_deg: float = -10.0,
    df_hz: float = 25.0e6,
    f1_hz: float | None = None,
    bw_hz: float = 20.0e6,
    nf_db: float = 7.0,
    acs_db: float = 45.0,
) -> RISScenario:
    """Regime II: True adjacent-channel blocker (f1=f0+df, f2=f0+2*df) -> in-band IMD3 at f_des=f0."""
    pos = make_upa_positions(Nx, Ny, 0.5 * cell.wavelength)
    des_pos = spherical_to_cartesian(d_des, des_theta_deg, des_phi_deg)
    blk_pos = spherical_to_cartesian(d_blk, blk_theta_deg, blk_phi_deg)
    ue_pos = spherical_to_cartesian(d_ue, ue_theta_deg, ue_phi_deg)

    f1 = (cell.freq_hz + df_hz) if f1_hz is None else float(f1_hz)
    f2 = f1 + df_hz
    f_des = 2.0 * f1 - f2  # Desired link frequency aligned identically with blocker IMD3!
    A_des = incident_wave_phasor(pos, des_pos, eirp_des_dbm, cell, freq_hz=f_des)
    eirp_blk_tone_dbm = eirp_blk_total_dbm - 10.0 * np.log10(2.0)
    A_blk1 = incident_wave_phasor(pos, blk_pos, eirp_blk_tone_dbm, cell, freq_hz=f1)
    A_blk2 = incident_wave_phasor(pos, blk_pos, eirp_blk_tone_dbm, cell, freq_hz=f2)
    h_ue = outgoing_rx_factor(pos, ue_pos, cell, freq_hz=f_des)
    h_ue_blk1 = outgoing_rx_factor(pos, ue_pos, cell, freq_hz=f1)
    h_ue_blk2 = outgoing_rx_factor(pos, ue_pos, cell, freq_hz=f2)
    return RISScenario(
        name=f"Blocker ({Nx}x{Ny}, d_blk={d_blk}m, EIRP_blk={eirp_blk_total_dbm}dBm)",
        regime="blocker_coexistence",
        cell=cell,
        pos=pos,
        A_des=A_des,
        A_nl=A_blk1,
        A_nl2=A_blk2,
        h_des=h_ue,
        h_vic=h_ue,
        noise_w=thermal_noise_watts(bw_hz, nf_db),
        freq_des_hz=f_des,
        freq_nl1_hz=f1,
        freq_nl2_hz=f2,
        freq_imd_hz=f_des,
        df_hz=df_hz,
        meta=dict(
            d_des=d_des,
            d_blk=d_blk,
            d_ue=d_ue,
            eirp_des_dbm=eirp_des_dbm,
            eirp_blk_total_dbm=eirp_blk_total_dbm,
            blk_theta_deg=blk_theta_deg,
            ue_theta_deg=ue_theta_deg,
            df_hz=df_hz,
            bw_hz=bw_hz,
            acs_db=acs_db,
        ),
        h_ue_blk1=h_ue_blk1,
        h_ue_blk2=h_ue_blk2,
        acs_db=acs_db,
    )


def make_victim_nulling_scenario(
    cell: VaractorCellSpec,
    Nx: int = 16,
    Ny: int = 16,
    d_bs: float = 1.5,
    eirp_total_dbm: float = 43.0,
    d_ue: float = 30.0,
    ue_theta_deg: float = 25.0,
    ue_phi_deg: float = 0.0,
    d_vic: float = 20.0,
    vic_theta_deg: float = -20.0,
    vic_phi_deg: float = 15.0,
    df_hz: float = 2.0e6,
    bw_hz: float = 20.0e6,
    nf_db: float = 7.0,
) -> RISScenario:
    """Regime III: Near-BS RIS serving desired UE (f1) while nulling IMD3 (2*f1-f2) at victim."""
    pos = make_upa_positions(Nx, Ny, 0.5 * cell.wavelength)
    bs_pos = spherical_to_cartesian(d_bs, 0.0, 0.0)
    ue_pos = spherical_to_cartesian(d_ue, ue_theta_deg, ue_phi_deg)
    vic_pos = spherical_to_cartesian(d_vic, vic_theta_deg, vic_phi_deg)
    f1 = cell.freq_hz
    f2 = cell.freq_hz + df_hz
    f_imd = 2.0 * f1 - f2
    eirp_tone_dbm = eirp_total_dbm - 10.0 * np.log10(2.0)
    A1 = incident_wave_phasor(pos, bs_pos, eirp_tone_dbm, cell, freq_hz=f1)
    A2 = incident_wave_phasor(pos, bs_pos, eirp_tone_dbm, cell, freq_hz=f2)
    h_ue = outgoing_rx_factor(pos, ue_pos, cell, freq_hz=f1)
    h_vic = outgoing_rx_factor(pos, vic_pos, cell, freq_hz=f_imd)
    return RISScenario(
        name=f"Victim-Null ({Nx}x{Ny}, d_BS={d_bs}m, vic={vic_theta_deg}deg)",
        regime="victim_nulling",
        cell=cell,
        pos=pos,
        A_des=A1,
        A_nl=A1,
        A_nl2=A2,
        h_des=h_ue,
        h_vic=h_vic,
        noise_w=thermal_noise_watts(bw_hz, nf_db),
        freq_des_hz=f1,
        freq_nl1_hz=f1,
        freq_nl2_hz=f2,
        freq_imd_hz=f_imd,
        df_hz=df_hz,
        meta=dict(d_bs=d_bs, d_ue=d_ue, d_vic=d_vic, eirp_total_dbm=eirp_total_dbm),
    )
