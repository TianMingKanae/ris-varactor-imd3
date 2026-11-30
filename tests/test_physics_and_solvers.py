"""Unit & Adversarial Physics Verification Suite for varactor-ris-imd3 (stdlib unittest)."""
from dataclasses import replace
import unittest
import numpy as np

from src.circuit import (
    PRESETS,
    build_hb_lut,
    linear_transfer,
    solve_hb_ofdm_symbol,
    solve_hb_two_tone,
    volterra_imd3_kernel,
)
from src.channel import (
    RISScenario,
    make_blocker_coexistence_scenario,
    make_self_imd3_scenario,
    make_victim_nulling_scenario,
    outgoing_rx_factor,
)
from src.solvers import (
    _coordinate_optimize_nonlinear,
    evaluate_exact_hb,
    solve_amplitude_aware_safe,
    solve_common_phase_opt,
    solve_hb_lut_nonlinear_opt,
    solve_linear_acs_safe,
    solve_linear_phase,
    solve_linear_phase_safe,
    solve_volterra_safe,
)


class TestVaractorRISPhysicsAndSolvers(unittest.TestCase):
    def test_volterra_matches_exact_hb_all_presets(self):
        A_small = 5e-3
        test_vs = [0.5, 1.5, 3.0, 6.0, 12.0]
        for preset_key in ("abeywickrama_2p4g", "smv1231_2p4g", "smv2019_3p5g"):
            cell = PRESETS[preset_key]
            for V in test_vs:
                G_v, a3_v, _ = volterra_imd3_kernel(cell, V, df_hz=2.0e6)
                hb = solve_hb_two_tone(cell, V, A_small, df_hz=2.0e6, n_harm=9, grid_n=25)
                self.assertLess(hb.residual, 1e-11, f"{preset_key} V={V}")
                self.assertLess(abs(G_v - hb.Gamma) / abs(G_v), 1e-4, f"{preset_key} V={V}")
                rel_a3 = abs(a3_v - hb.a3_eff) / max(abs(hb.a3_eff), 1e-20)
                self.assertLess(rel_a3, 5e-4, f"{preset_key} V={V}: rel_err={rel_a3:.3e}")

    def test_strict_energy_passivity_and_large_signal_convergence(self):
        for preset_key in ("abeywickrama_2p4g", "smv1231_2p4g", "smv2019_3p5g"):
            cell = PRESETS[preset_key]
            for V in (1.0, 2.8, 5.0, 12.0):
                for A in (0.05, 0.4, 0.8):
                    hb = solve_hb_two_tone(cell, V, A, df_hz=2.0e6, n_harm=9, grid_n=25)
                    self.assertLess(hb.residual, 1e-10)
                    self.assertGreater(hb.passivity_ratio, 0.0)
                    self.assertLessEqual(hb.passivity_ratio, 1.0 + 1e-9)

    def test_hb_exact_phase_rotation_invariance(self):
        cell = PRESETS["abeywickrama_2p4g"]
        hb0 = solve_hb_two_tone(cell, 3.0, 0.5, 0.5, df_hz=2.0e6, n_harm=9, grid_n=25)
        phi1, phi2 = 0.73, -1.19
        hb_rot = solve_hb_two_tone(
            cell, 3.0, 0.5 * np.exp(1j * phi1), 0.5 * np.exp(1j * phi2), df_hz=2.0e6, n_harm=9, grid_n=25
        )
        self.assertLess(abs(hb0.Gamma - hb_rot.Gamma), 1e-11)
        expected_imd = hb0.vref_imd * np.exp(1j * (2.0 * phi1 - phi2))
        self.assertLess(abs(expected_imd - hb_rot.vref_imd) / abs(expected_imd), 1e-11)

    def test_dual_method_1d_ofdm_hb_matches_2d_two_tone_hb(self):
        """Independent cross-solver check: 1D passband OFDM HB == 2D two-tone HB (incl. n_harm_band=5)."""
        cell = PRESETS["abeywickrama_2p4g"]
        df_sc = 5.0e6
        A_val = 0.45
        for V in (1.5, 3.0, 6.0):
            hb2d = solve_hb_two_tone(cell, V, A_val, A_val, df_hz=df_sc, n_harm=9, grid_n=25)
            ofdm = solve_hb_ofdm_symbol(
                cell,
                V_bias=V,
                sc_offsets=np.array([0, 1]),
                sc_phasors=np.array([A_val, A_val], dtype=complex),
                df_sc=df_sc,
                n_fft=8192,
                n_harm_band=5,
            )
            offs = ofdm["offsets"]
            vref = ofdm["vref_f1_band"]
            G_1d = vref[offs == 0][0] / A_val
            imd_1d = vref[offs == -1][0]
            self.assertLess(abs(G_1d - hb2d.Gamma) / abs(hb2d.Gamma), 2e-4)
            self.assertLess(abs(imd_1d - hb2d.vref_imd) / abs(hb2d.vref_imd), 2e-3)
            self.assertLess(abs(ofdm["min_vc_total"] - hb2d.min_vc_total), 0.03)
            self.assertLessEqual(ofdm["passivity_ratio"], 1.0 + 1e-9)

    def test_infeasible_safety_margin_raises_and_fail_closed_evaluator(self):
        cell = PRESETS["abeywickrama_2p4g"]
        sc = make_blocker_coexistence_scenario(cell, Nx=4, Ny=4, d_blk=1.0, eirp_blk_total_dbm=36.0)
        V_grid = np.linspace(0.2, 10.0, 20)
        lut = build_hb_lut(cell, float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl))), n_A=4, V_grid=V_grid, n_harm=7, grid_n=21)
        with self.assertRaises(ValueError):
            solve_hb_lut_nonlinear_opt(sc, lut, V_margin=100.0)
        with self.assertRaises(RuntimeError):
            evaluate_exact_hb(sc, np.full(sc.n_elem, -5.0), "bad_bias", fail_closed=True)

    def test_solvers_all_three_regimes_strictly_reverse_safe_and_converged(self):
        cell = PRESETS["abeywickrama_2p4g"]
        V_grid = np.unique(np.concatenate([np.linspace(0.2, 6.0, 50), np.linspace(6.0, 20.0, 20)]))

        # Regime I: Self-IMD3 (8x8)
        sc1 = make_self_imd3_scenario(cell, Nx=8, Ny=8, d_bs=1.2, eirp_total_dbm=43.0)
        lut1 = build_hb_lut(cell, float(np.min(np.abs(sc1.A_nl))), float(np.max(np.abs(sc1.A_nl))), n_A=6, V_grid=V_grid)
        v_lin = solve_linear_phase(sc1, V_grid)
        v_opt = solve_hb_lut_nonlinear_opt(sc1, lut1, mode="lagrangian", lam_imd=120.0, V_margin=0.05)
        r_lin = evaluate_exact_hb(sc1, v_lin, "linear")
        r_opt = evaluate_exact_hb(sc1, v_opt, "hb_opt")
        self.assertGreaterEqual(r_opt.min_vc_total, 0.0)
        self.assertGreater(r_opt.sdr_db, r_lin.sdr_db + 6.0)

        # Regime II: Blocker Coexistence (8x8)
        sc2 = make_blocker_coexistence_scenario(cell, Nx=8, Ny=8, d_des=100.0, d_blk=0.9, eirp_blk_total_dbm=36.0, d_ue=40.0)
        lut2 = build_hb_lut(
            cell, float(np.min(np.abs(sc2.A_nl))), float(np.max(np.abs(sc2.A_nl))), n_A=6,
            V_grid=V_grid, df_hz=sc2.df_hz, f1_hz=sc2.freq_nl1_hz,
        )
        v_lin2 = solve_linear_phase(sc2, V_grid, theta0=0.0)
        v_t0, _, _ = solve_common_phase_opt(sc2, V_grid, n_theta0=72, hb_lut=lut2, V_margin=0.05)
        v_hb2 = solve_hb_lut_nonlinear_opt(sc2, lut2, mode="sindr", V_margin=0.05)
        r_lin2 = evaluate_exact_hb(sc2, v_lin2, "linear")
        r_t0 = evaluate_exact_hb(sc2, v_t0, "theta0")
        r_hb2 = evaluate_exact_hb(sc2, v_hb2, "hb_opt")
        self.assertGreaterEqual(r_t0.min_vc_total, 0.0)
        self.assertGreaterEqual(r_hb2.min_vc_total, 0.0)
        self.assertGreater(r_hb2.sindr_db, r_lin2.sindr_db + 3.0)
        self.assertLess(r_hb2.p_imd_dbm, r_lin2.p_imd_dbm - 10.0)

        # Regime III: Victim Spatial IMD3 Nulling (8x8)
        sc3 = make_victim_nulling_scenario(cell, Nx=8, Ny=8, d_bs=1.5, eirp_total_dbm=43.0)
        lut3 = build_hb_lut(cell, float(np.min(np.abs(sc3.A_nl))), float(np.max(np.abs(sc3.A_nl))), n_A=6, V_grid=V_grid)
        v_lin3 = solve_linear_phase(sc3, V_grid)
        v_hb3 = solve_hb_lut_nonlinear_opt(sc3, lut3, mode="constrained_null", max_linear_loss_db=0.25, V_margin=0.05)
        r_lin3 = evaluate_exact_hb(sc3, v_lin3, "linear")
        r_hb3 = evaluate_exact_hb(sc3, v_hb3, "hb_null")
        self.assertGreaterEqual(r_hb3.min_vc_total, 0.05)
        self.assertGreaterEqual(r_hb3.p_sig_dbm, r_lin3.p_sig_dbm - 1.5)
        self.assertLess(r_hb3.p_imd_dbm, r_lin3.p_imd_dbm - 20.0)

    def test_3node_shunt_cp_matches_nodal_admittance_and_1d_ofdm_hb(self):
        """Verify Skyworks Fig. 5 3-node topology against direct 3x3 nodal matrix & 1D OFDM HB."""
        cell = PRESETS["smv1231_2p4g"]
        self.assertEqual(cell.topology, "shunt_cp_3node")
        w = 2.0 * np.pi * cell.freq_hz
        for V in (0.5, 1.5, 3.0, 12.0):
            Cj = float(cell.C_j(V))
            yl1 = 1.0 / (1j * w * cell.L1)
            yl2 = 1.0 / (1j * w * cell.L2)
            yr = 1.0 / cell.R_eff
            Y = np.array([
                [1.0 / cell.Z0 + yl1 + yl2, -yl2, 0.0],
                [-yl2, yl2 + 1j * w * cell.Cp + yr, -yr],
                [0.0, -yr, yr + 1j * w * Cj],
            ], dtype=complex)
            v_nodes = np.linalg.solve(Y, np.array([2.0 / cell.Z0, 0.0, 0.0], dtype=complex))
            G_nodal = v_nodes[0] - 1.0
            G_code, _, _, _ = linear_transfer(cell, V, w)
            self.assertLess(abs(G_nodal - G_code), 1e-13, f"SMV1231 3-node V={V}")

        # Cross-check 3-node 2D HB vs 3-node 1D OFDM HB at large signal
        df_sc = 5.0e6
        A_val = 0.35
        hb2d = solve_hb_two_tone(cell, 2.0, A_val, A_val, df_hz=df_sc, n_harm=9, grid_n=25)
        ofdm = solve_hb_ofdm_symbol(
            cell, 2.0, np.array([0, 1]), np.array([A_val, A_val], dtype=complex),
            df_sc=df_sc, n_fft=8192, n_harm_band=5,
        )
        offs = ofdm["offsets"]
        vref = ofdm["vref_f1_band"]
        self.assertLess(abs(vref[offs == 0][0] / A_val - hb2d.Gamma) / abs(hb2d.Gamma), 2e-4)
        self.assertLess(abs(vref[offs == -1][0] - hb2d.vref_imd) / abs(hb2d.vref_imd), 2e-3)
        self.assertLessEqual(hb2d.passivity_ratio, 1.0 + 1e-9)
        self.assertLessEqual(ofdm["passivity_ratio"], 1.0 + 1e-9)

    def test_two_tone_nonzero_df_guard_and_shifted_f1_probe(self):
        """Ensure df_hz=0 raises ValueError and shifted f1_hz=2.425GHz/df=25MHz probes 2.400GHz cleanly."""
        cell = PRESETS["abeywickrama_2p4g"]
        with self.assertRaises(ValueError):
            solve_hb_two_tone(cell, 3.0, 0.3, df_hz=0.0, compute_probe=True)
        hb = solve_hb_two_tone(
            cell, 3.0, 0.35, df_hz=25.0e6, f1_hz=2.425e9, n_harm=9, grid_n=25, compute_probe=True
        )
        self.assertLess(hb.residual, 1e-11)
        self.assertLessEqual(hb.passivity_ratio, 1.0 + 1e-9)
        self.assertTrue(np.isfinite(hb.Gamma_probe_imd))
        # At tiny amplitude, pumped probe at 2*f1-f2 = 2.400 GHz must match linear Gamma(2.400 GHz)
        hb_lin = solve_hb_two_tone(
            cell, 3.0, 1e-4, df_hz=25.0e6, f1_hz=2.425e9, n_harm=9, grid_n=25, compute_probe=True
        )
        G_2400, _, _, _ = linear_transfer(cell, 3.0, 2.0 * np.pi * 2.400e9)
        self.assertLess(abs(hb_lin.Gamma_probe_imd - G_2400), 1e-6)

    def test_m4_bias_tee_matches_3node_nodal_matrix_and_passivity(self):
        """Verify passive bias-tee Z_bias(w) matches 3x3 nodal matrix, Volterra, and HB passivity."""
        cell = replace(PRESETS["smv1231_2p4g"], R_bias=1000.0, C_bp=0.5e-12)
        cell0 = PRESETS["smv1231_2p4g"]
        L_bp = 1.0 / ((cell.omega0 ** 2) * cell.C_bp)
        df = 25.0e6
        f1 = cell.freq_hz + df
        f_freqs = [cell.freq_hz, f1, 2.0 * f1, df]
        for V in (1.5, 4.0):
            Cj = float(cell.C_j(V))
            for fq in f_freqs:
                w = 2.0 * np.pi * fq
                z_lc = 1j * w * L_bp + 1.0 / (1j * w * cell.C_bp)
                z_bias = (cell.R_bias * z_lc) / (cell.R_bias + z_lc)
                self.assertGreaterEqual(z_bias.real, -1e-12)
                yr = 1.0 / (cell.R_eff + z_bias)
                yl1 = 1.0 / (1j * w * cell.L1)
                yl2 = 1.0 / (1j * w * cell.L2)
                Y = np.array([
                    [1.0 / cell.Z0 + yl1 + yl2, -yl2, 0.0],
                    [-yl2, yl2 + 1j * w * cell.Cp + yr, -yr],
                    [0.0, -yr, yr + 1j * w * Cj],
                ], dtype=complex)
                v_nodes = np.linalg.solve(Y, np.array([2.0 / cell.Z0, 0.0, 0.0], dtype=complex))
                G_nodal = v_nodes[0] - 1.0
                G_code, _, _, _ = linear_transfer(cell, V, w)
                self.assertLess(abs(G_nodal - G_code), 1e-13)
            G0, _, _, _ = linear_transfer(cell0, V, cell.omega0)
            Gb, _, _, _ = linear_transfer(cell, V, cell.omega0)
            self.assertLess(abs(G0 - Gb), 1e-13)
            _, a3_v, _ = volterra_imd3_kernel(cell, V, df_hz=df, f1_hz=f1)
            hb_s = solve_hb_two_tone(cell, V, 5e-3, df_hz=df, f1_hz=f1, n_harm=9, grid_n=25)
            hb_l = solve_hb_two_tone(cell, 4.0, 0.4, df_hz=df, f1_hz=f1, n_harm=9, grid_n=25)
            self.assertLess(abs(a3_v - hb_s.a3_eff) / abs(hb_s.a3_eff), 5e-4)
            self.assertLessEqual(hb_l.passivity_ratio, 1.0 + 1e-9)

    def test_n5_coordinate_strictness_control_rejects_ties(self):
        """Coordinate optimizer must reject tie moves across all three objective modes."""
        s = np.array([[1.0 + 0.0j, 1.0 + 0.0j]])
        i = np.array([[0.0j, 0.0j]])
        safe = np.array([[True, True]])
        for mode in ("sindr", "lagrangian", "constrained_null"):
            stats: dict = {}
            out = _coordinate_optimize_nonlinear(
                s, i, safe, np.array([1]), mode=mode, noise_w=1.0,
                lam_imd=10.0, sig_floor_w=0.5, n_passes=4, stats=stats,
            )
            self.assertEqual(int(out[0]), 1)
            self.assertEqual(stats["total_moves"], 0)
            self.assertEqual(stats["passes_used"], 1)
            self.assertFalse(stats["hit_pmax"])

    def test_n4_sampled_witness_vs_certified_lower_bound(self):
        """Certified continuous-time lower bound must satisfy min_vc_total <= min_vc_sampled."""
        cell = PRESETS["smv1231_2p4g"]
        hb = solve_hb_two_tone(cell, 2.5, 0.35, df_hz=25.0e6, f1_hz=2.425e9, n_harm=9, grid_n=25)
        self.assertTrue(np.isfinite(hb.min_vc_sampled) and np.isfinite(hb.min_vc_total))
        self.assertLessEqual(hb.min_vc_total, hb.min_vc_sampled + 1e-12)
        ofdm = solve_hb_ofdm_symbol(
            cell, 2.5, np.array([-2, -1, 1, 2]), np.array([0.2, -0.2j, 0.15, 0.2], dtype=complex),
            df_sc=5.0e6, n_fft=4096, n_harm_band=3,
        )
        self.assertLessEqual(ofdm["min_vc_total"], ofdm["min_vc_sampled"] + 1e-12)

    def test_m1_m2_m8_n3_adjacent_channel_safe_baselines_and_batched_probe(self):
        """Verify df=25MHz adjacent-channel defaults, ACS leakage, safe baselines, and batched OFDM probe."""
        cell = PRESETS["smv1231_2p4g"]
        sc = make_blocker_coexistence_scenario(cell, Nx=6, Ny=6, d_des=100.0, d_blk=1.0, eirp_blk_total_dbm=36.0, d_ue=45.0)
        self.assertAlmostEqual(sc.freq_des_hz, 2.400e9, places=1)
        self.assertAlmostEqual(sc.freq_nl1_hz, 2.425e9, places=1)
        self.assertAlmostEqual(sc.freq_nl2_hz, 2.450e9, places=1)
        Vg = np.unique(np.concatenate([np.linspace(cell.V_min, 6.0, 40), np.linspace(6.0, cell.V_max, 15)]))
        lut = build_hb_lut(
            cell, float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl))), n_A=6,
            V_grid=Vg, df_hz=sc.df_hz, f1_hz=sc.freq_nl1_hz,
        )
        v_ls = solve_linear_phase_safe(sc, lut, V_margin=0.05)
        v_as = solve_amplitude_aware_safe(sc, lut, V_margin=0.05)
        r_ls = evaluate_exact_hb(sc, v_ls, "lin_safe")
        r_as = evaluate_exact_hb(sc, v_as, "amp_safe")
        self.assertGreaterEqual(r_ls.min_vc_total, 0.05)
        self.assertGreaterEqual(r_as.min_vc_total, 0.05)
        self.assertGreater(r_as.p_blk_lin_w, 0.0)
        self.assertGreaterEqual(r_as.p_img_w, 0.0)
        self.assertLess(r_as.max_conj_to_probe_ratio, 1e-2)

        # Verify batched multi-offset probe matches single-offset probe calls identically
        blk_offs = np.array([5, 6, 7, 8], dtype=int)
        blk_ph = np.array([0.2, -0.2j, 0.15, 0.1 + 0.1j], dtype=complex)
        probe_offs = np.array([-2, 0, 2], dtype=int)
        res_b = solve_hb_ofdm_symbol(cell, 3.5, blk_offs, blk_ph, df_sc=5.0e6, n_fft=4096, n_harm_band=3, probe_offsets=probe_offs)
        for idx_p, koff in enumerate(probe_offs):
            res_1 = solve_hb_ofdm_symbol(cell, 3.5, blk_offs, blk_ph, df_sc=5.0e6, n_fft=4096, n_harm_band=3, probe_offsets=np.array([koff]))
            self.assertLess(abs(res_b["probe_gammas"][idx_p] - res_1["probe_gammas"][0]), 1e-13)

    def test_m1_acs_aware_hb_lut_suppresses_linear_blocker_leakage_at_33db(self):
        """Verify ACS-aware HB-LUT beats Amp-Aware-Safe and cuts p_blk_lin_w at ACS=33 dB."""
        cell = PRESETS["smv1231_2p4g"]
        sc = make_blocker_coexistence_scenario(
            cell, Nx=6, Ny=6, d_des=100.0, d_blk=1.0, eirp_blk_total_dbm=40.0, d_ue=45.0, acs_db=33.0
        )
        Vg = np.unique(np.concatenate([np.linspace(cell.V_min, 6.0, 40), np.linspace(6.0, cell.V_max, 15)]))
        lut = build_hb_lut(
            cell, float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl))), n_A=6,
            V_grid=Vg, df_hz=sc.df_hz, f1_hz=sc.freq_nl1_hz,
        )
        r_as = evaluate_exact_hb(sc, solve_amplitude_aware_safe(sc, lut, V_margin=0.05), "amp_safe")
        r_hb = evaluate_exact_hb(sc, solve_hb_lut_nonlinear_opt(sc, lut, mode="sindr", V_margin=0.05), "hb_acs33")
        self.assertGreaterEqual(r_hb.min_vc_total, 0.05)
        self.assertGreater(r_hb.sindr_db, r_as.sindr_db)
        self.assertLess(r_hb.p_blk_lin_w, r_as.p_blk_lin_w)

    def test_p6_conjugate_image_pump_phase_rotation(self):
        """P6: evaluate_exact_hb p_img_w must rotate Gamma_probe_conj_imd by exp(2j*(2*phi1-phi2))."""
        cell = PRESETS["smv1231_2p4g"]
        V, A = 2.0, 0.6
        phi1, phi2 = 0.4, -0.7
        hb = solve_hb_two_tone(
            cell, V, A, df_hz=25.0e6, f1_hz=2.425e9, n_harm=9, grid_n=25, compute_probe=True
        )
        cx = solve_hb_two_tone(
            cell, V, A * np.exp(1j * phi1), A * np.exp(1j * phi2),
            df_hz=25.0e6, f1_hz=2.425e9, n_harm=9, grid_n=25, compute_probe=True,
        )
        ofdm = solve_hb_ofdm_symbol(
            cell, V, np.array([5, 10], dtype=int),
            np.array([A * np.exp(1j * phi1), A * np.exp(1j * phi2)], dtype=complex),
            df_sc=5.0e6, n_fft=16384, n_harm_band=5, mixing_halfwidth=48,
            probe_offsets=np.array([0], dtype=int),
        )
        rot = np.exp(2j * (2.0 * phi1 - phi2))
        self.assertLess(
            abs(hb.Gamma_probe_conj_imd * rot - cx.Gamma_probe_conj_imd)
            / max(abs(cx.Gamma_probe_conj_imd), 1e-30),
            1e-10,
        )
        self.assertLess(
            abs(hb.Gamma_probe_conj_imd * rot - ofdm["probe_conj_gammas"][0])
            / max(abs(ofdm["probe_conj_gammas"][0]), 1e-30),
            1e-3,
        )
        a_des = 1e-3 * np.exp(1j * 0.25)
        sc1 = RISScenario(
            name="p6_unit",
            regime="blocker_coexistence",
            cell=cell,
            pos=np.zeros((1, 3)),
            A_des=np.array([a_des], dtype=complex),
            A_nl=np.array([A * np.exp(1j * phi1)], dtype=complex),
            A_nl2=np.array([A * np.exp(1j * phi2)], dtype=complex),
            h_des=np.array([1.0 + 0j], dtype=complex),
            h_vic=np.array([0.0 + 0j], dtype=complex),
            noise_w=1e-12,
            freq_des_hz=2.400e9,
            freq_nl1_hz=2.425e9,
            freq_nl2_hz=2.450e9,
            freq_imd_hz=2.400e9,
            df_hz=25.0e6,
            meta={},
        )
        ev = evaluate_exact_hb(sc1, np.array([V]), "p6_chk")
        expected_p_img = abs(cx.Gamma_probe_conj_imd * np.conj(a_des)) ** 2
        self.assertLess(abs(ev.p_img_w - expected_p_img) / max(expected_p_img, 1e-30), 1e-10)

    def test_p5_matched_acs_linear_and_volterra_baselines(self):
        """P5: Linear-ACS and Volterra-ACS optimize finite-ACS blocker terms over the same safe mask."""
        cell = PRESETS["smv1231_2p4g"]
        sc = make_blocker_coexistence_scenario(
            cell, Nx=6, Ny=6, d_des=100.0, d_blk=1.0, eirp_blk_total_dbm=40.0, d_ue=45.0, acs_db=33.0
        )
        Vg = np.unique(np.concatenate([np.linspace(cell.V_min, 6.0, 40), np.linspace(6.0, cell.V_max, 15)]))
        lut = build_hb_lut(
            cell, float(np.min(np.abs(sc.A_nl))), float(np.max(np.abs(sc.A_nl))), n_A=6,
            V_grid=Vg, df_hz=sc.df_hz, f1_hz=sc.freq_nl1_hz,
        )
        r_as = evaluate_exact_hb(sc, solve_amplitude_aware_safe(sc, lut, V_margin=0.05), "as")
        r_la = evaluate_exact_hb(sc, solve_linear_acs_safe(sc, lut, V_margin=0.05), "lacs")
        r_vn = evaluate_exact_hb(sc, solve_volterra_safe(sc, lut, mode="sindr", V_margin=0.05, use_acs=False), "vol_noacs")
        r_va = evaluate_exact_hb(sc, solve_volterra_safe(sc, lut, mode="sindr", V_margin=0.05, use_acs=True), "vol_acs")
        self.assertGreaterEqual(r_la.min_vc_total, 0.05)
        self.assertGreaterEqual(r_va.min_vc_total, 0.05)
        self.assertLess(r_la.p_blk_lin_w, r_as.p_blk_lin_w)
        self.assertGreater(r_va.sindr_db, r_vn.sindr_db)

    def test_p1_iterative_cfr_enforces_6db_papr_cap_on_65k_grid(self):
        """P1: Iterative CFR must keep post-projection 65,536-pt PAPR <= 6.0206 dB."""
        from experiments.run_all import _cfr_clip_symbol

        rng = np.random.default_rng(1234)
        for offs in (
            np.array([-4, -3, -2, -1, 1, 2, 3, 4], dtype=int),
            np.concatenate([np.arange(-16, 0), np.arange(1, 17)]).astype(int),
        ):
            # All-corner worst-case + random high-PAPR symbols
            syms = [np.full(len(offs), (7.0 + 7.0j) / np.sqrt(42.0), dtype=complex)]
            for _ in range(4):
                syms.append(
                    (rng.choice([-7, -5, 5, 7], size=len(offs)) + 1j * rng.choice([-7, -5, 5, 7], size=len(offs)))
                    / np.sqrt(42.0)
                )
            for sym in syms:
                _, papr_65k = _cfr_clip_symbol(sym, offs, papr_lin_cap=4.0)
                self.assertLessEqual(papr_65k, 6.0206)

    def test_p3_ofdm_retained_spectrum_covers_declared_adjacent_band(self):
        """P3: 32-sc mixing_halfwidth=52 must retain every offset in [-48, +48]."""
        cell = PRESETS["abeywickrama_2p4g"]
        offs32 = np.concatenate([np.arange(-16, 0), np.arange(1, 17)]).astype(int)
        sym32 = np.full(32, 0.1 + 0.1j, dtype=complex)
        res = solve_hb_ofdm_symbol(
            cell, 3.0, offs32, sym32, df_sc=1.25e6, n_fft=16384, n_harm_band=3, mixing_halfwidth=52
        )
        offs = res["offsets"]
        self.assertLessEqual(int(offs[0]), -48)
        self.assertGreaterEqual(int(offs[-1]), 48)


if __name__ == "__main__":
    unittest.main()
