"""Generate 5 Publication-Quality Figures from results/benchmark_results.json & curves.npz."""
from __future__ import annotations

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_JSON = os.path.join(ROOT, "results", "benchmark_results.json")
CURVES_NPZ = os.path.join(ROOT, "results", "curves.npz")
FIG_DIR = os.path.join(ROOT, "figures")

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.3,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.8,
})


def save_fig(fig, stem: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig1(res: dict, c: dict):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))
    colors = {
        "abeywickrama_2p4g": "#1f77b4",
        "smv1231_2p4g": "#d62728",
        "smv2019_3p5g": "#2ca02c",
    }
    labels = {
        "abeywickrama_2p4g": "Modeled-2.4G (2-Node Synth C-V)",
        "smv1231_2p4g": "SMV1231-2.4G (Skyworks Fig. 5 3-Node)",
        "smv2019_3p5g": "Synthetic-3.5G (Low-Loss, $R_{\\mathrm{eff}}=2.0$)",
    }

    # (a) Phase & Amplitude tuning
    ax = axes[0, 0]
    ax2 = ax.twinx()
    for k in ("abeywickrama_2p4g", "smv1231_2p4g", "smv2019_3p5g"):
        V = c[f"exp1_{k}_V"]
        G = c[f"exp1_{k}_G"]
        ang = np.degrees(np.unwrap(np.angle(G)))
        ang = ang - ang[0]
        ax.plot(V, ang, color=colors[k], label=labels[k])
        ax2.plot(V, np.abs(G), color=colors[k], linestyle="--", alpha=0.55)
    ax.set_xlabel("DC Reverse Bias $V_{\\mathrm{bias}}$ (V)")
    ax.set_ylabel("Unwrapped Reflection Phase Shift (deg)")
    ax2.set_ylabel("Reflection Magnitude $|\\Gamma(V)|$ (dashed)")
    ax2.set_ylim(0.0, 1.08)
    ax.set_title("(a) Linear Phase & Amplitude Coupling")
    ax.legend(loc="lower right", fontsize=7.4)

    # (b) |a3(V)| Volterra vs Exact 2D HB markers
    ax = axes[0, 1]
    for k in ("abeywickrama_2p4g", "smv1231_2p4g", "smv2019_3p5g"):
        V = c[f"exp1_{k}_V"]
        a3 = c[f"exp1_{k}_a3"]
        dr = res["exp1_unit_cell"][k]["imd3_dynamic_range_db"]
        ax.plot(V, 20 * np.log10(np.abs(a3) + 1e-30), color=colors[k], label=f"{labels[k]} (DR {dr:.1f} dB)")
        vc = c[f"exp1_{k}_v_checks"]
        hb_m = c[f"exp1_{k}_hb_a3_mags"]
        ax.scatter(vc, 20 * np.log10(hb_m + 1e-30), color=colors[k], marker="o", s=26, zorder=5, edgecolors="k", linewidths=0.5)
    ax.set_xlabel("DC Reverse Bias $V_{\\mathrm{bias}}$ (V)")
    ax.set_ylabel("$20\\log_{10}|a_3(V)|$ (dB re $\\mathrm{V}^{-2}$)")
    ax.set_ylim(-122, 6)
    ax.set_title("(b) Bias-Dependent IMD3 Kernel ($\\Delta f=25$ MHz): Volterra vs Exact HB")
    ax.legend(loc="upper right", fontsize=7.2)

    # (c) Baseband bias-feed R_bias sensitivity (SMV1231 @ df=25 MHz) & interior 3.5G notch inset
    ax = axes[1, 0]
    V_m4 = c["exp1_m4_smv1231_V"]
    ax.plot(V_m4, 20 * np.log10(np.abs(c["exp1_m4_smv1231_rbias_0_a3"]) + 1e-30), "-", color="#1f77b4", lw=2.1, label="SMV1231 $R_{\\mathrm{bias}} = 0\\,\\Omega$ (ideal short)")
    ax.plot(V_m4, 20 * np.log10(np.abs(c["exp1_m4_smv1231_rbias_50_a3"]) + 1e-30), "--", color="#2ca02c", lw=1.7, label="SMV1231 $R_{\\mathrm{bias}} = 50\\,\\Omega$")
    ax.plot(V_m4, 20 * np.log10(np.abs(c["exp1_m4_smv1231_rbias_1k_a3"]) + 1e-30), "-.", color="#ff7f0e", lw=1.9, label="SMV1231 $R_{\\mathrm{bias}} = 1\\,\\mathrm{k}\\Omega$")
    ax.plot(V_m4, 20 * np.log10(np.abs(c["exp1_m4_smv1231_rbias_10k_a3"]) + 1e-30), ":", color="#d62728", lw=2.2, label="SMV1231 $R_{\\mathrm{bias}} = 10\\,\\mathrm{k}\\Omega$")
    ax.set_xlabel("DC Reverse Bias $V_{\\mathrm{bias}}$ (V)")
    ax.set_ylabel("$20\\log_{10}|a_3(V)|$ (dB re $\\mathrm{V}^{-2}$)")
    ax.set_ylim(-112, -4)
    ax.set_title("(c) Baseband Bias-Feed $R_{\\mathrm{bias}}$ Impact on SMV1231 ($\\Delta f=25$ MHz)")
    ax.legend(loc="upper right", fontsize=7.2)

    # Inset showing Synthetic-3.5G 2nd-harmonic cancellation notch
    ax_in = ax.inset_axes([0.10, 0.11, 0.44, 0.42])
    V_35 = c["exp1_smv2019_3p5g_V"]
    ax_in.plot(V_35, 20 * np.log10(np.abs(c["exp1_smv2019_3p5g_a3"]) + 1e-30), color="#2ca02c", lw=1.5, label="$|a_3|$")
    ax_in.plot(V_35, 20 * np.log10(np.abs(c["exp1_smv2019_3p5g_a3_dir"]) + 1e-30), "--", color="#1f77b4", lw=1.1, label="$C''$")
    ax_in.plot(V_35, 20 * np.log10(np.abs(c["exp1_smv2019_3p5g_a3_21"]) + 1e-30), ":", color="#ff7f0e", lw=1.2, label="$2\\omega_1$")
    vn = res["exp1_unit_cell"]["smv2019_3p5g"]["second_harmonic_interior_notch_v"]
    if vn is not None:
        ax_in.axvline(vn, color="k", ls="-.", lw=0.8)
    ax_in.set_title("Synth.-3.5G $2\\omega_1$ notch", fontsize=7.5, pad=2)
    ax_in.tick_params(labelsize=6.5)
    ax_in.legend(loc="upper right", fontsize=6.0, framealpha=0.85)

    # (d) Quadrature-coherent alignment law: angle(a3 / Gamma)
    ax = axes[1, 1]
    for k in ("abeywickrama_2p4g", "smv1231_2p4g", "smv2019_3p5g"):
        V = c[f"exp1_{k}_V"]
        diff_deg = np.degrees(np.angle(c[f"exp1_{k}_a3"] * np.conj(c[f"exp1_{k}_G"])))
        ax.plot(V, diff_deg, color=colors[k], label=labels[k])
    ax.axhline(-90.0, color="k", ls="--", alpha=0.5, lw=1.0, label="Exact quadrature ($-90^\\circ$)")
    ax.set_xlabel("DC Reverse Bias $V_{\\mathrm{bias}}$ (V)")
    ax.set_ylabel("$\\angle a_3(V) - \\angle \\Gamma(V)$ (deg)")
    ax.set_ylim(-185, 185)
    ax.set_title("(d) Quadrature-Coherent Self-IMD3 Phase Alignment")
    ax.legend(loc="upper right", fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig1_unit_cell_physics")


def make_fig2(res: dict, c: dict):
    fig = plt.figure(figsize=(11.2, 4.4))
    gs = GridSpec(1, 3, width_ratios=[1.55, 0.45, 1.55], wspace=0.22, figure=fig)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1], sharey=ax_l)
    ax_b = fig.add_subplot(gs[0, 2])
    fig.subplots_adjust(wspace=0.14)

    exp2 = res["exp2_self_imd3"]
    base = exp2["hero_baselines"]
    p_ref = base["amp_safe"]["p_sig_dbm"]

    vol_loss = p_ref - c["exp2_pareto_vol_sig_dbm"]
    hb_loss = p_ref - c["exp2_pareto_hb_sig_dbm"]
    lin_loss = p_ref - base["linear_phase"]["p_sig_dbm"]
    ls_loss = p_ref - base["linear_safe"]["p_sig_dbm"]
    t0_loss = p_ref - base["common_phase_opt"]["p_sig_dbm"]

    for a in (ax_l, ax_r):
        a.plot(vol_loss, c["exp2_pareto_vol_sdr_db"], "s--", color="#ff7f0e", label="Volterra-Safe (Exact HB eval)")
        a.plot(hb_loss, c["exp2_pareto_hb_sdr_db"], "o-", color="#1f77b4", lw=2.2, label="Proposed HB-LUT (Safe $V_{\\min}\\geq 0.05$V)")

    # Baselines on left axis (relative to Amp-Aware-Safe RX power) — ALL points enclosed in axes (P8)
    ax_l.scatter([lin_loss], [base["linear_phase"]["sdr_db"]], c="#d62728", marker="X", s=95, zorder=6,
                 label=f"Linear (unsafe, $V_{{\\min}}={base['linear_phase']['min_vc_total']:+.2f}$V)")
    ax_l.scatter([ls_loss], [base["linear_safe"]["sdr_db"]], c="#e377c2", marker="^", s=75, zorder=6,
                 label="Linear-Safe")
    ax_l.scatter([0.0], [base["amp_safe"]["sdr_db"]], c="#9467bd", marker="D", s=65, zorder=6, label="Amp-Aware-Safe")
    ax_l.scatter([t0_loss], [base["common_phase_opt"]["sdr_db"]], c="#2ca02c", marker="*", s=115, zorder=6,
                 label="Common-Phase $\\theta_0^*$ (safe)")
    ax_l.annotate(f"HB-LUT $\\lambda=5000$\n({hb_loss[-1]:.1f} dB, {c['exp2_pareto_hb_sdr_db'][-1]:.1f} dB)",
                  xy=(float(hb_loss[-1]), float(c["exp2_pareto_hb_sdr_db"][-1])),
                  xytext=(float(hb_loss[-1]) - 3.6, float(c["exp2_pareto_hb_sdr_db"][-1]) + 4.8),
                  fontsize=6.6, color="#1f77b4", ha="center",
                  arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.85))

    # Bias-Backoff (V>=4V) plotted accurately on broken right x-axis!
    bk_loss = p_ref - base["bias_backoff_4v"]["p_sig_dbm"]
    bk_sdr = base["bias_backoff_4v"]["sdr_db"]
    ax_r.scatter([bk_loss], [bk_sdr], c="#8c564b", marker="P", s=95, zorder=7)
    ax_r.annotate(f"Backoff\n($V\\geq 4$V)\n{bk_loss:.1f} dB", xy=(bk_loss, bk_sdr),
                  xytext=(bk_loss - 1.1, bk_sdr - 8.5), fontsize=7.0, color="#8c564b",
                  ha="center", arrowprops=dict(arrowstyle="->", color="#8c564b", lw=0.9))

    # Style broken x-axis (Minor #19 + P8 full enclosure of Linear & lam=5000)
    left_x = np.concatenate([[lin_loss, ls_loss, 0.0, t0_loss], vol_loss, hb_loss])
    ax_l.set_xlim(float(np.min(left_x)) - 1.2, float(np.max(left_x)) + 1.0)
    ax_r.set_xlim(max(12.0, bk_loss - 2.2), bk_loss + 2.2)
    ax_l.spines["right"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.tick_params(axis="y", left=False, labelleft=False)
    d = 0.025
    kwargs = dict(transform=ax_l.transAxes, color="k", clip_on=False, lw=1.0)
    ax_l.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    ax_l.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)
    kwargs.update(transform=ax_r.transAxes)
    ax_r.plot((-d * 3, +d * 3), (-d, +d), **kwargs)
    ax_r.plot((-d * 3, +d * 3), (1 - d, 1 + d), **kwargs)

    ax_l.set_ylim(15.5, 58.5)
    ax_l.set_ylabel("Exact-HB Self-IMD3 SDR at UE (dB)")
    fig.text(0.32, 0.01, "Power Loss vs. Amp-Aware-Safe (dB; $<0$ = gain)", ha="center", fontsize=9.3)
    ax_l.set_title("(a) Regime I Pareto (SMV1231-2.4G, 43 dBm)")
    ax_l.legend(loc="upper left", fontsize=6.7)

    # (b) EIRP Sweep (SDR vs EIRP, including safe baselines)
    sw = exp2["eirp_sweep"]
    eirps = [r["eirp_dbm"] for r in sw]
    ax_b.plot(eirps, [r["linear"]["sdr_db"] for r in sw], "X--", color="#d62728", label="Linear (unsafe)")
    ax_b.plot(eirps, [r["linear_safe"]["sdr_db"] for r in sw], "^--", color="#e377c2", label="Linear-Safe")
    ax_b.plot(eirps, [r["amp_safe"]["sdr_db"] for r in sw], "D:", color="#9467bd", label="Amp-Aware-Safe")
    ax_b.plot(eirps, [r["volterra_safe_lam900"]["sdr_db"] for r in sw], "s-.", color="#ff7f0e", label="Volterra-Safe ($\\lambda=900$)")
    ax_b.plot(eirps, [r["hb_lut_lam900"]["sdr_db"] for r in sw], "o-", color="#1f77b4", lw=2.2, label="Proposed HB-LUT ($\\lambda=900$)")
    for r in sw:
        if r["linear"]["min_vc_total"] < 0.0:
            ax_b.annotate("Fwd cond!", xy=(r["eirp_dbm"], r["linear"]["sdr_db"]),
                          xytext=(r["eirp_dbm"] + 1.1, r["linear"]["sdr_db"] - 5.2),
                          fontsize=7.4, color="#d62728", fontweight="bold",
                          arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))
            break
    ax_b.set_xlabel("BS Transmit EIRP (dBm)")
    ax_b.set_ylabel("Exact-HB Self-IMD3 SDR at UE (dB)")
    ax_b.set_title("(b) SMV1231-2.4G Self-IMD3 SDR vs. BS EIRP")
    ax_b.legend(loc="upper right", fontsize=7.0)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.145, top=0.91, wspace=0.22)
    save_fig(fig, "fig2_regime1_self_imd3")


def make_fig3(res: dict, c: dict):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.55))
    exp3 = res["exp3_blocker_coexistence"]
    hero = exp3["hero"]

    # (a) Free Common Phase theta_0 sweep
    ax = axes[0]
    t0 = c["exp3_t0_deg"]
    l1 = ax.plot(t0, c["exp3_t0_sindr_db"], "o-", ms=2.6, color="#1f77b4", label="Lin")
    l1s = ax.plot(t0, c["exp3_t0_safe_sindr_db"], "^-", ms=2.6, color="#2ca02c", label="Lin-Safe")
    amp_snr = hero["amp_safe"]["snr_lin_db"]
    l2 = ax.axhline(amp_snr, color="k", ls="--", lw=1.2, label=f"SNR {amp_snr:.1f}")
    ax2 = ax.twinx()
    l3 = ax2.plot(t0, c["exp3_t0_imd_dbm"], "--", color="#d62728", alpha=0.85, label="IMD3")
    l4 = ax2.axhline(-94.0, color="#d62728", ls=":", alpha=0.65, lw=1.1, label="Noise -94")
    ax.set_xlabel("Common Phase $\\theta_0$ (deg)", fontsize=11.8)
    ax.set_ylabel("UE SINDR (dB)", color="#1f77b4", fontsize=11.8)
    ax2.set_ylabel("IMD3 Power (dBm)", color="#d62728", fontsize=11.8)
    ax.tick_params(labelsize=11.2)
    ax2.tick_params(labelsize=11.2)
    ax.set_ylim(10.0, 45.0)
    ax2.set_ylim(-115.0, -43.0)
    lin_span = hero["theta0_sweep_sig_range_db"]
    ax.set_title(f"(a) $\\theta_0$ Sweep ({lin_span:.2f} dB)", fontsize=12.2)
    lines = l1 + l1s + [l2] + l3 + [l4]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper center", ncol=2, fontsize=11.2,
              framealpha=0.92, columnspacing=0.55, handlelength=1.2, handletextpad=0.3, borderpad=0.2, labelspacing=0.18)

    # (b) 100-Seed Monte Carlo SINDR Boxplot (SMV1231-2.4G) including matched-ACS baselines (P5)
    ax = axes[1]
    mc_keys = [
        "linear_rand_t0", "linear_safe", "amp_safe", "bias_backoff_4v",
        "common_phase_opt", "linear_acs_safe", "volterra_safe", "hb_lut_sindr",
    ]
    mc_labels = [
        "Lin$^\\dagger$", "Lin-Safe", "Amp-Safe", "4V",
        "$\\theta_0^*$", "Lin-ACS", "Volt-ACS", "HB-LUT",
    ]
    data = [c[f"exp3_mc_sindr_{k}"] for k in mc_keys]
    bp = ax.boxplot(data, tick_labels=mc_labels, patch_artist=True, showfliers=True)
    ax.tick_params(axis="x", labelsize=10.6, rotation=32)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")
        lbl.set_rotation_mode("anchor")
    ax.tick_params(axis="y", labelsize=11.2)
    pal = ["#d62728", "#e377c2", "#9467bd", "#8c564b", "#2ca02c", "#17becf", "#ff7f0e", "#1f77b4"]
    for patch, col in zip(bp["boxes"], pal):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax.axhline(exp3["monte_carlo_100seeds"]["amp_safe_snr_median_db"], color="k", ls="--", lw=1.2, label="Med. SNR")
    ax.set_ylabel("2D-HB SINDR (dB)", fontsize=11.8)
    ax.set_title("(b) 100-Seed MC (ACS=45)", fontsize=12.2)
    ax.legend(loc="lower right", fontsize=11.2, framealpha=0.92, handlelength=1.2, handletextpad=0.3, borderpad=0.2)

    # (c) 3-Varactor Blocker Power Sweep at df = 25 MHz
    ax = axes[2]
    v_styles = [
        ("smv1231_2p4g", "SMV", "#d62728", "s"),
        ("abeywickrama_2p4g", "Mod2.4", "#1f77b4", "o"),
        ("smv2019_3p5g", "Syn3.5", "#2ca02c", "^"),
    ]
    for pkey, plab, col, mk in v_styles:
        e = c[f"exp3_vsweep_{pkey}_eirp"]
        ax.plot(e, c[f"exp3_vsweep_{pkey}_amp_safe"], f"{mk}--", color=col, alpha=0.58, ms=4.2, label=f"{plab} Amp")
        ax.plot(e, c[f"exp3_vsweep_{pkey}_hb"], f"{mk}-", color=col, lw=1.9, ms=4.2, label=f"{plab} HB")
    ax.set_xlabel("Blocker EIRP (dBm)", fontsize=11.8)
    ax.set_ylabel("2D-HB SINDR (dB)", fontsize=11.8)
    ax.tick_params(labelsize=11.2)
    ax.set_title("(c) Preset EIRP Sweep", fontsize=12.2)
    ax.legend(loc="lower left", fontsize=11.2, ncol=1, framealpha=0.92, handlelength=1.2, handletextpad=0.3, borderpad=0.2, labelspacing=0.15)

    fig.tight_layout(pad=0.35, w_pad=0.65)
    save_fig(fig, "fig3_regime2_blocker_coexistence")


def make_fig4(res: dict, c: dict):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.55))
    exp4 = res["exp4_victim_pattern"]

    # (a) Angular Radiation Pattern (SMV1231 Victim Nulling + 5% Tolerance marker)
    ax = axes[0]
    th = c["exp4_thetas"]
    ax.plot(th, c["exp4_lin_f1_dbm"], color="#1f77b4", ls="--", alpha=0.65, label="Lin (LS)")
    ax.plot(th, c["exp4_hb_f1_dbm"], color="#1f77b4", lw=1.9, label="Lin (HB)")
    ax.plot(th, c["exp4_lin_imd_dbm"], color="#d62728", ls="--", alpha=0.65, label="IMD3 (LS)")
    ax.plot(th, c["exp4_hb_imd_dbm"], color="#d62728", lw=1.9, label="IMD3 (HB)")
    tol5 = float(c["exp4_tol_5pct_med_dbm"][0])
    ax.scatter([-20.0], [tol5], color="#ff7f0e", marker="*", s=100, zorder=8, edgecolors="k", linewidths=0.5,
               label=f"5% $C$ ({tol5:.1f})")
    ax.axvline(25.0, color="#1f77b4", ls=":", lw=1.0)
    ax.axvline(-20.0, color="#d62728", ls=":", lw=1.0)
    ax.set_xlabel("Angle $\\theta$ (deg)", fontsize=11.8)
    ax.set_ylabel("Power at 20 m (dBm)", fontsize=11.8)
    ax.tick_params(labelsize=11.2)
    ax.set_ylim(-135, 34)
    ax.set_yticks([-125, -100, -75, -50, -25, 0])
    ax.set_title("(a) Reg. III Null (SMV)", fontsize=12.2)
    ax.legend(loc="upper center", ncol=2, fontsize=10.6, framealpha=0.95,
              columnspacing=0.45, handlelength=1.0, handletextpad=0.25, borderpad=0.18, labelspacing=0.12)

    # (b) 10-Geometry Direct-DAC vs Post-Quantized DAC & Volterra-ACS
    ax = axes[1]
    bits = c["exp6_dac_bits"]
    ax.fill_between(bits, c["exp6_dac_hb_direct_p25"], c["exp6_dac_hb_direct_p75"], color="#1f77b4", alpha=0.18, label="HB IQR")
    ax.plot(bits, c["exp6_dac_hb_direct_med"], "o-", color="#1f77b4", lw=1.9, ms=4.2, label="HB Direct")
    if "exp6_dac_vol_direct_med" in c:
        ax.plot(bits, c["exp6_dac_vol_direct_med"], "^-.", color="#d62728", lw=1.6, ms=4.2, label="Volt Direct")
    ax.plot(bits, c["exp6_dac_hb_postq_med"], "x--", color="#ff7f0e", lw=1.7, ms=4.5, label="Post-Q")
    ax.plot(bits, c["exp6_dac_t0_med"], "s:", color="#2ca02c", lw=1.7, ms=4.0, label="Common $\\theta_0^*$")
    ax.set_xticks(bits)
    ax.set_xlabel("DAC Bits", fontsize=11.8)
    ax.set_ylabel("2D-HB SINDR (dB)", fontsize=11.8)
    ax.tick_params(labelsize=11.2)
    ax.set_title("(b) Direct-DAC Quant.", fontsize=12.2)
    ax.legend(loc="lower right", fontsize=11.2, framealpha=0.92, handlelength=1.2, handletextpad=0.3, borderpad=0.2, labelspacing=0.16)

    # (c) 10-Geometry Imperfect Blocker Angle CSI
    ax = axes[2]
    errs = c["exp6_csi_err_deg"]
    ax.fill_between(errs, c["exp6_csi_hb_p25"], c["exp6_csi_hb_p75"], color="#1f77b4", alpha=0.18, label="HB IQR")
    ax.plot(errs, c["exp6_csi_hb_med"], "o-", color="#1f77b4", lw=1.9, ms=4.2, label="HB-LUT")
    if "exp6_csi_vol_med" in c:
        ax.plot(errs, c["exp6_csi_vol_med"], "^-.", color="#d62728", lw=1.6, ms=4.2, label="Volt-ACS")
    ax.plot(errs, c["exp6_csi_t0_med"], "s--", color="#2ca02c", lw=1.7, ms=4.0, label="Common $\\theta_0^*$")
    ax.plot(errs, c["exp6_csi_as_med"], "D:", color="#9467bd", lw=1.6, ms=4.0, label="Amp-Safe")
    ax.set_xlabel("Angle Error $|\\Delta\\theta_{\\mathrm{blk}}|$ (deg)", fontsize=11.8)
    ax.set_ylabel("2D-HB SINDR (dB)", fontsize=11.8)
    ax.set_ylim(11.0, 29.0)
    ax.tick_params(labelsize=11.2)
    ax.set_title("(c) Blocker Angle Error", fontsize=12.2)
    ax.legend(loc="lower left", fontsize=11.2, framealpha=0.92, handlelength=1.2, handletextpad=0.3, borderpad=0.2, labelspacing=0.16)

    fig.tight_layout(pad=0.35, w_pad=0.65)
    save_fig(fig, "fig4_regime3_victim_and_robustness")


def make_fig4_tvt(res: dict, c: dict):
    """TVT-specific 2-panel Fig. 4: (a) Regime III nominal patterns (no out-of-model 5% scatter),
    (b) 10-geometry Direct-DAC quantization. Panel (c) CSI moves to Fig. 6."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55))

    # (a) Angular Radiation Pattern (SMV1231 Nominal Victim Nulling only; no out-of-model spread dot)
    ax = axes[0]
    th = c["exp4_thetas"]
    ax.plot(th, c["exp4_lin_f1_dbm"], color="#1f77b4", ls="--", alpha=0.65, label="Lin (LS)")
    ax.plot(th, c["exp4_hb_f1_dbm"], color="#1f77b4", lw=1.9, label="Lin (HB)")
    ax.plot(th, c["exp4_lin_imd_dbm"], color="#d62728", ls="--", alpha=0.65, label="IMD3 (LS)")
    ax.plot(th, c["exp4_hb_imd_dbm"], color="#d62728", lw=1.9, label="IMD3 (HB)")
    ax.axvline(25.0, color="#1f77b4", ls=":", lw=1.0)
    ax.axvline(-20.0, color="#d62728", ls=":", lw=1.0)
    ax.set_xlabel("Angle $\\theta$ (deg)", fontsize=9.2)
    ax.set_ylabel("Power at 20 m (dBm)", fontsize=9.2)
    ax.tick_params(labelsize=8.3)
    ax.set_ylim(-135, 38)
    ax.set_yticks([-125, -100, -75, -50, -25, 0])
    ax.set_title("(a) Reg. III Nominal Null (SMV1231)", fontsize=9.6)
    ax.legend(loc="upper center", ncol=2, fontsize=7.8, framealpha=0.95,
              columnspacing=0.6, handlelength=1.2, handletextpad=0.3, borderpad=0.2, labelspacing=0.14)

    # (b) 10-Geometry Direct-DAC vs Post-Quantized DAC & Volterra-ACS
    ax = axes[1]
    bits = c["exp6_dac_bits"]
    ax.fill_between(bits, c["exp6_dac_hb_direct_p25"], c["exp6_dac_hb_direct_p75"], color="#1f77b4", alpha=0.18, label="HB IQR")
    ax.plot(bits, c["exp6_dac_hb_direct_med"], "o-", color="#1f77b4", lw=1.9, ms=4.2, label="HB Direct")
    if "exp6_dac_vol_direct_med" in c:
        ax.plot(bits, c["exp6_dac_vol_direct_med"], "^-.", color="#d62728", lw=1.6, ms=4.2, label="Volt Direct")
    ax.plot(bits, c["exp6_dac_hb_postq_med"], "x--", color="#ff7f0e", lw=1.7, ms=4.5, label="Post-Q")
    ax.plot(bits, c["exp6_dac_t0_med"], "s:", color="#2ca02c", lw=1.7, ms=4.0, label="Common $\\theta_0^*$")
    ax.set_xticks(bits)
    ax.set_xlabel("DAC Bits", fontsize=9.2)
    ax.set_ylabel("2D-HB SINDR (dB)", fontsize=9.2)
    ax.tick_params(labelsize=8.3)
    ax.set_title("(b) 10-Geom. Direct-DAC Quant.", fontsize=9.6)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92, handlelength=1.2, handletextpad=0.3, borderpad=0.2, labelspacing=0.16)

    fig.tight_layout(pad=0.45, w_pad=0.9)
    save_fig(fig, "fig4_tvt_regime3")


def make_fig5(res: dict, c: dict):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    ofdm_s = res["exp5_ofdm_passband"]["self_ofdm_modeled_2p4g_d3p5"]

    # (a) Exact 4096-pt Passband OFDM Spectrum (5 MHz discrete bin PSD & ACLR)
    ax = axes[0]
    freqs_mhz = c["exp5_offsets"] * 5.0
    ax.plot(freqs_mhz, c["exp5_psd_lin_dbm"], "X--", ms=4, color="#d62728",
            label=f"Linear unsafe (ACLR {ofdm_s['linear']['aclr_db']['point']:.1f} dB)")
    ax.plot(freqs_mhz, c["exp5_psd_as_dbm"], "D:", ms=3.5, color="#9467bd",
            label=f"Amp-Safe (ACLR {ofdm_s['amp_safe']['aclr_db']['point']:.1f} dB)")
    ax.plot(freqs_mhz, c["exp5_psd_eqrx_dbm"], "^-.", ms=3.5, color="#ff7f0e",
            label=f"Amp-Safe Equal-RX (ACLR {ofdm_s['amp_safe_equal_rx']['aclr_db']['point']:.1f} dB)")
    ax.plot(freqs_mhz, c["exp5_psd_hb_dbm"], "o-", ms=4, color="#1f77b4", lw=2.0,
            label=f"HB-LUT Opt (ACLR {ofdm_s['hb_lut_opt']['aclr_db']['point']:.1f} dB)")
    ax.axvspan(-22.5, 22.5, color="gray", alpha=0.12, label="In-band 8 subcarriers (5 MHz grid)")
    ax.set_xlabel("Baseband Offset on 5 MHz Subcarrier Grid (MHz)")
    ax.set_ylabel("Subcarrier Bin Power (dBm / 5 MHz)")
    ax.set_title("(a) 64-QAM OFDM Spectrum (5 MHz Bin Integration)")
    ax.legend(loc="lower center", fontsize=6.4)

    # (b) 64-QAM Constellation — Amp-Aware-Safe (Equal RX Power!)
    ax = axes[1]
    tx = c["exp5_const_tx"]
    rx_as = c["exp5_const_as"]
    ax.scatter(tx.real, tx.imag, c="black", marker="+", s=38, alpha=0.5, label="Ideal 64-QAM")
    ax.scatter(rx_as.real, rx_as.imag, c="#ff7f0e", s=22, alpha=0.85, label="Amp-Safe (Equal-RX)")
    ax.set_aspect("equal", "box")
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.35, 1.62)
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_title(f"(b) Amp-Safe Equal-RX: EVM = {ofdm_s['amp_safe_equal_rx']['evm_pooled_pct']['point']:.2f}%")
    ax.legend(loc="upper center", ncol=2, fontsize=7.1, frameon=True)

    # (c) 64-QAM Constellation — Proposed HB-LUT
    ax = axes[2]
    rx_hb = c["exp5_const_hb"]
    ax.scatter(tx.real, tx.imag, c="black", marker="+", s=38, alpha=0.5, label="Ideal 64-QAM")
    ax.scatter(rx_hb.real, rx_hb.imag, c="#1f77b4", s=22, alpha=0.85, label="HB-LUT Opt")
    ax.set_aspect("equal", "box")
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.35, 1.62)
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_title(f"(c) Proposed HB-LUT: EVM = {ofdm_s['hb_lut_opt']['evm_pooled_pct']['point']:.2f}%")
    ax.legend(loc="upper center", ncol=2, fontsize=7.1, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig5_ofdm_64qam_validation")


def main():
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        res = json.load(f)
    curves = dict(np.load(CURVES_NPZ))

    if "--tvt-fig4" in sys.argv:
        make_fig4_tvt(res, curves)
        print(f"Generated fig4_tvt_regime3 (PNG + PDF) in {FIG_DIR}")
        return

    make_fig1(res, curves)
    make_fig2(res, curves)
    make_fig3(res, curves)
    make_fig4(res, curves)
    make_fig5(res, curves)
    print(f"Generated 5 publication figures (PNG + PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()
