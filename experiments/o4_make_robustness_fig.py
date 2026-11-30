"""O4 11-27: robustness figure from results/o4_robustness_1127_{e3,e3b,e6,e7}.json (no recomputation)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda n: json.load(open(os.path.join(ROOT, "results", f"o4_robustness_1127_{n}.json"), encoding="utf-8"))  # noqa: E731
E3_RAW = json.load(open(os.path.join(ROOT, "results", "a3_robustness_1127_raw", "e3_e3b_raw.json"), encoding="utf-8"))

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.5, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})
COL = {"amp": "#8e44ad", "vol": "#d62728", "hb": "#1f77b4"}
SIG = [0, 2, 5]

e7, e6, e3, e3b = R("e7"), R("e6"), R("e3"), R("e3b")
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.42))

# (a) Regime II pooled median SINDR vs sigma_C
mk = {"amp": "amp_safe", "vol": "volterra_safe", "hb": "hb_lut_sindr"}
lab = {"amp": "Amp-Safe", "vol": "Volterra-ACS", "hb": "HB-LUT"}
for k, m in mk.items():
    nom = [e7["nominal_cell"]["nominal_mask"]["median_sindr_db"][m]] + \
          [e7["cases"][f"{s / 100}|nominal_mask"]["pooled_median_sindr_db"][m] for s in (2, 5)]
    rob = [e7["nominal_cell"]["nominal_mask"]["median_sindr_db"][m]] + \
          [e7["cases"][f"{s / 100}|robust_{s}"]["pooled_median_sindr_db"][m] for s in (2, 5)]
    ax[0].plot(SIG, rob, "-o", color=COL[k], ms=3.5, label=lab[k])
    ax[0].plot(SIG[1:], nom[1:], "--x", color=COL[k], ms=4, alpha=0.6)
ax[0].set_title("(a) Reg. II, 30 geoms")
ax[0].set_xlabel(r"Capacitance spread $\sigma_C$ (%)")
ax[0].set_ylabel("Median SINDR (dB)")
ax[0].set_xticks(SIG)
ax[0].set_ylim(13.2, 29.6)
ax[0].legend(loc="upper right", frameon=False, ncol=1, handlelength=1.4)
ax[0].text(0.03, 0.24, "solid: TA screen\n" + r"dashed $\times$: nom. mask$^\dagger$", fontsize=7, transform=ax[0].transAxes)

# (b) Regime III victim IMD3 median vs sigma_C
mk3 = {"amp": "amp_safe", "vol": "volterra_null", "hb": "hb_lut_null"}
for k, m in mk3.items():
    n0 = e6["cases"]["sigmaC_2pct__nominal_mask"]["nominal_cell"][m]["imd_dbm"]
    nom = [e6["cases"][f"sigmaC_{s}pct__nominal_mask"]["imd_median_dbm"][m] for s in (2, 5)]
    rob = [e6["cases"][f"sigmaC_{s}pct__robust_{s}"]["imd_median_dbm"][m] for s in (2, 5)]
    ax[1].plot(SIG, [n0] + rob, "-o", color=COL[k], ms=3.5, label=lab[k].replace("-ACS", " Null"))
    ax[1].plot(SIG[1:], nom, "--x", color=COL[k], ms=4, alpha=0.6)
ax[1].set_title("(b) Reg. III victim IMD3")
ax[1].set_xlabel(r"Capacitance spread $\sigma_C$ (%)")
ax[1].set_ylabel("Median victim IMD3 (dBm)")
ax[1].set_xticks(SIG)
ax[1].legend(loc="lower right", frameon=False)

# (c) Blocker-angle error (signed positive shift +Delta theta_blk): paired median gain over Amp-Safe with 95% CI, 30 geometries
rows = sorted(e3["all_geoms"] + e3b["all_geoms"], key=lambda t: t["angle_err_deg"])
x = np.array([t["angle_err_deg"] for t in rows])
safety_map = E3_RAW["safety_by_angle"]
for k, key, s_key in (("hb", "hb_minus_amp_paired_median", "hb_true_ch"),
                      ("vol", "vol_minus_amp_paired_median", "vol_true_ch")):
    y = np.array([t[key]["point"] for t in rows])
    lo = np.array([t[key]["ci95_lo"] for t in rows])
    hi = np.array([t[key]["ci95_hi"] for t in rows])
    uncert = np.array([safety_map[f"{t['angle_err_deg']:g}"][s_key]["n_cert_neg"] > 0 for t in rows])
    ax[2].fill_between(x, lo, hi, color=COL[k], alpha=0.15, lw=0)
    ax[2].plot(x, y, "-o", color=COL[k], ms=3, label=lab[k])
    if np.any(uncert):
        ax[2].plot(x[uncert], y[uncert], "o", mfc="white", mec=COL[k], mew=1.2, ms=3.8, zorder=5)
ax[2].axhline(0.0, color="k", lw=0.8)
ax[2].set_title(r"(c) Positive shift $+\Delta\theta_{\mathrm{blk}}$")
ax[2].set_xlabel(r"Signed error $\Delta\theta_{\mathrm{blk}}$ (deg)")
ax[2].set_ylabel("Paired gain over Amp-Safe (dB)")
ax[2].legend(loc="upper right", frameon=False)
ax[2].text(0.03, 0.04, r"open $\circ$: $\geq 1$ uncert. ($V_{\min}<0$)", fontsize=6.8, transform=ax[2].transAxes)

for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(pad=0.6, w_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(ROOT, "figures", f"fig6_o4_tolerance_csi_robustness.{ext}"),
                dpi=200, bbox_inches="tight", pad_inches=0.05)
print("saved figures/fig6_o4_tolerance_csi_robustness.{pdf,png}")
