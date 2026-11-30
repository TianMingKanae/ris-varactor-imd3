"""O4 11-27: TVT Fig. 6 from raw rows only (no new HB solves).

(a) Regime I  (e10, 30 geoms): paired SDR gain of HB-LUT over Equal-RX Amp-Safe.
(b) Regime II (e7 parts, 30 geoms): paired SINDR gain over Amp-Safe, HB-LUT and Volterra-ACS.
(c) Regime III (e9, 30 geoms): paired victim-IMD3 suppression over Amp-Safe, HB-LUT and Volterra null.
    sigma_C = 0: nominal cell, nominal mask; 2% / 5%: shared sigma-matched TA screen, 8 shared draws/geometry,
    per-geometry median, paired percentile bootstrap over geometries (5000, seed 20261127). Error bars = 95% CI.
(d) Blocker-angle error, signed: e3_e3b_raw (positive shifts) + e11 (negative shifts), 30 exp6 geometries,
    paired SINDR gain over CSI-free Amp-Safe; open markers = >= 1 geometry with a negative true-channel certificate.
Writes figures/fig6_tvt_robustness.{pdf,png} and results/o4_completion_1127/fig6_tvt_values.json.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.o4_robustness_1127 import boot_median_diff  # noqa: E402

J = lambda p: json.load(open(os.path.join(ROOT, p), encoding="utf-8"))  # noqa: E731
COL = {"hb": "#1f77b4", "vol": "#d62728"}
LAB = {"hb": "HB-LUT", "vol": "Volterra"}
SIG = (0, 2, 5)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})


def sigma_series(parts, metric, a, b, sign=1.0):
    """[(point, lo, hi)] at sigma 0 / 2 / 5 for paired (a - b) * sign."""
    out = []
    va = np.array([p["nominal_cell"]["nominal_mask"][a][metric] for p in parts])
    vb = np.array([p["nominal_cell"]["nominal_mask"][b][metric] for p in parts])
    out.append(boot_median_diff(sign * va, sign * vb))
    for s, tag in ((0.02, "robust_2"), (0.05, "robust_5")):
        ga = np.array([np.median([r[a][metric] for r in p["cases"][f"{s}|{tag}"]]) for p in parts])
        gb = np.array([np.median([r[b][metric] for r in p["cases"][f"{s}|{tag}"]]) for p in parts])
        out.append(boot_median_diff(sign * ga, sign * gb))
    return out


def load_parts(d):
    return [J(os.path.join(d, f"g{i:03d}.json")) for i in range(30)]


e10 = load_parts("results/o4_completion_1127/e10")
e9 = load_parts("results/o4_completion_1127/e9")
e7 = load_parts("results/o4_e7_parts")
for p in e7:
    assert p["error"] is None

vals = {
    "a_reg1_hb_minus_amp_eqrx_sdr": sigma_series(e10, "sdr_db", "hb_lut", "amp_safe_equal_rx"),
    "b_reg2_hb_minus_amp_sindr": sigma_series(e7, "sindr_db", "hb_lut_sindr", "amp_safe"),
    "b_reg2_vol_minus_amp_sindr": sigma_series(e7, "sindr_db", "volterra_safe", "amp_safe"),
    "c_reg3_hb_vs_amp_suppression": sigma_series(e9, "p_imd_dbm", "hb_lut_null", "amp_safe", sign=-1.0),
    "c_reg3_vol_vs_amp_suppression": sigma_series(e9, "p_imd_dbm", "volterra_null", "amp_safe", sign=-1.0),
}
# parity with C-PASSed e7 aggregates (F3)
e7s = J("results/o4_robustness_1127_e7.json")
for key, k_nom, k_case in (("b_reg2_hb_minus_amp_sindr", "hb_minus_amp", "hb_minus_amp_geom_median"),
                           ("b_reg2_vol_minus_amp_sindr", None, "volterra_minus_amp_geom_median")):
    refs = ([e7s["nominal_cell"]["nominal_mask"][k_nom]] if k_nom else [None]) + \
           [e7s["cases"]["0.02|robust_2"][k_case], e7s["cases"]["0.05|robust_5"][k_case]]
    for g, r in zip(vals[key], refs):
        if r is not None:
            for q in ("point", "ci95_lo", "ci95_hi"):
                assert abs(g[q] - r[q]) < 1e-9, (key, g, r)
print("e7 parity vs C-PASSed aggregates: OK")

pos = J("results/a3_robustness_1127_raw/e3_e3b_raw.json")
neg = J("results/o4_completion_1127/e11_summary.json")
csi = []
for r in pos["summary_all_geoms"]:
    k = f"{r['angle_err_deg']:g}"
    sb = pos["safety_by_angle"][k]
    csi.append({"dth": r["angle_err_deg"], "hb": r["hb_minus_amp_paired_median"], "vol": r["vol_minus_amp_paired_median"],
                "hb_cert_neg": sb["hb_true_ch"]["n_cert_neg"], "vol_cert_neg": sb["vol_true_ch"]["n_cert_neg"]})
for r in neg["summary"]:
    if r["angle_err_deg"] == 0.0:
        continue
    csi.append({"dth": r["angle_err_deg"], "hb": r["hb_minus_amp_paired_median"], "vol": r["vol_minus_amp_paired_median"],
                "hb_cert_neg": r["true_ch"]["hb"]["n_cert_neg"], "vol_cert_neg": r["true_ch"]["vol"]["n_cert_neg"]})
csi.sort(key=lambda t: t["dth"])
vals["d_csi_signed"] = csi

fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.2))


def errbars(a, series, key, dx, marker="o"):
    y = np.array([s["point"] for s in series])
    lo = np.array([s["ci95_lo"] for s in series])
    hi = np.array([s["ci95_hi"] for s in series])
    x = np.array(SIG, float) + dx
    a.errorbar(x, y, yerr=[y - lo, hi - y], fmt="-" + marker, color=COL[key], ms=3.2, lw=1.0, capsize=2, label=LAB[key])


errbars(ax[0], vals["a_reg1_hb_minus_amp_eqrx_sdr"], "hb", 0.0)
ax[0].set_title("(a) Reg. I SDR")
ax[0].set_ylabel("Paired gain (dB)")
errbars(ax[1], vals["b_reg2_hb_minus_amp_sindr"], "hb", -0.12)
errbars(ax[1], vals["b_reg2_vol_minus_amp_sindr"], "vol", 0.12, marker="s")
ax[1].set_title("(b) Reg. II SINDR")
errbars(ax[2], vals["c_reg3_hb_vs_amp_suppression"], "hb", -0.12)
errbars(ax[2], vals["c_reg3_vol_vs_amp_suppression"], "vol", 0.12, marker="s")
ax[2].set_ylim(0.0, 36.0)  # HB nominal-cell null (+67 dB, unvalidated) drawn off-scale
hb0 = vals["c_reg3_hb_vs_amp_suppression"][0]["point"]
ax[2].annotate(f"HB {hb0:.0f} dB\n(nominal,\nunvalidated)", xy=(1.04, 35.3), xytext=(2.3, 25.0), fontsize=6.3,
               color=COL["hb"], arrowprops={"arrowstyle": "->", "color": COL["hb"], "lw": 0.8})
ax[2].set_title("(c) Reg. III IMD3 suppression")
for a in ax[:3]:
    a.set_xticks(SIG)
    a.set_xlabel(r"$\sigma_C$ (%)")
    a.axhline(0.0, color="k", lw=0.6)
ax[1].legend(loc="upper right", frameon=False, handlelength=1.6)
ax[0].text(0.04, 0.05, r"$\sigma_C{=}0$: nominal" + "\n" + "2%, 5%: TA screen", fontsize=6.5, transform=ax[0].transAxes)

x = np.array([t["dth"] for t in csi])
for key, mk in (("hb", "o"), ("vol", "s")):
    y = np.array([t[key]["point"] for t in csi])
    lo = np.array([t[key]["ci95_lo"] for t in csi])
    hi = np.array([t[key]["ci95_hi"] for t in csi])
    ax[3].fill_between(x, lo, hi, color=COL[key], alpha=0.13, lw=0)
    ax[3].plot(x, y, "-", color=COL[key], lw=1.0, label=LAB[key])
    unc = np.array([t[f"{key}_cert_neg"] > 0 for t in csi])
    ax[3].plot(x[~unc], y[~unc], mk, color=COL[key], ms=3.0)
    ax[3].plot(x[unc], y[unc], mk, mfc="white", mec=COL[key], ms=3.2)
ax[3].axhline(0.0, color="k", lw=0.6)
ax[3].set_xticks([-6, -4, -2, 0, 2, 4, 6])
ax[3].set_xlabel(r"Blocker-angle error $\Delta\theta_{\mathrm{blk}}$ (deg)")
ax[3].set_title("(d) Reg. II blocker CSI")
ax[3].text(0.5, 0.04, "open: uncertified", fontsize=6.5, ha="center", transform=ax[3].transAxes)
ax[3].legend(loc="upper right", frameon=False, handlelength=1.4)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(pad=0.4, w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(ROOT, "figures", f"fig6_tvt_robustness.{ext}"), dpi=220, bbox_inches="tight", pad_inches=0.03)
with open(os.path.join(ROOT, "results", "o4_completion_1127", "fig6_tvt_values.json"), "w", encoding="utf-8") as f:
    json.dump(vals, f, indent=1)
print("saved figures/fig6_tvt_robustness.{pdf,png} and results/o4_completion_1127/fig6_tvt_values.json")
for k, v in vals.items():
    if k != "d_csi_signed":
        print(k, [f"{s['point']:+.2f} [{s['ci95_lo']:+.2f},{s['ci95_hi']:+.2f}]" for s in v])
