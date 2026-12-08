"""Reproduce Figures 3-12 purely from computed simulation outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config_loader import ROOT_DIR, load_normalization_config, load_paper_targets
from src.evaluation.case_studies import run_cases_c1_to_c6, run_table9_study
from src.evaluation.metrics import evaluate_all_methods
from src.index.aggregator import LAYER_NAMES as _LAYER_NAMES
from src.index.layers import get_effective_norm_config

FIGURES_DIR = ROOT_DIR / "reports" / "figures"


def generate_all_figures(scenarios_df: pd.DataFrame | None = None) -> list[Path]:
    """Generate Figures 3-12 from computed model outputs and save to reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    targets = load_paper_targets()
    norm_cfg = get_effective_norm_config()
    cls_cfg = load_normalization_config()["classification"]

    if scenarios_df is None:
        scenarios_df = pd.read_parquet(ROOT_DIR / "data" / "processed" / "scenarios.parquet")

    eval_out = evaluate_all_methods(scenarios_df, norm_cfg=norm_cfg)
    w_fitted = np.asarray(eval_out["weights_fitted"], dtype=float)
    c1_c6 = run_cases_c1_to_c6(norm_cfg=norm_cfg, weights_fitted=w_fitted, include_time_domain=True)
    t9_rows = run_table9_study(norm_cfg=norm_cfg, weights_fitted=w_fitted)

    saved: list[Path] = []
    cases = ["C1", "C2", "C3", "C4", "C5", "C6"]

    # Figure 3: Reported vs Equal-Weight vs Fitted-Weight ASC-DGSI bars
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(cases))
    w_bar = 0.26
    rep_scores = [targets["table8"][c]["reported_score"] for c in cases]
    eq_scores = [c1_c6[c].asc_dgsi_equal for c in cases]
    fit_scores = [c1_c6[c].asc_dgsi for c in cases]
    ax.bar(x - w_bar, rep_scores, width=w_bar, label="Paper reported", color="#64748b")
    ax.bar(x, eq_scores, width=w_bar, label="Reproduced (equal w=1/8)", color="#0ea5e9")
    ax.bar(x + w_bar, fit_scores, width=w_bar, label="Reproduced (fitted w)", color="#10b981")
    for thresh, lbl in [
        (float(cls_cfg["secure_min"]), "Secure"),
        (float(cls_cfg["acceptable_min"]), "Acceptable"),
        (float(cls_cfg["marginal_min"]), "Marginal"),
    ]:
        ax.axhline(thresh, ls="--", lw=1.0, color="#ef4444", alpha=0.62)
        ax.text(len(cases) - 0.55, thresh + 0.012, lbl, fontsize=8, color="#b91c1c")
    ax.set_xticks(x)
    ax.set_xticklabels(cases)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Composite ASC-DGSI")
    ax.set_title("Fig. 3: ASC-DGSI Comparison Across Cases C1-C6")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    p3 = FIGURES_DIR / "fig3_scores_c1_c6.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved.append(p3)

    # Figure 4: Computed POI voltage vs IRES penetration
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    pens = [25, 50, 75, 90]
    v_gfl = [c1_c6[f"C{i}"].raw_inputs.v_pu for i in range(1, 5)]
    ax.plot(pens, v_gfl, "o-", color="#2563eb", lw=2.0, label="C1-C4: GFL")
    ax.plot([90, 90, 90], [v_gfl[-1], c1_c6["C5"].raw_inputs.v_pu, c1_c6["C6"].raw_inputs.v_pu], "s--", color="#059669", label="C4-C6: Mitigation")
    for lbl, yv in [("C4", v_gfl[-1]), ("C5", c1_c6["C5"].raw_inputs.v_pu), ("C6", c1_c6["C6"].raw_inputs.v_pu)]:
        ax.annotate(lbl, (90.7, yv), fontsize=9)
    ax.axhline(1.0, ls=":", color="gray")
    ax.set_xlabel("IRES Penetration (%)")
    ax.set_ylabel("Computed POI Voltage |V_p| (pu)")
    ax.set_title("Fig. 4: Computed POI Voltage vs IRES Penetration")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    p4 = FIGURES_DIR / "fig4_poi_voltage.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    saved.append(p4)

    # Figure 5: Computed dominant eigenvalue migration (paper's Fig. 5 was schematic)
    fig, ax = plt.subplots(figsize=(7.5, 4.7))
    dom_pts_14 = []
    for c in ["C1", "C2", "C3", "C4"]:
        osc = [m for m in c1_c6[c].ss.modes if m.omega_rad_s > 0.1]
        m_crit = min(osc, key=lambda m: m.damping_ratio)
        dom_pts_14.append((m_crit.sigma, m_crit.omega_rad_s, c))
    ax.plot([p[0] for p in dom_pts_14], [p[1] for p in dom_pts_14], "o-", color="#dc2626", label="Computed C1->C4")
    dom_46 = []
    for c in ["C4", "C5", "C6"]:
        osc = [m for m in c1_c6[c].ss.modes if m.omega_rad_s > 0.1]
        m_crit = min(osc, key=lambda m: m.damping_ratio)
        dom_46.append((m_crit.sigma, m_crit.omega_rad_s, c))
    ax.plot([p[0] for p in dom_46], [p[1] for p in dom_46], "^-", color="#059669", label="Computed C4->C6 mitigation")
    for sg, om, c in dom_pts_14 + dom_46[1:]:
        ax.annotate(c, (sg, om), xytext=(4, 4), textcoords="offset points", fontsize=8.5)
    ax.axvline(0.0, ls="--", color="black", lw=1.0)
    ax.set_xlabel("Real part, sigma (1/s)")
    ax.set_ylabel("Imaginary part, omega (rad/s)")
    ax.set_title("Fig. 5: Computed Critical Eigenvalue Migration (Paper Fig. 5 was schematic)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    p5 = FIGURES_DIR / "fig5_eigenvalues.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    saved.append(p5)

    # Figure 6: Computed time-domain V_p(t) and f(t) responses for C4-C6
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.6), sharex=True)
    colors_46 = {"C4": "#dc2626", "C5": "#7c3aed", "C6": "#0d9488"}
    labels_46 = {"C4": "C4: GFL ultra-weak", "C5": "C5: SynCon", "C6": "C6: SynCon + GFM"}
    for c in ["C4", "C5", "C6"]:
        td = c1_c6[c].time_domain
        if td is not None:
            ax1.plot(td.t_s, td.v_pu, color=colors_46[c], label=labels_46[c], lw=1.6)
            ax2.plot(td.t_s, td.freq_hz, color=colors_46[c], label=labels_46[c], lw=1.6)
    ax1.set_ylabel("POI Voltage |V_p| (pu)")
    ax1.set_title("Fig. 6: Computed Nonlinear Time-Domain Responses (Paper Fig. 6 was illustrative)")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(alpha=0.25)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Frequency (Hz)")
    ax2.grid(alpha=0.25)
    p6 = FIGURES_DIR / "fig6_time_domain.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    saved.append(p6)

    # Figure 7: Computed Bode plot of minor-loop gain L_p(jw)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.6), sharex=True)
    for c in ["C4", "C5", "C6"]:
        imp = c1_c6[c].impedance
        ax1.semilogx(imp.freqs_hz, imp.bode_mag_db, color=colors_46[c], label=labels_46[c], lw=1.6)
        ax2.semilogx(imp.freqs_hz, imp.bode_phase_deg, color=colors_46[c], label=labels_46[c], lw=1.6)
    ax1.axhline(0.0, ls="--", color="gray", lw=1.0)
    ax2.axhline(-180.0, ls="--", color="gray", lw=1.0)
    ax1.set_ylabel("|L_p(jw)| (dB)")
    ax1.set_title("Fig. 7: Computed Minor-Loop Gain Bode (Paper Fig. 7 was illustrative)")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(which="both", alpha=0.25)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Phase (deg)")
    ax2.grid(which="both", alpha=0.25)
    p7 = FIGURES_DIR / "fig7_bode_lp.png"
    fig.tight_layout()
    fig.savefig(p7, dpi=160)
    plt.close(fig)
    saved.append(p7)

    # Figure 8: Computed Nyquist plot of L_p(jw)
    fig, ax = plt.subplots(figsize=(6.8, 5.1))
    for c in ["C4", "C5", "C6"]:
        imp = c1_c6[c].impedance
        ax.plot(imp.nyquist_real, imp.nyquist_imag, color=colors_46[c], label=labels_46[c], lw=1.7)
    ax.plot([-1.0], [0.0], "rx", ms=9, mew=2.0, label="Critical point (-1, j0)")
    ax.axhline(0.0, color="gray", lw=0.75)
    ax.axvline(0.0, color="gray", lw=0.75)
    ax.set_xlabel("Real{L_p(jw)}")
    ax.set_ylabel("Imag{L_p(jw)}")
    ax.set_title("Fig. 8: Computed Nyquist Locus of L_p(jw) (Paper Fig. 8 was illustrative)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)
    p8 = FIGURES_DIR / "fig8_nyquist_lp.png"
    fig.tight_layout()
    fig.savefig(p8, dpi=160)
    plt.close(fig)
    saved.append(p8)

    # Figure 9: Effective SCR vs ASC-DGSI (Table 9)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    t9_20 = [r for r in t9_rows if r["mode"] == "GFL" and r["pll_hz"] == 20.0]
    t9_12 = [r for r in t9_rows if r["mode"] == "GFL" and r["pll_hz"] == 12.0]
    t9_gfm = [r for r in t9_rows if r["mode"] == "GFM"]
    ax.plot([r["scr_eff"] for r in t9_20], [r["asc_dgsi"] for r in t9_20], "o-", color="#2563eb", label="20 Hz PLL; 0-300 Mvar")
    if t9_12:
        ax.plot([r["scr_eff"] for r in t9_12], [r["asc_dgsi"] for r in t9_12], "^", ms=9, color="#0d9488", label="12 Hz PLL; 300 Mvar")
    if t9_gfm:
        ax.plot([r["scr_eff"] for r in t9_gfm], [r["asc_dgsi"] for r in t9_gfm], "s", ms=8, color="#7c3aed", label="GFM; 300 Mvar")
    ax.set_xlabel("Effective SCR")
    ax.set_ylabel("Computed ASC-DGSI")
    ax.set_title("Fig. 9: SynCon Sizing and PLL/GFM Mitigation Impact")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    p9 = FIGURES_DIR / "fig9_scr_vs_dgsi.png"
    fig.tight_layout()
    fig.savefig(p9, dpi=160)
    plt.close(fig)
    saved.append(p9)

    # Figure 10: Layer-wise bars for C4-C6
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    xl = np.arange(len(_LAYER_NAMES))
    wb = 0.25
    for idx_c, c in enumerate(["C4", "C5", "C6"]):
        vals = [c1_c6[c].layers.as_dict()[ln] for ln in _LAYER_NAMES]
        ax.bar(xl + (idx_c - 1) * wb, vals, width=wb, color=colors_46[c], label=labels_46[c])
    ax.set_xticks(xl)
    ax.set_xticklabels(_LAYER_NAMES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Normalized Layer Score")
    ax.set_title("Fig. 10: Computed Eight-Layer Diagnostic Profile (C4-C6)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    p10 = FIGURES_DIR / "fig10_layers_c4_c6.png"
    fig.tight_layout()
    fig.savefig(p10, dpi=160)
    plt.close(fig)
    saved.append(p10)

    # Figure 11: Minimum damping ratio vs IRES penetration
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    z_gfl = [c1_c6[f"C{i}"].raw_inputs.zeta_min for i in range(1, 5)]
    ax.plot(pens, z_gfl, "o-", color="#b91c1c", lw=2.0, label="C1-C4: GFL")
    ax.plot([90, 90, 90], [z_gfl[-1], c1_c6["C5"].raw_inputs.zeta_min, c1_c6["C6"].raw_inputs.zeta_min], "s--", color="#059669", label="C4-C6: Mitigation")
    for lbl, yz in [("C4", z_gfl[-1]), ("C5", c1_c6["C5"].raw_inputs.zeta_min), ("C6", c1_c6["C6"].raw_inputs.zeta_min)]:
        ax.annotate(lbl, (90.7, yz), fontsize=9)
    ax.set_xlabel("IRES Penetration (%)")
    ax.set_ylabel("Computed Minimum Damping Ratio zeta_min")
    ax.set_title("Fig. 11: Damping Ratio vs IRES Penetration & Mitigation")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    p11 = FIGURES_DIR / "fig11_damping_vs_penetration.png"
    fig.tight_layout()
    fig.savefig(p11, dpi=160)
    plt.close(fig)
    saved.append(p11)

    # Figure 12: Classification accuracy bars
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    sorted_res = sorted(eval_out["results"], key=lambda r: r.accuracy_pct)
    names = [r.method for r in sorted_res]
    accs = [r.accuracy_pct for r in sorted_res]
    bar_colors = ["#0d9488" if n == "Proposed ASC-DGSI" else "#60a5fa" for n in names]
    bars = ax.barh(names, accs, color=bar_colors)
    for b, v in zip(bars, accs, strict=True):
        ax.text(v + 0.6, b.get_y() + b.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Computed Classification Accuracy (%)")
    ax.set_title("Fig. 12: Method Classification Accuracy Comparison (30 Batches)")
    ax.grid(axis="x", alpha=0.25)
    p12 = FIGURES_DIR / "fig12_accuracy_comparison.png"
    fig.tight_layout()
    fig.savefig(p12, dpi=160)
    plt.close(fig)
    saved.append(p12)

    return saved


def main() -> None:
    paths = generate_all_figures()
    print(f"Generated {len(paths)} figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
