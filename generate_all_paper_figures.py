# -*- coding: utf-8 -*-

import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ==============================================================================
# ==============================================================================
ROOT = Path(r".")
TABLE_D_TXT = ROOT / "jetson_deploy_pkg" / "jetson_table_D_summary.txt"
OUT_DIR = ROOT / "result" / "paper_figures_final"

# ==============================================================================
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.6,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "navy":   "#1F4E79",
    "blue":   "#4A7EBB",
    "sky":    "#DCE8F5",
    "teal":   "#2A9D8F",
    "mint":   "#E3F4F1",
    "amber":  "#D98A1C",
    "sand":   "#FDF3E3",
    "coral":  "#C84B31",
    "rose":   "#FBEAE7",
    "purple": "#6C5B7B",
    "gray":   "#7F8C8D",
    "lgray":  "#F2F4F6",
    "dark":   "#222222",
}


def clean_ax(ax, grid_axis="both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, alpha=0.30, color="#888888")
    ax.set_axisbelow(True)


def save_fig(fig, stem: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_p = OUT_DIR / f"{stem}.png"
    pdf_p = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[Saved] {png_p.name} & {pdf_p.name}")


# ==============================================================================
# ==============================================================================
def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(13.6, 5.35))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.35)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="white", ec=PAL["navy"], lw=1.25, tcol=PAL["dark"], fs=8.8):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=tcol)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=fs - 1.2, color="#444444")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=tcol)

    def arrow(x1, y1, x2, y2, col="#333333", lw=1.25, ls="-", rad=0.0):
        a = FancyArrowPatch((x1, y1), (x2, y2),
                            connectionstyle=f"arc3,rad={rad}",
                            arrowstyle="-|>,head_length=5.5,head_width=3.2",
                            color=col, linewidth=lw, linestyle=ls)
        ax.add_patch(a)

    e1 = FancyBboxPatch((1.70, 0.55), 4.65, 3.85, boxstyle="round,pad=0.04,rounding_size=0.14",
                        facecolor="#F7FAFD", edgecolor=PAL["navy"], linewidth=1.4, linestyle="--")
    ax.add_patch(e1)
    ax.text(4.025, 4.15, "Static TRT Engine 1: Stage-1 Gate (0.41 MB, 95.07K Params)",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=PAL["navy"])

    e2 = FancyBboxPatch((8.90, 0.55), 4.55, 3.85, boxstyle="round,pad=0.04,rounding_size=0.14",
                        facecolor="#FDF9F6", edgecolor=PAL["coral"], linewidth=1.4, linestyle="--")
    ax.add_patch(e2)
    ax.text(11.175, 4.15, "Static TRT Engine 2: Stage-2 Refine (9.73–9.75 MB)",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=PAL["coral"])

    box(0.15, 1.85, 1.25, 1.10, "Input Image", r"$640\times 256$ or" + "\n" + r"$288\times 416$",
        fc=PAL["lgray"], ec="#555555")
    arrow(1.40, 2.40, 1.92, 2.40)

    box(1.92, 1.85, 1.55, 1.10, "Backbone L0–L4", "Stride 8×, 128ch\n(74.85K, 2.99%)",
        fc=PAL["sky"], ec=PAL["navy"])
    box(3.95, 2.72, 2.15, 1.05, "HF-EEG Gate (20.23K)", "HF Residual + GMP/GAP\nMask Aux + Asym Loss",
        fc=PAL["mint"], ec=PAL["teal"])
    box(3.95, 0.80, 2.15, 1.05, "GGFE Adapter", r"$F_4 + \gamma\cdot\phi(F_4 \odot M)$" + "\nShared Feature Refine",
        fc=PAL["sand"], ec=PAL["amber"])

    arrow(3.47, 2.60, 3.95, 3.245, col=PAL["teal"])
    arrow(3.47, 2.20, 3.95, 1.325, col=PAL["amber"])
    arrow(5.025, 2.72, 5.025, 1.85, col=PAL["teal"], ls="--")
    ax.text(5.48, 2.285, r"$M_{\mathrm{gate}}$", ha="center", va="center",
            fontsize=8.6, color=PAL["teal"], fontweight="bold")

    box(6.85, 2.77, 1.55, 0.95, "NP Gate Test", r"$p_{\mathrm{gate}} < \tau^*$ ?",
        fc="#FFF8DC", ec=PAL["amber"], lw=1.35)
    arrow(6.10, 3.245, 6.85, 3.245, col=PAL["teal"], lw=1.35)
    ax.text(6.60, 3.47, "4 B", fontsize=7.6, color="#444444", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none"))

    box(6.85, 4.38, 1.55, 0.74, "Early Exit (OK)", "76.4%–88.8%",
        fc=PAL["mint"], ec=PAL["teal"], lw=1.35, fs=8.3)
    arrow(7.625, 3.72, 7.625, 4.38, col=PAL["teal"], lw=1.4)
    ax.text(7.90, 4.05, "Yes", fontsize=8.0, color=PAL["teal"], fontweight="bold", ha="center", va="center")

    box(6.80, 0.80, 1.65, 1.05, "GPU Zero-Copy", r"$f_{4,\mathrm{enh}}$ GPU ptr" + "\n640 / 468 KB FP16",
        fc="#EEF3F9", ec=PAL["navy"], lw=1.35, fs=8.4)
    arrow(6.10, 1.325, 6.80, 1.325, col=PAL["navy"], lw=1.45)

    arrow(7.625, 2.77, 7.625, 1.85, col=PAL["coral"], lw=1.35, ls="--")
    ax.text(7.625, 2.31, "No\n(Trigger Engine 2)", fontsize=7.5, color=PAL["coral"],
            fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))

    arrow(8.45, 1.325, 9.12, 1.325, col=PAL["coral"], lw=1.5)
    box(9.12, 0.80, 1.80, 1.05, "Backbone L5–L10", "C3k2 + SPPF\n+ C2PSA",
        fc=PAL["rose"], ec=PAL["coral"])
    box(9.12, 2.72, 1.80, 1.05, "ASC Neck", "H/V Strip Context\nMulti-Scale FPN",
        fc=PAL["rose"], ec=PAL["coral"])
    box(11.30, 2.72, 1.93, 1.05, "YOLO26 NMS-Free Head", "One-to-One Assign\nNWD + IoU Box Loss",
        fc=PAL["rose"], ec=PAL["coral"], fs=8.3)
    box(11.30, 0.80, 1.93, 1.05, "Defect Detections", "Boxes + Classes\nSplit Diff = 0.00",
        fc=PAL["lgray"], ec=PAL["dark"])

    arrow(10.02, 1.85, 10.02, 2.72, col=PAL["coral"], lw=1.35)
    arrow(10.92, 3.245, 11.30, 3.245, col=PAL["coral"], lw=1.35)
    arrow(12.265, 2.72, 12.265, 1.85, col=PAL["dark"], lw=1.35)

    ax.text(6.80, 0.18,
            r"Same CUDA Stream Execution: Zero Host–Device Copy for $f_{4,\mathrm{enh}}$  |  "
            r"Worst-Case Overhead $\leq 0.22\ \mathrm{ms}$ vs. Single-Engine Static Model",
            ha="center", va="center", fontsize=8.4, style="italic", color="#444444")

    save_fig(fig, "Fig1_DualZC_Architecture")


# ==============================================================================
# ==============================================================================
def make_fig2_gate_and_cutlayer():
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    plt.subplots_adjust(wspace=0.28, hspace=0.38)

    variants = ["G0\nGAP", "G1\nHF", "G2\n+Mask\n(L=1)", "G3a\n+Mask\n(L=3)", "G3b\n+Mask\n(L=5)", "G3c\n+Mask\n(L=10)"]
    ks_auc  = [0.6686, 0.9537, 0.9687, 0.9692, 0.9611, 0.9674]
    ks_ok   = [25.84,  92.62,  93.40,  91.50,  88.81,  92.73]
    ks_dfnr = [10.91,  0.00,   1.82,   0.00,   0.00,   0.91]

    sv_auc  = [0.9510, 0.9785, 0.9794, 0.9794, 0.9797, 0.9760]
    sv_ok   = [57.80,  74.78,  73.53,  75.00,  76.41,  75.61]
    sv_dfnr = [0.68,   0.34,   0.04,   0.04,   0.04,   0.23]

    x = np.arange(len(variants))
    w = 0.36

    # (a) KSDD2 Table B
    ax = axes[0, 0]
    ax_t = ax.twinx()
    b1 = ax.bar(x - w / 2, ks_ok, width=w, color=PAL["blue"], alpha=0.88, label="OK Exit Rate (%)")
    b2 = ax.bar(x + w / 2, [a * 100 for a in ks_auc], width=w, color=PAL["teal"], alpha=0.85, label="Test AUROC (×100)")
    l1 = ax_t.plot(x, ks_dfnr, color=PAL["coral"], marker="D", markersize=5.5, linewidth=1.9, label=r"$\Delta$FNR (%)")
    for xi, v in zip(x, ks_dfnr):
        ax_t.text(xi, v + 0.45, f"+{v:.2f}%", ha="center", va="bottom", fontsize=7.5, color=PAL["coral"], fontweight="bold")
    ax.axvspan(3.55, 4.45, color=PAL["sand"], alpha=0.55, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=8.0)
    ax.set_ylim(0, 112)
    ax_t.set_ylim(-0.5, 13.0)
    ax.set_ylabel("OK Exit / Test AUROC (%)")
    ax_t.set_ylabel(r"$\Delta$FNR @ $\alpha=1.0\%$ (%)", color=PAL["coral"])
    ax.set_title("(a) KSDD2-EE: Gate Mechanism Ablation (Table B)", fontweight="bold", pad=8)
    clean_ax(ax, "y")
    ax_t.spines["top"].set_visible(False)
    h = [b1, b2] + l1
    ax.legend(h, [i.get_label() for i in h], loc="upper center", ncol=3, frameon=True, edgecolor="#CCCCCC", fontsize=7.5)

    # (b) Severstal Table B
    ax = axes[0, 1]
    ax_t = ax.twinx()
    b1 = ax.bar(x - w / 2, sv_ok, width=w, color=PAL["blue"], alpha=0.88, label="OK Exit Rate (%)")
    b2 = ax.bar(x + w / 2, [a * 100 for a in sv_auc], width=w, color=PAL["teal"], alpha=0.85, label="Test AUROC (×100)")
    l1 = ax_t.plot(x, sv_dfnr, color=PAL["coral"], marker="D", markersize=5.5, linewidth=1.9, label=r"$\Delta$FNR (%)")
    for xi, v in zip(x, sv_dfnr):
        ax_t.text(xi, v + 0.04, f"+{v:.2f}%", ha="center", va="bottom", fontsize=7.5, color=PAL["coral"], fontweight="bold")
    ax.axvspan(3.55, 4.45, color=PAL["sand"], alpha=0.55, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=8.0)
    ax.set_ylim(40, 112)
    ax_t.set_ylim(-0.05, 0.90)
    ax.set_ylabel("OK Exit / Test AUROC (%)")
    ax_t.set_ylabel(r"$\Delta$FNR @ $\alpha=1.0\%$ (%)", color=PAL["coral"])
    ax.set_title("(b) Severstal-EE: Gate Mechanism Ablation (Table B)", fontweight="bold", pad=8)
    clean_ax(ax, "y")
    ax_t.spines["top"].set_visible(False)
    h = [b1, b2] + l1
    ax.legend(h, [i.get_label() for i in h], loc="upper center", ncol=3, frameon=True, edgecolor="#CCCCCC", fontsize=7.5)

    cuts = ["Cut L2\n(4x, 1 Tensor)", "Cut L4 (Ours)\n(8x, 1 Tensor)", "Cut L6\n(16x, 2 Tensors)"]
    xc = np.arange(3)
    wc = 0.25

    ax = axes[1, 0]
    ax_t = ax.twinx()
    ks_cut_ok   = [69.13, 88.81, 94.97]
    sv_cut_ok   = [67.27, 76.41, 77.53]
    ks_cut_dfnr = [0.91,  0.00,  1.82]
    sv_cut_dfnr = [0.19,  0.04,  0.04]

    b1 = ax.bar(xc - wc / 2 - 0.02, ks_cut_ok, width=wc, color=PAL["navy"], alpha=0.90, label="KSDD2 OK Exit (%)")
    b2 = ax.bar(xc + wc / 2 + 0.02, sv_cut_ok, width=wc, color=PAL["teal"], alpha=0.88, label="Severstal OK Exit (%)")
    l1 = ax_t.plot(xc, ks_cut_dfnr, color=PAL["coral"], marker="o", linewidth=1.8, label=r"KSDD2 $\Delta$FNR (%)")
    l2 = ax_t.plot(xc, sv_cut_dfnr, color=PAL["amber"], marker="s", linestyle="--", linewidth=1.8, label=r"Severstal $\Delta$FNR (%)")
    for xi, k, s in zip(xc, ks_cut_ok, sv_cut_ok):
        ax.text(xi - wc / 2 - 0.02, k + 1.2, f"{k:.1f}%", ha="center", fontsize=7.8, color=PAL["navy"], fontweight="bold")
        ax.text(xi + wc / 2 + 0.02, s + 1.2, f"{s:.1f}%", ha="center", fontsize=7.8, color=PAL["teal"], fontweight="bold")
    ax.axvspan(0.62, 1.38, color=PAL["sand"], alpha=0.55, zorder=0)
    ax.set_xticks(xc)
    ax.set_xticklabels(cuts, fontsize=8.4)
    ax.set_ylim(50, 108)
    ax_t.set_ylim(-0.15, 2.4)
    ax.set_ylabel("OK Early-Exit Rate (%)")
    ax_t.set_ylabel(r"$\Delta$FNR @ $\alpha=1.0\%$ (%)")
    ax.set_title("(c) Cut-Layer Accuracy & Exit Trade-off (Table C)", fontweight="bold", pad=8)
    clean_ax(ax, "y")
    ax_t.spines["top"].set_visible(False)
    h = [b1, b2] + l1 + l2
    ax.legend(h, [i.get_label() for i in h], loc="upper left", ncol=2, frameon=True, edgecolor="#CCCCCC", fontsize=7.3)

    ax = axes[1, 1]
    ax_t = ax.twinx()
    s1_params = [28.93, 95.07, 329.83]
    ks_kb     = [1280.0, 640.0, 800.0]
    sv_kb     = [936.0,  468.0, 585.0]

    b1 = ax.bar(xc - wc, ks_kb, width=wc, color=PAL["blue"], alpha=0.88, label="Shared Tensor FP16 (KSDD2, KB)")
    b2 = ax.bar(xc,      sv_kb, width=wc, color=PAL["teal"], alpha=0.85, label="Shared Tensor FP16 (Severstal, KB)")
    l1 = ax_t.plot(xc + wc * 0.4, s1_params, color=PAL["coral"], marker="D", markersize=6.0, linewidth=2.0, label="Stage1+Gate Params (K)")
    for xi, kk, sk, pk in zip(xc, ks_kb, sv_kb, s1_params):
        ax.text(xi - wc, kk + 22, f"{kk:.0f}", ha="center", fontsize=7.6, color=PAL["navy"])
        ax.text(xi,      sk + 22, f"{sk:.0f}", ha="center", fontsize=7.6, color=PAL["teal"])
        ax_t.text(xi + wc * 0.4, pk + 14, f"{pk:.1f}K", ha="center", fontsize=7.8, color=PAL["coral"], fontweight="bold")
    ax.axvspan(0.55, 1.45, color=PAL["sand"], alpha=0.55, zorder=0)
    ax.set_xticks(xc)
    ax.set_xticklabels(cuts, fontsize=8.4)
    ax.set_ylim(0, 1520)
    ax_t.set_ylim(0, 390)
    ax.set_ylabel("Shared Tensor Size (KB, FP16)")
    ax_t.set_ylabel("Stage 1 + Gate Parameters (K)", color=PAL["coral"])
    ax.set_title("(d) Cut-Layer Hardware Interface Cost (Table C)", fontweight="bold", pad=8)
    clean_ax(ax, "y")
    ax_t.spines["top"].set_visible(False)
    h = [b1, b2] + l1
    ax.legend(h, [i.get_label() for i in h], loc="upper left", frameon=True, edgecolor="#CCCCCC", fontsize=7.4)

    save_fig(fig, "Fig2_Gate_and_CutLayer_Ablation")


# ==============================================================================
# ==============================================================================
def make_fig3_alpha_and_yield():
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    plt.subplots_adjust(wspace=0.30)

    alphas  = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    ok_exit = [44.90, 62.21, 76.08, 81.57, 84.98, 87.89]
    all_ext = [33.03, 45.83, 56.27, 60.51, 63.28, 65.82]
    dfnr    = [0.00, 0.00, 0.04, 0.26, 0.75, 1.43]
    dfpr    = [0.00, -0.04, -0.09, -0.16, -0.24, -0.39]

    ax0_t = ax0.twinx()
    l1 = ax0.plot(alphas, ok_exit, color=PAL["navy"], marker="o", linewidth=2.0, label="OK Early-Exit Rate (%)")
    l2 = ax0.plot(alphas, all_ext, color=PAL["blue"], marker="^", linestyle="--", linewidth=1.7, label="Overall Exit Rate (%)")
    l3 = ax0_t.plot(alphas, dfnr, color=PAL["coral"], marker="s", linewidth=2.0, label=r"$\Delta$FNR (%)")
    l4 = ax0_t.plot(alphas, dfpr, color=PAL["teal"], marker="v", linestyle=":", linewidth=1.8, label=r"$\Delta$FPR (%)")

    ax0.axvline(1.0, color=PAL["amber"], linestyle="-.", linewidth=1.3)
    ax0.annotate(r"Selected $\alpha=1.0\%$" + "\nOK Exit=76.08%, " + r"$\Delta$FNR=+0.04%",
                 xy=(1.0, 76.08), xytext=(1.7, 68.0),
                 fontsize=7.9, fontweight="bold", color=PAL["navy"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#F4F8FB", ec=PAL["navy"], lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=0.9))

    ax0.set_xlabel(r"Neyman-Pearson Calibration Tolerance $\alpha$ (%)")
    ax0.set_ylabel("Early-Exit Rate (%)", color=PAL["navy"])
    ax0_t.set_ylabel(r"Metric Shift $\Delta$FNR / $\Delta$FPR (%)", color=PAL["coral"])
    ax0.set_ylim(25, 96)
    ax0_t.set_ylim(-0.6, 1.8)
    ax0.set_title(r"(a) Severstal-EE: $\alpha$-Threshold Operating Curve", fontweight="bold", pad=8)
    clean_ax(ax0)
    ax0_t.spines["top"].set_visible(False)
    h = l1 + l2 + l3 + l4
    ax0.legend(h, [i.get_label() for i in h], loc="lower right", frameon=True, edgecolor="#CCCCCC", fontsize=7.5)

    rhos = np.array([50, 80, 90, 95, 98, 99])
    ks_sweep = np.array([50.34, 75.64, 84.07, 88.29, 90.82, 91.66])
    sv_sweep = np.array([38.68, 61.12, 68.60, 72.34, 74.59, 75.33])

    ax1.axvspan(90, 100, color=PAL["teal"], alpha=0.10, label="Typical High-Yield Line (90%-99%)")
    ax1.plot(rhos, ks_sweep, color=PAL["navy"], marker="o", linewidth=2.1, label=r"KSDD2-EE ($\alpha=1.0\%$)")
    ax1.plot(rhos, sv_sweep, color=PAL["coral"], marker="s", linewidth=2.1, label=r"Severstal-EE ($\alpha=1.0\%$)")

    for r, kv, sv in [(50, 50.34, 38.68), (95, 88.29, 72.34), (99, 91.66, 75.33)]:
        ax1.text(r, kv + 1.8, f"{kv:.1f}%", ha="center", fontsize=8.0, color=PAL["navy"], fontweight="bold")
        ax1.text(r, sv - 4.4, f"{sv:.1f}%", ha="center", fontsize=8.0, color=PAL["coral"], fontweight="bold")

    ax1.set_xlim(46, 102)
    ax1.set_ylim(28, 100)
    ax1.set_xlabel(r"Production-Line Yield $\rho$ (%)")
    ax1.set_ylabel("Expected Overall Early-Exit Rate (%)")
    ax1.set_title("(b) Expected Early-Exit Rate Across Line Yields", fontweight="bold", pad=8)
    clean_ax(ax1)
    ax1.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC", fontsize=7.8)

    save_fig(fig, "Fig3_Alpha_and_Yield_Sweep")


# ==============================================================================
# ==============================================================================
def make_fig4_ablation_tableA():
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    plt.subplots_adjust(wspace=0.28)

    models = ["M0\nStatic", "M1\n+HF-EEG", "M2\n+GGFE", "M3\n+ASC", "M4\n+NWD"]
    x = np.arange(len(models))
    w = 0.25

    ks_map50 = [69.67, 69.67, 70.07, 74.91, 76.24]
    ks_rec   = [57.98, 57.98, 66.39, 67.35, 70.59]
    ks_acc   = [96.22, 97.01, 97.81, 97.51, 97.71]

    ax0_t = ax0.twinx()
    b1 = ax0.bar(x - w / 2 - 0.02, ks_map50, width=w, color=PAL["navy"], alpha=0.90, label="mAP@0.5 (%)")
    b2 = ax0.bar(x + w / 2 + 0.02, ks_rec,   width=w, color=PAL["teal"], alpha=0.85, label="Box Recall (%)")
    l1 = ax0_t.plot(x, ks_acc, color=PAL["coral"], marker="o", linewidth=2.0, label="Image-Level Acc (%)")
    for xi, m, r in zip(x, ks_map50, ks_rec):
        ax0.text(xi - w / 2 - 0.02, m + 0.7, f"{m:.1f}", ha="center", fontsize=7.5, color=PAL["navy"], fontweight="bold")
        ax0.text(xi + w / 2 + 0.02, r + 0.7, f"{r:.1f}", ha="center", fontsize=7.5, color=PAL["teal"])
    ax0.set_xticks(x)
    ax0.set_xticklabels(models, fontsize=8.4)
    ax0.set_ylim(50, 84)
    ax0_t.set_ylim(94.5, 99.0)
    ax0.set_ylabel("mAP@0.5 & Box Recall (%)")
    ax0_t.set_ylabel("Image-Level Accuracy (%)", color=PAL["coral"])
    ax0.set_title("(a) KSDD2-EE: Progressive Component Ablation (Table A)", fontweight="bold", pad=8)
    clean_ax(ax0, "y")
    ax0_t.spines["top"].set_visible(False)
    h = [b1, b2] + l1
    ax0.legend(h, [i.get_label() for i in h], loc="upper left", frameon=True, edgecolor="#CCCCCC", fontsize=7.6)

    sv_cats = ["Overall\nmAP@0.5", "Defect 1\n(Pitted)", "Defect 2\n(Micro)", "Defect 3\n(Scratch)", "Defect 4\n(Patch)"]
    xc = np.arange(len(sv_cats))
    m0_ap = [59.05, 60.19, 48.72, 66.32, 60.96]
    m3_ap = [59.44, 60.44, 50.34, 65.99, 60.98]
    m4_ap = [59.54, 60.12, 51.20, 66.28, 60.55]

    b1 = ax1.bar(xc - w, m0_ap, width=w, color=PAL["gray"],  alpha=0.85, label="M0 Static (FNR=10.02%)")
    b2 = ax1.bar(xc,     m3_ap, width=w, color=PAL["blue"],  alpha=0.88, label="M3 +ASC (FNR=8.56%)")
    b3 = ax1.bar(xc + w, m4_ap, width=w, color=PAL["coral"], alpha=0.92, label="M4 +NWD Ours (FNR=8.48%)")
    for xi, v0, v4 in zip(xc, m0_ap, m4_ap):
        ax1.text(xi - w, v0 + 0.4, f"{v0:.1f}", ha="center", fontsize=7.2, color="#555555")
        ax1.text(xi + w, v4 + 0.4, f"{v4:.1f}", ha="center", fontsize=7.4, color=PAL["coral"], fontweight="bold")
    ax1.annotate("+2.48% AP", xy=(2 + w, 51.20), xytext=(2.15, 55.8),
                 fontsize=8.0, fontweight="bold", color=PAL["coral"],
                 arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=1.0))

    ax1.set_xticks(xc)
    ax1.set_xticklabels(sv_cats, fontsize=8.3)
    ax1.set_ylim(42, 72)
    ax1.set_ylabel("Official End-to-End AP@0.5 (%)")
    ax1.set_title("(b) Severstal-EE: Per-Class Official E2E AP@0.5 (Table A)", fontweight="bold", pad=8)
    clean_ax(ax1, "y")
    ax1.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC", fontsize=7.6)

    save_fig(fig, "Fig4_Component_Ablation_TableA")


# ==============================================================================
# ==============================================================================
def make_fig5_sota_pareto():
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    plt.subplots_adjust(wspace=0.25)

    ks_sota = [
        ("YOLOv8n",          3.23, 73.96, 3.011, PAL["blue"],   "o", (0.15, -1.6)),
        ("YOLOv10n",         3.30, 58.22, 2.707, PAL["gray"],   "v", (0.18, 0.3)),
        ("YOLO11n",          2.53, 72.19, 2.590, PAL["teal"],   "s", (0.15, -1.5)),
        ("YOLO26s",          8.92, 60.94, 9.949, PAL["purple"], "^", (-1.55, 1.5)),
        ("YOLO26n (M0)",     2.27, 69.67, 2.504, PAL["navy"],   "D", (0.16, -0.5)),
        ("Cascade (MNv3)",   0.67, 69.77, 4.023, PAL["amber"],  "P", (0.18, -1.7)),
        ("Ours (M4)",        0.94, 75.86, 2.624, PAL["coral"],  "*", (0.20, -0.4)),
    ]

    sv_sota = [
        ("YOLOv8n",          2.37, 59.70, 3.012, PAL["blue"],   "o", (0.12, -0.45)),
        ("YOLOv10n",         2.41, 57.56, 2.709, PAL["gray"],   "v", (0.12, -0.15)),
        ("YOLO11n",          1.85, 60.33, 2.591, PAL["teal"],   "s", (0.12, 0.15)),
        ("YOLO26s",          6.52, 58.23, 9.951, PAL["purple"], "^", (-1.15, 0.45)),
        ("YOLO26n (M0)",     1.66, 59.05, 2.505, PAL["navy"],   "D", (0.14, -0.45)),
        ("Cascade (MNv3)",   0.67, 59.10, 4.024, PAL["amber"],  "P", (0.12, -0.50)),
        ("Ours (M4)",        0.84, 59.54, 2.625, PAL["coral"],  "*", (0.14, 0.25)),
    ]

    for ax, rows, title, xlim, ylim in [
        (ax0, ks_sota, "(a) KSDD2-EE: Compute-Accuracy Pareto (95% Yield)", (0.1, 9.8), (55.5, 79.0)),
        (ax1, sv_sota, "(b) Severstal-EE: Compute-Accuracy Pareto (95% Yield)", (0.1, 7.2), (56.8, 61.2)),
    ]:
        for name, flp, mp, prm, col, mk, (dx, dy) in rows:
            sz = 260 if mk == "*" else (prm * 24 + 45)
            ax.scatter(flp, mp, s=sz, c=col, marker=mk, edgecolors="#222222", linewidths=0.8, zorder=4)
            fw = "bold" if name == "Ours (M4)" else "normal"
            ax.text(flp + dx, mp + dy, f"{name}\n({flp:.2f}G, {mp:.2f}%)",
                    fontsize=7.6, fontweight=fw, color=col if fw == "bold" else "#333333")
        m0 = [r for r in rows if "M0" in r[0]][0]
        ou = [r for r in rows if "Ours" in r[0]][0]
        ax.annotate("", xy=(ou[1], ou[2]), xytext=(m0[1], m0[2]),
                    arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=1.5, ls="--"))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Expected Compute @ 95% Yield (GFLOPs)")
        ax.set_ylabel("End-to-End mAP@0.5 (%)")
        ax.set_title(title, fontweight="bold", pad=8)
        clean_ax(ax)

    save_fig(fig, "Fig5_SOTA_Pareto_Frontier")


# ==============================================================================
# ==============================================================================
def parse_table_d_summary(txt_path: Path):
    text = txt_path.read_text(encoding="utf-8")
    data = {
        "ksdd2_ee":     {"d1": {}, "d2_ours": [], "d2_ref": {}, "d3": {}},
        "severstal_ee": {"d1": {}, "d2_ours": [], "d2_ref": {}, "d3": {}},
    }
    cur_ds, cur_tb = None, None
    for raw in text.splitlines():
        line = raw.strip()
        if "[PAPER TABLE D-1]" in line:
            cur_tb, cur_ds = "d1", ("ksdd2_ee" if "ksdd2_ee" in line else "severstal_ee")
            continue
        elif "[PAPER TABLE D-2]" in line:
            cur_tb, cur_ds = "d2", ("ksdd2_ee" if "ksdd2_ee" in line else "severstal_ee")
            continue
        elif "[PAPER TABLE D-3]" in line:
            cur_tb, cur_ds = "d3", ("ksdd2_ee" if "ksdd2_ee" in line else "severstal_ee")
            continue
        if not cur_ds or not cur_tb or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if parts[0] in ("Method", "Operating Point", "Cams"):
            continue
        if cur_tb == "d1":
            data[cur_ds]["d1"][(parts[0], parts[1])] = {
                "s1": float(parts[2]), "s2": float(parts[3]), "worst": float(parts[4]),
                "exp_95": float(parts[6]), "fps_95": float(parts[9]),
            }
        elif cur_tb == "d2":
            rec = {
                "fps": float(parts[3]), "vdd": float(parts[4].rstrip("W")),
                "fps_w": float(parts[6]), "tj": float(parts[9].rstrip("C")),
            }
            if parts[0].startswith("Ours("):
                rec["rho"] = int(re.search(r"rho=\s*(\d+)%", parts[0]).group(1))
                data[cur_ds]["d2_ours"].append(rec)
            elif parts[0].startswith("M0_Static"):
                data[cur_ds]["d2_ref"]["M0"] = rec
            elif parts[0].startswith("Cascade"):
                data[cur_ds]["d2_ref"]["Cascade"] = rec
        elif cur_tb == "d3":
            data[cur_ds]["d3"].setdefault(int(parts[0]), {})[parts[2]] = {
                "drop": float(parts[5].rstrip("%")), "p99_e2e": float(parts[7].rstrip("ms")),
            }
    return data


def make_fig6_jetson():
    if not TABLE_D_TXT.exists():
        raise FileNotFoundError(f"Jetson Table D summary file not found: {TABLE_D_TXT}")
    data = parse_table_d_summary(TABLE_D_TXT)

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.6))
    plt.subplots_adjust(wspace=0.29, hspace=0.36)

    ds_meta = [
        ("ksdd2_ee",     "KSDD2-EE (640×256)",     ["(a)", "(b)", "(c)"]),
        ("severstal_ee", "Severstal-EE (288×416)", ["(d)", "(e)", "(f)"]),
    ]

    for row_i, (ds_key, ds_label, tags) in enumerate(ds_meta):
        d = data[ds_key]

        # Col 0: Latency Breakdown
        ax0 = axes[row_i, 0]
        methods = [
            ("M0_Static",        "FP16", "M0 Static\n(FP16)"),
            ("Cascade_MNv3+26n", "FP16", "Cascade\n(MNv3+26n)"),
            ("Ours_DualZC",      "FP16", "Ours\n(Dual-ZC)"),
        ]
        x = np.arange(len(methods))
        w = 0.34
        s1_v = [d["d1"][(m, p)]["s1"] for m, p, _ in methods]
        s2_v = [d["d1"][(m, p)]["s2"] for m, p, _ in methods]
        ex_v = [d["d1"][(m, p)]["exp_95"] for m, p, _ in methods]
        fp_v = [d["d1"][(m, p)]["fps_95"] for m, p, _ in methods]

        ax0.bar(x - w / 2, s1_v, width=w, color=PAL["blue"], alpha=0.88, label="Worst: Stage 1 / Full")
        ax0.bar(x - w / 2, s2_v, width=w, bottom=s1_v, color=PAL["amber"], alpha=0.88, label="Worst: Stage 2")
        ax0.bar(x + w / 2, ex_v, width=w, color=PAL["coral"], alpha=0.92, label="Expected @ 95% Yield")
        for xi, s1, s2, ex, fps in zip(x, s1_v, s2_v, ex_v, fp_v):
            ax0.text(xi - w / 2, s1 + s2 + 0.08, f"{s1+s2:.2f}ms", ha="center", va="bottom", fontsize=7.7, color="#333333")
            ax0.text(xi + w / 2, ex + 0.08, f"{ex:.2f}ms\n({fps:.0f} FPS)", ha="center", va="bottom",
                     fontsize=7.6, fontweight="bold", color=PAL["coral"])
        ax0.set_xticks(x)
        ax0.set_xticklabels([lbl for _, _, lbl in methods], fontsize=8.6)
        ax0.set_ylabel("Inference Latency (ms)")
        ax0.set_ylim(0, max(s1 + s2 for s1, s2 in zip(s1_v, s2_v)) * 1.25)
        ax0.set_title(f"{tags[0]} {ds_label}: Latency Breakdown", fontweight="bold", pad=8)
        clean_ax(ax0, "y")
        ax0.legend(loc="upper right", frameon=True, edgecolor="#CCCCCC", fontsize=7.4)

        # Col 1: Energy Efficiency & Thermal
        ax1 = axes[row_i, 1]
        ax1_t = ax1.twinx()
        pts = sorted(d["d2_ours"], key=lambda r: r["rho"])
        rhos = [r["rho"] for r in pts]
        fps_w = [r["fps_w"] for r in pts]
        tjs = [r["tj"] for r in pts]

        ax1.axvspan(90, 100, color=PAL["teal"], alpha=0.09)
        l1 = ax1.plot(rhos, fps_w, color=PAL["navy"], marker="o", markersize=4.6, linewidth=2.0, label="Ours (FPS/W)")
        l2 = ax1.axhline(d["d2_ref"]["M0"]["fps_w"], color=PAL["gray"], linestyle="--", linewidth=1.4,
                         label=f"M0 Static ({d['d2_ref']['M0']['fps_w']:.1f})")
        l3 = ax1.axhline(d["d2_ref"]["Cascade"]["fps_w"], color=PAL["amber"], linestyle="-.", linewidth=1.4,
                         label=f"Cascade@95% ({d['d2_ref']['Cascade']['fps_w']:.1f})")
        l4 = ax1_t.plot(rhos, tjs, color=PAL["teal"], marker="s", markersize=3.8, linestyle=":", linewidth=1.5,
                        label="Junction Temp (°C)")

        r95 = [r for r in pts if r["rho"] == 95][0]
        gain = (r95["fps_w"] / d["d2_ref"]["M0"]["fps_w"] - 1.0) * 100.0
        ax1.annotate(f"{r95['fps_w']:.1f} FPS/W\n(+{gain:.1f}% vs. M0)",
                     xy=(95, r95["fps_w"]), xytext=(42, r95["fps_w"] - 2.2),
                     fontsize=7.8, fontweight="bold", color=PAL["navy"],
                     bbox=dict(boxstyle="round,pad=0.24", fc="#F4F8FB", ec=PAL["navy"], lw=0.8),
                     arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=0.9))
        ax1.set_xlim(-2, 102)
        ax1.set_ylim(18, max(fps_w) * 1.15)
        ax1_t.set_ylim(45, 75)
        ax1.set_xlabel(r"Production-Line Yield $\rho$ (%)")
        ax1.set_ylabel("Energy Efficiency (FPS / W)", color=PAL["navy"])
        ax1_t.set_ylabel(r"Junction Temp $T_j$ (°C)", color=PAL["teal"])
        ax1.set_title(f"{tags[1]} {ds_label}: Energy & Thermal", fontweight="bold", pad=8)
        clean_ax(ax1)
        ax1_t.spines["top"].set_visible(False)
        h = l1 + [l2, l3] + l4
        ax1.legend(h, [i.get_label() for i in h], loc="lower right", frameon=True, edgecolor="#CCCCCC", fontsize=7.2)

        # Col 2: Multi-Camera Concurrency
        ax2 = axes[row_i, 2]
        cams = [2, 4, 6, 8]
        xc = np.arange(len(cams))
        wc = 0.26
        specs = [
            ("M0_Static_FP16",    "M0 Static",         PAL["gray"],  -wc),
            ("Cascade_MNv3_FP16", "Cascade (MNv3+26n)", PAL["amber"],  0.0),
            ("Ours_DualZC_FP16",  "Ours (Dual-ZC)",     PAL["coral"], +wc),
        ]
        max_p99 = 0.0
        for mk, ml, col, off in specs:
            p99s = [d["d3"][c][mk]["p99_e2e"] for c in cams]
            drops = [d["d3"][c][mk]["drop"] for c in cams]
            max_p99 = max(max_p99, max(p99s))
            bars = ax2.bar(xc + off, p99s, width=wc, color=col, alpha=0.90, label=ml)
            for rect, drp, p99 in zip(bars, drops, p99s):
                if drp > 0.0:
                    ax2.text(rect.get_x() + rect.get_width() / 2, p99 + 1.0,
                             f"{drp:.1f}%\ndrop", ha="center", va="bottom",
                             fontsize=6.7, fontweight="bold",
                             color="#900C3F" if mk != "Ours_DualZC_FP16" else PAL["coral"])
                elif rect.get_x() > 1.5 and p99 >= 3.5:
                    ax2.text(rect.get_x() + rect.get_width() / 2, p99 + 1.0,
                             f"{p99:.1f}ms\n0% drop", ha="center", va="bottom",
                             fontsize=6.7, fontweight="bold",
                             color=PAL["teal"] if mk == "Ours_DualZC_FP16" else "#555555")

        ax2.axhline(16.67, color=PAL["teal"], linestyle="--", linewidth=1.2, label="60 FPS Budget (16.67 ms)")
        ax2.set_xticks(xc)
        ax2.set_xticklabels([f"{c} Cams\n({c*60} FPS)" for c in cams], fontsize=8.3)
        ax2.set_ylabel("P99 End-to-End Latency (ms)")
        ax2.set_ylim(0, max_p99 * 1.24)
        ax2.set_title(f"{tags[2]} {ds_label}: Multi-Cam Concurrency", fontweight="bold", pad=8)
        clean_ax(ax2, "y")
        ax2.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC", fontsize=7.2)

    save_fig(fig, "Fig6_Jetson_Hardware_Benchmark")


if __name__ == "__main__":
    print(f"Generating all 6 publication figures (300 DPI PNG + Vector PDF) into:\n  {OUT_DIR}\n")
    make_fig1_architecture()
    make_fig2_gate_and_cutlayer()
    make_fig3_alpha_and_yield()
    make_fig4_ablation_tableA()
    make_fig5_sota_pareto()
    make_fig6_jetson()
    print("\nAll 6 figures generated successfully.")

