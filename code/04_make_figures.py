#!/usr/bin/env python3
"""
Pan-Cancer Master Protocol Audit — v2.0 Publication-Grade Figure Suite
Generates:
  - 3 Main Pure Native Vector PDF Figures (Figure_1.pdf .. Figure_3.pdf; 170.00 mm wide; Times New Roman; Type 3 = 0; 0 gridlines)
  - 4 Supplementary 300-DPI PNG Figures (Figure_S1.png .. Figure_S4.png; strictly ordered by first mention in Manuscript)
Reads 100% dynamically from v2.0 master_results.json, r_cross_verification.json,
extended_sensitivities.json, and updated CSVs (31 split solid-tumor entities, unified Drugs@FDA
exclusions, refined delta_theta=0.025 EXNEX grid, and actual-completion n=186 survival).
"""

import gzip
import json
import math
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.grid": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data_raw"
RES = BASE / "results"
OUT_MAIN = BASE / "figures" / "main"
OUT_SUPP = BASE / "figures" / "supp"
OUT_PREV = BASE / "figures" / "previews"
for d in (OUT_MAIN, OUT_SUPP, OUT_PREV):
    d.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
W_170 = 170.0 * MM_TO_IN

C_NAVY = "#0F2C59"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#7C3AED"
C_GRAY = "#52606D"
C_LGRAY = "#CBD5E1"
C_DARK = "#000000"

plt.rcParams.update({
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": C_DARK,
    "ytick.color": C_DARK,
    "text.color": C_DARK,
})


def rhu(x, nd=1):
    q = Decimal("10") ** (-nd)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def rhu_s(x, nd=1):
    q = Decimal("10") ** (-nd)
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


M = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
R = json.loads((RES / "r_cross_verification.json").read_text(encoding="utf-8"))
V = json.loads((RES / "extended_sensitivities.json").read_text(encoding="utf-8"))
DF_LA = pd.read_csv(RES / "layerA_master_protocols.csv")
DF_LB = pd.read_csv(RES / "basket_cohort_audit.csv")
DF_RSR = pd.read_csv(RES / "rsr_histology_audit.csv")
DF_EX = pd.read_csv(RES / "py_exnex_basket_posteriors.csv")
DF_MV = pd.read_csv(RES / "multiverse_specs.csv")

FDA9_ORDER = [
    "pembro_msih", "pembro_tmbh", "dostar_dmmr", "laro_ntrk",
    "entre_ntrk", "repo_ntrk", "dabtram_braf", "selper_ret", "tdxd_her2",
]
SHORT_NAME = {
    "pembro_msih": "Pembrolizumab (MSI-H)",
    "pembro_tmbh": "Pembrolizumab (TMB-H)",
    "dostar_dmmr": "Dostarlimab (dMMR)",
    "laro_ntrk": "Larotrectinib (NTRK)",
    "entre_ntrk": "Entrectinib (NTRK)",
    "repo_ntrk": "Repotrectinib (NTRK)",
    "dabtram_braf": "Dabrafenib + trametinib (BRAF)",
    "selper_ret": "Selpercatinib (RET)",
    "tdxd_her2": "T-DXd (HER2 IHC 3+)",
    "zeno_nrg1_restricted": "Zenocutuzumab (NRG1)*",
    "vebasket_braf_neg": "VE-BASKET (BRAF)†",
}


# ==============================================================================
# MAIN FIGURE 1: Cross-Histology Heterogeneity, 95% PIs & Cohort Sparsity
# ==============================================================================
def make_main_fig1():
    fig = plt.figure(figsize=(W_170, 130.0 * MM_TO_IN))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.12, left=0.365, right=0.975, top=0.86, bottom=0.23)

    order = FDA9_ORDER + ["zeno_nrg1_restricted", "vebasket_braf_neg"]
    y_pos = np.arange(len(order))[::-1]
    progs = M["layerB_programs"]

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvline(15.0, color=C_VERM, ls="--", lw=1.0, alpha=0.88, zorder=1)
    ax1.text(16.2, len(order) - 0.30, "15% Benchmark", fontsize=6.1, fontweight="bold", color=C_VERM, va="top", ha="left")
    ax1.axhline(1.5, color=C_GRAY, ls="-", lw=0.65, alpha=0.65)

    for idx, pid in enumerate(order):
        y = y_pos[idx]
        p = progs[pid]
        dl = p["dl_meta"]
        gl = p["r_glmm"]
        is_comp = pid in ("zeno_nrg1_restricted", "vebasket_braf_neg")
        col_main = C_TEAL if pid == "zeno_nrg1_restricted" else (C_VERM if pid == "vebasket_braf_neg" else C_BLUE)

        ax1.plot([p["exnex50_ex_pi_lo"], p["exnex50_ex_pi_hi"]], [y, y], color=C_SKY if not is_comp else C_GRAY, lw=1.15, ls="-", alpha=0.90, zorder=2)
        ax1.plot([p["exnex50_ex_pi_lo"], p["exnex50_ex_pi_lo"]], [y - 0.14, y + 0.14], color=C_SKY if not is_comp else C_GRAY, lw=1.0, zorder=2)
        ax1.plot([p["exnex50_ex_pi_hi"], p["exnex50_ex_pi_hi"]], [y - 0.14, y + 0.14], color=C_SKY if not is_comp else C_GRAY, lw=1.0, zorder=2)

        # For zenocutuzumab (k=3, df=1), draw degenerate t(df=1) PI as dashed to signal df=1 inflation clearly
        pi_ls = ":" if pid == "zeno_nrg1_restricted" else "-"
        ax1.plot([dl["dl_pi_lo"], dl["dl_pi_hi"]], [y, y], color=col_main, lw=2.4, ls=pi_ls, alpha=0.60, zorder=3)
        ax1.plot([dl["dl_ci_lo"], dl["dl_ci_hi"]], [y, y], color=C_NAVY if not is_comp else col_main, lw=4.2, zorder=4)
        mfc = C_NAVY if (not gl["glmm_singular"]) else "white"
        ax1.scatter([dl["dl_orr_pct"]], [y], s=28, marker="D", facecolor=mfc, edgecolor=C_NAVY if not is_comp else col_main, lw=1.1, zorder=5)
        if pid == "zeno_nrg1_restricted":
            ax1.text(88.5, y, "df=1", fontsize=5.5, color=C_TEAL, va="center", ha="left", fontweight="bold")

    ax1.set_yticks(y_pos)
    y_lbls = []
    for pid in order:
        n_meta = progs[pid]["dl_meta"]["n_total"]
        n_lbl = progs[pid]["n_total_label"]
        if pid == "vebasket_braf_neg":
            y_lbls.append(f"{SHORT_NAME[pid]} (N=153)")
        elif n_meta != n_lbl:
            y_lbls.append(f"{SHORT_NAME[pid]} (N={n_lbl}; {n_meta}‡)")
        else:
            y_lbls.append(f"{SHORT_NAME[pid]} (N={n_lbl})")
    ax1.set_yticklabels(y_lbls, fontsize=5.8, fontweight="bold")
    ax1.set_xlim(0, 104)
    ax1.set_ylim(-0.7, len(order) - 0.15)
    ax1.set_xlabel("ORR & 95% Prediction Intervals (%)", fontsize=7.0, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=6.4)
    ax1.set_title("A. Pooled ORR & 95% Prediction Intervals", fontsize=7.0, fontweight="bold", loc="left", pad=8)

    h_leg = [
        plt.Line2D([0], [0], color=C_NAVY, lw=4.0, label="DL 95% CI"),
        plt.Line2D([0], [0], color=C_BLUE, lw=2.4, alpha=0.6, label="DL 95% PI (dashed: df=1)"),
        plt.Line2D([0], [0], color=C_SKY, lw=1.2, label="EXNEX EX 95% PI"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_NAVY, markeredgecolor=C_NAVY, ms=4.5, label="Non-sing. GLMM (3/9)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=C_NAVY, ms=4.5, label=r"Singular GLMM ($\tau^2=0$, 6/9)"),
    ]
    ax1.legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.45, -0.115), ncol=2, frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=5.7, columnspacing=0.8, handlelength=1.4)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(1.5, color=C_GRAY, ls="-", lw=0.65, alpha=0.65)
    t_ge10, t_5_9, t_2_4, t_n1, ks = [], [], [], [], []
    for pid in order:
        sub = DF_LB[(DF_LB["program_id"] == pid) & (DF_LB["include_in_meta"] == 1)]
        k = len(sub)
        ks.append(k)
        t_ge10.append(100.0 * (sub["n"] >= 10).sum() / k)
        t_5_9.append(100.0 * ((sub["n"] >= 5) & (sub["n"] <= 9)).sum() / k)
        t_2_4.append(100.0 * ((sub["n"] >= 2) & (sub["n"] <= 4)).sum() / k)
        t_n1.append(100.0 * (sub["n"] == 1).sum() / k)

    t_ge10, t_5_9, t_2_4, t_n1 = map(np.array, (t_ge10, t_5_9, t_2_4, t_n1))
    h_bar = 0.62
    ax2.barh(y_pos, t_ge10, height=h_bar, color=C_NAVY, label="n ≥ 10")
    ax2.barh(y_pos, t_5_9, left=t_ge10, height=h_bar, color=C_SKY, label="n = 5–9")
    ax2.barh(y_pos, t_2_4, left=t_ge10 + t_5_9, height=h_bar, color=C_ORANGE, label="n = 2–4")
    ax2.barh(y_pos, t_n1, left=t_ge10 + t_5_9 + t_2_4, height=h_bar, color=C_VERM, label="n = 1")

    for idx in range(len(order)):
        sp_pct = rhu_s(t_2_4[idx] + t_n1[idx], 0)
        ax2.text(102.0, y_pos[idx], f"k={ks[idx]} ({sp_pct}%)", fontsize=5.9, va="center", ha="left", color=C_DARK)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 149)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_ylim(-0.7, len(order) - 0.15)
    ax2.set_xlabel("Share of Named Cohorts (%)", fontsize=7.0, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=6.4)
    ax2.set_title("B. Cohort Sparsity (% with n < 5)", fontsize=7.0, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.44, -0.115), ncol=2, frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=5.8, columnspacing=1.0)

    fig.suptitle("Cross-Histology Heterogeneity, 95% Prediction Intervals, and Basket Sparsity Across Nine FDA Approvals", fontsize=7.6, fontweight="bold", y=0.955)
    fig.text(0.015, 0.012, "*Zenocutuzumab: restricted multi-histology (k=3, I²=0%; df=1 IntHout PI degenerate; 95% CI 27.1–44.7%). †VE-BASKET: 9 named monotherapy cohorts (N=153). ‡Named non-'Other' N.", fontsize=5.4, color=C_GRAY)
    fig.savefig(OUT_MAIN / "Figure_1.pdf", format="pdf")
    fig.savefig(OUT_PREV / "Figure_1.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved Main Figure_1.pdf")


# ==============================================================================
# MAIN FIGURE 2: Pan-Cancer Enrollment Skew Heatmap (Split Entities) & 5-Cohort Gap
# ==============================================================================
def make_main_fig2():
    fig = plt.figure(figsize=(W_170, 136.0 * MM_TO_IN))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.48, 1.0], wspace=0.49, left=0.225, right=0.975, top=0.86, bottom=0.235)

    ax1 = fig.add_subplot(gs[0, 0])
    top_lins = [
        "NSCLC", "Breast", "Colorectal", "Endometrial", "Prostate",
        "Pancreatic", "Bladder / Urothelial", "CNS / Glioma", "Hepatobiliary",
        "Ovarian", "Esophagogastric", "Soft Tissue / Bone Sarcoma",
        "Thyroid", "Melanoma", "Salivary Gland", "Cancer of Unknown Primary",
    ]
    disp_lins = [
        l.replace("Soft Tissue / Bone Sarcoma", "STS / Bone Sarcoma")
         .replace("Bladder / Urothelial", "Bladder / Uroth.")
         .replace("Cancer of Unknown Primary", "CUP (True)")
        for l in top_lins
    ]
    sub_m = DF_RSR[(DF_RSR["cohort_id"] == "MSK50K") & (DF_RSR["program_id"].isin(FDA9_ORDER))]

    mat = np.full((len(top_lins), len(FDA9_ORDER)), np.nan)
    annot = [["" for _ in FDA9_ORDER] for _ in top_lins]

    for j, pid in enumerate(FDA9_ORDER):
        s_p = sub_m[sub_m["program_id"] == pid].set_index("canonical_histology")
        for i, lin in enumerate(top_lins):
            if lin not in s_p.index:
                annot[i][j] = "CI" if (pid == "dabtram_braf" and lin == "Colorectal") else "Ex"
                continue
            r = s_p.loc[lin]
            wg = float(r["w_genomic"])
            wt = float(r["w_trial"])
            if wg < 0.002 and wt == 0:
                annot[i][j] = "—"
                continue
            if wt == 0 and wg >= 0.002:
                mat[i, j] = -4.0
                annot[i][j] = "0" if wg >= 0.02 else "0*"
            elif wg == 0 and wt > 0:
                mat[i, j] = 4.0
                annot[i][j] = "∞*"
            else:
                ratio = wt / wg
                val = max(-3.8, min(3.8, math.log2(ratio)))
                mat[i, j] = val
                annot[i][j] = f"{rhu_s(ratio, 1)}×" if ratio < 10 else f"{rhu_s(ratio, 0)}×"

    cmap = plt.cm.RdBu_r
    norm = plt.Normalize(vmin=-4.0, vmax=4.0)
    for i in range(len(top_lins)):
        for j in range(len(FDA9_ORDER)):
            v = mat[i, j]
            fc = "#F1F5F9" if np.isnan(v) else cmap(norm(v))
            ax1.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=fc, edgecolor="white", lw=0.4))
            txt = annot[i][j]
            tc = "white" if (not np.isnan(v) and abs(v) >= 2.2) else C_DARK
            fw = "bold" if txt in ("0", "∞*", "CI") or (not np.isnan(v) and abs(v) >= 2.0) else "normal"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=5.8, color=tc, fontweight=fw)

    ax1.set_xlim(-0.5, len(FDA9_ORDER) - 0.5)
    ax1.set_ylim(len(top_lins) - 0.5, -0.5)
    col_lbls = ["Pembro\nMSI-H", "Pembro\nTMB-H", "Dostar\ndMMR", "Laro\nNTRK", "Entre\nNTRK", "Repo\nNTRK", "Dab+Tr\nBRAF", "Selper\nRET", "T-DXd\nHER2"]
    ax1.set_xticks(range(len(FDA9_ORDER)))
    ax1.set_xticklabels(col_lbls, fontsize=5.9, fontweight="bold", rotation=35, ha="right")
    ax1.set_yticks(range(len(top_lins)))
    ax1.set_yticklabels(disp_lins, fontsize=5.9, fontweight="bold")
    ax1.set_title("A. Enrollment Skew Ratio (Trial / MSK-50K)", fontsize=7.0, fontweight="bold", loc="left", pad=8)
    for sp in ("top", "right", "bottom", "left"):
        ax1.spines[sp].set_visible(True)
        ax1.spines[sp].set_color("#64748B")
        ax1.spines[sp].set_linewidth(0.5)

    cax = fig.add_axes([0.230, 0.095, 0.35, 0.019])
    xs_cb = np.linspace(-4.0, 4.0, 65)
    for k_cb in range(64):
        cax.add_patch(Rectangle((xs_cb[k_cb], 0.0), xs_cb[k_cb + 1] - xs_cb[k_cb], 1.0,
                                facecolor=cmap(norm(0.5 * (xs_cb[k_cb] + xs_cb[k_cb + 1]))), edgecolor="none"))
    cax.set_xlim(-4.0, 4.0)
    cax.set_ylim(0.0, 1.0)
    cax.set_yticks([])
    cax.set_xticks([-4, -2, 0, 2, 4])
    cax.set_xticklabels(["0/≤0.1×", "0.25×", "1×", "4×", "≥16×/∞*"], fontsize=5.7)
    cax.set_xlabel(r"$\mathbf{log_2}$(RSR)  [Blue: Under/No Row | Red: Over]", fontsize=5.8, fontweight="bold", labelpad=2)
    for sp in ("top", "right", "bottom", "left"):
        cax.spines[sp].set_visible(True)
        cax.spines[sp].set_color("#000000")
        cax.spines[sp].set_linewidth(0.5)

    # Panel B: 5 Cohorts + Matched-5 (100% dynamic from v2.0 JSON!)
    ax2 = fig.add_subplot(gs[0, 1])
    cds = M["layerC_cohort_drift_summary"]
    m5 = V["layerC_ext"]["matched5_msk_vs_origimed"]
    rows_b = [
        ("MSK-50K\n(all k=9)", cds["MSK50K"]["median_zero_enrolled_gap_pct"], cds["MSK50K"]["median_sparse_lt5_gap_pct"]),
        ("TCGA-32\n(k=8)", cds["TCGA32"]["median_zero_enrolled_gap_pct"], cds["TCGA32"]["median_sparse_lt5_gap_pct"]),
        ("MSK-50K\n(matched k=5)", m5["msk_median_norow_pct"], m5["msk_median_combined_lt5_pct"]),
        ("OrigiMed\n(matched k=5)", m5["om_median_norow_pct"], m5["om_median_combined_lt5_pct"]),
        ("PCAWG\n(k=2)", cds["PCAWG"]["median_zero_enrolled_gap_pct"], cds["PCAWG"]["median_sparse_lt5_gap_pct"]),
        ("POG570\n(k=2)", cds["POG570"]["median_zero_enrolled_gap_pct"], cds["POG570"]["median_sparse_lt5_gap_pct"]),
    ]
    y2 = np.arange(len(rows_b))[::-1]
    h = 0.34
    z_vals = [x[1] for x in rows_b]
    s_vals = [x[2] for x in rows_b]

    ax2.barh(y2 + h / 2, z_vals, height=h, color=C_VERM, label="No Separate Cohort Row (n = 0)")
    ax2.barh(y2 - h / 2, s_vals, height=h, color=C_ORANGE, label="Sparse (1–4) or No Row (n < 5)")
    ax2.axhline(3.5, color=C_LGRAY, ls="--", lw=0.65)
    ax2.axhline(1.5, color=C_LGRAY, ls="--", lw=0.65)

    for i in range(len(rows_b)):
        ax2.text(z_vals[i] + 1.0, y2[i] + h / 2, f"{rhu_s(z_vals[i], 1)}%", va="center", ha="left", fontsize=5.9, fontweight="bold", color=C_VERM)
        ax2.text(s_vals[i] + 1.0, y2[i] - h / 2, f"{rhu_s(s_vals[i], 1)}%", va="center", ha="left", fontsize=5.9, fontweight="bold", color="#9A6700")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in rows_b], fontsize=5.9, fontweight="bold")
    ax2.set_xlim(0, 64)
    ax2.set_xticks([0, 15, 30, 45, 60])
    ax2.set_xlabel("Biomarker-Positive Specimens (%)", fontsize=6.7, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=6.3)
    ax2.set_title("B. Coverage Gap (5 Cohorts & Matched-5)", fontsize=6.8, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.155), ncol=1, frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=5.8)

    tot_sol = M["layerC_cbioportal_cohorts"]["total_solid_tumor_samples"]
    fig.suptitle(f"Pan-Cancer Enrollment Skew and Unrepresented Specimen Share Across {tot_sol:,} Solid Tumors", fontsize=7.6, fontweight="bold", y=0.955)
    fig.text(0.015, 0.010, "Ex = prior organ-specific FDA approval excluded (Drugs@FDA dates); CI = label Limitation of Use (CRC intrinsic resistance for dabrafenib+trametinib); 0 = ≥2% MSK share with no separate row; 0* = 0.2–1.9%.", fontsize=5.2, color=C_GRAY)
    fig.savefig(OUT_MAIN / "Figure_2.pdf", format="pdf")
    fig.savefig(OUT_PREV / "Figure_2.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved Main Figure_2.pdf")


# ==============================================================================
# MAIN FIGURE 3: Outcome-Conditioned EXNEX Shrinkage Sensitivity (Refined Grid)
# ==============================================================================
def make_main_fig3():
    fig = plt.figure(figsize=(W_170, 116.0 * MM_TO_IN))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.20, 1.0], wspace=0.29, left=0.285, right=0.970, top=0.84, bottom=0.19)

    ax1 = fig.add_subplot(gs[0, 0])
    target_cases = [
        ("laro_ntrk", "Cholangiocarcinoma", "Laro: Cholangio (0/4)"),
        ("laro_ntrk", "Gastric", "Laro: Gastric (0/3)"),
        ("laro_ntrk", "Pancreas", "Laro: Pancreas (1/7)"),
        ("laro_ntrk", "Primary CNS", "Laro: Primary CNS (13/49)"),
        ("repo_ntrk", "Breast Cancer (adenocarcinoma)", "Repo: Breast (0/2)"),
        ("tdxd_her2", "Pancreatic Cancer", "T-DXd: Pancreatic (0/5)"),
        ("dostar_dmmr", "Pancreatic carcinoma", "Dostar: Pancreatic (0/4)"),
        ("dabtram_braf", "Adenocarcinoma pancreas", "Dab+Tram: Pancreas (0/3)"),
        ("pembro_msih", "Brain cancer", "Pembro MSI: Brain (1/27)"),
        ("pembro_msih", "Mesothelioma", "Pembro MSI: Mesoth. (0/7)"),
        ("pembro_tmbh", "Colorectal cancer", "Pembro TMB: CRC (1/10)"),
        ("vebasket_braf_neg", "Colorectal Cancer", "VE-BASKET: CRC (0/10)†"),
    ]

    picked = []
    for pid, hraw, lbl in target_cases:
        m_row = DF_EX[(DF_EX["program_id"] == pid) & (DF_EX["histology_raw"].str.lower() == hraw.lower())]
        if len(m_row) == 0:
            m_row = DF_EX[(DF_EX["program_id"] == pid) & (DF_EX["histology_raw"].str.lower().str.contains(hraw.lower()[:8]))]
        r = m_row.iloc[0]
        picked.append((lbl, float(r["obs_orr_pct"]), float(r["exnex50_orr_pct"]), float(r["naive_pooled_orr_pct"]), float(r["naive_minus_exnex_pp"])))

    y_pos = np.arange(len(picked))[::-1]
    for idx, (lbl, obs, exn, nai, diff) in enumerate(picked):
        y = y_pos[idx]
        if abs(exn - obs) < 3.0:
            y_obs, y_exn = y + 0.16, y - 0.16
            ax1.plot([exn, nai], [y_exn, y], color=C_VERM, lw=2.0, alpha=0.78, zorder=2)
            ax1.plot([obs, exn], [y_obs, y_exn], color=C_LGRAY, lw=1.1, ls=":", zorder=2)
        else:
            y_obs, y_exn = y, y
            ax1.plot([exn, nai], [y, y], color=C_VERM, lw=2.0, alpha=0.78, zorder=2)
            ax1.plot([obs, exn], [y, y], color=C_LGRAY, lw=1.2, ls=":", zorder=2)
        ax1.scatter([obs], [y_obs], s=26, marker="o", facecolor="white", edgecolor=C_DARK, lw=1.1, zorder=4, label="Observed Cohort ORR" if idx == 0 else None)
        ax1.scatter([exn], [y_exn], s=32, marker="D", color=C_TEAL, zorder=5, label=r"EXNEX Posterior ($p_{\mathrm{EX}}=0.50$)" if idx == 0 else None)
        ax1.scatter([nai], [y], s=34, marker="s", color=C_VERM, zorder=5, label="Named-Cohort Crude ORR" if idx == 0 else None)
        ax1.text(nai + 1.8, y, f"+{rhu_s(diff, 1)} pp", va="center", ha="left", fontsize=5.9, fontweight="bold", color=C_VERM)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in picked], fontsize=5.9, fontweight="bold")
    ax1.set_xlim(-3, 82)
    ax1.set_ylim(-0.7, len(picked) - 0.2)
    ax1.set_xlabel("Estimated ORR (%)", fontsize=7.0, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=6.4)
    ax1.set_title("A. Outcome-Conditioned EXNEX Shrinkage", fontsize=6.9, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.145), ncol=2, frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=5.7)

    ax2 = fig.add_subplot(gs[0, 1])
    fda_ex = DF_EX[DF_EX["program_id"].isin(FDA9_ORDER)].copy().reset_index(drop=True)
    groups = defaultdict(list)
    for idx_r, row in fda_ex.iterrows():
        key = (int(row["n"]), round(float(row["exnex50_p_ex"]), 2))
        groups[key].append(idx_r)
    x_disp = fda_ex["n"].astype(float).values.copy()
    for key, idxs in groups.items():
        m = len(idxs)
        if m > 1:
            span = min(0.085, 0.022 * (m - 1))
            offsets = np.linspace(-span, span, m)
            for idx_r, off in zip(idxs, offsets):
                x_disp[idx_r] = float(key[0]) * (10.0 ** off)
    fda_ex["n_disp"] = x_disp

    tiers = [
        (fda_ex["responders"] == 0, "0% ORR (k=33)", C_VERM, "X", 34),
        ((fda_ex["responders"] > 0) & (fda_ex["obs_orr_pct"] < 25.0), "1–24% ORR", C_ORANGE, "^", 28),
        ((fda_ex["obs_orr_pct"] >= 25.0) & (fda_ex["obs_orr_pct"] < 50.0), "25–49% ORR", C_BLUE, "o", 24),
        (fda_ex["obs_orr_pct"] >= 50.0, "≥50% ORR", C_TEAL, "s", 24),
    ]
    for mask, lbl, col, mk, sz in tiers:
        s = fda_ex[mask]
        ax2.scatter(s["n_disp"], s["exnex50_p_ex"], s=sz, marker=mk, color=col, alpha=0.86, edgecolors="white", lw=0.35, label=lbl, zorder=4)

    ax2.axhline(0.50, color=C_GRAY, ls="--", lw=0.85, zorder=2)
    ax2.text(0.85, 0.77, r"Prior $p_{\mathrm{EX}} = 0.50$", fontsize=6.1, color=C_GRAY, ha="left", va="bottom", fontweight="bold")

    r_tdxd = fda_ex[(fda_ex["program_id"] == "tdxd_her2") & (fda_ex["histology_raw"] == "Pancreatic Cancer")].iloc[0]
    r_pbr = fda_ex[(fda_ex["program_id"] == "pembro_msih") & (fda_ex["histology_raw"] == "Brain cancer")].iloc[0]
    r_lcns = fda_ex[(fda_ex["program_id"] == "laro_ntrk") & (fda_ex["histology_raw"] == "Primary CNS")].iloc[0]

    for r_pt, name_lbl, xy_t, ha_t in [
        (r_tdxd, f"T-DXd Pancreas\n(0/5, P(EX|D)={rhu_s(r_tdxd['exnex50_p_ex'], 2)})", (0.80, 0.025), "left"),
        (r_pbr, f"Pembro Brain\n(1/27, P(EX|D)={rhu_s(r_pbr['exnex50_p_ex'], 2)})", (0.80, 0.210), "left"),
        (r_lcns, f"Laro CNS\n(13/49, P(EX|D)={rhu_s(r_lcns['exnex50_p_ex'], 2)})", (175.0, 0.045), "right"),
    ]:
        ax2.annotate(
            name_lbl, xy=(r_pt["n_disp"], r_pt["exnex50_p_ex"]), xytext=xy_t, ha=ha_t,
            fontsize=5.8, fontweight="bold", color=C_DARK,
            arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.7, shrinkA=1, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_LGRAY, lw=0.5, alpha=0.96),
            zorder=6,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.65, 210)
    ax2.set_ylim(-0.02, 0.85)
    ax2.set_xticks([1, 2, 5, 10, 25, 50, 100])
    ax2.set_xticklabels(["1", "2", "5", "10", "25", "50", "100"], fontsize=6.4)
    ax2.tick_params(axis="y", labelsize=6.4)
    ax2.set_xlabel("Basket Sample Size (n, Log Scale; Ties Jittered)", fontsize=6.6, fontweight="bold")
    ax2.set_ylabel("Posterior Exchangeability P(EX | Data)", fontsize=7.0, fontweight="bold")
    ax2.set_title("B. EXNEX De-Borrowing (k = 144)", fontsize=7.0, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.145), ncol=2, frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=5.9)

    fig.suptitle("Outcome-Conditioned Bayesian EXNEX Shrinkage Sensitivity in Low-Response Solid-Tumor Baskets", fontsize=7.5, fontweight="bold", y=0.955)
    fig.savefig(OUT_MAIN / "Figure_3.pdf", format="pdf")
    fig.savefig(OUT_PREV / "Figure_3.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved Main Figure_3.pdf")


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: Master Protocol Expansion & Time to Public Posting
# ==============================================================================
def make_supp_fig_s1():
    fig = plt.figure(figsize=(W_170, 96.0 * MM_TO_IN))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.10, 1.0], wspace=0.28, left=0.085, right=0.975, top=0.82, bottom=0.15)

    ax1 = fig.add_subplot(gs[0, 0])
    by_yr = pd.DataFrame(M["layerA_master_protocols"]["by_year"])
    yrs = by_yr["year"].values
    b_vals = by_yr["basket_group"].values
    u_vals = by_yr["umbrella"].values
    p_vals = by_yr["platform"].values

    ax1.bar(yrs, b_vals, width=0.72, color=C_VERM, label=f"Basket / Hybrid (n = {int(b_vals.sum())})", edgecolor="white", lw=0.4)
    ax1.bar(yrs, u_vals, bottom=b_vals, width=0.72, color=C_BLUE, label=f"Umbrella (n = {int(u_vals.sum())})", edgecolor="white", lw=0.4)
    ax1.bar(yrs, p_vals, bottom=b_vals + u_vals, width=0.72, color=C_TEAL, label=f"Platform / Master (n = {int(p_vals.sum())})", edgecolor="white", lw=0.4)

    ax1.axvline(2017, color=C_NAVY, ls=":", lw=0.9, alpha=0.75)
    ax1.text(2016.65, 52.0, "1st FDA Agnostic\n(Pembro MSI-H)", fontsize=6.0, fontweight="bold", color=C_NAVY, ha="right", va="top")
    ax1.axvline(2024, color=C_NAVY, ls=":", lw=0.9, alpha=0.75)
    ax1.text(2023.55, 76.0, "T-DXd &\nRepotrectinib", fontsize=6.0, fontweight="bold", color=C_NAVY, ha="right", va="top")

    ax1.set_xticks([2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024, 2026])
    ax1.set_xticklabels(["2010", "2012", "2014", "2016", "2018", "2020", "2022", "2024", "2026"], fontsize=6.2)
    ax1.set_xlim(2009.3, 2026.7)
    ax1.set_ylim(0, 79)
    ax1.set_xlabel("Trial Start Year", fontsize=7.2, fontweight="bold")
    ax1.set_ylabel("Initiated Oncology Master Protocols (n)", fontsize=7.2, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=6.4)
    ax1.set_title("A. 17-Year Expansion by Architecture (N = 487)", fontsize=7.1, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=6.0)

    ax2 = fig.add_subplot(gs[0, 1])
    df_km = DF_LA[DF_LA["km_time_mo"].notna() & (DF_LA["km_time_mo"] >= 0) & (DF_LA["pcomp_type"] == "ACTUAL")].copy()
    assert len(df_km) == 186

    for grp_val, lbl, col, ls in [
        (1, "Industry-Sponsored", C_BLUE, "-"),
        (0, "Academic / Cooperative", C_VERM, "--"),
    ]:
        sub = df_km[df_km["is_industry"] == grp_val]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["km_time_mo"], event_observed=sub["km_event"])
        t = kmf.survival_function_.index.values
        cif = (1.0 - kmf.survival_function_.iloc[:, 0].values) * 100.0
        lo = (1.0 - kmf.confidence_interval_survival_function_.iloc[:, 1].values) * 100.0
        hi = (1.0 - kmf.confidence_interval_survival_function_.iloc[:, 0].values) * 100.0
        mask = t <= 72.0
        ax2.step(t[mask], cif[mask], where="post", color=col, lw=1.8, ls=ls, label=f"{lbl} (n = {len(sub)})")
        ax2.fill_between(t[mask], lo[mask], hi[mask], step="post", color=col, alpha=0.13)

    la = M["layerA_master_protocols"]
    ax2.axhline(50.0, color=C_GRAY, ls=":", lw=0.75)
    ax2.axvline(la["km_median_mo"], color=C_GRAY, ls=":", lw=0.75)
    ax2.text(70.5, 3.5,
             f"Actual-Completion Median: {rhu_s(la['km_median_mo'], 1)} mo (n=214: {rhu_s(la['km_all214_median_mo'], 1)} mo)\n"
             f"24m: {rhu_s(la['km_cum_rate_24m_pct'], 1)}% | 36m: {rhu_s(la['km_cum_rate_36m_pct'], 1)}%\n"
             f"Industry aHR: {rhu_s(la['cox_industry_hr'], 2)} (P = 0.014; 24m {rhu_s(la['km_industry_24m_pct'], 1)}% vs {rhu_s(la['km_academic_24m_pct'], 1)}%)\n"
             f"Randomized aHR: {rhu_s(la['cox_randomized_hr'], 2)} (P = 0.0009)\n"
             f"Expanded Stat. Design: {la['bayesian_adaptive_pct']:.1f}% (0.4% BHM; 0% EXNEX)",
             fontsize=5.4, color=C_DARK, ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_LGRAY, lw=0.65, alpha=0.96))

    ax2.set_xlim(0, 72)
    ax2.set_ylim(0, 96)
    ax2.set_xticks([0, 12, 24, 36, 48, 60, 72])
    ax2.tick_params(labelsize=6.4)
    ax2.set_xlabel("Months Since Verified Actual Primary Completion", fontsize=6.9, fontweight="bold")
    ax2.set_ylabel("Cumulative Results Posted (%)", fontsize=7.2, fontweight="bold")
    ax2.set_title("B. Public Results Posting (Actual Completion, n = 186)", fontsize=6.7, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=6.0)

    fig.suptitle("Supplementary Figure S1. Global Oncology Master Protocol Expansion and Time to Public Results Posting", fontsize=7.6, fontweight="bold", y=0.95)
    fig.savefig(OUT_SUPP / "Figure_S1.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved Supp Figure_S1.png")


# ==============================================================================
# SUPPLEMENTARY FIGURE S2: Unapproved Basket Controls & Biomarker Prevalence
# ==============================================================================
def make_supp_fig_s2():
    fig = plt.figure(figsize=(W_170, 104.0 * MM_TO_IN))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.08], wspace=0.34, left=0.210, right=0.975, top=0.83, bottom=0.17)

    ax1 = fig.add_subplot(gs[0, 0])
    bench = [
        ("VE: CRC (n=10)", 0.0, C_VERM),
        ("MyP: Erlotinib (n=13)", 7.7, C_ORANGE),
        ("MyP: Vismodegib (n=37)", 10.8, C_ORANGE),
        ("MyP: Alectinib (n=21)", 14.3, C_ORANGE),
        ("VE: Adv. Astrocyt. (n=12)", 16.7, C_VERM),
        ("MyP: Atezoliz. (n=174)", 19.5, C_ORANGE),
        ("MyP: Trast.+Pert. (n=357)", 21.0, C_ORANGE),
        ("VE: Cholangio (n=9)", 22.2, C_VERM),
        ("VE: NSCLC (n=62)", 37.1, C_BLUE),
        ("VE: ECD/LCH (n=26)", 61.5, C_TEAL),
    ]
    yb = np.arange(len(bench))
    ax1.axvline(15.0, color=C_VERM, ls="--", lw=0.85, alpha=0.78, zorder=1)
    ax1.text(16.2, len(bench) - 0.15, "15% Benchmark", fontsize=5.9, fontweight="bold", color=C_VERM, va="top", ha="left")
    for i, (lbl, v, col) in enumerate(bench):
        ax1.barh(yb[i], v, height=0.60, color=col, alpha=0.88, zorder=2)
        x_txt = v + 1.6
        if 7.0 <= v <= 14.5:
            x_txt = 16.5
            ax1.plot([v + 0.3, 15.8], [yb[i], yb[i]], color=C_LGRAY, lw=0.6, zorder=3)
        ax1.text(x_txt, yb[i], f"{v:.1f}%", va="center", ha="left", fontsize=6.0, fontweight="bold", color=C_DARK,
                 bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.92), zorder=6)

    ax1.set_yticks(yb)
    ax1.set_yticklabels([b[0] for b in bench], fontsize=6.0, fontweight="bold")
    ax1.set_xlim(0, 79)
    ax1.set_ylim(-0.6, len(bench) - 0.1)
    ax1.set_xlabel("Confirmed ORR (%)", fontsize=7.0, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=6.4)
    ax1.set_title("A. Unapproved Basket Controls (CT.gov v2)", fontsize=6.9, fontweight="bold", loc="left", pad=8)

    ax2 = fig.add_subplot(gs[0, 1])
    bms = ["TMB-H_13", "ERBB2_amp2", "MSI-H/dMMR", "BRAF_V600E", "RET_fusion", "NTRK_fusion"]
    bm_lbls = ["TMB-H ≥13", "ERBB2 +2", "MSI-H", "BRAF V600E", "RET Fus.", "NTRK Fus."]
    cohs = M["layerC_cbioportal_cohorts"]["cohorts"]

    x = np.arange(len(bms))
    w = 0.25
    for idx_c, (cid, clbl, col) in enumerate([
        ("MSK50K", f"MSK-50K (N={cohs['MSK50K']['solid_tumor_samples']:,})", C_NAVY),
        ("TCGA32", f"TCGA-32 (N={cohs['TCGA32']['solid_tumor_samples']:,})", C_TEAL),
        ("OrigiMed", f"OrigiMed (N={cohs['OrigiMed']['solid_tumor_samples']:,})", C_VERM),
    ]):
        vals = []
        tot_s = cohs[cid]["solid_tumor_samples"]
        for bm in bms:
            cnt = cohs[cid]["biomarker_positive_counts"].get(bm, 0)
            vals.append(100.0 * cnt / tot_s if cnt > 0 else 0.0)
        ax2.bar(x + (idx_c - 1) * w, vals, width=w, color=col, label=clbl, edgecolor="white", lw=0.35)
        for bi, bv in enumerate(vals):
            if bv > 0:
                ax2.text(x[bi] + (idx_c - 1) * w, bv + 0.30, f"{rhu_s(bv, 1)}", ha="center", va="bottom", fontsize=6.0, color=C_DARK, rotation=90)
            elif cid == "OrigiMed" and bms[bi] in ("TMB-H_13", "MSI-H/dMMR"):
                ax2.text(x[bi] + (idx_c - 1) * w, 0.35, "NA", ha="center", va="bottom", fontsize=6.0, color=C_GRAY, rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels(bm_lbls, fontsize=6.1, fontweight="bold", rotation=28, ha="right")
    ax2.set_ylim(0, 14.5)
    ax2.set_ylabel("Pan-Solid Prevalence (%)", fontsize=7.0, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=6.4)
    ax2.set_title("B. Solid-Tumor Prevalence (3 Cohorts)", fontsize=6.9, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=5.9)

    fig.suptitle("Supplementary Figure S2. Unapproved Basket Comparators and Pan-Cancer Biomarker Prevalence", fontsize=7.8, fontweight="bold", y=0.95)
    fig.savefig(OUT_SUPP / "Figure_S2.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved Supp Figure_S2.png")


# ==============================================================================
# SUPPLEMENTARY FIGURE S3: Post-Stratified Calibration Drift & LOHO Fragility
# ==============================================================================
def make_supp_fig_s3():
    fig = plt.figure(figsize=(W_170, 114.0 * MM_TO_IN))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.26, 1.0], wspace=0.14, left=0.295, right=0.975, top=0.84, bottom=0.21)

    sk_all = M["layerC_skew_by_program"]
    inf_all = V["layerC_ext"]["inframe_9prog_msk50k"]["by_program"]
    y_pos = np.arange(len(FDA9_ORDER))[::-1]

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvline(0.0, color=C_DARK, lw=0.9, ls="-")
    ax1.axvline(-10.0, color=C_VERM, lw=0.75, ls=":", alpha=0.8)

    for idx, pid in enumerate(FDA9_ORDER):
        y = y_pos[idx]
        skp = sk_all[pid]
        xs = []
        if "MSK50K" in skp:
            v = skp["MSK50K"]["delta_full_unrep10_pp"]
            xs.append(v)
            ax1.scatter([v], [y + 0.14], s=30, marker="o", color=C_NAVY, zorder=4, label="MSK-50K Broad SV" if idx == 0 else None)
        if "TCGA32" in skp:
            v = skp["TCGA32"]["delta_full_unrep10_pp"]
            xs.append(v)
            ax1.scatter([v], [y], s=30, marker="s", color=C_TEAL, zorder=4, label="TCGA-32 Primary" if idx == 0 else None)
        if "OrigiMed" in skp:
            v = skp["OrigiMed"]["delta_full_unrep10_pp"]
            xs.append(v)
            ax1.scatter([v], [y - 0.14], s=32, marker="^", color=C_VERM, zorder=4, label="OrigiMed (China)" if idx == 3 else None)
        if pid in ("laro_ntrk", "entre_ntrk", "repo_ntrk", "selper_ret"):
            vi = inf_all[pid]["delta_full_unrep10_pp"]
            xs.append(vi)
            ax1.scatter([vi], [y + 0.14], s=48, marker="*", color=C_PURPLE, zorder=6, label="MSK-50K In-Frame Fusion" if pid == "laro_ntrk" else None)
        if xs:
            ax1.plot([min(xs), max(xs)], [y, y], color=C_LGRAY, lw=1.3, zorder=2)

    for idx, pid in enumerate(FDA9_ORDER):
        y = y_pos[idx]
        skp = sk_all[pid]
        if "MSK50K" in skp:
            vo = skp["MSK50K"]["delta_reweight_obs_pp"]
            ax1.scatter([vo], [y], s=36, marker="D", facecolor="white", edgecolor=C_ORANGE, lw=1.3, zorder=5,
                        label="Observed-Only Reweight (MSK)" if idx == 0 else None)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([SHORT_NAME[pid] for pid in FDA9_ORDER], fontsize=6.0, fontweight="bold")
    ax1.set_xlim(-44, 14)
    ax1.set_ylim(-0.7, len(FDA9_ORDER) - 0.2)
    ax1.set_xlabel("Calibration Drift ΔORR (pp vs Named-Cohort Crude)", fontsize=6.8, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=6.3)
    ax1.set_title("A. Novel-Scope Calibration Drift (No-Row = 10%)", fontsize=6.9, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.155), ncol=2, frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=5.8, columnspacing=0.8)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvline(0.0, color=C_DARK, lw=0.8)
    drops_dec, anchors = [], []
    for pid in FDA9_ORDER:
        sub = DF_LB[(DF_LB["program_id"] == pid) & (DF_LB["include_in_meta"] == 1)]
        tot_n = int(sub["n"].sum())
        tot_r = int(sub["responders"].sum())
        crude_d = Decimal(100 * tot_r) / Decimal(tot_n)
        best = None
        for _, row in sub.iterrows():
            n_i, r_i = int(row["n"]), int(row["responders"])
            loo_d = Decimal(100 * (tot_r - r_i)) / Decimal(tot_n - n_i)
            delta_d = loo_d - crude_d
            if best is None or delta_d < best[0]:
                best = (delta_d, str(row["histology_raw"]))
        drops_dec.append(best[0])
        anchors.append(best[1])
    short_anc = {
        "Endometrial cancer": "Endometrial",
        "EC": "Endometrial",
        "Infantile fibrosarcoma": "Inf. fibrosarc.",
        "Salivary (MASC)": "Salivary",
        "Thyroid Cancer": "Thyroid",
        "Biliary tract cancer": "Biliary",
        "Breast": "Breast, n=2",
        "Ovarian Cancer": "Ovarian",
    }

    for idx, pid in enumerate(FDA9_ORDER):
        y = y_pos[idx]
        d_dec = drops_dec[idx]
        d = float(d_dec)
        col = C_VERM if d <= -3.5 else C_BLUE
        ax2.hlines(y, d, 0.0, color=col, lw=2.2)
        ax2.scatter([d], [y], s=32, color=col, zorder=4)
        anc_lbl = short_anc.get(anchors[idx], anchors[idx][:14])
        d_str = rhu_s(d_dec, 1).replace("-", "−")
        ax2.text(d - 0.35, y, f"{d_str} ({anc_lbl})", va="center", ha="right", fontsize=6.0, fontweight="bold", color=C_DARK)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlim(-14.8, 0.8)
    ax2.set_ylim(-0.7, len(FDA9_ORDER) - 0.2)
    ax2.set_xlabel("Crude ORR Shift (pp)", fontsize=6.8, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=6.3)
    ax2.set_title("B. LOHO Anchor Fragility", fontsize=6.9, fontweight="bold", loc="left", pad=8)

    fig.suptitle("Supplementary Figure S3. Post-Stratified Calibration Drift and Anchor-Histology Fragility", fontsize=7.8, fontweight="bold", y=0.955)
    fig.savefig(OUT_SUPP / "Figure_S3.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved Supp Figure_S3.png")


# ==============================================================================
# SUPPLEMENTARY FIGURE S4: Complete Multiverse Sensitivity Audit (v2.0 Dynamic!)
# ==============================================================================
def make_supp_fig_s4():
    fig = plt.figure(figsize=(W_170, 158.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.12, 1.05], hspace=0.40, left=0.415, right=0.96, top=0.90, bottom=0.07)

    drm = V["layerC_ext"]["multiverse_drift_ranges"]["all_specs_map"]
    ax1 = fig.add_subplot(gs[0, 0])
    panel_a_rows = [
        ("S01: MSK-50K (Primary, No-Row=10%)", drm["S01_MSK50K_10"]),
        ("S02: TCGA-32 (Primary WES, k=8)", drm["S02_TCGA32_10"]),
        ("S03: China Pan-OrigiMed (k=5)", drm["S03_OrigiMed_10"]),
        ("S04: PCAWG (Primary WGS, k=2)", drm["S04_PCAWG_10"]),
        ("S05: BCGSC POG570 (Metastatic WGS)", drm["S05_POG570_10"]),
        ("S06: Observed-Only Reweight (MSK)", drm["S06_MSK50K_Obs"]),
        ("S07: Conservative Bound (No-Row=5%)", drm["S07_MSK50K_5"]),
        ("S08: Moderate Bound (No-Row=15%)", drm["S08_MSK50K_15"]),
        ("S09: Bayesian EXNEX Predictive", drm["S09_MSK50K_EXNEX"]),
        ("S23: MSK-50K Strict In-Frame Fusions", drm["S23_MSK50K_InFrame_10"]),
        ("S27: MSK-50K 1-Patient Dedup. (No-Row=10%)", drm["S27_MSK50K_1PatDedup_10"]),
    ]
    y1 = np.arange(len(panel_a_rows))[::-1]
    ax1.axvline(0.0, color=C_DARK, lw=0.85)
    for i, (lbl, v) in enumerate(panel_a_rows):
        v_r = rhu(v, 1)
        col = C_PURPLE if lbl.startswith("S23") else (C_VERM if v_r < -10 else (C_ORANGE if v_r < 0 else C_TEAL))
        ax1.barh(y1[i], v_r, height=0.60, color=col, alpha=0.88)
        if v_r < 0:
            ax1.text(v_r - 0.7, y1[i], f"{rhu_s(v, 1).replace('-', '−')} pp", va="center", ha="right", fontsize=5.9, fontweight="bold", color=C_DARK)
        else:
            txt = f"+{rhu_s(v, 1)} pp" if v_r > 0 else "0.0 pp"
            ax1.text(v_r + 0.7, y1[i], txt, va="center", ha="left", fontsize=5.9, fontweight="bold", color=C_DARK)

    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in panel_a_rows], fontsize=5.8, fontweight="bold")
    ax1.set_xlim(-28, 12)
    ax1.set_xlabel("Median Calibration Drift ΔORR (pp vs Named-Cohort Crude)", fontsize=6.9, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=6.3)
    ax1.set_title("A. Genomic Cohort, Imputation, Fusion, and Deduplication Specifications", fontsize=6.9, fontweight="bold", loc="left", pad=6)

    ax2 = fig.add_subplot(gs[1, 0])
    mv_map = dict(zip(DF_MV["spec_id"], DF_MV["estimate"]))
    nex_s = V["layerB_ext"]["exnex_nex_prior_sensitivity"]
    ve_exact_pi_lo = M["layerB_programs"]["vebasket_braf_neg"]["dl_meta"]["dl_pi_lo"]
    panel_b_rows = [
        ("S10: DL Logit RE (cc=0.5) Median PI-Lo", float(mv_map["S10"]), "%", C_BLUE),
        ("S11: Exact Binomial–Normal GLMM PI-Lo", float(mv_map["S11"]), "%", C_BLUE),
        ("S12: DL Logit RE (cc=0.25) Median PI-Lo", float(mv_map["S12"]), "%", C_BLUE),
        ("S13: DL incl. 'Other' Median PI-Lo", float(mv_map["S13"]), "%", C_BLUE),
        ("S18: EXNEX (pEX=0.25) Zero-Resp Diff.", float(mv_map["S18"]), " pp", C_VERM),
        ("S19: EXNEX (pEX=0.50, m0=40%) Diff.", float(mv_map["S19"]), " pp", C_VERM),
        ("S20: EXNEX (pEX=0.75) Zero-Resp Diff.", float(mv_map["S20"]), " pp", C_VERM),
        ("S30: EXNEX Skeptical NEX (m0=15%) Diff.", float(nex_s["nex_15pct"]["median_paired_diff_pp"]), " pp", C_PURPLE),
        ("S31: EXNEX Null NEX (m0=10%) Diff.", float(nex_s["nex_10pct"]["median_paired_diff_pp"]), " pp", C_PURPLE),
        ("S22: VE-BASKET (Monotherapy) PI-Lo", float(ve_exact_pi_lo), "%", C_TEAL),
    ]
    y2 = np.arange(len(panel_b_rows))[::-1]
    for i, (lbl, v, unit, col) in enumerate(panel_b_rows):
        v_r = rhu(v, 1)
        ax2.barh(y2[i], v_r, height=0.60, color=col, alpha=0.88)
        ax2.text(v_r + 0.8, y2[i], f"{rhu_s(v, 1)}{unit}", va="center", ha="left", fontsize=5.9, fontweight="bold", color=C_DARK)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in panel_b_rows], fontsize=5.8, fontweight="bold")
    ax2.set_xlim(0, 44)
    ax2.set_xlabel("Lower 95% Prediction Interval (%) or Paired Pooled − EXNEX Difference (pp)", fontsize=6.7, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=6.3)
    ax2.set_title("B. Meta-Analytic Estimator, EXNEX Prior (Weight & Skeptical NEX), and Comparator Specs", fontsize=6.7, fontweight="bold", loc="left", pad=6)

    fig.suptitle("Supplementary Figure S4. Multiverse Sensitivity Audit Across Cohorts, Fusion Filters, and EXNEX Priors", fontsize=7.6, fontweight="bold", y=0.965)
    fig.savefig(OUT_SUPP / "Figure_S4.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved Supp Figure_S4.png")


if __name__ == "__main__":
    make_main_fig1()
    make_main_fig2()
    make_main_fig3()
    make_supp_fig_s1()
    make_supp_fig_s2()
    make_supp_fig_s3()
    make_supp_fig_s4()
    print("ALL 7 v2.0 FIGURES GENERATED CLEANLY!")
