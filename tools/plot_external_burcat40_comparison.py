#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 Burcat-40 跨独立数据库外部验证综合对照图 (Round-3 口径).

全部数值直接读取自 outputs_split3/ 实时结果文件：
- nested_cv/four_protocols/four_protocols_matched_5rep.csv (JANAF 5×5 嵌套 95% CI)
- external_validation/burcat40_tuned_allmodels.csv (四条曲线 23D 零重拟合)
- external_validation/burcat40_l0_baselines.csv (Burcat L0 RRHO 与 L0+g0_par)
- external_validation/burcat40_formation_no_d0de.csv (三项生成量 21D 无 D0/De 泄漏主口径 vs 23D)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triatomic_thermo import config as C  # noqa: E402

OUT = C.OUT_SPLIT3
EXT = OUT / "external_validation"

PRESPEC_FAM = {
    "Cp": "random_forest",
    "S": "gradient_boosting",
    "-[G-H(Tr)]/T": "gradient_boosting",
    "H-H(Tr)": "xgboost",
    "fH": "xgboost",
    "fG": "xgboost",
    "logKf": "xgboost",
}
FAM_SHORT = {
    "random_forest": "RF†",
    "gradient_boosting": "HGB†",
    "xgboost": "XGB†",
    "neural_network": "NN†",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })


def main() -> int:
    setup_style()
    m5 = pd.read_csv(OUT / "nested_cv" / "four_protocols" / "four_protocols_matched_5rep.csv",
                     encoding="utf-8-sig").set_index("target")
    b23 = pd.read_csv(EXT / "burcat40_tuned_allmodels.csv", encoding="utf-8-sig")
    bl0 = pd.read_csv(EXT / "burcat40_l0_baselines.csv", encoding="utf-8-sig").set_index("target")
    b21 = pd.read_csv(EXT / "burcat40_formation_no_d0de.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # --- Panel (a): 4 curves (23D) ---
    ax = axes[0]
    t_c = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
    lbl_c = [
        "$C_p$\n(J·mol$^{-1}$·K$^{-1}$)",
        "$S^\\circ$\n(J·mol$^{-1}$·K$^{-1}$)",
        "$\\Phi$\n(J·mol$^{-1}$·K$^{-1}$)",
        "$\\Delta H$\n(kJ·mol$^{-1}$)",
    ]
    x = np.arange(len(t_c))
    w = 0.20

    janaf_v = [float(m5.loc[t, "nested_pooled"]) for t in t_c]
    janaf_lo = [janaf_v[i] - float(m5.loc[t, "nested_ci_lo"]) for i, t in enumerate(t_c)]
    janaf_hi = [float(m5.loc[t, "nested_ci_hi"]) - janaf_v[i] for i, t in enumerate(t_c)]

    l0_v = [float(bl0.loc[t, "l0_rrho_rmse"]) for t in t_c]
    g0p_v = [float(bl0.loc[t, "l0_g0_par_rmse"]) for t in t_c]

    ext_v, ext_lo, ext_hi, ext_tag = [], [], [], []
    for t in t_c:
        fam = PRESPEC_FAM[t]
        r = b23[(b23["target"] == t) & (b23["model"] == fam)].iloc[0]
        ext_v.append(float(r["rmse"]))
        ext_lo.append(float(r["rmse"] - r["rmse_ci_lo"]))
        ext_hi.append(float(r["rmse_ci_hi"] - r["rmse"]))
        ext_tag.append(f"{FAM_SHORT[fam]}\n{r['rmse']:.2f} ({r['rmse']/m5.loc[t,'nested_pooled']:.2f}×)")

    ax.bar(x - 1.5 * w, janaf_v, w, yerr=[janaf_lo, janaf_hi], capsize=2.5,
           color="#94A3B8", edgecolor="#334155", lw=0.6, error_kw={"lw": 0.9, "ecolor": "#334155"},
           label="JANAF 5×5 嵌套 (3×30 池化)")
    ax.bar(x - 0.5 * w, l0_v, w, color="#FBCFE8", edgecolor="#831843", lw=0.6,
           label="Burcat $L_0$ (RRHO)")
    ax.bar(x + 0.5 * w, g0p_v, w, color="#A7F3D0", edgecolor="#065F46", lw=0.6,
           label="Burcat $L_0 + g_0^{\\mathrm{par}}$ (零泄漏奇偶修正)")
    ax.bar(x + 1.5 * w, ext_v, w, yerr=[ext_lo, ext_hi], capsize=2.5,
           color="#3B82F6", edgecolor="#1E3A8A", lw=0.6, error_kw={"lw": 0.9, "ecolor": "#1E3A8A"},
           label="Burcat $\\Delta$-ML 预选模型 (†)")

    for i in range(len(t_c)):
        ax.text(x[i] - 1.5 * w, janaf_v[i] + janaf_hi[i] + 0.35, f"{janaf_v[i]:.2f}",
                ha="center", va="bottom", fontsize=7.0, color="#334155")
        ax.text(x[i] + 1.5 * w, ext_v[i] + ext_hi[i] + 0.35, ext_tag[i],
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E3A8A")
        if t_c[i] in ("S", "-[G-H(Tr)]/T"):
            pct = (1.0 - g0p_v[i] / l0_v[i]) * 100.0
            ax.text(x[i] + 0.5 * w, g0p_v[i] + 0.35, f"{g0p_v[i]:.2f}\n(-{pct:.1f}%)",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#065F46")

    ax.set_xticks(x)
    ax.set_xticklabels(lbl_c, fontsize=9.0)
    ax.set_ylabel("测试集 RMSE（95% 分子聚类 CI）", fontsize=9.5)
    ax.set_ylim(0, 26.0)
    ax.set_title("(a) 四条热力学曲线 (23D)：JANAF 嵌套 vs Burcat-40 $L_0$、$g_0^{\\mathrm{par}}$ 与 $\\Delta$-ML†",
                 fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", fontsize=7.5, loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # --- Panel (b): 3 formation targets (21D leak-free primary vs 23D sensitivity) ---
    ax2 = axes[1]
    t_f = ["fH", "fG", "logKf"]
    lbl_f = [
        "$\\Delta_f H$\n(kJ·mol$^{-1}$)",
        "$\\Delta_f G$\n(kJ·mol$^{-1}$)",
        "$\\lg K_f$\n(无量纲)",
    ]
    x2 = np.arange(len(t_f))
    w2 = 0.24

    j21_v, j21_lo, j21_hi = [], [], []
    b21_v, b21_lo, b21_hi = [], [], []
    b23_v, b23_lo, b23_hi = [], [], []
    for t in t_f:
        fam = PRESPEC_FAM[t]
        rj = b21[(b21["eval_dataset"] == "janaf159_3x5cv") & (b21["feature_set"] == "21D_no_D0De")
                 & (b21["hparam_regime"] == "nested_25fold_mode") & (b21["target"] == t)
                 & (b21["model"] == fam)].iloc[0]
        rb = b21[(b21["eval_dataset"] == "burcat_all_40") & (b21["feature_set"] == "21D_no_D0De")
                 & (b21["hparam_regime"] == "nested_25fold_mode") & (b21["target"] == t)
                 & (b21["model"] == fam)].iloc[0]
        r23 = b23[(b23["target"] == t) & (b23["model"] == fam)].iloc[0]
        j21_v.append(float(rj["rmse"]))
        j21_lo.append(float(rj["rmse"] - rj["rmse_ci_lo"]))
        j21_hi.append(float(rj["rmse_ci_hi"] - rj["rmse"]))
        b21_v.append(float(rb["rmse"]))
        b21_lo.append(float(rb["rmse"] - rb["rmse_ci_lo"]))
        b21_hi.append(float(rb["rmse_ci_hi"] - rb["rmse"]))
        b23_v.append(float(r23["rmse"]))
        b23_lo.append(float(r23["rmse"] - r23["rmse_ci_lo"]))
        b23_hi.append(float(r23["rmse_ci_hi"] - r23["rmse"]))

    ax2.bar(x2 - w2, j21_v, w2, yerr=[j21_lo, j21_hi], capsize=2.5,
            color="#94A3B8", edgecolor="#334155", lw=0.6, error_kw={"lw": 0.9, "ecolor": "#334155"},
            label="JANAF XGB† (21D 无 $D_0/D_e$, 3×5 CV)")
    ax2.bar(x2, b21_v, w2, yerr=[b21_lo, b21_hi], capsize=2.5,
            color="#D97706", edgecolor="#78350F", lw=0.6, error_kw={"lw": 0.9, "ecolor": "#78350F"},
            label="Burcat XGB† (21D 无 $D_0/D_e$ 主口径)")
    ax2.bar(x2 + w2, b23_v, w2, yerr=[b23_lo, b23_hi], capsize=2.5,
            color="#DDD6FE", edgecolor="#5B21B6", lw=0.6, error_kw={"lw": 0.9, "ecolor": "#5B21B6"},
            label="Burcat XGB† (23D 含 $D_0/D_e$ 敏感性)")

    for i, t in enumerate(t_f):
        fmt = "{:.2f}" if t == "logKf" else "{:.1f}"
        ax2.text(x2[i] - w2, j21_v[i] + j21_hi[i] + (0.9 if t == "logKf" else 12.0),
                 fmt.format(j21_v[i]), ha="center", va="bottom", fontsize=7.0, color="#334155")
        ax2.text(x2[i], (b21_v[i] + b21_hi[i]) * 1.07,
                 f"{fmt.format(b21_v[i])}\n({b21_v[i]/j21_v[i]:.2f}×)",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#92400E")
        ax2.text(x2[i] + w2, (b23_v[i] + b23_hi[i]) * 1.05,
                 fmt.format(b23_v[i]), ha="center", va="bottom", fontsize=7.0, color="#5B21B6")

    ax2.set_yscale("log")
    ax2.set_ylim(5, 850)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbl_f, fontsize=9.0)
    ax2.set_ylabel("测试集 RMSE（对数坐标，95% 聚类 CI）", fontsize=9.5)
    ax2.set_title("(b) 三项生成量 (XGB†)：21D 无泄漏主口径 vs 23D 含 $D_0/D_e$",
                  fontsize=9.8, fontweight="bold", pad=8)
    ax2.legend(frameon=True, facecolor="white", fontsize=7.5, loc="upper right")
    ax2.grid(axis="y", ls="--", alpha=0.35, which="both")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        out = EXT / f"fig_external_burcat40_comparison.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved updated {EXT / 'fig_external_burcat40_comparison.pdf'} & .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
