#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成第 3 轮精简重构后正文 6 张主图（RQ1–RQ3 主线 + 空间叠加 + 部署诊断）。

主图清单（同步输出 PNG 350 dpi 与矢量 PDF 至 Paper/20261212/figures 及 outputs_split3/revision_figures）：
  1. fig01_workflow_panorama.pdf/.png      — 工作流 + 数据审计 + 四协议 + 跨库验证全景（合图 1+2）
  2. fig02_chemical_space_burcat.pdf/.png  — JANAF-159 化学空间 + Burcat-40 (37 同元素 + 3 Ge) 叠加（升主图）
  3. fig03_rq1_protocols_perm.pdf/.png     — RQ1：协议放大倍数 (N5 聚类 CI) + 排秩斜率 (ρ+CI, N6) + 块置换
  4. fig04_rq2_physics_injection.pdf/.png  — RQ2：Δ-ML 增益 + 奇偶 g0 物理溯源 + 五模式消融 + 伪偏移量级
  5. fig05_rq3_burcat_stratified.pdf/.png  — RQ3：Burcat-40 全四模型 + ★1 来源分层增益 + Item 6 双库残差 + A–E 破局
  6. fig06_deployment_diagnostics.pdf/.png — 部署边界：温区盲区选模反转 + 保形异质性 + 风险-覆盖 + AD 判定图
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import config as C, diagnostics, feature_builder  # noqa: E402
from triatomic_thermo.data_splitter import (  # noqa: E402
    molecule_holdout_three_way,
    random_holdout,
    temperature_train_val_test,
)

DEFAULT_OUT_DIRS = [
    C.OUT_SPLIT3 / "revision_figures",
    C.OUT_SPLIT3 / "figures",
    Path(r"E:\重要备份\A石晋豪\研究生\科研论文产出\Paper\20261212\figures"),
]

PAL = {
    "blue": "#3B75AF",
    "teal": "#2A9D8F",
    "orange": "#E76F51",
    "amber": "#E9C46A",
    "purple": "#7B68A6",
    "slate": "#4A5568",
    "red": "#C44536",
    "gray": "#94A3B8",
    "gold": "#F59E0B",
    "dark": "#0F172A",
}

MODEL_PAL = {
    "random_forest": "#3B75AF",
    "gradient_boosting": "#2A9D8F",
    "xgboost": "#7B68A6",
    "neural_network": "#C44536",
}
MODEL_LAB = {
    "random_forest": "RF",
    "gradient_boosting": "HGB",
    "xgboost": "XGB",
    "neural_network": "NN",
}
TGT_TEX = {
    "Cp": r"$C_p$",
    "S": r"$S^\circ$",
    "-[G-H(Tr)]/T": r"$\Phi$",
    "H-H(Tr)": r"$\Delta H$",
    "fH": r"$\Delta_f H$",
    "fG": r"$\Delta_f G$",
    "logKf": r"$\lg K_f$",
}
FAM_CN = {
    "metal halide": "金属卤化物",
    "metal oxide": "金属氧化物",
    "halide": "非金属卤化物",
    "oxide": "非金属氧化物",
    "nitride": "氮化物",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
    })


def clean_ax(ax: plt.Axes, grid: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid in ("x", "y", "both"):
        ax.grid(axis=grid, ls="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)


def fmt_formula(s: str) -> str:
    base = str(s).split("_")[0]
    out = re.sub(r"(\d+)", r"$_{\1}$", base)
    return out + ("*" if "_2" in str(s) else "")


def save_both(fig: plt.Figure, stem: str, out_dirs: list[Path]) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=350, bbox_inches="tight")
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [round3-fig] saved {stem}.pdf/.png", flush=True)


# ------------------------------------------------------------------ Fig 1: Workflow & Audit Panorama
def make_fig01_workflow_panorama(out_dirs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 6.1))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 6.1)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, body, title_fs=9.0, body_fs=7.3):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
                           facecolor=fc, edgecolor=ec, linewidth=1.45)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=ec)
        ax.text(x + 0.08, y + h - 0.44, body, ha="left", va="top",
                fontsize=body_fs, color="#1E293B", linespacing=1.38)

    # Top row: Data & Audit -> Physics Layer & Formation Strategy -> External Burcat-40
    box(0.15, 4.45, 3.45, 1.48, "#EFF6FF", "#2B6CB0",
        "1. 内部基准：NIST-JANAF 三原子表",
        "• 159 分子 × 64 温点 = 10176 → 清洗后 10127 行\n"
        "• 常数分层：94 光谱定值（主）vs 65 估算（敏）\n"
        "• 23 维输入（D0/De 源于书目光谱与热化学常数）",
        body_fs=7.4)

    box(3.85, 4.45, 3.55, 1.48, "#ECFDF5", "#2A9D8F",
        "2. RQ2 物理知识层设计（Δ-ML）",
        "• 4 曲线 (Cp, S°, Φ, ΔH)：闭式 RRHO 基线 y = b + g\n"
        "• 简并度阶梯：g0=1 → 奇偶 g0_par → g0_true + 壳层\n"
        "• 3 生成量 (fH, fG, logKf)：21 维无 D0/De 为主评估",
        body_fs=7.4)

    box(7.65, 4.45, 3.40, 1.48, "#FFF1F2", "#C44536",
        "3. 独立外部验证：Burcat-40 (零重拟合)",
        "• 40 非 JANAF 气相分子（2470 行，0/40 化学计量重叠）\n"
        "• 37 同元素 + 3 未见 Ge；23 近纯 RRHO vs 17 含修正\n"
        "• JANAF-159 全训直推：仅测一次，零外部选模",
        body_fs=7.3)

    # Middle row: 4 Protocols (RQ1)
    protos = [
        (0.15, 2.22, 2.55, 1.72, "#F0F9FF", "#0284C7",
         "① 随机 8:2 (插值上界)",
         "• 行级切分 (80% 训 / 20% 测)\n• 同一分子跨训/测两段\n• 5 轮重复，内切 15% 选模\n• 掩盖泛化鸿沟的对照下界"),
        (2.90, 2.22, 2.70, 1.72, "#F5F3FF", "#6D28D9",
         "② 5×5 重复分组嵌套 CV",
         "• 按分子整组切分 (~127 / ~32)\n• 内层 3 折分组 × 30 组无截断\n• 25 外层折汇总 + CV+ 保形\n• 跨分子主尺度 & 预锁定模型族"),
        (5.80, 2.22, 2.55, 1.72, "#FEFCE8", "#B45309",
         "③ 分子外推三段 (70/15/15)",
         "• 111 / 24 / 24 分子零重叠\n• 验证段：调参与同模型保形校准\n• 五模式注入与 2×2 方法对标\n• 测试段：适用域判定图"),
        (8.55, 2.22, 2.50, 1.72, "#FFF7ED", "#C2410C",
         "④ 温区外推三段 (<3k/<5k/≥5k)",
         "• <3000 K 训 / 3–5k 验 / ≥5000 K 测\n• 严格不重拟合 vs <5000 K 重拟合\n• 159 分子聚类 Bootstrap 95% CI\n• 揭示温区盲区与选模反转"),
    ]
    for x, y, w, h, fc, ec, title, body in protos:
        box(x, y, w, h, fc, ec, title, body, title_fs=8.8, body_fs=7.5)

    # Bottom verification bar
    p_bot = FancyBboxPatch((0.15, 0.22), 10.90, 1.50, boxstyle="round,pad=0.05,rounding_size=0.10",
                           facecolor="#F8FAFC", edgecolor="#475569", linewidth=1.3)
    ax.add_patch(p_bot)
    ax.text(5.60, 1.58, "统计严谨性与方法学对标基准（RQ1–RQ3 全链路贯穿）",
            ha="center", va="top", fontsize=9.2, fontweight="bold", color="#334155")
    ax.text(0.32, 1.24,
            "• 统计独立性 (N5/N6)：温区误差 CI 按分子 Bootstrap (B=1000)，放大倍数用正态近似；159 分子块置换检验 (10,000 次) 避免 64× 行级伪重复。\n"
            "• 同口径对标 (N8/N10)：3×5 折交叉验证比较 3 物理基线 + 2 经典热化学 + 2×2 析因 (23D/34D × Ridge/XGB) + MT-TCNN/Stacking；CN2 5 轮去重。\n"
            "• 跨库配方分层与移植性 (N3)：按 G3B3/近纯 RRHO vs 含修正分层区分“族内记忆”与“两库配方差异”；183 双原子同源表复核移入 SI。",
            ha="left", va="top", fontsize=7.8, color="#1E293B", linespacing=1.42)

    arr = dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color="#475569", lw=1.4)
    ax.annotate("", xy=(3.82, 5.19), xytext=(3.62, 5.19), arrowprops=arr)
    ax.annotate("", xy=(7.62, 5.19), xytext=(7.42, 5.19),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color="#C44536", lw=1.4, ls="--"))
    for tx in (1.42, 4.25, 7.08, 9.80):
        ax.annotate("", xy=(tx, 3.97), xytext=(5.60, 4.43),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.24", color="#64748B", lw=1.15))
        ax.annotate("", xy=(tx, 1.75), xytext=(tx, 2.20),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.24", color="#64748B", lw=1.1))

    save_both(fig, "fig01_workflow_panorama", out_dirs)


# ------------------------------------------------------------------ Fig 2: Chemical Space + Burcat-40 Overlay
def make_fig02_chemical_space_burcat(df_janaf: pd.DataFrame, out_dirs: list[Path]) -> None:
    df_burcat = pd.read_csv(ROOT / "data" / "processed" / "burcat_external.csv", encoding="utf-8-sig")
    b_prov = pd.read_csv(ROOT / "data" / "processed" / "burcat_external_provenance.csv", encoding="utf-8-sig")
    seen_map = b_prov.set_index("molecule")["in_janaf_elements"].astype(bool).to_dict()

    meta = diagnostics.molecule_meta(df_janaf).set_index("molecule")
    mols_j = df_janaf.drop_duplicates("molecule").set_index("molecule")
    mols_b = df_burcat.drop_duplicates("molecule").set_index("molecule")
    feat_22 = list(C.RAW_SPECTRAL_COLUMNS)

    Xj = mols_j[feat_22].astype(float).fillna(mols_j[feat_22].median())
    Xb = mols_b[feat_22].astype(float).fillna(mols_j[feat_22].median())
    sc_pca = StandardScaler().fit(Xj)
    pca = PCA(n_components=2, random_state=42).fit(sc_pca.transform(Xj))
    cj = pca.transform(sc_pca.transform(Xj))
    cb = pca.transform(sc_pca.transform(Xb))

    tr_m, va_m, te_m = molecule_holdout_three_way(df_janaf["molecule"].to_numpy())
    tr_set = set(df_janaf.iloc[tr_m]["molecule"])
    va_set = set(df_janaf.iloc[va_m]["molecule"])
    te_set = set(df_janaf.iloc[te_m]["molecule"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4),
                                   gridspec_kw=dict(width_ratios=[1.30, 1.0], wspace=0.26))

    # Panel (a): PCA with JANAF + Burcat-40 (seen vs unseen Ge)
    fams = meta.loc[mols_j.index, "family"].to_numpy()
    top_fams = ["metal halide", "metal oxide", "halide", "oxide", "nitride"]
    fam_colors = {
        "metal halide": PAL["blue"], "metal oxide": PAL["orange"],
        "halide": PAL["teal"], "oxide": PAL["purple"],
        "nitride": PAL["amber"], "other": PAL["gray"],
    }
    split_mk = {"train": ("o", 24, 0.55), "val": ("s", 30, 0.80), "test": ("^", 42, 0.90)}
    for i, m in enumerate(mols_j.index):
        fk = fams[i] if fams[i] in top_fams else "other"
        sp = "train" if m in tr_set else ("val" if m in va_set else "test")
        mk, sz, al = split_mk[sp]
        ax1.scatter(cj[i, 0], cj[i, 1], c=fam_colors[fk], marker=mk, s=sz, alpha=al,
                    edgecolors="#0F172A" if sp == "test" else "white", lw=0.7 if sp == "test" else 0.35, zorder=2)

    seen_idx = [i for i, m in enumerate(mols_b.index) if seen_map.get(m, True)]
    ge_idx = [i for i, m in enumerate(mols_b.index) if not seen_map.get(m, True)]
    ax1.scatter(cb[seen_idx, 0], cb[seen_idx, 1], c=PAL["gold"], marker="D", s=42, alpha=0.92,
                edgecolors="#0F172A", lw=0.75, zorder=5, label="Burcat 同元素 (37)")
    ax1.scatter(cb[ge_idx, 0], cb[ge_idx, 1], c="#DC2626", marker="*", s=165, alpha=1.0,
                edgecolors="#0F172A", lw=0.75, zorder=6, label="Burcat 未见 Ge (3)")
    for i in ge_idx:
        mol_name = str(mols_b.index[i])
        ax1.annotate(fmt_formula(mol_name), xy=(cb[i, 0], cb[i, 1]),
                     xytext=(7, 5 if "Cl" in mol_name else -12),
                     textcoords="offset points", fontsize=7.6, fontweight="bold", color="#B91C1C",
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))

    ax1.set_xlabel(f"主成分 PC1（解释方差 {pca.explained_variance_ratio_[0]*100:.1f}%）")
    ax1.set_ylabel(f"主成分 PC2（解释方差 {pca.explained_variance_ratio_[1]*100:.1f}%）")
    ax1.set_title("(a) 22 维化学空间 PCA：JANAF-159 与外部 Burcat-40 分布偏移", loc="left", fontweight="bold")
    clean_ax(ax1, "both")

    h_fam = [mpatches.Patch(color=fam_colors[k], label=FAM_CN[k]) for k in top_fams] + [
        mpatches.Patch(color=PAL["gray"], label="其他/极小族")
    ]
    h_ext = [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=PAL["gold"],
                   markeredgecolor="#0F172A", markersize=6.2, label="Burcat 同元素 (37)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#DC2626",
                   markeredgecolor="#0F172A", markersize=9.5, label="Burcat 未见 Ge (3)"),
    ]
    leg1 = ax1.legend(handles=h_fam, loc="upper right", fontsize=6.8, frameon=True,
                      framealpha=0.9, title="JANAF 化学族", title_fontsize=7.0)
    ax1.add_artist(leg1)
    ax1.legend(handles=h_ext, loc="lower right", fontsize=7.0, frameon=True, framealpha=0.92,
               title="外部验证集叠加", title_fontsize=7.2)

    # Panel (b): 5-NN Euclidean distance distributions
    X_j_df, _ = feature_builder.build_matrix(df_janaf)
    X_med = X_j_df.median()
    X_all = X_j_df.fillna(X_med).to_numpy(float)
    Xb_23, _ = feature_builder.build_matrix(df_burcat)
    Xb_23 = Xb_23.fillna(X_med).to_numpy(float)

    tr_r, te_r = random_holdout(len(df_janaf))
    tr_t, _, te_t = temperature_train_val_test(df_janaf["T/K"].to_numpy(float))

    for lab, tr_i, te_mat, col in (
        ("随机 8:2", tr_r, X_all[te_r], PAL["teal"]),
        ("整分子三段 (24 测)", tr_m, X_all[te_m], PAL["blue"]),
        ("温区外推 (≥5000 K)", tr_t, X_all[te_t], PAL["orange"]),
    ):
        sc = StandardScaler().fit(X_all[tr_i])
        nn = NearestNeighbors(n_neighbors=5).fit(sc.transform(X_all[tr_i]))
        dm = nn.kneighbors(sc.transform(te_mat))[0].mean(axis=1)
        ax2.hist(dm, bins=28, density=True, alpha=0.30, color=col, edgecolor=col, lw=0.8,
                 label=f"{lab} (中位={np.median(dm):.2f})")
        ax2.axvline(np.median(dm), color=col, ls="--", lw=1.15)

    sc_full = StandardScaler().fit(X_all)
    nn_full = NearestNeighbors(n_neighbors=5).fit(sc_full.transform(X_all))
    d_burcat = nn_full.kneighbors(sc_full.transform(Xb_23))[0].mean(axis=1)
    is_seen_row = df_burcat["molecule"].map(seen_map).fillna(False).to_numpy(bool)
    ax2.hist(d_burcat[is_seen_row], bins=24, density=True, alpha=0.32, color=PAL["gold"], edgecolor="#B45309",
             lw=0.9, label=f"Burcat 同元素 (中位={np.median(d_burcat[is_seen_row]):.2f})")
    ax2.axvline(np.median(d_burcat[is_seen_row]), color="#B45309", ls="-.", lw=1.3)
    ge_med = float(np.median(d_burcat[~is_seen_row]))
    ax2.axvline(ge_med, color="#DC2626", ls="-", lw=1.8, label=f"Burcat 未见 Ge (中位={ge_med:.2f})")

    ax2.set_xlabel("测试行到 JANAF 训练集的 5-NN 标准化欧氏距离")
    ax2.set_ylabel("概率密度")
    ax2.set_title("(b) 跨协议与跨库测试样本近邻距离分布", loc="left", fontweight="bold")
    ax2.set_xlim(0, 7.8)
    ax2.legend(loc="upper right", fontsize=6.7, frameon=True, framealpha=0.92)
    clean_ax(ax2, "y")

    save_both(fig, "fig02_chemical_space_burcat", out_dirs)


# ------------------------------------------------------------------ Fig 3: RQ1 Protocols, Ranks (N5+N6) & Block Perm
def make_fig03_rq1_protocols_perm(out_dirs: list[Path]) -> None:
    m1 = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "four_protocols" / "four_protocols_matched_5rep.csv").set_index("target")
    sp_df = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "four_protocols" / "cross_protocol_spearman_ci.csv")
    r82 = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "four_protocols" / "random82_repeated.csv")
    ncv = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "nested_cv_summary.csv")
    tdr = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "temperature_dual" / "temperature_dual_raw.csv")
    folds = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "nested_cv_folds.csv")
    mbp = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "molecule_block_permutation.csv")

    t_ord = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf"]
    t_lbl = [TGT_TEX[t] for t in t_ord]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), gridspec_kw=dict(hspace=0.36, wspace=0.25))
    (ax1, ax2), (ax3, ax4) = axes

    # Panel (a): Amplification ratio with CI (incl. N5 cluster CI propagated for Temp Strict)
    x = np.arange(len(t_ord))
    w = 0.36
    rat_n = [float(m1.loc[t, "ratio_nested_over_random_5rep"]) for t in t_ord]
    elo_n = [float(m1.loc[t, "ratio_nested_over_random_5rep"] - m1.loc[t, "ratio_ci_lo"]) for t in t_ord]
    ehi_n = [float(m1.loc[t, "ratio_ci_hi"] - m1.loc[t, "ratio_nested_over_random_5rep"]) for t in t_ord]

    use_cluster = "temp_strict_cluster_rmse" in m1.columns
    if use_cluster:
        rat_t = [float(m1.loc[t, "temp_strict_cluster_rmse"] / m1.loc[t, "random_5rep_mean"]) for t in t_ord]
        elo_t = [float((m1.loc[t, "temp_strict_cluster_rmse"] - m1.loc[t, "temp_strict_cluster_ci_lo"]) / m1.loc[t, "random_5rep_mean"]) for t in t_ord]
        ehi_t = [float((m1.loc[t, "temp_strict_cluster_ci_hi"] - m1.loc[t, "temp_strict_cluster_rmse"]) / m1.loc[t, "random_5rep_mean"]) for t in t_ord]
    else:
        rat_t = [float(m1.loc[t, "temp_strict_5seed_mean"] / m1.loc[t, "random_5rep_mean"]) for t in t_ord]
        elo_t = ehi_t = [0.0] * len(t_ord)

    ax1.bar(x - w / 2, rat_n, w, yerr=[elo_n, ehi_n], capsize=2.8, error_kw={"lw": 0.9, "ecolor": "#333"},
            color="#B8A9C9", edgecolor="#334155", lw=0.7, label="5×5 嵌套 / 随机 8:2 [95% CI]")
    ax1.bar(x + w / 2, rat_t, w, yerr=[elo_t, ehi_t], capsize=2.8, error_kw={"lw": 0.9, "ecolor": "#333"},
            color="#FFAAA5", edgecolor="#334155", lw=0.7, label="温区严格 (<3k K) / 随机 8:2 [159 分子聚类 CI]")
    ax1.axhline(1.0, color="#64748B", ls="--", lw=0.9)
    for i in range(len(t_ord)):
        ax1.text(x[i] - w / 2, rat_n[i] + ehi_n[i] + 0.4, f"{rat_n[i]:.1f}×", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax1.text(x[i] + w / 2, rat_t[i] + ehi_t[i] + 0.4, f"{rat_t[i]:.1f}×", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_lbl, fontsize=8.8)
    ax1.set_ylabel("相对随机 8:2 的 RMSE 放大倍数")
    ax1.set_ylim(0, max(max(rat_n) + max(ehi_n), max(rat_t) + max(ehi_t)) * 1.18)
    ax1.set_title("(a) 协议主导误差量级（相对随机 8:2 放大倍数）", loc="left", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True)
    clean_ax(ax1, "y")

    # Panel (b): 4-protocol mean rank slopegraph WITH Spearman rho [95% CI] & p (N5/N6)
    m_keys = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
    r82_m = r82.groupby(["target", "model"])["rmse"].mean().reset_index()
    r82_m["r"] = r82_m.groupby("target")["rmse"].rank()
    ncv_m = ncv[ncv["model"].isin(m_keys)][["target", "model", "rmse_rep_mean"]].copy()
    ncv_m["r"] = ncv_m.groupby("target")["rmse_rep_mean"].rank()
    ts_m = tdr[tdr["regime"] == "strict_lt3000K"].groupby(["target", "model"])["rmse"].mean().reset_index()
    ts_m["r"] = ts_m.groupby("target")["rmse"].rank()
    tr_m = tdr[tdr["regime"] == "refit_lt5000K"].groupby(["target", "model"])["rmse"].mean().reset_index()
    tr_m["r"] = tr_m.groupby("target")["rmse"].rank()

    xp = np.arange(4)
    ys_mat = {}
    for mk in m_keys:
        ys_mat[mk] = [
            float(r82_m[r82_m["model"] == mk]["r"].mean()),
            float(ncv_m[ncv_m["model"] == mk]["r"].mean()),
            float(ts_m[ts_m["model"] == mk]["r"].mean()),
            float(tr_m[tr_m["model"] == mk]["r"].mean()),
        ]
        ax2.plot(xp, ys_mat[mk], marker="o", lw=2.1, ms=6.2, color=MODEL_PAL[mk], label=MODEL_LAB[mk])
    for xi in range(4):
        col_vals = sorted([(ys_mat[mk][xi], mk) for mk in m_keys], key=lambda t: t[0])
        # Stagger close points above/below cleanly so rank labels never collide
        placed_y: list[float] = []
        for idx_r, (yi, mk) in enumerate(col_vals):
            prefer = -0.17 if idx_r in (0, 2) else 0.22
            ty = yi + prefer
            for py_old in placed_y:
                if abs(ty - py_old) < 0.24:
                    ty = py_old + 0.26 if ty >= py_old else py_old - 0.26
            placed_y.append(ty)
            ax2.text(xi + (0.09 if idx_r % 2 == 1 else -0.09), ty, f"{yi:.2f}",
                     ha="center", va="center", fontsize=7.2, fontweight="bold", color=MODEL_PAL[mk])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.35, 3.45)
    ax2.set_ylim(4.45, 0.45)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(["随机 8:2", "5×5 嵌套", "温区严格\n(<3000 K)", "温区重拟合\n(<5000 K)"], fontsize=8.3)
    ax2.set_ylabel("跨 7 目标平均名次（1=最优）")
    ax2.set_title("(b) 跨协议平均模型名次：跨分子保留、温区近似打平", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, ncol=4)
    clean_ax(ax2, "y")

    def _sp_str(p_name: str, lbl: str) -> str:
        r = sp_df[sp_df["pair"] == p_name]
        if r.empty:
            return ""
        rr = r.iloc[0]
        return f"{lbl}: ρ={rr['spearman_rho']:+.2f} [{rr['ci_lo']:+.2f},{rr['ci_hi']:+.2f}] (p={rr['spearman_p']:.2g})"

    box_txt = " | ".join(filter(None, [
        _sp_str("Random82_5rep vs Nested_5x5", "随机-嵌套"),
        _sp_str("Nested_5x5 vs TempStrict_5seed", "嵌套-严格"),
    ]))
    ax2.text(0.50, 0.03, box_txt, transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.7,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))

    # Panel (c): 25-fold relative RMSE across 5 algebraically independent targets
    t5 = ["Cp", "S", "H-H(Tr)", "fH", "fG"]
    sub_f = folds[folds["model"].isin(m_keys) & folds["target"].isin(t5)].copy()
    sub_f["rel_rmse"] = sub_f["rmse"] / sub_f.groupby(["target", "repeat", "fold"])["rmse"].transform("mean")
    pos_b = np.arange(len(t5))
    offs = [-0.27, -0.09, 0.09, 0.27]
    for mi, mk in enumerate(m_keys):
        dat = [sub_f[(sub_f["target"] == t) & (sub_f["model"] == mk)]["rel_rmse"].to_numpy() for t in t5]
        ax3.boxplot(dat, positions=pos_b + offs[mi], widths=0.15, patch_artist=True, showfliers=False,
                    boxprops=dict(facecolor=MODEL_PAL[mk], edgecolor="#333", lw=0.7, alpha=0.8),
                    medianprops=dict(color="#111", lw=1.1),
                    whiskerprops=dict(color="#555", lw=0.7), capprops=dict(color="#555", lw=0.7))
        ax3.plot([], [], color=MODEL_PAL[mk], lw=5, label=MODEL_LAB[mk])
    ax3.axhline(1.0, color="#64748B", ls="--", lw=0.8)
    ax3.set_xticks(pos_b)
    ax3.set_xticklabels([TGT_TEX[t] for t in t5], fontsize=8.8)
    ax3.set_ylabel("25 折相对 RMSE（比四模型均值）")
    ax3.set_ylim(0.60, 1.58)
    ax3.set_title("(c) 5×5 嵌套 25 折跨五独立目标模型族分布高度重叠", loc="left", fontweight="bold")
    ax3.legend(loc="upper center", fontsize=7.6, frameon=True, ncol=4)
    clean_ax(ax3, "y")

    # Panel (d): 159-molecule block permutation pairwise Holm CI
    p5_sub = mbp[mbp["scope"] == "independent_5targets"].sort_values("diff_a_minus_b").reset_index(drop=True)
    p_omni = float(p5_sub["omnibus_p_perm"].iloc[0])
    for i, r in p5_sub.iterrows():
        col = PAL["red"] if r["p_perm_holm"] < 0.05 else "#475569"
        ax4.errorbar(r["diff_a_minus_b"], i,
                     xerr=[[r["diff_a_minus_b"] - r["ci_lo"]], [r["ci_hi"] - r["diff_a_minus_b"]]],
                     fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3.5, markersize=5.2)
        ax4.text(0.82, i, f"p_raw={r['p_perm_raw']:.3f}, p_Holm={r['p_perm_holm']:.3f}",
                 va="center", ha="right", fontsize=7.2, color="#1E293B")
    ax4.axvline(0.0, color="#64748B", ls="--", lw=1.0)
    ax4.set_yticks(range(len(p5_sub)))
    ax4.set_yticklabels([f"{r['model_a']} − {r['model_b']}" for _, r in p5_sub.iterrows()], fontsize=8.4)
    ax4.set_xlim(-0.46, 0.86)
    ax4.set_xlabel(r"159 分子块平均名次差 $\Delta\bar{R}$ [95% CI]（负=前者优）")
    ax4.set_title(f"(d) 159 分子块置换检验（全局 p={p_omni:.4f}，两两 Holm 校正均不显著）", loc="left", fontweight="bold")
    clean_ax(ax4, "x")

    save_both(fig, "fig03_rq1_protocols_perm", out_dirs)


# ------------------------------------------------------------------ Fig 4: RQ2 Physics Layer & Pseudo-Offset
def make_fig04_rq2_physics_injection(out_dirs: list[Path]) -> None:
    b_m = pd.read_csv(C.METRIC_DIR_3 / "ml_vs_baseline_molecule3.csv").set_index("target")
    b_t = pd.read_csv(C.METRIC_DIR_3 / "ml_vs_baseline_temperature3.csv").set_index("target")
    shell_T = pd.read_csv(C.OUT_SPLIT3 / "public_benchmarks" / "leakage_curation" / "baseline_residual_vs_T_by_shell.csv")
    agg_all = pd.read_csv(C.OUT_SPLIT3 / "ablation_injection_multibase" / "injection_multibase_summary.csv")
    pss = pd.read_csv(C.OUT_SPLIT3 / "ablation_injection" / "pseudo_offset_summary.csv")
    pss["ratio"] = pss["rms_b_minus_F"] / pss["rms_y_minus_b"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), gridspec_kw=dict(hspace=0.36, wspace=0.26))
    (ax1, ax2), (ax3, ax4) = axes

    # (a) Δ-ML gain vs L0
    targets = list(C.TARGET_ORDER)
    x = np.arange(len(targets))
    w = 0.36
    b1 = ax1.bar(x - w / 2, b_m.reindex(targets)["rmse_reduction_pct"], width=w, color=PAL["blue"], alpha=0.88,
                 label="分子三段 (4 曲线 Δ-ML)")
    b2 = ax1.bar(x + w / 2, b_t.reindex(targets)["rmse_reduction_pct"], width=w, color=PAL["orange"], alpha=0.88,
                 label="温区三段 (含 L0 高温失效)")
    for bars in (b1, b2):
        for bar in bars:
            v = float(bar.get_height())
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8)
    ax1.axhline(0, color="#0F172A", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([TGT_TEX[t] for t in targets], fontsize=8.5)
    ax1.set_ylim(-5, 125)
    ax1.set_ylabel("相对基线 $L_0$ 的 RMSE 降幅 / %")
    ax1.set_title("(a) RRHO 残差学习对 4 曲线的一致正增益", loc="left", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True)
    clean_ax(ax1, "y")

    # (b) Entropy residual physical origin (odd vs even electrons + parity g0)
    odd = shell_T[shell_T["shell_group"] == "odd_electron_open_shell"].sort_values("T_K")
    even = shell_T[shell_T["shell_group"] == "even_electron"].sort_values("T_K")
    ax2.plot(odd["T_K"], odd["dS_g0eq1_mean"], color=PAL["red"], lw=2.0, label="奇数电子 (43 分子, g0=1)")
    ax2.plot(odd["T_K"], odd["dS_parity_mean"], color=PAL["teal"], lw=2.0, ls="--", label="奇数电子 (+ R ln 2 零泄漏修正)")
    ax2.plot(even["T_K"], even["dS_g0eq1_mean"], color=PAL["blue"], lw=1.8, label="偶数电子 (116 分子, g0=1)")
    ax2.axhline(8.3144626 * np.log(2), color=PAL["red"], ls=":", lw=1.1, label=r"$R\ln 2 = 5.76\ \mathrm{J\cdot mol^{-1}\cdot K^{-1}}$")
    ax2.axhline(0.0, color="#64748B", lw=0.7)
    ax2.set_ylim(-0.3, 10.5)
    ax2.set_xlabel("温度 $T$ / K")
    ax2.set_ylabel(r"平均熵残差 $\overline{S - S_{\mathrm{RRHO}}}$")
    ax2.set_title("(b) 熵残差物理来源：缺失电子简并度 $R\\ln g_0$", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=6.8, frameon=True)
    clean_ax(ax2, "both")

    # (c) 5-mode ablation across RF & NN (both degrade when stacking!)
    curves = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
    modes = ["direct", "residual", "lnq_head", "lnq_head_tuned", "both"]
    mlabs = {"direct": "直接回归", "residual": "标签层 Δ-ML", "lnq_head": "输出层(固定)",
             "lnq_head_tuned": "输出层(调优)", "both": "双层叠加"}
    mcols = [PAL["gray"], PAL["blue"], PAL["teal"], PAL["purple"], PAL["orange"]]
    sub_rf = agg_all[(agg_all["base"] == "rf") & (agg_all["protocol"] == "molecule3")]
    sub_nn = agg_all[(agg_all["base"] == "nn") & (agg_all["protocol"] == "molecule3")]
    x4 = np.arange(len(curves))
    w5 = 0.155
    for j, (md, col) in enumerate(zip(modes, mcols)):
        vals, sds, nn_vals = [], [], []
        for t in curves:
            d0 = float(sub_rf[(sub_rf["target"] == t) & (sub_rf["mode"] == "direct")]["rmse_mean"].iloc[0])
            r = sub_rf[(sub_rf["target"] == t) & (sub_rf["mode"] == md)].iloc[0]
            vals.append(float(r["rmse_mean"]) / d0)
            sds.append(float(r["rmse_sd"]) / d0)
            if len(sub_nn):
                d0_n = float(sub_nn[(sub_nn["target"] == t) & (sub_nn["mode"] == "direct")]["rmse_mean"].iloc[0])
                rn = sub_nn[(sub_nn["target"] == t) & (sub_nn["mode"] == md)].iloc[0]
                nn_vals.append(float(rn["rmse_mean"]) / d0_n)
        ax3.bar(x4 + (j - 2) * w5, vals, yerr=sds, width=w5 * 0.9, color=col, alpha=0.88,
                capsize=1.8, error_kw=dict(lw=0.75, color="#1E293B"), label=mlabs[md])
        if nn_vals:
            ax3.scatter(x4 + (j - 2) * w5, nn_vals, marker="D", s=16, color="#0F172A", zorder=5,
                        label="NN 同口径比值" if j == 0 else None)
    ax3.axhline(1.0, color="#64748B", ls="--", lw=0.8)
    ax3.set_xticks(x4)
    ax3.set_xticklabels([TGT_TEX[t] for t in curves], fontsize=8.5)
    ax3.set_ylim(0, 1.48)
    ax3.set_ylabel("相对直接回归的 RMSE 比值（柱=RF, 菱形=NN）")
    ax3.set_title("(c) 五模式物理注入消融（树模型与 NN 均显示双层叠加退化）", loc="left", fontweight="bold")
    ax3.legend(loc="upper right", fontsize=6.6, frameon=True, ncol=2)
    clean_ax(ax3, "y")

    # (d) Pseudo-offset magnitude (STRICTLY titled 伪偏移量级 per critique!)
    xs = np.arange(len(curves))
    for proto, plab, col, shift in (("molecule3", "整分子外推", PAL["blue"], -0.19),
                                    ("temperature3_strict3000", "温区严格外推", PAL["orange"], 0.19)):
        ratios = [float(pss[(pss["protocol"] == proto) & (pss["target"] == t)]["ratio"].iloc[0]) for t in curves]
        bars = ax4.bar(xs + shift, ratios, width=0.34, color=col, alpha=0.88, label=plab)
        for b, v in zip(bars, ratios):
            ax4.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{100 * v:.0f}%",
                     ha="center", va="bottom", fontsize=7.0, color="#1E293B")
    ax4.axhline(0.5, color=PAL["red"], ls=":", lw=1.0, label="50% 结构扰动警示线")
    ax4.set_xticks(xs)
    ax4.set_xticklabels([TGT_TEX[t] for t in curves], fontsize=8.5)
    ax4.set_ylim(0, 1.24)
    ax4.set_ylabel(r"伪偏移相对真实残差比值 $\mathrm{RMS}(b-\mathcal{F}) / \mathrm{RMS}(y-b)$")
    ax4.set_title("(d) 双层叠加伪偏移量级：63%–90% 目标能量被偏差淹没", loc="left", fontweight="bold")
    ax4.legend(loc="upper center", fontsize=6.9, frameon=True, ncol=3)
    clean_ax(ax4, "y")

    save_both(fig, "fig04_rq2_physics_injection", out_dirs)


# ------------------------------------------------------------------ Fig 5: RQ3 Burcat-40 Stratified, Dual-DB Residual & Breakthrough A-E
def make_fig05_rq3_burcat_stratified(out_dirs: list[Path]) -> None:
    ext_dir = C.OUT_SPLIT3 / "external_validation"
    strat = pd.read_csv(ext_dir / "burcat40_source_stratified.csv")
    dual = pd.read_csv(ext_dir / "dual_db_residual_vs_T.csv")
    bt_b = pd.read_csv(ext_dir / "breakthrough_control_burcat40.csv")
    bt_j = pd.read_csv(ext_dir / "breakthrough_control_janaf_5fold.csv")
    form = pd.read_csv(ext_dir / "burcat40_formation_no_d0de.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2), gridspec_kw=dict(hspace=0.38, wspace=0.25))
    (ax1, ax2), (ax3, ax4) = axes

    # (a) ★1 Burcat-40 stratified Δ-ML gain % vs L0 (Pre-specified family, g0=1 vs g0_par)
    strata_keys = ["all_40", "recipe_g3b3_10", "rrho_near_pure_lt0.25_23", "rrho_anharm_ge0.25_17", "unseen_Ge_3"]
    strata_lbl = ["全部 40\n分子", "G3B3 计算\n(n=10)", "近纯 RRHO\n<0.25 (23)", "含修正项\n≥0.25 (17)", "未见 Ge\n(n=3)"]
    curves = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
    x = np.arange(len(strata_keys))
    w = 0.18
    sub_g1 = strat[(strat["is_prespec_family"]) & (strat["g0_regime"] == "g1")]
    for j, (tgt, col) in enumerate(zip(curves, [PAL["blue"], PAL["teal"], PAL["purple"], PAL["orange"]])):
        gains, raw_g = [], []
        for sk in strata_keys:
            r = sub_g1[(sub_g1["target"] == tgt) & (sub_g1["stratum"] == sk)].iloc[0]
            g = float(r["gain_vs_l0_pct"])
            raw_g.append(g)
            gains.append(np.clip(g, -48.0, 32.0))
        bars = ax1.bar(x + (j - 1.5) * w, gains, w * 0.9, color=col, alpha=0.88, edgecolor="#333", lw=0.5,
                       label=TGT_TEX[tgt])
        for xi, b, gv in zip(x, bars, raw_g):
            if gv < -48.0:
                ax1.text(b.get_x() + b.get_width() / 2, -49.2, f"{gv:.0f}%", ha="center", va="top",
                         fontsize=5.3, rotation=90, color="#7F1D1D", fontweight="bold")
            elif gv > 2.5 and xi == 3:
                ax1.text(b.get_x() + b.get_width() / 2, gv + 1.0, f"+{gv:.0f}%", ha="center", va="bottom",
                         fontsize=5.6, color="#0F172A")
    for sep_x in (0.5, 1.5, 2.5, 3.5):
        ax1.axvline(sep_x, color="#CBD5E1", ls=":", lw=0.8)
    ax1.axhline(0.0, color="#0F172A", lw=1.0, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(strata_lbl, fontsize=7.6)
    ax1.set_ylim(-64, 34)
    ax1.set_ylabel(r"相对 $L_0$ 的 RMSE 技能增益 / % (负=劣于 $L_0$)")
    ax1.set_title("(a) Burcat-40 配方分层：纯 RRHO/Ge 失配，含修正显温和正增益 (★1)", loc="left", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.1, frameon=True, ncol=4)
    clean_ax(ax1, "y")

    # (b) Item 6 Dual-DB residual (y - L0) vs T curves: Cp and S
    series_cfg = [
        ("JANAF", "spectroscopic_94", "S_g1", PAL["red"], "-", "JANAF 光谱定值 94 ($S-S_{\\mathrm{RRHO}}$)"),
        ("JANAF", "estimated_65", "S_g1", PAL["orange"], "--", "JANAF 估算 65 ($S-S_{\\mathrm{RRHO}}$)"),
        ("Burcat", "near_pure_rrho_23", "S_g1", PAL["teal"], "-", "Burcat 近纯 RRHO 23 ($S-S_{\\mathrm{RRHO}}$)"),
        ("Burcat", "anharm_elec_17", "S_g1", PAL["purple"], "-.", "Burcat 含修正 17 ($S-S_{\\mathrm{RRHO}}$)"),
        ("Burcat", "unseen_Ge_3", "S_g1", "#DC2626", ":", "Burcat 未见 Ge 3 ($S-S_{\\mathrm{RRHO}}$)"),
    ]
    for db, st, met, col, ls, lab in series_cfg:
        s = dual[(dual["database"] == db) & (dual["stratum"] == st) & (dual["residual_metric"] == met)].sort_values("T_K")
        if len(s):
            ax2.plot(s["T_K"], s["median_diff"], color=col, ls=ls, lw=1.9, label=lab)
            if st in ("spectroscopic_94", "anharm_elec_17"):
                ax2.fill_between(s["T_K"], s["q25_diff"], s["q75_diff"], color=col, alpha=0.10)
    ax2.axhline(0.0, color="#64748B", lw=0.8)
    ax2.set_xlabel("温度 $T$ / K")
    ax2.set_ylabel(r"中位熵残差 $S^\circ - S_{\mathrm{RRHO}}(g_0=1)$ / $\mathrm{J\cdot mol^{-1}\cdot K^{-1}}$")
    ax2.set_title("(b) 两库 $y-L_0$ 残差结构对比（揭示跨库配方与电子态差异）", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.92)
    clean_ax(ax2, "both")

    # (c) Breakthrough Control A-E on S and Phi across JANAF-159 and Burcat-40
    cfgs = ["A_23D_RRHO_g1", "B_23D_RRHO_gpar", "C_23D_RRHO_gtrue", "D_27D_Shell_RRHO_gpar", "E_28D_Shell_RRHO_gtrue"]
    c_lbl = ["A\n($g_0=1$)", "B\n(奇偶 $g_0^{\\mathrm{par}}$)", "C\n(真实 $g_0$)", "D\n($g_0^{\\mathrm{par}}$+壳层)", "E\n($g_0$+壳层)"]
    xc = np.arange(len(cfgs))
    wc = 0.19
    for idx_s, (src_df, tgt, lab, col, off) in enumerate([
        (bt_j, "S", "JANAF $S^\\circ$ (预选 XGB)", PAL["blue"], -1.5 * wc),
        (bt_b, "S", "Burcat $S^\\circ$ (零重拟合)", PAL["teal"], -0.5 * wc),
        (bt_j, "-[G-H(Tr)]/T", "JANAF $\\Phi$ (预选 HGB)", PAL["purple"], 0.5 * wc),
        (bt_b, "-[G-H(Tr)]/T", "Burcat $\\Phi$ (零重拟合)", PAL["orange"], 1.5 * wc),
    ]):
        vals, elo, ehi = [], [], []
        for cf in cfgs:
            sub = src_df[(src_df["target"] == tgt) & (src_df["config"] == cf) & (src_df["is_prespecified"] == True)]
            r = sub.iloc[0]
            v = float(r["rmse"])
            vals.append(v)
            elo.append(max(0.0, v - float(r["rmse_ci_lo"])))
            ehi.append(max(0.0, float(r["rmse_ci_hi"]) - v))
        ax3.bar(xc + off, vals, wc * 0.9, yerr=[elo, ehi], capsize=1.8, error_kw={"lw": 0.7, "ecolor": "#333"},
                color=col, alpha=0.88, label=lab)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(c_lbl, fontsize=7.8)
    ax3.set_ylabel("测试 RMSE [95% CI] / $\\mathrm{J\\cdot mol^{-1}\\cdot K^{-1}}$")
    ax3.set_title("(c) 物理基线修正 (g0_par/g0_true) 跨库稳定迁移（A→E 对照）", loc="left", fontweight="bold")
    ax3.legend(loc="upper right", fontsize=6.7, frameon=True, ncol=2)
    clean_ax(ax3, "y")

    # (d) ★2 Formation targets: 21D leak-free vs 23D (with D0/De) on JANAF-159 & Burcat-40
    ftgts = ["fH", "fG", "logKf"]
    sub_fm = form[(form["hparam_regime"] == "nested_25fold_mode") & (form["is_prespec_family"] == True)]
    # Normalize ratio 21D / 23D and annotate exact physical RMSE values!
    bars_cfg = [
        ("janaf159_3x5cv", "23D_with_D0De", "JANAF 23D (含 D0/De)", PAL["blue"], -1.5 * wc),
        ("janaf159_3x5cv", "21D_no_D0De", "JANAF 21D (无 D0/De 主)", PAL["teal"], -0.5 * wc),
        ("burcat_all_40", "23D_with_D0De", "Burcat 23D (含泄漏 D0)", PAL["gray"], 0.5 * wc),
        ("burcat_all_40", "21D_no_D0De", "Burcat 21D (去泄漏 主)", PAL["red"], 1.5 * wc),
    ]
    xf = np.arange(len(ftgts))
    for ds_name, fs_name, lab, col, off in bars_cfg:
        vals, elo, ehi = [], [], []
        for t in ftgts:
            r = sub_fm[(sub_fm["eval_dataset"] == ds_name) & (sub_fm["feature_set"] == fs_name) & (sub_fm["target"] == t)].iloc[0]
            v = float(r["rmse"])
            vals.append(v)
            elo.append(max(0.0, v - float(r["rmse_ci_lo"])))
            ehi.append(max(0.0, float(r["rmse_ci_hi"]) - v))
        bars = ax4.bar(xf + off, vals, wc * 0.9, yerr=[elo, ehi], capsize=1.8, error_kw={"lw": 0.7, "ecolor": "#333"},
                       color=col, alpha=0.88, label=lab)
        for b, v in zip(bars, vals):
            lbl_y = v * (1.28 if off in (-0.5 * wc, 1.5 * wc) else 1.07)
            ax4.text(b.get_x() + b.get_width() / 2, lbl_y, f"{v:.1f}" if v >= 10 else f"{v:.2f}",
                     ha="center", va="bottom", fontsize=6.1, color="#0F172A",
                     bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.72))
    ax4.set_yscale("log")
    ax4.set_ylim(0.5, 2200)
    ax4.set_xticks(xf)
    ax4.set_xticklabels([TGT_TEX[t] for t in ftgts], fontsize=8.8)
    ax4.set_ylabel("测试 RMSE [95% CI]（对数坐标）")
    ax4.set_title("(d) 生成量去 D0/De 对照：外部集消除目标循环泄漏 (★2)", loc="left", fontweight="bold")
    ax4.legend(loc="upper right", fontsize=6.8, frameon=True, ncol=2)
    clean_ax(ax4, "y")

    save_both(fig, "fig05_rq3_burcat_stratified", out_dirs)


# ------------------------------------------------------------------ Fig 6: Deployment Diagnostics (Merged 2x2)
def make_fig06_deployment_diagnostics(df_janaf: pd.DataFrame, out_dirs: list[Path]) -> None:
    m_mol = pd.read_csv(C.METRIC_DIR_3 / "metrics_molecule3.csv")
    m_tmp = pd.read_csv(C.METRIC_DIR_3 / "metrics_temperature3.csv")
    rand_csv = C.OUT_SPLIT3 / "nested_cv" / "four_protocols" / "random82_repeated.csv"
    mcov = pd.read_csv(C.OUT_SPLIT3 / "uq" / "molecule3" / "per_molecule_coverage.csv")
    rej_m = pd.read_csv(C.OUT_SPLIT3 / "uq" / "molecule3" / "rejection_curves.csv")
    cm = pd.read_csv(C.OUT_SPLIT3 / "uq" / "molecule3" / "conformal_summary.csv")
    q90 = cm[np.isclose(cm["alpha"], 0.10)].set_index("target")["q"].to_dict()
    preds = pd.read_csv(C.PRED_DIR_3 / "predictions_molecule3_test_norefit.csv")
    best_m = pd.read_csv(C.METRIC_DIR_3 / "best_models_molecule3.csv").set_index("target")["model"].to_dict()

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), gridspec_kw=dict(hspace=0.35, wspace=0.25))
    (ax1, ax2), (ax3, ax4) = axes

    # (a) Val-to-test R2 gap (random vs molecule3 vs strict temp3)
    if rand_csv.exists():
        rd_raw = pd.read_csv(rand_csv)
        col_r = "val_r2" if "val_r2" in rd_raw.columns else "r2"
        rd = rd_raw.groupby(["target", "model"], as_index=False)[[col_r, "r2"]].mean()
        ax1.scatter(np.clip(rd[col_r], -1.2, 1.02), np.clip(rd["r2"], -1.2, 1.02),
                    c=PAL["teal"], marker="^", s=30, alpha=0.72, edgecolors="white", lw=0.4, label="随机 8:2")
    for df_m, lab, col, mk in ((m_mol, "分子外推三段", PAL["blue"], "o"),
                               (m_tmp, "温区严格 (<3000 K)", PAL["orange"], "s")):
        ax1.scatter(np.clip(df_m["val_r2"], -1.2, 1.02), np.clip(df_m["norefit_r2"], -1.2, 1.02),
                    c=col, marker=mk, s=36, alpha=0.84, edgecolors="white", lw=0.4, label=lab)
    ax1.plot([-1.1, 1.05], [-1.1, 1.05], color="#0F172A", ls="--", lw=1.0, label="$y=x$")
    lgk_t = m_tmp[(m_tmp["target"] == "logKf") & (m_tmp["model"] == "neural_network")]
    if len(lgk_t):
        vx, ty = float(lgk_t["val_r2"].iloc[0]), max(-1.12, float(lgk_t["norefit_r2"].iloc[0]))
        ax1.annotate(r"温区 $\lg K_f$ (NN 选模反转)", xy=(vx, ty), xytext=(vx - 0.58, ty - 0.22),
                     fontsize=7.3, color=PAL["red"], fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=0.9))
    ax1.set_xlim(-0.1, 1.04)
    ax1.set_ylim(-1.22, 1.04)
    ax1.set_xlabel("验证段 $R^2$")
    ax1.set_ylabel("测试段 $R^2$（截断至 −1.2）")
    ax1.set_title("(a) 温区重拟合盲区与选模反转（验证 $R^2$ 无法预警）", loc="left", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True)
    clean_ax(ax1, "both")

    # (b) Per-molecule 90% conformal coverage heterogeneity (24 test mols)
    targets = list(C.TARGET_ORDER)
    bp = ax2.boxplot([mcov[mcov["target"] == t]["coverage_90"].to_numpy(float) for t in targets],
                     patch_artist=True, widths=0.55, medianprops=dict(color="#0F172A", lw=1.3))
    for p in bp["boxes"]:
        p.set_facecolor(PAL["blue"])
        p.set_alpha(0.55)
    ax2.axhline(0.90, color=PAL["red"], ls="--", lw=1.1, label="名义 90%")
    ax2.set_xticks(range(1, len(targets) + 1))
    ax2.set_xticklabels([TGT_TEX[t] for t in targets], fontsize=8.3)
    ax2.set_ylim(-0.04, 1.08)
    ax2.set_ylabel("逐分子实测覆盖率 (24 测试分子)")
    ax2.set_title("(b) 边际 90% 保形覆盖掩盖尾部个体失效", loc="left", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.2, frameon=True)
    clean_ax(ax2, "y")

    # (c) OOD rejection risk-coverage curves
    for tgt, col in (("Cp", PAL["blue"]), ("S", PAL["teal"]), ("fH", PAL["orange"]), ("fG", PAL["red"])):
        sub_k = rej_m[(rej_m["target"] == tgt) & (rej_m["score"] == "ood_knn_log")].sort_values("coverage")
        sub_m = rej_m[(rej_m["target"] == tgt) & (rej_m["score"] == "ood_maha_log")].sort_values("coverage")
        if len(sub_k):
            ax3.plot(sub_k["coverage"], sub_k["rmse"] / float(sub_k.iloc[-1]["rmse"]),
                     color=col, lw=1.8, label=f"{TGT_TEX[tgt]} (5-NN)")
        if len(sub_m):
            ax3.plot(sub_m["coverage"], sub_m["rmse"] / float(sub_m.iloc[-1]["rmse"]),
                     color=col, lw=1.1, ls=":", alpha=0.8)
    ax3.axhline(1.0, color="#64748B", ls="--", lw=0.8)
    ax3.set_ylim(0.62, 1.38)
    ax3.set_xlabel("样本保留比例（向左 = 按 OOD 距离拒答）")
    ax3.set_ylabel("相对全集 RMSE（实线 5-NN / 虚线马氏）")
    ax3.set_title("(c) 分布外拒答风险—覆盖曲线（呈目标依赖性）", loc="left", fontweight="bold")
    ax3.legend(loc="upper right", fontsize=6.9, frameon=True, ncol=2)
    clean_ax(ax3, "both")

    # (d) AD decision map: z_5NN vs |e|/q90 across Cp and fH
    sp = pd.read_csv(C.METRIC_DIR_3 / "split_molecule3.csv")
    mols_u = df_janaf.drop_duplicates("molecule").merge(sp[["molecule", "split"]], on="molecule", how="inner")
    tr_m = mols_u[mols_u["split"] == "train"]
    te_m = mols_u[mols_u["split"] == "test"]
    feat22 = list(C.RAW_SPECTRAL_COLUMNS)
    Xtr = tr_m[feat22].to_numpy(float)
    Xte = te_m[feat22].to_numpy(float)
    mu, sd = Xtr.mean(0), np.where(Xtr.std(0) > 1e-12, Xtr.std(0), 1.0)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    from scipy.spatial.distance import cdist
    d_tr = np.sort(cdist(Ztr, Ztr), axis=1)[:, 1:6].mean(axis=1)
    d_te = np.sort(cdist(Zte, Ztr), axis=1)[:, :5].mean(axis=1)
    z_te = (d_te - d_tr.mean()) / d_tr.std()
    mol_ood = pd.DataFrame({"molecule": te_m["molecule"].to_numpy(), "knn_z": z_te})

    for tgt, mk, col, lab in (("Cp", "o", PAL["blue"], r"$C_p$"), ("S", "s", PAL["teal"], r"$S^\circ$"), ("fH", "^", PAL["orange"], r"$\Delta_f H$")):
        bm = best_m[tgt]
        p_t = preds[(preds["target"] == tgt) & (preds["model"] == bm)].copy()
        p_t["abs_err"] = (p_t["y_pred"] - p_t["y_true"]).abs()
        m_err = p_t.groupby("molecule", as_index=False)["abs_err"].mean()
        g = mol_ood.merge(m_err, on="molecule")
        g["err_ratio"] = g["abs_err"] / max(float(q90[tgt]), 1e-9)
        ax4.scatter(g["knn_z"], g["err_ratio"], marker=mk, c=col, s=38, alpha=0.82,
                    edgecolors="#0F172A", lw=0.5, label=lab)
        if tgt == "Cp":
            top2 = g.nlargest(2, "err_ratio").sort_values("knn_z")
            offsets = [(-18, -11), (6, 5)]
            for (_, r), (ox, oy) in zip(top2.iterrows(), offsets):
                ax4.annotate(fmt_formula(r["molecule"]), xy=(r["knn_z"], r["err_ratio"]),
                             xytext=(ox, oy), textcoords="offset points", fontsize=7.2, fontweight="bold",
                             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78))
    ax4.axhline(1.0, color=PAL["red"], ls="--", lw=1.1, label=r"$|e|/\hat{q}_{90}=1$")
    ax4.axvline(1.5, color=PAL["red"], ls="-.", lw=1.2, label=r"拒答线 $z_{\mathrm{5NN}}=1.5$")
    ax4.axhspan(0.0, 1.0, color="#ECFDF5", alpha=0.45, zorder=0)
    ax4.set_xlabel(r"标准化 5 近邻距离 $z_{\mathrm{5NN}}$（训练集均值/SD 标准化）")
    ax4.set_ylabel(r"逐分子平均误差 / $\hat{q}_{90}$")
    ax4.set_title("(d) 适用域二维判定图（24 测试分子，可操作拒答边界）", loc="left", fontweight="bold")
    ax4.legend(loc="upper left", fontsize=6.9, frameon=True, ncol=2)
    clean_ax(ax4, "both")

    save_both(fig, "fig06_deployment_diagnostics", out_dirs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", action="append", default=[])
    args = ap.parse_args()
    out_dirs = [Path(p) for p in args.out] if args.out else DEFAULT_OUT_DIRS

    setup_style()
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    print(f"生成 Round-3 精简正文 6 主图 → {[str(d) for d in out_dirs]}", flush=True)
    make_fig01_workflow_panorama(out_dirs)
    make_fig02_chemical_space_burcat(df, out_dirs)
    make_fig03_rq1_protocols_perm(out_dirs)
    make_fig04_rq2_physics_injection(out_dirs)
    make_fig05_rq3_burcat_stratified(out_dirs)
    make_fig06_deployment_diagnostics(df, out_dirs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
