#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 JCIM 大修版论文（正文 13 图 + SI 补充图）的统一出版级绘图脚本。

特点：
* 全部数值直接从 ``outputs_split3/`` 与 ``outputs/`` 实测 CSV 读取，零硬编码；
* 400 dpi PNG + 矢量 PDF 双输出，统一学术配色（Okabe–Ito/Tableau 低饱和度色盲友好）；
* 中文无衬线字体（Microsoft YaHei / SimHei），数学符号自动对齐，无字重叠；
* 同步输出至 ``Tr_moleculer_ml/outputs_split3/revision_figures/`` 与
  ``ML_G_20261215/Overleaf_Revised/figures/``（若通过 ``--out`` 指定）。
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

# 统一配色
PAL = {
    "blue": "#3B75AF",
    "teal": "#2A9D8F",
    "orange": "#E76F51",
    "amber": "#E9C46A",
    "purple": "#7B68A6",
    "slate": "#4A5568",
    "red": "#C44536",
    "gray": "#94A3B8",
    "light": "#E2E8F0",
    "bg": "#F8FAFC",
}

MODEL_PAL = {
    "random_forest": "#3B75AF",
    "gradient_boosting": "#2A9D8F",
    "xgboost": "#C44536",
    "neural_network": "#7B68A6",
    "nested_selected": "#1E293B",
}
MODEL_LAB = {
    "random_forest": "RF",
    "gradient_boosting": "HGB",
    "xgboost": "XGB",
    "neural_network": "NN",
    "nested_selected": "嵌套选模",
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
TGT_UNIT = {
    "Cp": r"$\mathrm{J\cdot mol^{-1}\cdot K^{-1}}$",
    "S": r"$\mathrm{J\cdot mol^{-1}\cdot K^{-1}}$",
    "-[G-H(Tr)]/T": r"$\mathrm{J\cdot mol^{-1}\cdot K^{-1}}$",
    "H-H(Tr)": r"$\mathrm{kJ\cdot mol^{-1}}$",
    "fH": r"$\mathrm{kJ\cdot mol^{-1}}$",
    "fG": r"$\mathrm{kJ\cdot mol^{-1}}$",
    "logKf": "无量纲",
}
FAM_CN = {
    "metal halide": "金属卤化物",
    "metal oxide": "金属氧化物",
    "halide": "非金属卤化物",
    "oxide": "非金属氧化物",
    "nitride": "氮化物",
    "chalcogenide": "硫族化合物",
    "carbide": "碳/硅化物",
    "metal other": "其他含金属",
    "hydride": "氢化物",
    "minor_combined": "其他极小族",
    "other": "其他",
}


def fmt_formula(name: str) -> str:
    """将纯文本分子式（如 BeF2, H2S）格式化为含下标的 LaTeX 化学式。"""
    return re.sub(r"([A-Za-z\)])(\d+)", r"\1$_{\2}$", str(name))


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.1,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.85,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean_ax(ax, grid: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, linestyle="--", alpha=0.65, zorder=0)
        ax.set_axisbelow(True)


def save_fig(fig, out_dirs: list[Path], stem: str) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=400, bbox_inches="tight")
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {stem}.png/.pdf", flush=True)


# ------------------------------------------------------------------ 图 1: 双行大字号总流程图
def make_fig01_workflow(out_dirs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    ax.set_xlim(0, 9.0)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    # 两行 × 三列布局，确保嵌入正文单栏时最终字号 >= 7 pt
    boxes = [
        # 第一行：数据 -> 物理知识注入 -> 17 行方法对标
        (0.15, 2.75, 2.65, 2.05, "#EFF6FF", "#3B75AF",
         "1. 数据审计与整理",
         "• 159 个三原子分子 (10127 行)\n• 100–6000 K (含 298 K 参考)\n• 22 项光谱/组成常数 + 温度 T\n• 缺行对账、奇偶电子与物性审计"),
        (3.18, 2.75, 2.65, 2.05, "#ECFDF5", "#2A9D8F",
         "2. 物理知识注入 (Δ-ML)",
         "• 4 条曲线: 闭式 RRHO 基线\n  $C_p, S^\\circ, \\Phi, \\Delta H \\to b+g$\n• 3 项生成量: 直接回归对照\n• 奇偶 $g_0$ 修正与五模式消融"),
        (6.20, 2.75, 2.65, 2.05, "#FFF7ED", "#E76F51",
         "3. 17 行方法同划分对标",
         "• 3 物理基线 + 2 经典热化学\n• 5 经典回归 (含 23D/34D 岭回归)\n• 2 文献复现架构 (多输出/堆叠)\n• 5 类 Δ-ML (含 34D/21D 析因)"),
        # 第二行：四类评估协议 -> 分子块统计与适用域诊断 -> 同源复核与跨库外部验证
        (0.15, 0.25, 2.65, 2.05, "#F5F3FF", "#7B68A6",
         "4. 四类评估协议（三套外推）",
         "• 随机 8:2 插值上界 (5 轮)\n• 5×5 重复分组嵌套交叉验证\n• 分子外推三段 (70/15/15)\n• 双上限温区 (<3k/<5k K, 5 种子)"),
        (3.18, 0.25, 2.65, 2.05, "#FEF2F2", "#C44536",
         "5. 分子块统计与适用域诊断",
         "• 物理量纲 RMSE + 分子聚类 CI\n• 159 分子块置换检验 (10000 次)\n• 同模型分裂/交叉保形校准\n• 适用域判定图与敏感性分解"),
        (6.20, 0.25, 2.65, 2.05, "#F1F5F9", "#475569",
         "6. 同源复核与跨库外部验证",
         "• 183 个 JANAF 双原子分子复核\n  (11652 行, 16 维, 同协议验证)\n• Burcat-40 跨库零重拟合验证:\n  40 非 JANAF 分子 (全 4 模型†)"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                               facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top",
                fontsize=10.2, fontweight="bold", color=ec)
        ax.text(x + 0.11, y + h - 0.56, body, ha="left", va="top",
                fontsize=8.6, color="#1E293B", linespacing=1.48)

    arr_kw = dict(arrowstyle="-|>,head_width=0.28,head_length=0.34", color="#475569", lw=1.6)
    # Row 1 left -> right
    ax.annotate("", xy=(3.14, 3.78), xytext=(2.84, 3.78), arrowprops=arr_kw)
    ax.annotate("", xy=(6.16, 3.78), xytext=(5.87, 3.78), arrowprops=arr_kw)
    # Connector from Row 1 down to Row 2 (box 3 -> box 4 via clean stepped arrow or vertical drops)
    ax.annotate("", xy=(1.48, 2.35), xytext=(1.48, 2.71), arrowprops=arr_kw)
    # Row 2 left -> right
    ax.annotate("", xy=(3.14, 1.28), xytext=(2.84, 1.28), arrowprops=arr_kw)
    ax.annotate("", xy=(6.16, 1.28), xytext=(5.87, 1.28), arrowprops=arr_kw)

    save_fig(fig, out_dirs, "fig01_workflow")


# ------------------------------------------------------------------ 图 2 (★F-B): 化学空间与距离分布
def make_fig02_chemical_space(df: pd.DataFrame, out_dirs: list[Path]) -> None:
    meta = diagnostics.molecule_meta(df).set_index("molecule")
    mols = df.drop_duplicates("molecule").set_index("molecule")
    feat_22 = list(C.RAW_SPECTRAL_COLUMNS)
    Xm = mols[feat_22].astype(float)
    Xm = Xm.fillna(Xm.median())
    Zm = StandardScaler().fit_transform(Xm)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(Zm)

    tr_m, va_m, te_m = molecule_holdout_three_way(df["molecule"].to_numpy())
    tr_set = set(df.iloc[tr_m]["molecule"])
    va_set = set(df.iloc[va_m]["molecule"])
    te_set = set(df.iloc[te_m]["molecule"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0),
                                   gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.28))

    # (a) PCA 散点：颜色 = 化学族，形状 = 训练/验证/测试
    fams = meta.loc[mols.index, "family"].to_numpy()
    top_fams = ["metal halide", "metal oxide", "halide", "oxide", "nitride"]
    fam_colors = {
        "metal halide": PAL["blue"], "metal oxide": PAL["orange"],
        "halide": PAL["teal"], "oxide": PAL["purple"],
        "nitride": PAL["amber"], "other_grp": PAL["gray"],
    }
    split_markers = {"train": ("o", 26, 0.65, "训练 (111)"),
                     "val": ("s", 34, 0.90, "验证 (24)"),
                     "test": ("^", 46, 0.95, "测试 (24)")}
    for i, m in enumerate(mols.index):
        f_key = fams[i] if fams[i] in top_fams else "other_grp"
        sp = "train" if m in tr_set else ("val" if m in va_set else "test")
        mk, sz, al, _ = split_markers[sp]
        ec = "#0F172A" if sp == "test" else "white"
        lw = 0.9 if sp == "test" else 0.4
        ax1.scatter(coords[i, 0], coords[i, 1], c=fam_colors[f_key],
                    marker=mk, s=sz, alpha=al, edgecolors=ec, linewidths=lw, zorder=3 if sp != "test" else 5)
    ax1.set_xlabel(f"主成分 PC1（解释方差 {pca.explained_variance_ratio_[0]*100:.1f}%）")
    ax1.set_ylabel(f"主成分 PC2（解释方差 {pca.explained_variance_ratio_[1]*100:.1f}%）")
    ax1.set_title("(a) 159 个三原子分子 22 维常数 PCA 化学空间", loc="left", fontweight="bold")
    clean_ax(ax1, "both")

    h_fam = [mpatches.Patch(color=fam_colors[k], label=FAM_CN.get(k, "其余族")) for k in top_fams] + [
        mpatches.Patch(color=fam_colors["other_grp"], label="其他/极小族")
    ]
    h_sp = [plt.Line2D([0], [0], marker=mk, color="w", markerfacecolor="#475569",
                       markeredgecolor="#0F172A" if sp == "test" else "white",
                       markersize=6, label=lab)
            for sp, (mk, _, _, lab) in split_markers.items()]
    leg1 = ax1.legend(handles=h_fam, loc="upper right", fontsize=6.9, frameon=True,
                      framealpha=0.9, title="化学族", title_fontsize=7.2)
    ax1.add_artist(leg1)
    ax1.legend(handles=h_sp, loc="lower right", fontsize=6.9, frameon=True,
               framealpha=0.9, title="分子三段划分", title_fontsize=7.2)

    # (b) 测试样本到训练集最近邻距离分布（三协议对比：随机 vs 分子外推 vs 温区外推）
    X_all, _ = feature_builder.build_matrix(df)
    X_all = X_all.fillna(X_all.median()).to_numpy(float)
    tr_r, te_r = random_holdout(len(df))
    tr_t, va_t, te_t = temperature_train_val_test(df["T/K"].to_numpy(float))

    for label, tr_i, te_i, col in (
        ("随机 8:2（分子内插值）", tr_r, te_r, PAL["teal"]),
        ("整分子留出（跨分子外推）", tr_m, te_m, PAL["blue"]),
        ("温区外推（<3000 → ≥5000 K）", tr_t, te_t, PAL["orange"]),
    ):
        sc = StandardScaler().fit(X_all[tr_i])
        nn = NearestNeighbors(n_neighbors=5).fit(sc.transform(X_all[tr_i]))
        d, _ = nn.kneighbors(sc.transform(X_all[te_i]))
        dm = d.mean(axis=1)
        ax2.hist(dm, bins=32, density=True, alpha=0.35, color=col, edgecolor=col,
                 linewidth=0.8, label=f"{label}\n中位={np.median(dm):.2f}")
        ax2.axvline(np.median(dm), color=col, ls="--", lw=1.2)
    ax2.set_xlabel("测试行到训练集的 5 近邻标准化欧氏距离")
    ax2.set_ylabel("概率密度")
    ax2.set_title("(b) 不同划分协议下的训练—测试特征空间距离", loc="left", fontweight="bold")
    ax2.set_xlim(0, 7.5)
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.9)
    clean_ax(ax2, "y")

    save_fig(fig, out_dirs, "fig02_chemical_space")


# ------------------------------------------------------------------ 图 3 (★F-E): 10×5 嵌套 CV 分布 + CD 图
def make_fig03_nested_cv_cd(out_dirs: list[Path]) -> None:
    ndir = C.OUT_SPLIT3 / "nested_cv"
    folds = pd.read_csv(ndir / "nested_cv_folds.csv")
    fri = pd.read_csv(ndir / "friedman_nemenyi_tests.csv")
    models = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]

    fig = plt.figure(figsize=(10.6, 5.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 0.90], hspace=0.45)

    # (a) 7 目标嵌套 CV 折间 RMSE 分布（每目标按全模型中位 RMSE 归一化，标注物理单位中位数）
    ax1 = fig.add_subplot(gs[0])
    sub = folds[folds["model"].isin(models)].copy()
    targets = list(C.TARGET_ORDER)
    # 7 个子面板嵌套更直观（原始物理单位！）
    gs_top = gs[0].subgridspec(1, 7, wspace=0.42)
    ax1.remove()
    for idx_t, tgt in enumerate(targets):
        ax = fig.add_subplot(gs_top[0, idx_t])
        tsub = sub[sub["target"] == tgt]
        data = [tsub[tsub["model"] == m]["rmse"].to_numpy(float) for m in models]
        bp = ax.boxplot(data, widths=0.58, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#0F172A", lw=1.3),
                        whiskerprops=dict(color="#475569", lw=0.9),
                        capprops=dict(color="#475569", lw=0.9))
        for patch, m in zip(bp["boxes"], models):
            patch.set_facecolor(MODEL_PAL[m])
            patch.set_alpha(0.75)
            patch.set_edgecolor("#1E293B")
            patch.set_linewidth(0.7)
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels([MODEL_LAB[m] for m in models], rotation=45, ha="right", fontsize=7.2)
        u_short = "J/(mol·K)" if tgt in ("Cp", "S", "-[G-H(Tr)]/T") else ("kJ/mol" if tgt != "logKf" else "无量纲")
        ax.set_title(f"{TGT_TEX[tgt]}\n({u_short})", fontsize=8.0, fontweight="bold", pad=4)
        if idx_t == 0:
            ax.set_ylabel("折外 RMSE（物理单位）", fontsize=8.0)
        clean_ax(ax, "y")
    n_reps = int(folds["repeat"].nunique())
    n_flds = int(folds["fold"].nunique())
    fig.text(0.06, 0.96, f"(a) {n_reps}×{n_flds} 重复分组嵌套交叉验证（{n_reps*n_flds} 个外层折）各模型物理量纲 RMSE 分布",
             fontsize=9.2, fontweight="bold", color="#0F172A")

    # (b) Friedman–Nemenyi 临界差异图（CD diagram — 使用 5 个代数独立目标，避免恒等式重复计数）
    ax2 = fig.add_subplot(gs[1])
    scope_key = "indep_5_targets" if "indep_5_targets" in set(fri["scope"]) else "all_7_targets"
    row = fri[fri["scope"] == scope_key].iloc[0]
    cd = float(row["nemenyi_cd_05"])
    ranks = sorted([(float(row[f"rank_{m}"]), m) for m in models], key=lambda x: x[0])

    # Leave room for the model labels on the right-hand side of the CD diagram.
    ax2.set_xlim(0.7, 4.65)
    ax2.set_ylim(0, 1.55)
    ax2.axis("off")
    # 标尺线
    y_axis = 1.15
    ax2.plot([1.0, 4.0], [y_axis, y_axis], color="#0F172A", lw=1.2)
    for tick in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        ax2.plot([tick, tick], [y_axis - 0.05, y_axis + 0.05], color="#0F172A", lw=1.0)
        ax2.text(tick, y_axis + 0.09, f"{tick:.1f}", ha="center", va="bottom", fontsize=7.8)
    # CD 标尺
    ax2.plot([1.0, 1.0 + cd], [1.42, 1.42], color=PAL["red"], lw=2.2)
    ax2.plot([1.0, 1.0], [1.37, 1.47], color=PAL["red"], lw=1.5)
    ax2.plot([1.0 + cd, 1.0 + cd], [1.37, 1.47], color=PAL["red"], lw=1.5)
    ax2.text(1.0 + cd / 2, 1.46, f"CD = {cd:.3f} (α=0.05)", ha="center", va="bottom",
             fontsize=7.8, color=PAL["red"], fontweight="bold")

    # 绘制模型分支
    left_side = ranks[:2]
    right_side = ranks[2:]
    for idx_m, (rk, m) in enumerate(left_side):
        y_l = 0.72 - idx_m * 0.28
        ax2.plot([rk, rk, 0.92], [y_axis, y_l, y_l], color=MODEL_PAL[m], lw=1.4)
        ax2.scatter([rk], [y_axis], color=MODEL_PAL[m], s=36, zorder=5)
        ax2.text(0.89, y_l, f"{MODEL_LAB[m]} ({rk:.2f})", ha="right", va="center",
                 fontsize=8.2, fontweight="bold", color=MODEL_PAL[m])
    for idx_m, (rk, m) in enumerate(right_side):
        y_r = 0.72 - idx_m * 0.28
        ax2.plot([rk, rk, 4.20], [y_axis, y_r, y_r], color=MODEL_PAL[m], lw=1.4)
        ax2.scatter([rk], [y_axis], color=MODEL_PAL[m], s=36, zorder=5)
        ax2.text(4.23, y_r, f"{MODEL_LAB[m]} ({rk:.2f})", ha="left", va="center",
                 fontsize=8.2, fontweight="bold", color=MODEL_PAL[m])

    # 显著性无差异连线（|r_i - r_j| < CD）
    clique_y = 0.92
    for i in range(len(ranks)):
        for j in range(len(ranks) - 1, i, -1):
            if ranks[j][0] - ranks[i][0] < cd:
                ax2.plot([ranks[i][0], ranks[j][0]], [clique_y, clique_y],
                         color="#0F172A", lw=3.2, solid_capstyle="round")
                clique_y -= 0.08
                break

    scope_desc = "5 独立目标 × 159 分子" if scope_key == "indep_5_targets" else "7 目标 × 159 分子"
    ax2.text(2.5, 0.06,
             f"(b) Friedman–Nemenyi 临界差异图（{scope_desc} = {int(row['n_blocks'])} 评价单元，"
             f"χ² = {row['friedman_chi2']:.2f}，p = {row['friedman_p']:.2e}；越靠左平均排名越优，粗黑横杠表示无显著差异）",
             ha="center", va="bottom", fontsize=8.3, color="#1E293B")
    save_fig(fig, out_dirs, "fig03_nested_cv_cd")


# ------------------------------------------------------------------ 图 4: 统一四协议误差对比与模型名次翻转
def make_fig04_split_protocol_compare(out_dirs: list[Path]) -> None:
    fp = C.OUT_SPLIT3 / "nested_cv" / "four_protocols"
    uni = pd.read_csv(fp / "unified_four_protocols.csv")
    rks = pd.read_csv(fp / "protocol_model_ranks.csv")
    models = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1),
                                   gridspec_kw=dict(width_ratios=[1.35, 1.0], wspace=0.28))

    # (a) 相对随机 8:2 的 RMSE 放大倍数（对数坐标，同统计量：全部为验证选模）
    targets = list(C.TARGET_ORDER)
    u = uni.set_index("target").reindex(targets)
    x = np.arange(len(targets))
    w = 0.25
    base_rand = u["random_sel_rmse"].to_numpy(float)
    for j, (col, lab, color) in enumerate((
        ("nested_sel_rmse", "5×5 嵌套分子外推", PAL["blue"]),
        ("temp_strict_sel_rmse", "温区外推 (<3000 K 严格)", PAL["orange"]),
        ("temp_refit_sel_rmse", "温区外推 (<5000 K 重拟合)", PAL["purple"]),
    )):
        ratio = u[col].to_numpy(float) / np.maximum(base_rand, 1e-9)
        bars = ax1.bar(x + (j - 1) * w, ratio, width=w * 0.9, color=color, alpha=0.88, label=lab)
        for k, (b, v) in enumerate(zip(bars, ratio)):
            # Stagger neighbouring labels so the two ~10x bars at C_p stay distinct.
            ax1.text(b.get_x() + b.get_width() / 2, v * (1.06 + 0.07 * k),
                     f"{v:.1f}×", ha="center", va="bottom", fontsize=6.2,
                     rotation=90, color="#1E293B")
    ax1.axhline(1.0, color=PAL["teal"], ls="--", lw=1.1, label="随机 8:2 基线 (1.0×)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.06, 260)
    ax1.set_xticks(x)
    ax1.set_xticklabels([TGT_TEX[t] for t in targets], fontsize=8.5)
    ax1.set_ylabel("相对随机 8:2 的 RMSE 放大倍数（对数刻度）")
    ax1.set_title("(a) 同一统计量（验证选模）下外推协议相对随机划分的误差放大", loc="left", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, ncol=2)
    clean_ax(ax1, "y")

    # (b) 四协议完整模型平均名次斜率图（覆盖全部 4 类划分协议）
    protos = ["random8:2", "nested_5x5", "temp_strict_lt3000K", "temp_refit_lt5000K"]
    plabs = ["随机 8:2\n(插值)", "5×5 嵌套\n(分子外推)", "温区严格\n(<3000 K)", "温区重拟合\n(<5000 K)"]
    xs = [0, 1, 2, 3]
    for m in models:
        ys = []
        for p in protos:
            sub = rks[(rks["protocol"] == p) & (rks["model"] == m)]
            ys.append(float(sub["rank_rmse"].mean()) if len(sub) else np.nan)
        ax2.plot(xs, ys, marker="o", ms=6.8, lw=2.3, color=MODEL_PAL[m], label=MODEL_LAB[m])
        ax2.text(3.10, ys[-1], f"{MODEL_LAB[m]} ({ys[-1]:.2f})", va="center", ha="left",
                 fontsize=8.3, fontweight="bold", color=MODEL_PAL[m])
        ax2.text(-0.10, ys[0], f"{ys[0]:.2f}", va="center", ha="right",
                 fontsize=7.8, color=MODEL_PAL[m])
    ax2.set_xlim(-0.42, 3.85)
    ax2.set_ylim(4.25, 0.85)
    ax2.set_yticks([1, 2, 3, 4])
    ax2.set_yticklabels(["第 1", "第 2", "第 3", "第 4"])
    ax2.set_xticks(xs)
    ax2.set_xticklabels(plabs, fontsize=8.0)
    ax2.set_ylabel("7 目标平均 RMSE 名次（1=最优）")
    ax2.set_title("(b) 四类划分协议下的模型族排秩翻转", loc="left", fontweight="bold")
    clean_ax(ax2, "y")

    save_fig(fig, out_dirs, "fig04_split_protocol_compare")


# ------------------------------------------------------------------ 图 5 (Fig 5 + F-J): 基线增益 + g0 残差物理来源
def make_fig05_baseline_gain_g0(out_dirs: list[Path]) -> None:
    b_m = pd.read_csv(C.METRIC_DIR_3 / "ml_vs_baseline_molecule3.csv")
    b_t = pd.read_csv(C.METRIC_DIR_3 / "ml_vs_baseline_temperature3.csv")
    shell_T = pd.read_csv(C.OUT_SPLIT3 / "public_benchmarks" / "leakage_curation" / "baseline_residual_vs_T_by_shell.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0),
                                   gridspec_kw=dict(width_ratios=[1.15, 1.0], wspace=0.28))

    # (a) 相对 L0 的 RMSE 降幅（标出温区 L0 失效注释）
    targets = list(C.TARGET_ORDER)
    bm = b_m.set_index("target").reindex(targets)
    bt = b_t.set_index("target").reindex(targets)
    x = np.arange(len(targets))
    w = 0.36
    b1 = ax1.bar(x - w / 2, bm["rmse_reduction_pct"], width=w, color=PAL["blue"], alpha=0.88,
                 label="分子三段 (4 曲线 Δ-ML)")
    b2 = ax1.bar(x + w / 2, bt["rmse_reduction_pct"], width=w, color=PAL["orange"], alpha=0.88,
                 label="温区三段 (含 L0 高温失效)")
    for bars, df_src in ((b1, bm), (b2, bt)):
        for bar, (_, r) in zip(bars, df_src.iterrows()):
            v = float(r["rmse_reduction_pct"])
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%",
                     ha="center", va="bottom", fontsize=6.6, color="#1E293B")
    ax1.axhline(0, color="#0F172A", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([TGT_TEX[t] for t in targets], fontsize=8.4)
    ax1.set_ylim(-5, 128)
    ax1.set_ylabel("相对解析/元素锚基线 $L_0$ 的 RMSE 降幅 / %")
    ax1.set_title("(a) 相对 $L_0$ 的误差降幅（全部 4 曲线启用 Δ-ML 后均为正增益）", loc="left", fontweight="bold")
    ax1.text(0.50, 0.14,
             "注：温区高降幅主要源于 $L_0$ 在 $\\geq 5000$ K 失效\n（如 $C_p$ 基线 RMSE=3.87，$\\Delta_f H$ 达 662 kJ/mol）",
             transform=ax1.transAxes, ha="center", va="center", fontsize=6.8,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor=PAL["orange"], lw=0.8))
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, ncol=2)
    clean_ax(ax1, "y")

    # (b) F-J: 熵基线残差 (S - S_RRHO) 随温度变化：奇偶电子分组 + 引入 g0_parity 前后对比
    odd = shell_T[shell_T["shell_group"] == "odd_electron_open_shell"].sort_values("T_K")
    even = shell_T[shell_T["shell_group"] == "even_electron"].sort_values("T_K")
    ax2.plot(odd["T_K"], odd["dS_g0eq1_mean"], color=PAL["red"], lw=2.0,
             label="奇数电子开壳层 (43 分子, $g_0=1$)")
    ax2.plot(odd["T_K"], odd["dS_parity_mean"], color=PAL["teal"], lw=2.0, ls="--",
             label="奇数电子开壳层 (+ $R\\ln 2$ 修正)")
    ax2.plot(even["T_K"], even["dS_g0eq1_mean"], color=PAL["blue"], lw=1.8,
             label="偶数电子分子 (116 分子, $g_0=1$)")
    ax2.axhline(8.3144626 * np.log(2), color=PAL["red"], ls=":", lw=1.1,
                label=r"$R\ln 2 = 5.76\ \mathrm{J\cdot mol^{-1}\cdot K^{-1}}$")
    ax2.axhline(0.0, color="#64748B", lw=0.7)
    ax2.set_ylim(-0.3, 10.5)
    ax2.set_xlabel("温度 $T$ / K")
    ax2.set_ylabel(r"平均熵残差 $\overline{S - S_{\mathrm{RRHO}}}$ / $\mathrm{J\cdot mol^{-1}\cdot K^{-1}}$")
    ax2.set_title("(b) 熵基线残差的物理来源：缺失电子简并度 $R\\ln g_0$", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.92, ncol=1)
    clean_ax(ax2, "both")

    save_fig(fig, out_dirs, "fig05_baseline_gain_g0")


# ------------------------------------------------------------------ 图 6 (★F-H): 7 目标奇偶图
def make_fig06_parity_grid(df: pd.DataFrame, out_dirs: list[Path]) -> None:
    oof = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "nested_cv_oof_predictions.csv")
    sel = oof[(oof["model"] == "nested_selected") & (oof["repeat"] == 0)].copy()
    meta = diagnostics.molecule_meta(df).set_index("molecule")
    sel["family"] = sel["molecule"].map(meta["family"])

    top_fams = ["metal halide", "metal oxide", "halide", "oxide"]
    fcols = {"metal halide": PAL["blue"], "metal oxide": PAL["orange"],
             "halide": PAL["teal"], "oxide": PAL["purple"], "other": PAL["gray"]}

    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.4))
    axes_flat = axes.ravel()
    for idx_t, tgt in enumerate(C.TARGET_ORDER):
        ax = axes_flat[idx_t]
        g = sel[sel["target"] == tgt]
        for fk in ("other", "oxide", "halide", "metal oxide", "metal halide"):
            mask = (g["family"] == fk) if fk in top_fams else (~g["family"].isin(top_fams))
            sub = g[mask]
            if len(sub):
                ax.scatter(sub["y_true"], sub["y_pred"], s=5, alpha=0.45,
                           c=fcols[fk], edgecolors="none",
                           label=FAM_CN.get(fk, "其他族") if idx_t == 0 else None)
        lo = min(g["y_true"].min(), g["y_pred"].min())
        hi = max(g["y_true"].max(), g["y_pred"].max())
        ax.plot([lo, hi], [lo, hi], color="#0F172A", ls="--", lw=1.0)
        rmse = float(np.sqrt(np.mean((g["y_pred"] - g["y_true"]) ** 2)))
        mae = float(np.mean(np.abs(g["y_pred"] - g["y_true"])))
        r2 = float(1.0 - np.sum((g["y_pred"] - g["y_true"]) ** 2) / np.sum((g["y_true"] - g["y_true"].mean()) ** 2))
        u_short = "J/(mol·K)" if tgt in ("Cp", "S", "-[G-H(Tr)]/T") else ("kJ/mol" if tgt != "logKf" else "无量纲")
        ax.set_title(f"{TGT_TEX[tgt]} ({u_short})", fontsize=8.6, fontweight="bold")
        ax.text(0.04, 0.94, f"RMSE={rmse:.2f}\nMAE={mae:.2f}\n$R^2$={r2:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=6.8,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.85, edgecolor="#CBD5E1"))
        ax.set_xlabel("JANAF 值", fontsize=7.6)
        ax.set_ylabel("嵌套折外预测", fontsize=7.6)
        clean_ax(ax, "both")

    # 第 8 格放图例与说明
    ax_leg = axes_flat[7]
    ax_leg.axis("off")
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=fcols[k],
                          markersize=6.5, label=FAM_CN.get(k, "其他化学族"))
               for k in ("metal halide", "metal oxide", "halide", "oxide", "other")]
    handles.append(plt.Line2D([0], [0], color="#0F172A", ls="--", lw=1.1, label="y = x 理想线"))
    ax_leg.legend(handles=handles, loc="center", fontsize=8.0, frameon=True,
                  title="化学族着色（首轮 5 折嵌套折外）", title_fontsize=7.8)

    fig.suptitle("七个热力学目标的整分子嵌套折外奇偶图（首轮 159 分子折外，按化学族着色）", fontsize=10.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_fig(fig, out_dirs, "fig06_parity_grid")


# ------------------------------------------------------------------ 图 7 (★F-F + F-K): 学习曲线 + LOFO/LOEO 热图
def make_fig07_learning_curve_lofo(out_dirs: list[Path]) -> None:
    ndir = C.OUT_SPLIT3 / "nested_cv"
    lc = pd.read_csv(ndir / "learning_curve" / "learning_curve_summary.csv")
    lofo = pd.read_csv(ndir / "lofo_loeo" / "lofo_metrics.csv")
    loeo = pd.read_csv(ndir / "lofo_loeo" / "loeo_metrics.csv")
    nsum = pd.read_csv(ndir / "nested_cv_summary.csv")
    ref_rmse = nsum[nsum["model"] == "xgboost"].set_index("target")["rmse_pooled"].to_dict()

    fig = plt.figure(figsize=(10.8, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.45, wspace=0.28)

    # (a)(b) 两个代表学习曲线面板：曲线量 (Cp, S) 与生成量 (fH, logKf)
    for col_i, (tgts, title) in enumerate((
        (("Cp", "S"), "(a) 曲线量学习曲线（XGBoost 相对 RMSE）"),
        (("fH", "fG", "logKf"), "(b) 生成量学习曲线（XGBoost 相对 RMSE）"),
    )):
        ax = fig.add_subplot(gs[0, col_i])
        colors = [PAL["blue"], PAL["teal"], PAL["orange"]]
        for t, col in zip(tgts, colors):
            g = lc[(lc["target"] == t) & (lc["model"] == "xgboost")].sort_values("n_train_molecules")
            base = float(g["rmse_mean"].iloc[0])
            ax.plot(g["n_train_molecules"], g["rmse_mean"] / base, marker="o", lw=1.9,
                    color=col, label=f"{TGT_TEX[t]} (20→111: {g['rmse_mean'].iloc[0]:.2f}→{g['rmse_mean'].iloc[-1]:.2f})")
            ax.fill_between(g["n_train_molecules"],
                            (g["rmse_mean"] - g["rmse_sd"]) / base,
                            (g["rmse_mean"] + g["rmse_sd"]) / base,
                            color=col, alpha=0.14)
        ax.set_xlabel("训练分子数 $N_{\\mathrm{mol}}$")
        ax.set_ylabel("相对 $N=20$ 的测试 RMSE 比值")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.legend(loc="upper right", fontsize=7.0, frameon=True)
        clean_ax(ax, "both")

    # (c) LOFO 热图 (RMSE / nested_cv_RMSE)
    for col_i, (df_sub, title, is_fam) in enumerate((
        (lofo, "(c) 留一化学族外推 RMSE 及相对嵌套基准倍数", True),
        (loeo, "(d) 留一元素外推 RMSE 及相对嵌套基准倍数", False),
    )):
        ax = fig.add_subplot(gs[1, col_i])
        piv_r = df_sub.pivot(index="group", columns="target", values="rmse")[list(C.TARGET_ORDER)]
        piv_rat = piv_r.copy()
        for t in C.TARGET_ORDER:
            piv_rat[t] = piv_r[t] / max(ref_rmse.get(t, 1.0), 1e-9)
        im = ax.imshow(np.clip(piv_rat.to_numpy(float), 0.4, 3.0),
                       cmap="YlOrRd", aspect="auto", vmin=0.5, vmax=2.8)
        for i in range(len(piv_r)):
            for j in range(len(C.TARGET_ORDER)):
                val = piv_r.iloc[i, j]
                rat = piv_rat.iloc[i, j]
                txt = f"{val:.1f}\n({rat:.1f}×)" if val >= 10 else f"{val:.2f}\n({rat:.1f}×)"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.0,
                        color="white" if rat > 1.75 else "#0F172A")
        n_map = df_sub.drop_duplicates("group").set_index("group")["n_mol_test"].to_dict()
        ylabels = [f"{FAM_CN.get(g, g) if is_fam else g} ({int(n_map[g])})" for g in piv_r.index]
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels(ylabels, fontsize=7.4)
        ax.set_xticks(range(len(C.TARGET_ORDER)))
        ax.set_xticklabels([TGT_TEX[t] for t in C.TARGET_ORDER], fontsize=8.0)
        ax.set_title(title, loc="left", fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("相对嵌套基准倍数", fontsize=7.2)

    save_fig(fig, out_dirs, "fig07_learning_curve_lofo")


# ------------------------------------------------------------------ 图 8 (F-L + 新图 7): 温区双口径误差曲线 + 同模型 val-test 落差
def make_fig08_temp_extrap_gap(out_dirs: list[Path]) -> None:
    td = C.OUT_SPLIT3 / "nested_cv" / "temperature_dual"
    curve = pd.read_csv(td / "temperature_error_vs_T.csv")
    m_mol = pd.read_csv(C.METRIC_DIR_3 / "metrics_molecule3.csv")
    m_tmp = pd.read_csv(C.METRIC_DIR_3 / "metrics_temperature3.csv")

    fig = plt.figure(figsize=(10.6, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.28)

    # (a) 2×2 子图：Cp, ΔH, ΔfH 与选模反转主角 lgKf 在 3000-6000 K 下 strict <3000 K vs refit <5000 K
    gs_l = gs[0].subgridspec(2, 2, hspace=0.45, wspace=0.35)
    for k, tgt in enumerate(("Cp", "H-H(Tr)", "fH", "logKf")):
        ax = fig.add_subplot(gs_l[k // 2, k % 2])
        s1 = curve[(curve["target"] == tgt) & (curve["regime"] == "strict_lt3000K")].sort_values("T_K")
        s2 = curve[(curve["target"] == tgt) & (curve["regime"] == "refit_lt5000K")].sort_values("T_K")
        ax.plot(s1["T_K"], s1["rmse"], color=PAL["red"], marker="o", ms=3.0, lw=1.6,
                label="严格 <3000 K" if k == 0 else None)
        ax.plot(s2["T_K"], s2["rmse"], color=PAL["blue"], marker="s", ms=3.2, lw=1.8,
                label="重拟合 <5000 K" if k == 0 else None)
        ax.axvline(5000.0, color="#64748B", ls="--", lw=0.9)
        ax.set_title(TGT_TEX[tgt], fontsize=8.6, fontweight="bold")
        if k >= 2:
            ax.set_xlabel("温度 $T$ / K", fontsize=7.6)
        if k % 2 == 0:
            ax.set_ylabel("RMSE", fontsize=7.6)
        clean_ax(ax, "both")
        if k == 0:
            ax.legend(loc="upper left", fontsize=6.8, frameon=True)
    fig.text(0.06, 0.96, "(a) 双上限温区外推误差曲线（虚线为 5000 K 测试起点）",
             fontsize=9.6, fontweight="bold")

    # (b) 规范单次运行全协议全模型验证—测试泛化落差（无重拟合，覆盖随机 8:2、分子三段、温区三段）
    ax2 = fig.add_subplot(gs[1])
    rand_csv = C.OUT_SPLIT3 / "nested_cv" / "four_protocols" / "random82_repeated.csv"
    if rand_csv.exists():
        rd_raw = pd.read_csv(rand_csv)
        if {"val_r2", "r2"}.issubset(rd_raw.columns):
            rd = rd_raw.groupby(["target", "model"], as_index=False)[["val_r2", "r2"]].mean()
            ax2.scatter(np.clip(rd["val_r2"], -1.2, 1.02), np.clip(rd["r2"], -1.2, 1.02),
                        c=PAL["teal"], marker="^", s=34, alpha=0.72, edgecolors="white",
                        lw=0.4, label="随机 8:2（插值上界）", zorder=3)
        elif "r2" in rd_raw.columns:
            rd = rd_raw.groupby(["target", "model"], as_index=False)["r2"].mean()
            ax2.scatter(np.clip(rd["r2"], -1.2, 1.02), np.clip(rd["r2"], -1.2, 1.02),
                        c=PAL["teal"], marker="^", s=34, alpha=0.72, edgecolors="white",
                        lw=0.4, label="随机 8:2（插值对角锚）", zorder=3)
    for df_m, proto_lab, col, mk in (
        (m_mol, "分子外推三段（无重拟合）", PAL["blue"], "o"),
        (m_tmp, "温区外推三段（<3000 K）", PAL["orange"], "s"),
    ):
        vr = np.clip(df_m["val_r2"].to_numpy(float), -1.2, 1.02)
        tr = np.clip(df_m["norefit_r2"].to_numpy(float), -1.2, 1.02)
        ax2.scatter(vr, tr, c=col, marker=mk, s=42, alpha=0.85, edgecolors="white",
                    lw=0.5, label=proto_lab, zorder=4)
    ax2.plot([-1.1, 1.05], [-1.1, 1.05], color="#0F172A", ls="--", lw=1.1, label="$y = x$（零落差）")
    ax2.fill_between([-1.1, 1.05], [-1.1, -1.1], [-1.1, 1.05], color="#FEE2E2", alpha=0.35, zorder=1)
    # 标注规范单次运行选模反转的温区 lgKf (NN) 与未选中树族
    lgk_t = m_tmp[(m_tmp["target"] == "logKf") & (m_tmp["model"] == "neural_network")]
    if len(lgk_t):
        vx, ty = float(lgk_t["val_r2"].iloc[0]), max(-1.15, float(lgk_t["norefit_r2"].iloc[0]))
        ax2.annotate(r"温区 $\lg K_f$ (NN 选中)", xy=(vx, ty), xytext=(vx - 0.62, ty - 0.25),
                     fontsize=7.9, color=PAL["red"], fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.0))
    lgk_x = m_tmp[(m_tmp["target"] == "logKf") & (m_tmp["model"] == "xgboost")]
    if len(lgk_x):
        vx2, ty2 = float(lgk_x["val_r2"].iloc[0]), max(-1.18, float(lgk_x["norefit_r2"].iloc[0]))
        ax2.annotate(r"温区 $\lg K_f$ (树族截断)", xy=(vx2, ty2), xytext=(vx2 - 0.62, ty2 + 0.16),
                     fontsize=7.4, color="#475569",
                     arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9))
    ax2.set_xlim(-0.15, 1.05)
    ax2.set_ylim(-1.25, 1.05)
    ax2.set_xlabel("验证段 $R^2$（仅训练集拟合模型）")
    ax2.set_ylabel("测试段 $R^2$（同一无重拟合模型，截断至 −1.2）")
    ax2.set_title("(b) 规范运行全协议同模型验证—测试落差", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.94)
    clean_ax(ax2, "both")

    save_fig(fig, out_dirs, "fig08_temp_extrap_gap")


# ------------------------------------------------------------------ 图 9 (新图 6 + F-I): 失效边界(H2S修正) + 代表分子温度曲线
def make_fig09_failure_curves(df: pd.DataFrame, out_dirs: list[Path]) -> None:
    d_fam = pd.read_csv(C.OUT_SPLIT3 / "diagnostics" / "molecule3" / "metrics" / "by_family.csv")
    preds_m = pd.read_csv(C.PRED_DIR_3 / "predictions_molecule3_test_norefit.csv")
    best_m = pd.read_csv(C.METRIC_DIR_3 / "best_models_molecule3.csv").set_index("target")["model"].to_dict()
    conf_m = pd.read_csv(C.OUT_SPLIT3 / "uq" / "molecule3" / "conformal_summary.csv")
    q90 = conf_m[np.isclose(conf_m["alpha"], 0.10)].set_index("target")["q"].to_dict()

    fig = plt.figure(figsize=(10.8, 5.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.15], hspace=0.45, wspace=0.28)

    # (a) 化学族 ΔfH 偏差（明确标出 chalcogenide 为单分子 H2S，修正原 S3 错误！）
    ax1 = fig.add_subplot(gs[0, 0])
    fh_f = d_fam[d_fam["target"] == "fH"].sort_values("bias")
    colors = [PAL["red"] if n == 1 else (PAL["orange"] if b > 0 else PAL["blue"])
              for n, b in zip(fh_f["n_mol"], fh_f["bias"])]
    labels = [f"{FAM_CN.get(f, f)} (n={int(nm)}{', H$_2$S*' if f=='chalcogenide' else ''})"
              for f, nm in zip(fh_f["family"], fh_f["n_mol"])]
    y_pos = np.arange(len(fh_f))
    ax1.barh(y_pos, fh_f["bias"], color=colors, alpha=0.88, height=0.62)
    ax1.axvline(0, color="#0F172A", lw=0.9)
    for y_i, b, r in zip(y_pos, fh_f["bias"], fh_f["rmse"]):
        dx = 6 if b >= 0 else -6
        ha = "left" if b >= 0 else "right"
        ax1.text(b + dx, y_i, f"{b:+.1f} (RMSE {r:.0f})", va="center", ha=ha, fontsize=6.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.6)
    ax1.set_xlabel(r"$\Delta_f H$ 平均偏差 / $\mathrm{kJ\cdot mol^{-1}}$")
    ax1.set_xlim(-225, 395)
    ax1.set_title("(a) 分子外推 $\\Delta_f H$ 族级偏差（*硫族测试段仅含单分子 H$_2$S）", loc="left", fontweight="bold")
    clean_ax(ax1, "x")

    # (b) 298 K 逐分子误差分布 vs 化学精度参照线（M7）
    ax2 = fig.add_subplot(gs[0, 1])
    e298 = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "per_molecule_298K_errors.csv")
    t_show = ["Cp", "S", "fH"]
    t_lab = [r"$C_p(298)$" + "\n(J/mol/K)", r"$S^\circ(298)$" + "\n(J/mol/K)", r"$\Delta_f H^\circ(298)$" + "\n(kJ/mol)"]
    refs = [4.0, 4.0, 4.184]
    xs = np.arange(len(t_show))
    meds = [float(e298[e298["target"] == t]["bias"].abs().median()) for t in t_show]
    p90s = [float(e298[e298["target"] == t]["bias"].abs().quantile(0.90)) for t in t_show]
    rmses = [float(np.sqrt(np.mean(e298[e298["target"] == t]["bias"] ** 2))) for t in t_show]
    ax2.bar(xs - 0.22, meds, width=0.22, color=PAL["teal"], label="中位绝对误差")
    ax2.bar(xs, rmses, width=0.22, color=PAL["blue"], label="RMSE")
    ax2.bar(xs + 0.22, p90s, width=0.22, color=PAL["orange"], label="90 分位绝对误差")
    for i, r_val in enumerate(refs):
        ax2.plot([i - 0.36, i + 0.36], [r_val, r_val], color=PAL["red"], ls="--", lw=1.6,
                 label="工程容差/化学精度线" if i == 0 else None)
    ax2.set_yscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(t_lab, fontsize=8.2)
    ax2.set_ylabel("298 K 逐分子绝对误差（对数刻度）")
    ax2.set_title("(b) 158 分子 298 K 嵌套折外误差与容差参照线", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=6.9, frameon=True, ncol=2)
    clean_ax(ax2, "y")

    # (c) F-I: 真实高误差/低覆盖测试分子的温度曲线（JANAF vs L0 vs ML + 90% conformal 区间）
    gs_bot = gs[1, :].subgridspec(1, 3, wspace=0.28)
    audit = pd.read_csv(C.METRIC_DIR / "curation_audit_table.csv").set_index("molecule")
    failure_cases = (
        ("MoBr2", "S", "s_harmonic"),
        ("CHCl", "H-H(Tr)", "H_rrho"),
        ("CrO2", "Cp", "cp_harmonic"),
    )
    for j, (mol_name, tgt, bcol) in enumerate(failure_cases):
        ax = fig.add_subplot(gs_bot[0, j])
        m_df = df[df["molecule"] == mol_name].sort_values("T/K")
        bm_name = best_m[tgt]
        p_df = preds_m[(preds_m["molecule"] == mol_name) & (preds_m["target"] == tgt)
                       & (preds_m["model"] == bm_name)].sort_values("T/K")
        q = q90.get(tgt, 0.0)
        ax.plot(m_df["T/K"], m_df[tgt], color="#0F172A", lw=2.0, label="JANAF 真值")
        ax.plot(m_df["T/K"], m_df[bcol], color=PAL["teal"], ls="--", lw=1.4, label="RRHO 基线 $L_0$")
        ax.plot(p_df["T/K"], p_df["y_pred"], color=PAL["orange"], lw=1.6, label=f"Δ-ML ({MODEL_LAB[bm_name]})")
        ax.fill_between(p_df["T/K"], p_df["y_pred"] - q, p_df["y_pred"] + q,
                        color=PAL["orange"], alpha=0.18, label="90% 保形区间")
        shell_tag = "开壳层" if audit.loc[mol_name, "is_odd_electron"] else "闭壳层"
        geom_tag = "线性" if audit.loc[mol_name, "is_linear"] else "弯曲"
        ax.set_title(f"(c{j+1}) {fmt_formula(mol_name)} ({geom_tag}/{shell_tag}) — {TGT_TEX[tgt]}",
                     loc="left", fontsize=8.3, fontweight="bold")
        ax.set_xlabel("温度 $T$ / K", fontsize=7.8)
        ax.set_ylabel(f"{TGT_TEX[tgt]} / {TGT_UNIT[tgt]}", fontsize=7.6)
        ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.88)
        clean_ax(ax, "both")

    save_fig(fig, out_dirs, "fig09_failure_curves")


# ------------------------------------------------------------------ 图 10 (F-M): 完整 UQ 与 OOD 拒答评估
def make_fig10_uq_complete(out_dirs: list[Path]) -> None:
    cm = pd.read_csv(C.OUT_SPLIT3 / "uq" / "molecule3" / "conformal_summary.csv")
    ct = pd.read_csv(C.OUT_SPLIT3 / "uq" / "temperature3" / "conformal_summary.csv")
    cvp = pd.read_csv(C.OUT_SPLIT3 / "nested_cv" / "cvplus_conformal_summary.csv")
    mcov = pd.read_csv(C.OUT_SPLIT3 / "uq" / "molecule3" / "per_molecule_coverage.csv")
    rej_m = pd.read_csv(C.OUT_SPLIT3 / "uq" / "molecule3" / "rejection_curves.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.2))
    (ax1, ax2), (ax3, ax4) = axes

    # (a) 校准曲线：7 目标平均实测覆盖率 vs 名义水平 (1 - alpha)
    g_m = cm.groupby("nominal")["coverage"].agg(["mean", "min", "max"]).reset_index()
    g_t = ct.groupby("nominal")["coverage"].agg(["mean", "min", "max"]).reset_index()
    g_c = cvp.groupby("nominal")["coverage_mean"].agg(["mean", "min", "max"]).reset_index()
    ax1.plot([0.48, 0.98], [0.48, 0.98], color="#0F172A", ls="--", lw=1.1, label="理想校准线")
    for g, col, mk, lab in (
        (g_c, PAL["teal"], "D", "5×5 嵌套交叉验证保形（7 目标均值）"),
        (g_m, PAL["blue"], "o", "分子三段同模型分裂保形（均值±范围）"),
        (g_t, PAL["red"], "s", "温区三段同模型分裂保形（<3000 K）"),
    ):
        ax1.plot(g["nominal"], g["mean"], color=col, marker=mk, ms=4.5, lw=1.8, label=lab)
        ax1.fill_between(g["nominal"], g["min"], g["max"], color=col, alpha=0.14)
    ax1.set_xlabel("名义覆盖水平 $1-\\alpha$")
    ax1.set_ylabel("实测测试集覆盖率")
    ax1.set_title("(a) 保形预测校准曲线（同模型校准对比）", loc="left", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=6.9, frameon=True)
    clean_ax(ax1, "both")

    # (b) 90% 区间归一化宽度对比
    targets = list(C.TARGET_ORDER)
    c90m = cm[np.isclose(cm["alpha"], 0.10)].set_index("target").reindex(targets)
    c90t = ct[np.isclose(ct["alpha"], 0.10)].set_index("target").reindex(targets)
    x = np.arange(len(targets))
    w = 0.36
    ax2.bar(x - w / 2, c90m["width_norm"], width=w, color=PAL["blue"], alpha=0.88, label="分子三段")
    ax2.bar(x + w / 2, c90t["width_norm"], width=w, color=PAL["orange"], alpha=0.88, label="温区三段 (<3000 K)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([TGT_TEX[t] for t in targets], fontsize=8.2)
    ax2.set_ylabel("90% 区间宽度 / std($y$)")
    ax2.set_title("(b) 名义 90% 保形区间归一化宽度", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True)
    clean_ax(ax2, "y")

    # (c) 分子三段逐分子 90% 覆盖率箱线图（24 个测试分子）
    data_cov = [mcov[mcov["target"] == t]["coverage_90"].to_numpy(float) for t in targets]
    bp = ax3.boxplot(data_cov, patch_artist=True, widths=0.55,
                     medianprops=dict(color="#0F172A", lw=1.4))
    for p in bp["boxes"]:
        p.set_facecolor(PAL["blue"])
        p.set_alpha(0.55)
    ax3.axhline(0.90, color=PAL["red"], ls="--", lw=1.2, label="名义 90%")
    ax3.set_xticks(range(1, len(targets) + 1))
    ax3.set_xticklabels([TGT_TEX[t] for t in targets], fontsize=8.2)
    ax3.set_ylim(-0.05, 1.08)
    ax3.set_ylabel("单分子实测覆盖率 (24 测试分子)")
    ax3.set_title("(c) 逐分子覆盖率异质性（边际覆盖掩盖尾部个体失效）", loc="left", fontweight="bold")
    ax3.legend(loc="lower left", fontsize=7.2, frameon=True)
    clean_ax(ax3, "y")

    # (d) OOD 拒答（风险–覆盖）曲线（归一化至保留 100% 时的 RMSE）
    for tgt, col in (("Cp", PAL["blue"]), ("S", PAL["teal"]), ("fH", PAL["orange"]), ("fG", PAL["red"])):
        sub_k = rej_m[(rej_m["target"] == tgt) & (rej_m["score"] == "ood_knn_log")].sort_values("coverage")
        sub_m = rej_m[(rej_m["target"] == tgt) & (rej_m["score"] == "ood_maha_log")].sort_values("coverage")
        if len(sub_k):
            r0 = float(sub_k.iloc[-1]["rmse"])
            ax4.plot(sub_k["coverage"], sub_k["rmse"] / r0, color=col, lw=1.8, label=f"{TGT_TEX[tgt]} (5 近邻)")
        if len(sub_m):
            r0 = float(sub_m.iloc[-1]["rmse"])
            ax4.plot(sub_m["coverage"], sub_m["rmse"] / r0, color=col, lw=1.1, ls=":", alpha=0.8)
    ax4.axhline(1.0, color="#64748B", ls="--", lw=0.9)
    ax4.set_ylim(0.62, 1.38)
    ax4.set_xlabel("样本保留比例（1.0 = 全集，向左为按分布外距离拒答）")
    ax4.set_ylabel("相对全集 RMSE（实线 5 近邻 / 虚线马氏距离）")
    ax4.set_title("(d) 分布外拒答风险—覆盖曲线（呈目标依赖特征）", loc="left", fontweight="bold")
    ax4.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.9, ncol=2)
    clean_ax(ax4, "both")

    fig.tight_layout()
    save_fig(fig, out_dirs, "fig10_uq_complete")


# ------------------------------------------------------------------ 图 11 (M11): 多种子注入消融 + 伪偏移实证
def make_fig11_injection_pseudo_offset(out_dirs: list[Path]) -> None:
    inj_dir = C.OUT_SPLIT3 / "ablation_injection"
    # 正文表 4 与支持信息表 S19 同出多基学习器 5 种子实验；基线替换实验由 generate_round3_figures.py 单独绘制
    # 必须读取同一 RF 口径，不能与单基学习器复核运行的 both 行混用。
    agg_all = pd.read_csv(C.OUT_SPLIT3 / "ablation_injection_multibase" / "injection_multibase_summary.csv")
    agg = agg_all[agg_all["base"] == "rf"].copy()
    psd = pd.read_csv(inj_dir / "pseudo_offset_distribution.csv")
    pss = pd.read_csv(inj_dir / "pseudo_offset_summary.csv")
    pss["ratio"] = pss["rms_b_minus_F"] / pss["rms_y_minus_b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1),
                                   gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.28))

    # (a) 分子外推 5 种子 RMSE 均值 ± SD（5 种模式，归一化至 direct 模式便于四曲线并列，柱顶标物理值）
    modes = ["direct", "residual", "lnq_head", "lnq_head_tuned", "both"]
    mlabs = {"direct": "直接回归", "residual": "标签层残差", "lnq_head": "输出层(固定基学习器)",
             "lnq_head_tuned": "输出层(调优基学习器)", "both": "双层叠加模式"}
    mcols = [PAL["gray"], PAL["blue"], PAL["teal"], PAL["purple"], PAL["orange"]]
    curves = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
    sub_m = agg[agg["protocol"] == "molecule3"]
    x = np.arange(len(curves))
    w = 0.16
    for j, (md, col) in enumerate(zip(modes, mcols)):
        vals, sds = [], []
        for t in curves:
            d0 = float(sub_m[(sub_m["target"] == t) & (sub_m["mode"] == "direct")]["rmse_mean"].iloc[0])
            r = sub_m[(sub_m["target"] == t) & (sub_m["mode"] == md)].iloc[0]
            vals.append(float(r["rmse_mean"]) / d0)
            sds.append(float(r["rmse_sd"]) / d0)
        ax1.bar(x + (j - 2) * w, vals, yerr=sds, width=w * 0.9, color=col, alpha=0.88,
                capsize=2.0, error_kw=dict(lw=0.8, color="#1E293B"), label=mlabs[md])
    ax1.axhline(1.0, color="#64748B", ls="--", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([TGT_TEX[t] for t in curves], fontsize=8.5)
    ax1.set_ylim(0, 1.48)
    ax1.set_ylabel("相对直接回归的 RMSE 比值（5 种子均值 ± SD）")
    ax1.set_title("(a) 物理知识注入位置五模式消融（整分子外推 5 种子）", loc="left", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=6.7, frameon=True, ncol=2)
    clean_ax(ax1, "y")

    # (b) 式 (15) 伪偏移实证：以归一化比值 RMS(b-F)/RMS(y-b) 并列展示
    #     整分子外推与温区严格外推，避免不同目标物理量纲不可比。
    xs = np.arange(len(curves))
    proto_specs = [("molecule3", "整分子外推", PAL["blue"], -0.19),
                   ("temperature3_strict3000", "温区严格外推", PAL["orange"], 0.19)]
    for proto, plab, col, shift in proto_specs:
        ratios = []
        for t in curves:
            r = pss[(pss["protocol"] == proto) & (pss["target"] == t)].iloc[0]
            ratios.append(float(r["ratio"]))
        bars = ax2.bar(xs + shift, ratios, width=0.34, color=col, alpha=0.88, label=plab)
        for b, v in zip(bars, ratios):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{100 * v:.0f}%",
                     ha="center", va="bottom", fontsize=6.6, color="#1E293B")
    ax2.axhline(1.0, color="#64748B", ls="--", lw=0.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([TGT_TEX[t] for t in curves], fontsize=8.5)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel(r"归一化比值 $\mathrm{RMS}(b-\mathcal{F})/\mathrm{RMS}(y-b)$")
    ax2.set_title("(b) 双层叠加伪偏移量级", loc="left", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True)
    clean_ax(ax2, "y")

    save_fig(fig, out_dirs, "fig11_injection_pseudo_offset")


# ------------------------------------------------------------------ 图 12 (M10 精简主图): 敏感性分解 + 已有可解释性方法对照
def make_fig12_sensitivity_compact(out_dirs: list[Path]) -> None:
    sdir = C.OUT_SPLIT3 / "public_benchmarks" / "sensitivity_compare"
    comp = pd.read_csv(sdir / "interpretability_method_comparison.csv")
    decomp = pd.read_csv(sdir / "physics_baseline_decomposition_4curves.csv")
    corr = pd.read_csv(sdir / "interpretability_rank_correlations.csv")
    inv_all = pd.read_csv(C.OUT_SPLIT3 / "causal" / "invariance_summary_all.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9),
                             gridspec_kw=dict(width_ratios=[1.1, 1.05, 1.0], wspace=0.46))
    ax1, ax2, ax3 = axes

    # (a) 跨段条件斜率稳定性：代表 (目标, 特征) 在两协议下的相对漂移 Δβ 与 90% CI
    pairs = [("H-H(Tr)", "T/K", r"$\Delta H\leftarrow T$"),
             ("S", "Veb/cm^-1", r"$S\leftarrow \nu_2$"),
             ("-[G-H(Tr)]/T", "Veb/cm^-1", r"$\Phi\leftarrow \nu_2$"),
             ("Cp", "Ves/cm^-1", r"$C_p\leftarrow \nu_1$"),
             ("fH", "EleX", r"$\Delta_f H\leftarrow \Delta\chi$"),
             ("fG", "EleX", r"$\Delta_f G\leftarrow \Delta\chi$")]
    y_p = np.arange(len(pairs))
    for j, (proto, col, lab) in enumerate((("molecule3", PAL["blue"], "分子三段"),
                                           ("temperature3", PAL["orange"], "温区三段"))):
        vals, hi_err = [], []
        for t, f, _ in pairs:
            r = inv_all[(inv_all["protocol"] == proto) & (inv_all["target"] == t) & (inv_all["feature"] == f)]
            v = float(r["delta_beta"].iloc[0]) if len(r) else np.nan
            hi = float(r["ci_hi"].iloc[0]) if len(r) else np.nan
            vals.append(min(v, 1.1))
            hi_err.append(max(0.0, min(hi, 1.25) - min(v, 1.1)))
        ax1.errorbar(vals, y_p + (j - 0.5) * 0.24, xerr=[np.zeros(len(vals)), hi_err],
                     fmt="o", color=col, ms=4.8, lw=1.2, capsize=2.5, label=lab)
    ax1.axvline(0.25, color=PAL["red"], ls="--", lw=1.1, label=r"阈值 $\tau=0.25$")
    ax1.set_yticks(y_p)
    ax1.set_yticklabels([p[2] for p in pairs], fontsize=7.8)
    ax1.set_xlim(-0.03, 1.30)
    ax1.set_xlabel("跨段斜率相对漂移 $\\Delta\\beta$（含 90% 聚类 CI 上界）")
    ax1.set_title("(a) 跨段条件斜率稳定性", loc="left", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=6.6, frameon=True)
    clean_ax(ax1, "x")

    # (b) 4 条 b+g 曲线的物理基线通道占比 ρ（前 8 活跃特征热图）
    top_feats = ["T/K", "Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1", "M", "Be_B", "EleX", "D0/eV"]
    flab = {"T/K": "$T$", "Ves/cm^-1": "$\\nu_1$", "Vea/cm^-1": "$\\nu_3$", "Veb/cm^-1": "$\\nu_2$",
            "M": "$M$", "Be_B": "$B_e^B$", "EleX": "$\\Delta\\chi$", "D0/eV": "$D_0$"}
    piv = decomp.pivot(index="feature", columns="target", values="phys_channel_share").reindex(
        index=top_feats, columns=["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"])
    im = ax2.imshow(piv.to_numpy(float), cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(len(top_feats)):
        for j in range(4):
            v = piv.iloc[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.8,
                     color="white" if v > 0.6 else "#0F172A")
    ax2.set_yticks(range(len(top_feats)))
    ax2.set_yticklabels([flab[f] for f in top_feats], fontsize=7.8)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels([TGT_TEX[t] for t in ("Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)")], fontsize=8.0)
    ax2.set_title("(b) 4 曲线物理基线通道占比 $w_f$", loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=ax2, fraction=0.048, pad=0.025)
    cb.set_label(r"$w_f$", fontsize=8.5)

    # (c) 与 Permutation / PDP / Sobol 特征排序的 Spearman 秩相关对照
    curves = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
    x = np.arange(len(curves))
    w = 0.25
    for j, (ma, lab, col) in enumerate((
        ("perm_delta_rmse", "vs 置换重要性", PAL["blue"]),
        ("pdp_sd", "vs 偏依赖 (PDP)", PAL["teal"]),
        ("sobol_s1_approx", "vs Sobol 一阶指数", PAL["purple"]),
    )):
        vals = [float(corr[(corr["target"] == t) & (corr["method_a"] == ma) &
                           (corr["method_b"] == "decomp_total_10pct")]["spearman_rho"].iloc[0])
                for t in curves]
        ax3.bar(x + (j - 1) * w, vals, width=w * 0.9, color=col, alpha=0.88, label=lab)
    ax3.set_xticks(x)
    ax3.set_xticklabels([TGT_TEX[t] for t in curves], fontsize=8.0)
    ax3.set_ylim(0, 1.12)
    ax3.set_ylabel("23 特征排序 Spearman $\\rho$")
    ax3.set_title("(c) 与经典敏感性方法排序对照", loc="left", fontweight="bold")
    ax3.legend(loc="lower right", fontsize=6.6, frameon=True)
    clean_ax(ax3, "y")

    save_fig(fig, out_dirs, "fig12_sensitivity_compact")


# ------------------------------------------------------------------ 图 13: 双原子表协议复核（物理单位 RMSE + R²）
def make_fig13_diatomic(out_dirs: list[Path]) -> None:
    # Random 8:2 is kept from the legacy selected-model table; molecule3 and
    # temperature3 come from the revision main-protocol summary, which reports
    # n=5 seeds and separates strict <3000 K from refit <5000 K.
    old = pd.read_csv(ROOT / "outputs_diatomic" / "extended_portability.csv")
    sel = (old.sort_values("rmse_val")
           .groupby(["protocol", "seed", "target"], as_index=False)
           .first())
    main_summary = pd.read_csv(ROOT / "outputs_diatomic" / "main_protocol_summary_selected.csv")

    def _stats(p: str, tgt: str):
        if p == "random":
            sub = sel[(sel["protocol"] == "random") & (sel["target"] == tgt)]
            return float(sub["rmse_test"].mean()), float(sub["rmse_test"].std(ddof=1)), \
                   float(sub["r2_test"].mean()), float(sub["r2_test"].std(ddof=1))
        protocol = "molecule3" if p == "molecule3" else "temperature3"
        kind = "norefit" if p == "temperature3_strict" else "refit"
        row = main_summary[(main_summary["protocol"] == protocol)
                           & (main_summary["target"] == tgt)].iloc[0]
        return (float(row[f"{kind}_rmse_mean"]), float(row[f"{kind}_rmse_sd"]),
                float(row[f"{kind}_r2_mean"]), float(row[f"{kind}_r2_sd"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1),
                                   gridspec_kw=dict(wspace=0.28))
    curves = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
    protos = [("random", "随机 8:2 (n=5)", PAL["teal"]),
              ("molecule3", "分子三段 (n=5)", PAL["blue"]),
              ("temperature3_strict", "温区严格 <3000 K (n=5)", PAL["orange"]),
              ("temperature3_refit", "温区重拟合 <5000 K (n=5)", PAL["purple"])]
    x = np.arange(len(curves))
    w = 0.20

    for j, (p, lab, col) in enumerate(protos):
        st = [_stats(p, t) for t in curves]
        means, sds = [v[0] for v in st], [v[1] for v in st]
        ax1.bar(x + (j - 1.5) * w, means, yerr=sds, width=w * 0.88, color=col,
                alpha=0.88, capsize=2.0, label=lab)
    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 60)
    ax1.set_xticks(x)
    ax1.set_xticklabels([TGT_TEX[t] for t in curves], fontsize=8.4)
    ax1.set_ylabel("测试 RMSE（物理单位，对数刻度）")
    ax1.set_title("(a) 183 个双原子分子：测试 RMSE（均值 ± SD）", loc="left", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=6.4, frameon=True)
    clean_ax(ax1, "y")

    for j, (p, lab, col) in enumerate(protos):
        st = [_stats(p, t) for t in curves]
        means, sds = [v[2] for v in st], [v[3] for v in st]
        ax2.bar(x + (j - 1.5) * w, means, yerr=sds, width=w * 0.88, color=col,
                alpha=0.88, capsize=2.0, label=lab)
    ax2.axhline(0, color="#0F172A", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([TGT_TEX[t] for t in curves], fontsize=8.4)
    ax2.set_ylim(-0.25, 1.12)
    ax2.set_ylabel("测试 $R^2$（辅助指标）")
    ax2.set_title("(b) 同套协议复现“积分量稳健、$C_p$ 脆弱”分化", loc="left", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=6.4, frameon=True)
    clean_ax(ax2, "y")

    save_fig(fig, out_dirs, "fig13_diatomic_portability")


# ------------------------------------------------------------------ 图 14 (新增主图): 适用域判定图 (OOD 距离 vs 保形覆盖/归一化误差)
def make_fig14_ad_decision_map(out_dirs: list[Path]) -> None:
    mcov = pd.read_csv(C.OUT_SPLIT3 / "uq" / "molecule3" / "per_molecule_coverage.csv")
    cm = pd.read_csv(C.OUT_SPLIT3 / "uq" / "molecule3" / "conformal_summary.csv")
    q90 = cm[np.isclose(cm["alpha"], 0.10)].set_index("target")["q"].to_dict()
    preds = pd.read_csv(C.PRED_DIR_3 / "predictions_molecule3_test_norefit.csv")
    best_m = pd.read_csv(C.METRIC_DIR_3 / "best_models_molecule3.csv").set_index("target")["model"].to_dict()

    # 与 §2.5 一致：在训练集标准化的 22 维特征空间计算分子级 5 近邻距离，
    # 再用训练集分子距离的均值/SD 标准化测试分子（而非用测试集自身统计量）。
    df_all = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    sp = pd.read_csv(C.METRIC_DIR_3 / "split_molecule3.csv")
    df_all = df_all.drop_duplicates("molecule").merge(sp[["molecule", "split"]], on="molecule", how="inner")
    tr_m = df_all[df_all["split"] == "train"]
    te_m = df_all[df_all["split"] == "test"]
    feat22 = ["De/eV", "D0/eV", "Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1",
              "Be_A", "Be_B", "Be_C", "re1/ Å", "re2/ Å", "angle", "M", "EleX",
              "number1", "number2", "number3", "M1", "M2", "M3", "Ele1", "Ele2", "Ele3"]
    Xtr = tr_m[feat22].to_numpy(float)
    Xte = te_m[feat22].to_numpy(float)
    mu, sd = Xtr.mean(0), np.where(Xtr.std(0) > 1e-12, Xtr.std(0), 1.0)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    from scipy.spatial.distance import cdist
    d_tr = np.sort(cdist(Ztr, Ztr), axis=1)[:, 1:6].mean(axis=1)
    d_te = np.sort(cdist(Zte, Ztr), axis=1)[:, :5].mean(axis=1)
    z_te = (d_te - d_tr.mean()) / d_tr.std()
    mol_ood = pd.DataFrame({"molecule": te_m["molecule"].to_numpy(), "knn_z": z_te})

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4), sharex=True)
    tgts = ["Cp", "S", "fH", "fG"]
    panels = ["(a)", "(b)", "(c)", "(d)"]
    for ax, tgt, pan in zip(axes.ravel(), tgts, panels):
        bm = best_m[tgt]
        p_t = preds[(preds["target"] == tgt) & (preds["model"] == bm)].copy()
        p_t["abs_err"] = (p_t["y_pred"] - p_t["y_true"]).abs()
        m_err = p_t.groupby("molecule", as_index=False)["abs_err"].mean()
        cov_t = mcov[mcov["target"] == tgt][["molecule", "coverage_90"]]
        g = mol_ood.merge(m_err, on="molecule").merge(cov_t, on="molecule")
        q = float(q90[tgt])
        g["err_ratio"] = g["abs_err"] / max(q, 1e-9)

        ok = g["coverage_90"] >= 0.80
        mid = (g["coverage_90"] >= 0.50) & (g["coverage_90"] < 0.80)
        low = g["coverage_90"] < 0.50

        ax.axhspan(0.0, 1.0, color="#ECFDF5", alpha=0.55, zorder=0)
        ax.axhline(1.0, color=PAL["red"], ls="--", lw=1.2, label=r"$|e| = \hat{q}_{90}$ 边界" if tgt == "Cp" else None)
        ax.axvline(0.0, color="#64748B", ls=":", lw=1.0)
        ax.axvline(1.5, color=PAL["red"], ls="--", lw=1.2,
                   label=r"拒答阈值 $z_{\mathrm{5NN}}=1.5$" if tgt == "Cp" else None)

        ax.scatter(g.loc[ok, "knn_z"], g.loc[ok, "err_ratio"], c=PAL["teal"], s=52,
                   edgecolors="#0F172A", lw=0.6, zorder=4, label="高覆盖 (≥80%)" if tgt == "Cp" else None)
        ax.scatter(g.loc[mid, "knn_z"], g.loc[mid, "err_ratio"], c=PAL["amber"], s=56, marker="s",
                   edgecolors="#0F172A", lw=0.6, zorder=5, label="中覆盖 (50–80%)" if tgt == "Cp" else None)
        ax.scatter(g.loc[low, "knn_z"], g.loc[low, "err_ratio"], c=PAL["red"], s=68, marker="^",
                   edgecolors="#0F172A", lw=0.7, zorder=6, label="尾部失效 (<50%)" if tgt == "Cp" else None)

        # 标注误差最大的 2 个测试分子
        top2 = g.nlargest(2, "err_ratio")
        for k, (_, r) in enumerate(top2.iterrows()):
            ax.annotate(fmt_formula(r["molecule"]),
                        xy=(r["knn_z"], r["err_ratio"]),
                        xytext=(5, 6 if k == 0 else -12), textcoords="offset points",
                        fontsize=7.8, fontweight="bold", color="#1E293B")

        ax.set_title(f"{pan} {TGT_TEX[tgt]}（$\\hat{{q}}_{{90}}$ = {q:.2f}）", loc="left", fontweight="bold")
        ax.set_ylabel(r"逐分子平均误差 / $\hat{q}_{90}$")
        ax.set_ylim(0, max(1.55, float(g["err_ratio"].max()) * 1.18))
        clean_ax(ax, "both")
        if tgt == "Cp":
            ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92, ncol=2)

    for ax in axes[1, :]:
        ax.set_xlabel(r"标准化 5 近邻距离 $z_{\mathrm{5NN}}$（训练集均值/SD 标准化；0 = 训练中枢）")
    fig.suptitle("分子外推适用域判定图：5 近邻分布外距离与同模型 90% 保形区间覆盖联合诊断（24 测试分子）",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_fig(fig, out_dirs, "fig14_ad_decision_map")


# ------------------------------------------------------------------ SI 补充图
def make_si_figures(out_dirs: list[Path]) -> None:
    # SI 图 S0: 数据整理与 10176 -> 10127 缺行对账流程图
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    ax.set_xlim(0, 9.0)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    nodes = [
        (0.20, 2.55, 2.35, 1.15, "#EFF6FF", "#3B75AF",
         "理论满网格", "159 分子 × 64 温度档\n= 10,176 单元"),
        (3.25, 2.55, 2.50, 1.15, "#FFF7ED", "#E76F51",
         "源表固有缺行 (−48 行)", "• 15 物种缺 {250,350,450 K}: −45\n• S$_3$ 起于 298 K 缺低温 3 点: −3"),
        (6.45, 2.55, 2.35, 1.15, "#FEF2F2", "#C44536",
         "清洗剔除 (−1 行)", "• S$_3$ @ 298 K 定义冲突\n  ($\\Delta S=35.4$): −1 行\n• 修复 384 处非标准空格"),
        (0.20, 0.45, 4.10, 1.40, "#ECFDF5", "#2A9D8F",
         "有效清洗主表：10,127 行 × 23 维特征 × 7 目标",
         "• 159 分子全覆盖（298 K 参考点 158 分子，0 缺失值）\n• 恒等式闭合残差 ≤ 0.005 J·mol$^{-1}$·K$^{-1}$ / 0.069\n• SHA-256 前后校验: 95C7347C…1743C0CB"),
        (4.70, 0.45, 4.10, 1.40, "#F5F3FF", "#7B68A6",
         "物性审计与分层标签（不进入 23 维特征）",
         "• 构型: 79 线性 / 80 弯曲；含金属 86 / 含氢 30\n• 电子奇偶: 43 奇数开壳层 ($g_0 \\geq 2$) / 116 偶数电子\n• 定值分层: 94 光谱定值 / 65 估算；16 高偏差；2 异构体"),
    ]
    for x, y, w, h, fc, ec, title, body in nodes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
                                    facecolor=fc, edgecolor=ec, lw=1.4))
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                fontsize=9.4, fontweight="bold", color=ec)
        ax.text(x + 0.12, y + h - 0.44, body, ha="left", va="top",
                fontsize=8.1, color="#1E293B", linespacing=1.42)
    ak = dict(arrowstyle="-|>,head_width=0.25,head_length=0.30", color="#475569", lw=1.5)
    ax.annotate("", xy=(3.20, 3.12), xytext=(2.60, 3.12), arrowprops=ak)
    ax.annotate("", xy=(6.40, 3.12), xytext=(5.80, 3.12), arrowprops=ak)
    ax.annotate("", xy=(2.25, 1.90), xytext=(7.62, 2.50),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.30",
                                color="#2A9D8F", lw=1.5, connectionstyle="arc3,rad=-0.12"))
    ax.annotate("", xy=(4.65, 1.15), xytext=(4.35, 1.15), arrowprops=ak)
    save_fig(fig, out_dirs, "fig_si_data_flow")

    # SI 图 S1: 物理注入四模式机制示意（由原图 3 移入 SI）
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    ax.set_xlim(0, 9.2)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    items = [
        (0.15, 2.55, "#F1F5F9", "#64748B", "I 直接回归", r"$\hat{y}=f(\mathbf{x})$", "无物理通道（23 维逐点）"),
        (0.15, 1.75, "#EFF6FF", "#3B75AF", "II 解析基线残差 (Δ-ML)", r"$\hat{y}=b(\mathbf{x})+g(\mathbf{x})$", "RRHO 先验剥离温度主趋势"),
        (0.15, 0.95, "#ECFDF5", "#2A9D8F", "IIIa / IIIb 配分函数", r"$\hat{y}=\mathcal{F}(\hat{\mathbf{a}}(\mathbf{m}),T)$", r"构造性闭合 $\Phi=S-1000\Delta H/T$"),
        (0.15, 0.15, "#FFF7ED", "#E76F51", "IV 学习基线残差", r"$\hat{y}=\mathcal{F}(\mathbf{x})+g(\mathbf{x})$", r"训练目标 $y-F_{\rm OOF}$"),
    ]
    for x, y, fc, ec, name, eq, note in items:
        ax.add_patch(FancyBboxPatch((x, y), 8.9, 0.65, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    facecolor=fc, edgecolor=ec, lw=1.2))
        ax.text(x + 0.20, y + 0.32, name, va="center", ha="left", fontsize=8.6, fontweight="bold", color=ec)
        ax.text(x + 3.05, y + 0.32, eq, va="center", ha="left", fontsize=9.0, color="#0F172A")
        ax.text(x + 5.95, y + 0.32, note, va="center", ha="left", fontsize=8.0, color="#334155")
    ax.set_title("直接回归、解析残差与配分函数输出", fontsize=9.5, fontweight="bold", pad=6)
    save_fig(fig, out_dirs, "fig_si_injection_schematic")

    # SI 图 S2: 跨段条件斜率相对漂移完整 7×23 热图（由原图 10 移入 SI）
    inv = pd.read_csv(C.OUT_SPLIT3 / "causal" / "invariance_summary_all.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True)
    for ax, proto, title in zip(axes, ("molecule3", "temperature3"),
                                ("(a) 分子三段划分：7 × 23 条件斜率相对漂移 Δβ",
                                 "(b) 温区三段划分：7 × 23 条件斜率相对漂移 Δβ")):
        sub = inv[inv["protocol"] == proto]
        piv = sub.pivot(index="target", columns="feature", values="delta_beta").reindex(
            index=list(C.TARGET_ORDER), columns=list(C.FEATURE_COLUMNS))
        im = ax.imshow(np.clip(piv.to_numpy(float), 0.0, 1.0), cmap="RdYlBu_r",
                       vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_yticks(range(len(C.TARGET_ORDER)))
        ax.set_yticklabels([TGT_TEX[t] for t in C.TARGET_ORDER], fontsize=8.2)
        ax.set_title(title, loc="left", fontweight="bold")
    axes[1].set_xticks(range(len(C.FEATURE_COLUMNS)))
    # Compact mathematical labels keep all 23 columns legible at 90 degrees.
    short_labels = [
        r"$D_e$", r"$D_0$", r"$\nu_1$", r"$\nu_3$", r"$\nu_2$",
        r"$A$", r"$B$", r"$C$", r"$r_1$", r"$r_2$", r"$\theta$", r"$M$",
        r"$\Delta\chi$", r"$Z_1$", r"$Z_2$", r"$Z_3$",
        r"$m_1$", r"$m_2$", r"$m_3$", r"$\chi_1$", r"$\chi_2$", r"$\chi_3$", r"$T$",
    ]
    axes[1].set_xticklabels(short_labels, rotation=90, ha="center", fontsize=7.5)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02)
    cb.set_label(r"相对漂移 $\Delta\beta$（截断上限 1.0，蓝=稳定，红=不稳定）", fontsize=8.0)
    save_fig(fig, out_dirs, "fig_si_invariance_heatmaps")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", action="append", default=[],
                    help="附加输出目录（可多次传入）")
    args = ap.parse_args()

    out_dirs = [C.OUT_SPLIT3 / "revision_figures"]
    for o in args.out:
        out_dirs.append(Path(o))

    setup_style()
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    print(f"生成大修版图表 → {[str(d) for d in out_dirs]}", flush=True)

    make_fig01_workflow(out_dirs)
    make_fig02_chemical_space(df, out_dirs)
    make_fig03_nested_cv_cd(out_dirs)
    make_fig04_split_protocol_compare(out_dirs)
    make_fig05_baseline_gain_g0(out_dirs)
    make_fig06_parity_grid(df, out_dirs)
    make_fig07_learning_curve_lofo(out_dirs)
    make_fig08_temp_extrap_gap(out_dirs)
    make_fig09_failure_curves(df, out_dirs)
    make_fig10_uq_complete(out_dirs)
    make_fig11_injection_pseudo_offset(out_dirs)
    make_fig12_sensitivity_compact(out_dirs)
    make_fig13_diatomic(out_dirs)
    make_fig14_ad_decision_map(out_dirs)
    make_si_figures(out_dirs)
    # 同步生成二轮升级主图（防止旧版 fig03/fig04 覆盖升级版）
    import generate_round2_figures as r2f
    r2f.make_fig02_panorama(out_dirs)
    r2f.make_fig03_nested_and_block_perm(out_dirs)
    r2f.make_fig04_four_protocols_matched(out_dirs)
    r2f.make_fig15_burcat40_allmodels(out_dirs)
    print("全部正文/备选主图 + SI 补充图（含二轮升级图）生成完成！", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
