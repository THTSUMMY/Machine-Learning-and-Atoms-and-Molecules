#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成六张主图。图 3 至图 5 读取 controlled_review 下的同预算、替换消融与外部复核结果。"""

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
        "pdf.fonttype": 42,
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
        "• B 为解析基线，F 为学习的配分函数基线",
        body_fs=7.4)

    box(7.65, 4.45, 3.40, 1.48, "#FFF1F2", "#C44536",
        "3. 独立外部验证：Burcat-40 (零重拟合)",
        "• 40 非 JANAF 气相分子（2470 行，0/40 化学计量重叠）\n"
        "• 37 已见元素分子，3 含 Ge，10 带 G3B3 标记\n"
        "• 21 维输入，模型族与超参数由 JANAF 确定",
        body_fs=7.3)

    # Middle row: 4 Protocols (RQ1)
    protos = [
        (0.15, 2.22, 2.55, 1.72, "#F0F9FF", "#0284C7",
         "① 随机行与整分子",
         "• 两种划分均为 5 轮 × 5 折\n• 逐折匹配行数与拟合种子\n• 每族固定一组参数\n• 逐族计算误差比值"),
        (2.90, 2.22, 2.70, 1.72, "#F5F3FF", "#6D28D9",
         "② 5×5 重复分组嵌套 CV",
         "• 按分子整组切分 (~127 / ~32)\n• 内层 3 折分组调参\n• 单独报告分层误差\n• 用于外部研究的模型族选择"),
        (5.80, 2.22, 2.55, 1.72, "#FEFCE8", "#B45309",
         "③ 分子外推三段 (70/15/15)",
         "• 111 / 24 / 24 分子零重叠\n• 调参与覆盖率诊断\n• 消融合并训练与验证段\n• 5 种子更换测试分子"),
        (8.55, 2.22, 2.50, 1.72, "#FFF7ED", "#C2410C",
         "④ 温区外推三段 (<3k/<5k/≥5k)",
         "• <3000 K 或 <5000 K 拟合\n• ≥5000 K 共同测试\n• 固定参数重复 5 个种子\n• 温区跨度与样本量均改变"),
    ]
    for x, y, w, h, fc, ec, title, body in protos:
        box(x, y, w, h, fc, ec, title, body, title_fs=8.8, body_fs=7.5)

    # Bottom verification bar
    p_bot = FancyBboxPatch((0.15, 0.22), 10.90, 1.50, boxstyle="round,pad=0.05,rounding_size=0.10",
                           facecolor="#F8FAFC", edgecolor="#475569", linewidth=1.3)
    ax.add_patch(p_bot)
    ax.text(5.60, 1.58, "统计口径与结果解读",
            ha="center", va="top", fontsize=9.2, fontweight="bold", color="#334155")
    ax.text(0.32, 1.24,
            "• 表 2 与图 3：先汇总每轮折外预测，再比较五轮 RMSE 均值。按分子配对重采样 2000 次，保留同一分子全部温点。\n"
            "• 图 4：分别替换训练扣除项和预测加回项，固定二阶段输入与学习器。图 6：报告固定测试集的实测区间覆盖率。\n"
            "• 图 5：按文献标记、元素覆盖与几何来源分层。按热容误差划分的子集用于事后诊断。",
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


# ------------------------------------------------------------------ Fixed-budget and replacement comparisons

REVIEW = C.OUT_SPLIT3 / "controlled_review"
TGT = list(C.TARGET_ORDER)
LAB = [r"$C_p$",r"$S^\circ$",r"$\Phi$",r"$\Delta H$",r"$\Delta_f H$",r"$\Delta_f G$",r"$\lg K_f$"]
INK, BLUE, TEAL, RED = "#172f48","#315c9f","#007f77","#b44826"


def _matrix(ax, values, columns, labels, title, ref=0):
    # Display absolute RMSE with shading relative to the reference within each row.
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("relative",["#68c7b4","#f6f8fa","#f1a781"])
    score = np.log2(values/values[:,[ref]])
    ax.imshow(score, aspect="auto", cmap=cmap, vmin=-1,vmax=1)
    for i,row in enumerate(values):
        for k,x in enumerate(row):
            ax.text(k,i,f"{x:.3f}" if x<10 else f"{x:.2f}",ha="center",va="center",
                    fontsize=10,color=INK,fontweight="bold" if x==min(row) else "normal")
    ax.set_xticks(range(len(columns)),columns,fontsize=9.5)
    ax.set_yticks(range(len(labels)),labels,fontsize=10)
    ax.tick_params(length=0,pad=6)
    ax.xaxis.tick_top()
    ax.set_title(title,loc="left",color=INK,weight="bold",pad=12,fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    for j in range(1,len(labels)):
        ax.axhline(j-.5,color="white",lw=2)
    for j in range(1,len(columns)):
        ax.axvline(j-.5,color="white",lw=2)


def make_fig03_rq1_protocols(out_dirs):
    d=pd.read_csv(REVIEW/"budget_summary.csv").set_index(["model","target"])
    fig,axes=plt.subplots(1,4,figsize=(11,4.45),sharey=True,sharex=True)
    for ax,m in zip(axes,["RF","HGB","XGB","NN"]):
        a=d.loc[m].loc[TGT]
        ax.axvline(1,color="#60748a",ls="--")
        for i,r in enumerate(a.itertuples()):
            col=TEAL if r.ratio>=1 else RED
            ax.plot([r.lo,r.hi],[i,i],color=col,lw=2)
            ax.plot(r.ratio,i,"o",color=col,ms=5.5)
            ax.annotate(f"{r.ratio:.2f}",(r.ratio,i),xytext=(0,6),textcoords="offset points",
                        ha="center",fontsize=9,color=INK)
        ax.set_xscale("log")
        ax.set_title(m,weight="bold",fontsize=12,color=INK)
        clean_ax(ax,"x")
        ax.set_xticks([.5,1,2,5,10,20,50],["0.5","1","2","5","10","20","50"])
        ax.tick_params(which="minor",bottom=False)
    axes[0].set_yticks(range(7),LAB,fontsize=11)
    axes[0].set_ylim(6.5,-.7)
    axes[0].set_xlim(min(.37,d.lo.min()*.7),max(60,d.hi.max()*1.2))
    fig.subplots_adjust(wspace=.13,bottom=.19)
    fig.text(.52,.045,"整分子 / 随机行 RMSE 倍数（对数轴）    ·    虚线为 1    ·    线段为配对分子重采样 95% 区间",ha="center",fontsize=10,color=INK)
    save_both(fig,"fig03_rq1_protocols_perm",out_dirs)


def make_fig04_rq2_physics_injection(out_dirs):
    d=pd.read_csv(REVIEW/"replacement_summary.csv").set_index(["protocol","base","target"]).sort_index()
    fig,axes=plt.subplots(2,2,figsize=(10,5.55))
    for i,(p,title) in enumerate([("molecule3","整分子留出"),("temperature3_strict3000","严格温区外推")]):
        for j,m in enumerate(["rf","nn"]):
            cols=["BB","BF","FB","FF"]
            a=d.loc[(p,m)].loc[TGT[:4],cols]
            _matrix(axes[i,j],a.to_numpy(),cols,LAB[:4],f"({'abcd'[i*2+j]})  {title}  ·  {m.upper()}")
    fig.subplots_adjust(wspace=.22,hspace=.70,bottom=.13,top=.86)
    fig.text(.5,.025,"首字母为训练扣除项，次字母为预测加回项。相对 BB，青色表示误差下降，橙色表示上升。",ha="center",color=INK,fontsize=10)
    save_both(fig,"fig04_rq2_physics_injection",out_dirs)


def make_fig05_rq3_burcat_stratified(out_dirs):
    d=pd.read_csv(REVIEW/"external_summary.csv")
    fig=plt.figure(figsize=(11,7.6))
    grid=fig.add_gridspec(2,4,height_ratios=[1,1.38],hspace=.42,wspace=.32)
    methods=["parity","unit","recorded","Ridge","direct","parity_Ridge","parity_ML","recorded_ML"]
    vals=d[d.group=="all"].pivot(index="target",columns="method",values="rmse").loc[TGT[:4],methods]
    _matrix(fig.add_subplot(grid[0,:]),vals.to_numpy(),
            ["奇偶 B","单位 B","查表 B","岭回归","直接 ML","奇偶+岭","奇偶+ML","查表+ML"],LAB[:4],
            "(a)  Burcat 全库 RMSE   ·   以奇偶 RRHO 为参照，青色较低，橙色较高")
    order=["all","G3B3","other_source","seen","Ge","seen_other","exp_geometry","other_geometry"]
    labels=["全库","含 G3B3 标记","其余来源","已见元素","含 Ge","已见且无标记","实验几何","其他几何"]
    for k,t in enumerate(TGT[:4]):
        ax=fig.add_subplot(grid[1,k])
        a=d[(d.method=="parity_ML")&(d.target==t)].set_index("group").loc[order]
        ax.axvline(0,color="#60748a",ls="--",lw=1)
        for i,r in enumerate(a.itertuples()):
            color=RED if r.diff>0 else TEAL
            ax.plot([r.diff_lo,r.diff_hi],[i,i],color=color,lw=2)
            ax.plot(r.diff,i,"o",color=color,ms=5)
        ax.set_title(f"({'bcde'[k]})  "+LAB[k],fontsize=11,weight="bold",color=INK)
        ax.set_yticks(range(len(labels)),[f"{l} ({n})" for l,n in zip(labels,a.n_mol)] if k==0 else [],fontsize=9)
        ax.set_ylim(7.6,-.6)
        clean_ax(ax,"y")
        ax.locator_params(axis="x",nbins=5)
    fig.text(.53,.036,"奇偶基线加残差模型 − 奇偶基线的 RMSE 差及配对 95% 区间    ·    负值表示改善，各面板独立刻度",ha="center",color=INK,fontsize=10)
    save_both(fig,"fig05_rq3_burcat_stratified",out_dirs)


def make_fig06_empirical_coverage(df_janaf,out_dirs):
    uq=C.OUT_SPLIT3/"uq"
    fig,(a,b)=plt.subplots(1,2,figsize=(10.2,4.1),sharey=True)
    cov=pd.read_csv(uq/"molecule3/per_molecule_coverage.csv")
    for ax in (a,b):
        ax.axhline(.9,color=RED,ls="--",lw=1)
        ax.set_xticks(range(7),LAB,fontsize=10)
        ax.set_ylim(-.03,1.06)
        clean_ax(ax)
    for k,(p,name,color) in enumerate([("molecule3","整分子",TEAL),("temperature3","严格温区",BLUE)]):
        d=pd.read_csv(uq/p/"conformal_summary.csv")
        d=d[np.isclose(d.alpha,.1)].set_index("target").loc[TGT]
        assert set(d.conformal_mode)=={"same_train_only_model"}
        a.bar(np.arange(7)+(.18 if k else -.18),d.coverage,width=.34,label=name,color=color)
    for i,t in enumerate(TGT):
        y=np.sort(cov[cov.target==t].coverage_90.to_numpy())
        assert len(y)==24
        b.scatter(i+np.linspace(-.22,.22,len(y)),y,color=TEAL,alpha=.78,s=15)
        b.plot([i-.28,i+.28],[np.median(y)]*2,color=INK,lw=1.6)
    a.legend(loc="lower center",frameon=True,framealpha=.97,ncol=2,fontsize=9)
    for ax,title in zip((a,b),["(a)  测试行覆盖率  ·  虚线为名义 90%","(b)  24 个留出分子的覆盖率  ·  横线为中位数"]):
        ax.set_title(title,color=INK,loc="left",weight="bold",pad=10,fontsize=10.5)
    a.set_ylabel("实测覆盖率",fontsize=10)
    fig.subplots_adjust(wspace=.09)
    save_both(fig,"fig06_empirical_coverage",out_dirs)



def make_si_examples(out_dirs):
    """Draw individual curves with the same data and fits as UQ and the A-E comparison."""
    sys.path.insert(0, str(ROOT / "tools"))
    import revision_breakthrough_control as ext
    from threadpoolctl import threadpool_limits

    def features(source, provenance, column):
        g0 = pd.read_csv(provenance).set_index("molecule")[column].to_dict()
        return ext.attach_g0_baselines(ext.statistical_thermo.build_physics_features(pd.read_csv(source)),g0)

    train = features(C.CLEAN_CSV, ext.JANAF_G0_PROV, "g0_true")
    test = features(ext.EXT_CSV, ext.BURCAT_PROV, "g0_burcat")
    params, family, _ = ext.load_mode_params_and_prespec()
    fill = feature_builder.train_fill(train, np.arange(len(train)))
    with threadpool_limits(1):
        for cfg,mode,shell,logg in ext.CONFIGS:
            if cfg[0] not in "ADE":
                continue
            x,y = [ext.build_feature_frame(df,fill,use_shell=shell,use_lng0=logg) for df in (train,test)]
            for t in ["S","Cp"]:
                b = ext.baseline_map_for_mode(mode)[t]
                m = family[t]
                p = params[t,m].copy()
                if t=="Cp":
                    p["n_jobs"]=1
                test[t+cfg[0]]=ext.fit_predict_with_matrices(train,test,x,y,t,m,p,b).y_pred.to_numpy()
    uq = pd.read_csv(C.OUT_SPLIT3/"uq/molecule3/conformal_summary.csv")
    row = uq[(uq.target=="Cp") & np.isclose(uq.alpha,.1)].iloc[0]
    pred = pd.read_csv(C.OUT_SPLIT3/"predictions/predictions_molecule3_test_norefit.csv")
    sel = pred[(pred.target=="Cp")&(pred.model==row.model)&(pred.molecule=="MoBr2")]
    mo = train[train.molecule=="MoBr2"].merge(sel,on=["molecule","T/K"],validate="one_to_one").sort_values("T/K")
    assert len(mo)==64 and np.allclose(mo.Cp,mo.y_true)
    fig,axes=plt.subplots(2,2,figsize=(10,6.7),layout="constrained")
    a,b,c,d = axes.flat
    def panel(ax,frame,t,title,lines):
        x=frame["T/K"].to_numpy()
        ax.plot(x,frame[t],color=INK,lw=2.1,label="表值")
        colors=[RED,TEAL,BLUE,"#925aa1"]
        for (col,name),color,ls in zip(lines,colors,["--","-","-.",":"]):
            ax.plot(x,frame[col],color=color,lw=1.9,ls=ls,label=name)
        ax.set_title(title,loc="left",color=INK,weight="bold",fontsize=11)
        ax.set_xlabel("T (K)")
        ax.set_ylabel((LAB[0] if t=="Cp" else LAB[1])+r"  (J mol$^{-1}$ K$^{-1}$)")
        clean_ax(ax)
        ax.legend(loc="best",framealpha=.9,fontsize=8,ncol=2)
    a.fill_between(mo["T/K"],mo.y_pred-row.q,mo.y_pred+row.q,color=TEAL,alpha=.18,label="名义 90% 区间")
    panel(a,mo,"Cp",r"(a)  JANAF   ·   MoBr$_2$",[("cp_harmonic","RRHO"),("y_pred","NN 残差")])
    def molecule(name):
        return test[test.molecule==name].sort_values("T/K")
    panel(b,molecule("C2O"),"S",r"(b)  Burcat   ·   C$_2$O",
          [("s_harmonic",r"$g_0=1$"),("s_harmonic_g0true",r"$g_0=3$")])
    panel(c,molecule("GeCl2"),"S",r"(c)  Burcat   ·   GeCl$_2$",[("S"+k,"HGB "+k) for k in "ADE"])
    panel(d,molecule("BrOBr"),"Cp","(d)  Burcat   ·   BrOBr",
          [("cp_harmonic","RRHO")]+[("Cp"+k,"RF "+k) for k in "ADE"])
    save_both(fig,"fig_si_examples",out_dirs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", action="append", default=[])
    ap.add_argument("--examples",action="store_true",help="Refit A/D/E for the supporting example curves")
    args = ap.parse_args()
    out_dirs = [Path(p) for p in args.out] if args.out else DEFAULT_OUT_DIRS

    setup_style()
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    print(f"生成正文六张图 → {[str(d) for d in out_dirs]}", flush=True)
    make_fig01_workflow_panorama(out_dirs)
    make_fig02_chemical_space_burcat(df, out_dirs)
    make_fig03_rq1_protocols(out_dirs)
    make_fig04_rq2_physics_injection(out_dirs)
    make_fig05_rq3_burcat_stratified(out_dirs)
    make_fig06_empirical_coverage(df, out_dirs)
    if args.examples:
        make_si_examples(out_dirs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())