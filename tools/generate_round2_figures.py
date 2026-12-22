#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成第二轮修回新增与升级出版级图表（白底马卡龙淡雅配色，≥7 pt 可读字号）：
  1. fig02_data_splitting_panorama.pdf/.png   — 数据使用与四协议+跨库外部验证全景图（必做 #1）
  2. fig03_nested_cv_cd.pdf/.png              — 5×5 嵌套分布 + 159 分子块置换零分布与成对 CI（必做 #5, 治 M2）
  3. fig04_split_protocol_compare.pdf/.png    — 同 5 次重复放大倍数（带 95% CI）与 5 种子排秩斜率图（治 M1）
  4. fig15_external_burcat40.pdf/.png         — Burcat-40 全 4 模型 + L0 + JANAF 嵌套（标 † 预选模型，治 M3）
同时计算适用域判定图的可操作拒答率（z_5nn > 1.5 与 |e|/q90 > 1.0）供 §2.6 与图 9 引用。
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_split3"
OUT_DIRS = [
    Path(r"E:\重要备份\A石晋豪\研究生\科研论文产出\Paper\20261212\figures"),
    OUT / "figures",
    OUT / "revision_figures",
]

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.9,
})

# Macaron pastel palette
C_BLUE   = "#8ECAE6"
C_MINT   = "#A8E6CF"
C_LAV    = "#B8A9C9"
C_PEACH  = "#FFD3B6"
C_CORAL  = "#FFAAA5"
C_PINK   = "#F7CAC9"
C_GRAY   = "#CBD5E1"
C_DARK   = "#1E293B"
C_MUTED  = "#475569"


def save_both(fig: plt.Figure, stem: str, out_dirs: list[Path] | None = None) -> None:
    targets = out_dirs if out_dirs is not None else OUT_DIRS
    for d in targets:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=350, bbox_inches="tight")
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {stem}.pdf/.png")


def make_fig02_panorama(out_dirs: list[Path] | None = None) -> None:
    """Mandatory #1: Data Usage & Splitting Panorama (JANAF 10176->10127 + 4 Protocols + Burcat-40)."""
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 6.0)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, body, title_fs=9.3, body_fs=7.9):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
                           facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=ec)
        ax.text(x + 0.10, y + h - 0.46, body, ha="left", va="top",
                fontsize=body_fs, color=C_DARK, linespacing=1.40)

    # Top row: Source -> Audit -> Clean Master (Left/Center) + Burcat-40 External (Right)
    box(0.15, 4.45, 2.95, 1.35, "#EFF6FF", "#2B6CB0",
        "NIST-JANAF 第四版源表",
        "• 159 气相三原子 × 64 温点 = 10176 格\n• 缺行精确对账 (−49 行)：15 物种缺\n  {250,350,450 K}(−45)、$\\mathrm{S}_3$(−3)、异常(−1)",
        body_fs=7.8)

    box(3.55, 4.45, 3.20, 1.35, "#ECFDF5", "#2A9D8F",
        "主表：10127 行 × 23 维 × 7 目标",
        "• 0 缺失；22 光谱/组成常数 + 温度 T\n• 4 曲线统一闭式 RRHO Δ-ML (b+g)\n• 3 生成量直接回归 + 298 K 逐分子审计",
        body_fs=7.8)

    box(7.20, 4.45, 3.25, 1.35, "#FFF1F2", "#C44536",
        "独立外部库：Burcat-40 (零重叠)",
        "• 40 非 JANAF 气相三原子 (2470 行)\n• 化学计量 0/40 重叠；37 同元素 + 3 Ge\n• 全 159 分子拟合 → 零重拟合推理 (测 1 次)",
        body_fs=7.8)

    # Bottom row: 4 internal protocols + Mol-3 & Conformal
    box(0.15, 2.20, 2.40, 1.75, "#F0F9FF", "#0284C7",
        "① 随机 8:2（插值上界）",
        "• 行级切分（非泄漏隔离）\n• 80% 训 / 20% 测 (2026 行)\n• 5 轮重复，内切 15% 选模\n• 测试评估：5 轮均值估计方差",
        title_fs=8.8, body_fs=7.6)

    box(2.78, 2.20, 2.55, 1.75, "#F5F3FF", "#6D28D9",
        "② 5×5 重复分组嵌套 CV",
        "• 按分子整组切分（零重叠）\n• ~127 分子训 / ~32 分子测\n• 内层 3 折分组独立调参选模\n• 25 外层折汇总 + CV+ 保形",
        title_fs=8.8, body_fs=7.6)

    box(5.55, 2.20, 2.40, 1.75, "#FEFCE8", "#B45309",
        "③ 分子外推三段（70/15/15）",
        "• 111 / 24 / 24 分子（零重叠）\n• 7064 / 1533 / 1530 行\n• 验证段：30 组选模 + 保形校准\n• 测试段：终评 + 适用域判定图",
        title_fs=8.8, body_fs=7.6)

    box(8.17, 2.20, 2.28, 1.75, "#FFF7ED", "#C2410C",
        "④ 双上限温区外推三段",
        "• 训 <3000 K (5198 行, 33 温点)\n• 验 3000–5000 K (3180 行)\n• 测 ≥5000 K (1749 行, 11 温点)\n• 5 种子双报：严格 vs 重拟合",
        title_fs=8.8, body_fs=7.6)

    # Bottom audit ribbon
    p_bot = FancyBboxPatch((0.15, 0.25), 10.30, 1.45, boxstyle="round,pad=0.05,rounding_size=0.10",
                           facecolor="#F8FAFC", edgecolor="#475569", linewidth=1.3)
    ax.add_patch(p_bot)
    ax.text(5.30, 1.56, "测试段使用隔离与可复核边界（跨协议绝不回改超参数与选模规则）",
            ha="center", va="top", fontsize=9.2, fontweight="bold", color="#334155")
    ax.text(0.30, 1.24,
            "• 统计独立性修正：5×5 嵌套折外评估以 159 个独立分子为抽样块执行 10,000 次分子块置换检验（保护同分子 5 独立目标相关性），辅以目标级 n=5 检验。\n"
            "• 外部无选模泄漏：Burcat-40（2470 行）不参与任何训练、调参或模型族筛选，报告全 4 模型结果并锁定 JANAF 嵌套 CV 预先选定模型（† 标注）。\n"
            "• 扩展复核：留一化学族（9 族）/ 留一元素（8 元素）外推、11 外部/解析 + 4 Δ-ML 同 5 折对标（统一固定超参）及 183 双原子同源表复核。",
            ha="left", va="top", fontsize=7.9, color=C_DARK, linespacing=1.42)

    arr = dict(arrowstyle="-|>,head_width=0.24,head_length=0.30", color="#475569", lw=1.4)
    ax.annotate("", xy=(3.52, 5.12), xytext=(3.13, 5.12), arrowprops=arr)
    ax.annotate("", xy=(7.17, 5.12), xytext=(6.78, 5.12), arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.30", color="#C44536", lw=1.5, ls="--"))
    # Master -> 4 protocols
    for tx in [1.35, 4.05, 6.75, 9.31]:
        ax.annotate("", xy=(tx, 3.98), xytext=(5.15, 4.43),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.26", color="#64748B", lw=1.2))
    # Protocols -> bottom audit ribbon
    for tx in [1.35, 4.05, 6.75, 9.31]:
        ax.annotate("", xy=(tx, 1.73), xytext=(tx, 2.18),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.26", color="#64748B", lw=1.1))

    save_both(fig, "fig02_data_splitting_panorama", out_dirs)


def make_fig03_nested_and_block_perm(out_dirs: list[Path] | None = None) -> None:
    """Mandatory #5 (cures M2): Nested CV fold RMSE + 159-Molecule-Block Permutation Null & Pairwise CI."""
    folds = pd.read_csv(OUT / "nested_cv" / "nested_cv_folds.csv")
    mbp = pd.read_csv(OUT / "nested_cv" / "molecule_block_permutation.csv")
    npz = np.load(OUT / "nested_cv" / "molecule_block_perm_null.npz")

    fig = plt.figure(figsize=(9.4, 9.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 0.92, 1.05], hspace=0.48)

    # Panel (a): 25-fold outer RMSE normalized to fold-mean across 4 models on 5 independent targets
    ax = fig.add_subplot(gs[0])
    t5 = ["Cp", "S", "H-H(Tr)", "fH", "fG"]
    t5_lbl = ["$C_p$", "$S^\\circ$", "$\\Delta H$", "$\\Delta_f H$", "$\\Delta_f G$"]
    m_keys = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
    m_lbls = ["RF", "HGB", "XGB", "NN"]
    m_cols = [C_BLUE, C_MINT, C_LAV, C_CORAL]

    sub_f = folds[folds["model"].isin(m_keys) & folds["target"].isin(t5)].copy()
    # Normalize each (target, repeat, fold) RMSE by the 4-model mean in that fold so all 5 independent targets share scale cleanly
    fold_ref = sub_f.groupby(["target", "repeat", "fold"])["rmse"].transform("mean")
    sub_f["rel_rmse"] = sub_f["rmse"] / fold_ref

    pos_base = np.arange(len(t5))
    offsets = [-0.27, -0.09, 0.09, 0.27]
    for mi, (mk, ml, mc) in enumerate(zip(m_keys, m_lbls, m_cols)):
        data_m = [sub_f[(sub_f["target"] == t) & (sub_f["model"] == mk)]["rel_rmse"].to_numpy() for t in t5]
        bp = ax.boxplot(data_m, positions=pos_base + offsets[mi], widths=0.15, patch_artist=True,
                        showfliers=False,
                        boxprops=dict(facecolor=mc, edgecolor="#333", lw=0.7),
                        medianprops=dict(color="#111", lw=1.1),
                        whiskerprops=dict(color="#555", lw=0.7),
                        capprops=dict(color="#555", lw=0.7))
        # legend proxy
        ax.plot([], [], color=mc, lw=6, label=ml)
    ax.axhline(1.0, color="#666", ls="--", lw=0.8, alpha=0.7)
    ax.set_xticks(pos_base)
    ax.set_xticklabels(t5_lbl, fontsize=9.5)
    ax.set_ylabel("外层折相对 RMSE\n（比四模型均值）", fontsize=8.8)
    ax.set_title("(a) 25 外层折跨五独立目标误差分布", fontsize=10.2, pad=7, loc="left", fontweight="bold")
    ax.set_ylim(0.60, 1.62)
    ax.legend(frameon=True, facecolor="white", fontsize=7.8, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.00))
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel (b): Molecule-block permutation null distribution for Omnibus Q (N=159 molecules, 10,000 perms)
    ax2 = fig.add_subplot(gs[1])
    null_Q = npz["omnibus_null_Q"]
    obs_Q = float(npz["omnibus_obs_Q"][0])
    p5_sub = mbp[mbp["scope"] == "independent_5targets"]
    p_omni = float(p5_sub["omnibus_p_perm"].iloc[0])

    ax2.hist(null_Q, bins=40, density=True, color=C_BLUE, edgecolor="#3B75AF", alpha=0.75)
    q95 = float(np.percentile(null_Q, 95))
    ax2.axvline(q95, color="#64748B", ls=":", lw=1.3)
    ax2.axvline(obs_Q, color="#C44536", ls="-", lw=2.0)
    ax2.set_xlabel("分子块平均名次离散度 $Q = \\sum (\\bar{R}_k - 2.5)^2$", fontsize=8.8)
    ax2.set_ylabel("零分布概率密度", fontsize=9.2)
    ax2.set_title("(b) 独立分子块置换全局检验 ($N=159$, 10,000 次)", fontsize=10.2, pad=7,
                  loc="left", fontweight="bold")
    ymax = ax2.get_ylim()[1]
    ax2.text(q95 - 0.0015, ymax * 0.80, f"95% 临界值\n{q95:.3f}", ha="right", va="top",
             fontsize=7.6, color="#475569")
    ax2.text(obs_Q + 0.006, ymax * 0.66,
             f"实测 $Q = {obs_Q:.4f}$\n$p_{{\\mathrm{{perm}}}} = {p_omni:.4f}$",
             ha="left", va="top", fontsize=7.8, color="#C44536",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#F1C6BE", lw=0.7, alpha=0.92))
    ax2.grid(axis="y", ls="--", alpha=0.35)

    # Panel (c): All 6 pairwise mean-rank differences with 95% molecule-bootstrap CI and Holm p-values
    ax3 = fig.add_subplot(gs[2])
    p5_ord = p5_sub.sort_values("diff_a_minus_b").reset_index(drop=True)
    y_pos = np.arange(len(p5_ord))
    for i, r in p5_ord.iterrows():
        col = "#C44536" if r["p_perm_raw"] < 0.05 else "#475569"
        ax3.errorbar(r["diff_a_minus_b"], i,
                     xerr=[[r["diff_a_minus_b"] - r["ci_lo"]], [r["ci_hi"] - r["diff_a_minus_b"]]],
                     fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3.5, markersize=5.5)
        ax3.text(0.74, i,
                 f"$p_{{raw}}$={r['p_perm_raw']:.3f};  $p_{{Holm}}$={r['p_perm_holm']:.3f}",
                 va="center", ha="right", fontsize=7.2, color="#1E293B")
    ax3.axvline(0.0, color="#666", ls="--", lw=1.0)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([f"{r['model_a']} $-$ {r['model_b']}" for _, r in p5_ord.iterrows()], fontsize=8.8)
    ax3.set_xlim(-0.44, 0.78)
    ax3.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax3.set_xlabel("分子块平均名次差 $\\Delta\\bar{R}$ [95% CI]（负值表示前者优）", fontsize=8.5)
    ax3.set_title("(c) 两两置换效应量与 Holm 校正", fontsize=10.2, pad=7, loc="left", fontweight="bold")
    ax3.grid(axis="x", ls="--", alpha=0.35)

    save_both(fig, "fig03_nested_cv_cd", out_dirs)


def make_fig04_four_protocols_matched(out_dirs: list[Path] | None = None) -> None:
    """Upgraded M1 Figure: Matched 5-repeat amplification ratios WITH 95% error bars + 5-seed slopegraph."""
    m1 = pd.read_csv(OUT / "nested_cv" / "four_protocols" / "four_protocols_matched_5rep.csv").set_index("target")
    r82 = pd.read_csv(OUT / "nested_cv" / "four_protocols" / "random82_repeated.csv")
    ncv = pd.read_csv(OUT / "nested_cv" / "nested_cv_summary.csv")
    tdr = pd.read_csv(OUT / "nested_cv" / "temperature_dual" / "temperature_dual_raw.csv")

    t_ord = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf"]
    t_lbl = ["$C_p$", "$S^\\circ$", "$\\Phi$", "$\\Delta H$", "$\\Delta_f H$", "$\\Delta_f G$", "$\\lg K_f$"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel (a): Matched 5-repeat Nested/Random82 amplification ratio with 95% CI + Temp Strict 5-seed / Random82
    ax = axes[0]
    x = np.arange(len(t_ord))
    w = 0.36
    rat_n = [float(m1.loc[t, "ratio_nested_over_random_5rep"]) for t in t_ord]
    err_lo = [float(m1.loc[t, "ratio_nested_over_random_5rep"] - m1.loc[t, "ratio_ci_lo"]) for t in t_ord]
    err_hi = [float(m1.loc[t, "ratio_ci_hi"] - m1.loc[t, "ratio_nested_over_random_5rep"]) for t in t_ord]
    rat_t = [float(m1.loc[t, "temp_strict_5seed_mean"] / m1.loc[t, "random_5rep_mean"]) for t in t_ord]

    ax.bar(x - w / 2, rat_n, w, yerr=[err_lo, err_hi], capsize=3, error_kw={"lw": 0.9, "ecolor": "#333"},
           color=C_LAV, edgecolor="#444", lw=0.7, label="5×5 嵌套（5 轮均值） / 随机 8:2（5 轮均值）")
    ax.bar(x + w / 2, rat_t, w, color=C_CORAL, edgecolor="#444", lw=0.7,
           label="温区严格 <3000 K（5 种子均值） / 随机 8:2")
    ax.axhline(1.0, color="#555", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(t_lbl, fontsize=9.5)
    ax.set_ylabel("相对随机 8:2 的 RMSE 放大倍数", fontsize=9.5)
    ax.set_ylim(0, 33.0)
    ax.set_title("(a) 同 5 轮/5 种子口径下的外推误差放大倍数（含 95% CI）", fontsize=10.0, pad=8)
    ax.legend(frameon=True, facecolor="white", fontsize=8.0, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)
    for i in range(len(t_ord)):
        dx_l = -0.07 if i in (0, 5, 6) else 0.0
        dx_r = 0.07 if i in (0, 5, 6) else 0.0
        ax.text(x[i] - w / 2 + dx_l, rat_n[i] + err_hi[i] + 0.45, f"{rat_n[i]:.1f}×", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
        ax.text(x[i] + w / 2 + dx_r, rat_t[i] + 0.45, f"{rat_t[i]:.1f}×", ha="center", va="bottom", fontsize=6.9)

    # Panel (b): 5-repeat / 5-seed mean rank slopegraph across all 4 protocols
    ax2 = axes[1]
    m_keys = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
    m_lbls = ["RF", "HGB", "XGB", "NN"]
    m_cols = ["#2B6CB0", "#2A9D8F", "#7B68A6", "#C44536"]

    r82_m = r82.groupby(["target", "model"])["rmse"].mean().reset_index()
    r82_m["r"] = r82_m.groupby("target")["rmse"].rank()
    ncv_m = ncv[ncv["model"].isin(m_keys)][["target", "model", "rmse_rep_mean"]].copy()
    ncv_m["r"] = ncv_m.groupby("target")["rmse_rep_mean"].rank()
    ts_m = tdr[tdr["regime"] == "strict_lt3000K"].groupby(["target", "model"])["rmse"].mean().reset_index()
    ts_m["r"] = ts_m.groupby("target")["rmse"].rank()
    tr_m = tdr[tdr["regime"] == "refit_lt5000K"].groupby(["target", "model"])["rmse"].mean().reset_index()
    tr_m["r"] = tr_m.groupby("target")["rmse"].rank()

    xp = np.arange(4)
    for mk, ml, mc in zip(m_keys, m_lbls, m_cols):
        ys = [
            float(r82_m[r82_m["model"] == mk]["r"].mean()),
            float(ncv_m[ncv_m["model"] == mk]["r"].mean()),
            float(ts_m[ts_m["model"] == mk]["r"].mean()),
            float(tr_m[tr_m["model"] == mk]["r"].mean()),
        ]
        ax2.plot(xp, ys, marker="o", lw=2.2, markersize=6.5, color=mc, label=ml)
        for xi, yi in zip(xp, ys):
            if ml == "HGB" and xi == 3:
                ax2.text(xi + 0.09, yi, f"{yi:.2f}", ha="left", va="center", fontsize=7.5, color=mc, fontweight="bold")
                continue
            dy = 0.16 if (ml == "HGB" and xi == 2) or (ml == "NN" and xi == 3) else -0.14
            va = "top" if dy > 0 else "bottom"
            ax2.text(xi, yi + dy, f"{yi:.2f}", ha="center", va=va, fontsize=7.5, color=mc, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(-0.35, 3.45)
    ax2.set_ylim(4.45, 0.45)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(["随机 8:2\n(5 轮)", "5×5 嵌套\n(5 轮)", "温区严格\n(<3000 K, 5 种子)", "温区重拟合\n(<5000 K, 5 种子)"], fontsize=8.6)
    ax2.set_ylabel("跨七项目标平均 RMSE 名次（越低越优）", fontsize=9.3)
    ax2.set_title("(b) 四协议 5 轮/5 种子平均模型排秩对照", fontsize=10.0, pad=8)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.3, ncol=4, loc="upper left")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    sp_ci = pd.read_csv(OUT / "nested_cv" / "four_protocols" / "cross_protocol_spearman_ci.csv", encoding="utf-8-sig")
    def _sp_txt(p_name: str, lbl: str) -> str:
        sub = sp_ci[sp_ci["pair"] == p_name].iloc[0]
        return f"{lbl} {sub['spearman_rho']:+.3f} ($p$={sub['spearman_p']:.3g})"
    sp_line = "Spearman $\\rho$ (28 单元): " + " | ".join([
        _sp_txt("Random82_5rep vs Nested_5x5", "随机 vs 嵌套"),
        _sp_txt("Random82_5rep vs TempStrict_5seed", "随机 vs 严格"),
        _sp_txt("Nested_5x5 vs TempStrict_5seed", "嵌套 vs 严格"),
    ])
    ax2.text(0.98, 0.04, sp_line,
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.6,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    plt.tight_layout()
    save_both(fig, "fig04_split_protocol_compare", out_dirs)


def make_fig15_burcat40_allmodels(out_dirs: list[Path] | None = None) -> None:
    """Mandatory #3 (cures M3): All 4 models + L0 RRHO + JANAF 5x5 Nested CV on Burcat-40 (NO post-hoc winner!)."""
    long = pd.read_csv(OUT / "external_validation" / "burcat40_tuned_allmodels.csv")
    old = pd.read_csv(OUT / "external_validation" / "burcat40_allmodels_prespecified.csv").set_index("target")
    pre = pd.read_csv(OUT / "external_validation" / "burcat40_tuned_allmodels_vs_prefamily.csv").set_index("target")
    name_map = {"random_forest": "RF", "gradient_boosting": "HGB", "xgboost": "XGB", "neural_network": "NN"}
    rows = {}
    for tgt, sub in long.groupby("target"):
        row = {"janaf_nested_rmse": float(sub["janaf_nested_rmse"].iloc[0]),
               "janaf_nested_ci_lo": float(old.loc[tgt, "janaf_nested_ci_lo"]),
               "janaf_nested_ci_hi": float(old.loc[tgt, "janaf_nested_ci_hi"]),
               "burcat_l0_rrho": float(sub["l0_rmse"].iloc[0]),
               "prespec_pooled_model": pre.loc[tgt, "prefamily_pooled_model"]}
        for _, r in sub.iterrows():
            fam = name_map[r["model"]]
            row[f"{fam}_rmse"] = float(r["rmse"])
            row[f"{fam}_ci_lo"] = float(r["rmse_ci_lo"])
            row[f"{fam}_ci_hi"] = float(r["rmse_ci_hi"])
        row["ratio_burcat_over_janaf_prespec"] = float(
            pre.loc[tgt, "prefamily_pooled_rmse"] / row["janaf_nested_rmse"])
        rows[tgt] = row
    df = pd.DataFrame.from_dict(rows, orient="index")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Panel (a): 4 thermochemical curves — JANAF Nested, Burcat L0, and ALL 4 Burcat models (RF, HGB, XGB, NN)
    t_c = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
    lbl_c = ["$C_p$\n(J·mol$^{-1}$·K$^{-1}$)", "$S^\\circ$\n(J·mol$^{-1}$·K$^{-1}$)",
             "$\\Phi$\n(J·mol$^{-1}$·K$^{-1}$)", "$\\Delta H$\n(kJ·mol$^{-1}$)"]
    x = np.arange(len(t_c))
    w = 0.135
    series_a = [
        ("JANAF 5×5 嵌套", "janaf_nested_rmse", "janaf_nested_ci_lo", "janaf_nested_ci_hi", "#94A3B8"),
        ("Burcat L0 (RRHO)", "burcat_l0_rrho", None, None, C_PINK),
        ("Burcat RF", "RF_rmse", "RF_ci_lo", "RF_ci_hi", C_BLUE),
        ("Burcat HGB", "HGB_rmse", "HGB_ci_lo", "HGB_ci_hi", C_MINT),
        ("Burcat XGB", "XGB_rmse", "XGB_ci_lo", "XGB_ci_hi", C_LAV),
        ("Burcat NN", "NN_rmse", "NN_ci_lo", "NN_ci_hi", C_CORAL),
    ]
    ax = axes[0]
    offs = np.linspace(-2.5 * w, 2.5 * w, len(series_a))
    for (lbl, col_v, col_lo, col_hi, color), off in zip(series_a, offs):
        vals = [float(df.loc[t, col_v]) for t in t_c]
        if col_lo:
            elo = [float(df.loc[t, col_v] - df.loc[t, col_lo]) for t in t_c]
            ehi = [float(df.loc[t, col_hi] - df.loc[t, col_v]) for t in t_c]
            ax.bar(x + off, vals, w, yerr=[elo, ehi], capsize=1.8, error_kw={"lw": 0.7, "ecolor": "#444"},
                   color=color, edgecolor="#333", lw=0.5, label=lbl)
        else:
            ax.bar(x + off, vals, w, color=color, edgecolor="#333", lw=0.5, label=lbl)
        # Mark pre-specified JANAF-selected model with †
        if lbl.startswith("Burcat ") and lbl != "Burcat L0 (RRHO)":
            m_tag = lbl.split()[1]
            for ti, t in enumerate(t_c):
                if df.loc[t, "prespec_pooled_model"] == m_tag:
                    top_y = float(df.loc[t, col_hi])
                    rat = float(df.loc[t, "ratio_burcat_over_janaf_prespec"])
                    ax.text(x[ti] + off, top_y + 0.45, f"†{vals[ti]:.2f}\n({rat:.2f}×)",
                            ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#B91C1C")
    ax.set_xticks(x)
    ax.set_xticklabels(lbl_c, fontsize=9.2)
    ax.set_ylabel("测试集 RMSE（95% 分子聚类 CI）", fontsize=9.5)
    ax.set_ylim(0, 26.8)
    ax.set_title("(a) 四条热力学曲线：全四模型零重拟合外部验证", fontsize=10.2, pad=8)
    ax.legend(frameon=True, facecolor="white", fontsize=7.4, ncol=2, loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel (b): 3 formation targets (log scale) — JANAF Nested + ALL 4 Burcat models
    t_f = ["fH", "fG", "logKf"]
    lbl_f = ["$\\Delta_f H$\n(kJ·mol$^{-1}$)", "$\\Delta_f G$\n(kJ·mol$^{-1}$)", "$\\lg K_f$\n(无量纲)"]
    x2 = np.arange(len(t_f))
    w2 = 0.16
    series_b = [
        ("JANAF 5×5 嵌套", "janaf_nested_rmse", "janaf_nested_ci_lo", "janaf_nested_ci_hi", "#94A3B8"),
        ("Burcat RF", "RF_rmse", "RF_ci_lo", "RF_ci_hi", C_BLUE),
        ("Burcat HGB", "HGB_rmse", "HGB_ci_lo", "HGB_ci_hi", C_MINT),
        ("Burcat XGB", "XGB_rmse", "XGB_ci_lo", "XGB_ci_hi", C_LAV),
        ("Burcat NN", "NN_rmse", "NN_ci_lo", "NN_ci_hi", C_CORAL),
    ]
    ax2 = axes[1]
    offs2 = np.linspace(-2.0 * w2, 2.0 * w2, len(series_b))
    for (lbl, col_v, col_lo, col_hi, color), off in zip(series_b, offs2):
        vals = [float(df.loc[t, col_v]) for t in t_f]
        elo = [float(df.loc[t, col_v] - df.loc[t, col_lo]) for t in t_f]
        ehi = [float(df.loc[t, col_hi] - df.loc[t, col_v]) for t in t_f]
        ax2.bar(x2 + off, vals, w2, yerr=[elo, ehi], capsize=2.0, error_kw={"lw": 0.75, "ecolor": "#444"},
                color=color, edgecolor="#333", lw=0.5, label=lbl)
        if lbl.startswith("Burcat "):
            m_tag = lbl.split()[1]
            for ti, t in enumerate(t_f):
                if df.loc[t, "prespec_pooled_model"] == m_tag:
                    top_y = float(df.loc[t, col_hi])
                    rat = float(df.loc[t, "ratio_burcat_over_janaf_prespec"])
                    ax2.text(x2[ti] + off, top_y * 1.08, f"†{vals[ti]:.1f}\n({rat:.2f}×)",
                             ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#B91C1C")
    ax2.set_yscale("log")
    ax2.set_ylim(5, 1400)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbl_f, fontsize=9.2)
    ax2.set_ylabel("测试集 RMSE（对数坐标，95% CI）", fontsize=9.5)
    ax2.set_title("(b) 三项生成量 (23D 敏感性对照; 21 维 CPU 单线程主分析见表 5)", fontsize=9.8, pad=8)
    ax2.legend(frameon=True, facecolor="white", fontsize=7.6, ncol=2, loc="upper right")
    ax2.grid(axis="y", ls="--", alpha=0.35, which="both")
    ax2.text(0.02, 0.96, "† 标注 JANAF 5×5 嵌套 CV 预先锁定模型\n（括号内为相对 JANAF 嵌套误差倍数）",
             transform=ax2.transAxes, va="top", fontsize=7.3, color="#B91C1C",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF1F2", edgecolor="#FCA5A5"))

    plt.tight_layout()
    save_both(fig, "fig15_external_burcat40", out_dirs)


def audit_ad_abstain_rules() -> None:
    """Compute operational abstain rates for AD decision map (Fig 9 & §2.6)."""
    cov = pd.read_csv(OUT / "uq" / "molecule3" / "per_molecule_coverage.csv")
    # Also compute exact 5-NN z-scores on 24 test molecules as used in fig14_ad_decision_map
    df_all = pd.read_csv(ROOT / "data" / "processed" / "triatomic_thermo_clean_janaf159_v5.csv")
    sp = pd.read_csv(OUT / "metrics" / "split_molecule3.csv")
    df_all = df_all.drop_duplicates("molecule").merge(sp[["molecule", "split"]], on="molecule", how="inner")
    tr_m = df_all[df_all["split"] == "train"]
    te_m = df_all[df_all["split"] == "test"]
    feat22 = [c for c in [
        "De/eV", "D0/eV", "Ves/cm^-1", "Vea/cm^-1", "Veb/cm^-1",
        "Be_A", "Be_B", "Be_C", "re1/ Å", "re2/ Å", "angle", "M", "EleX",
        "number1", "number2", "number3", "M1", "M2", "M3", "Ele1", "Ele2", "Ele3"
    ]]
    Xtr = tr_m[feat22].to_numpy(float)
    Xte = te_m[feat22].to_numpy(float)
    mu, sd = Xtr.mean(0), np.where(Xtr.std(0) > 1e-12, Xtr.std(0), 1.0)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    from scipy.spatial.distance import cdist
    d_tr = np.sort(cdist(Ztr, Ztr), axis=1)[:, 1:6].mean(axis=1)
    d_te = np.sort(cdist(Zte, Ztr), axis=1)[:, :5].mean(axis=1)
    z_te = (d_te - d_tr.mean()) / d_tr.std()
    z_map = dict(zip(te_m["molecule"], z_te))

    print("\n=== Operational AD Decision Rule Abstain Rates (24 test molecules) ===")
    rows = []
    for tgt in ["Cp", "S", "fH", "fG"]:
        sub = cov[cov["target"] == tgt].copy()
        sub["z5nn"] = sub["molecule"].map(z_map)
        n_tot = len(sub)
        n_z15 = int((sub["z5nn"] > 1.5).sum())
        n_z20 = int((sub["z5nn"] > 2.0).sum())
        n_lowcov = int((sub["coverage_90"] < 0.5).sum())
        caught_z15 = int(((sub["z5nn"] > 1.5) & (sub["coverage_90"] < 0.5)).sum())
        rmse_all = float(np.sqrt(np.mean(sub["rmse"] ** 2)))
        rmse_keep = float(np.sqrt(np.mean(sub[sub["z5nn"] <= 1.5]["rmse"] ** 2)))
        print(f"  {tgt:4s}: n_test={n_tot} | z>1.5 abstains {n_z15}/{n_tot} ({100*n_z15/n_tot:.1f}%) | z>2.0 abstains {n_z20}/{n_tot} ({100*n_z20/n_tot:.1f}%) | cov<50%={n_lowcov} (caught by z>1.5: {caught_z15}) | RMSE all={rmse_all:.2f} -> keep(z<=1.5)={rmse_keep:.2f}")
        rows.append(dict(target=tgt, n_test=n_tot, abstain_z15=n_z15, abstain_z15_pct=round(100*n_z15/n_tot, 1),
                         abstain_z20=n_z20, n_tail_cov_lt50=n_lowcov, caught_by_z15=caught_z15,
                         rmse_all=round(rmse_all, 3), rmse_kept_z15=round(rmse_keep, 3)))
    pd.DataFrame(rows).to_csv(OUT / "uq" / "molecule3" / "ad_abstain_audit.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    make_fig02_panorama()
    make_fig03_nested_and_block_perm()
    make_fig04_four_protocols_matched()
    make_fig15_burcat40_allmodels()
    audit_ad_abstain_rules()
