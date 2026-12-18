# -*- coding: utf-8 -*-
"""
数据集总览与划分协议示意。

三张图：
    fig01_dataset_overview     (a) 分子×温度热力图 (b) 每个分子一条 Cp–T 曲线
                               (c) 分子量程 (d) 线性/非线性与质量分布
    fig07_split_protocol       三段划分（整分子 / 整温区）的落点
    fig07_spectral_target_corr 光谱常数与目标量的 Spearman 相关

第三张回答一个前置问题：光谱常数和目标之间到底有没有可学的单调关系。
如果最大相关只有 0.3，那再复杂的模型也只是在拟合噪声。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ..config import (FEATURE_CN, FEATURE_COLUMNS, TARGET_ORDER, TARGETS,
                      TEMP3_TRAIN_MAX, TEMP3_VAL_MAX)
from ..data_splitter import (group_kfold, molecule_holdout_three_way,
                             temperature_train_val_test)
from .plot_style import C_PRED, C_TEXT, clean, save, setup


def _mol_axis(n: int) -> tuple[float, float]:
    """分子数 → (纵轴标签字号, 图高英寸)。

    46 个分子时 7.2 pt / 4.4 英寸是可读的；159 个分子照搬会把行标签压成
    一条黑边，所以按密度分档。图高上限 18 英寸（300 dpi PNG ≈ 5400 px），
    再大文件会难以打开。
    """
    if n <= 40:
        return 7.2, 0.16 * n + 1.5
    if n <= 90:
        return 5.0, min(18.0, 0.13 * n + 1.5)
    return 3.6, min(18.0, 0.105 * n + 1.6)


def _mol_ticks(n: int) -> tuple[list[int], int]:
    """分子数多时只标每 k 个，避免 159 个标签糊成一条黑边。(位置, 步长)。"""
    step = 1 if n <= 60 else int(np.ceil(n / 34))
    return list(range(0, n, step)), step


def fig_dataset_overview(df: pd.DataFrame) -> list:
    """四联：数据覆盖、曲线族、量程、分子类型。"""
    setup()
    mols = sorted(df["molecule"].unique())
    temps = np.sort(df["T/K"].unique())
    fs, h = _mol_axis(len(mols))

    fig, axes = plt.subplots(2, 2, figsize=(11.0, max(6.4, h * 0.62)))

    # (a) 分子 × 温度 的 Cp 热力图
    ax = axes[0][0]
    piv = df.pivot_table(index="molecule", columns="T/K", values="Cp")
    piv = piv.reindex(index=mols, columns=temps)
    cmap = LinearSegmentedColormap.from_list(
        "cp", ["#2C3E50", "#4E79A7", "#9FC5E8", "#F6D365", "#E15759"])
    # 不用 extent：它与 origin 的翻转方向叠加后会让行标签与数据错位。
    # 直接用像素坐标作图，刻度标签单独指定温度值。
    im = ax.imshow(piv.to_numpy(float), aspect="auto", cmap=cmap,
                   interpolation="nearest")
    tick = np.linspace(0, len(temps) - 1, 7).astype(int)
    ax.set_xticks(tick)
    ax.set_xticklabels([f"{temps[i]:.0f}" for i in tick], fontsize=7.6)
    pos, _ = _mol_ticks(len(mols))
    ax.set_yticks(pos)
    ax.set_yticklabels([mols[i] for i in pos], fontsize=fs)
    ax.set_xlabel("温度 $T$ / K")
    ax.set_title(f"(a) $C_p$ 的完整数据矩阵（{len(mols)} 分子 × {len(temps)} 温度点）",
                 fontsize=9.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cb.set_label("$C_p$ / J·mol$^{-1}$·K$^{-1}$", fontsize=7.4)
    cb.ax.tick_params(labelsize=6.8)
    ax.tick_params(length=0)

    # (b) 每个分子一条 Cp–T 曲线：说明"一条通用曲线能解释多少"
    ax = axes[0][1]
    for mol in mols:
        d = df[df["molecule"] == mol].sort_values("T/K")
        ax.plot(d["T/K"], d["Cp"], "-", lw=0.9, color="#8FA8BC", alpha=0.75,
                zorder=3)
    med = df.groupby("T/K")["Cp"].median()
    ax.plot(med.index, med.to_numpy(float), "-", lw=2.2, color=C_PRED,
            zorder=5, label=f"{len(mols)} 分子中位数")
    ax.set_xlabel("温度 $T$ / K")
    ax.set_ylabel("$C_p$ / J·mol$^{-1}$·K$^{-1}$")
    ax.set_title("(b) 所有分子的 $C_p$–$T$ 曲线：形状高度相似", fontsize=9.6)
    ax.legend(fontsize=7.6, loc="lower right")
    clean(ax)

    # (c) 每个分子的 fH 量程（分子身份主导的目标）
    ax = axes[1][0]
    order = (df.groupby("molecule")["fH"].median()
             .sort_values().index.tolist())
    for i, mol in enumerate(order):
        d = df[df["molecule"] == mol]["fH"]
        ax.plot([d.min(), d.max()], [i, i], "-", lw=3.0, color="#7FA8CC",
                alpha=0.85, solid_capstyle="round", zorder=3)
        ax.plot(d.median(), i, "o", ms=3.4, color="#22303C", zorder=4)
    pos, _ = _mol_ticks(len(order))
    ax.set_yticks(pos)
    ax.set_yticklabels([order[i] for i in pos], fontsize=fs)
    ax.set_xlabel("$\\Delta_f H$ / kJ·mol$^{-1}$")
    ax.set_title("(c) 每个分子的 $\\Delta_f H$ 量程：跨 ±800", fontsize=9.6)
    ax.axvline(0, color="#8A97A5", lw=0.9)
    clean(ax, grid="x")

    # (d) 振动特征温度 vs 转动特征温度：一张图看清分子的"软硬"
    ax = axes[1][1]
    if {"theta_v1", "theta_rot", "is_linear"} <= set(df.columns):
        tab = (df.drop_duplicates("molecule")[
            ["molecule", "theta_v1", "theta_rot", "is_linear", "M"]])
        for flag, color, label in ((1, "#4E79A7", "线性"),
                                   (0, "#E15759", "非线性")):
            sub = tab[tab["is_linear"] == flag]
            ax.scatter(sub["theta_rot"], sub["theta_v1"], s=18 + 0.55 * sub["M"],
                       color=color, edgecolor="white", lw=0.7, alpha=0.88,
                       label=f"{label}（{len(sub)}）", zorder=3)
            for _, r in sub.iterrows():
                ax.annotate(r["molecule"], (r["theta_rot"], r["theta_v1"]),
                            fontsize=5.8, xytext=(4, 3),
                            textcoords="offset points", alpha=0.85)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("转动特征温度 $\\theta_{rot}$ / K")
        ax.set_ylabel("最低振动特征温度 $\\theta_{v1}$ / K")
        ax.set_title("(d) 分子的振动–转动尺度（点大小 $\\propto M$）",
                     fontsize=9.6)
        ax.legend(fontsize=7.4, loc="lower right")
        clean(ax, grid="both")

    fig.suptitle("三原子分子数据集总览", fontsize=11.6, y=0.995)
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig01_dataset_overview")


def fig_split_protocol(df: pd.DataFrame) -> list:
    """三段划分示意：整分子 70/15/15 与整温区 <3000/3000–5000/≥5000 K。

    左联按分子分段：同一分子的所有温度点必须同色，否则就是温度泄漏。
    右联按温区分段：训练段在左、验证段居中、测试段在右，中间两条竖线
    是 3000 K / 5000 K 边界。两联共用分子纵轴，可直接对照。
    """
    setup()
    mol = df["molecule"].to_numpy()
    temp = df["T/K"].to_numpy(float)
    mols = sorted(df["molecule"].unique())
    midx = {m: i for i, m in enumerate(mols)}
    y = df["molecule"].map(midx).to_numpy(float)

    mtr, mva, mte = molecule_holdout_three_way(mol)
    ttr, tva, tte = temperature_train_val_test(temp)

    palette = {"训练": "#9FB6C9", "验证": "#E9A13B", "测试": C_PRED}
    fig, axes = plt.subplots(1, 2, figsize=(10.6, max(5.2, min(12.0,
                                 0.105 * len(mols) + 2.4))),
                             sharey=True)

    for j, (ax, (tr, va, te, title)) in enumerate(zip(
            axes,
            [(mtr, mva, mte,
              "(a) 整分子 70/15/15：同一分子的全部温度点同段\n"
              "→ 测试分子在训练集零出现，才算「预测新分子」"),
             (ttr, tva, tte,
              "(b) 整温区：<3000 / 3000–5000 / ≥5000 K\n"
              "→ 验证段只调参，测试段只在最后评估")])):
        # 温区底色只属于 (b)。若给 (a) 也铺，会让人误以为整分子划分
        # 也是按温度切段 —— 分子图里同一行必须始终同色。
        if j == 1:
            for lo, hi, color in ((temp.min() - 150, TEMP3_TRAIN_MAX, "#F3F6F9"),
                                  (TEMP3_TRAIN_MAX, TEMP3_VAL_MAX, "#FBF1E2"),
                                  (TEMP3_VAL_MAX, temp.max() + 150, "#F8E4E7")):
                ax.axvspan(lo, hi, color=color, zorder=0, lw=0)
        for idx, label, size in ((tr, "训练", 3.6), (va, "验证", 5.4),
                                 (te, "测试", 6.2)):
            ax.scatter(temp[idx], y[idx], s=size, color=palette[label],
                       alpha=0.82, lw=0, label=(
                           f"{label}（{len(idx)} 行 / "
                           f"{len(set(mol[idx]))} 分子）"), zorder=3)
        ax.set_xlabel("温度 $T$ / K")
        ax.set_title(title, fontsize=9.0)
        ax.set_xlim(temp.min() - 100, temp.max() + 100)
        ax.legend(fontsize=7.2, loc="upper left", markerscale=2.4,
                  framealpha=0.95)
        clean(ax, grid="x")

    pos, step = _mol_ticks(len(mols))
    axes[0].set_yticks(pos)
    axes[0].set_yticklabels([mols[i] for i in pos], fontsize=3.6)
    axes[0].set_ylabel("分子")
    fig.suptitle("三段划分的落点：验证集只用于调参，测试集只在最后评估一次",
                 fontsize=11.0, y=1.0)
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig07_split_protocol")


def fig_split_protocol_group(df: pd.DataFrame,
                             folds: pd.DataFrame | None = None) -> list:
    """分组口径专用：整分子留出的落点图。

    每行一个分子、每列一个温度点，颜色表示该分子被划进第几折。
    **同一行的 61 个点必须同色** —— 这就是「无温度泄漏」的图形证据；
    如果一行出现两种颜色，分组划分就写错了。

    ``folds`` 为 ``data_splitter.fold_molecules`` 的输出（含折号与分子名），
    为空时按默认种子重算一遍。
    """
    setup()
    mol = df["molecule"].to_numpy()
    temp = df["T/K"].to_numpy(float)

    # 折号从划分本身取，避免图与训练用的折不一致
    fold_of: dict[str, int] = {}
    for k, (_, te) in enumerate(group_kfold(mol)):
        for m in set(mol[te]):
            fold_of[m] = k
    if folds is not None and {"fold", "molecules"} <= set(folds.columns):
        for _, r in folds.iterrows():
            for m in str(r["molecules"]).split(","):
                fold_of.setdefault(m.strip(), int(r["fold"]))

    mols = sorted(fold_of, key=lambda m: (fold_of[m], m))
    midx = {m: i for i, m in enumerate(mols)}
    y = np.array([midx[m] for m in mol])
    c = np.array([fold_of[m] for m in mol])

    palette = ["#4E79A7", "#59A14F", "#B07AA1", "#E15759", "#F28E2B",
               "#76B7B2", "#EDC948"]

    fs2, h2 = _mol_axis(len(mols))
    # 159 个分子时按 0.105 in/行会到 18 in，横纵比失衡；封到 12 in，
    # 每行仍有 0.075 in，足以看出「同一行同色」。
    fig, ax = plt.subplots(figsize=(9.2, max(4.4, min(12.0, h2))))
    for k in sorted(set(c)):
        mk = c == k
        ax.scatter(temp[mk], y[mk], s=4.6, lw=0, alpha=0.92,
                   color=palette[k % len(palette)],
                   label=f"第 {k + 1} 折（{sum(1 for m in mols if fold_of[m] == k)} 个分子）",
                   zorder=3 + k)

    # 折与折之间画分隔线，标出每折覆盖的分子段
    bounds, prev = [], None
    for i, m in enumerate(mols):
        if prev is not None and fold_of[m] != prev:
            bounds.append(i - 0.5)
        prev = fold_of[m]
    for b in bounds:
        ax.axhline(b, color="#B8C2CC", lw=0.9, ls="--", zorder=2)

    pos2, _ = _mol_ticks(len(mols))
    ax.set_yticks(pos2)
    ax.set_yticklabels([mols[i] for i in pos2], fontsize=fs2)
    ax.set_xlabel("温度 $T$ / K")
    ax.set_ylabel("分子（按折分组排列）")
    ax.set_xlim(temp.min() - 120, temp.max() + 120)
    ax.set_ylim(-0.8, len(mols) - 0.2)
    ax.legend(fontsize=7.4, loc="upper left", ncol=2, markerscale=2.4,
              framealpha=0.94)
    ax.set_title("整分子留出：同一分子的全部温度点必须同属一折（无温度泄漏）",
                 fontsize=10.2, pad=6)
    clean(ax, grid="x")
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig07_split_protocol")


def fig_spectral_target_corr(df: pd.DataFrame, top_k: int = 14) -> list:
    """光谱常数（含物理派生量）与七个目标的 Spearman 相关。"""
    setup()
    cols = [c for c in FEATURE_COLUMNS if c in df]
    # 只保留方差非零的列，避免常数列表把相关系数算成 NaN
    cols = [c for c in cols if df[c].std(numeric_only=True) > 1e-12]

    sub = df[cols + TARGET_ORDER].copy()
    corr = sub.corr(method="spearman", numeric_only=True)
    mat = corr.loc[cols, TARGET_ORDER]

    # 按"与目标的最大绝对相关"排序，取前 top_k
    strength = mat.abs().max(axis=1).sort_values(ascending=False)
    mat = mat.loc[strength.head(top_k).index]

    fig, ax = plt.subplots(figsize=(6.8, 0.32 * len(mat) + 1.5))
    cmap = LinearSegmentedColormap.from_list(
        "corr", ["#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#B2182B"])
    im = ax.imshow(mat.to_numpy(float), cmap=cmap, vmin=-1, vmax=1,
                   aspect="auto")

    ax.set_xticks(np.arange(len(TARGET_ORDER)))
    ax.set_xticklabels([TARGETS[t]["short"] for t in TARGET_ORDER], fontsize=8.4)
    ax.set_yticks(np.arange(len(mat)))
    ax.set_yticklabels([FEATURE_CN.get(c, c) for c in mat.index], fontsize=7.6)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iloc[i, j]
            if np.isfinite(v) and abs(v) > 0.45:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.4,
                        color="white" if abs(v) > 0.7 else C_TEXT)

    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cb.set_label("Spearman ρ", fontsize=7.6)
    cb.ax.tick_params(labelsize=6.8)
    ax.set_title("光谱常数与热力学目标的单调相关性（Top 14）", fontsize=10.0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig03_spectral_target_corr")


__all__ = ["fig_dataset_overview", "fig_split_protocol",
           "fig_split_protocol_group", "fig_spectral_target_corr"]
