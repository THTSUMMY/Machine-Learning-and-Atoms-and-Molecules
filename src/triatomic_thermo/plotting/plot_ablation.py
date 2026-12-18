# -*- coding: utf-8 -*-
"""逐特征消融的可视化。

三张图：
    fig_ablation_groups   6 个特征组的 ΔR² 热图
    fig_ablation_single   23 个单特征的 ΔR² 热图
    fig_ablation_top      每个目标 Top-6 单特征（横向柱）

ΔR² = 全特征 R² − 删掉该特征/组后的 R²，3 个模型种子的均值。
temperature3 / H-H(Tr) 的全特征 surrogate R² < 0，整列标 n/a，不解释。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt  # noqa: E402

from .. import config as C
from .plot_style import C_TEXT, clean, save, setup, use_output

_GROUP_CN = {
    "T/K": "温度 $T$",
    "composition": "组成/质量/电负性",
    "stretch": "伸缩频率",
    "rotation": "转动常数",
    "geometry": "键长/键角",
    "De/D0": "势阱深度 $D_e/D_0$",
}
_GROUP_ORDER = ["T/K", "composition", "stretch", "rotation",
                "geometry", "De/D0"]
_SHORT = {
    "Cp": "$C_p$", "S": "$S^\\circ$",
    "-[G-H(Tr)]/T": "$-\\Phi$", "H-H(Tr)": "$H-H(T_r)$",
    "fH": "$\\Delta_f H$", "fG": "$\\Delta_f G$", "logKf": "$\\log K_f$",
}
_INVALID = {("temperature3", "H-H(Tr)")}


def _load(protocol: str) -> pd.DataFrame:
    p = (C.OUT_SPLIT3 / "ablation_features" / "metrics"
         / f"ablation_summary_{protocol}.csv")
    return pd.read_csv(p, encoding="utf-8-sig")


def _pivot(tab: pd.DataFrame, kind: str, index: str) -> pd.DataFrame:
    sub = tab[tab["kind"] == kind]
    piv = sub.pivot_table(index=index, columns="target",
                          values="delta_r2_mean", aggfunc="first")
    return piv.reindex(index=[i for i in index_order(piv.index, kind)
                              if i in piv.index],
                       columns=[t for t in C.TARGET_ORDER if t in piv.columns])


def index_order(idx, kind: str) -> list:
    if kind == "group":
        return [g for g in _GROUP_ORDER if g in idx]
    return list(idx)


def _draw_heat(ax, piv: pd.DataFrame, title: str, protocol: str,
               annotate: bool = True, figsize=None):
    arr = piv.to_numpy(float)
    vmax = np.nanpercentile(np.abs(arr), 95) if np.isfinite(arr).any() else 1.0
    vmax = max(float(vmax), 0.05)
    im = ax.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(piv.shape[1]))
    ax.set_xticklabels([_SHORT.get(t, t) for t in piv.columns],
                       rotation=35, ha="right")
    ax.set_yticks(np.arange(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=8)
    ax.set_title(title, fontsize=10.5)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "n/a", ha="center", va="center",
                        fontsize=7, color="#777777")
                continue
            if annotate:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=5.8,
                        color="white" if abs(v) > 0.55 * vmax else C_TEXT)
    cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("ΔR²（全特征 − 删特征）", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    clean(ax, grid=False)
    return im


def fig_ablation_groups(protocol: str) -> list:
    tab = _load(protocol)
    piv = _pivot(tab, "group", "feature")
    piv.index = [_GROUP_CN.get(i, i) for i in piv.index]
    # 无效列：temperature3 / H-H(Tr)
    if ("temperature3", "H-H(Tr)") in _INVALID and protocol == "temperature3":
        if "H-H(Tr)" in piv.columns:
            piv["H-H(Tr)"] = np.nan
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    _draw_heat(ax, piv, "特征组消融：3 seed 平均 ΔR²", protocol)
    fig.text(0.01, -0.02,
             "ΔR²>0 表示删掉该组后变差；H-H(Tr)/temperature3 的 surrogate R²<0，标 n/a。",
             fontsize=7.2, color="#666666")
    return save(fig, "00_overview", "fig12_ablation_groups")


def fig_ablation_single(protocol: str) -> list:
    tab = _load(protocol)
    piv = _pivot(tab, "single", "feature")
    # 按跨目标最大 |ΔR²| 排序，让强特征在上
    order = np.nanmax(np.abs(piv.to_numpy(float)), axis=1)
    piv = piv.iloc[np.argsort(-order)]
    piv.index = [C.FEATURE_CN.get(i, i) for i in piv.index]
    if protocol == "temperature3" and "H-H(Tr)" in piv.columns:
        piv["H-H(Tr)"] = np.nan
    fig, ax = plt.subplots(figsize=(8.8, 9.8))
    _draw_heat(ax, piv, "单特征消融：3 seed 平均 ΔR²", protocol,
               annotate=True)
    fig.text(0.01, -0.015,
             "每个格子是删掉一个特征后 R² 的下降；共线特征会互相分摊，不能当因果。",
             fontsize=7.2, color="#666666")
    return save(fig, "00_overview", "fig13_ablation_single")


def fig_ablation_top(protocol: str) -> list:
    tab = _load(protocol)
    sub = tab[tab["kind"] == "single"]
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 7.8))
    axes = axes.ravel()
    for k, target in enumerate(C.TARGET_ORDER):
        ax = axes[k]
        if (protocol, target) in _INVALID:
            ax.axis("off")
            ax.text(0.5, 0.5, "全特征 surrogate R² < 0\n该行不解释",
                    ha="center", va="center", fontsize=11, color="#B03A2E")
            ax.set_title(_SHORT.get(target, target), fontsize=10)
            continue
        sub_t = sub[sub["target"] == target]
        t_row = sub_t[sub_t["feature"] == "T/K"]
        t_val = float(t_row["delta_r2_mean"].iloc[0]) if len(t_row) else np.nan
        g = (sub_t[sub_t["feature"] != "T/K"]
             .sort_values("delta_r2_mean", ascending=False).head(6)
             .iloc[::-1])
        if g.empty:
            ax.axis("off")
            ax.text(0.5, 0.5, "无 T/K 以外的单特征", ha="center",
                    va="center", fontsize=9, color="#777777")
            ax.set_title(_SHORT.get(target, target), fontsize=10)
            continue
        labels = [C.FEATURE_CN.get(f, f) for f in g["feature"]]
        vals = g["delta_r2_mean"].to_numpy(float)
        ax.barh(np.arange(len(g)), vals, color="#3B6E8F", height=0.62)
        ax.set_yticks(np.arange(len(g)))
        ax.set_yticklabels(labels, fontsize=7.2)
        ax.axvline(0, color=C_TEXT, lw=0.8)
        title = _SHORT.get(target, target)
        if np.isfinite(t_val):
            title += f"\nT/K ΔR² = {t_val:.2f}（已单列）"
        ax.set_title(title, fontsize=9.5)
        ax.tick_params(axis="x", labelsize=7)
        clean(ax, grid="x")
        # 值标签放在条形末端外侧；给左右留出文字空间
        lo = min(0.0, float(vals.min()))
        hi = max(0.0, float(vals.max()))
        span = max(hi - lo, 1e-6)
        ax.set_xlim(lo - 0.05 * span, hi + 0.35 * span)
        for yi, v in enumerate(vals):
            txt = "0.000" if abs(v) < 0.0005 else f"{v:.3f}"
            ax.text(v + 0.012 * span, yi, txt,
                    va="center", ha="left", fontsize=6.5, color=C_TEXT)
    axes[-1].axis("off")
    fig.suptitle(f"{protocol}：排除 T/K 后的 Top-6 单特征 ΔR²（3 seed 平均）",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return save(fig, "00_overview", "fig14_ablation_top")


def make_all(protocol: str) -> list:
    setup()
    root = C.OUT_SPLIT3 / "ablation_features" / protocol / "figures"
    paths: list = []
    with use_output(root, protocol):
        paths += fig_ablation_groups(protocol)
        paths += fig_ablation_single(protocol)
        paths += fig_ablation_top(protocol)
    return paths


def plot_only(protocol: str) -> list:
    """不重训，只从已落盘 summary 重画。"""
    return make_all(protocol)
