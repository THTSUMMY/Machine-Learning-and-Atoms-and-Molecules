# -*- coding: utf-8 -*-
"""误差分解图：温度曲线、分子族热图、元素热图、最差单分子。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import config as C
from . import plot_style as P
from .plot_style import C_MEAS, C_PRED, C_AN, C_WARN


def _target_cn(t: str) -> str:
    return C.TARGETS.get(t, {}).get("cn", t)


def _target_unit(t: str) -> str:
    return C.TARGETS.get(t, {}).get("unit", "")


def fig_error_by_temperature(tab: pd.DataFrame) -> list:
    """每个目标一个小面板：nRMSE 随温度段变化。"""
    targets = [t for t in C.TARGET_ORDER if t in set(tab.get("target", []))]
    if not targets:
        return []
    n = len(targets)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10.4, 3.0 * nrow + 0.4),
                             squeeze=False)
    centers = dict(zip(["100–300", "300–500", "500–1000", "1000–1500",
                        "1500–2000", "2000–3000", "3000–4000", "4000–5000",
                        "5000–6000", "6000"],
                       [200, 400, 750, 1250, 1750, 2500, 3500, 4500,
                        5500, 6000]))
    for ax, t in zip(axes.ravel(), targets):
        sub = tab[tab["target"] == t].copy()
        sub["x"] = sub["T_bin"].astype(str).map(centers)
        sub = sub.dropna(subset=["x"]).sort_values("x")
        ax.plot(sub["x"], sub["nrmse"], marker="o", ms=3.2, lw=1.35,
                color=C_PRED if t in ("Cp", "S") else C_MEAS)
        ax.set_title(_target_cn(t), fontsize=9.2)
        ax.set_xlabel("温度段 / K")
        ax.set_ylabel("nRMSE（RMSE / std）")
        ax.set_ylim(bottom=0)
        P.clean(ax, "y")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle("误差随温度段的变化（best model，测试集）", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return P.save(fig, "00_overview", "fig_diag_error_temperature")


def _heat(ax, mat: pd.DataFrame, title: str, cmap="YlOrRd"):
    data = mat.to_numpy(float)
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0,
                   vmax=np.nanmax(data) if np.isfinite(data).any() else 1)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=35, ha="right", fontsize=7.6)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index, fontsize=7.6)
    ax.set_title(title, fontsize=9.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = data[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=6.4,
                        color="white" if v > 0.55 * np.nanmax(data) else "#22303C")
    return im


def fig_family_heatmap(tab: pd.DataFrame) -> list:
    if tab.empty:
        return []
    piv = tab.pivot_table(index="family", columns="target", values="nrmse",
                          aggfunc="mean")
    piv = piv.reindex(columns=[t for t in C.TARGET_ORDER if t in piv.columns])
    order = piv.mean(axis=1).sort_values(ascending=False).index
    piv = piv.loc[order]
    nm = tab.groupby("family")["n_mol"].max()
    piv.index = [f"{f} ({int(nm.get(f, 0))} mol)" for f in piv.index]
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(piv) + 1.8))
    im = _heat(ax, piv, "分子族 × 目标：nRMSE（括号内为测试分子数）")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="nRMSE")
    fig.tight_layout()
    return P.save(fig, "00_overview", "fig_diag_family_heatmap")


def fig_element_heatmap(tab: pd.DataFrame, max_elements: int = 16) -> list:
    if tab.empty:
        return []
    # 取测试行覆盖最多的元素，避免长尾元素全是 NaN
    top = (tab.groupby("element")["n"].sum().sort_values(ascending=False)
           .head(max_elements).index)
    piv = (tab[tab["element"].isin(top)]
           .pivot_table(index="element", columns="target", values="nrmse",
                        aggfunc="mean")
           .reindex(columns=[t for t in C.TARGET_ORDER if t in tab["target"].unique()]))
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    nm = tab.groupby("element")["n_mol"].max()
    piv.index = [f"{e} ({int(nm.get(e, 0))} mol)" for e in piv.index]
    fig, ax = plt.subplots(figsize=(8.8, 0.40 * len(piv) + 1.8))
    im = _heat(ax, piv, "元素 × 目标：nRMSE（括号内为测试分子数）")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="nRMSE")
    fig.tight_layout()
    return P.save(fig, "00_overview", "fig_diag_element_heatmap")


def fig_molecule_errors(tab: pd.DataFrame, top_n: int = 15) -> list:
    if tab.empty:
        return []
    agg = (tab.groupby("molecule")["nrmse"].mean()
           .sort_values(ascending=False).head(top_n))
    fig, ax = plt.subplots(figsize=(7.4, 0.32 * len(agg) + 1.4))
    y = np.arange(len(agg))
    ax.barh(y, agg.to_numpy(), color=C_AN, alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(agg.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("跨目标平均 nRMSE")
    ax.set_title(f"最差 {len(agg)} 个分子（测试集）", fontsize=9.8)
    P.clean(ax, "x")
    fig.tight_layout()
    return P.save(fig, "00_overview", "fig_diag_molecule_errors")


__all__ = ["fig_error_by_temperature", "fig_family_heatmap",
           "fig_element_heatmap", "fig_molecule_errors"]
