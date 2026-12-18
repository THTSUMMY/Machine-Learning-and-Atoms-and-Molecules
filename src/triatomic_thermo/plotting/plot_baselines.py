# -*- coding: utf-8 -*-
"""解析基线 vs 机器学习的可视化。

三张图：
    fig_baseline_rmse_ratio  基线 RMSE / ML RMSE（横条，log 轴；>1 为 ML 更好）
    fig_baseline_rmse        基线 RMSE 与 ML RMSE 的并排柱（log 轴）
    fig_nasa_control         NASA-7 / RRHO 的 RMSE 比（temperature3 负对照）

只画“同一测试集、同一目标”的预测比较；不重训、不重算。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt  # noqa: E402

from .. import config as C
from ..uplift import TARGET_LABEL, build_table
from .plot_style import C_PRED, C_TEXT, clean, save, setup, use_output

_SHORT = {
    "Cp": "$C_p$", "S": "$S^\\circ$",
    "-[G-H(Tr)]/T": "$-\\Phi$", "H-H(Tr)": "$H-H(T_r)$",
    "fH": "$\\Delta_f H$", "fG": "$\\Delta_f G$", "logKf": "$\\log K_f$",
}
_GREEN = "#2E7D5B"
_RED = "#B03A2E"


def _read(protocol: str) -> pd.DataFrame:
    tab = build_table(protocol)
    return tab.set_index("target").reindex(C.TARGET_ORDER)


def fig_baseline_rmse_ratio(protocol: str) -> list:
    tab = _read(protocol)
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    y = np.arange(len(tab))
    ratios = tab["rmse_ratio"].to_numpy(float)
    colors = [_GREEN if r >= 1 else _RED for r in ratios]
    ax.barh(y, np.maximum(ratios, 0.02), color=colors, height=0.62,
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([_SHORT.get(t, t) for t in tab.index])
    ax.set_xscale("log")
    ax.axvline(1.0, color=C_TEXT, lw=1.0, ls=(0, (4, 3)))
    for yi, r in zip(y, ratios):
        ax.text(r * 1.08, yi, f"×{r:.2f}", va="center", ha="left",
                fontsize=8.5, color=C_TEXT)
    ax.set_xlabel("基线 RMSE / ML RMSE（>1 表示 ML 更好，log 轴）")
    ax.set_title("同一测试集：ML 相对解析基线的 RMSE 改善")
    clean(ax, grid="x")
    return save(fig, "00_overview", "fig09_baseline_rmse_ratio")


def fig_baseline_rmse(protocol: str) -> list:
    tab = _read(protocol)
    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    x = np.arange(len(tab))
    w = 0.36
    ax.bar(x - w / 2, tab["baseline_rmse"].to_numpy(float), w,
           color="#8FA3B0", label="解析基线", edgecolor="white")
    ax.bar(x + w / 2, tab["ml_rmse"].to_numpy(float), w,
           color=C_PRED, label="机器学习", edgecolor="white")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([_SHORT.get(t, t) for t in tab.index])
    ax.set_ylabel("测试 RMSE（log 轴）")
    ax.set_title("同一测试集：解析基线 vs ML 的 RMSE")
    ax.legend(frameon=False, ncol=2)
    clean(ax, grid="y")
    return save(fig, "00_overview", "fig10_baseline_rmse")


def fig_nasa_control(protocol: str = "temperature3") -> list:
    path = (C.OUT_SPLIT3 / "baselines" / "metrics"
            / f"metrics_baselines_{protocol}.csv")
    if not path.exists():
        return []
    met = pd.read_csv(path, encoding="utf-8-sig")
    nasa = met[met["variant"] == "nasa7"].set_index("target")
    rr = met[met["variant"] == "rrho_anchor"].set_index("target")
    if nasa.empty or rr.empty:
        return []
    targets = [t for t in C.TARGET_ORDER if t in nasa.index and t in rr.index]
    if not targets:
        return []
    ratio = (nasa.loc[targets, "rmse"] / rr.loc[targets, "rmse"]).to_numpy(float)
    r2n = nasa.loc[targets, "r2"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    y = np.arange(len(targets))
    # RMSE 比 <1 只说明误差小；R² 仍为负时不能标成“更好”，用灰色。
    colors = [_RED if r > 1 else ("#8FA3B0" if q < 0 else _GREEN)
              for r, q in zip(ratio, r2n)]
    ax.barh(y, ratio, color=colors, height=0.62, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels([_SHORT.get(t, t) for t in targets])
    ax.set_xscale("log")
    ax.axvline(1.0, color=C_TEXT, lw=1.0, ls=(0, (4, 3)))
    for yi, r, q in zip(y, ratio, r2n):
        tag = f"×{r:.2f}" + ("  R²<0" if q < 0 else "")
        ax.text(r * 1.08, yi, tag, va="center", ha="left",
                fontsize=8.0, color=C_TEXT)
    ax.set_xlabel("NASA-7 RMSE / RRHO RMSE（log 轴；>1 更差）")
    ax.set_title("temperature3：NASA-7 外推段负对照（R²<0 的格为灰色，不参与排名）")
    clean(ax, grid="x")
    return save(fig, "00_overview", "fig11_nasa7_control")


def make_all(protocol: str) -> list:
    setup()
    root = C.OUT_SPLIT3 / "baselines" / protocol / "figures"
    paths: list = []
    with use_output(root, protocol):
        paths += fig_baseline_rmse_ratio(protocol)
        paths += fig_baseline_rmse(protocol)
        if protocol == "temperature3":
            paths += fig_nasa_control(protocol)
    return paths
