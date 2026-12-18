# -*- coding: utf-8 -*-
"""
「热力学量 vs 温度」曲线图。

这是最能看出**函数形状**是否被学对的一张图：parity 图只告诉你点离对角线多远，
温度曲线告诉你模型有没有把 e^{-θ/T} 的爬升、转动平台的台阶、高温的线性段
画出来。

曲线怎么来的
------------
随机划分下，测试集只占 20%，逐分子的测试点只有十来个，连不成线。所以这里
用**已训练的模型对全部温度点做预测**（训练段 + 测试段），实测值同时画出。
训练段的预测偏乐观，故在图上用浅色区间标出训练段所在比例，并在图注里写明
—— 曲线的用途是看形状，不是看精度；精度以 parity 图为准。

每个目标一张 2×2，展示 CO₂ / H₂O / SO₂ / OCS 四个代表性分子
（涵盖线性与非线性、轻与重、单键与多重键）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt      # noqa: E402

from ..config import MODEL_CN, MODEL_SHORT, TARGETS, TEMP_CURVE_MOLECULES
from .plot_style import (C_MEAS, C_TEXT, clean, model_color, panel_label,
                         save, setup)

LINESTYLE = {
    "random_forest": "-", "gradient_boosting": "--", "gaussian_process": "-.",
    "xgboost": (0, (5, 1.2)), "neural_network": (0, (1.2, 1.2)),
}


def fig_temperature_curves(curve: pd.DataFrame, target: str,
                           molecules: list[str] | None = None) -> list:
    """2×2 温度曲线：实测 vs 各模型。

    ``curve`` 需含列：model / molecule / T/K / y_true / y_pred / in_test。
    """
    setup()
    info = TARGETS[target]
    mols = molecules or TEMP_CURVE_MOLECULES
    d = curve[curve["target"] == target]
    mols = [m for m in mols if m in set(d["molecule"])]
    if not mols:
        mols = list(dict.fromkeys(d["molecule"]))[:4]

    models = list(dict.fromkeys(d["model"]))
    ncol = 2
    nrow = int(np.ceil(len(mols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.6, 2.85 * nrow),
                             squeeze=False, sharex=True)

    for k, mol in enumerate(mols):
        ax = axes[k // ncol][k % ncol]
        sub = d[d["molecule"] == mol]

        # 实测：全部温度点，深色粗线打底
        truth = sub.drop_duplicates("T/K").sort_values("T/K")
        ax.plot(truth["T/K"], truth["y_true"], "-", lw=2.0, color=C_MEAS,
                alpha=0.85, zorder=5, label="实测", solid_capstyle="round")

        for model in models:
            s = sub[sub["model"] == model].sort_values("T/K")
            ax.plot(s["T/K"], s["y_pred"], lw=1.15,
                    linestyle=LINESTYLE.get(model, "-"),
                    color=model_color(model), alpha=0.92, zorder=3,
                    label=f"{MODEL_SHORT[model]}")

            # 测试点单独描出来：这些才是"没见过的温度"
            te = s[s["in_test"]]
            ax.scatter(te["T/K"], te["y_pred"], s=9.0, marker="o",
                       facecolor="white", edgecolor=model_color(model),
                       linewidths=0.7, zorder=4)

        ax.set_title(f"{mol}", fontsize=10.0, pad=3)
        ax.set_ylabel(f"{info['short']} / {info['unit']}", fontsize=8.4)
        if k // ncol == nrow - 1:
            ax.set_xlabel("温度 $T$ / K")
        panel_label(ax, chr(97 + k))
        clean(ax)

    for k in range(len(mols), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8.0,
               bbox_to_anchor=(0.5, -0.035), frameon=False)
    fig.suptitle(f"{info['cn']} 随温度的变化：各模型与实测",
                 fontsize=11.2, y=1.005)
    fig.tight_layout(rect=(0, 0.045, 1, 0.98))
    return save(fig, info["folder"], "fig05_temperature_curves")


def fig_error_vs_temperature(err: pd.DataFrame, target: str) -> list:
    """误差随温度的变化：分箱 RMSE + 中位残差。

    左联看绝对误差，右联看偏置 —— 一条曲线高说明噪声大，偏离 0 说明系统性
    偏差（例如高温缺电子态导致的低估）。
    """
    setup()
    info = TARGETS[target]
    d = err[err["target"] == target].copy()
    if d.empty:
        return []

    edges = np.array([100, 300, 600, 1000, 1500, 2000, 2500, 3000, 4000, 6000],
                     float)
    edges = edges[(edges >= d["T/K"].min()) & (edges <= d["T/K"].max() + 1)]
    if len(edges) < 3:
        return []
    d["bin"] = pd.cut(d["T/K"], edges, right=False)
    models = list(dict.fromkeys(d["model"]))

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))

    for model in models:
        s = d[d["model"] == model]
        g = s.groupby("bin", observed=True)["residual"]
        rmse = np.sqrt(g.apply(lambda v: float(np.mean(v ** 2))))
        mid = np.array([iv.mid for iv in rmse.index], float)
        axes[0].plot(mid, rmse.to_numpy(float), "-o", ms=3.2, lw=1.1,
                     color=model_color(model), label=MODEL_SHORT[model])
        axes[1].plot(mid, g.median().to_numpy(float), "-o", ms=3.2, lw=1.1,
                     color=model_color(model), label=MODEL_SHORT[model])

    axes[0].set_ylabel(f"分箱 RMSE / {info['unit']}")
    axes[0].set_title("(a) 绝对误差随温度", fontsize=9.8)
    axes[1].axhline(0, color="#39485A", lw=0.9)
    axes[1].set_ylabel(f"中位残差 / {info['unit']}")
    axes[1].set_title("(b) 系统偏置随温度", fontsize=9.8)
    for ax in axes:
        ax.set_xlabel("温度 $T$ / K")
        ax.set_xlim(d["T/K"].min() - 120, d["T/K"].max() + 200)
        ax.margins(y=0.14)          # 顶部留量，避免低温段极值贴边被误读为截断
        clean(ax)
    # 两条曲线在低温段都陡起、高温段贴近 0，右上角是唯一的空白区
    axes[0].legend(ncol=2, fontsize=7.2, loc="upper right")
    fig.suptitle(f"{info['cn']}：误差的温度结构", fontsize=10.8, y=1.02)
    fig.tight_layout()
    return save(fig, info["folder"], "fig06_error_vs_temperature")


__all__ = ["fig_temperature_curves", "fig_error_vs_temperature"]
