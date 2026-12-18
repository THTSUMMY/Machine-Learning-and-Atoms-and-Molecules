# -*- coding: utf-8 -*-
"""
预测值 vs 实际值（parity）图。

每个热力学目标输出两类：
    fig01_parity_grid.png        5 个模型并排 + 解析近似对照，一张看全
    fig02_parity_<model>.png     单模型大图，便于放进论文正文

读图要点
--------
* 对角线是 y=x，不是拟合线 —— 拟合线好看只说明线性相关，不说明准确；
* 两条虚线是 ±1×RMSE，点落在带内的比例直接对应误差分布；
* 颜色是**局部点密度**（log 标度），不是第三个变量。上千个点叠在一起时，
  单色散点会掩盖"哪里点最多"，密度着色能看出样本集中在低值区。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import MODEL_CN, MODEL_SHORT, TARGETS
from .plot_style import (C_AN, C_MEAS, C_PRED, C_TEXT, C_WARN, clean,
                         density_scatter, metric_box, model_color, panel_label,
                         protocol, save, setup)

# 引入 pyplot 需要先 setup 字体，故在函数内部导入，避免模块级副作用
import matplotlib.pyplot as plt      # noqa: E402


def _axis_limits(y_true, y_pred, pad: float = 0.05) -> tuple[float, float]:
    """统一两轴范围，留 5% 边距。"""
    lo = float(np.nanmin([np.nanmin(y_true), np.nanmin(y_pred)]))
    hi = float(np.nanmax([np.nanmax(y_true), np.nanmax(y_pred)]))
    span = hi - lo
    if span <= 0:
        span = max(abs(hi), 1.0)
    return lo - pad * span, hi + pad * span


def _decorate(ax, target: str, y_true, y_pred, metrics: dict,
              show_xlabel: bool = True, show_ylabel: bool = True):
    """画 1:1 线、误差带、指标框、轴标签。"""
    lo, hi = _axis_limits(y_true, y_pred)
    ax.plot([lo, hi], [lo, hi], "-", lw=1.15, color="#39485A", zorder=4)
    rmse = metrics["rmse"]
    ax.fill_between([lo, hi], [lo - rmse, hi - rmse], [lo + rmse, hi + rmse],
                    color=C_PRED, alpha=0.07, zorder=1, lw=0)
    for sign in (-1, 1):
        ax.plot([lo, hi], [lo + sign * rmse, hi + sign * rmse], "--",
                lw=0.85, color=C_PRED, alpha=0.55, zorder=2)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")

    info = TARGETS[target]
    if show_xlabel:
        ax.set_xlabel(f"实际值 / {info['unit']}")
    if show_ylabel:
        ax.set_ylabel(f"预测值 / {info['unit']}")

    txt = (f"$R^2$ = {metrics['r2']:.4f}\n"
           f"RMSE = {metrics['rmse']:.3f}\n"
           f"MAE = {metrics['mae']:.3f}\n"
           f"n = {metrics['n']}")
    # 指标框固定放左上：parity 图的高值区在右上、点最密的是左下，
    # 左上（大实际值 / 小预测值）通常最空，$R^2$ 为负时尤其如此。
    metric_box(ax, txt, loc="upper left", fontsize=7.6)
    clean(ax, grid="both")


# ------------------------------------------------------------------ 单模型
def fig_parity_single(pred: pd.DataFrame, target: str, model: str,
                      metrics: dict) -> list:
    """单模型 parity 大图。"""
    setup()
    d = pred[(pred["target"] == target) & (pred["model"] == model)]
    if d.empty:
        return []

    fig, ax = plt.subplots(figsize=(4.5, 4.3))
    sc = density_scatter(ax, d["y_true"], d["y_pred"], bins=46, s=7.0)
    _decorate(ax, target, d["y_true"], d["y_pred"], metrics)

    info = TARGETS[target]
    ax.set_title(f"{info['cn']} · {MODEL_CN[model]}\n{protocol()['cn']}",
                 fontsize=10.2, pad=6)
    cb = fig.colorbar(sc, ax=ax, fraction=0.043, pad=0.02)
    cb.set_label("局部点密度", fontsize=7.6)
    cb.ax.tick_params(labelsize=7.0)

    folder = info["folder"]
    stem = f"fig02_parity_{model}"
    return save(fig, folder, stem)


# ------------------------------------------------------------------ 模型网格
def fig_parity_grid(pred: pd.DataFrame, target: str, metrics: pd.DataFrame,
                    analytic: pd.DataFrame | None = None) -> list:
    """留存模型 + 解析近似，网格按实际模型数自适应（3 模型 → 2×2）。"""
    setup()
    info = TARGETS[target]
    d = pred[pred["target"] == target]
    models = list(dict.fromkeys(d["model"]))          # 保持出现顺序

    # 剔弱后同一目标的模型数不再固定为 5：硬编码 6 格会留下空白面板，
    # 而空白面板在答辩时会被误读成"图没画出来"。
    n_panel = len(models) + 1
    ncol = 3 if n_panel > 4 else 2
    nrow = int(np.ceil(n_panel / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.45 * ncol, 3.35 * nrow),
                             squeeze=False)

    mt = metrics[metrics["target"] == target].set_index("model")

    for k, model in enumerate(models):
        ax = axes[k // ncol][k % ncol]
        sub = d[d["model"] == model]
        sc = density_scatter(ax, sub["y_true"], sub["y_pred"], bins=40, s=5.5)
        _decorate(ax, target, sub["y_true"], sub["y_pred"],
                  mt.loc[model].to_dict(),
                  show_xlabel=(k // ncol == nrow - 1 or k >= n_panel - ncol),
                  show_ylabel=(k % ncol == 0))
        ax.set_title(f"{MODEL_CN[model]}（{MODEL_SHORT[model]}）", fontsize=9.6)
        panel_label(ax, chr(97 + k))

    # 最后一格：有解析量就画解析近似，没有就画最优模型的残差图
    k = len(models)
    ax = axes[k // ncol][k % ncol]
    if analytic is not None:
        a = analytic[analytic["target"] == target] if "target" in analytic else analytic
        y = a["y_true"].to_numpy(float)
        p = a["y_pred"].to_numpy(float)
        r2 = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        ax.scatter(y, p, s=4.6, color=C_AN, alpha=0.45, linewidths=0, zorder=3)
        _decorate(ax, target, y, p,
                  dict(r2=r2, rmse=rmse, mae=float(np.mean(np.abs(p - y))),
                       n=len(y)),
                  show_xlabel=True, show_ylabel=False)
        ax.set_title("解析近似（谐振子–刚性转子）", fontsize=9.6, color=C_AN)
    else:
        # 残差 vs 预测值：看误差是否随量级放大（异方差）
        best = mt["r2"].idxmax()
        sub = d[d["model"] == best]
        ax.axhline(0, color="#39485A", lw=1.1, zorder=4)
        ax.scatter(sub["y_pred"], sub["residual"], s=6.0,
                   color=model_color(best), alpha=0.62, linewidths=0, zorder=3)
        lim = float(np.nanmax(np.abs(sub["residual"]))) * 1.12
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(f"预测值 / {TARGETS[target]['unit']}")
        ax.set_ylabel(f"残差 / {TARGETS[target]['unit']}")
        ax.set_title(f"残差诊断 · {MODEL_SHORT[best]}（最优）", fontsize=9.6)
        from .plot_style import clean as _clean
        _clean(ax, grid="both")
    panel_label(ax, chr(97 + k))

    for k in range(n_panel, nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")

    # 用破折号而不是嵌套括号：口径名本身已含括号（"分子分组 5 折（整分子留出）"），
    # 再套一层会变成"（…（…），…）"，读起来像打错了。
    fig.suptitle(f"{info['cn']}：各模型预测 vs 实际 — {protocol()['cn']}",
                 fontsize=11.4, y=1.005)
    fig.tight_layout()
    return save(fig, info["folder"], "fig01_parity_grid")


def fig_residual_hist(pred: pd.DataFrame, target: str) -> list:
    """残差分布：各模型叠在一张图上，看偏置与厚尾。"""
    setup()
    info = TARGETS[target]
    d = pred[pred["target"] == target]
    models = list(dict.fromkeys(d["model"]))

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    lo = float(np.nanpercentile(d["residual"], 0.5))
    hi = float(np.nanpercentile(d["residual"], 99.5))
    bins = np.linspace(lo, hi, 55)

    for model in models:
        r = d.loc[d["model"] == model, "residual"].to_numpy(float)
        ax.hist(r, bins=bins, histtype="step", lw=1.35,
                color=model_color(model), label=MODEL_CN[model], zorder=3)

    ax.axvline(0, color="#39485A", lw=1.0, ls="-", zorder=4)
    ax.set_xlabel(f"残差（预测 − 实际）/ {info['unit']}")
    ax.set_ylabel("样本数")
    ax.set_title(f"{info['cn']}：{protocol()['holdout']}残差分布",
                 fontsize=10.4)
    ax.legend(ncol=3, fontsize=7.6, loc="upper right")
    clean(ax)
    return save(fig, info["folder"], "fig03_residual_histogram")


__all__ = ["fig_parity_single", "fig_parity_grid", "fig_residual_hist"]
