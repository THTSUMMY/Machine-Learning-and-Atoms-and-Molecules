# -*- coding: utf-8 -*-
"""不确定性 / 适用域图：覆盖率、区间宽度、风险–覆盖、OOD–误差、OOD 分布。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import config as C
from . import plot_style as P
from .plot_style import C_MEAS, C_PRED, C_AN, C_WARN, C_FILL


def _cn(t: str) -> str:
    return C.TARGETS.get(t, {}).get("cn", t)


def _short(t: str) -> str:
    return C.TARGETS.get(t, {}).get("short", t)


def fig_conformal_coverage(conf: pd.DataFrame) -> list:
    if conf.empty:
        return []
    targets = [t for t in C.TARGET_ORDER if t in set(conf["target"])]
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    x = np.arange(len(targets))
    for j, alpha in enumerate([a for a in (0.05, 0.10) if a in set(conf["alpha"])]):
        sub = conf[conf["alpha"] == alpha].set_index("target").reindex(targets)
        ax.bar(x + (j - 0.5) * 0.34, sub["coverage"], width=0.32,
               label=f"名义 {1-alpha:.0%}", color=[C_AN, C_MEAS][j % 2],
               alpha=0.9)
    ax.axhline(0.90, color=C_PRED, ls="--", lw=1.1, label="名义 90%")
    ax.set_xticks(x)
    ax.set_xticklabels([_short(t) for t in targets], rotation=25, ha="right")
    ax.set_ylabel("实测覆盖率")
    ax.set_ylim(0, 1.05)
    ax.set_title("Split conformal：验证集校准 → 测试集覆盖率", fontsize=10)
    ax.legend(ncol=3, loc="lower right")
    P.clean(ax, "y")
    fig.tight_layout()
    return P.save(fig, "00_overview", "fig_uq_conformal_coverage")


def fig_conformal_width(conf: pd.DataFrame) -> list:
    if conf.empty:
        return []
    targets = [t for t in C.TARGET_ORDER if t in set(conf["target"])]
    sub = conf[conf["alpha"] == 0.10].set_index("target").reindex(targets)
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    x = np.arange(len(targets))
    ax.bar(x, sub["width_norm"], color=C_FILL, edgecolor="#6B7C8C", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([_short(t) for t in targets], rotation=25, ha="right")
    ax.set_ylabel("区间宽度 / std(y)")
    ax.set_title("90% conformal 区间宽度（归一化）", fontsize=10)
    P.clean(ax, "y")
    fig.tight_layout()
    return P.save(fig, "00_overview", "fig_uq_conformal_width")


def fig_risk_coverage(rej: pd.DataFrame) -> list:
    if rej.empty:
        return []
    targets = [t for t in C.TARGET_ORDER if t in set(rej["target"])]
    ncol = 3
    nrow = int(np.ceil(len(targets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9.4, 2.7 * nrow + 0.3),
                             squeeze=False, sharex=True)
    for ax, t in zip(axes.ravel(), targets):
        sub_all = rej[rej["target"] == t]
        if "score" in sub_all.columns:
            for sc, col, lab in (("ood_maha_log", C_PRED, "Mahalanobis"),
                                 ("ood_knn_log", C_AN, "kNN")):
                sub = sub_all[sub_all["score"] == sc].sort_values("coverage")
                if len(sub):
                    ax.plot(sub["coverage"], sub["rmse"], marker="o", ms=2.5,
                            lw=1.2, color=col, label=lab)
            ax.legend(fontsize=7, frameon=False)
        else:
            sub = sub_all.sort_values("coverage")
            ax.plot(sub["coverage"], sub["rmse"], marker="o", ms=2.8, lw=1.2,
                    color=C_PRED)
        ax.set_title(_short(t), fontsize=9)
        ax.set_xlabel("保留比例（1.0=不拒答）")
        ax.set_ylabel("保留样本 RMSE")
        P.clean(ax, "y")
    for ax in axes.ravel()[len(targets):]:
        ax.set_visible(False)
    fig.suptitle("按 OOD 拒答：风险–覆盖曲线", fontsize=10.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return P.save(fig, "00_overview", "fig_uq_risk_coverage")


def fig_ood_error(ood: pd.DataFrame, test: pd.DataFrame,
                  best: pd.DataFrame) -> list:
    if ood.empty or test.empty:
        return []
    targets = [t for t in C.TARGET_ORDER if t in set(best["target"])]
    ncol = 3
    nrow = int(np.ceil(len(targets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9.6, 2.8 * nrow + 0.3),
                             squeeze=False)
    for ax, t in zip(axes.ravel(), targets):
        b = best[best["target"] == t]
        if b.empty:
            continue
        model = b.iloc[0]["model"]
        sub = test[(test["target"] == t) & (test["model"] == model)].merge(
            ood[["molecule", "T/K", "ood_maha_log"]],
            on=["molecule", "T/K"], how="left")
        ax.scatter(sub["ood_maha_log"], np.abs(sub["residual"]),
                   s=5, alpha=0.45, color=C_MEAS, edgecolors="none")
        ax.set_title(_short(t), fontsize=9)
        ax.set_xlabel("log(1+Mahalanobis)")
        ax.set_ylabel("|残差|")
        P.clean(ax, "y")
    for ax in axes.ravel()[len(targets):]:
        ax.set_visible(False)
    fig.suptitle("OOD 距离 vs 绝对误差（测试集，best model）", fontsize=10.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return P.save(fig, "00_overview", "fig_uq_ood_error")


def fig_ood_distribution(ood: pd.DataFrame) -> list:
    if ood.empty:
        return []
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    bins = np.linspace(ood["ood_maha_log"].min(), ood["ood_maha_log"].max(), 45)
    for split, color, label in (("train", C_MEAS, "训练"),
                                ("val", C_WARN, "验证"),
                                ("test", C_PRED, "测试")):
        sub = ood[ood["split"] == split]
        ax.hist(sub["ood_maha_log"], bins=bins, density=True, alpha=0.35,
                color=color, label=label)
    ax.set_xlabel("log(1+Mahalanobis)")
    ax.set_ylabel("密度")
    ax.set_title("适用域：OOD 分数分布", fontsize=10)
    ax.legend()
    P.clean(ax, "y")
    fig.tight_layout()
    return P.save(fig, "00_overview", "fig_uq_ood_distribution")


__all__ = ["fig_conformal_coverage", "fig_conformal_width",
           "fig_risk_coverage", "fig_ood_error", "fig_ood_distribution"]
