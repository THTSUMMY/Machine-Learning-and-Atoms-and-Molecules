# -*- coding: utf-8 -*-
"""
目标变量的样本分布（样本数 – 目标值柱状图）。

为什么必须画
------------
模型在分布稠密区表现好、在两端的表现差，这是所有回归问题的共性。不看分布
就无法判断一个 R²=0.95 是"全域都准"还是"稠密区准、两端崩"。三原子这 159 个
分子里，fH / fG 跨 ±800 kJ·mol$^{-1}$，lg K_f 跨 ±400，长尾会把平均指标拉好看。

图的读法
--------
堆叠柱按温度段着色（低温 / 中温 / 高温），这样一眼能看出"高温样本是否只贡献
了分布的右尾"。竖线是均值与中位数，两者分离的程度即偏度。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt      # noqa: E402

from ..config import TARGETS
from .plot_style import C_TEXT, C_WARN, clean, save, setup

# 温度分段：与 61 个温度点（100–6000 K，步长约 98 K）的物理分区一致
T_BANDS = [(0, 1000, "低温 <1000 K", "#4E79A7"),
           (1000, 3000, "中温 1000–3000 K", "#F28E2B"),
           (3000, 7000, "高温 >3000 K", "#E15759")]


def _stacked_hist(ax, y: np.ndarray, t: np.ndarray, bins: np.ndarray,
                  logy: bool = False) -> np.ndarray:
    """按温度段堆叠的直方图，返回每格的总高度。"""
    centers = 0.5 * (bins[:-1] + bins[1:])
    bottom = np.zeros(len(centers))
    for t0, t1, label, color in T_BANDS:
        m = (t >= t0) & (t < t1)
        if not m.any():
            continue
        h, _ = np.histogram(y[m], bins=bins)
        ax.bar(centers, h, width=np.diff(bins), bottom=bottom, color=color,
               edgecolor="white", linewidth=0.35, label=label, zorder=3)
        bottom += h
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(0.7, bottom.max() * 2.0)
    return bottom


def _stat_box(ax, y: np.ndarray) -> None:
    """右上角统计量文本框 + 均值/中位竖线。

    竖线必须在框里说明是哪一条 —— 否则读者看到两条线无从判断。
    """
    mean, med = float(np.mean(y)), float(np.median(y))
    ax.axvline(med, color=C_TEXT, lw=1.1, ls="-", zorder=5)
    ax.axvline(mean, color=C_WARN, lw=1.1, ls="--", zorder=5)
    ax.text(0.975, 0.94,
            f"中位 {med:.1f}（实线）\n均值 {mean:.1f}（虚线）\n"
            f"偏度 {(mean - med):+.1f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
            color=C_TEXT, linespacing=1.5, zorder=6,
            bbox=dict(boxstyle="round,pad=0.34", facecolor="white",
                      edgecolor="#C8D0D8", alpha=0.94, lw=0.7))


def fig_target_distribution(df: pd.DataFrame, target: str) -> list:
    r"""单目标的样本–目标值堆叠柱状图。

    长尾目标（$\lg K_f$ 就是典型：1%–99% 分位只占全范围的 20%，最大一格
    装了一半样本）线性直方图会退化成一根竖线。这类目标改画左右两联：
    左联全范围 + 对数纵轴（保住尾部），右联主体范围 + 线性纵轴（看形态）。
    """
    setup()
    info = TARGETS[target]
    y = df[target].to_numpy(float)
    t = df["T/K"].to_numpy(float)

    lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
    span = hi - lo
    lo, hi = lo - 0.02 * span, hi + 0.02 * span
    bins = np.linspace(lo, hi, 46)
    counts, _ = np.histogram(y, bins)
    concentrated = counts.max() / max(len(y), 1) > 0.30

    if concentrated:
        p1, p99 = np.percentile(y, [1, 99])
        pad = 0.06 * (p99 - p1)
        fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))

        ax = axes[0]
        _stacked_hist(ax, y, t, bins, logy=True)
        _stat_box(ax, y)
        ax.set_xlabel(f"{info['cn']} / {info['unit']}")
        ax.set_ylabel("样本数（对数刻度）")
        ax.set_title("(a) 全范围：长尾完整保留（对数纵轴）", fontsize=9.6)
        clean(ax)

        ax = axes[1]
        bins_z = np.linspace(p1 - pad, p99 + pad, 42)
        _stacked_hist(ax, y, t, bins_z)
        _stat_box(ax, y)
        ax.set_xlabel(f"{info['cn']} / {info['unit']}")
        ax.set_ylabel("样本数")
        ax.set_title("(b) 主体范围（1%–99% 分位）：线性纵轴", fontsize=9.6)
        clean(ax)

        n_out = int(((y < p1 - pad) | (y > p99 + pad)).sum())
        hh, ll = axes[0].get_legend_handles_labels()
        fig.legend(hh, ll, loc="lower center", ncol=3, frameon=False,
                   fontsize=7.6, bbox_to_anchor=(0.5, -0.045))
        fig.suptitle(f"{info['cn']} 的样本分布（n={len(y)}；"
                     f"右图裁去 {n_out} 个尾部样本，左图完整）",
                     fontsize=10.4, y=1.02)
        fig.tight_layout(rect=(0, 0.055, 1, 1))
    else:
        fig, ax = plt.subplots(figsize=(6.3, 3.6))
        bottom = _stacked_hist(ax, y, t, bins)
        _stat_box(ax, y)
        ax.set_xlabel(f"{info['cn']} / {info['unit']}")
        ax.set_ylabel("样本数")
        ax.set_title(f"{info['cn']} 的样本分布（n={len(y)}，"
                     f"{df['molecule'].nunique()} 个分子 × "
                     f"{df['T/K'].nunique()} 个温度点）", fontsize=10.0)
        ax.legend(ncol=3, fontsize=7.4, loc="upper center",
                  bbox_to_anchor=(0.5, -0.17), frameon=False)
        ax.set_ylim(0, bottom.max() * 1.14)
        clean(ax)

    return save(fig, info["folder"], "fig07_target_distribution")


def fig_all_target_distributions(df: pd.DataFrame) -> list:
    """2×4 总览：七个目标的分布并排，用于第一章的数据说明。"""
    setup()
    from ..config import TARGET_ORDER
    fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.0))
    axes = axes.ravel()

    for k, target in enumerate(TARGET_ORDER):
        ax = axes[k]
        info = TARGETS[target]
        y = df[target].to_numpy(float)
        y = y[np.isfinite(y)]
        ax.hist(y, bins=40, color="#7FA8CC", edgecolor="white", lw=0.35,
                zorder=3)
        ax.axvline(float(np.median(y)), color=C_TEXT, lw=0.9, zorder=4)
        ax.set_title(info["cn"], fontsize=9.2)
        ax.set_xlabel(info["unit"], fontsize=7.6)
        ax.set_ylabel("样本数", fontsize=7.6)
        ax.tick_params(labelsize=7.2)
        clean(ax)

    axes[-1].axis("off")
    axes[-1].text(0.02, 0.86,
                  "七个目标中有 3 个（$\\Delta_f H$、$\\Delta_f G$、$\\lg K_f$）\n"
                  "穿越 0，故不使用 MAPE；\n"
                  "$\\Phi$ 与 $\\lg K_f$ 可由另外两个目标恒等推出，\n"
                  "7 个目标只有 5 个独立自由度。",
                  fontsize=7.8, va="top", color=C_TEXT, linespacing=1.7)

    fig.suptitle("七个热力学目标的样本分布", fontsize=11.4, y=0.995)
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig02_target_distributions")


__all__ = ["fig_target_distribution", "fig_all_target_distributions", "T_BANDS"]
