# -*- coding: utf-8 -*-
r"""
描述符权重占比柱状图。

每个目标一格：Top-K 描述符的权重占比（%，同一目标内求和为 100）。
最后一格是七目标平均 —— 平均权重再归一化，用来看"总体上谁在起作用"。

两种划分各出一张图（随机 8:2 / 分组 5 折），落盘根目录由
``plot_style.set_output`` 决定，所以两张图同版式、不同标题，不会互相覆盖。

颜色按特征层次分：光谱常数（蓝）/ 温度坐标（橙）。本版特征只有这两层，
解析派生量不在特征里，所以图例只有两项 —— 这是口径收紧后的正常结果。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt      # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from ..config import FEATURE_CN, FEATURE_LAYER, TARGETS, TARGET_ORDER
from .plot_style import C_TEXT, clean, protocol, save, setup

C_SPECTRAL = "#4E79A7"      # 光谱常数
C_TEMP = "#E8A33D"          # 温度坐标
_OTHER = "#86B6A6"


def _layer_color(feature: str) -> str:
    layer = FEATURE_LAYER.get(feature)
    if layer == "温度坐标":
        return C_TEMP
    if layer == "光谱常数":
        return C_SPECTRAL
    return _OTHER


def _label(feature: str) -> str:
    return FEATURE_CN.get(feature, feature)


def fig_descriptor_weight(tab: pd.DataFrame, proto: str,
                          top_k: int = 9) -> list:
    """两口径各一张：7 个目标 + 七目标平均的权重占比柱状图。

    ``tab`` 是长表，含 protocol / target / feature / weight 四列。
    """
    setup()
    d = tab[tab["protocol"] == proto]
    if d.empty:
        return []

    panels = [(t, d[d["target"] == t]) for t in TARGET_ORDER
              if (d["target"] == t).any()]
    # 平均面板：先对每个目标归一化，再取均值、再归一化
    piv = d.pivot_table(index="feature", columns="target", values="weight")
    piv = piv.div(piv.sum(axis=0), axis=1)
    avg = piv.mean(axis=1).sort_values(ascending=False)

    n = len(panels) + 1
    ncol = 2
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.55 * ncol, 2.62 * nrow))
    axes = np.atleast_1d(axes).ravel()

    for ax, (tgt, sub) in zip(axes, panels):
        s = (sub.set_index("feature")["weight"]
             .sort_values(ascending=False).head(top_k))[::-1]
        y = np.arange(len(s))
        ax.barh(y, s.to_numpy(float) * 100.0, 0.66,
                color=[_layer_color(f) for f in s.index],
                edgecolor="white", lw=0.4, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([_label(f) for f in s.index], fontsize=7.0)
        for yi, v in zip(y, s.to_numpy(float) * 100.0):
            if v < 0.5:                      # 0 标签只会把图糊满，省掉
                continue
            ax.text(v + 0.6, yi, f"{v:.0f}", va="center", ha="left",
                    fontsize=6.4, color=C_TEXT, zorder=4)
        ax.set_xlim(0, max(12.0, float(s.max()) * 100.0 * 1.18))
        ax.set_title(f"{TARGETS[tgt]['cn']} · {TARGETS[tgt]['short']}",
                     fontsize=9.2)
        ax.set_xlabel("权重占比 / %", fontsize=8.0)
        clean(ax, grid="x")

    # 平均面板
    ax = axes[len(panels)]
    s = avg.head(top_k)[::-1]
    y = np.arange(len(s))
    ax.barh(y, s.to_numpy(float) * 100.0, 0.66,
            color=[_layer_color(f) for f in s.index],
            edgecolor="white", lw=0.4, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([_label(f) for f in s.index], fontsize=7.0)
    for yi, v in zip(y, s.to_numpy(float) * 100.0):
        if v < 0.5:
            continue
        ax.text(v + 0.6, yi, f"{v:.0f}", va="center", ha="left",
                fontsize=6.4, color=C_TEXT, zorder=4)
    ax.set_xlim(0, max(12.0, float(s.max()) * 100.0 * 1.18))
    ax.set_title("七目标平均权重", fontsize=9.2)
    ax.set_xlabel("权重占比 / %", fontsize=8.0)
    clean(ax, grid="x")

    for ax in axes[n:]:
        ax.axis("off")

    handles = [Patch(facecolor=C_SPECTRAL, label="● 光谱常数"),
               Patch(facecolor=C_TEMP, label="● 温度坐标 $T$")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8.0,
               framealpha=0.95, bbox_to_anchor=(0.5, -0.004))
    pr = protocol()
    fig.suptitle(f"各描述符对各热力学量的权重占比（{pr['cn']}）\n"
                 "置换重要性负值截断后归一化，同一目标内求和为 100%；"
                 "只列 Top-9",
                 fontsize=10.6)
    fig.tight_layout(rect=(0, 0.035, 1, 0.952))
    return save(fig, "00_dataset_overview", "fig09_descriptor_weight")


__all__ = ["fig_descriptor_weight"]
