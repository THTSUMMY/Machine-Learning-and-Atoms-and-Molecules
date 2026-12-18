# -*- coding: utf-8 -*-
"""
描述符贡献柱状图（置换重要性）。

每个目标一张「特征 × 模型」分组水平条形图：
    y 轴 —— 重要性排名前 12 的描述符
    x 轴 —— 打乱该描述符后测试集 R² 的下降量（无量纲，可跨目标比较）
    颜色 —— 各模型

为什么这张图必须按模型分组而不是只画平均值
------------------------------------------
同一份数据上，树模型会把重要性摊给一组高度相关的特征（θ_v1 与 ν1 携带同一
信息），核方法则倾向于把所有列都用上一点。只看平均会得到一条"每个特征都
差不多"的平滑曲线，看不出算法差异。分组画能直接读出「RF 依赖哪几列、
GPR 依赖哪几列、NN 是否在靠某单一维度」。

特征名前的符号：● 光谱常数（原始输入），○ 物理派生量（由光谱常数解析算出）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt      # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from ..config import FEATURE_CN, FEATURE_LAYER, MODEL_CN, MODEL_SHORT, TARGETS
from .plot_style import (C_GRID, C_TEXT, clean, model_color, protocol, save, setup)


def _short_label(feature: str) -> str:
    """图轴用的短标签：中文名 + 层次符号。"""
    cn = FEATURE_CN.get(feature, feature)
    mark = "●" if FEATURE_LAYER.get(feature) == "光谱常数" else "○"
    return f"{mark} {cn}"


def fig_feature_contribution(imp: pd.DataFrame, target: str,
                             top_k: int = 12) -> list:
    """单目标：Top-K 描述符 × 5 模型的置换重要性。

    ``imp`` 为长表，含列 feature / model / importance / sd。
    """
    setup()
    info = TARGETS[target]
    d = imp[imp["target"] == target].copy()
    if d.empty:
        return []

    models = [m for m in dict.fromkeys(d["model"])]
    # 以各模型重要性的平均排名挑 Top-K，避免只被某一个模型主导
    rank = (d.groupby("feature")["importance"]
            .apply(lambda v: float(np.mean(v))).sort_values(ascending=False))
    order = list(rank.head(top_k).index)[::-1]        # 反序，最重要的在最上

    fig, ax = plt.subplots(figsize=(7.4, 0.40 * len(order) + 1.9))
    y = np.arange(len(order))
    h = 0.16
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2) * h

    for i, model in enumerate(models):
        s = (d[d["model"] == model].set_index("feature")
             .reindex(order))
        vals = s["importance"].fillna(0).to_numpy(float)
        errs = s["sd"].fillna(0).to_numpy(float)
        ax.barh(y + offsets[i], vals, h, xerr=errs, color=model_color(model),
                edgecolor="white", lw=0.35, alpha=0.93, zorder=3,
                error_kw=dict(ecolor="#6B7A88", lw=0.6, capsize=1.4),
                label=f"{MODEL_CN[model]}")

    ax.set_yticks(y)
    ax.set_yticklabels([_short_label(f) for f in order], fontsize=8.0)
    ax.axvline(0, color="#39485A", lw=0.85, zorder=4)
    ax.set_xlabel(f"打乱该描述符后{protocol()['holdout']} $R^2$ 的下降量")
    ax.set_title(f"{info['cn']}：各描述符对各模型精度的贡献\n"
                 f"置换重要性（{protocol()['holdout']}）· "
                 "● 光谱常数  ○ 物理派生量",
                 fontsize=10.2)
    ax.set_ylim(-0.6, len(order) - 0.4)

    handles = [Patch(facecolor=model_color(m), label=MODEL_CN[m])
               for m in models]
    # ncol 必须等于模型数，否则 matplotlib 会按列填充、图例顺序错位
    ax.legend(handles=handles, ncol=len(models), fontsize=7.2,
              loc="lower right", framealpha=0.95)
    clean(ax, grid="x")
    return save(fig, info["folder"], "fig08_feature_contribution")


def fig_feature_contribution_overview(imp: pd.DataFrame,
                                      top_k: int = 15) -> list:
    """跨目标汇总：把 7 个目标的重要性取平均，看"全局最重要的描述符"。"""
    setup()
    if imp.empty:
        return []
    avg = (imp.groupby("feature")["importance"].mean()
           .sort_values(ascending=False).head(top_k)[::-1])

    fig, ax = plt.subplots(figsize=(6.2, 0.34 * len(avg) + 1.6))
    colors = ["#4E79A7" if FEATURE_LAYER.get(f) == "光谱常数" else "#86B6A6"
              for f in avg.index]
    ax.barh(np.arange(len(avg)), avg.to_numpy(float), 0.66, color=colors,
            edgecolor="white", lw=0.4, zorder=3)
    ax.set_yticks(np.arange(len(avg)))
    ax.set_yticklabels([_short_label(f) for f in avg.index], fontsize=8.0)
    ax.set_xlabel("七个目标的平均 $R^2$ 下降量")
    ax.set_title("全局描述符重要性（七目标平均）", fontsize=10.4)
    ax.legend(handles=[Patch(facecolor="#4E79A7", label="● 光谱常数"),
                       Patch(facecolor="#86B6A6", label="○ 物理派生量")],
              fontsize=7.6, loc="lower right")
    clean(ax, grid="x")
    return save(fig, "00_dataset_overview", "fig08_feature_importance_overview")


def fig_native_vs_permutation(native: pd.DataFrame, perm: pd.DataFrame,
                              target: str, model: str) -> list:
    """增益重要性 vs 置换重要性的一致性检查（只对树模型）。

    两者若排序差得远，说明增益重要性被高基数特征带偏，应以置换为准。
    """
    setup()
    if native is None or perm.empty:
        return []
    info = TARGETS[target]
    m = native.merge(perm[["feature", "importance"]], on="feature", how="inner")
    if len(m) < 4:
        return []
    m = m.sort_values("gain_importance", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    ax.scatter(m["gain_importance"], m["importance"], s=26,
               color=model_color(model), edgecolor="white", lw=0.5, zorder=3)
    for _, r in m.iterrows():
        ax.annotate(FEATURE_CN.get(r["feature"], r["feature"]),
                    (r["gain_importance"], r["importance"]),
                    fontsize=6.2, alpha=0.8,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("增益重要性（模型自带）")
    ax.set_ylabel("置换重要性（$R^2$ 下降）")
    ax.set_title(f"{info['short']} · {MODEL_SHORT[model]}：两种重要性的一致性",
                 fontsize=9.4)
    clean(ax, grid="both")
    return save(fig, info["folder"], f"fig10_native_vs_permutation_{model}")


__all__ = ["fig_feature_contribution", "fig_feature_contribution_overview",
           "fig_native_vs_permutation"]
