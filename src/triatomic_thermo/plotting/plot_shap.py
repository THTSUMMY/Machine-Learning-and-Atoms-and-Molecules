# -*- coding: utf-8 -*-
"""SHAP 图：全局 beeswarm / 重要性柱 / 局部 waterfall / 依赖 / 跨目标热图。

与 plot_feature_importance 的分工
---------------------------------
* 置换重要性回答「打乱这一列，测试 R² 掉多少」——模型无关，但只有全局排序；
* SHAP 回答「这一行、这个特征把预测推高/推低多少」——有符号、可局部，
  但依赖背景分布与特征相关性。两套图并列，不互相替代。

颜色约定与项目其余图一致：● 光谱常数蓝、○ 物理派生量绿、温度坐标橙。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt      # noqa: E402

from ..config import (FEATURE_CN, FEATURE_LAYER, MODEL_SHORT, TARGETS)
from .plot_style import (C_GRID, C_TEXT, clean, save, setup, use_output)


def _feat_label(f: str) -> str:
    return FEATURE_CN.get(f, f)


def _space_note(space: str) -> str:
    return f"\n解释对象：{space}" if space else ""


def _feat_color(f: str) -> str:
    layer = FEATURE_LAYER.get(f, "")
    if layer == "光谱常数":
        return "#4E79A7"
    if layer == "物理派生量":
        return "#86B6A6"
    if layer == "温度坐标":
        return "#E0A458"
    return "#B0B7BF"


def fig_shap_beeswarm(exp, target: str, model: str, space: str = "") -> list:
    """SHAP beeswarm：一行一个测试点，横轴为归因值。"""
    import shap
    setup()
    info = TARGETS[target]
    shap.plots.beeswarm(exp, max_display=15, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.8, 5.4)
    ax = fig.axes[0]
    ax.set_title(f"{info['cn']}：SHAP beeswarm（{MODEL_SHORT.get(model, model)}）\n"
                 f"每点一行测试样本；颜色为该特征取值"
                 f"{_space_note(space)}", fontsize=10.0)
    ax.set_xlabel(f"SHAP 值（{info['unit']}）")
    clean(ax, grid="x")
    return save(fig, info["folder"], "fig_shap_beeswarm")


def fig_shap_bar(imp: pd.DataFrame, target: str, model: str,
                 top_k: int = 15, space: str = "") -> list:
    """mean|SHAP| 全局排名；按特征层次着色。"""
    setup()
    info = TARGETS[target]
    d = (imp.sort_values("mean_abs", ascending=False)
         .head(top_k).iloc[::-1])
    if d.empty:
        return []
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(d) + 1.8))
    y = np.arange(len(d))
    vals = d["mean_abs"].to_numpy(float)
    ax.barh(y, vals, 0.66,
            color=[_feat_color(f) for f in d["feature"]],
            edgecolor="white", lw=0.4, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([_feat_label(f) for f in d["feature"]], fontsize=8.0)
    for yi, v, sh in zip(y, vals, d["share"].to_numpy(float)):
        ax.text(v, yi, f" {v:.3g} ({100*sh:.1f}%)", va="center",
                fontsize=7.2, color=C_TEXT)
    ax.set_xlabel(f"mean |SHAP|（{info['unit']}）")
    ax.set_title(f"{info['cn']}：SHAP 全局重要性"
                 f"（{MODEL_SHORT.get(model, model)}）"
                 f"{_space_note(space)}", fontsize=10.4)
    ax.set_xlim(0, max(vals.max() * 1.35, 1e-12))
    clean(ax, grid="x")
    return save(fig, info["folder"], "fig_shap_bar")


def fig_shap_waterfall(exp, i: int, target: str, tag: str, model: str,
                       molecule: str, temperature: float,
                       space: str = "") -> list:
    """单行 waterfall；tag=worst/typical 由调用方按误差规则选。"""
    import shap
    setup()
    info = TARGETS[target]
    # shap.plots.waterfall 只接受 base_values 为标量的单行 Explanation；
    # 这里显式切一行，避免 float(array) 的 TypeError。
    row = shap.Explanation(
        values=np.asarray(exp.values[i]),
        base_values=float(np.asarray(exp.base_values)[i]),
        data=np.asarray(exp.data[i]),
        feature_names=list(exp.feature_names),
    )
    shap.plots.waterfall(row, max_display=12, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9.4, 5.8)
    ax = fig.axes[0]
    # 负贡献条的值标签落在坐标轴左缘，和较长的中文特征名容易重叠；
    # 把绘图区右移并加宽画布，给左侧标签留空间。
    try:
        fig.subplots_adjust(left=0.40, right=0.98, top=0.84, bottom=0.13)
        ax.tick_params(axis="y", pad=34, labelsize=9.0)
    except Exception:
        pass
    err = float(np.asarray(exp.values[i]).sum())
    ax.set_title(
        f"{info['cn']}：{tag} 样本（{molecule}, {temperature:.0f} K）\n"
        f"{MODEL_SHORT.get(model, model)} · 该行预测与基线差 {err:+.4g} "
        f"{info['unit']}{_space_note(space)}", fontsize=9.7)
    return save(fig, info["folder"], f"fig_shap_waterfall_{tag}")


def fig_shap_dependence(exp, feature: str, target: str, model: str,
                        space: str = "") -> list:
    """Top-1 特征的 SHAP 依赖图。"""
    import shap
    setup()
    info = TARGETS[target]
    names = list(exp.feature_names)
    # explanation() 把特征名换成了中文展示名；这里同时接受原始列名。
    key = feature if feature in names else _feat_label(feature)
    if key not in names:
        return []
    idx = names.index(key)
    # shap 0.52 的 Explanation.__getitem__ 在 data 为 DataFrame/ndarray 混合时
    # 对第二列起会抛 IndexError；这里直接用底层数组切一列，绕开该路径。
    one = shap.Explanation(
        values=np.asarray(exp.values)[:, [idx]],
        base_values=np.asarray(exp.base_values),
        data=np.asarray(exp.data)[:, [idx]],
        feature_names=[names[idx]],
    )
    shap.plots.scatter(one, show=False)
    fig = plt.gcf()
    fig.set_size_inches(6.0, 4.3)
    ax = fig.axes[0]
    ax.set_title(f"{info['cn']}：{_feat_label(feature)} 的 SHAP 依赖"
                 f"（{MODEL_SHORT.get(model, model)}）"
                 f"{_space_note(space)}", fontsize=10.0)
    ax.set_xlabel(_feat_label(feature))
    ax.set_ylabel(f"SHAP 值（{info['unit']}）")
    clean(ax, grid="both")
    return save(fig, info["folder"], "fig_shap_dependence_top1")


def fig_shap_global_heatmap(tab: pd.DataFrame, protocol: str,
                            top_k: int = 15) -> list:
    """跨目标：每目标按 mean|SHAP| 归一化后的特征×目标热图。"""
    setup()
    if tab.empty:
        return []
    p = (tab.pivot_table(index="target", columns="feature",
                         values="mean_abs", aggfunc="first")
         .reindex([t for t in TARGETS if t in set(tab["target"])]))
    p = p.dropna(axis=1, how="all")
    # 每个目标内部归一到占比；避免 fH（kJ）与 logKf（无量纲）直接比大小
    share = p.div(p.sum(axis=1).replace(0, np.nan), axis=0) * 100.0
    order = share.mean(axis=0).sort_values(ascending=False).head(top_k).index
    share = share[order]
    labels = [_feat_label(f) for f in share.columns]

    fig, ax = plt.subplots(figsize=(max(8.6, 0.56 * len(labels) + 2.6),
                                    0.46 * len(share) + 1.9))
    im = ax.imshow(share.to_numpy(float), aspect="auto", cmap="YlOrRd",
                   vmin=0, vmax=max(1.0, np.nanmax(share.to_numpy(float))))
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.7)
    ax.set_yticks(np.arange(len(share)))
    ax.set_yticklabels([TARGETS[t]["cn"] for t in share.index], fontsize=8.4)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.iloc[i, j]
            if np.isfinite(v) and v >= 2.0:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        fontsize=6.5,
                        color="white" if v > np.nanmax(share.to_numpy()) * .55
                        else C_TEXT)
    ax.set_title(f"跨目标 SHAP 重要性（{protocol}）\n"
                 f"每行归一化为该目标 mean|SHAP| 的占比（%）", fontsize=10.4)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015,
                 label="占该目标总 mean|SHAP| 的百分比")
    clean(ax, grid="")
    ax.grid(False)
    return save(fig, "00_dataset_overview", "fig_shap_global_heatmap")


__all__ = ["fig_shap_beeswarm", "fig_shap_bar", "fig_shap_waterfall",
           "fig_shap_dependence", "fig_shap_global_heatmap"]
