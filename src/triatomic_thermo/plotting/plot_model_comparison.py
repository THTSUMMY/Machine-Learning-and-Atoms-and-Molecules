# -*- coding: utf-8 -*-
"""
模型横向对比图。

三类：
    fig04_model_comparison.png   单目标：各模型 R²（左）与 RMSE（右）
    fig01_model_target_heatmap   全局：5 模型 × 7 目标的 R² 热力图
    fig03_protocol_comparison    随机划分 vs 分子分组划分的落差
    fig08_val_test_gap           验证集选参与测试集评估的落差

最后一张是全工程最重要的一张图：它把"随机划分的 0.99"和"换分子的 0.6"
并排放，读者一眼能看到插值口径的高分来自哪里。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ..config import (MODEL_CN, MODEL_ORDER, MODEL_SHORT, TARGETS,
                      TARGET_ORDER)
from .plot_style import (C_AN, C_MEAS, C_PRED, C_TEXT, C_WARN, clean,
                         model_color, protocol, protocol_name, save, setup)


# 当前口径 → 指标表里的 protocol 取值。分组口径的图用「池化」指标，
# 这样指标框里的 R² 与散点图严格对应（折均 R² 不对应任何一张散点）。
_PROTO_METRIC = {"random": "random", "group": "group_pooled",
                 "molecule3": "molecule3", "temperature3": "temperature3"}


def _active(metrics: pd.DataFrame) -> pd.DataFrame:
    """取出与当前口径匹配的指标行；找不到就原样返回（单口径表）。"""
    if "protocol" not in metrics.columns:
        return metrics
    want = _PROTO_METRIC.get(protocol_name(), "random")
    sub = metrics[metrics["protocol"] == want]
    return sub if not sub.empty else metrics


# ------------------------------------------------------------------ 单目标
def fig_target_model_comparison(metrics: pd.DataFrame, target: str) -> list:
    """单目标：各模型的 R² 与 RMSE 左右两联。"""
    setup()
    info = TARGETS[target]
    d = _active(metrics)
    d = d[d["target"] == target].copy()
    if d.empty:
        return []
    d["order"] = d["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    d = d.sort_values("order")

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.15))
    x = np.arange(len(d))
    colors = [model_color(m) for m in d["model"]]

    # (a) R²
    ax = axes[0]
    bars = ax.bar(x, d["r2"], 0.62, color=colors, edgecolor="white", lw=0.6,
                  zorder=3)
    best = int(np.argmax(d["r2"].to_numpy(float)))
    for i, (b, v) in enumerate(zip(bars, d["r2"])):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.4, color=C_TEXT,
                rotation=0 if v > 0.15 else 90)
    bars[best].set_edgecolor("#C0392B")
    bars[best].set_linewidth(1.7)
    ax.set_ylim(min(0.0, float(d["r2"].min()) - 0.05), 1.10)
    ax.axhline(0, color="#8A97A5", lw=0.8)
    ax.set_ylabel("$R^2$")
    ax.set_title("(a) 解释方差", fontsize=9.8)

    # (b) RMSE
    ax = axes[1]
    bars = ax.bar(x, d["rmse"], 0.62, color=colors, edgecolor="white", lw=0.6,
                  zorder=3)
    best = int(np.argmin(d["rmse"].to_numpy(float)))
    for b, v in zip(bars, d["rmse"]):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.015, f"{v:.3g}",
                ha="center", va="bottom", fontsize=7.2, color=C_TEXT,
                rotation=90 if v > 0.35 * d["rmse"].max() else 0)
    bars[best].set_edgecolor("#C0392B")
    bars[best].set_linewidth(1.7)
    ax.set_ylim(0, float(d["rmse"].max()) * 1.18)
    ax.set_ylabel(f"RMSE / {info['unit']}")
    ax.set_title("(b) 绝对误差", fontsize=9.8)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in d["model"]], fontsize=8.4)
        clean(ax)

    fig.suptitle(f"{info['cn']}：各模型优劣对比（{protocol()['short']}）",
                 fontsize=10.8, y=1.03)
    fig.tight_layout()
    return save(fig, info["folder"], "fig04_model_comparison")


# ------------------------------------------------------------------ 热力图
def fig_model_target_heatmap(metrics: pd.DataFrame) -> list:
    """留存模型 × 7 目标的 R² 热力图（被剔组合留空并标「—」）。"""
    setup()
    d = _active(metrics)
    piv = d.pivot_table(index="model", columns="target", values="r2")
    piv = piv.reindex(index=[m for m in MODEL_ORDER if m in piv.index],
                      columns=TARGET_ORDER)

    cmap = LinearSegmentedColormap.from_list(
        "r2map", ["#B03A2E", "#E8A33D", "#F4F1DE", "#7FB69E", "#1F5C6E"])

    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    im = ax.imshow(piv.to_numpy(float), cmap=cmap, vmin=0.0, vmax=1.0,
                   aspect="auto")

    ax.set_xticks(np.arange(len(TARGET_ORDER)))
    ax.set_xticklabels([TARGETS[t]["short"] for t in TARGET_ORDER], fontsize=8.6)
    ax.set_yticks(np.arange(len(piv)))
    ax.set_yticklabels([f"{MODEL_CN[m]}（{MODEL_SHORT[m]}）" for m in piv.index],
                       fontsize=8.4)

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            if pd.isna(v):
                # 被剔弱的 (模型, 目标) 组合：显式标「—」，否则会渲染成 "nan"
                ax.text(j, i, "—", ha="center", va="center", fontsize=8.0,
                        color=C_TEXT)
                continue
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.0,
                    color="white" if v < 0.35 or v > 0.88 else C_TEXT,
                    fontweight="bold" if v >= 0.9 else "normal")

    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cb.set_label(f"{protocol()['holdout']} $R^2$", fontsize=8.2)
    cb.ax.tick_params(labelsize=7.4)
    ax.set_title(f"模型 × 目标：{protocol()['short']}下的 $R^2$ 全景",
                 fontsize=11.0, pad=8)
    ax.set_xlabel("热力学目标")
    ax.set_ylabel("回归模型")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig04_model_target_heatmap")


# ------------------------------------------------------------------ 协议对照
def fig_protocol_comparison(rand: pd.DataFrame, group: pd.DataFrame) -> list:
    """随机划分（插值）与分子分组划分（外推）的 R² 并排。

    同一模型、同一特征，唯一变量是划分方式。选取随机口径下 R² 最高的模型
    作为代表，避免用弱模型夸大落差。
    """
    setup()
    if rand.empty or group.empty:
        return []

    rows = []
    for t in TARGET_ORDER:
        a = rand[(rand["target"] == t) & (rand["protocol"] == "random")]
        b = group[(group["target"] == t)]
        if a.empty or b.empty:
            continue
        best_model = a.loc[a["r2"].idxmax(), "model"]
        ga = b[b["model"] == best_model]
        if ga.empty:
            continue
        rows.append(dict(target=t, model=best_model,
                         r2_random=float(a["r2"].max()),
                         r2_group=float(ga["r2"].iloc[0])))
    tab = pd.DataFrame(rows)
    if tab.empty:
        return []

    x = np.arange(len(tab))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 3.5))
    b1 = ax.bar(x - w / 2, tab["r2_random"], w, color="#4E79A7",
                edgecolor="white", lw=0.6, label="随机 8:2 划分（分子内插值）",
                zorder=3)
    b2 = ax.bar(x + w / 2, tab["r2_group"], w, color="#E15759",
                edgecolor="white", lw=0.6, label="按分子分组 5 折（换新分子）",
                zorder=3)

    for bars, vals in ((b1, tab["r2_random"]), (b2, tab["r2_group"])):
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v + (0.02 if v >= 0 else -0.06),
                    f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=7.2, color=C_TEXT)

    for i, r in tab.iterrows():
        drop = r["r2_random"] - r["r2_group"]
        ax.annotate("", xy=(i + w / 2, r["r2_group"]),
                    xytext=(i - w / 2, r["r2_random"]),
                    arrowprops=dict(arrowstyle="->", lw=0.8,
                                    color="#6B7A88", alpha=0.75))


    ax.axhline(0, color="#39485A", lw=0.9)
    # 落差写进刻度标签的第二行：放在柱间会与柱顶数值打架
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{TARGETS[t]['short']}\n$-$"
         f"{r['r2_random'] - r['r2_group']:.2f}"
         for t, (_, r) in zip(tab["target"], tab.iterrows())], fontsize=8.2)
    ax.set_xlabel("热力学目标（第二行为 $R^2$ 落差）", fontsize=8.6)
    ax.set_ylabel("测试集 $R^2$")
    ax.set_ylim(min(-0.3, float(tab["r2_group"].min()) - 0.18), 1.10)
    ax.set_title("划分协议决定结论：分子内插值 vs 换新分子", fontsize=11.0)
    ax.legend(fontsize=8.0, loc="lower left", ncol=2)
    clean(ax)
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig06_protocol_comparison")


# ------------------------------------------------------------------ 验证/测试
def fig_val_test_gap(metrics: pd.DataFrame) -> list:
    """验证集调参后的泛化落差：验证 R²（选参）vs 测试 R²（只评估一次）。

    左联把每个 (目标, 模型) 画成一个点：横轴验证集 R²、纵轴测试集 R²。
    点落在 45° 线下方表示测试比验证差（外推变难）；右上角越集中越稳。
    右联只画每个目标里验证 R² 最高的模型 —— 也就是真正被选中的那个 ——
    把它的验证/测试两根柱并排，直接读「调参时看到的好成绩」和
    「测试集上的真实成绩」差多少。
    """
    setup()
    d = _active(metrics)
    if d.empty or "val_r2" not in d.columns:
        return []

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0),
                             gridspec_kw={"width_ratios": [1.25, 1]})

    # (a) 全部 (目标, 模型) 组合
    ax = axes[0]
    palette = ["#4E79A7", "#F28E2B", "#59A14F", "#B07AA1", "#E15759",
               "#76B7B2", "#EDC948"]
    for k, t in enumerate(TARGET_ORDER):
        s = d[d["target"] == t]
        if s.empty:
            continue
        ax.scatter(s["val_r2"], s["r2"], s=22, color=palette[k % len(palette)],
                   edgecolor="white", lw=0.5, alpha=0.9,
                   label=TARGETS[t]["short"], zorder=3)
    lo = min(float(d["val_r2"].min()), float(d["r2"].min()), 0.0) - 0.05
    hi = max(float(d["val_r2"].max()), float(d["r2"].max()), 1.0) + 0.05
    ax.plot([lo, hi], [lo, hi], "--", color="#6B7A88", lw=1.0, zorder=2,
            label="测试 = 验证")
    ax.axhline(0, color="#39485A", lw=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"验证集 $R^2$（{protocol()['short']}，选参用）", fontsize=8.8)
    ax.set_ylabel("测试集 $R^2$（只评估一次）", fontsize=8.8)
    ax.set_title("(a) 每个目标×模型：验证 → 测试的落点", fontsize=9.8)
    ax.legend(fontsize=6.6, ncol=2, loc="lower right", framealpha=0.95)
    clean(ax, grid="both")

    # (b) 每个目标被验证集选中的模型
    ax = axes[1]
    rows = []
    for t in TARGET_ORDER:
        s = d[d["target"] == t]
        if s.empty:
            continue
        best = s.loc[s["val_r2"].idxmax()]
        rows.append((t, best["model"], float(best["val_r2"]),
                     float(best["r2"])))
    if not rows:
        return []
    x = np.arange(len(rows))
    w = 0.36
    ax.bar(x - w / 2, [r[2] for r in rows], w, color="#E9A13B",
           edgecolor="white", lw=0.6, label="验证集（选参）", zorder=3)
    ax.bar(x + w / 2, [r[3] for r in rows], w, color="#D1495B",
           edgecolor="white", lw=0.6, label="测试集（只评估）", zorder=3)
    for i, (_, _, v, te) in enumerate(rows):
        ax.text(i - w / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom",
                fontsize=6.8, color=C_TEXT)
        ax.text(i + w / 2, te + 0.012, f"{te:.2f}", ha="center", va="bottom",
                fontsize=6.8, color=C_TEXT)
    ax.axhline(0, color="#39485A", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{TARGETS[r[0]]['short']}\n{MODEL_SHORT[r[1]]}"
                        for r in rows], fontsize=7.6)
    ax.set_ylim(min(-0.05, min(r[3] for r in rows) - 0.08), 1.10)
    ax.set_ylabel("$R^2$")
    ax.set_title("(b) 被选中模型：验证 vs 测试", fontsize=9.8)
    ax.legend(fontsize=7.2, loc="lower left")
    clean(ax)

    fig.suptitle(f"{protocol()['cn']}：验证集调参后的泛化落差",
                 fontsize=10.8, y=1.02)
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig08_val_test_gap")


# ------------------------------------------------------------------ 稳定性
def fig_repeat_stability(rep: pd.DataFrame) -> list:
    """重复 10 次随机划分的 R² 分布（箱线 + 抖动点）。"""
    setup()
    if rep.empty:
        return []
    targets = [t for t in TARGET_ORDER if t in set(rep["target"])]
    models = [m for m in MODEL_ORDER if m in set(rep["model"])]

    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    width = 0.8 / max(len(models), 1)
    for i, model in enumerate(models):
        vals = [rep[(rep["target"] == t) & (rep["model"] == model)]["r2_mean"]
                .to_numpy(float) for t in targets]
        sds = [rep[(rep["target"] == t) & (rep["model"] == model)]["r2_sd"]
               .to_numpy(float) for t in targets]
        pos = np.arange(len(targets)) + (i - (len(models) - 1) / 2) * width
        ax.errorbar(pos, [v[0] if len(v) else np.nan for v in vals],
                    yerr=[s[0] if len(s) else np.nan for s in sds],
                    fmt="o", ms=4.2, lw=0, elinewidth=1.0, capsize=2.2,
                    color=model_color(model), label=MODEL_SHORT[model],
                    zorder=3)

    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels([TARGETS[t]["short"] for t in targets], fontsize=8.6)
    ax.set_ylabel("$R^2$（10 次随机划分，均值 ± SD）")
    ax.set_title("划分随机性带来的波动", fontsize=10.6)
    ax.legend(ncol=len(models), fontsize=7.6, loc="lower left")
    clean(ax)
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig05_repeat_stability")


def fig_fold_stability(preds: pd.DataFrame) -> list:
    """分组口径的稳定性：5 折各自算一次 R²，画折间极差。

    与随机口径的 ``fig05_repeat_stability`` 版式对齐（同坐标、同图例位置），
    但含义不同：
      - 随机口径的波动来自「换种子抽到不同的行」；
      - 分组口径的波动来自「换掉的那 3–4 个分子不同」。
    后者通常大得多 —— 这正是「按分子留出」比「换种子」更接近真实外推的原因。

    R² 由逐点预测按 (目标, 模型, 折) 分组重算，不依赖已聚合的指标表。
    """
    setup()
    if preds.empty or "fold" not in preds.columns:
        return []
    targets = [t for t in TARGET_ORDER if t in set(preds["target"])]
    models = [m for m in MODEL_ORDER if m in set(preds["model"])]

    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    width = 0.8 / max(len(models), 1)
    for i, model in enumerate(models):
        pos, mean, lo, hi = [], [], [], []
        for j, t in enumerate(targets):
            sub = preds[(preds["target"] == t) & (preds["model"] == model)]
            vals = []
            for _, g in sub.groupby("fold"):
                y, p = g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float)
                sst = float(np.sum((y - y.mean()) ** 2))
                if sst > 0:
                    vals.append(1 - float(np.sum((p - y) ** 2)) / sst)
            if not vals:
                continue
            v = np.array(vals, float)
            pos.append(j + (i - (len(models) - 1) / 2) * width)
            mean.append(float(v.mean()))
            lo.append(float(v.mean() - v.min()))
            hi.append(float(v.max() - v.mean()))
        if not pos:
            continue
        ax.errorbar(pos, mean, yerr=[lo, hi], fmt="o", ms=4.2, lw=0,
                    elinewidth=1.0, capsize=2.2, color=model_color(model),
                    label=MODEL_SHORT[model], zorder=3)

    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels([TARGETS[t]["short"] for t in targets], fontsize=8.6)
    ax.set_ylabel(f"$R^2$（{protocol()['short']}，折均与折间极差）")
    ax.set_title("换掉不同分子带来的波动（比换种子剧烈得多）", fontsize=10.6)
    ax.legend(ncol=len(models), fontsize=7.6, loc="lower left")
    clean(ax)
    fig.tight_layout()
    return save(fig, "00_dataset_overview", "fig05_repeat_stability")


__all__ = ["fig_target_model_comparison", "fig_model_target_heatmap",
           "fig_protocol_comparison", "fig_val_test_gap",
           "fig_repeat_stability", "fig_fold_stability"]

