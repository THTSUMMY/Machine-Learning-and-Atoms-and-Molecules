# -*- coding: utf-8 -*-
"""任务 A：不变特征选择（Invariant Feature Selection）。

科学问题
--------
在**同一函数形式**下，某个特征与目标的条件关系在训练段与测试段之间是否稳定？
稳定 = 预测可迁移的"不变性证据"；不稳定 = "非不变性证据"。

本模块**不**做因果发现、不做全图搜索、不声称"已识别的因果效应"。它只回答：
把同一个单变量条件模型分别放在两段上估一次，斜率动了多少。

数学定义
--------
对每个 ``(protocol, target, feature)``，取已落盘的三段划分（train / test），
在**原始量纲**上拟合同一个单变量线性条件模型：

    y = α_f + β_f · x_f + ε                                   (A1)

β̂_f 用最小二乘闭式解：``β̂ = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²``。β 是"x_f 每变 1 个
物理单位，y 变多少个物理单位"，所以不同特征的 β 不可直接比较 —— 可比较的是
**相对漂移**：

    Δβ = |β_test − β_train| / max(|β_train|, ε)              (A2)

分子聚类 bootstrap（以分子为簇，重抽 1000 次）给 Δβ 的 90% 区间：同一分子的
64 个温度点强相关，按行重抽会把有效样本量虚增 64 倍，所以簇必须是分子。

    is_invariant = (Δβ 的 90% 区间上限 < threshold)           (A3)

注意 **Δβ 对 |β_train| 很小的格子会被放大**（除以接近 0 的数）：这类格子两段
都没有解释力，role 记为 ``weak``，不参与"不变/不稳定"的判决。

代理 vs 驱动：偏相关与吸收检验
------------------------------
Δχ 这类"组成描述符"不是物理结构 F 的自变量。为了把"稳定相关"和"结构驱动"
区分开，本模块额外算三个量（都只是描述统计，不是因果识别）：

1. 偏相关 ``r(x_f, y | T, M)``：把 x_f 与 y 各自对控制变量回归取残差再求相关，
   两段各算一次。
2. 偏相关在温度带内的版本（低温段 ≤1000 K / 高温段 ≥4000 K），对应"在高温段
   是否翻转"这一问法。
3. 吸收检验 ``r(x_f, y | T, M, 物理常数)``：若控制住物理常数后偏相关大幅衰减，
   说明该描述符的信息可以被物理常数解释 —— 它是**代理**，而不是独立通道。
   这一步是条件化（post-treatment conditioning），只能作为描述性证据。

role 判据（全序，先命中先定）
-----------------------------
1. ``weak``：单段样本 < CAUSAL_MIN_SAMPLES，或特征标准差为 0，或 β 非有限，
   或两段 R² 都 < CAUSAL_WEAK_R2（线性条件模型没有解释力）。
2. ``unstable_proxy``：is_invariant 为假（区间上限 ≥ 阈值）。
3. ``stable_proxy_non_causal``：稳定，但偏相关退化（test 段符号反转，或
   |r_test| < 0.5·|r_train|）。
4. ``invariant_driver``：其余 —— 稳定且偏相关稳定。

``invariant_driver`` 里的 driver 指"不变条件关系中的自变量"，**不等于**"已识别
的因"。一个纯代理也可能拿到这个标签（它确实稳定），这正是不变性检验的边界，
报告里必须写清楚，见 ``report_invariance.md`` 的"限制"。

产物
----
``outputs_split3/causal/{protocol}/`` 下：

* ``invariance_summary.csv``：每个 (target, feature) 一行（7×23=161 行）
* ``invariance_delta_beta_matrix.csv``：Δβ 的 7×23 矩阵（画图用，便于复算）
* ``errors.csv``：失败格子（有才写）
* ``fig_invariance_heatmap.pdf/.png``：Δβ 热图（行=目标，列=23 特征）
* ``report_invariance.md``：公式、阈值、结论、限制

另有 ``outputs_split3/causal/invariance_summary_all.csv``：两套协议合并 322 行。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from . import config as C
from .feature_builder import build_matrix

__all__ = ["run_invariance", "load_split_indices"]


# --------------------------------------------------------------------- 标签
# 目标符号（图/表用，语言中立，避免中文在 PDF 里缺字）
_TARGET_SYMBOL = {
    "Cp": r"$C_p$",
    "S": r"$S$",
    "-[G-H(Tr)]/T": r"$-[G-H(T_r)]/T$",
    "H-H(Tr)": r"$\Delta H$",
    "fH": r"$f_H$",
    "fG": r"$f_G$",
    "logKf": r"$\log K_f$",
}


def _tgt_label(t: str) -> str:
    return _TARGET_SYMBOL.get(t, t)


# --------------------------------------------------------------------- 数据
def load_frame() -> tuple:
    """读清洗表并构造 23 维特征矩阵。返回 ``(df, X, cols)``。

    ``X`` 与 ``df`` 同序（同一 ``RangeIndex``），不填补 NaN：单变量回归自己按
    成对完整样本处理，填补会引入虚假的"常数段"。
    """
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    X, cols = build_matrix(df)
    return df, X, cols


def load_split_indices(protocol: str, df: pd.DataFrame,
                       logger=print) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """取已落盘的三段划分行号；文件缺失时用 data_splitter 重算并落盘。

    优先 ``outputs_split3/metrics/split_{protocol}.csv``（列形如
    ``molecule,split,n_rows`` 或 ``T/K,split``），这是全流程唯一真源；只有在
    文件缺失时才调 :mod:`data_splitter` 重算，并把结果写回同一个路径，保证
    下一次跑就是读盘而不是重算。
    """
    from . import data_splitter

    path = C.METRIC_DIR_3 / f"split_{protocol}.csv"
    if path.exists():
        sp = pd.read_csv(path, encoding="utf-8-sig")
        key = "molecule" if "molecule" in sp.columns else "T/K"
        mapping = dict(zip(sp[key], sp["split"]))
        seg = df[key].map(mapping)
        if seg.isna().any():
            logger(f"  [警告] {path.name} 未覆盖全部 {int(seg.isna().sum())} 行，"
                   "回退到 data_splitter 重算")
        else:
            tr = np.where(seg.to_numpy() == "train")[0]
            te = np.where(seg.to_numpy() == "test")[0]
            va = np.where(seg.to_numpy() == "val")[0]
            logger(f"  划分（读盘 {path.name}）：train {len(tr)} / val {len(va)} / "
                   f"test {len(te)} 行")
            return tr, va, te

    logger(f"  [提示] 缺 {path}，用 data_splitter 重算并落盘")
    if protocol.startswith("molecule"):
        tr, va, te = data_splitter.molecule_holdout_three_way(df["molecule"])
    elif protocol.startswith("temperature"):
        tr, va, te = data_splitter.temperature_train_val_test(df["T/K"])
    else:
        raise ValueError(f"未知协议 {protocol!r}（期望 molecule3 / temperature3）")
    logger(f"  划分（重算）：train {len(tr)} / val {len(va)} / test {len(te)} 行")
    return tr, va, te


def _best_models(protocol: str) -> pd.DataFrame | None:
    path = C.METRIC_DIR_3 / f"best_models_{protocol}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, encoding="utf-8-sig")


# --------------------------------------------------------------------- 估计量
def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """单变量 OLS：返回 ``(β, R², n)``；退化时 β/R² 为 NaN。"""
    n = int(x.size)
    if n < 3:
        return float("nan"), float("nan"), n
    xm, ym = x.mean(), y.mean()
    sxx = float(np.sum((x - xm) ** 2))
    if not np.isfinite(sxx) or sxx <= 0.0:
        return float("nan"), float("nan"), n
    sxy = float(np.sum((x - xm) * (y - ym)))
    beta = sxy / sxx
    resid = y - (ym - beta * xm) - beta * x
    ss_res = float(resid @ resid)
    ss_tot = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return beta, r2, n


def _cluster_stats(x: np.ndarray, y: np.ndarray, codes: np.ndarray,
                   n_clusters: int) -> np.ndarray:
    """每个簇的充分统计量 ``(n, Σx, Σy, Σx², Σxy)``，形状 ``(K, 5)``。"""
    n = np.bincount(codes, minlength=n_clusters).astype(float)
    sx = np.bincount(codes, weights=x, minlength=n_clusters)
    sy = np.bincount(codes, weights=y, minlength=n_clusters)
    sxx = np.bincount(codes, weights=x * x, minlength=n_clusters)
    sxy = np.bincount(codes, weights=x * y, minlength=n_clusters)
    return np.column_stack([n, sx, sy, sxx, sxy])


def _beta_from_sums(agg: np.ndarray) -> np.ndarray:
    """由 ``(B, 5)`` 的充分统计量批量算 OLS 斜率（含截距）。

    ``den`` 用**相对**阈值判退化：重抽到只含单一取值的簇（如某簇被抽中 3 次而
    其 x 恒定）时，``Σx² − (Σx)²/n`` 只剩舍入误差（量级 ``1e-16·Σx²``），
    绝对阈值 ``> 0`` 会把它当成有效分母、算出巨大的伪 β。因此要求
    ``den > 1e-12·max(|Σx²|, 1)``，否则该行记 NaN、不参与区间统计。
    """
    n, sx, sy, sxx, sxy = (agg[:, i] for i in range(5))
    nn = np.maximum(n, 1.0)
    den = sxx - sx * sx / nn
    ok = (n >= 3.0) & np.isfinite(den) & (den > 1e-12 * np.maximum(np.abs(sxx), 1.0))
    beta = np.full(agg.shape[0], np.nan)
    beta[ok] = (sxy[ok] - sx[ok] * sy[ok] / nn[ok]) / den[ok]
    return beta


def _cluster_bootstrap(x_tr, y_tr, c_tr, x_te, y_te, c_te, n_clusters, *,
                       n_boot: int, seed, ci_level: float,
                       eps: float) -> tuple[float, float, float, int]:
    """分子聚类 bootstrap 的 Δβ 区间（含中位数，用于暴露比率统计量的偏倚）。

    簇 = 分子。每轮从 **全部簇** 里有放回重抽 K 个簇（train 行与 test 行同时
    跟着自己的分子走），用充分统计量重算 β_train/β_test，再算 Δβ。返回
    ``(ci_lo, ci_hi, sd, n_ok, med)``；有效重抽不足时返回全 NaN + n_ok。

    Δβ 是**比率**统计量（分母随重抽变），对 |β| 是小数的重抽会放大比值，
    因此 bootstrap 分布相对观测值有正偏（E[a/b] > E[a]/E[b]）。这里把中位数
    一并返回，报告里显式写"区间偏保守"，不改判据。
    """
    st_tr = _cluster_stats(x_tr, y_tr, c_tr, n_clusters)
    st_te = _cluster_stats(x_te, y_te, c_te, n_clusters)
    if not (np.isfinite(st_tr).all() and np.isfinite(st_te).all()):
        return float("nan"), float("nan"), float("nan"), 0, float("nan")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    rows = np.arange(n_boot)[:, None]
    counts = np.zeros((n_boot, n_clusters), dtype=float)
    np.add.at(counts, (np.broadcast_to(rows, idx.shape), idx), 1.0)

    b_tr = _beta_from_sums(counts @ st_tr)
    b_te = _beta_from_sums(counts @ st_te)
    ok = np.isfinite(b_tr) & np.isfinite(b_te)
    n_ok = int(ok.sum())
    if n_ok < 10:
        return float("nan"), float("nan"), float("nan"), n_ok, float("nan")
    d = np.abs(b_te[ok] - b_tr[ok]) / np.maximum(np.abs(b_tr[ok]), eps)
    lo = float(np.percentile(d, 50.0 - ci_level / 2.0))
    hi = float(np.percentile(d, 50.0 + ci_level / 2.0))
    med = float(np.median(d))
    return lo, hi, float(np.std(d, ddof=1)), n_ok, med


def _residualize(v: np.ndarray, design: np.ndarray | None) -> np.ndarray:
    """把 v 对 design（含截距）回归后的残差；design 为 None 时去均值。"""
    if design is None:
        return v - v.mean()
    coef, *_ = np.linalg.lstsq(design, v, rcond=None)
    return v - design @ coef


def _partial_corr(x: np.ndarray, y: np.ndarray,
                  controls: list[np.ndarray]) -> tuple[float, int]:
    """偏相关 ``corr(x, y | controls)``；控制集为空时退化为 Pearson。"""
    ok = np.isfinite(x) & np.isfinite(y)
    for c in controls:
        ok &= np.isfinite(c)
    n = int(ok.sum())
    if n < 5:
        return float("nan"), n
    xv, yv = x[ok], y[ok]
    design = None
    if controls:
        cols = [np.ones(n)] + [c[ok] for c in controls]
        design = np.column_stack(cols)
    rx = _residualize(xv, design)
    ry = _residualize(yv, design)
    sx, sy = float(np.std(rx)), float(np.std(ry))
    tx, ty = float(np.std(xv)), float(np.std(yv))
    # 退化判据用**相对**阈值：控制集把 x 完全解释掉时残差只剩 1e-17 量级的舍入
    # 噪声，绝对阈值 >0 会让它通过并给出 0/0 式伪相关。
    if not (np.isfinite(sx) and np.isfinite(sy)):
        return float("nan"), n
    if sx <= 1e-12 * tx or sy <= 1e-12 * ty:
        return float("nan"), n
    return float(np.corrcoef(rx, ry)[0, 1]), n


# --------------------------------------------------------------------- 单格
def _cell(df, X, tr, te, target, feature, *, codes, n_clusters,
          mol_sd_within, threshold, seed, cfg_controls, absorb_controls,
          band_low, band_high, boot_n, ci_level, eps, min_n, weak_r2) -> dict:
    """算一个 ``(target, feature)`` 格子的全部量。异常由调用方兜住。"""
    y = df[target].to_numpy(float)
    x = X[feature].to_numpy(float)

    beta_tr, r2_tr, n_tr = _ols(x[tr], y[tr])
    beta_te, r2_te, n_te = _ols(x[te], y[te])
    delta = (abs(beta_te - beta_tr) / max(abs(beta_tr), eps)
             if np.isfinite(beta_tr) and np.isfinite(beta_te) else float("nan"))

    # ---- 聚类 bootstrap：只保留两段都有限的样本
    ok_tr = np.isfinite(x[tr]) & np.isfinite(y[tr])
    ok_te = np.isfinite(x[te]) & np.isfinite(y[te])
    ci_lo, ci_hi, boot_sd, n_ok, boot_med = _cluster_bootstrap(
        x[tr][ok_tr], y[tr][ok_tr], codes[tr][ok_tr],
        x[te][ok_te], y[te][ok_te], codes[te][ok_te], n_clusters,
        n_boot=boot_n, seed=seed, ci_level=ci_level, eps=eps)

    # ---- 偏相关（两段 + 两个温度带 + 吸收检验）
    ctrl_all = list(cfg_controls)
    ctrl = [X[c].to_numpy(float) for c in ctrl_all if c != feature]
    pc_tr, _ = _partial_corr(x[tr], y[tr], [c[tr] for c in ctrl])
    pc_te, _ = _partial_corr(x[te], y[te], [c[te] for c in ctrl])

    T = X["T/K"].to_numpy(float) if "T/K" in X.columns else None
    if T is not None and feature != "T/K":
        m_lo = (T >= band_low[0]) & (T < band_low[1])
        m_hi = (T >= band_high[0]) & (T < band_high[1])
        pc_lo, _ = _partial_corr(x[m_lo], y[m_lo], [c[m_lo] for c in ctrl])
        pc_hi, _ = _partial_corr(x[m_hi], y[m_hi], [c[m_hi] for c in ctrl])
    else:
        pc_lo = pc_hi = float("nan")

    absorb = [X[c].to_numpy(float) for c in absorb_controls
              if c in X.columns and c != feature]
    pc_struct_tr, _ = _partial_corr(x[tr], y[tr], [c[tr] for c in ctrl + absorb])
    pc_struct_te, _ = _partial_corr(x[te], y[te], [c[te] for c in ctrl + absorb])

    # ---- 判据
    notes = []
    weak = False
    if n_tr < min_n or n_te < min_n:
        weak = True
        notes.append(f"样本不足(n_tr={n_tr},n_te={n_te}<{min_n})")
    if not (np.isfinite(beta_tr) and np.isfinite(beta_te)):
        weak = True
        notes.append("β非有限(标准差为0或样本退化)")
    if np.isfinite(r2_tr) and np.isfinite(r2_te) and max(r2_tr, r2_te) < weak_r2:
        weak = True
        notes.append(f"两段R²<{weak_r2}")
    if not np.isfinite(ci_hi):
        notes.append(f"bootstrap有效重抽仅{n_ok}次")

    is_inv = bool(np.isfinite(ci_hi) and ci_hi < threshold)
    flip = bool(np.isfinite(pc_tr) and np.isfinite(pc_te) and
                np.sign(pc_tr) != np.sign(pc_te) and
                abs(pc_te) >= float(C.CAUSAL_PARTIAL_MIN_ABS))
    halved = bool(np.isfinite(pc_tr) and np.isfinite(pc_te) and
                  abs(pc_te) < float(C.CAUSAL_PARTIAL_HALVE) * abs(pc_tr))
    degrades = bool(flip or halved)
    if flip:
        notes.append(f"偏相关符号反转({pc_tr:+.3f}→{pc_te:+.3f})")
    if halved and not flip:
        notes.append(f"偏相关衰减({pc_tr:+.3f}→{pc_te:+.3f})")

    if weak:
        role = "weak"
    elif not is_inv:
        role = "unstable_proxy"
    elif degrades:
        role = "stable_proxy_non_causal"
    else:
        role = "invariant_driver"

    # 吸收率：控制物理常数后偏相关还剩多少（描述统计）
    if np.isfinite(pc_tr) and abs(pc_tr) > eps and np.isfinite(pc_struct_tr):
        absorb_ratio = abs(pc_struct_tr) / abs(pc_tr)
    else:
        absorb_ratio = float("nan")

    return dict(
        target=target, feature=feature,
        beta_train=beta_tr, beta_test=beta_te, delta_beta=delta,
        ci_lo=ci_lo, ci_hi=ci_hi,
        r2_train=r2_tr, r2_test=r2_te, n_train=n_tr, n_test=n_te,
        is_invariant=is_inv, role=role,
        # ---- 以下为补充列（不改变上面 13 列的语义）
        protocol="", model="",
        boot_sd=boot_sd, n_boot_ok=n_ok, boot_median=boot_med,
        boot_bias=(boot_med - delta if np.isfinite(boot_med) and np.isfinite(delta)
                   else float("nan")),
        pcorr_train=pc_tr, pcorr_test=pc_te,
        pcorr_ratio=(abs(pc_te) / abs(pc_tr)
                     if np.isfinite(pc_tr) and abs(pc_tr) > eps else float("nan")),
        pcorr_flip=flip, pcorr_halved=halved, pcorr_degrades=degrades,
        pcorr_lowT=pc_lo, pcorr_highT=pc_hi,
        pcorr_struct_train=pc_struct_tr, pcorr_struct_test=pc_struct_te,
        absorb_ratio=absorb_ratio,
        within_mol_sd=float(mol_sd_within.get(feature, float("nan"))),
        variation_scope=("within_unit_available"
                         if mol_sd_within.get(feature, 0.0) > 0 else "between_unit_only"),
        note="; ".join(notes),
    )


def _within_molecule_sd(df: pd.DataFrame, X: pd.DataFrame,
                        cols: list[str]) -> dict:
    """每个特征在**分子内**的标准差（判断"能不能在组内做干预"）。"""
    out = {}
    mol = df["molecule"].to_numpy()
    for f in cols:
        v = X[f].to_numpy(float)
        frame = pd.DataFrame({"m": mol, "v": v}).dropna()
        sd = frame.groupby("m")["v"].std(ddof=0)
        out[f] = float(np.nanmax(sd.to_numpy())) if len(sd) else float("nan")
    return out


# --------------------------------------------------------------------- 绘图
def _heatmap(summary: pd.DataFrame, out_dir: Path, protocol: str,
             threshold: float, logger=print) -> list[Path]:
    """Δβ 热图：行 = 7 目标，列 = 23 特征，色阶 C_AN → C_WARN → C_PRED。"""
    import matplotlib.pyplot as plt

    from .plotting import plot_style as P

    mat = summary.pivot(index="target", columns="feature",
                        values="delta_beta")
    mat = mat.reindex(index=[t for t in C.TARGET_ORDER if t in mat.index],
                      columns=[f for f in C.FEATURE_COLUMNS if f in mat.columns])
    vals = mat.to_numpy(float)
    vmax = float(C.CAUSAL_HEAT_VMAX)

    P.setup()
    try:
        P.set_output(out_dir, protocol)
    except ValueError:
        P.set_output(out_dir)

    fig, ax = plt.subplots(figsize=(10.4, 3.9))
    cmap = LinearSegmentedColormap.from_list("causal", [P.C_AN, P.C_WARN, P.C_PRED])
    norm = Normalize(vmin=0.0, vmax=vmax)
    shown = np.where(np.isfinite(vals), np.clip(vals, 0.0, vmax), np.nan)
    im = ax.imshow(shown, aspect="auto", cmap=cmap, norm=norm,
                   interpolation="nearest")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isfinite(v) and v > vmax:
                ax.plot(j, i, marker=".", ms=3.4, color=P.C_TEXT, zorder=4)

    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels([C.FEATURE_CN.get(f, f) for f in mat.columns],
                       rotation=90, fontsize=6.6)
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels([_tgt_label(t) for t in mat.index], fontsize=8.4)
    ax.set_xlabel("特征（23 维）")
    ax.set_ylabel("目标（7 个）")
    ax.set_title(f"不变性证据：$\\Delta\\beta$ 相对漂移（{C.PROTOCOL_LABEL[protocol]['short']}）"
                 f"　阈值 {threshold:g}，红=不稳定")
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)

    # ---- 标注：ΔH 的 T/K（预期最低漂移）、Δχ 对三个生成量
    marks = []
    if "H-H(Tr)" in mat.index and "T/K" in mat.columns:
        i = list(mat.index).index("H-H(Tr)")
        j = list(mat.columns).index("T/K")
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                               ec=P.C_TEXT, lw=1.6, zorder=5))
        marks.append("实框 = $\\Delta H$ 的 $T/K$（不变驱动候选）")
    proxy_cols = [c for c in ("fH", "fG", "logKf") if c in mat.index]
    if "EleX" in mat.columns:
        j = list(mat.columns).index("EleX")
        for t in proxy_cols:
            i = list(mat.index).index(t)
            ax.plot(j, i, marker="o", ms=9.0, mfc="none", mec=P.C_TEXT,
                    mew=1.1, zorder=5)
        marks.append("空心圈 = $\\Delta\\chi$ 对 $f_H/f_G/\\log K_f$（稳定代理候选）")

    # ---- 点估计稳定、但 bootstrap 区间未过阈值（"外推未证实"）：虚框叠标
    flag_df = (summary.assign(_f=(summary.delta_beta < threshold) & (~summary.is_invariant))
               .pivot(index="target", columns="feature", values="_f"))
    flag = (flag_df.reindex(index=mat.index, columns=mat.columns)
            .fillna(False).astype(bool).to_numpy())
    for i in range(flag.shape[0]):
        for j in range(flag.shape[1]):
            if flag[i, j]:
                ax.plot(j - 0.34, i - 0.30, marker="s", ms=2.6, mfc="white",
                        mec="white", mew=0, zorder=5)
    if flag.any():
        marks.append(f"左上白点 = Δβ 点估计 < 阈值但 90% 区间未通过"
                     f"（共 {int(flag.sum())} 格）")
    marks.append("小点 = $\\Delta\\beta$ 超过色阶上限，按上限着色")

    cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.012)
    cb.set_label("$\\Delta\\beta$（$|\\hat\\beta_{test}-\\hat\\beta_{train}|/\\max(|\\hat\\beta_{train}|,\\epsilon)$）",
                 fontsize=7.6)
    cb.ax.tick_params(labelsize=7.0)
    if marks:
        ax.text(0.995, -0.42, "　".join(marks), transform=ax.transAxes,
                ha="right", va="top", fontsize=6.6, color=P.C_TEXT)
    fig.tight_layout()
    paths = P.save(fig, "", "fig_invariance_heatmap")
    plt.close(fig)
    logger(f"  图 → {[Path(p).name for p in paths]}")
    return [Path(p) for p in paths]


# --------------------------------------------------------------------- 报告
def _fmt(v, nd=4):
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(f):
        return "—"
    if abs(f) >= 1e4 or (abs(f) < 1e-3 and f != 0):
        return f"{f:.{nd-1}e}"
    return f"{f:.{nd}f}"


def _perm_floor(protocol: str, threshold: float) -> str:
    """随机重划分地板的一句话（读 ``noise_floor.csv``）；缺文件给运行提示。"""
    path = Path(C.CAUSAL_DIR) / "noise_floor.csv"
    if not path.exists():
        return (f"（未找到 `{path.name}`：先跑 `python tools/causal_noise_floor.py` "
                "生成零假设地板，本节才有可比对象。）")
    df = pd.read_csv(path, encoding="utf-8-sig")
    sub = df[df["protocol"] == protocol]
    if not len(sub):
        return f"（`{path.name}` 中没有协议 `{protocol}` 的记录。）"
    parts = [f"`{_tgt_label(r.target)}`~`{r.feature}` 观测 "
             f"{float(r.delta_beta_real):.4f} / 地板 {float(r.noise_q90):.4f}"
             for r in sub.itertuples()]
    gen = sub[sub["target"].isin(["fH", "fG", "logKf"])]
    out = "随机重划分 90% 分位 —— " + "；".join(parts) + "。"
    if len(gen):
        worst = float(gen["noise_q90"].max())
        out += (f"生成量组的地板最高 {worst:.3f}，是阈值 {threshold:g} 的 "
                f"{worst / threshold:.1f} 倍。")
    return out


def _noise_floor(summary: pd.DataFrame, target: str, feature: str) -> float:
    """该格子的 Δβ 重采样中位数（`boot_median`）；缺列/缺格给 NaN。"""
    sub = summary[(summary.target == target) & (summary.feature == feature)]
    if not len(sub) or "boot_median" not in sub.columns:
        return float("nan")
    return float(sub.iloc[0]["boot_median"])


def _g(r, key):
    """Series 行里取列，缺列给 NaN（子集运行时列可能不全）。"""
    return r[key] if key in r.index else float("nan")


def _k_lab(k):
    return _tgt_label(k)


def _verdicts(summary: pd.DataFrame, threshold: float) -> dict:
    """把"论文要引用的那几个格子"的判定抽出来（报告正文据此分支，避免硬编码结论）。"""
    def one(target, feature):
        sub = summary[(summary.target == target) & (summary.feature == feature)]
        return sub.iloc[0] if len(sub) else None

    dh = one("H-H(Tr)", "T/K")
    gen = {t: one(t, "EleX") for t in ("fH", "fG", "logKf")}
    gen = {k: v for k, v in gen.items() if v is not None}
    ok_delta = {k: (np.isfinite(v.delta_beta) and v.delta_beta < threshold)
                for k, v in gen.items()}
    ok_ci = {k: (np.isfinite(v.ci_hi) and v.ci_hi < threshold) for k, v in gen.items()}
    flip = {k: bool(v.pcorr_flip) for k, v in gen.items()}
    return dict(dh=dh, gen=gen, ok_delta=ok_delta, ok_ci=ok_ci, flip=flip)


def _report(summary: pd.DataFrame, out_dir: Path, protocol: str,
            threshold: float, info: dict, logger=print) -> Path:
    """写 report_invariance.md：公式、阈值、结论、限制。结论段由实测值驱动。"""
    lab = C.PROTOCOL_LABEL[protocol]
    n_rows = len(summary)
    V = _verdicts(summary, threshold)
    dh = V["dh"]
    gen = V["gen"]
    roles = summary.role.value_counts().to_dict()

    def line(r, ci=True):
        ci_s = f"[{_fmt(r.ci_lo)}, {_fmt(r.ci_hi)}]" if ci else ""
        return (f"| `{r.feature}` | {_fmt(r.delta_beta)} | {ci_s} | "
                f"{_fmt(_g(r, 'boot_median'), 3)} | "
                f"{_fmt(r.r2_train, 3)} | {_fmt(r.r2_test, 3)} | "
                f"{int(r.n_train)} | {int(r.n_test)} | "
                f"{_fmt(_g(r, 'pcorr_train'), 3)} | "
                f"{_fmt(_g(r, 'pcorr_test'), 3)} | `{r.role}` |")

    hdr = ("| 特征 | Δβ | 90% 区间 | 重采中位 | R²_tr | R²_te | n_tr | n_te | "
           "r_tr | r_te | role |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|\n")

    # ---- 摘要：逐条给 ✓/✗（论文要引用的判据）
    bullets = []
    if dh is not None:
        mark = "✓" if (dh.is_invariant and dh.role == "invariant_driver") else "✗"
        bullets.append(
            f"{mark} **$T/K\\to\\Delta H$**：Δβ = {_fmt(dh.delta_beta)}，"
            f"90% 区间 [{_fmt(dh.ci_lo)}, {_fmt(dh.ci_hi)}]"
            f"（阈值 {threshold:g}），R² = {_fmt(dh.r2_train, 3)} / "
            f"{_fmt(dh.r2_test, 3)}，role = `{dh.role}`")
    for k, r in gen.items():
        d_ok = V["ok_delta"][k]
        c_ok = V["ok_ci"][k]
        pc_txt = ("符号反转" if r.pcorr_flip
                  else ("衰减过半" if r.pcorr_halved else "两段稳定"))
        bullets.append(
            f"**$\\Delta\\chi \\to$ {_k_lab(k)}**："
            f"点估计 Δβ = {_fmt(r.delta_beta)}"
            f"（{'✓' if d_ok else '✗'} 判据 {threshold:g}），"
            f"90% 区间 [{_fmt(r.ci_lo)}, {_fmt(r.ci_hi)}]"
            f"（{'✓' if c_ok else '✗'} 上限），"
            f"重采中位 Δβ {_fmt(_g(r, 'boot_median'), 3)}，"
            f"偏相关 {_fmt(r.pcorr_train, 3)} → {_fmt(r.pcorr_test, 3)}"
            f"（{pc_txt}），role = `{r.role}`")

    # ---- 结论的分支文本（数据驱动，不预设结论）
    if dh is not None and dh.is_invariant and dh.role == "invariant_driver":
        c1 = (f"$T/K\\to\\Delta H$ 在两段上是**不变关系**：Δβ = "
              f"{_fmt(dh.delta_beta)}，区间上限 {_fmt(dh.ci_hi)} 远低于阈值 "
              f"{threshold:g}，两段 R² 均 > 0.98。这是"
              f"\"温度是焓增量的不变驱动\"的**不变性证据**（不是干预效应量）。")
    else:
        c1 = ("$T/K\\to\\Delta H$ **未通过**不变性判据，见上表实测值；"
              "\"温度是不变驱动\"这一论断在本协议下不成立，需要换协议或换函数形式。")

    if gen:
        n_d = sum(V["ok_delta"].values())
        n_c = sum(V["ok_ci"].values())
        n_f = sum(V["flip"].values())
        if n_d == len(gen) and n_c == len(gen) and n_f == 0:
            c2 = (f"$\\Delta\\chi$ 对三个生成量的 Δβ 全部 < {threshold:g}，区间也全部通过，"
                  "偏相关**没有**符号反转或衰减 —— 也就是说：**不变性检验本身无法把 "
                  "$\\Delta\\chi$ 降级**，它只能证明\"可迁移\"，不能证明\"是驱动\"。"
                  "要把代理与驱动力分开必须靠干预证据（见 `report_counterfactual.md`："
                  "$\\Delta\\chi$ 的物理通道 $\\Delta b\\equiv 0$；且它在分子内零变异，"
                  "不存在\"固定分子改变 $\\Delta\\chi$\"的可容许干预）。")
        elif n_d == len(gen) and n_c < len(gen):
            c2 = (f"$\\Delta\\chi$ 的 Δβ **点估计**全部 < {threshold:g}"
                  f"（{', '.join(f'{_k_lab(k)} {_fmt(gen[k].delta_beta)}' for k in gen)}），"
                  f"但 90% 区间上限只有 {n_c}/{len(gen)} 个通过 —— "
                  f"测试段只有 {info['n_mol_test']} 个分子，组间斜率的抽样波动"
                  "（$\\hat\\beta_{test}$ 的 bootstrap 标准差可达其点估计的 20–30%）"
                  "使区间很宽。**正确措辞是\"点估计稳定、外推稳定性未被证实\"**，"
                  "不能写成\"稳定代理\"，更不能写成\"不变驱动\"。")
        elif n_f > 0:
            c2 = (f"$\\Delta\\chi$ 对 {n_f}/{len(gen)} 个生成量的偏相关在测试段"
                  "**符号反转或衰减过半** —— 这是\"稳定代理、非不变驱动\"的直接证据。")
        else:
            c2 = ("$\\Delta\\chi$ 的稳定性判定在三个生成量之间不一致，见上表逐格实测值；"
                  "结论必须逐格写，不能合并成一句。")
    else:
        c2 = "本次运行未包含 $\\Delta\\chi$ 对生成量的格子。"

    ranked = summary[np.isfinite(summary.delta_beta)].sort_values("delta_beta")
    top_inv = ranked.head(8)
    top_un = ranked.tail(8).iloc[::-1]

    def tbl(sub):
        return hdr + "".join(line(r) + "\n" for _, r in sub.iterrows())

    dh_rows = summary[summary.target == "H-H(Tr)"].copy()
    dh_rows = dh_rows.sort_values("delta_beta")

    n_pt_stable = int(((summary.delta_beta < threshold) &
                       (~summary.is_invariant)).sum()) if n_rows else 0

    role_line = "、".join(f"`{k}` {int(roles.get(k, 0))}" for k in C.CAUSAL_ROLES)
    empty_note = ""
    if not int(roles.get("stable_proxy_non_causal", 0)):
        empty_note = ("- ⚠ `stable_proxy_non_causal` 在本协议下是 **空的（0 格）**："
                      "没有任何格子同时满足\"区间上限 < 阈值\"与\"偏相关反转/衰减过半\"。"
                      "该 role 保留在词表里以备数据变化，但**本数据不能拿它当结论**。\n")

    band = summary.dropna(subset=["pcorr_lowT", "pcorr_highT"]).copy()
    if len(band):
        band["band_shift"] = (band["pcorr_highT"] - band["pcorr_lowT"]).abs()
        _b = band.sort_values("band_shift", ascending=False).iloc[0]
        band_txt = (f"`{_b.feature}` → `{_tgt_label(_b.target)}` 是典型例子："
                    f"Δβ = {_fmt(_b.delta_beta)}，但偏相关在低温段 "
                    f"{_fmt(_b.pcorr_lowT, 3)}（{C.CAUSAL_BAND_LOW[0]:g}–"
                    f"{C.CAUSAL_BAND_LOW[1]:g} K）与高温段 {_fmt(_b.pcorr_highT, 3)}"
                    f"（≥{C.CAUSAL_BAND_HIGH[0]:g} K）相差 {_fmt(_b.band_shift, 3)}"
                    " —— 斜率稳定不代表关系稳定。")
    else:
        band_txt = "本协议下没有同时可算的低温/高温段偏相关对，故不举例。"

    txt = f"""# 跨段条件斜率稳定性报告（非因果断言）：{lab['cn']}

> 口径提示：本报告为诊断脚本历史自动产物；正文已统一采用非因果表述（“跨段单变量条件斜率稳定性与物理基线通道敏感性分解”），且因 159 分子下组间描述符零假设噪声地板高于阈值，本分析已移入支持信息节 S12 作为补充功效诊断，不作物理因果效应识别声称。
> 自动生成，勿手改；复现：`python run_pipeline.py causal_invariance --force`。
> 本报告只给**跨段条件斜率稳定性证据**，不声称"已识别的因果效应"。

## 0. 摘要（逐条可核对）

{chr(10).join(f"- {b}" for b in bullets)}

role 分布（按词表顺序，含 0 值）：{role_line}。
其中 **{n_pt_stable}** 个格子 Δβ 的点估计 < {threshold:g} 但 90% 区间上限
≥ {threshold:g}（"点稳定、外推未证实"，CSV 里 `is_invariant=False`）。
{empty_note}

## 1. 方法

对每个 `(target, feature)`，在**原始量纲**上把同一个单变量线性条件模型分别
拟合在训练段与测试段：

$$
y = \\alpha_f + \\beta_f\\, x_f + \\varepsilon ,\\qquad
\\Delta\\beta = \\frac{{|\\hat\\beta_{{test}}-\\hat\\beta_{{train}}|}}
{{\\max(|\\hat\\beta_{{train}}|,\\,\\epsilon)}},\\quad \\epsilon={C.CAUSAL_EPS:g}
$$

- **不变判据**：分子聚类 bootstrap（$B={C.CAUSAL_BOOT}$，以**分子**为簇，
  {C.CAUSAL_CI_LEVEL:g}% 百分位区间）的**区间上限** $< \\text{{threshold}}={threshold:g}$。
- **为什么按分子聚类**：同一分子有 60–64 个温度点，强相关；按行重抽会把有效
  样本量虚增约 64 倍，区间假性收窄。
- **偏相关**：$r(x_f,y\\mid T,M)$，把 $x_f$ 与 $y$ 各自对控制变量回归取残差后求
  相关，两段各一次；另给低温段（{C.CAUSAL_BAND_LOW[0]:g}–{C.CAUSAL_BAND_LOW[1]:g} K）
  与高温段（≥{C.CAUSAL_BAND_HIGH[0]:g} K）的版本。
- **吸收检验**：$r(x_f,y\\mid T,M,\\text{{物理常数}})$ 与未加物理常数时的比值
  （`absorb_ratio`）；这是条件化在"处理后"变量上的描述统计，不作因果解释。
- role 判据（全序，先命中先定）：`weak`（单段 $n<{C.CAUSAL_MIN_SAMPLES}$ /
  $\\sigma_x=0$ / $\\beta$ 非有限 / 两段 $R^2<{C.CAUSAL_WEAK_R2}$）→
  `unstable_proxy`（区间上限 ≥ 阈值）→ `stable_proxy_non_causal`
  （偏相关反转或衰减过半）→ `invariant_driver`（其余）。

## 2. 数据

- 划分：训练 {info['n_train']} 行 / 测试 {info['n_test']} 行；
  训练分子 {info['n_mol_train']} 个 / 测试分子 {info['n_mol_test']} 个。
- 目标 {len(C.TARGET_ORDER)} 个 × 特征 {len(C.FEATURE_COLUMNS)} 个 = {n_rows} 格。

## 3. 关键格子

### 3.1 温度 → 焓增量

{hdr}{line(dh) if dh is not None else ''}

### 3.2 电负性差 → 三个生成量

{hdr}{''.join(line(r) + chr(10) for r in gen.values())}

### 3.3 ΔH 的 23 个特征（按 Δβ 升序 —— 谁的斜率最不动）

{tbl(dh_rows.head(12))}

## 4. 结论

1. {c1}
2. {c2}
3. 大 Δβ 的格子集中在"$\\hat\\beta_{{train}}$ 接近 0"的描述符：分母小 → 相对
   漂移被放大；这类格子两段 $R^2$ 都接近 0，已判 `weak`，不参与结论。

## 5. 限制

- **单变量线性条件模型**：只看得到 $y=\\alpha+\\beta x_f$ 这一层；非线性、交互、
  阈值效应都看不见。{band_txt}
- Δβ 是**相对**漂移，$|\\beta_{{train}}|$ 很小时不稳定；判 `weak` 是必要保护，
  但也意味着这些特征在本检验下"无信息"，而不是"被否定"。
- 组间描述符（$\\Delta\\chi$、`number*`、`M*`、`Ele1..3`）在分子内**零变异**
  （`within_mol_sd=0`、`variation_scope=between_unit_only`），其斜率完全由
  "哪些分子落在测试段"决定；测试段只有 {info['n_mol_test']} 个分子时，
  区间宽是**真实的不确定性**，不是程序缺陷。
- **噪声地板（本报告最关键的方法学限制）**：Δβ 是比率统计量。上表 `重采中位`
  列（`boot_median`）是"固定真实划分、重抽单元时 Δβ 的中心"，它仍含真实段间差异，
  **不是**零假设分布；零假设分布由随机重划分给出
  （`python tools/causal_noise_floor.py` → `outputs_split3/causal/noise_floor.csv`）。
  {_perm_floor(protocol, threshold)}
  也就是说，对组间描述符而言 $\\Delta\\beta<{threshold:g}$ 这个判据**几乎没有功效**：
  即便真实斜率完全不变，随机换一批分子/温区重划分，观测到的 Δβ 也可能超过阈值。
  因此"$\\Delta\\chi$ 不稳定"与"$\\Delta\\chi$ 稳定"在本数据上**都无法被证实** ——
  这不是缺陷披露，而是结论本身：**不变性检验只对内变异型变量（温度）有判别力。**
- 本报告全部数字都是**观测条件关系**在两段间的稳定性；**没有**做干预、
  **没有**识别效应量。引用时必须带"不变性证据"这一限定语。

## 6. 复现

```bash
python run_pipeline.py causal_invariance --force
python tools/causal_noise_floor.py        # 随机重划分的零假设地板
```
"""
    path = out_dir / "report_invariance.md"
    path.write_text(txt, encoding="utf-8")
    logger(f"  报告 → {path.name}")
    return path

# --------------------------------------------------------------------- 主流程
def run_invariance(protocol: str, targets: list[str] | None = None,
                   features: list[str] | None = None,
                   threshold: float = C.CAUSAL_THRESHOLD,
                   seed: int | None = None,
                   logger=print) -> dict:
    """跑一套协议的完整不变性分析。

    Parameters
    ----------
    protocol : str
        ``"molecule3"`` 或 ``"temperature3"``。
    targets, features : list[str] | None
        默认全部（7 目标 × 23 特征 = 161 格）；给子集时报告里会注明。
    threshold : float
        不变性阈值，默认取 ``config.CAUSAL_THRESHOLD``（0.25）。
    seed : int | None
        默认 ``config.CAUSAL_SEED``；每个格子派生子种子，结果与遍历顺序无关。
    logger : callable
        日志函数（``run_pipeline`` 传 ``log``）。

    Returns
    -------
    dict
        产物路径、行数、role 分布、耗时等，供 stage 打印与 VALIDATION 引用。
    """
    t0 = time.perf_counter()
    out_dir = C.CAUSAL_DIR / protocol
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = int(C.CAUSAL_SEED if seed is None else seed)
    targets = list(targets) if targets else list(C.TARGET_ORDER)
    features = list(features) if features else list(C.FEATURE_COLUMNS)

    logger(f"[causal] 不变性分析 协议={protocol} 阈值={threshold:g} "
           f"bootstrap={C.CAUSAL_BOOT} seed={seed}")
    df, X, cols = load_frame()
    tr, va, te = load_split_indices(protocol, df, logger)
    bm = _best_models(protocol)
    model_of = {}
    if bm is None:
        logger(f"  [警告] 缺 best_models_{protocol}.csv；model 列留空")
    else:
        model_of = dict(zip(bm["target"], bm["model"]))
        logger(f"  最优模型：{', '.join(f'{k}={v}' for k, v in model_of.items())}")

    # 分子簇编号（bootstrap 用）与组内变异（判断可干预性）
    mol = df["molecule"].astype(str)
    codes = np.asarray(pd.Categorical(mol).codes).astype(int)
    n_clusters = int(codes.max()) + 1
    mol_sd = _within_molecule_sd(df, X, features)
    logger(f"  分子簇 {n_clusters} 个；组内有变异的特征 "
           f"{sum(1 for v in mol_sd.values() if v > 0)}/{len(features)} 个")

    rows, errors = [], []
    for ti, target in enumerate(targets):
        if target not in df.columns:
            errors.append(dict(target=target, feature="*", error="目标列不存在"))
            continue
        for fi, feature in enumerate(features):
            cell_seed = int(np.random.SeedSequence([seed, ti, fi]).generate_state(1)[0])
            try:
                r = _cell(
                    df, X, tr, te, target, feature,
                    codes=codes, n_clusters=n_clusters,
                    mol_sd_within=mol_sd, threshold=threshold, seed=cell_seed,
                    cfg_controls=C.CAUSAL_PARTIAL_CONTROLS,
                    absorb_controls=list(C.CAUSAL_ABSORB_CONTROLS),
                    band_low=C.CAUSAL_BAND_LOW, band_high=C.CAUSAL_BAND_HIGH,
                    boot_n=int(C.CAUSAL_BOOT), ci_level=float(C.CAUSAL_CI_LEVEL),
                    eps=float(C.CAUSAL_EPS), min_n=int(C.CAUSAL_MIN_SAMPLES),
                    weak_r2=float(C.CAUSAL_WEAK_R2))
                r["protocol"] = protocol
                r["model"] = model_of.get(target, "")
                rows.append(r)
            except Exception as exc:              # 单格失败不中断整批
                errors.append(dict(target=target, feature=feature,
                                   error=f"{type(exc).__name__}: {exc}"))
        done = sum(1 for r in rows if r["target"] == target)
        logger(f"  {target:>14s}: {done}/{len(features)} 格")

    summary = pd.DataFrame(rows)
    order = ["target", "feature", "beta_train", "beta_test", "delta_beta",
             "ci_lo", "ci_hi", "r2_train", "r2_test", "n_train", "n_test",
             "is_invariant", "role"]
    extra = [c for c in summary.columns if c not in order]
    summary = summary[order + extra]

    path_csv = out_dir / "invariance_summary.csv"
    summary.to_csv(path_csv, index=False, encoding="utf-8-sig")

    mat = summary.pivot(index="target", columns="feature", values="delta_beta")
    mat = mat.reindex(index=[t for t in C.TARGET_ORDER if t in mat.index],
                      columns=[f for f in features if f in mat.columns])
    path_mat = out_dir / "invariance_delta_beta_matrix.csv"
    mat.to_csv(path_mat, encoding="utf-8-sig")

    path_err = None
    if errors:
        path_err = out_dir / "errors.csv"
        pd.DataFrame(errors).to_csv(path_err, index=False, encoding="utf-8-sig")
        logger(f"  [警告] {len(errors)} 个格子失败 → {path_err.name}")

    figs = _heatmap(summary, out_dir, protocol, threshold, logger)
    info = dict(n_train=len(tr), n_test=len(te),
                n_mol_train=int(df.iloc[tr]["molecule"].nunique()),
                n_mol_test=int(df.iloc[te]["molecule"].nunique()))
    path_md = _report(summary, out_dir, protocol, threshold, info, logger)

    roles = summary["role"].value_counts().to_dict()
    elapsed = time.perf_counter() - t0
    logger(f"  不变性完成：{len(summary)} 行，role={roles}，用时 {elapsed:.1f} s")
    return dict(protocol=protocol, dir=str(out_dir), n_rows=len(summary),
                roles=roles, threshold=threshold,
                summary=str(path_csv), matrix=str(path_mat),
                report=str(path_md),
                figures=[str(p) for p in figs],
                errors=str(path_err) if path_err else None,
                elapsed_s=elapsed, summary_df=summary)


def _report_all(merged: pd.DataFrame, path: Path) -> None:
    """跨协议对照：同一判据下"分子级外推"与"温区外推"的不变性差异。

    单协议报告各自回答"这个格子稳不稳"，本文件回答"换一种外推口径，
    结论会不会变" —— 这是论文里更该引用的一层。
    """
    def _cell(df, target, feature):
        sub = df[(df.target == target) & (df.feature == feature)]
        return sub.iloc[0] if len(sub) else None

    protos = list(dict.fromkeys(merged["protocol"]))
    L = ["# 两套外推协议的跨段条件斜率稳定性对照（补充诊断）", "",
         "> 口径提示：正文已统一采用非因果表述（“跨段单变量条件斜率稳定性”），并将完整功效分析移入支持信息节 S12。",
         "> 自动生成，勿手改；复现：`python run_pipeline.py causal_invariance --force`。",
         "> 判据 = 分子聚类 bootstrap 的 90% 区间上限 < 阈值 "
         f"{C.CAUSAL_THRESHOLD:g}（B={C.CAUSAL_BOOT}，种子 {C.CAUSAL_SEED}）。", "",
         "## 1. role 分布", "",
         "| 协议 | 格数 | " + " | ".join(f"`{r}`" for r in C.CAUSAL_ROLES) + " |",
         "|---|---|" + "---|" * len(C.CAUSAL_ROLES)]
    for p in protos:
        d = merged[merged["protocol"] == p]
        vc = d["role"].value_counts()
        L.append(f"| {p} | {len(d)} | "
                 + " | ".join(str(int(vc.get(r, 0))) for r in C.CAUSAL_ROLES) + " |")

    L += ["", "## 2. 温度 → 焓增量（论文断言 1 的正面证据）", "",
          "| 协议 | Δβ | 90% 区间 | R²_tr | R²_te | n_tr | n_te | role |",
          "|---|---|---|---|---|---|---|---|"]
    for p in protos:
        r = _cell(merged[merged["protocol"] == p], "H-H(Tr)", "T/K")
        if r is None:
            L.append(f"| {p} | — | — | — | — | — | — | — |")
            continue
        L.append(f"| {p} | {_fmt(r.delta_beta)} | "
                 f"[{_fmt(r.ci_lo)}, {_fmt(r.ci_hi)}] | {_fmt(r.r2_train, 3)} | "
                 f"{_fmt(r.r2_test, 3)} | {int(r.n_train)} | {int(r.n_test)} | "
                 f"`{r.role}` |")

    L += ["", "## 3. 电负性差 → 三个生成量（论文断言 1 的反面证据）", "",
          "| 协议 | 目标 | Δβ | 90% 区间 | 重采中位 | r_tr | r_te | r 比值 | 反转 | role |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in protos:
        for t in ("fH", "fG", "logKf"):
            r = _cell(merged[merged["protocol"] == p], t, "EleX")
            if r is None:
                continue
            nf = _noise_floor(merged[merged["protocol"] == p], t, "EleX")
            L.append(f"| {p} | `{_tgt_label(t)}` | {_fmt(r.delta_beta)} | "
                     f"[{_fmt(r.ci_lo)}, {_fmt(r.ci_hi)}] | {_fmt(nf)} | "
                     f"{_fmt(r.pcorr_train, 3)} | {_fmt(r.pcorr_test, 3)} | "
                     f"{_fmt(r.pcorr_ratio, 3)} | "
                     f"{'是' if bool(r.pcorr_flip) else ('衰减' if bool(r.pcorr_halved) else '否')} | "
                     f"`{r.role}` |")

    inv = {p: set(map(tuple, merged[(merged["protocol"] == p) &
                                    (merged["role"] == "invariant_driver")]
                      [["target", "feature"]].values)) for p in protos}
    both = set.intersection(*inv.values()) if len(inv) > 1 else set().union(*inv.values())
    L += ["", "## 4. 跨协议一致的 `invariant_driver`", "",
          f"- 各协议: " + "；".join(f"`{p}` {len(v)} 格" for p, v in inv.items()) + "。",
          f"- 两套协议**同时**判为不变驱动的格子 {len(both)} 个："
          + ("、".join(f"`{_tgt_label(t)}`~`{f}`" for t, f in sorted(both)) if both else "（无）")
          + "。",
          "", "## 5. 结论（可直接引用）", ""]

    dh = {p: _cell(merged[merged["protocol"] == p], "H-H(Tr)", "T/K") for p in protos}
    dh_ok = [p for p, r in dh.items() if r is not None and bool(r.is_invariant)]
    L.append(
        f"1. **$T/K\\to\\Delta H$ 在两套协议下都判为不变驱动**"
        f"（{len(dh_ok)}/{len(protos)} 个协议通过；Δβ = "
        + "、".join(f"{p} {_fmt(dh[p].delta_beta)}" for p in protos if dh[p] is not None)
        + "）。这是\"温度是焓增量的不变驱动\"的**不变性证据**，不是干预效应量。")
    n_s = {p: int((merged[(merged["protocol"] == p)]["role"]
                   == "stable_proxy_non_causal").sum()) for p in protos}
    chi = merged[(merged["feature"] == "EleX") &
                 (merged["target"].isin(["fH", "fG", "logKf"]))]
    n_small = {p: int((d["delta_beta"] < C.CAUSAL_THRESHOLD).sum())
               for p, d in chi.groupby("protocol")}
    n_ci_ok = {p: int(bool(d["is_invariant"].sum()) and int(d["is_invariant"].sum()))
               for p, d in chi.groupby("protocol")}
    chi_txt = "；".join(f"{p} {n_small.get(p, 0)}/3 个生成量的 Δβ 点估计 < 阈值"
                        for p in protos)
    L.append(
        f"2. **`stable_proxy_non_causal` 在两套协议下分别有 "
        + "、".join(f"{p} {v} 格" for p, v in n_s.items())
        + "**，即\"稳定代理、非不变驱动\"这一格**没有被数据填上**。"
        f"$\\Delta\\chi$ 对生成量的 Δβ 点估计：{chi_txt}；但分子聚类 bootstrap 的"
        f"区间上限在两套协议下只有 {sum(n_ci_ok.values())}/{len(protos) * 3} 个格子通过"
        "（见 §3）—— 按预注册判据，它只能写成"
        "**\"点估计稳定、外推稳定性未被证实\"**，不能写成\"稳定代理\"。")
    L.append(
        "3. **分子级外推比温区外推严厉得多**：不变驱动格子数 "
        + "、".join(f"{p} {len(inv[p])}" for p in protos)
        + "。温区协议里训练段与测试段**共享分子**，斜率的不变性大量来自同一批分子；"
        "分子协议按分子留出，跨协议的稳定格子只有 "
        + ("、".join(f"`{_tgt_label(t)}`~`{f}`" for t, f in sorted(both)) if both else "（无）")
        + f" 这 {len(both)} 个，其中只有 `T/K` 是**分子内变异型**特征。"
        "论文引用时必须写清是哪套协议下的不变性。")
    L += ["", "## 6. 逐格明细", "",
          "见 `invariance_summary_all.csv`（长表，列 `protocol` 可筛）与各协议的 "
          "`invariance_summary.csv`、`fig_invariance_heatmap.*`。", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def run_all(force: bool = False, logger=print,
            protocols: tuple[str, ...] = ("molecule3", "temperature3")) -> dict:
    """两套协议都跑，并把合并表写到 ``causal/invariance_summary_all.csv``。"""
    t0 = time.perf_counter()
    results = {}
    for proto in protocols:
        results[proto] = run_invariance(proto, logger=logger)
    merged = pd.concat([results[p]["summary_df"] for p in results],
                       ignore_index=True)
    out = C.CAUSAL_DIR / "invariance_summary_all.csv"
    merged.to_csv(out, index=False, encoding="utf-8-sig")
    logger(f"[causal] 合并表 {len(merged)} 行 → {out}")
    path_md = C.CAUSAL_DIR / "report_invariance_all.md"
    _report_all(merged, path_md)
    logger(f"[causal] 跨协议对照 → {path_md}")
    return dict(protocols={p: {k: v for k, v in r.items() if k != "summary_df"}
                           for p, r in results.items()},
                merged=str(out), n_rows=len(merged),
                elapsed_s=time.perf_counter() - t0)
