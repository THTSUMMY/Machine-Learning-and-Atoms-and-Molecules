# -*- coding: utf-8 -*-
"""
下游一等评估：把「整条 Cp(T) 曲线」而不是「逐点 R²」当作主结果。

为什么要另起一套指标
--------------------
A 论文（Sim Poly / Vivace）Table 2 是全文最硬的方法论结论：仅预训练的
力场**力 MAE 179、应力 1.7 比微调后的 183 / 1.9 还低**，密度 MAE 却是
0.60 vs 0.04（差 15 倍）—— 离线逐点指标完全测不出下游闭环失败。
本工程的下游闭环就是：

    预测一条 Cp(T) → 积分得 H/S → 检查 dH/dT 与 S−H/T 闭合 → 拐点位置

单目标 R² 高，不代表曲线光滑、可导、可积、拐点对。这里把四件事做成
与 R² 并列的一级指标：

    A 曲线重建误差   每分子整条曲线的 RMSE，并分低温/中温/高温段
                     **回原始量纲**单独报（加权损失会牺牲整体 MAE）
    B 热力学一致性   Cp = dH/dT、H = ∫Cp dT、Φ = S − (H−H(Tr))/T
    C 低温拐点       低温陡升段 dCp/dT 峰值位置的 |ΔT|
    D 单调性         dCp/dT 实质下降的行占比

关于「构造性一致」
------------------
路径 C（可微 lnQ 输出层）的 H / Φ 由定义式从 Cp/S 导出，所以 B 类残差
必然 ≈0。这是**设计如此**，不是泛化能力更强，报告里必须标注，不能拿来
和逐点独立回归的残差直接比"谁更准"。真正比泛化看 A/C/D。

输入约定
--------
``pred_long`` 是逐点预测长表，至少含：
    ``model, molecule, T/K, target, y_true, y_pred``
可额外带 ``mode``（四模型对照里的知识注入路线）等分组列。
四个目标名与 ``config.TARGETS`` 一致。缺失某目标时对应检查记 NaN。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (CONSISTENCY_TOL, CURVE_MIN_POINTS, HIGH_T_MIN,
                     INFLECTION_METHOD, LOW_T_MAX, MONOTONIC_TOL, TARGETS,
                     T_REF)

__all__ = ["evaluate_downstream", "curve_errors", "thermo_consistency",
           "inflection_error", "monotonic_violation", "CURVE_TARGETS"]

# 下游评估只关心这四个由同一配分函数派生、彼此有恒等式联系的目标
CURVE_TARGETS = ("Cp", "S", "H-H(Tr)", "-[G-H(Tr)]/T")


# ------------------------------------------------------------------ 单条曲线
def _sorted_curve(sub: pd.DataFrame, target: str):
    """取某个 (分组, 分子, 目标) 的一条按温度排序的曲线。"""
    s = sub[sub["target"] == target].sort_values("T/K")
    if len(s) < CURVE_MIN_POINTS:
        return None
    T = s["T/K"].to_numpy(float)
    yt = s["y_true"].to_numpy(float)
    yp = s["y_pred"].to_numpy(float)
    if not (np.isfinite(T).all() and np.isfinite(yt).all()
            and np.isfinite(yp).all()):
        return None
    return T, yt, yp


def curve_errors(T, y_true, y_pred) -> dict:
    """一条曲线的重建误差，含分段 RMSE（原始量纲，不归一化）。"""
    err = y_pred - y_true
    out = dict(
        n=int(len(err)),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        mae=float(np.mean(np.abs(err))),
        max_abs=float(np.max(np.abs(err))),
        bias=float(np.mean(err)),
    )
    for name, mask in (("low", T <= LOW_T_MAX),
                       ("mid", (T > LOW_T_MAX) & (T < HIGH_T_MIN)),
                       ("high", T >= HIGH_T_MIN)):
        out[f"{name}_rmse"] = (float(np.sqrt(np.mean(err[mask] ** 2)))
                               if mask.any() else np.nan)
        out[f"{name}_n"] = int(mask.sum())
    return out


def thermo_consistency(curves: dict) -> dict:
    """四个目标同时存在时，检查三条恒等式的闭合残差。

    ``curves`` = ``{target: (T, y_true, y_pred)}``。
    H 单位 kJ/mol，Cp/S/Φ 单位 J·mol⁻¹·K⁻¹，换算处乘 1000。

    **必须报数值下限**。用真值自身跑同一套数值微分/积分，也会得到非零残差
    （非均匀温度网格上 ``np.gradient`` 的截断误差 + JANAF 表值两位小数
    舍入）。实测下限 Cp=dH/dT 约 0.6 J·mol⁻¹·K⁻¹、H 积分约 0.02 kJ/mol。
    因此除了模型残差，还返回 ``*_floor``（真值自身残差）与
    ``*_excess = max(0, 模型 − 下限)`` —— 只有 excess 才是模型引入的
    不一致，绝对残差会被误读成"模型违反热力学"。
    """
    keys = ("cp_dHdT_rmse", "h_integral_rmse", "phi_closure_rmse",
            "cp_dHdT_floor", "h_integral_floor", "phi_closure_floor",
            "cp_dHdT_excess", "h_integral_excess", "phi_closure_excess",
            "consistency_available")
    need = set(CURVE_TARGETS)
    if not need.issubset(curves) or any(curves[t] is None for t in CURVE_TARGETS):
        return {k: np.nan for k in keys}

    T = curves["Cp"][0]
    # 四个目标必须落在同一温度网格上才能逐点相减
    for t in ("S", "H-H(Tr)", "-[G-H(Tr)]/T"):
        if not np.array_equal(curves[t][0], T):
            return {k: np.nan for k in keys}

    from scipy.integrate import cumulative_trapezoid

    def _residuals(cp, h, s, phi):
        # ① Cp = dH/dT（非均匀温度网格，np.gradient 必须传 x=T）
        dHdT = np.gradient(h, T)
        # ② H = ∫_{Tr}^{T} Cp dT：累积梯形积分后平移到 H(Tr)=0
        h_int = cumulative_trapezoid(cp, T, initial=0.0)
        h_int = h_int - float(np.interp(T_REF, T, h_int))
        # ③ Φ = S − (H−H(Tr))/T
        phi_calc = s - h / T
        return dict(
            cp_dHdT_rmse=float(np.sqrt(np.mean((cp - dHdT) ** 2))),
            h_integral_rmse=float(np.sqrt(np.mean((h - h_int) ** 2)) / 1000.0),
            phi_closure_rmse=float(np.sqrt(np.mean((phi - phi_calc) ** 2))))

    def _pick(j):
        return (curves["Cp"][j],
                curves["H-H(Tr)"][j] * 1000.0,      # kJ → J
                curves["S"][j],
                curves["-[G-H(Tr)]/T"][j])

    pred = _residuals(*_pick(2))
    floor = _residuals(*_pick(1))                    # 真值自身的数值下限
    out = dict(pred)
    for k in ("cp_dHdT", "h_integral", "phi_closure"):
        out[f"{k}_floor"] = floor[f"{k}_rmse"]
        out[f"{k}_excess"] = max(0.0, pred[f"{k}_rmse"] - floor[f"{k}_rmse"])
    out["consistency_available"] = 1.0
    return out


def inflection_error(T, y_true, y_pred, method: str = INFLECTION_METHOD) -> dict:
    """低温拐点位置误差。

    ``max_slope``：低温段（T ≤ LOW_T_MAX×2.5）内 dCp/dT 最大处的温度；
    若低温段点数不足，退回全段。返回 |ΔT| 与预测/实测拐点温度。
    """
    band = T <= LOW_T_MAX * 2.5
    idx = np.flatnonzero(band)
    if len(idx) < 3:
        idx = np.arange(len(T))
    Tb, yt, yp = T[idx], y_true[idx], y_pred[idx]
    if method == "max_slope":
        pos_t = int(np.argmax(np.gradient(yt, Tb)))
        pos_p = int(np.argmax(np.gradient(yp, Tb)))
    else:                                             # 达到 90% 平台
        def _t_at_90(y):
            lo, hi = float(y.min()), float(y.max())
            thr = lo + 0.9 * (hi - lo)
            hit = np.flatnonzero(y >= thr)
            return int(hit[0]) if len(hit) else int(len(y) - 1)
        pos_t, pos_p = _t_at_90(yt), _t_at_90(yp)
    return dict(inflect_dT=abs(float(Tb[pos_p] - Tb[pos_t])),
                inflect_T_true=float(Tb[pos_t]),
                inflect_T_pred=float(Tb[pos_p]))


def monotonic_violation(T, y_pred, y_true=None) -> dict:
    """dCp/dT 实质下降超过容差的行占比（与 A 论文的 dCp/dT 检查同构）。

    **实测 Cp 曲线本身在高温就有非谐下降**（data_authenticity 报全温区
    152 处实质下降，属真实物理）。所以只报模型的违反率会把真实物理误判
    成模型缺陷。这里同时算真值的违反率，并给出 ``mono_excess_rate`` =
    「模型下降但真值没下降」的比例 —— 那才是模型新引入的非物理行为。
    """
    d = np.diff(y_pred)
    viol = d < -MONOTONIC_TOL
    out = dict(mono_viol_rate=float(viol.mean()) if len(viol) else np.nan,
               mono_n_viol=int(viol.sum()),
               mono_has_viol=float(viol.any()))
    if y_true is not None:
        viol_t = np.diff(y_true) < -MONOTONIC_TOL
        out["mono_viol_rate_true"] = (float(viol_t.mean())
                                      if len(viol_t) else np.nan)
        out["mono_excess_rate"] = (float(np.mean(viol & ~viol_t))
                                   if len(viol) else np.nan)
    return out


# ------------------------------------------------------------------ 总入口
def evaluate_downstream(pred_long: pd.DataFrame,
                        group_cols=("model",)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对逐点预测长表做下游一等评估。

    返回 ``(summary, per_molecule)``：
      * ``summary``        一行一个分组（默认 model），列是各指标的汇总
      * ``per_molecule``   一行一个 (分组, 分子)，供 :mod:`strata` 分层用

    汇总口径：曲线 RMSE 取**分子间**的 mean/median/p90/max；分段 RMSE 取
    所有分子的均值（保留原始量纲）；一致性残差取分子间均值。
    """
    gc = [c for c in group_cols if c in pred_long.columns]
    if "target" not in pred_long.columns:
        raise KeyError("pred_long 需要 target 列")

    per_mol: list[dict] = []
    keys = gc + ["molecule"]
    for keyvals, block in pred_long.groupby(keys, sort=False):
        if not isinstance(keyvals, tuple):
            keyvals = (keyvals,)
        base = dict(zip(keys, keyvals))
        curves = {t: _sorted_curve(block, t) for t in CURVE_TARGETS}
        cp = curves["Cp"]
        if cp is None:
            continue
        T, yt, yp = cp
        row = dict(base)
        row.update(curve_errors(T, yt, yp))
        row.update(inflection_error(T, yt, yp))
        row.update(monotonic_violation(T, yp, yt))
        row.update(thermo_consistency(curves))
        per_mol.append(row)

    per = pd.DataFrame(per_mol)
    if per.empty:
        return pd.DataFrame(), per

    # 汇总：显式构造，避免 pandas agg 的 lambda 产生 <lambda_0> 这类列名
    dist_cols = ("rmse", "max_abs", "inflect_dT",
                 "cp_dHdT_rmse", "h_integral_rmse", "phi_closure_rmse")
    mean_cols = ("mae", "bias", "low_rmse", "mid_rmse", "high_rmse",
                 "mono_viol_rate", "mono_viol_rate_true", "mono_excess_rate",
                 "mono_has_viol", "consistency_available",
                 "cp_dHdT_floor", "h_integral_floor", "phi_closure_floor",
                 "cp_dHdT_excess", "h_integral_excess", "phi_closure_excess",
                 "n", "low_n", "mid_n", "high_n")
    rows = []
    for keyvals, g in per.groupby(gc, sort=False):
        if not isinstance(keyvals, tuple):
            keyvals = (keyvals,)
        r = dict(zip(gc, keyvals))
        for c in dist_cols:
            if c not in g:
                continue
            s = g[c].dropna()
            r[f"{c}_mean"] = float(s.mean()) if len(s) else np.nan
            r[f"{c}_median"] = float(s.median()) if len(s) else np.nan
            r[f"{c}_p90"] = float(np.percentile(s, 90)) if len(s) else np.nan
            r[f"{c}_max"] = float(s.max()) if len(s) else np.nan
        for c in mean_cols:
            if c in g:
                r[f"{c}_mean"] = float(g[c].mean())
        rows.append(r)
    summary = pd.DataFrame(rows)

    if "rmse_mean" in summary.columns:
        # 主指标给一个不带歧义的名字，报告与对照表都引用它
        summary["curve_rmse_mean"] = summary["rmse_mean"]
    # 判定用**超出数值下限的部分**，不是绝对残差：完美预测也必须判 OK
    if "cp_dHdT_excess_mean" in summary.columns:
        summary["consistency_ok"] = (
            summary["cp_dHdT_excess_mean"] < CONSISTENCY_TOL).map(
                {True: "OK", False: "需复核"})
    return summary, per
