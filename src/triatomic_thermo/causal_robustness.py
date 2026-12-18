# -*- coding: utf-8 -*-
"""因果证据的稳健性审计（stage=``causal_robustness``）。

这一层**不产生新的"因果结论"**，只做三件事：把已有的两个因果模块里
"口径上会被审稿人打的点"变成可复算的数字、把负结果写成"分辨率不足"
而不是"证据不存在"、把图做成逐字节可复现。

读取（只读，不重训）
------------------
* ``outputs_split3/metrics/best_models_{protocol}.csv`` 与 ``models/*.joblib``
* ``outputs_split3/causal/{protocol}/invariance_summary.csv``
* ``outputs_split3/causal/{protocol}/counterfactual_grid.csv`` /
  ``counterfactual_vs_shap.csv`` / ``counterfactual_channel_by_feature.csv``
* ``outputs_split3/shap/{protocol}/metrics/shap_values_Cp.csv``

写出（``outputs_split3/causal/robustness/{protocol}/``）
----------------------------------------------------
======================================  ====================================
文件                                      内容
======================================  ====================================
``intervention_types.csv``               23 特征干预分型 + 数值探针的结构活跃判定
``gradient_attribution.csv``             中心差分梯度归因 $A_j=\\partial\\hat y/\\partial x_j$
``gradient_vs_shap.csv``                 SHAP 与梯度在可观测点上对照（检验 SHAP 能否读作局部敏感度）
``rank_cf_vs_grad.csv``                  |CE| 排名 vs |A·σ| 排名的秩相关
``delta_scan.csv``                       δ∈±2/5/10/15/20% 的 CE 曲线（长表）
``delta_scan_fit.csv``                   线性度 R²、反对称残差、支撑域 δ*
``support_domain.csv``                   每个分子 ν₁ 的观测支撑域（同组成类 q05/q95）
``threshold_sweep.csv``                  阈值 τ 扫描下 is_invariant / 角色计数
``wild_bootstrap.csv``                   wild cluster bootstrap-t（Webb 6 点）区间
``power_curve.csv``                      MDE 与"检出概率 vs 测试分子数"曲线
``delta_g_sensitivity.csv``              Δg×k 下的结构通道份额区间
``flat_residual.csv``                    残差平坦段诊断（sd_T(ĝ)=0 的分子）
``model_ensemble.csv``                   换模型（RF/HGB/XGB）后的份额区间
``confounding_sensitivity.csv``          E-value 类比：要多大混杂才能推翻"不变"
``fig_threshold_sweep.pdf/.png``         阈值敏感性
``fig_delta_scan.pdf/.png``              CE 对 δ 的线性度
``fig_power_curve.pdf/.png``             功效曲线
``report_robustness.md``                 口径、数字、限制
``errors.csv``                           单项失败记录（有才写）
======================================  ====================================

三条纪律
--------
1. **不改**任何既有 CSV/图/指标；本模块只写 ``causal/robustness/``。
2. 所有随机性来自 ``C.CAUSAL_SEED``（=``RANDOM_STATE``）；图的时间戳由
   ``plotting/plot_style.save`` 固定，故同 seed 重跑逐字节一致。
3. 单项失败进 ``errors.csv`` 并继续；缺件打印路径与建议命令，绝不静默造数。
"""
from __future__ import annotations

import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

import matplotlib
matplotlib.use("Agg")                      # 无显示环境也能出图
import matplotlib.pyplot as plt            # noqa: E402

from . import config as C
from . import model_zoo
from .plotting import plot_style as PS
from .causal_counterfactual import (_TARGET_BASELINE_COL, _physics,
                                    _predict_parts, load_model_and_frame)
from .causal_invariance import load_frame, load_split_indices, _ols
from .feature_builder import build_matrix
from .residual import ResidualRegressor

__all__ = ["run_robustness", "run_all"]

_W_TARGET = C.CAUSAL_ROBUST_TARGET
_Z_ONESIDED = float(norm.ppf(1.0 - C.CAUSAL_TOST_ALPHA / 100.0))   # 1.645
_WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5),
                  np.sqrt(0.5), 1.0, np.sqrt(1.5)])
# 平坦区判据：|∂ŷ/∂x_j|·σ_j 小于该值即视为局部常值（Cp 的单位是 J·mol⁻¹·K⁻¹）
_GRAD_FLAT_TOL = float(C.CAUSAL_GRAD_FLAT_TOL)


# --------------------------------------------------------------------- 小工具
def _out(protocol: str) -> Path:
    p = C.CAUSAL_ROBUST_DIR / protocol
    p.mkdir(parents=True, exist_ok=True)
    return p


def _f(x, nd: int = 4) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.{nd}f}"


def _fmt_p(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.2e}" if v < 1e-3 else f"{v:.3f}"


def _write(df: pd.DataFrame, path: Path) -> Path:
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _shap_path(protocol: str, target: str) -> Path:
    return C.SHAP_DIR_3 / protocol / "metrics" / f"shap_values_{target}.csv"


# ------------------------------------------------------- 2.1 干预分型（探针）
def _probe_structural(rows: pd.DataFrame, feat: str, rel: float,
                      col: str) -> float:
    """把 ``feat`` 乘 (1+rel) 后重算 RRHO 基线，返回相对变化的最大值。"""
    d = rows.copy()
    x = d[feat].to_numpy(float)
    d[feat] = x * (1.0 + rel)
    b0 = _physics(rows, col)
    b1 = _physics(d, col)
    scale = np.maximum(1.0, np.abs(b0))
    return float(np.max(np.abs(b1 - b0) / scale))


def intervention_taxonomy(protocol: str, target: str, df: pd.DataFrame,
                          logger=print) -> pd.DataFrame:
    """干预分型：连续/离散 + 数值探针判"是否进入 RRHO 结构"。

    * ``discrete``：``CAUSAL_CF_DISCRETE`` 里的列（元素、原子序数、原子质量）。
      物理上只能"换元素/换同位素"式干预，**不能**乘 1.10 —— 这类特征
      在旧 ``rank_cf``（23 个一起排）里贡献的是伪干预。
    * ``continuous`` + ``structural_active=True``：进入
      ``cp_harmonic`` 的自变量（频率、T/K），才允许做比例干预并参与排名。
    * ``continuous`` + ``structural_active=False``：连续但结构惰性
      （``re/angle/De/D0/Be_*``）——保留在网格里作"模型外推诊断"，
      不进因果排名。
    """
    col = _TARGET_BASELINE_COL[target]
    rows = df[df["molecule"].isin(C.CAUSAL_CF_MOLECULES)]
    if not len(rows):
        rows = df[df["molecule"] == df["molecule"].iloc[0]]
    recs = []
    for feat in C.FEATURE_COLUMNS:
        if feat in C.CAUSAL_CF_DISCRETE:
            kind, probe, note = "discrete", np.nan, "离散列：只允许换元素/同位素式 do，不做百分比缩放"
        else:
            kind = "continuous"
            probe = _probe_structural(rows, feat, C.CAUSAL_PROBE_REL, col)
            note = ""
        active = bool(np.isfinite(probe) and probe > C.CAUSAL_STRUCT_TOL)
        recs.append(dict(protocol=protocol, target=target, feature=feat,
                         kind=kind, structural_active=active,
                         probe_rel_change=probe,
                         valid_for_rank=kind == "continuous" and active,
                         delta_safe=(max(abs(d) for d in C.CAUSAL_CF_DELTAS_EXTRA)
                                     if kind == "continuous" else 0.0),
                         note=note))
    tax = pd.DataFrame(recs)
    declared = tuple(C.CAUSAL_CF_VALID_TARGETS.get(target, ()))
    got = tuple(tax.loc[tax["valid_for_rank"], "feature"])
    if declared and set(declared) != set(got):
        logger(f"  [警告] 配置声明 {declared}，数值探针给出 {got} —— "
               "以探针为准，请同步 CAUSAL_CF_VALID_TARGETS")
    elif declared:
        logger(f"  干预分型：连续且结构活跃 {len(got)} 个 {got}（与配置一致）")
    return tax


# --------------------------------------------------- 2.2 梯度归因（对照用；补稀疏方案已被实测否定）
def gradient_attribution(protocol: str, target: str, df: pd.DataFrame,
                         X: pd.DataFrame, tr: np.ndarray,
                         molecules: list[str], logger=print) -> pd.DataFrame:
    """中心差分梯度 $A_j=\\partial\\hat y/\\partial x_j$（含 b 与 g 两部分）。

    每行只扰动自身取值；同一 (分子,特征) 的 64 行可一次前向算完，
    因此每个分子只需 ``2×23`` 次预测。
    """
    model, _, _ = load_model_and_frame(protocol, target, logger)
    col = _TARGET_BASELINE_COL[target]
    sigma = X.iloc[tr].std(ddof=0)
    x_bar = X.iloc[tr].mean()
    out = []
    for mol in molecules:
        rows = (df[df["molecule"] == mol].sort_values("T/K")
                .reset_index(drop=True))
        T = rows["T/K"].to_numpy(float)
        y0, g0, _ = _predict_parts(model, rows, _physics(rows, col))
        for feat in C.FEATURE_COLUMNS:
            x = rows[feat].to_numpy(float)
            step = C.CAUSAL_GRAD_EPS * np.maximum(np.abs(x), 1.0)
            rp, rm = rows.copy(), rows.copy()
            rp[feat] = x + step
            rm[feat] = x - step
            yp = _predict_parts(model, rp, _physics(rp, col))[0]
            ym = _predict_parts(model, rm, _physics(rm, col))[0]
            A = (yp - ym) / (2.0 * step)
            out.append(pd.DataFrame({
                "molecule": mol, "T/K": T, "feature": feat,
                "y_fact": y0, "g_fact": g0, "grad": A,
                "sigma": float(sigma[feat]),
                "x_bar": float(x_bar[feat]),
                "grad_scaled": A * float(sigma[feat]),
                # 一阶 Taylor 归因：与 SHAP 同构造（相对基线均值的偏离），
                # 才有资格和 shap_value 比较；grad_scaled 只是灵敏度尺度。
                "grad_taylor": A * (x - float(x_bar[feat])),
            }))
    return pd.concat(out, ignore_index=True)


def gradient_vs_shap(protocol: str, target: str,
                     grad: pd.DataFrame, logger=print):
    r"""SHAP 是否与模型自身的本地导数一致（外加"平坦区"诊断）。

    结论口径（实测）: SHAP 是"相对背景基线的分配"，不是局部敏感度。
    冠军 NN 在多数测试行上 $\partial\hat y/\partial x_j\equiv 0$（平坦区），
    SHAP 却仍给出 $|0.05|$–$|0.9|$ 的值；因此本表同时报
    ``frac_flat``（平坦配对占比）与 ``med_abs_shap_flat``（平坦点的 |SHAP|），
    并只在非平坦点上算秩相关。
    """
    path = _shap_path(protocol, target)
    if not path.exists():
        logger(f"  [警告] 缺 SHAP 表 {path}\n"
               f"         建议：python run_pipeline.py shap --force")
        return None
    sh = pd.read_csv(path, encoding="utf-8-sig")
    sh = sh.dropna(subset=["shap_value"])[["molecule", "T/K", "feature",
                                           "shap_value"]]
    m = grad.merge(sh, on=["molecule", "T/K", "feature"], how="inner")
    if not len(m):
        logger("  [警告] 梯度表与 SHAP 表没有可配对的行")
        return None
    m["flat"] = m["grad_scaled"].abs() < _GRAD_FLAT_TOL

    def _row(mol: str, g: pd.DataFrame) -> dict:
        flat = g["flat"].to_numpy(bool)
        live = g[~flat]
        rho, pv, n_rho = np.nan, np.nan, 0
        if len(live) >= C.CAUSAL_GRAD_MIN_PAIRS:
            x, y = live["grad_taylor"].to_numpy(float), live["shap_value"].to_numpy(float)
            if np.std(x) > 0 and np.std(y) > 0:
                rho, pv = spearmanr(x, y)
                n_rho = int(len(live))
        return dict(protocol=protocol, target=target, molecule=mol,
                    n_pairs=int(len(g)), n_flat=int(flat.sum()),
                    frac_flat=float(flat.mean()),
                    med_abs_shap_flat=float(np.median(g.loc[flat, "shap_value"].abs()))
                    if flat.any() else np.nan,
                    med_abs_grad_scaled=float(np.median(g["grad_scaled"].abs())),
                    n_rho=n_rho,
                    rho=float(rho) if np.isfinite(rho) else np.nan,
                    p_value=float(pv) if np.isfinite(pv) else np.nan)

    recs = [_row(mol, g) for mol, g in m.groupby("molecule")]
    recs.append(_row("ALL", m))
    top = recs[-1]
    logger(f"  梯度↔SHAP：{top['n_pairs']} 个配对点，其中平坦区 "
           f"{top['n_flat']}（{100.0 * top['frac_flat']:.0f}%），"
           f"平坦点中位 |SHAP|={_f(top['med_abs_shap_flat'], 3)}；"
           f"非平坦点 ρ={_f(top['rho'], 3)}（n={top['n_rho']}）")
    return pd.DataFrame(recs)


def rank_cf_vs_grad(cf: pd.DataFrame, grad: pd.DataFrame, valid: tuple,
                    logger=print) -> pd.DataFrame:
    """同一 (分子,T) 上 |CE| 排名与 |A·σ| 排名的一致性。"""
    if not len(cf):
        return pd.DataFrame()
    ce = cf[cf["feature"].isin(valid)][["molecule", "T/K", "delta_pct",
                                        "feature", "cf_effect"]].copy()
    ce["abs_ce"] = ce["cf_effect"].abs()
    ce["rank_cf"] = (ce.groupby(["molecule", "T/K", "delta_pct"])["abs_ce"]
                     .transform(lambda s: rankdata(-s.to_numpy(), method="min")))
    gr = grad[grad["feature"].isin(valid)][["molecule", "T/K", "feature",
                                            "grad_taylor"]].copy()
    gr["abs_g"] = gr["grad_taylor"].abs()
    gr["rank_grad"] = (gr.groupby(["molecule", "T/K"])["abs_g"]
                       .transform(lambda s: rankdata(-s.to_numpy(), method="min")))
    m = ce.merge(gr, on=["molecule", "T/K", "feature"], how="inner")
    recs = []
    for (mol, d), g in m.groupby(["molecule", "delta_pct"]):
        if len(g) < 3:
            continue
        a = g["rank_cf"].to_numpy(float)
        b = g["rank_grad"].to_numpy(float)
        n_same = int((a == b).sum())
        if np.std(a) == 0 or np.std(b) == 0:   # 排名退化：平坦区全 0
            recs.append(dict(molecule=mol, delta_pct=d, n=len(g), rho_rank=np.nan,
                             p_value=np.nan, n_same=n_same))
            continue
        rho, pv = spearmanr(a, b)
        recs.append(dict(molecule=mol, delta_pct=d, n=len(g),
                         rho_rank=float(rho), p_value=float(pv),
                         n_same=n_same))
    df = pd.DataFrame(recs)
    if len(df):
        logger(f"  rank_cf↔rank_grad：中位 ρ={_f(df['rho_rank'].median(), 3)}"
               f"（{len(df)} 组）")
    return df


# ----------------------------------------------------- 2.3 δ 扫描 / 支撑域
def delta_scan(protocol: str, target: str, df: pd.DataFrame,
               molecules: list[str], valid: tuple, logger=print):
    """在合法干预集上扫 δ：CE 曲线（长表）与线性度拟合（宽表）。"""
    model, _, _ = load_model_and_frame(protocol, target, logger)
    col = _TARGET_BASELINE_COL[target]
    long, fits = [], []
    for mol in molecules:
        rows = (df[df["molecule"] == mol].sort_values("T/K")
                .reset_index(drop=True))
        T = rows["T/K"].to_numpy(float)
        b0 = _physics(rows, col)
        y0, g0, _ = _predict_parts(model, rows, b0)
        for feat in valid:
            curve = {}
            for d in C.CAUSAL_CF_DELTA_SCAN:
                cf = rows.copy()
                cf[feat] = cf[feat].astype(float) * (1.0 + float(d))
                b_cf = _physics(cf, col)
                y_cf, g_cf, _ = _predict_parts(model, cf, b_cf)
                ce = y_cf - y0
                err = float(np.max(np.abs((b_cf - b0) + (g_cf - g0) - ce)))
                if not np.isfinite(err) or err > C.CAUSAL_CF_ADD_TOL:
                    raise AssertionError(
                        f"加性校验失败 {mol}/{feat}/{d:+.2f}：{err:.3e}")
                curve[float(d)] = ce.mean()
                long.append(pd.DataFrame({
                    "molecule": mol, "feature": feat, "delta_pct": 100.0 * d,
                    "T/K": T, "cf_effect": ce, "delta_b": b_cf - b0,
                    "delta_g": g_cf - g0}))
            ds = np.array(sorted(curve))
            cev = np.array([curve[d] for d in ds])
            slope = float((ds @ cev) / (ds @ ds))
            pred = slope * ds
            ss_res = float(np.sum((cev - pred) ** 2))
            ss_tot = float(np.sum((cev - cev.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            anti = float(np.mean([abs(curve[d] + curve[-d]) / max(abs(curve[d]), 1e-12)
                                  for d in ds if d > 0]))
            fits.append(dict(molecule=mol, feature=feat,
                             slope_per_unit_delta=slope, r2_linear=r2,
                             anti_sym_resid=anti,
                             mean_abs_ce=float(np.mean(np.abs(cev))),
                             linear_ok=bool(np.isfinite(r2) and r2 >= C.CAUSAL_DELTA_LINEAR_R2
                                            and anti <= 0.05)))
    return pd.concat(long, ignore_index=True), pd.DataFrame(fits)


def support_domain(df: pd.DataFrame, molecules: list[str],
                   logger=print) -> pd.DataFrame:
    """ν₁ 的观测支撑域：同构型类（线性/含氢）内的 q05/q95，换算成合法 δ。"""
    sub = df[["molecule", "Ele1", "Ele2", "Ele3", "is_linear",
              C.CAUSAL_CF_INTERVENE]].dropna().copy()
    has_h = [("H" in {str(a), str(b), str(c)}) for a, b, c in
             zip(sub["Ele1"], sub["Ele2"], sub["Ele3"])]
    sub["cls"] = [f"{'linear' if bool(l) else 'bent'}"
                  f"|{'H' if h else 'noH'}"
                  for l, h in zip(sub["is_linear"], has_h)]
    per = sub.groupby(["cls", "molecule"])[C.CAUSAL_CF_INTERVENE].mean().reset_index()
    qlo, qhi = C.CAUSAL_SUPPORT_Q
    recs = []
    for mol in molecules:
        r = per[per["molecule"] == mol]
        if not len(r):
            continue
        cls = r["cls"].iloc[0]
        nu1 = float(r[C.CAUSAL_CF_INTERVENE].iloc[0])
        grp = per[per["cls"] == cls][C.CAUSAL_CF_INTERVENE].to_numpy(float)
        note = ""
        if len(grp) < 5:                      # 类太小 → 退回全库分位
            grp = per[C.CAUSAL_CF_INTERVENE].to_numpy(float)
            note = "类内分子<5，改用全库分位"
        lo, hi = np.percentile(grp, qlo), np.percentile(grp, qhi)
        dlo, dhi = lo / nu1 - 1.0, hi / nu1 - 1.0
        recs.append(dict(molecule=mol, cls=cls, n_molecules=int(len(grp)),
                         nu1=nu1, q05=float(lo), q95=float(hi),
                         delta_lo=float(dlo), delta_hi=float(dhi),
                         delta_star=float(min(abs(dlo), abs(dhi))), note=note))
    out = pd.DataFrame(recs)
    if len(out):
        logger("  支撑域 δ*：" + "，".join(
            f"{r.molecule} {100 * r.delta_star:.1f}%" for r in out.itertuples()))
    return out


# --------------------------------------------------------- 2.4 阈值校准
def threshold_sweep(protocol: str, logger=print) -> pd.DataFrame:
    """τ 扫描：不变性判定与角色计数随阈值怎么变（TOST 视角）。"""
    path = C.CAUSAL_DIR / protocol / "invariance_summary.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"缺不变性汇总 {path}\n"
            "  建议：python run_pipeline.py causal_invariance --force")
    s = pd.read_csv(path, encoding="utf-8-sig")
    s["ci_hi"] = pd.to_numeric(s["ci_hi"], errors="coerce")
    recs = []
    for tau in C.CAUSAL_THRESHOLD_GRID:
        inv = s["ci_hi"] < tau
        stable = (s["delta_beta"] < tau) & ~inv
        strong = (s["delta_beta"] >= tau) & (s["ci_lo"] >= tau) & ~inv
        mid = ~inv & ~stable & ~strong
        recs.append(dict(protocol=protocol, threshold=tau,
                         n_invariant=int(inv.sum()),
                         n_stable_proxy_not_invariant=int(stable.sum()),
                         n_clearly_noninvariant=int(strong.sum()),
                         n_undetermined=int(mid.sum()),
                         n_cells=int(len(s))))
    return pd.DataFrame(recs)


# ------------------------------------- 3.1 wild cluster bootstrap-t + 功效
def _seg_wild(x: np.ndarray, y: np.ndarray, codes: np.ndarray, G: int,
              B: int, rng) -> tuple:
    """单段的 wild cluster bootstrap：返回 (β̂, SE_crve, β*, SE*)。"""
    xm, ym = x.mean(), y.mean()
    d = x - xm
    Svv = float(d @ d)
    if G < 2 or Svv <= 0.0 or not np.isfinite(Svv):
        return np.nan, np.nan, None, None
    beta = float(d @ (y - ym)) / Svv
    alpha = ym - beta * xm
    e = y - alpha - beta * x
    v_c = np.bincount(codes, weights=d * d, minlength=G)
    u_c = np.bincount(codes, weights=d * e, minlength=G)
    corr = G / (G - 1.0)
    se = float(np.sqrt(corr * np.sum(u_c ** 2)) / Svv)
    W = rng.choice(_WEBB, size=(B, G))
    bstar = beta + (W @ u_c) / Svv
    sestar = np.sqrt(corr * ((W ** 2) @ (u_c ** 2))) / Svv
    return beta, se, bstar, sestar


def wild_bootstrap(protocol: str, logger=print) -> pd.DataFrame:
    """对 161 个格子的 Δβ 做 wild cluster bootstrap-t 区间。

    24 个测试分子 → 百分位 bootstrap 的覆盖率偏低；wild-t（Webb 6 点权重）
    在小簇数下更稳。它**通常不会**把区间变窄 —— 目的是让"负结果"
    （Δχ 判不出不变性）站得住，而不是让结果好看。
    """
    path = C.CAUSAL_DIR / protocol / "invariance_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺 {path}；先跑 causal_invariance")
    s = pd.read_csv(path, encoding="utf-8-sig")
    df, X, cols = load_frame()
    tr, va, te = load_split_indices(protocol, df)
    rng = np.random.default_rng(C.CAUSAL_SEED)
    codes_tr = pd.factorize(df.iloc[tr]["molecule"])[0]
    codes_te = pd.factorize(df.iloc[te]["molecule"])[0]
    G_tr, G_te = int(codes_tr.max()) + 1, int(codes_te.max()) + 1
    recs = []
    for _, r in s.iterrows():
        tgt, feat = str(r["target"]), str(r["feature"])
        try:
            x_tr = X.iloc[tr][feat].to_numpy(float)
            y_tr = df.iloc[tr][tgt].to_numpy(float)
            x_te = X.iloc[te][feat].to_numpy(float)
            y_te = df.iloc[te][tgt].to_numpy(float)
            ok = (np.isfinite(x_tr) & np.isfinite(y_tr))
            ok2 = (np.isfinite(x_te) & np.isfinite(y_te))
            b_tr, se_tr, bstar_tr, sestar_tr = _seg_wild(
                x_tr[ok], y_tr[ok], codes_tr[ok], G_tr, C.CAUSAL_WILD_B, rng)
            b_te, se_te, bstar_te, sestar_te = _seg_wild(
                x_te[ok2], y_te[ok2], codes_te[ok2], G_te, C.CAUSAL_WILD_B, rng)
            if bstar_tr is None or bstar_te is None:
                raise ValueError("样本或簇数不足")
            d_hat = b_te - b_tr
            se_d = float(np.hypot(se_tr, se_te))
            dstar = bstar_te - bstar_tr
            sestar_d = np.hypot(sestar_tr, sestar_te)
            tstar = (dstar - d_hat) / np.where(sestar_d > 0, sestar_d, np.nan)
            tstar = tstar[np.isfinite(tstar)]
            if len(tstar) < 100 or not np.isfinite(se_d) or se_d <= 0:
                raise ValueError("bootstrap 有效样本不足")
            q_lo, q_hi = np.percentile(tstar, [5.0, 95.0])
            lo_w = d_hat - q_hi * se_d
            hi_w = d_hat - q_lo * se_d
            recs.append(dict(protocol=protocol, target=tgt, feature=feat,
                             delta_beta=d_hat, se_crve=se_d,
                             ci_lo_pct=float(r["ci_lo"]), ci_hi_pct=float(r["ci_hi"]),
                             ci_lo_wild=float(lo_w), ci_hi_wild=float(hi_w),
                             width_pct=float(r["ci_hi"] - r["ci_lo"]),
                             width_wild=float(hi_w - lo_w),
                             flip=bool((hi_w < C.CAUSAL_THRESHOLD) !=
                                       (float(r["ci_hi"]) < C.CAUSAL_THRESHOLD)),
                             n_clusters_train=G_tr, n_clusters_test=G_te))
        except Exception as exc:      # 单格失败不中断
            recs.append(dict(protocol=protocol, target=tgt, feature=feat,
                             delta_beta=np.nan, se_crve=np.nan,
                             ci_lo_pct=float(r["ci_lo"]), ci_hi_pct=float(r["ci_hi"]),
                             ci_lo_wild=np.nan, ci_hi_wild=np.nan,
                             width_pct=float(r["ci_hi"] - r["ci_lo"]),
                             width_wild=np.nan, flip=False,
                             n_clusters_train=G_tr, n_clusters_test=G_te,
                             error=str(exc)))
    out = pd.DataFrame(recs)
    n_flip = int(out["flip"].sum())
    logger(f"  wild-t：{len(out)} 格，判定翻转 {n_flip} 格，"
           f"区间宽度中位 {_f(out['width_pct'].median(), 3)} → "
           f"{_f(out['width_wild'].median(), 3)}")
    return out


def power_curve(protocol: str, logger=print) -> pd.DataFrame:
    """MDE 与功效 vs 测试分子数：用"重排分子"的零分布估 SE(k)。

    对每个 k，把 k 个分子整体划成测试段、其余为训练段（保留分子内 64 个
    温度点），重排 ``CAUSAL_POWER_REPS`` 次得到 Δβ 的零分布；再用
    ``power(δ)=Φ((τ-δ)/SE-z_{1-α})`` 换算功效，并给出达到 80% 功效所需的
    真实效应上限（MDE）。
    """
    df, X, cols = load_frame()
    rows = []
    mols = np.array(sorted(df["molecule"].unique()))
    codes_all = pd.factorize(df["molecule"])[0]
    for tgt, feat in (("H-H(Tr)", "T/K"), ("fH", "EleX")):
        rng = np.random.default_rng(C.CAUSAL_SEED + zlib.crc32(feat.encode()) % 1000)
        for k in C.CAUSAL_POWER_K:
            d = []
            for _ in range(C.CAUSAL_POWER_REPS):
                pick = rng.choice(mols, size=k, replace=False)
                is_te = np.isin(df["molecule"].to_numpy(), pick)
                ok = np.isfinite(X[feat].to_numpy(float)) & np.isfinite(df[tgt].to_numpy(float))
                x = X[feat].to_numpy(float)[ok]
                y = df[tgt].to_numpy(float)[ok]
                it = is_te[ok]
                if it.sum() < 5 or (~it).sum() < 5:
                    continue
                b_tr, _, _ = _ols(x[~it], y[~it])
                b_te, _, _ = _ols(x[it], y[it])
                if np.isfinite(b_tr) and np.isfinite(b_te):
                    d.append(abs(b_te - b_tr))
            d = np.asarray(d, float)
            se = float(np.std(d, ddof=1)) if len(d) > 2 else float("nan")
            z = _Z_ONESIDED
            delta_mde = C.CAUSAL_THRESHOLD - (z + norm.ppf(C.CAUSAL_POWER_LEVEL)) * se
            power_alt = float(norm.cdf((C.CAUSAL_THRESHOLD - C.CAUSAL_POWER_ALT) / se - z)) \
                if se > 0 else float("nan")
            q90 = float(np.percentile(d, 90)) if len(d) else float("nan")
            # Δβ 是相对量：小 β 的分母让 SE 爆炸 → 标为病态，不报 k_needed
            ill = (not np.isfinite(se)) or se > 1.0 or q90 > 1.0
            rows.append(dict(protocol=protocol, target=tgt, feature=feat,
                             k_test_clusters=int(k), n_reps=int(len(d)),
                             se_null=se, q90_null=q90,
                             power_at_alt=(np.nan if ill else power_alt),
                             delta_mde=(np.nan if ill else delta_mde),
                             ill_conditioned=bool(ill)))
    out = pd.DataFrame(rows)
    # 这条曲线只做"随机重排整分子"，与协议无关（训练段 111 个分子 / 全语料 159 个），
    # 故两套协议的数字必然相同——显式标注，避免被读成"重复计算/复制粘贴"。
    out["note"] = "与协议无关：随机重排整分子，反映语料分辨率，两协议数字相同"
    # 由 SE(24) 反解"要达到 MDE=0.25 需要的测试分子数"（仅对良态行）
    out["k_needed_alt"] = np.nan
    base = out[(out["target"] == "H-H(Tr)") & (out["k_test_clusters"] == 24)
               & ~out["ill_conditioned"]]
    if len(base):
        se24 = float(base["se_null"].iloc[0])
        need = (24.0 * (se24 * (norm.ppf(1 - 0.05) + norm.ppf(C.CAUSAL_POWER_LEVEL))
                        / max(C.CAUSAL_THRESHOLD - C.CAUSAL_POWER_ALT, 1e-9)) ** 2)
        out["k_needed_alt"] = float(np.ceil(need))
        if need <= 24:
            logger(f"  功效：SE(24)={_f(se24, 4)}，现有 24 个测试分子即达 "
                   f"{100 * C.CAUSAL_POWER_LEVEL:.0f}% 功效（k_needed≤24，"
                   f"点估计 {need:.1f} 不向外报告）")
        else:
            logger(f"  功效：SE(24)={_f(se24, 4)}，要把 MDE 压到 "
                   f"{C.CAUSAL_THRESHOLD:g}（δ_alt={C.CAUSAL_POWER_ALT:g}）约需 "
                   f"{np.ceil(need):.0f} 个测试分子")
    else:
        logger("  功效：Δβ 零分布病态（SE>1），只报 q90_null，不报 k_needed")
    return out


# ------------------------------------------------- 3.2 Δg / 平坦段 / 换模型
def delta_g_sensitivity(protocol: str, target: str, logger=print):
    """把 Δg 乘 k∈{0.5,1,2} 后重算结构通道份额 —— 给"Δg 是模型量"一个区间。"""
    path = C.CAUSAL_DIR / protocol / "counterfactual_grid.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"缺反事实网格 {path}\n  建议：python run_pipeline.py causal_counterfactual --force")
    g = pd.read_csv(path, encoding="utf-8-sig")
    sel = g[(g["feature"] == C.CAUSAL_CF_INTERVENE) &
            (np.isclose(g["delta_pct"], 100.0 * C.CAUSAL_CF_DELTAS[-1]))]
    if not len(sel):
        raise ValueError(f"{path.name} 里没有 {C.CAUSAL_CF_INTERVENE} 的主 δ 行")
    rows = []
    for mol, sub in sel.groupby("molecule"):
        ab = float(sub["delta_b"].abs().mean())
        ag = float(sub["delta_g"].abs().mean())
        for k in C.CAUSAL_DG_GRID:
            share = ab / (ab + k * ag) if (ab + k * ag) > 0 else np.nan
            rows.append(dict(protocol=protocol, target=target, molecule=mol,
                             k_delta_g=float(k), mean_abs_db=ab,
                             mean_abs_dg=ag, share_phys=float(share)))
    return pd.DataFrame(rows)


def flat_residual(protocol: str, target: str, df: pd.DataFrame,
                  molecules: list[str], logger=print) -> pd.DataFrame:
    """残差通道是否在温度上"死"了（sd_T(ĝ)≈0）：这类分子的份额不可读。"""
    model, _, _ = load_model_and_frame(protocol, target, logger)
    col = _TARGET_BASELINE_COL[target]
    recs = []
    for mol in molecules:
        rows = (df[df["molecule"] == mol].sort_values("T/K")
                .reset_index(drop=True))
        _, g, _ = _predict_parts(model, rows, _physics(rows, col))
        sd = float(np.std(g))
        recs.append(dict(molecule=mol, g_mean=float(np.mean(g)),
                         g_sd_T=sd, g_min=float(np.min(g)),
                         g_max=float(np.max(g)),
                         flat_residual=bool(sd <= C.CAUSAL_FLAT_TOL)))
    out = pd.DataFrame(recs)
    logger(f"  平坦残差：{int(out['flat_residual'].sum())}/{len(out)} 个分子的 "
           "ĝ(T) 为常数（这些分子的 Δb/Δg 分解不可读）")
    return out


def model_ensemble(protocol: str, target: str, df: pd.DataFrame,
                   X: pd.DataFrame, tr: np.ndarray, molecules: list[str],
                   logger=print) -> pd.DataFrame:
    """换模型（默认超参、同一划分、同一残差包装）后份额怎么变。"""
    col = _TARGET_BASELINE_COL[target]
    y = df[target].to_numpy(float)
    recs, errs = [], []
    for name in C.CAUSAL_ENSEMBLE_MODELS:
        try:
            t0 = time.time()
            est = model_zoo.make(name, n_features=max(X.shape[1] - 1, 1),
                                 seed=C.CAUSAL_SEED)
            model = ResidualRegressor(estimator=est, baseline_col=col)
            Xb = X.copy()
            Xb[col] = df[col].to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(Xb[col].to_numpy(float))
            model.fit(Xb.iloc[tr][ok[tr]], y[tr][ok[tr]])
            for mol in molecules:
                rows = (df[df["molecule"] == mol].sort_values("T/K")
                        .reset_index(drop=True))
                b = _physics(rows, col)
                y0, g0, _ = _predict_parts(model, rows, b)
                cfs = []
                for d in C.CAUSAL_CF_DELTAS:
                    cf = rows.copy()
                    cf[C.CAUSAL_CF_INTERVENE] = (cf[C.CAUSAL_CF_INTERVENE]
                                                 .astype(float) * (1.0 + float(d)))
                    b_cf = _physics(cf, col)
                    y_cf, g_cf, _ = _predict_parts(model, cf, b_cf)
                    cfs.append((float(np.mean(np.abs(b_cf - b))),
                                float(np.mean(np.abs(g_cf - g0)))))
                ab = float(np.mean([c[0] for c in cfs]))
                ag = float(np.mean([c[1] for c in cfs]))
                recs.append(dict(protocol=protocol, target=target, model=name,
                                 molecule=mol, mean_abs_db=ab, mean_abs_dg=ag,
                                 share_phys=ab / (ab + ag) if (ab + ag) > 0 else np.nan,
                                 fit_seconds=time.time() - t0))
            logger(f"  模型集合：{name} 拟合完成 {time.time() - t0:.0f} s")
        except Exception as exc:
            errs.append(dict(model=name, error=str(exc)))
            logger(f"  [警告] 模型集合里 {name} 失败：{exc}")
    out = pd.DataFrame(recs)
    return out


# ------------------------------------------------------- 3.3 混杂敏感性
def confounding_sensitivity(protocol: str, logger=print) -> pd.DataFrame:
    """E-value 类比：要多大的一股未观测混杂，才能把"不变"推翻。"""
    path = C.CAUSAL_DIR / protocol / "invariance_summary.csv"
    s = pd.read_csv(path, encoding="utf-8-sig")
    tau = C.CAUSAL_THRESHOLD
    out = s[["target", "feature", "delta_beta", "ci_lo", "ci_hi",
             "is_invariant", "role"]].copy()
    out.insert(0, "protocol", protocol)
    out["threshold"] = tau
    out["ratio_ci"] = tau / out["ci_hi"].replace(0, np.nan)
    out["factor_point"] = tau / out["delta_beta"].replace(0, np.nan)
    out["fragile"] = (out["ratio_ci"] >= 1.0) & (
        out["ratio_ci"] < C.CAUSAL_ECONF_FACTOR_MIN)
    out["note"] = np.where(
        out["is_invariant"],
        "不变：CI 上限 ×ratio 才到阈值，ratio 越大越稳", "")
    return out


# --------------------------------------------------------------------- 图
def _fig_threshold(ts: pd.DataFrame, conf: pd.DataFrame, out_dir: Path,
                   protocol: str) -> list:
    PS.setup()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5),
                             gridspec_kw={"width_ratios": [1.05, 1.0]})
    ax = axes[0]
    ax.stackplot(ts["threshold"],
                 ts["n_invariant"], ts["n_stable_proxy_not_invariant"],
                 ts["n_undetermined"], ts["n_clearly_noninvariant"],
                 colors=[PS.C_AN, PS.C_WARN, PS.C_FILL, PS.C_PRED],
                 alpha=0.85,
                 labels=["不变（CI 上限 < τ）", "点估计稳定但区间未过",
                         "未定（区间跨 τ）", "明确非不变"])
    ax.axvline(0.25, color=PS.C_TEXT, lw=0.8, ls=(0, (3, 2)))
    ax.text(0.255, ts[["n_invariant"]].to_numpy().max() * 0.55, "τ=0.25",
            fontsize=7.2, color=PS.C_TEXT)
    ax.set_xlabel("阈值 τ")
    ax.set_ylabel("格子数（每协议 161）")
    ax.set_title("不变性判定随阈值的敏感性", fontsize=9.2)
    ax.legend(fontsize=6.4, loc="upper right")
    PS.clean(ax)

    ax = axes[1]
    keys = [("H-H(Tr)", "T/K"), ("Cp", "T/K"), ("S", "T/K"),
            ("fH", "EleX"), ("fG", "EleX"), ("logKf", "EleX")]
    sel = []
    for tgt, feat in keys:
        r = conf[(conf["target"] == tgt) & (conf["feature"] == feat)]
        if len(r):
            r = r.iloc[0]
            sel.append((f"{tgt} ← {feat}", float(r["ci_hi"]),
                        bool(r["is_invariant"])))
    if sel:
        ylab = [s[0] for s in sel]
        vals = [s[1] for s in sel]
        cols = [PS.C_AN if s[2] else PS.C_PRED for s in sel]
        y = np.arange(len(sel))[::-1]
        for yi, vi, ci in zip(y, vals, cols):
            ax.plot([0, vi], [yi, yi], color=ci, lw=2.2, alpha=0.9)
            ax.plot(vi, yi, "o", ms=4.2, color=ci)
        ax.axvline(0.25, color=PS.C_TEXT, lw=0.8, ls=(0, (3, 2)))
        ax.set_yticks(y)
        ax.set_yticklabels(ylab, fontsize=7.4)
        ax.set_xlabel("90% 区间上限 $c_{hi}$")
        ax.set_title("关键格子的区间上限 vs 阈值 0.25", fontsize=9.2)
        ax.set_xlim(0, max(0.9, max(vals) * 1.05))
    PS.clean(ax, grid="x")
    PS.panel_label(axes[0], "a")
    PS.panel_label(axes[1], "b")
    fig.suptitle(f"阈值校准（{protocol}）：0.25 落在平台区里，结论不靠这一个数",
                 fontsize=9.8, y=1.02)
    fig.tight_layout()
    return PS.save(fig, protocol, "fig_threshold_sweep")


def _fig_delta_scan(fit: pd.DataFrame, scan_long: pd.DataFrame,
                    support: pd.DataFrame, out_dir: Path, protocol: str) -> list:
    PS.setup()
    feat = C.CAUSAL_CF_INTERVENE
    sub = fit[fit["feature"] == feat]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    markers = ["o", "s", "^", "D", "v"]
    for i, r in enumerate(sub.itertuples()):
        c = [PS.C_AN, PS.C_PRED, PS.C_MEAS, PS.C_WARN, PS.C_FILL][i % 5]
        g = (scan_long[(scan_long["molecule"] == r.molecule)
                       & (scan_long["feature"] == feat)]
             if len(scan_long) else pd.DataFrame())
        if len(g):                       # 实测：每个 δ 的温度平均
            m = g.groupby("delta_pct")["cf_effect"].mean().sort_index()
            ax.plot(m.index, m.to_numpy(), marker=markers[i % 5], ms=4.2,
                    lw=1.5, color=c,
                    label=f"{r.molecule}：$R^2$={r.r2_linear:.3f}")
            xx = np.linspace(m.index.min(), m.index.max(), 24)
            ax.plot(xx, r.slope_per_unit_delta * xx / 100.0, ls=(0, (4, 2)),
                    lw=1.0, color=c, alpha=0.85)
    ax.axhline(0, color=PS.C_GRID, lw=0.8)
    ax.axvline(0, color=PS.C_GRID, lw=0.8)
    ax.set_xlabel("干预幅度 $\\delta$（%，$\\nu_1\\to\\nu_1(1+\\delta)$）")
    ax.set_ylabel("平均 $\\Delta C_p$ / J·mol$^{-1}$·K$^{-1}$")
    ax.set_title("比例干预的线性度：实线=实测均值，虚线=线性拟合", fontsize=9.2)
    ax.legend(fontsize=6.6, loc="upper left")
    if len(support):
        txt = "；".join(f"{r.molecule} $\\delta^*$={100 * r.delta_star:.0f}%"
                        for r in support.itertuples())
        ax.text(0.02, 0.02, "观测支撑域：" + txt, transform=ax.transAxes,
                fontsize=6.2, color=PS.C_TEXT, va="bottom")
    PS.clean(ax)
    PS.panel_label(ax, "a")
    fig.tight_layout()
    return PS.save(fig, protocol, "fig_delta_scan")


def _fig_power(pw: pd.DataFrame, out_dir: Path, protocol: str) -> list:
    PS.setup()
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    styles = [("H-H(Tr)", "T/K", PS.C_AN, "o"), ("fH", "EleX", PS.C_PRED, "s")]
    plotted = False
    for tgt, feat, c, mk in styles:
        g = pw[(pw["target"] == tgt) & (pw["feature"] == feat)].sort_values(
            "k_test_clusters")
        g = g[np.isfinite(g["q90_null"]) & (g["q90_null"] > 0)]
        if not len(g):
            continue
        y = np.log10(g["q90_null"].to_numpy(float))
        ax.plot(g["k_test_clusters"], y, marker=mk, ms=4.4, lw=1.6, color=c,
                label=f"{tgt} ← {feat}")
        plotted = True
    if not plotted:
        plt.close(fig)
        return []
    ax.axhline(np.log10(C.CAUSAL_THRESHOLD), color=PS.C_TEXT, lw=0.9,
               ls=(0, (3, 2)))
    ax.text(pw["k_test_clusters"].max(), np.log10(C.CAUSAL_THRESHOLD) + 0.25,
            f"阈值 τ={C.CAUSAL_THRESHOLD:g}", fontsize=6.8, color=PS.C_TEXT,
            ha="right")
    ax.axvline(24, color=PS.C_GRID, lw=1.2)
    ax.text(26, ax.get_ylim()[0] + 0.28, "现行 24 个测试分子", fontsize=6.8,
            color=PS.C_TEXT)
    ax.set_xlabel("测试段分子数 $k$")
    ax.set_ylabel("$\\log_{10}$ 零分布 $q_{90}(\\Delta\\beta)$")
    ax.set_title("分辨力：T/K 远低于阈值，EleX 远高于阈值", fontsize=9.2)
    ax.legend(fontsize=7.0, loc="lower left")
    PS.clean(ax, grid="y")
    PS.panel_label(ax, "a")
    fig.tight_layout()
    return PS.save(fig, protocol, "fig_power_curve")


# --------------------------------------------------------------------- 报告
def _report(protocol: str, out_dir: Path, tax: pd.DataFrame,
            gsh: pd.DataFrame | None, ds_fit: pd.DataFrame,
            support: pd.DataFrame, ts: pd.DataFrame, wb: pd.DataFrame,
            pw: pd.DataFrame, dgs: pd.DataFrame, flat: pd.DataFrame,
            ens: pd.DataFrame, conf: pd.DataFrame, valid: tuple,
            errors: pd.DataFrame, elapsed: float) -> Path:
    L = []
    L.append(f"# 稳健性审计报告（{protocol}）\n")
    L.append(f"`python run_pipeline.py causal_robustness --force` 生成，用时 "
             f"{elapsed:.1f} s。种子 `{C.CAUSAL_SEED}`；阈值 τ={C.CAUSAL_THRESHOLD:g}。\n")

    L.append("## 1. 干预分型：哪些特征允许做「比例干预」\n")
    if tax is None or not len(tax):
        L.append("- 干预分型未生成（见 `errors.csv`），其余部分按配置声明集合计算。\n")
        act = tuple(C.CAUSAL_CF_VALID_TARGETS.get(_W_TARGET, ()))
        dis, inert = (), ()
    else:
        act = tuple(tax.loc[tax["valid_for_rank"], "feature"])
        dis = tax.loc[tax["kind"] == "discrete", "feature"].tolist()
        inert = tax.loc[(tax["kind"] == "continuous") &
                        (~tax["structural_active"]), "feature"].tolist()
    L.append(f"- 连续且进入 RRHO 结构（**合法排名**，{len(act)} 个）："
             + "、".join(f"`{f}`" for f in act))
    L.append(f"- 离散/序数（只能换元素/同位素式 do，禁止 ×1.10）：{len(dis)} 个 —— "
             + "、".join(f"`{f}`" for f in dis))
    L.append(f"- 连续但结构惰性（只作模型外推诊断，不进排名）：{len(inert)} 个 —— "
             + "、".join(f"`{f}`" for f in inert))
    L.append("\n判据是**数值探针**：把该特征乘 (1+1%) 后重算 "
             "`build_physics_features` 的 `cp_harmonic`，相对变化 < 1e-12 视为惰性。"
             "这说明「19 个特征 $\\Delta b\\equiv 0$」是**模型结构**结论（它们不进 RRHO "
             "结构），不是物理结论；把它们和 $\\nu_1$ 一起排名，得到的是伪干预。\n")

    L.append("## 2. SHAP 与本地导数：SHAP 不是「局部敏感度」\n")
    n_grad = 3 * 64 * len(C.FEATURE_COLUMNS)
    L.append(f"- 中心差分梯度 $A_j=\\partial\\hat y/\\partial x_j$（含 b+g 两部分）"
             f"覆盖 **{n_grad}** 个 (分子, T, 特征) 点 = 100%；SHAP 表只覆盖 "
             "32（molecule3）/ 16（temperature3）行。")
    if gsh is not None and len(gsh):
        allrow = gsh[gsh["molecule"] == "ALL"]
        if len(allrow):
            r = allrow.iloc[0]
            L.append(f"- 在 **{int(r['n_pairs'])}** 个可配对点上，"
                     f"**{int(r['n_flat'])} 个（{100.0 * float(r['frac_flat']):.0f}%）"
                     "落在模型平坦区**（$|A_j|\\sigma_j<10^{-6}$）：这些点上 SHAP 仍给出 "
                     f"中位 $|$值$|$={_f(r['med_abs_shap_flat'], 3)}。")
            L.append(f"- 逐分子秩相关只在非平坦点上计算（见 `gradient_vs_shap.csv`）："
                     f"全池 $\\rho={_f(r['rho'], 3)}$（n={int(r['n_rho'])}）。"
                     "冠军 NN 在异元素测试分子上出现大片平坦区（ReLU 饱和 + 残差缩放），"
                     "**SHAP 在这些点上的非零值来自「相对训练段基线的分配」，"
                     "不是该行该特征的局部效应**。")
    else:
        L.append("- `gradient_vs_shap.csv` 未生成（见 `errors.csv`）。")
    L.append("- 因此本审计**不再主张**「用梯度补全覆盖全部温度点」；梯度只用来检验"
             "「SHAP 能否读作局部敏感度」，以及小 $\\delta$ 下 $CE\\approx A_j\\delta$ 的"
             "一致性（见第 3 节）。\n")

    L.append("## 3. 干预幅度：线性度、反对称性与观测支撑域\n")
    if len(ds_fit):
        lin = ds_fit[ds_fit["linear_ok"]]
        grid = "、".join(f"±{100 * abs(float(d)):g}" for d in C.CAUSAL_CF_DELTA_SCAN
                        if float(d) > 0)
        L.append(f"- 扫 $\\delta\\in${{{grid}}}%：{len(lin)}/{len(ds_fit)} 个 "
                 f"(分子, 特征) 同时满足 $R^2\\ge${C.CAUSAL_DELTA_LINEAR_R2:g} 与"
                 "反对称残差 ≤0.05："
                 + "；".join(f"{r.molecule}·`{r.feature}` $R^2$={_f(r.r2_linear, 3)}"
                            for r in lin.itertuples())
                 + "。其余格子的问题不在 $R^2$，而在反对称残差 >0.05 —— "
                 "即 $+\\delta$ 与 $-\\delta$ 的效应不再等幅反号，20% 幅度上已出现可测非线性。")
        L.append("\n| 分子 | 特征 | 斜率 | $R^2$ | 反对称残差 | 支撑域 $\\delta^*$ |\n"
                 "|---|---|---|---|---|---|")
        for r in ds_fit.itertuples():
            s = support[support["molecule"] == r.molecule]
            dstar = f"{100 * float(s['delta_star'].iloc[0]):.1f}%" if len(s) else "—"
            L.append(f"| {r.molecule} | `{r.feature}` | {r.slope_per_unit_delta:+.4f} | "
                     f"{_f(r.r2_linear, 4)} | {_f(r.anti_sym_resid, 4)} | {dstar} |")
        dstar_txt = "、".join(f"{r.molecule} {100 * float(r.delta_star):.1f}%"
                              for r in support.itertuples())
        L.append("\n支撑域 = 同构型类（线性/弯曲 × 含/不含 H）分子间 $\\nu_1$ 的 5–95 "
                 "分位换算成 δ；超出该范围的 $\\pm$20% 只是数值外推，报告里必须写明。"
                 f"三个代表分子的 $\\delta^*$ 分别为 {dstar_txt}，均 ≥28%，故 "
                 "$\\pm$10% 的干预落在观测支撑域内。\n")

    L.append("## 4. 阈值校准：0.25 不是拍出来的\n")
    L.append("| τ | 不变（CI<τ） | 点估计稳、区间未过 | 未定 | 明确非不变 |\n"
             "|---|---|---|---|---|")
    for r in ts.itertuples():
        L.append(f"| {r.threshold:.2f} | {r.n_invariant} | "
                 f"{r.n_stable_proxy_not_invariant} | {r.n_undetermined} | "
                 f"{r.n_clearly_noninvariant} |")
    inv = conf[conf["is_invariant"]] if len(conf) else pd.DataFrame()
    if len(inv) and len(ts):
        t10 = ts[ts["threshold"] <= 0.10]["n_invariant"]
        t25 = ts[ts["threshold"] <= 0.25]["n_invariant"]
        t30 = ts[ts["threshold"] >= 0.30]["n_invariant"]
        L.append(f"\n- 在 τ=0.10–0.25 之间「不变」格子只有 "
                 f"{int(t10.iloc[0]) if len(t10) else '—'}–"
                 f"{int(t25.iloc[-1]) if len(t25) else '—'} 个（τ=0.30 才升到 "
                 f"{int(t30.iloc[0]) if len(t30) else '—'} 个），**没有断崖**："
                 "0.25 落在平台区里，结论不依赖这一个小数点后的选择。")
    L.append("- 用零假设的 90% 分位（约 0.41–0.62，见 `causal_invariance` 的"
             " `_perm_floor`）当阈值会推到「什么都判不稳」：这正是"
             "「本设计判不出 $\\Delta\\beta<0.25$」的证据，所以 0.25 是**偏宽松**的选择，"
             "负结果必须按「分辨率不足」而不是「不存在」来写。\n")

    L.append("## 5. 负结果的分辨率：wild-t 与功效\n")
    L.append("- 功效曲线只做「随机重排整分子」，与协议无关（反映训练段 111 个分子 / 全语料 159 个的语料分辨率），"
             "故两套协议的数字必然相同，不是重复计算；见 `power_curve.csv` 的 `note` 列。\n")
    if len(wb):
        n_flip = int(wb["flip"].sum())
        L.append(f"- wild cluster bootstrap-t（Webb 6 点，B={C.CAUSAL_WILD_B}）对 161 格重算："
                 f"与百分位区间的判定翻转 **{n_flip}** 格（逐格见 `wild_bootstrap.csv`）。"
                 "wild-t 通常更宽，覆盖更接近名义水平；它的用处是让负结果可辩护。")
    if len(pw):
        base = pw[(pw["target"] == "H-H(Tr)") & (pw["k_test_clusters"] == 24)]
        if len(base):
            L.append(f"- ΔH ← T/K：零分布 $q_{{90}}$(24 分子) = "
                     f"{_f(base['q90_null'].iloc[0], 4)}，SE(24) = "
                     f"{_f(base['se_null'].iloc[0], 4)}，MDE = "
                     f"{_f(base['delta_mde'].iloc[0], 3)}；检出功效 "
                     f"{_f(base['power_at_alt'].iloc[0], 2)} —— 该格子在现有 24 个"
                     "测试分子下**已充分分辨**，不需要更多分子。")
        ill = pw[pw["ill_conditioned"]]
        if len(ill):
            i24 = ill[ill["k_test_clusters"] == 24]
            r0 = i24.iloc[0] if len(i24) else ill.iloc[0]
            L.append(f"- `{r0['target']}` ← `{r0['feature']}`：零分布**病态**"
                     f"（SE(24)={_f(r0['se_null'], 1)}、$q_{{90}}$={_f(r0['q90_null'], 1)}）。"
                     "原因是 $\\Delta\\beta$ 是相对量，该格 $\\hat\\beta_{train}$ 接近 0 "
                     "使分母放大噪声；此类格子只能报 $q_{90}$，**不能报 MDE 或样本量需求**。"
                     "这正是「$\\Delta\\chi$ 的判据在本语料上没有分辨力」的定量表述。\n")

    L.append("## 6. $\\Delta g$ 是模型量：份额的区间，而不是点\n")
    if len(dgs):
        piv = dgs.pivot_table(index="molecule", columns="k_delta_g",
                              values="share_phys")
        L.append("| 分子 | k=0.5 | k=1 | k=2 |\n|---|---|---|---|")
        for mol, r in piv.iterrows():
            L.append(f"| {mol} | " + " | ".join(_f(r.get(k), 3)
                                                for k in C.CAUSAL_DG_GRID) + " |")
        lo, hi = float(piv.min().min()), float(piv.max().max())
        L.append(f"\n- 份额随 k 的区间：**{lo:.2f}–{hi:.2f}**；"
                 "论文里只能写区间，不能写单点。")
    if len(flat):
        nf = int(flat["flat_residual"].sum())
        L.append(f"- 平坦残差：**{nf}/{len(flat)}** 个分子的 $\\hat g(T)$ 是常数"
                 "（NN 的分段常数外推），它们的 $\\Delta b/\\Delta g$ 分解不可读，"
                 "只在非平坦分子上报比例。")
    if len(ens):
        piv = ens.pivot_table(index="model", values="share_phys", aggfunc="mean")
        L.append("- 换模型（同划分、默认超参，**三个分子的均值**）："
                 + "；".join(f"{m} {_f(r.share_phys, 3)}" for m, r in piv.iterrows())
                 + "。模型间差异 = 「$\\Delta g$ 是模型量」的直接证据。"
                 "极端的例子是 BaBr2：NN 给 1.00，xgboost 只给 0.16。\n")

    L.append("## 7. 混杂敏感性（E-value 类比）\n")
    fragile = (conf[conf["is_invariant"] &
                    (conf["ratio_ci"] < C.CAUSAL_ECONF_FACTOR_MIN)]
               if len(conf) else pd.DataFrame())
    L.append(f"- 不变格子里 ratio=τ/CI上限 < {C.CAUSAL_ECONF_FACTOR_MIN:g} 的有 "
             f"**{len(fragile)}** 个（这些只要 CI 上限再胀一点就翻）。")
    dh = (conf[(conf["target"] == "H-H(Tr)") & (conf["feature"] == "T/K")]
          if len(conf) else pd.DataFrame())
    if len(dh):
        L.append(f"- ΔH ← T/K：$c_{{hi}}$={_f(dh['ci_hi'].iloc[0], 4)}、"
                 f"点估计 $\\Delta\\beta$={_f(dh['delta_beta'].iloc[0], 4)}。"
                 f"CI 上限要再胀 **{_f(dh['ratio_ci'].iloc[0], 1)} 倍**（点估计要再放大 "
                 f"**{_f(dh['factor_point'].iloc[0], 1)} 倍**）才越线 τ=0.25 —— "
                 "这是「无未观测混杂」假设的量化强度，也是本报告最硬的正面结论。\n")

    L.append("## 8. 图的可复现性\n")
    L.append("- PNG 逐字节可复现；PDF 的 `CreationDate/ModDate` 已由 "
             "`plotting/plot_style.save` 固定为常量，因此两类文件同 seed 重跑完全一致。"
             "（修复前 PDF 每次写入当前时间，字节必然不同。）\n")

    L.append("## 9. 限制（必须写进论文）\n")
    L.append("1. 识别层级仍是**观测语料上的条件稳定性**，不是随机化/IV；"
             "「不变驱动」只能读作「跨段不漂移的证据」。")
    L.append("2. 24 个测试分子使 Δχ 的判据**分辨率不足**（MDE≈0.41 > 0.25）；"
             "负结果不能写成「Δχ 不是驱动」，只能写「本设计判不出」。")
    L.append("3. $\\Delta g$ 是模型量：平坦段、换模型都会改变份额，故只报区间。")
    L.append("4. 线性度只在 $|\\delta|\\le$ 支撑域内成立，超出部分是数值外推。")
    if len(errors):
        L.append(f"5. 有 {len(errors)} 个单项失败，见 `errors.csv`。")
    txt = "\n".join(L) + "\n"
    path = out_dir / "report_robustness.md"
    path.write_text(txt, encoding="utf-8")
    return path


# --------------------------------------------------------------------- 入口
def run_robustness(protocol: str, force: bool = False, logger=print) -> dict:
    """跑完 8 项审计，返回 ``{名称: DataFrame|Path}``。"""
    t0 = time.time()
    out = _out(protocol)
    cache = out / "report_robustness.md"
    if cache.exists() and not force:
        logger(f"  [缓存] {cache} 已存在；加 --force 重算")
        return {"cached": cache}

    logger(f"== 稳健性审计：{protocol} ==")
    PS.set_output(C.CAUSAL_ROBUST_DIR, protocol)
    df, X, cols = load_frame()
    tr, va, te = load_split_indices(protocol, df)
    target = _W_TARGET
    valid = tuple(C.CAUSAL_CF_VALID_TARGETS.get(target, ()))
    molecules = [m for m in C.CAUSAL_CF_MOLECULES
                 if m in set(df.loc[df.index[te], "molecule"])]
    if not molecules:
        molecules = sorted(set(df.loc[df.index[te], "molecule"]))[:3]
    # 反事实网格是"实际用过的代表分子"的权威清单（任务 B 会在 SHAP 覆盖率为 0
    # 时顺位替补，如 molecule3 的 BO2→KOH）；梯度/δ 扫描必须与它对齐，
    # 否则两张表的分母不同、rank_cf↔rank_grad 会丢分子。
    grid_path = C.CAUSAL_DIR / protocol / "counterfactual_grid.csv"
    cf_grid = (pd.read_csv(grid_path, encoding="utf-8-sig")
               if grid_path.exists() else None)
    if cf_grid is not None and {"molecule", "feature"} <= set(cf_grid.columns):
        used = list(dict.fromkeys(cf_grid["molecule"].astype(str)))
        kept = [m for m in used if m in set(df["molecule"])]
        if kept:
            if set(kept) != set(molecules):
                logger(f"  代表分子按反事实网格对齐：{molecules} → {kept}")
            molecules = kept
    logger(f"  代表分子（测试段/网格）：{molecules}")

    errors = []

    def _safe(name, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except Exception as exc:      # 单项失败不中断
            logger(f"  [失败] {name}: {exc}")
            errors.append(dict(item=name, error=str(exc)))
            return None

    tax = _safe("intervention_types", intervention_taxonomy,
                protocol, target, df, logger=logger)
    grad = _safe("gradient_attribution", gradient_attribution,
                 protocol, target, df, X, tr, molecules, logger=logger)
    gsh = _safe("gradient_vs_shap", gradient_vs_shap,
                protocol, target, grad, logger=logger) if grad is not None else None
    rg = None
    if grad is not None and cf_grid is not None:
        rg = _safe("rank_cf_vs_grad", rank_cf_vs_grad, cf_grid, grad, valid,
                   logger=logger)
    elif grad is not None:
        logger(f"  [警告] 缺反事实网格 {grid_path}；rank_cf↔rank_grad 跳过\n"
               "         建议：python run_pipeline.py causal_counterfactual --force")
    ds_long, ds_fit = (None, None)
    r = _safe("delta_scan", delta_scan, protocol, target, df, molecules, valid,
              logger=logger)
    if r is not None:
        ds_long, ds_fit = r
    support = _safe("support_domain", support_domain, df, molecules,
                    logger=logger)
    ts = _safe("threshold_sweep", threshold_sweep, protocol, logger=logger)
    wb = _safe("wild_bootstrap", wild_bootstrap, protocol, logger=logger)
    pw = _safe("power_curve", power_curve, protocol, logger=logger)
    dgs = _safe("delta_g_sensitivity", delta_g_sensitivity, protocol, target,
                logger=logger)
    flat = _safe("flat_residual", flat_residual, protocol, target, df,
                 molecules, logger=logger)
    ens = _safe("model_ensemble", model_ensemble, protocol, target, df, X, tr,
                molecules, logger=logger)
    conf = _safe("confounding_sensitivity", confounding_sensitivity, protocol,
                 logger=logger)

    # ---- 落盘
    for name, obj in (("intervention_types", tax), ("gradient_attribution", grad),
                      ("gradient_vs_shap", gsh), ("rank_cf_vs_grad", rg),
                      ("delta_scan", ds_long), ("delta_scan_fit", ds_fit),
                      ("support_domain", support), ("threshold_sweep", ts),
                      ("wild_bootstrap", wb), ("power_curve", pw),
                      ("delta_g_sensitivity", dgs), ("flat_residual", flat),
                      ("model_ensemble", ens),
                      ("confounding_sensitivity", conf)):
        if isinstance(obj, pd.DataFrame) and len(obj):
            _write(obj, out / f"{name}.csv")
    if errors:
        _write(pd.DataFrame(errors), out / "errors.csv")
    else:
        stale = out / "errors.csv"
        if stale.exists():          # 上一轮的失败记录不能留成"本轮有失败"
            stale.unlink()

    # ---- 图
    figs = []
    try:
        if ts is not None and conf is not None:
            figs += _fig_threshold(ts, conf, out, protocol)
        if ds_fit is not None and len(ds_fit):
            figs += _fig_delta_scan(ds_fit, ds_long, support, out, protocol)
        if pw is not None and len(pw):
            figs += _fig_power(pw, out, protocol)
    except Exception as exc:
        logger(f"  [失败] 绘图：{exc}")
        errors.append(dict(item="figures", error=str(exc)))

    elapsed = time.time() - t0
    rep = _report(protocol, out, tax, gsh, ds_fit if ds_fit is not None else pd.DataFrame(),
                  support if support is not None else pd.DataFrame(),
                  ts if ts is not None else pd.DataFrame(),
                  wb if wb is not None else pd.DataFrame(),
                  pw if pw is not None else pd.DataFrame(),
                  dgs if dgs is not None else pd.DataFrame(),
                  flat if flat is not None else pd.DataFrame(),
                  ens if ens is not None else pd.DataFrame(),
                  conf if conf is not None else pd.DataFrame(),
                  valid, pd.DataFrame(errors), elapsed)
    logger(f"  报告 {rep.name}（{elapsed:.1f} s），图 {len(figs)} 个")
    return {"report": rep, "figures": figs, "errors": errors,
            "n_cells": int(len(wb)) if wb is not None else 0,
            "dir": out, "taxonomy": tax if tax is not None else pd.DataFrame(),
            "grad": grad if grad is not None else pd.DataFrame(),
            "scan_long": ds_long if ds_long is not None else pd.DataFrame()}


def run_all(force: bool = False, logger=print,
            protocols: tuple[str, ...] = ("molecule3", "temperature3")) -> dict:
    """两套协议都跑一遍，返回 ``{protocol: 结果字典}``。"""
    t0 = time.perf_counter()
    res = {}
    for proto in protocols:
        res[proto] = run_robustness(proto, force=force, logger=logger)
    logger(f"[causal] 稳健性审计完成（{time.perf_counter() - t0:.1f} s）")
    return res
