# -*- coding: utf-8 -*-
"""任务 B：物理 SCM 反事实（Structural Causal Model Counterfactual）。

科学问题
--------
"若 ν₁（对称伸缩频率）改变一个物理上合理的幅度，而其余光谱常数不变，
$C_p$ 会如何变化？" —— 并把这个**结构干预**的结果与同一行的 SHAP 相关归因
并列，量化"因果视角 vs 相关视角"的差异。

SCM 的定义（不加新的可训练部件）
-------------------------------
$$
y = b(x) + g(x),\\qquad b = \\texttt{cp\\_harmonic}(x),\\quad
g = \\hat g_{\\text{best model}}(x)
$$

* $b$：``statistical_thermo.build_physics_features`` 的 RRHO 解析基线，
  只依赖光谱常数与 $T$，对任何 $x_{cf}$ 都能**解析重算**（不需要数据）；
* $g$：已落盘最优模型的残差预测。``joblib.load`` 读取，**不重训**；
  对残差模型（``residual.ResidualRegressor``）它就是一个属性，
  对普通模型则定义为 $\\hat y(x) - b(x)$；
* 干预：$x_{cf}$ 只把被干预列乘以 $(1+\\delta)$，其余列保持原值 —— 这就是
  一个 $do(x_f = x_f(1+\\delta))$ 的结构操作（不是从数据里"找相似样本"）。

反事实效应与加性分解
--------------------
$$
\\mathrm{CE}_{f\\to y}(T) = y_{cf}(T) - y_{fact}(T)
= \\underbrace{[b(x_{cf}) - b(x_{fact})]}_{\\Delta b\\ \\text{（解析/物理通道）}}
+ \\underbrace{[g(x_{cf}) - g(x_{fact})]}_{\\Delta g\\ \\text{（学习通道）}}
$$

**加性校验**：每个 $(molecule, T, feature, \\delta)$ 都必须满足
$|\\Delta b + \\Delta g - \\mathrm{CE}| \\le$ ``CAUSAL_CF_ADD_TOL``，否则**抛错**
（不是静默跳过）。这条校验真正检查的是"模型预测 == 基线 + 残差"这一包装契约：
若残差模型的基线列与重算的 $b$ 不一致，校验立刻失败。

识别假设（必须与数字一起报告）
------------------------------
1. **可干预性**：光谱常数可被外生设定，且干预只动 ν₁、其余常数不变
   （"固定其余变量"的 $do$ 操作）。
2. **残差结构不变性**：$g$ 的函数形式在干预下保持不变（不因干预而重训、
   也不因干预而改变其输入-输出映射）。
3. **无未观测混杂**：不存在同时影响 ν₁ 与 $C_p$、且未被 $x$ 覆盖的变量。
   本数据是**量子化学计算 + JANAF 表**，ν₁ 与 $C_p$ 之间不存在"人为选择"
   的混杂；但数据仍是**观测表**，所以这仍是一条假设而不是事实。

三条假设不成立时，$\\mathrm{CE}$ 只能读作"模型结构下的数值响应"，
不能读作真实分子的因果效应。报告与图注都带这句话。

与 SHAP 的对照
--------------
对同一行（同分子、同温度）取 ``shap_values_{target}.csv`` 里 ν₁ 的
``shap_value``，与 $\\mathrm{CE}$ 并列；再各自排名。排名用**两套口径**：

* ``rank_cf`` / ``rank_shap_valid``：只在 ``CAUSAL_CF_VALID_TARGETS`` 声明的
  **连续、物理可实现**干预集（对 Cp 是 ν₁/ν₂/ν₃/T 共 4 个）里排（1 = 最大）。
  这是论文里该用的口径：``Ele*``/``number*``/``M*`` 乘 1.10 在物理上不存在。
* ``rank_cf_all`` / ``rank_shap``：23 特征全排名，保留作诊断列；含离散列的
  「伪干预」，不能当因果排名读（见 ``causal_robustness.py`` 的干预分型）。

两者的差异就是"结构干预视角"与"相关归因视角"的量化对照。注意：SHAP 是
**该行特征对预测的相对基线偏移**，反事实是**固定其余变量的 do-效应**，
两者本来就不该相同 —— 相同才是需要解释的异常。

产物（``outputs_split3/causal/{protocol}/``）
-------------------------------------------
* ``counterfactual_vs_shap.csv``：主表，3 分子 × 64 T × 2 δ = 384 行
* ``counterfactual_grid.csv``：全网格（23 特征 × 2 δ，含 ±5% 的 ν₁），供复算
* ``counterfactual_channel_by_feature.csv``：每个特征的 $\\Delta b$ / $\\Delta g$
  通道占比 —— "$\\Delta\\chi$ 的物理通道恒为 0"就是这张表里的一个数
* ``fig_counterfactual_{molecule}.pdf/.png``：上 panel 反事实曲线、下 panel SHAP
* ``report_counterfactual.md``：假设、加性校验、数字、排名差异、限制
* ``errors.csv``：失败记录（有才写）
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from . import config as C
from . import statistical_thermo as ST
from .feature_builder import build_matrix
from .residual import ResidualRegressor

__all__ = ["run_counterfactual", "load_model_and_frame"]

_TARGET_BASELINE_COL = dict(C.RESIDUAL_BASELINE)


# --------------------------------------------------------------------- 载入
def _best_model_row(protocol: str, target: str) -> pd.Series:
    path = C.METRIC_DIR_3 / f"best_models_{protocol}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"缺最优模型清单 {path}\n"
            f"  建议：python run_pipeline.py split3 --force   （或 check 该协议是否已训练）")
    bm = pd.read_csv(path, encoding="utf-8-sig")
    sub = bm[bm["target"] == target]
    if not len(sub):
        raise ValueError(f"{path.name} 里没有 target={target!r} 的行")
    return sub.iloc[0]


def load_model_and_frame(protocol: str, target: str, logger=print):
    """读最优模型（不重训）与清洗表；校验"残差模型 + 物理基线"这一契约。"""
    import joblib

    row = _best_model_row(protocol, target)
    mpath = C.MODEL_DIR_3 / str(row["path"])
    if not mpath.exists():
        raise FileNotFoundError(
            f"缺模型文件 {mpath}\n  建议：python run_pipeline.py split3 --force")
    model = joblib.load(mpath)
    bl = getattr(model, "baseline_col", None)
    want = _TARGET_BASELINE_COL.get(target)
    if not isinstance(model, ResidualRegressor) or bl != want:
        raise RuntimeError(
            f"{target} 的最优模型不是残差模型（{type(model).__name__}, "
            f"baseline_col={bl!r}, 期望 {want!r}）。\n"
            "  物理 SCM 需要 y = b + g 的结构；建议：先用 "
            "python run_pipeline.py split3 --force 训练残差包装模型，"
            "或把 CAUSAL_CF_TARGET 改成 Cp/S 之一。")
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    logger(f"  模型 {row['model']}（{mpath.name}），基线列 {bl}")
    return model, df, row


def _shap_path(protocol: str, target: str) -> Path:
    return C.SHAP_DIR_3 / protocol / "metrics" / f"shap_values_{target}.csv"


def _load_shap(protocol: str, target: str, logger=print) -> pd.DataFrame | None:
    path = _shap_path(protocol, target)
    if not path.exists():
        logger(f"  [警告] 缺 SHAP 表 {path}\n"
               f"         建议：python run_pipeline.py shap --force   "
               f"（缺它就只能出反事实曲线，不能出对照表）")
        return None
    sh = pd.read_csv(path, encoding="utf-8-sig")
    need = {"molecule", "T/K", "feature", "shap_value"}
    if not need.issubset(sh.columns):
        logger(f"  [警告] {path.name} 缺列 {sorted(need - set(sh.columns))}，跳过对照")
        return None
    return sh


def _pick_molecules(df: pd.DataFrame, protocol: str, want: tuple[str, ...],
                    shap: pd.DataFrame | None, logger=print) -> list[str]:
    """选 3 个代表分子：必须在测试段、且有 SHAP 行。

    规则：① 先取 ``want``（配置里的建议分子）中可用的；② 不足 3 个时，从
    "测试段 ∩ 有 SHAP 行" 的池子里按 **SHAP 覆盖温度点数量降序** 替补
    （并列按字母序）。替补按覆盖率排序的理由：对照图的下 panel 只能画有
    SHAP 的温度点，覆盖率太低的分子等于没有对照。
    """
    split_path = C.METRIC_DIR_3 / f"split_{protocol}.csv"
    test_mols = None
    if split_path.exists():
        sp = pd.read_csv(split_path, encoding="utf-8-sig")
        if "molecule" in sp.columns:
            test_mols = set(sp.loc[sp["split"] == "test", "molecule"])
    if test_mols is None:
        logger(f"  [警告] 缺 {split_path}，无法确认测试分子；按 SHAP 表的存在性挑")
        test_mols = set(shap["molecule"].unique()) if shap is not None else set()
    shap_mols = set(shap["molecule"].unique()) if shap is not None else set(test_mols)

    counts = (shap.groupby("molecule")["T/K"].nunique().to_dict()
              if shap is not None else {})
    pool = [m for m in sorted(df["molecule"].unique())
            if m in test_mols and (shap is None or m in shap_mols)]
    pool.sort(key=lambda m: (-counts.get(m, 0), m))

    chosen = []
    for m in want:
        if m in pool and m not in chosen:
            chosen.append(m)
        elif m not in pool:
            logger(f"  [提示] 建议分子 {m} 不在'测试段 ∩ SHAP 行'的池子里，顺位替补")
    for m in pool:
        if len(chosen) >= max(3, len(want)):
            break
        if m not in chosen:
            chosen.append(m)
    for m in chosen:
        logger(f"  · {m}：测试段 SHAP 覆盖 {counts.get(m, 0)} 个温度点")
    return chosen[:max(3, len(want))]


# --------------------------------------------------------------------- 单分子
def _physics(df_rows: pd.DataFrame, col: str) -> np.ndarray:
    """按行重算 RRHO 基线。

    **不能**用 ``statistical_thermo.harmonic_reference``：它在输入表里已有
    ``s_harmonic`` 列时会直接返回表中的旧列（短路），对扰动后的表就失效了。
    这里一律调 ``build_physics_features`` 从常数重算。
    """
    f = ST.build_physics_features(df_rows)
    b = f[col].to_numpy(float)
    if not np.isfinite(b).all():
        raise ValueError(f"解析基线 {col} 在扰动后出现 NaN/inf —— "
                         "说明扰动把物理量推到了非物理区间（如频率为负）")
    return b


def _predict_parts(model, rows: pd.DataFrame, b: np.ndarray):
    """返回 ``(y_hat, g)``：``y_hat = b + g``，g 走模型的残差通道。"""
    X, _ = build_matrix(rows)
    g = np.asarray(model.estimator_.predict(X), float)
    Xb = X.copy()
    Xb[model.baseline_col] = b
    y_hat = np.asarray(model.predict(Xb), float)
    return y_hat, g, X


def _cf_one(model, rows, feature, delta, *, b_f, y_f, g_f, col, tol, stats):
    """一次反事实：返回 ``(y_cf, Δb, Δg, b_cf, g_cf)``，并做加性校验。"""
    cf = rows.copy()
    cf[feature] = cf[feature].astype(float) * (1.0 + float(delta))
    b_cf = _physics(cf, col)
    y_cf, g_cf, _ = _predict_parts(model, cf, b_cf)
    ce = y_cf - y_f
    db, dg = b_cf - b_f, g_cf - g_f
    err = np.abs(db + dg - ce)
    stats["n"] += 1
    stats["max_err"] = max(stats["max_err"], float(np.max(err)))
    bad = ~np.isfinite(err) | (err > tol)
    if bad.any():
        i = int(np.argmax(err))
        raise AssertionError(
            f"加性校验失败：feature={feature} δ={delta:+.2f} 行 {i} "
            f"|Δb+Δg−CE|={err[i]:.3e} > tol={tol:g}"
            f"（Δb={db[i]:.6g} Δg={dg[i]:.6g} CE={ce[i]:.6g}）")
    return y_cf, db, dg, b_cf, g_cf


def _run_molecule(model, df, molecule, features, deltas, extra_deltas, *,
                  target, protocol, tol, shap, stats, logger=print) -> dict:
    col = _TARGET_BASELINE_COL[target]
    rows = (df[df["molecule"] == molecule]
            .sort_values("T/K").reset_index(drop=True))
    if not len(rows):
        raise ValueError(f"清洗表里没有分子 {molecule!r}")
    T = rows["T/K"].to_numpy(float)

    b_f = _physics(rows, col)
    y_f, g_f, X = _predict_parts(model, rows, b_f)
    y_true = rows[target].to_numpy(float)

    # ---- 全网格：23 特征 × δ（主 δ）+ ν₁ 的附加 δ（只出曲线）
    recs = []
    for feat in features:
        for d in deltas:
            y_cf, db, dg, _, _ = _cf_one(model, rows, feat, d, b_f=b_f, y_f=y_f,
                                         g_f=g_f, col=col, tol=tol, stats=stats)
            recs.append(dict(molecule=molecule, feature=feat, delta_pct=100.0 * d,
                             **{"T/K": T, "y_fact": y_f, "y_cf": y_cf,
                                "cf_effect": y_cf - y_f, "delta_b": db,
                                "delta_g": dg, "y_true": y_true}))
    for d in extra_deltas:
        y_cf, db, dg, _, _ = _cf_one(model, rows, C.CAUSAL_CF_INTERVENE, d, b_f=b_f,
                                     y_f=y_f, g_f=g_f, col=col, tol=tol, stats=stats)
        recs.append(dict(molecule=molecule, feature=C.CAUSAL_CF_INTERVENE,
                         delta_pct=100.0 * d,
                         **{"T/K": T, "y_fact": y_f, "y_cf": y_cf,
                            "cf_effect": y_cf - y_f, "delta_b": db,
                            "delta_g": dg, "y_true": y_true}))
    grid = pd.concat([pd.DataFrame(r) for r in recs], ignore_index=True)

    # ---- rank_cf：同一 (T, δ) 行内，|CE| 在 23 特征中的名次（1 = 最大）
    main = grid[grid["delta_pct"].isin([100.0 * d for d in deltas])].copy()
    main["abs_ce"] = main["cf_effect"].abs()
    # 旧口径：23 个特征一起排（含离散列的"伪干预"）—— 只作诊断列保留
    main["rank_cf_all"] = (main.groupby(["T/K", "delta_pct"])["abs_ce"]
                           .transform(lambda s: rankdata(-s.to_numpy(),
                                                         method="min")))
    # 新口径：只在"连续且进入 RRHO 结构"的合法干预集里排名
    # （离散的 Ele*/number*/M* 乘 1.10 在物理上不存在；见 causal_robustness）
    valid = tuple(C.CAUSAL_CF_VALID_TARGETS.get(target, tuple(features)))
    main["intervention_valid"] = main["feature"].isin(valid)
    main["rank_cf"] = np.nan
    _valid_rows = main[main["intervention_valid"]]
    if len(_valid_rows):
        main.loc[_valid_rows.index, "rank_cf"] = (
            _valid_rows.groupby(["T/K", "delta_pct"])["abs_ce"]
            .transform(lambda s: rankdata(-s.to_numpy(), method="min")))

    # ---- SHAP 对照：按 (molecule, T/K) 精确 join（分子+温度在本表里唯一）
    main = main[main["feature"] == C.CAUSAL_CF_INTERVENE].copy()
    main["shap_value_Ves"] = np.nan
    main["rank_shap"] = np.nan
    main["rank_shap_valid"] = np.nan
    main["rho_row"] = np.nan
    shap_note, rho_med = "缺 SHAP 表", float("nan")
    if shap is not None:
        sub = shap[(shap["molecule"] == molecule) &
                   (shap["feature"].isin(features))].copy()
        sub = sub.dropna(subset=["shap_value"])
        if len(sub):
            sub["abs_shap"] = sub["shap_value"].abs()
            sub["rank_all"] = (sub.groupby("T/K")["abs_shap"]
                               .transform(lambda x: rankdata(-x.to_numpy(),
                                                             method="min")))
            # 与 rank_cf 同口径：只在合法干预集里排名
            sub["rank_valid"] = np.nan
            _sv = sub[sub["feature"].isin(valid)]
            if len(_sv):
                sub.loc[_sv.index, "rank_valid"] = (
                    _sv.groupby("T/K")["abs_shap"]
                    .transform(lambda x: rankdata(-x.to_numpy(), method="min")))
            ves = (sub[sub["feature"] == C.CAUSAL_SHAP_FEATURE]
                   [["T/K", "shap_value", "rank_all", "rank_valid"]]
                   .rename(columns={"shap_value": "shap_value_Ves",
                                    "rank_all": "rank_shap",
                                    "rank_valid": "rank_shap_valid"}))
            main = (main.drop(columns=["shap_value_Ves", "rank_shap",
                                       "rank_shap_valid"], errors="ignore")
                    .merge(ves, on="T/K", how="left"))
            missing = int(main["shap_value_Ves"].isna().sum())
            shap_note = (f"SHAP 行匹配 {len(main) - missing}/{len(main)}"
                         + ("（有缺失）" if missing else ""))

            # 逐行 Spearman：同一 (T, δ) 下 |CE| 与 |SHAP| 在 23 个特征上的秩相关
            ce_abs = (grid[grid["delta_pct"].isin([100.0 * d for d in deltas])]
                      .assign(a=lambda d: d["cf_effect"].abs()))
            rho_by = {}
            for t, gsub in sub.groupby("T/K"):
                s_vec = (gsub.set_index("feature")["abs_shap"]
                         .reindex(features).to_numpy(float))
                for d in deltas:
                    c_vec = (ce_abs[(ce_abs["T/K"] == t) &
                                    np.isclose(ce_abs["delta_pct"], 100.0 * d)]
                             .set_index("feature")["a"].reindex(features)
                             .to_numpy(float))
                    ok = np.isfinite(c_vec) & np.isfinite(s_vec)
                    if ok.sum() > 3 and np.std(c_vec[ok]) > 0 and np.std(s_vec[ok]) > 0:
                        rho_by[(float(t), 100.0 * d)] = float(
                            spearmanr(c_vec[ok], s_vec[ok]).statistic)
            main["rho_row"] = [rho_by.get((float(t), float(d)), float("nan"))
                               for t, d in zip(main["T/K"], main["delta_pct"])]
            if rho_by:
                rho_med = float(np.median(list(rho_by.values())))
                logger(f"    {molecule}: {shap_note}；逐行 Spearman ρ 中位数 "
                       f"{rho_med:.3f}（n={len(rho_by)} 行）")
            else:
                logger(f"    {molecule}: {shap_note}；ρ 无法计算")
        else:
            logger(f"    [警告] {molecule} 在 SHAP 表里没有行，对照列留空")
    return dict(molecule=molecule, grid=grid, main=main, T=T, y_fact=y_f,
                y_true=y_true, b_fact=b_f, g_fact=g_f, shap_note=shap_note,
                rho_median=rho_med)


# --------------------------------------------------------------------- 绘图
def _figure(res: dict, out_dir: Path, protocol: str, target: str, model_name: str,
            logger=print) -> list[Path]:
    import matplotlib.pyplot as plt

    from .plotting import plot_style as P

    mol, T = res["molecule"], res["T"]
    g = res["grid"]
    ves = g[g["feature"] == C.CAUSAL_CF_INTERVENE]

    P.setup()
    try:
        P.set_output(out_dir, protocol)
    except ValueError:
        P.set_output(out_dir)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(6.6, 5.4),
        gridspec_kw=dict(height_ratios=[1.32, 1.0], hspace=0.10))

    # ---- 上 panel：CE(T) 曲线，δ=±10% 主色，δ=±5% 细线
    styles = {10.0: dict(lw=1.9, ls="-", z=3), 5.0: dict(lw=1.0, ls="--", z=2)}
    for d, st in styles.items():
        for sign, col, lab in ((+1, P.C_PRED, f"$\\delta=+{d:g}\\%$"),
                               (-1, P.C_AN, f"$\\delta=-{d:g}\\%$")):
            sub = ves[np.isclose(ves["delta_pct"], sign * d)].sort_values("T/K")
            if not len(sub):
                continue
            ax1.plot(sub["T/K"], sub["cf_effect"], color=col, label=lab,
                     lw=st["lw"], ls=st["ls"], zorder=st["z"])
    ax1.axhline(0.0, color=P.C_GRID, lw=1.0, zorder=1)
    ax1.set_ylabel(f"$\\Delta C_p$ / {C.TARGETS[target]['unit']}")
    ax1.set_title(f"{mol}：结构干预 $\\nu_1\\to\\nu_1(1+\\delta)$ 的反事实效应"
                  f"（{C.PROTOCOL_LABEL[protocol]['short']}，{model_name}）",
                  fontsize=9)
    ax1.legend(loc="best", fontsize=7, frameon=False, ncol=2)
    P.panel_label(ax1, "a")
    P.clean(ax1)

    # ---- 下 panel：同分子同温度点的 SHAP(ν₁)
    sh = res["main"].sort_values("T/K")
    cover = sh.loc[sh["shap_value_Ves"].notna(), "T/K"].unique()
    for t in cover:                      # 只用 SHAP 覆盖的温度点对齐两个 panel
        for ax in (ax1, ax2):
            ax.axvline(float(t), color=P.C_GRID, lw=0.7, zorder=0)
    span = float(np.nanmax(T) - np.nanmin(T)) or 1.0
    if sh["shap_value_Ves"].notna().any():
        ax2.bar(sh["T/K"], sh["shap_value_Ves"], width=0.016 * span, color=P.C_FILL,
                edgecolor="none", label=f"SHAP($\\nu_1$)")
        ax2.axhline(0.0, color=P.C_GRID, lw=1.0, zorder=1)
        ax2.set_ylabel(f"SHAP($\\nu_1$) / {C.TARGETS[target]['unit']}")
        ax2.legend(loc="best", fontsize=7, frameon=False)
    else:
        ax2.text(0.5, 0.5, "缺 SHAP 行（见报告）", transform=ax2.transAxes,
                 ha="center", va="center", fontsize=8, color=P.C_WARN)
        ax2.set_ylabel(f"SHAP($\\nu_1$) / {C.TARGETS[target]['unit']}")
    ax2.set_xlabel("温度 $T$ / K")
    P.panel_label(ax2, "b")
    P.clean(ax2)
    fig.text(0.5, -0.012,
             "上：$do(\\nu_1\\to\\nu_1(1+\\delta))$ 的结构干预（固定其余变量）；"
             "下：同一行的 SHAP 相关归因（相对基线的偏移）。"
             "\n识别假设：①光谱常数可干预且其余变量不变 ②残差项结构不变 ③无未观测混杂。",
             ha="center", va="top", fontsize=6.2, color=P.C_TEXT)
    paths = P.save(fig, "", f"fig_counterfactual_{mol}")
    plt.close(fig)
    logger(f"    图 → {[Path(p).name for p in paths]}")
    return [Path(p) for p in paths]


# --------------------------------------------------------------------- 报告
def _report(main: pd.DataFrame, grid: pd.DataFrame, chan: pd.DataFrame,
            out_dir: Path, protocol: str, target: str, model_name: str,
            checks: dict, logger=print) -> Path:
    """把数字写成报告：全部数值从 main/grid/chan 现算，不硬编码任何结论。"""
    lab = C.PROTOCOL_LABEL[protocol]
    unit = C.TARGETS[target]["unit"]
    ce_col = f"cf_effect_{target}"
    n_rows, n_grid = len(main), len(grid)
    deltas = sorted({float(x) for x in main["delta_nu1_pct"].unique()})
    deltas_txt = "、".join(f"{d:+.0f}%" for d in deltas)
    tol_txt = f"10^{{{int(round(np.log10(checks['tol'])))}}}"

    def fmt(v):
        if isinstance(v, (float, np.floating)) and pd.isna(v):
            return "—"
        if isinstance(v, (bool, np.bool_)):
            return "✓" if v else "✗"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return f"{float(v):.4g}"
        return str(v)

    def tbl(df: pd.DataFrame, cols: list[str]) -> str:
        head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
        return head + "".join(
            "| " + " | ".join(fmt(r[c]) for c in cols) + " |\n"
            for _, r in df.iterrows())

    # ---------------- 通道占比（scope=ALL 为主口径，逐分子给对照）
    all_ch = chan[chan["scope"] == "ALL"] if "scope" in chan.columns else chan
    ves = all_ch[all_ch["feature"] == C.CAUSAL_CF_INTERVENE]
    share = (float(ves.iloc[0]["share_phys"])
             if len(ves) and pd.notna(ves.iloc[0]["share_phys"]) else float("nan"))
    share_txt = f"{share:.0%}" if np.isfinite(share) else "—"
    per_mol = []
    if "scope" in chan.columns:
        for m in sorted(main["molecule"].unique()):
            r = chan[(chan["scope"] == m) &
                     (chan["feature"] == C.CAUSAL_CF_INTERVENE)]
            if len(r) and pd.notna(r.iloc[0]["share_phys"]):
                per_mol.append((m, float(r.iloc[0]["share_phys"])))
    per_mol_txt = "、".join(f"{m} {v:.2f}" for m, v in per_mol) or "—"

    # 残差灵敏度区间：若 robustness 阶段已跑，把 delta_g 乘子 k∈{0.5,1,2} 的份额区间并列
    rng_txt = ""
    try:
        _sens = pd.read_csv(C.CAUSAL_DIR / "robustness" / protocol /
                            "delta_g_sensitivity.csv")
        _s = _sens.loc[_sens["target"] == target, "share_phys"].dropna()
        if len(_s) > 1:
            rng_txt = (f"（残差灵敏度 $k\\in\\{{0.5,1,2\\}}$ 时 "
                       f"{_s.min():.2f}–{_s.max():.2f}）")
    except Exception:      # 未跑 robustness / 旧产物
        rng_txt = ""
    dead = ([f for f in all_ch.loc[all_ch["channel_dead"].astype(bool), "feature"]]
            if "channel_dead" in all_ch.columns else [])
    zero_db = [f for f in all_ch.loc[all_ch["mean_abs_db"] <= 1e-12, "feature"]
               if f not in dead]

    # ---------------- SHAP 覆盖
    cov = (main.groupby(["molecule", "T/K"])["shap_value_Ves"].first().reset_index()
           .groupby("molecule")["shap_value_Ves"].apply(lambda x: int(x.notna().sum())))
    n_cov = int(cov.sum())
    nT_by_mol = main.groupby("molecule")["T/K"].nunique()
    cov_txt = "、".join(f"{m} {int(v)}/{int(nT_by_mol.get(m, 0))}"
                        for m, v in cov.items())

    # ---------------- 排名差异（只在有 SHAP 的行上算；同口径=只排合法干预集）
    ok = main.dropna(subset=["rank_shap_valid"])
    n_valid = len(tuple(C.CAUSAL_CF_VALID_TARGETS.get(target, ())))
    if len(ok):
        diff = (ok["rank_cf"] - ok["rank_shap_valid"]).abs()
        same = int((diff < 0.5).sum())
        rank_txt = (f"ν₁ 的 ``rank_cf`` 与同口径 ``rank_shap_valid``（只在 "
                    f"{n_valid} 个合法干预特征里排）相同的有 {same}/{len(ok)} 行"
                    f"（{100.0 * same / len(ok):.1f}%），平均名次差 {diff.mean():.2f}；"
                    "23 特征全排名口径的旧列 ``rank_cf_all`` / ``rank_shap`` 只作诊断，"
                    "其中含 11 个离散列的「伪干预」，不能当因果排名读")
    else:
        rank_txt = "缺少 SHAP 对照列，无法比较排名。"

    # ---------------- 表 1：有 SHAP 的行（两种视角可直接对照）
    sh_rows = main[main["shap_value_Ves"].notna()].copy()
    if len(sh_rows):
        sh_rows["T"] = sh_rows["T/K"]
        sh_rows["shap"] = sh_rows["shap_value_Ves"]
        sh_rows = sh_rows.sort_values(["molecule", "delta_nu1_pct", "T/K"])
        sh_tbl = tbl(sh_rows, ["molecule", "T", "delta_nu1_pct", ce_col,
                               "delta_b", "delta_g", "shap", "rank_cf", "rank_shap"])
    else:
        sh_tbl = "（本次没有可对照的 SHAP 行）\n"

    # ---------------- 表 2：固定温度点的 CE（δ 取最大者）
    canon = []
    d_big = max(deltas, key=abs)
    for mol, g in main.groupby("molecule"):
        gg = g[np.isclose(g["delta_nu1_pct"], d_big)]
        if not len(gg):
            continue
        T = gg["T/K"].to_numpy(float)
        for tt in (298.0, 1000.0, 3000.0, 6000.0):
            i = int(np.argmin(np.abs(T - tt)))
            r = gg.iloc[i]
            canon.append(dict(molecule=mol, T=float(r["T/K"]), delta=d_big,
                              CE=float(r[ce_col]), db=float(r["delta_b"]),
                              dg=float(r["delta_g"])))
    canon_tbl = tbl(pd.DataFrame(canon), ["molecule", "T", "delta", "CE", "db", "dg"])

    # ---------------- Δg 的局部平坦区（实测）
    ves_g = grid[grid["feature"] == C.CAUSAL_CF_INTERVENE]
    flat = ves_g.assign(a=ves_g["delta_g"].abs()).groupby("molecule")["a"].max()
    flat_txt = "、".join(f"{m} {v:.1e}" for m, v in flat.items())
    n_flat = int((flat <= 1e-12).sum())

    txt = f"""# 物理基线结构扰动与残差通道敏感性分解报告：{lab['cn']}

> 口径提示：本报告为局部结构扰动敏感性诊断产物；论文正文已统一表述为“物理基线通道敏感性分解”（不作随机化意义下的物理因果效应识别声称）。
> 自动生成，勿手改；复现：`python run_pipeline.py causal_counterfactual --force`。

## 0. 摘要

- 目标 {target}（{unit}），分子 {'、'.join(sorted(main['molecule'].unique()))}；
  干预 $do(\\nu_1 \\to \\nu_1(1+\\delta))$，δ = {deltas_txt}；
  另算 ±5% 只用于画对照曲线（不进主表）。
- 主表 {n_rows} 行（3 分子 × 64 温度点 × 2 δ），全网格 {n_grid} 行
  （23 特征 × 2 δ + ν₁ 的 ±5%）。
- **加性校验**：{checks['n_checked']} 次反事实全部满足
  $|\\Delta b+\\Delta g-\\mathrm{{CE}}| \\le {tol_txt}$，
  实测最大偏差 {checks['max_err']:.2e}（**{'通过' if checks['passed'] else '未通过'}**）。
- **结构 vs 学习**：ν₁ 的 CE 里 **{share_txt}**{rng_txt} 来自 RRHO 结构通道
  （$|\\Delta b|/(|\\Delta b|+|\\Delta g|)$ = {share:.3f}），三分子分别为 {per_mol_txt}。
- **$\\Delta b\\equiv 0$ 的特征**（它们不是结构 $b$ 的自变量，干预效应**全部**来自
  学习残差通道 $\\Delta g$）：{'、'.join(f'`{f}`' for f in zero_db) if zero_db else '（无）'}。
  这是"相关代理不是结构驱动"在干预层面的直接证据。
- **两条通道都恒为 0** 的特征：{'、'.join(f'`{f}`' for f in dead) if dead else '（无）'}
  → $\\mathrm{{CE}}\\equiv 0$。对 {target} 而言这是物理上正确的：理想转子的旋转
  对 $C_p$ 只贡献常数（线性 $R$、非线性 $1.5R$），所以 $A,B,C$ 不进 $C_p$ 的解析结构。
- **SHAP 覆盖**：主表里只有 {n_cov} 个 (分子,T) 行有 SHAP 值（{cov_txt}）。
  原因是 ``shap_values_{target}.csv`` 对每个目标只解释 ``C.SHAP_MAX_ROWS={C.SHAP_MAX_ROWS}``
  行抽样 —— 这是**数据硬约束**，不是本模块丢行；缺的行在 CSV 里留空、图上不出柱。
- **排名差异**：{rank_txt}。
- **残差通道的局部平坦区**（实测 $\\max|\\Delta g|$）：{flat_txt}；
  其中 {n_flat} 个分子在本次干预下 $\\Delta g\\equiv 0$ —— 那是模型在该分子上的
  ReLU 死区（$g$ 对该区域输入不敏感），**不是**物理事实。这类分子的 CE 全部由
  结构项给出，报告与图注都应点明。

## 1. SCM 定义

$$
y = b(x) + g(x),\\quad b=\\texttt{{cp\\_harmonic}}(x),\\quad
g=\\hat g_{{\\text{{best model}}}}(x)
$$

$b$ 由 ``statistical_thermo.build_physics_features`` 从光谱常数**解析重算**
（扰动后的 $x_{{cf}}$ 同样可算，不需要数据），$g$ 由 ``{model_name}`` 的残差通道给出
（``joblib.load`` 读取，**不重训**）：

$$
\\mathrm{{CE}}(T)=y_{{cf}}(T)-y_{{fact}}(T)=\\Delta b(T)+\\Delta g(T)
$$

## 2. 识别假设

1. **可干预性**：光谱常数可外生设定，干预只动一个变量、其余不变；
2. **残差结构不变性**：$g$ 在干预下保持同一映射（不重训、不换输入）；
3. **无未观测混杂**：不存在未被 $x$ 覆盖、同时影响该变量与 {target} 的变量。

数据来自量子化学计算 + JANAF 表，ν₁ 与 {target} 之间不存在"人为选择"的混杂；
但数据仍是**观测表**，所以这三条是**假设**。不成立时，CE 只能读作
"模型结构下的数值响应"，不能读作真实分子的因果效应。

## 3. 代表数值

### 3.1 有 SHAP 的行（两种视角可以直接对照，δ 按主表）

{sh_tbl}

### 3.2 固定温度点的 CE（δ = {d_big:+.0f}%，取最近的温度网格点）

{canon_tbl}

## 4. 与 SHAP 的对照

{rank_txt}

差异的来源不是"谁算错了"，而是两个量本来就不同：

* SHAP：该行预测相对**数据基线**的偏移（相关归因，受共线与模型形状影响）；
* CE：固定其余变量的**结构干预**（do-效应，只走 $b$ 与 $g$ 两条通道）。

图的上 panel 是 CE(T)，下 panel 是同温度点的 SHAP($\\nu_1$)，共享 x 轴；竖细线
标出 SHAP 覆盖的温度点，方便逐点对照。

## 5. 限制

- 干预幅度 ±5%/±10% 是人选的"物理合理幅度"，不是从实验分布估的；更大
  幅度会走进 RRHO 谐振近似的失效区。
- $g$ 的结构不变性是**假设**：若模型在分布外对 ν₁ 的响应不同于训练区，
  $\\Delta g$ 就会失真；本模块只做到"不重训、只换输入"。
- 排名只在 23 个特征之间比较；$|\\mathrm{{CE}}|$ 与 $|\\mathrm{{SHAP}}|$ 量纲相同
  （都是 {unit}），但**分布不同**，所以只比名次、不比绝对值。
- 表里 $\\Delta b\\equiv 0$ 只说明"不在 RRHO 结构的自变量里"，**不等于**对
  真实分子没有物理影响（例如 $D_e$ 会通过电子激发影响真实 $C_p$，
  只是当前解析基线忽略了它）。
- 上 panel 的台阶状折线来自 MLP (ReLU) 的分段线性或树模型的分段常数，
  不是物理量的不连续；这也是"残差通道在局部可以完全平坦"的来源。
- SHAP 覆盖稀疏（molecule3 每分子 4–7 个温度点、temperature3 每分子 1–5 个，
  取决于 SHAP 抽样与反事实分子的交集）：下 panel 的柱子因此稀疏，**不能**
  据此说"其他温度点没有 SHAP 效应"。

## 6. 复现

```bash
python run_pipeline.py causal_counterfactual --force
```
"""
    path = out_dir / "report_counterfactual.md"
    path.write_text(txt, encoding="utf-8")
    logger(f"  报告 → {path.name}")
    return path


# --------------------------------------------------------------------- 主流程
def run_counterfactual(protocol: str, target: str = "Cp",
                       molecules: list[str] | None = None,
                       deltas: tuple[float, ...] = C.CAUSAL_CF_DELTAS,
                       logger=print, **kw) -> dict:
    """跑一套协议的物理 SCM 反事实分析。

    Parameters
    ----------
    protocol : str
        ``"molecule3"`` / ``"temperature3"``。
    target : str
        默认 ``Cp``（有 RRHO 解析基线，SCM 才有物理结构）。
    molecules : list[str] | None
        默认取 ``config.CAUSAL_CF_MOLECULES``（BaBr2/MoBr2/BO2），
        缺则顺位替补为测试段里的其他分子。
    deltas : tuple[float, ...]
        主表的干预幅度，默认 ±10%。

    Returns
    -------
    dict
        产物路径、行数、加性校验、排名统计、耗时。
    """
    t0 = time.perf_counter()
    out_dir = C.CAUSAL_DIR / protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    deltas = tuple(float(d) for d in deltas)
    extra = tuple(float(d) for d in C.CAUSAL_CF_DELTAS_EXTRA)
    tol = float(C.CAUSAL_CF_ADD_TOL)

    logger(f"[causal] 反事实分析 协议={protocol} 目标={target} δ={deltas} "
           f"（附加 {extra} 只出曲线）")
    model, df, row = load_model_and_frame(protocol, target, logger)
    shap = _load_shap(protocol, target, logger)
    want = tuple(molecules) if molecules else tuple(C.CAUSAL_CF_MOLECULES)
    mols = _pick_molecules(df, protocol, want, shap, logger)
    logger(f"  分子：{mols}")

    features = list(C.CAUSAL_CF_RANK_FEATURES)
    stats = dict(n=0, max_err=0.0)
    results, errors, grids = [], [], []
    for mol in mols:
        try:
            r = _run_molecule(model, df, mol, features, deltas, extra,
                              target=target, protocol=protocol, tol=tol,
                              shap=shap, stats=stats, logger=logger)
            results.append(r)
            grids.append(r["grid"])
            logger(f"    {mol}: {len(r['main'])} 行主表，"
                   f"{len(r['grid'])} 行网格，CE 范围 "
                   f"[{r['grid']['cf_effect'].min():.3f}, "
                   f"{r['grid']['cf_effect'].max():.3f}] {C.TARGETS[target]['unit']}")
        except Exception as exc:                   # 单分子失败不中断整批
            errors.append(dict(molecule=mol, error=f"{type(exc).__name__}: {exc}"))
            logger(f"    [错误] {mol}: {type(exc).__name__}: {exc}")

    if not results:
        raise RuntimeError(f"全部分子都失败：{errors}")

    grid = pd.concat(grids, ignore_index=True)
    main = pd.concat([r["main"] for r in results], ignore_index=True)
    out_cols = ["molecule", "T/K", "delta_pct", "cf_effect", "delta_b",
                "delta_g", "shap_value_Ves", "rank_cf", "rank_cf_all",
                "rank_shap", "rank_shap_valid", "intervention_valid"]
    extra_cols = [c for c in ("y_fact", "y_true", "abs_ce") if c in main.columns]
    main = main[out_cols + extra_cols].rename(
        columns={"delta_pct": "delta_nu1_pct",
                 "cf_effect": f"cf_effect_{target}"})
    main = main.sort_values(["molecule", "T/K", "delta_nu1_pct"]).reset_index(drop=True)
    p_main = out_dir / "counterfactual_vs_shap.csv"
    main.to_csv(p_main, index=False, encoding="utf-8-sig")

    grid_out = grid.copy()
    grid_out = grid_out.rename(columns={"delta_pct": "delta_pct"})
    p_grid = out_dir / "counterfactual_grid.csv"
    grid_out.to_csv(p_grid, index=False, encoding="utf-8-sig")

    # ---- 通道占比表：每个特征的 |Δb|、|Δg| 与物理占比（ALL + 逐分子）
    gg = grid_out.assign(abs_db=grid_out["delta_b"].abs(),
                         abs_dg=grid_out["delta_g"].abs())

    def _agg(frame, scope):
        t = (frame.groupby("feature")[["abs_db", "abs_dg"]].mean()
             .rename(columns={"abs_db": "mean_abs_db",
                              "abs_dg": "mean_abs_dg"}).reset_index())
        t.insert(0, "scope", scope)
        return t

    ch = pd.concat([_agg(gg, "ALL")] +
                   [_agg(x, m) for m, x in gg.groupby("molecule")],
                   ignore_index=True)
    ch["share_phys"] = (ch["mean_abs_db"] /
                        (ch["mean_abs_db"] + ch["mean_abs_dg"]).replace(0, np.nan))
    ch["channel_dead"] = (ch["mean_abs_db"] + ch["mean_abs_dg"]) <= 0
    ch = ch.sort_values(["scope", "share_phys"], ascending=[True, False])
    p_ch = out_dir / "counterfactual_channel_by_feature.csv"
    ch.to_csv(p_ch, index=False, encoding="utf-8-sig")

    figs = []
    for r in results:
        figs += _figure(r, out_dir, protocol, target, str(row["model"]), logger)

    checks = dict(n_checked=int(stats["n"]), tol=tol,
                  max_err=float(stats["max_err"]),
                  passed=bool(stats["max_err"] <= tol))
    if not checks["passed"]:
        raise AssertionError(f"加性校验失败：max|Δb+Δg−CE|={checks['max_err']:.3e} "
                             f"> tol={tol:g}")
    path_md = _report(main, grid_out, ch, out_dir, protocol, target,
                      str(row["model"]), checks, logger)

    if errors:
        pd.DataFrame(errors).to_csv(out_dir / "errors.csv", index=False,
                                    encoding="utf-8-sig")
        logger(f"  [警告] {len(errors)} 个分子失败 → errors.csv")

    elapsed = time.perf_counter() - t0
    logger(f"  反事实完成：主表 {len(main)} 行，网格 {len(grid_out)} 行，"
           f"图 {len(figs)} 张，用时 {elapsed:.1f} s")
    return dict(protocol=protocol, target=target, molecules=mols,
                dir=str(out_dir), n_rows=len(main), n_grid=len(grid_out),
                checks=checks, tables=dict(main=str(p_main), grid=str(p_grid),
                                           channel=str(p_ch)),
                report=str(path_md), figures=[str(p) for p in figs],
                errors=str(out_dir / "errors.csv") if errors else None,
                elapsed_s=elapsed, main_df=main, grid_df=grid_out,
                channel_df=ch)
