# -*- coding: utf-8 -*-
"""
四模型对照实验 —— 把 L0 解析式当「低保真仿真器」。

实验协议（对齐 B 论文的四模型消融格式）
------------------------------------------
B 论文用 ``basic / +integration / +loss / 全加`` 四模型同台，基础超参定下
后固定、继承给后续模型，调参预算对称。这里平移为四种**知识注入位置**：

    ============  ====================================================  ======
    mode          预测式                                                注入位置
    ============  ====================================================  ======
    direct        y = f(X)                                             无
    residual      y = cp_l0 + g(X)                                     标签层（路径 A）
    lnq_head      y = ThermoLayer(a(X_mol))                            输出层（路径 C）
    both          y = ThermoLayer(a(X_mol)) + g(X)                     两者全加
    ============  ====================================================  ======

统一：同一个 ``ABLATION_ESTIMATOR``（RF，来自 model_zoo，超参完全不动）、
同一套 GroupKFold（整分子留出）、同一份 22 维光谱/组成常数矩阵、同一批测试行、
同一套下游评估。**差异只来自知识注在哪个位置**。

L0 仿真器
---------
``lnq_layer.simulate_l0(df)`` 取项目已有的 ``cp_harmonic`` / ``s_harmonic``
当作低保真 Cp(T)/S(T) 输出。它不含任何目标值、只由光谱常数与 T 算出，
测试行一样能算，因此四条路线共享的基线完全相同，对照才公平。
两阶段预训练只在正面写“预训练是否带来增量”时做，默认不启用
—— ``config.ABLATION_ENABLE_PRETRAIN=False``。

四个目标
--------
四条路线都输出 ``Cp / S / H-H(Tr) / -[G-H(Tr)]/T`` 四个目标的整条曲线，
这样 :mod:`downstream_eval` 才能检查 ``Cp=dH/dT``、``Φ=S−H/T`` 的闭合。
``lnq_head`` / ``both`` 的 H 与 Φ 由定义式从 Cp/S 导出（恒等式硬编码），
``direct`` / ``residual`` 是四个独立回归器 —— 两者的一致性残差差异
正是「输出层注入」的价值与代价，报告里必须注明前者是**构造性**为 0。

统一评估
--------
曲线 RMSE（分子间 mean/median/p90）+ 低温段/高温段 RMSE（**原始量纲**
J·mol⁻¹·K⁻¹）+ dCp/dT 违反单调比例（减去真值自身的物理下降）+ 低温
拐点位置误差 + 热力学一致性超出数值下限的部分。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from . import (baselines, downstream_eval, feature_builder, lnq_layer,
               model_zoo, pruning, residual, strata, weighted)
from .config import (ABLATION_CROSSFIT_FOLDS, ABLATION_ESTIMATOR,
                     ABLATION_FOLDS, ABLATION_LNQ_INCLUDE_G0, ABLATION_MODES,
                     HIGH_T_MIN, LNQ_BASIS_K, LOW_T_MAX, METRIC_DIR,
                     RANDOM_STATE, RAW_SPECTRAL_COLUMNS, RESIDUAL_BASELINE,
                     T_REF)
from .data_splitter import group_kfold

__all__ = ["run_ablation", "run_weighting_comparison",
           "run_applicability_domain", "save_ablation", "CURVE_TARGETS"]

CURVE_TARGETS = downstream_eval.CURVE_TARGETS

# M2（标签层残差）在四个曲线目标上的解析基线列。与 baselines.rrho_anchor
# 同源：Cp/S 取 RRHO 闭式值，H 由 cp_harmonic 从 298.15 K 积分，Φ 按
# Φ = S − 1000·H/T 组合。旧实现只接 Cp/S，导致 Φ/ΔH 的 residual 退化成
# direct（两列 RMSE 逐位相同）。
CURVE_BASELINE = {
    "Cp": "cp_harmonic",
    "S": "s_harmonic",
    "H-H(Tr)": "H_rrho",
    "-[G-H(Tr)]/T": "phi_rrho",
}

# per-molecule 系数回归器的输入：光谱常数 + 不随 T 变的物理派生常数。
# 刻意**不含** theta_*_over_T / s_* / cp_* 这类逐行量。
MOL_CONSTANT_FEATURES = list(RAW_SPECTRAL_COLUMNS) + [
    "theta_v1", "theta_v2", "theta_v3", "theta_rot", "n_vib_modes",
    "is_linear", "n_heavy_atoms", "mass_center_ratio", "re_mean",
    "re_asymmetry", "de_in_kj", "d0_in_kj", "zpe_ev", "zpe_over_de",
    "de_over_theta_v1", "d0_over_theta_v1", "de_over_d0",
    "ele_neg_mean", "ele_neg_range",
]


# ==================================================================== 准备
def _prepare(df: pd.DataFrame):
    """附加 L0 仿真器输出、逐点特征 X、per-molecule 特征 M。"""
    df = df.reset_index(drop=True).copy()
    df["row_id"] = np.arange(len(df), dtype=int)

    l0 = lnq_layer.simulate_l0(df)               # ← 低保真仿真器
    l0["row_id"] = np.arange(len(l0), dtype=int)
    df = df.merge(l0[["row_id", "cp_l0", "s_l0"]], on="row_id",
                  how="left", validate="one_to_one")
    # 与主表同一套解析基线（baselines.rrho_anchor）：Cp/S 取 RRHO，
    # H 由 cp_harmonic 从 298.15 K 积分，Φ 按定义式组合。
    # 这样 M2 在四个曲线目标上都有入口，四模式才是真正的四路对照。
    df = baselines.add_rrho_terms(df)
    df["phi_rrho"] = (df["s_harmonic"]
                      - 1000.0 * df["H_rrho"] / df["T/K"].to_numpy(float))
    # 保存一份仿真器输出供报告引用
    sim = l0[["molecule", "T/K", "cp_l0", "s_l0"]].copy()
    sim["Cp_measured"] = df["Cp"].to_numpy(float)
    sim["S_measured"] = df["S"].to_numpy(float)
    sim["Cp_residual"] = sim["Cp_measured"] - sim["cp_l0"]
    sim["S_residual"] = sim["S_measured"] - sim["s_l0"]

    X, cols = feature_builder.build_matrix(df)

    mcols = [c for c in MOL_CONSTANT_FEATURES if c in df.columns]
    if ABLATION_LNQ_INCLUDE_G0 and "g0" in df.columns:
        mcols = mcols + ["g0"]
    M = (df.drop_duplicates("molecule").set_index("molecule")[mcols]
         .astype(float).replace([np.inf, -np.inf], np.nan))
    return df, X, cols, M, mcols, sim


def _construct_h_phi(T, Cp, S):
    """由 Cp/S 按定义式构造 H 与 Φ（恒等式硬编码在输出层）。"""
    T = np.asarray(T, float)
    h = cumulative_trapezoid(Cp, T, initial=0.0) / 1000.0     # kJ/mol
    if T.min() <= T_REF <= T.max():
        h = h - float(np.interp(T_REF, T, h))                  # H(Tr)=0
    elif T.min() - T_REF <= 5.0:
        # 清洗表把 298.15 K 取整成 298 K；个别分子（S3）连 298 K 行也被剔除，
        # 其下限为 300 K。此时以最低温为锚，偏差 ∫Cp dT/1000 ≈ 0.006 kJ/mol，
        # 远低于目标量级，作显式近似处理并留痕。
        h = h - float(h[0])
    else:
        # 参考温度远离网格下界：锚定失效会让 H 变成“相对最低温度”的积分。
        raise ValueError(
            f"积分网格 [{T.min():.2f}, {T.max():.2f}] K 不含参考温度 {T_REF} K，"
            "H(Tr) 锚定不成立；请传入覆盖全温区的网格（见 _lnq_curves 的 grid_df）。")
    phi = S - h * 1000.0 / T                                   # J/mol/K
    return h, phi


def _coeff_labels(df_rows: pd.DataFrame, molecules) -> np.ndarray:
    """每个训练分子解出一组 lnQ 系数 a（长度 K+1）。"""
    out = []
    for m in molecules:
        s = df_rows[df_rows["molecule"] == m].sort_values("T/K")
        if len(s) < downstream_eval.CURVE_MIN_POINTS:
            out.append(np.zeros(LNQ_BASIS_K + 1))
            continue
        T = s["T/K"].to_numpy(float)
        a = lnq_layer.fit_coeffs(
            T,
            s["Cp"].to_numpy(float) - s["cp_l0"].to_numpy(float),
            s["S"].to_numpy(float) - s["s_l0"].to_numpy(float),
            K=LNQ_BASIS_K)
        out.append(a)
    return np.asarray(out, float)


def _fit_coeff_model(df_rows, train_mols, M, mcols, seed):
    """训练 per-molecule 系数回归器（多输出）。"""
    A = _coeff_labels(df_rows, train_mols)
    fill = M.loc[list(train_mols)].median(numeric_only=True)
    est = model_zoo.make(ABLATION_ESTIMATOR, len(mcols), seed=seed)
    est.fit(M.loc[list(train_mols)].fillna(fill), A)
    return est, fill


def _lnq_curves(df_rows: pd.DataFrame, coeff_est, M, fill, mcols,
                grid_df: pd.DataFrame | None = None):
    """用系数回归器给一批分子的整条四目标曲线，输出长表（含 row_id）。

    ``grid_df`` 是 H(Tr) 锚定所用的积分网格：必须在每个分子上覆盖
    100–6000 K（含 298.15 K）。温区协议的测试段只有 T ≥ 5000 K 的行，
    若拿测试段自己当网格，参考态减不掉（见 ``_construct_h_phi`` 的断言）。
    """
    mols = pd.unique(df_rows["molecule"])
    grid = df_rows if grid_df is None else grid_df
    want = set(df_rows["row_id"].to_numpy(int))
    A = np.atleast_2d(coeff_est.predict(
        M.loc[list(mols)].fillna(fill)[mcols]))
    amap = {m: A[i] for i, m in enumerate(mols)}
    parts = []
    for m in mols:
        s = grid[grid["molecule"] == m].sort_values("T/K")
        T = s["T/K"].to_numpy(float)
        rec = lnq_layer.apply_coeffs(
            T, amap[m], s["cp_l0"].to_numpy(float), s["s_l0"].to_numpy(float))
        h, phi = _construct_h_phi(T, rec["Cp"], rec["S"])
        vals = {"Cp": rec["Cp"], "S": rec["S"],
                "H-H(Tr)": h, "-[G-H(Tr)]/T": phi}
        for tgt, v in vals.items():
            part = pd.DataFrame(dict(
                row_id=s["row_id"].to_numpy(int), molecule=m,
                **{"T/K": T}, target=tgt, y_pred=v))
            parts.append(part[part["row_id"].isin(want)])
    return pd.concat(parts, ignore_index=True)


def _attach_truth(pred: pd.DataFrame, df_te: pd.DataFrame) -> pd.DataFrame:
    truth = (df_te[["row_id"] + list(CURVE_TARGETS)]
             .melt(id_vars="row_id", var_name="target", value_name="y_true"))
    return pred.merge(truth, on=["row_id", "target"], how="left")


def _crossfit_lnq(df_tr: pd.DataFrame, M, mcols, seed, n_folds):
    """M4 的训练基线：交叉拟合的 OOF lnQ 曲线，避免把标签漏进基线。

    返回 ``{target: 与 df_tr 行序对齐的 y_pred 数组}``。
    """
    mol = df_tr["molecule"].to_numpy()
    parts = []
    # 折的构成用固定 seed（与 k 无关），折内估计器用 seed+k 变化；
    # 不能在 group_kfold(...) 的参数里引用尚未定义的 k。
    for k, (a, b) in enumerate(group_kfold(mol, n_splits=n_folds,
                                           seed=seed + 100)):
        sub_a, sub_b = df_tr.iloc[a], df_tr.iloc[b]
        mols_a = pd.unique(sub_a["molecule"])
        est, fill = _fit_coeff_model(sub_a, mols_a, M, mcols, seed + 100 + k)
        parts.append(_lnq_curves(sub_b, est, M, fill, mcols))
    piv = (pd.concat(parts, ignore_index=True)
           .pivot_table(index="row_id", columns="target", values="y_pred",
                        aggfunc="first"))
    return {t: piv[t].reindex(df_tr["row_id"]).to_numpy(float)
            for t in CURVE_TARGETS}


# ==================================================================== 单折单模式
def _point_mode(mode, df, Xtr, Xte, df_te, tr, weights, seed):
    """direct / residual：四个目标各自独立的逐点回归器。"""
    parts = []
    for tgt in CURVE_TARGETS:
        ytr = df.iloc[tr][tgt].to_numpy(float)
        # 解析基线按目标逐次附加为**载体列**（模型看不到），不做全局挂载：
        # 否则别的目标的基线列会变成特征，特征数就与 config 不一致了。
        # 四个曲线目标都用与主表同源的 rrho_anchor 列（Cp/S 用 RRHO，
        # H 用 298.15 K 锚定的积分，Φ 用定义式组合），不再是 Cp/S 专属。
        b_col = CURVE_BASELINE.get(tgt) if mode == "residual" else None
        A = residual.attach_baseline(df, Xtr, Xtr.index, b_col)
        B = residual.attach_baseline(df, Xte, Xte.index, b_col)
        base = model_zoo.make(ABLATION_ESTIMATOR,
                              residual.model_n_features(A, b_col), seed=seed)
        if b_col:
            base = residual.ResidualRegressor(base, b_col)
        est = weighted.WeightedRegressor(base, weights=weights, seed=seed)
        est.fit(A, ytr)
        p = np.asarray(est.predict(B), float)
        parts.append(pd.DataFrame(dict(
            row_id=df_te["row_id"].to_numpy(int),
            molecule=df_te["molecule"].to_numpy(),
            **{"T/K": df_te["T/K"].to_numpy(float)},
            target=tgt, y_pred=p)))
    return _attach_truth(pd.concat(parts, ignore_index=True), df_te)


def _lnq_mode(mode, df, X, df_tr, df_te, tr, te, M, mcols, seed):
    """lnq_head / both：输出层接可微 lnQ（both 再学一层 OOF 残差）。"""
    train_mols = pd.unique(df_tr["molecule"])
    coeff_est, fill = _fit_coeff_model(df_tr, train_mols, M, mcols, seed)
    # grid_df=df：整条曲线（100–6000 K）上做 H(Tr) 锚定，再取测试行评分。
    lnq_te = _lnq_curves(df_te, coeff_est, M, fill, mcols, grid_df=df)
    if mode == "lnq_head":
        return _attach_truth(lnq_te, df_te)

    # both：交叉拟合 OOF 基线 → 逐点 delta → 测试时加回 lnQ 输出
    oof = _crossfit_lnq(df_tr, M, mcols, seed, ABLATION_CROSSFIT_FOLDS)
    fill_X = feature_builder.train_fill(df, tr)
    Xtr = X.iloc[tr].fillna(fill_X)
    Xte = X.iloc[te].fillna(fill_X)
    w = weighted.uniform_weights(len(tr))
    te_piv = lnq_te.pivot_table(index="row_id", columns="target",
                                values="y_pred", aggfunc="first")
    parts = []
    for tgt in CURVE_TARGETS:
        delta = df_tr[tgt].to_numpy(float) - oof[tgt]
        est = weighted.WeightedRegressor(
            model_zoo.make(ABLATION_ESTIMATOR, Xtr.shape[1], seed=seed),
            weights=w, seed=seed)
        est.fit(Xtr, delta)
        d = np.asarray(est.predict(Xte), float)
        p = te_piv[tgt].reindex(df_te["row_id"]).to_numpy(float) + d
        parts.append(pd.DataFrame(dict(
            row_id=df_te["row_id"].to_numpy(int),
            molecule=df_te["molecule"].to_numpy(),
            **{"T/K": df_te["T/K"].to_numpy(float)},
            target=tgt, y_pred=p)))
    return _attach_truth(pd.concat(parts, ignore_index=True), df_te)


# ==================================================================== 主实验
def run_ablation(df: pd.DataFrame, modes=ABLATION_MODES,
                 folds: int = ABLATION_FOLDS,
                 logger=print, include_downstream: bool = True):
    """跑四模型 × GroupKFold，返回产物字典。

    返回 dict：
      ``predictions`` 逐点预测长表，``summary`` 下游汇总，
      ``per_molecule`` 每分子指标，``strata`` 分层表，``l0_simulation``
      仿真器输出，``elapsed`` 耗时字典。
    """
    if folds < 2:
        raise ValueError("GroupKFold 至少需要 2 折；folds=1 会让训练集为空")
    say = logger
    df, X, cols, M, mcols, sim = _prepare(df)
    say(f"  特征：逐点 {X.shape[1]} 维 / per-molecule {len(mcols)} 维；"
        f"L0 仿真器输出 {len(sim)} 行")
    splits = list(group_kfold(df["molecule"].to_numpy(), n_splits=folds))
    parts, elapsed = [], {}

    for fold, (tr, te) in enumerate(splits):
        df_tr, df_te = df.iloc[tr], df.iloc[te]
        fill_X = feature_builder.train_fill(df, tr)
        Xtr = X.iloc[tr].fillna(fill_X)
        Xte = X.iloc[te].fillna(fill_X)
        w = weighted.uniform_weights(len(tr))
        for mode in modes:
            t0 = time.perf_counter()
            if mode in ("direct", "residual"):
                p = _point_mode(mode, df, Xtr, Xte, df_te, tr, w,
                                RANDOM_STATE + fold)
            elif mode in ("lnq_head", "both"):
                p = _lnq_mode(mode, df, X, df_tr, df_te, tr, te,
                              M, mcols, RANDOM_STATE + fold)
            else:
                raise ValueError(f"未知 mode：{mode}")
            p["mode"] = mode
            p["fold"] = fold
            parts.append(p)
            elapsed[(mode, fold)] = round(time.perf_counter() - t0, 2)
            say(f"    fold {fold} | {mode:<10s} {len(p):6d} 行  "
                f"{elapsed[(mode, fold)]:6.1f}s")

    pred = pd.concat(parts, ignore_index=True)
    out = dict(predictions=pred, l0_simulation=sim, elapsed=elapsed,
               df=df)
    if include_downstream:
        summary, per = downstream_eval.evaluate_downstream(
            pred, group_cols=["mode"])
        st = strata.stratified_summary(per, df, group_col="mode")
        if not st.empty:
            st = st.rename(columns={"model": "mode"})
        out["summary"] = summary
        out["per_molecule"] = per
        out["strata"] = st
    return out


# ==================================================================== 加权对照
def run_weighting_comparison(df: pd.DataFrame, folds: int = 3,
                            logger=print) -> pd.DataFrame:
    """均匀 vs 安全区加权（B 论文「整体变差、关键段改善」的验收表）。

    只对 ``direct`` / ``residual`` 两个逐点模式跑，且只评 Cp 一个目标
    （加权的物理动机来自 Cp 曲线形状）。关键段 RMSE 回**原始量纲**
    J·mol⁻¹·K⁻¹ 单独列，不只看归一化总指标。
    """
    say = logger
    df, X, cols, M, mcols, sim = _prepare(df)
    splits = list(group_kfold(df["molecule"].to_numpy(), n_splits=folds))
    rows = []
    for mode in ("direct", "residual"):
        for wtag in ("uniform", "safety"):
            errs, T_all = [], []
            for fold, (tr, te) in enumerate(splits):
                df_te = df.iloc[te]
                fill = feature_builder.train_fill(df, tr)
                Xtr = X.iloc[tr].fillna(fill)
                Xte = X.iloc[te].fillna(fill)
                w = (weighted.uniform_weights(len(tr)) if wtag == "uniform"
                     else weighted.safety_weights(df.iloc[tr]))
                b_col = "cp_harmonic" if mode == "residual" else None
                A = residual.attach_baseline(df, Xtr, Xtr.index, b_col)
                B = residual.attach_baseline(df, Xte, Xte.index, b_col)
                base = model_zoo.make(ABLATION_ESTIMATOR,
                                      residual.model_n_features(A, b_col))
                if b_col:
                    base = residual.ResidualRegressor(base, b_col)
                est = weighted.WeightedRegressor(base, weights=w)
                est.fit(A, df.iloc[tr]["Cp"].to_numpy(float))
                p = np.asarray(est.predict(B), float)
                errs.append(p - df_te["Cp"].to_numpy(float))
                T_all.append(df_te["T/K"].to_numpy(float))
            e = np.concatenate(errs)
            T = np.concatenate(T_all)
            rows.append(dict(
                mode=mode, weighting=wtag, n=int(len(e)),
                overall_mae=float(np.mean(np.abs(e))),
                overall_rmse=float(np.sqrt(np.mean(e ** 2))),
                low_rmse=float(np.sqrt(np.mean(e[T <= LOW_T_MAX] ** 2))),
                mid_rmse=float(np.sqrt(np.mean(
                    e[(T > LOW_T_MAX) & (T < HIGH_T_MIN)] ** 2))),
                high_rmse=float(np.sqrt(np.mean(e[T >= HIGH_T_MIN] ** 2))),
                weighted_by=getattr(est, "weighted_by_", "—")))
            say(f"    {mode:<10s} {wtag:<8s} MAE={rows[-1]['overall_mae']:.4f} "
                f"low={rows[-1]['low_rmse']:.4f} high={rows[-1]['high_rmse']:.4f}")
    return pd.DataFrame(rows)


# ==================================================================== 适用域
def run_applicability_domain(df: pd.DataFrame, logger=print) -> pd.DataFrame:
    """按元素组成留一族分子（MACE-OFF/Si 类比），只用 direct 路线评 Cp。"""
    say = logger
    df, X, cols, M, mcols, sim = _prepare(df)
    rows = []
    for name, tr, te in strata.element_holdout_splits(df):
        fill = feature_builder.train_fill(df, tr)
        Xtr = X.iloc[tr].fillna(fill)
        Xte = X.iloc[te].fillna(fill)
        est = model_zoo.make(ABLATION_ESTIMATOR, Xtr.shape[1])
        est.fit(Xtr, df.iloc[tr]["Cp"].to_numpy(float))
        p = np.asarray(est.predict(Xte), float)
        e = p - df.iloc[te]["Cp"].to_numpy(float)
        T = df.iloc[te]["T/K"].to_numpy(float)
        rows.append(dict(
            holdout=name, n_train=int(len(tr)), n_test=int(len(te)),
            n_mol_test=int(df.iloc[te]["molecule"].nunique()),
            curve_rmse=float(np.sqrt(np.mean(e ** 2))),
            low_rmse=float(np.sqrt(np.mean(e[T <= LOW_T_MAX] ** 2))),
            high_rmse=float(np.sqrt(np.mean(e[T >= HIGH_T_MIN] ** 2))),
            bias=float(np.mean(e))))
        say(f"    {name:<16s} RMSE={rows[-1]['curve_rmse']:.3f} "
            f"({rows[-1]['n_mol_test']} 个分子留出)")
    return pd.DataFrame(rows)


# ==================================================================== 落盘与报告
def save_ablation(result: dict, weighting: pd.DataFrame | None = None,
                  applicability: pd.DataFrame | None = None,
                  out_dir=None, logger=print) -> dict:
    """把全部对照产物落盘，并生成一份 Markdown 报告。"""
    say = logger
    out_dir = Path(out_dir or METRIC_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    def _save(name, frame):
        if frame is None or (hasattr(frame, "empty") and frame.empty):
            return None
        p = out_dir / name
        frame.to_csv(p, index=False, encoding="utf-8-sig")
        paths[name] = p
        say(f"  → {p.name}（{len(frame)} 行）")
        return p

    _save("ablation_predictions.csv", result.get("predictions"))
    _save("ablation_summary.csv", result.get("summary"))
    _save("ablation_per_molecule.csv", result.get("per_molecule"))
    _save("ablation_strata.csv", result.get("strata"))
    _save("l0_simulation.csv", result.get("l0_simulation"))
    _save("weighting_comparison.csv", weighting)
    _save("applicability_domain.csv", applicability)

    md = out_dir / "ablation_report.md"
    md.write_text(_report_text(result, weighting, applicability),
                  encoding="utf-8")
    paths["ablation_report.md"] = md
    say(f"  → {md.name}")
    return paths


def _report_text(result, weighting, applicability) -> str:
    """Markdown 报告：四模型对照 + 加权权衡 + 适用域 + 诚实的口径声明。"""
    def _tbl(df, cols=None, nd=4):
        if df is None or df.empty:
            return "（无数据）"
        d = df[cols] if cols else df
        return d.round(nd).to_markdown(index=False)

    s = result.get("summary")
    st = result.get("strata")
    lines = [
        "# 四模型对照实验：知识注入位置的消融",
        "",
        "## 协议",
        "",
        "- **L0 仿真器**：`lnq_layer.simulate_l0()` 取 `cp_harmonic` / `s_harmonic`，"
        "只由光谱常数与 T 算出，不含目标值，测试行可算。",
        f"- **统一模型**：`{ABLATION_ESTIMATOR}`（`model_zoo.make`，超参零改动）；"
        f"**统一划分**：GroupKFold {ABLATION_FOLDS} 折整分子留出；"
        "**统一特征**：22 个原始光谱/组成常数（逐点矩阵）+ per-molecule 常数矩阵。",
        "- **统一评估**：曲线 RMSE、低温/高温分段 RMSE（原始量纲）、"
        "dCp/dT 违反比例、低温拐点 |ΔT|、热力学一致性。差异只来自注入位置。",
        "",
        "| mode | 预测式 | 注入位置 |",
        "|---|---|---|",
        "| `direct` | `y = f(X)` | 无 |",
        "| `residual` | `y = cp_l0 + g(X)` | 标签层（路径 A） |",
        "| `lnq_head` | `y = ThermoLayer(a(X_mol))` | 输出层（路径 C） |",
        "| `both` | `y = ThermoLayer(a(X_mol)) + g(X)` | 两者全加 |",
        "",
        "## 主结果",
        "",
    ]
    if s is not None and not s.empty:
        cols = [c for c in ("mode", "curve_rmse_mean", "rmse_p90",
                            "low_rmse_mean", "mid_rmse_mean", "high_rmse_mean",
                            "mono_viol_rate_true_mean", "mono_excess_rate_mean",
                            "inflect_dT_mean", "cp_dHdT_excess_mean",
                            "phi_closure_excess_mean", "consistency_ok")
                if c in s.columns]
        lines += [_tbl(s[cols]), ""]
    lines += [
        "**必须分清的两件事**：",
        "",
        "1. `lnq_head` / `both` 的 H 与 Φ 由定义式 `H=∫Cp dT`、`Φ=S−H/T` "
        "从 Cp/S 导出，所以一致性残差 ≈0 是**构造性的**（硬编码），不代表"
        "泛化更准；`direct` / `residual` 是四个独立回归器，残差来自模型本身。",
        "2. 一致性判据用「超出数值下限的部分」：非均匀温度网格的数值微分 "
        "+ JANAF 两位小数舍入会让**真值自身**也产生约 0.6 J·mol⁻¹·K⁻¹ 的 "
        "`Cp−dH/dT` 残差；实测 Cp 高温还有真实的非谐下降，"
        "所以单调性也报 `mono_excess`（模型新引入的下降），不是绝对违反率。",
        "",
        "## 分层结果（按物理机制）",
        "",
        _tbl(st[[c for c in ("stratum", "level", "mode", "n_molecules",
                             "curve_rmse", "low_rmse", "high_rmse",
                             "mono_excess", "inflect_dT") if c in st.columns]]
             if st is not None else None, nd=3),
        "",
    ]
    if weighting is not None and not weighting.empty:
        lines += [
            "## 安全区加权：整体 vs 关键段",
            "",
            _tbl(weighting),
            "",
            "**与 B 论文的口径差异**：B 的关键段只是少数节点（15–19、51–55 号），"
            "加权后整体 MAE 变差、必须把关键量回原始量纲单报。本数据集"
            "高温段（T≥3000 K）占约 49%，「安全区」并不小，加权对整体 MAE "
            "的影响方向不一定为负 —— 上表给出的是实测值，不套叙事。"
            "无论方向如何，低温/高温分段 RMSE 都以 J·mol⁻¹·K⁻¹ 原始量纲单列。",
            "",
        ]
    if applicability is not None and not applicability.empty:
        lines += [
            "## 适用域：按元素组成留一族分子",
            "",
            _tbl(applicability, nd=3),
            "",
            "对应 A 论文「MACE-OFF 因没训过 Si 必须排除含硅聚合物」。"
            "留出某元素后训练集里完全没有它，衡量的是元素层面的外推，"
            "比随机 GroupKFold 更严苛。",
            "",
        ]
    lines += [
        "## 不做什么",
        "",
        "- **不做两阶段预训练**（`ABLATION_ENABLE_PRETRAIN=False`）。"
        "只在需要正面写「预训练是否带来增量」的对照章节时启用。",
        "- **不引入等变 GNN / 时空 GCN+GRU**：输入是约 23 维光谱常数张量，"
        "无坐标、无空间维。",
        "- **不套 10⁵ 加速叙事**：L0 解析基线本来就是毫秒级闭式，"
        "ML 的增量在于绕过「必须要有光谱常数」这个瓶颈，不在速度。",
        "",
    ]
    return "\n".join(lines)
