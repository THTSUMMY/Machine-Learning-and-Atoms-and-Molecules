# -*- coding: utf-8 -*-
r"""重复分组嵌套交叉验证、统计检验、LOFO/LOEO、学习曲线与统一四协议对照（回应 M5/M6/M7/M9）。

设计原则
--------
1. **严格嵌套（零选模泄漏）**：外层 5 次重复 × 5 折整分子留出（共 25 个外层测试折，
   每次重复覆盖全部 159 个分子的折外预测）；每个外层训练折内部再按分子切分内层
   验证集，独立完成超参搜索与模型族选择，外层测试分子全程不可见。
2. **物理量纲主指标与分子聚类置信区间**：所有主指标均以物理单位 RMSE / MAE
   （$C_p, S, \Phi$：J·mol⁻¹·K⁻¹；$\Delta H, \Delta_f H, \Delta_f G$：kJ·mol⁻¹；
   $\lg K_f$：无量纲）+ 1000 次按分子聚类 bootstrap 95% 置信区间报告，$R^2$ 作辅助。
3. **成对统计检验**：逐分子 Wilcoxon 符号秩检验（Holm–Bonferroni 校正）与
   Friedman–Nemenyi 临界差异（CD）检验。
4. **更严苛外推协议**：留一化学族外推（LOFO）与留一元素外推（LOEO），以及
   训练分子数 $20 \to 111$ 的学习曲线。
5. **温区外推双口径透明对比**：严格仅用 $<3000\text{ K}$ 训练（无重拟合）vs
   train+val ($<5000\text{ K}$) 重拟合，同步输出同模型 val–test 落差。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from . import baselines, config as C, diagnostics, evaluator, feature_builder
from . import model_zoo, pruning, residual, statistical_thermo, tuning
from . import trainer as T
from .data_splitter import (group_kfold, molecule_holdout_three_way,
                            random_holdout, temperature_train_val_test)

NESTED_DIR = C.OUT_SPLIT3 / "nested_cv"
MAIN_MODELS = ("random_forest", "gradient_boosting", "xgboost", "neural_network")

# 化学精度参考线（用于表 T-C 与图注）
CHEM_ACCURACY = {
    "Cp": 4.0,            # J/(mol·K) 工程热容参考精度 (~1 cal/mol/K)
    "S": 4.0,             # J/(mol·K)
    "-[G-H(Tr)]/T": 4.0,  # J/(mol·K)
    "H-H(Tr)": 4.184,     # kJ/mol (1 kcal/mol)
    "fH": 4.184,          # kJ/mol (1 kcal/mol 化学精度标准)
    "fG": 4.184,          # kJ/mol
    "logKf": 0.73,        # 298 K 下 4.184 kJ/mol 对应的 ΔlgKf ≈ 4.184 / (2.303 RT)
}


# ------------------------------------------------------------------ 统计工具
def cluster_bootstrap_ci(df_pred: pd.DataFrame, metric: str = "rmse",
                         n_boot: int = 1000, seed: int = 42,
                         alpha: float = 0.05) -> tuple[float, float, float]:
    """按分子聚类 bootstrap 计算点估计与 95% 置信区间 ``(point, lo, hi)``。"""
    if df_pred.empty:
        return np.nan, np.nan, np.nan
    y = df_pred["y_true"].to_numpy(float)
    p = df_pred["y_pred"].to_numpy(float)
    mols = df_pred["molecule"].to_numpy()
    ok = np.isfinite(y) & np.isfinite(p)
    y, p, mols = y[ok], p[ok], mols[ok]
    if len(y) < 2:
        return np.nan, np.nan, np.nan

    def _calc(yt, yp):
        if metric == "rmse":
            return float(np.sqrt(np.mean((yp - yt) ** 2)))
        if metric == "mae":
            return float(np.mean(np.abs(yp - yt)))
        if metric == "bias":
            return float(np.mean(yp - yt))
        if metric == "r2":
            st = float(np.sum((yt - yt.mean()) ** 2))
            return float(1.0 - np.sum((yp - yt) ** 2) / st) if st > 0 else np.nan
        raise ValueError(metric)

    pt = _calc(y, p)
    uniq, codes = np.unique(mols, return_inverse=True)
    k = len(uniq)
    if k < 3:
        return pt, np.nan, np.nan

    err = p - y
    sq = err ** 2
    ab = np.abs(err)
    n_c = np.bincount(codes, minlength=k).astype(float)
    sq_c = np.bincount(codes, weights=sq, minlength=k)
    ab_c = np.bincount(codes, weights=ab, minlength=k)
    er_c = np.bincount(codes, weights=err, minlength=k)
    sy_c = np.bincount(codes, weights=y, minlength=k)
    sy2_c = np.bincount(codes, weights=y ** 2, minlength=k)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    rows = np.arange(n_boot)[:, None]
    w = np.zeros((n_boot, k), dtype=float)
    np.add.at(w, (np.broadcast_to(rows, idx.shape), idx), 1.0)

    n_b = w @ n_c
    if metric == "rmse":
        vals = np.sqrt((w @ sq_c) / np.maximum(n_b, 1.0))
    elif metric == "mae":
        vals = (w @ ab_c) / np.maximum(n_b, 1.0)
    elif metric == "bias":
        vals = (w @ er_c) / np.maximum(n_b, 1.0)
    else:
        ss_res = w @ sq_c
        sy = w @ sy_c
        sy2 = w @ sy2_c
        ss_tot = sy2 - (sy ** 2) / np.maximum(n_b, 1.0)
        vals = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, np.nan)

    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        return pt, np.nan, np.nan
    lo = float(np.percentile(vals, 100.0 * alpha / 2.0))
    hi = float(np.percentile(vals, 100.0 * (1.0 - alpha / 2.0)))
    return pt, lo, hi


def _nemenyi_q_alpha(k: int, alpha: float = 0.05) -> float:
    """Nemenyi 检验临界值 $q_{\\alpha} = q_{\\text{studentized}}(\\alpha, k, \\infty)/\\sqrt{2}$。"""
    # 精确表值（Demšar 2006, JMLR Table 5, α=0.05），支持 k=2..12
    table_05 = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
        7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
    }
    if k in table_05 and abs(alpha - 0.05) < 1e-6:
        return table_05[k]
    return float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))


def paired_stat_tests(oof_preds: pd.DataFrame,
                      models: tuple[str, ...] = MAIN_MODELS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """基于逐分子 RMSE 做成对 Wilcoxon 检验（Holm 校正）与 Friedman–Nemenyi 检验。"""
    sub = oof_preds[oof_preds["model"].isin(models)].copy()
    sub["sq_err"] = (sub["y_pred"] - sub["y_true"]) ** 2
    # 先对每个 (target, model, molecule) 聚合重复折外 RMSE
    per_mol = (sub.groupby(["target", "model", "molecule"], as_index=False)["sq_err"]
               .mean().assign(rmse=lambda d: np.sqrt(d["sq_err"])))

    wil_rows = []
    for tgt in C.TARGET_ORDER:
        pt = per_mol[per_mol["target"] == tgt].pivot(
            index="molecule", columns="model", values="rmse").dropna()
        if len(pt) < 5:
            continue
        pairs = []
        raw_p = []
        avail = [m for m in models if m in pt.columns]
        for i in range(len(avail)):
            for j in range(i + 1, len(avail)):
                m1, m2 = avail[i], avail[j]
                diff = pt[m1].to_numpy(float) - pt[m2].to_numpy(float)
                if np.allclose(diff, 0.0):
                    stat, pv, z_val = 0.0, 1.0, 0.0
                else:
                    res = stats.wilcoxon(diff, alternative="two-sided",
                                         zero_method="wilcox", method="approx")
                    stat, pv = float(res.statistic), float(res.pvalue)
                    z_val = float(getattr(res, "zstatistic", np.nan))
                r_eff = float(abs(z_val) / np.sqrt(len(pt))) if np.isfinite(z_val) else np.nan
                pairs.append((m1, m2, stat, z_val, r_eff, pv, float(np.median(diff)),
                              float(np.mean(diff)), len(pt)))
                raw_p.append(pv)
        # Holm–Bonferroni 校正（每目标内 4 模型的全部 m = 6 组两两配对构成一个比较族）
        order = np.argsort(raw_p)
        m_tests = len(raw_p)
        adj = np.empty(m_tests, float)
        running = 0.0
        for rank_idx, idx_p in enumerate(order):
            val = min(1.0, raw_p[idx_p] * (m_tests - rank_idx))
            running = max(running, val)
            adj[idx_p] = running
        for idx_p, (m1, m2, stat, z_val, r_eff, pv, med_d, mean_d, n_m) in enumerate(pairs):
            wil_rows.append(dict(
                target=tgt, model_a=m1, model_b=m2, n_molecules=n_m,
                holm_family=f"{tgt}_6_pairs",
                median_diff_rmse=med_d, mean_diff_rmse=mean_d,
                wilcoxon_stat=stat, z_stat=z_val, effect_size_r=r_eff,
                p_raw=pv, p_holm=float(adj[idx_p]),
                significant_05=bool(adj[idx_p] < 0.05),
            ))

    # Friedman + Nemenyi：主检验采用 5 个代数独立目标（去除由恒等式决定的 Φ 与 lgKf），
    # 同时保留 target-level (n=5/7) 与全部 7 目标对比供 SI 表 S4 核查。
    fried_rows = []
    indep5 = ["Cp", "S", "H-H(Tr)", "fH", "fG"]
    scopes = [("indep_5_targets", indep5),
              ("all_7_targets", list(C.TARGET_ORDER)),
              ("curve_4_targets", ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]),
              ("formation_3_targets", ["fH", "fG", "logKf"])] + [
                  (t, [t]) for t in C.TARGET_ORDER
              ]
    for scope_name, tgts in scopes:
        part = per_mol[per_mol["target"].isin(tgts)].copy()
        part["block"] = part["target"].astype(str) + "::" + part["molecule"].astype(str)
        piv = part.pivot(index="block", columns="model", values="rmse").dropna()
        avail = [m for m in models if m in piv.columns]
        if len(piv) < 5 or len(avail) < 3:
            continue
        piv = piv[avail]
        chi2, pv = stats.friedmanchisquare(*[piv[m].to_numpy(float) for m in avail])
        ranks = piv.rank(axis=1, ascending=True, method="average")
        mean_r = ranks.mean(axis=0)
        k = len(avail)
        N = len(piv)
        q_a = _nemenyi_q_alpha(k, 0.05)
        cd = float(q_a * np.sqrt(k * (k + 1) / (6.0 * N)))
        rec = dict(scope=scope_name, n_blocks=N, k_models=k,
                   friedman_chi2=float(chi2), friedman_p=float(pv),
                   nemenyi_cd_05=cd)
        for m in avail:
            rec[f"rank_{m}"] = float(mean_r[m])
        fried_rows.append(rec)

    # 目标级 Friedman–Nemenyi（每目标汇总折外 RMSE 为 1 个区组，n=5 独立目标 & n=7 全部目标）
    tgt_agg = (sub.groupby(["target", "model"], as_index=False)["sq_err"]
               .mean().assign(rmse=lambda d: np.sqrt(d["sq_err"])))
    for scope_name, tgts in (("target_level_5_indep", indep5),
                             ("target_level_7_all", list(C.TARGET_ORDER))):
        piv = tgt_agg[tgt_agg["target"].isin(tgts)].pivot(
            index="target", columns="model", values="rmse").dropna()
        avail = [m for m in models if m in piv.columns]
        if len(piv) < 3 or len(avail) < 3:
            continue
        piv = piv[avail]
        chi2, pv = stats.friedmanchisquare(*[piv[m].to_numpy(float) for m in avail])
        ranks = piv.rank(axis=1, ascending=True, method="average")
        mean_r = ranks.mean(axis=0)
        k, N = len(avail), len(piv)
        cd = float(_nemenyi_q_alpha(k, 0.05) * np.sqrt(k * (k + 1) / (6.0 * N)))
        rec = dict(scope=scope_name, n_blocks=N, k_models=k,
                   friedman_chi2=float(chi2), friedman_p=float(pv),
                   nemenyi_cd_05=cd)
        for m in avail:
            rec[f"rank_{m}"] = float(mean_r[m])
        fried_rows.append(rec)

    return pd.DataFrame(wil_rows), pd.DataFrame(fried_rows)


# ------------------------------------------------------------------ 1. 重复分组嵌套 CV
def _inner_select(df: pd.DataFrame, X: pd.DataFrame, tr_outer: np.ndarray,
                  tgt: str, name: str, seed: int,
                  inner_trials: int, parallel: bool = False) -> tuple[dict, float]:
    """在 ``tr_outer`` 内部按分子执行 3 折分组交叉验证选模（无估计器截断），返回最优超参与内层折外 RMSE。"""
    mol_tr = df["molecule"].to_numpy()[tr_outer]
    uniq_m = np.sort(pd.unique(mol_tr))
    n_in_splits = min(3, len(uniq_m))
    b_col = C.RESIDUAL_BASELINE.get(tgt)
    y = df[tgt].to_numpy(float)
    cands = tuning.candidate_params(name, max_trials=inner_trials)

    if n_in_splits < 2:
        return dict(cands[0]), float("nan")

    folds_in = [
        (tr_outer[r_tr], tr_outer[r_te])
        for r_tr, r_te in group_kfold(mol_tr, n_splits=n_in_splits, shuffle=True, seed=seed)
    ]
    prepared_folds = [
        (T._prepare_fold(df, X, in_tr, in_va, b_col), y[in_tr], y[in_va])
        for in_tr, in_va in folds_in
    ]

    def _score_one(params):
        p_run = dict(params)
        if name in ("random_forest", "xgboost"):
            p_run["n_jobs"] = 1
        sq_errs = []
        for k_fold, ((X_itr, X_iva), y_itr, y_iva) in enumerate(prepared_folds):
            _, p_va = T._fit_predict(
                name, X_itr, y_itr, X_iva, seed + k_fold,
                baseline_col=b_col, params=p_run)
            sq_errs.append((p_va - y_iva) ** 2)
        oof_rmse = float(np.sqrt(np.mean(np.concatenate(sq_errs))))
        return params, oof_rmse

    if parallel and len(cands) > 2:
        scored = joblib.Parallel(n_jobs=6)(
            joblib.delayed(_score_one)(p) for p in cands)
    else:
        scored = [_score_one(p) for p in cands]

    best_params = cands[0]
    best_rmse = np.inf
    for params, r in scored:
        if np.isfinite(r) and r < best_rmse:
            best_rmse = r
            best_params = params
    return best_params, best_rmse


def _run_one_unit(df: pd.DataFrame, X: pd.DataFrame,
                  rep: int, fold_id: int, fold_seed: int,
                  tr_o: np.ndarray, te_o: np.ndarray,
                  tgt: str, models: tuple[str, ...],
                  inner_trials: int, ckpt_dir: Path | None = None):
    """单个 (repeat, fold, target) 外层单元，支持原子磁盘断点续算。"""
    ckpt_file = None
    if ckpt_dir is not None:
        safe_tgt = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tgt)
        ckpt_file = ckpt_dir / f"r{rep}_f{fold_id}_{safe_tgt}.joblib"
        if ckpt_file.exists():
            return joblib.load(ckpt_file)

    mol_all = df["molecule"].to_numpy()
    temp_all = df["T/K"].to_numpy(float)
    b_col = C.RESIDUAL_BASELINE.get(tgt)
    y = df[tgt].to_numpy(float)
    ok = np.isfinite(y)
    tr_a = tr_o[ok[tr_o]]
    te_a = te_o[ok[te_o]]
    crosses = bool(C.TARGETS[tgt]["crosses_zero"])
    X_tr, X_te = T._prepare_fold(df, X, tr_a, te_a, b_col)

    fold_rows, selected_rows = [], []
    pred_parts, selected_parts = [], []

    best_m_name = None
    best_m_inner = np.inf
    best_m_pred = None
    best_m_params = {}

    for name in models:
        params, inner_rmse = _inner_select(
            df, X, tr_a, tgt, name, fold_seed, inner_trials, parallel=False)
        p_outer = dict(params)
        if name in ("random_forest", "xgboost"):
            p_outer["n_jobs"] = 1
        _, p_te = T._fit_predict(
            name, X_tr, y[tr_a], X_te, fold_seed,
            baseline_col=b_col, params=p_outer)
        m = evaluator.regression_metrics(y[te_a], p_te, crosses_zero=crosses)
        fold_rows.append(dict(
            repeat=rep, fold=fold_id, seed=fold_seed,
            target=tgt, model=name, baseline_col=b_col or "",
            n_train=len(tr_a), n_test=len(te_a),
            n_mol_test=int(len(np.unique(mol_all[te_a]))),
            inner_val_rmse=inner_rmse,
            rmse=m["rmse"], mae=m["mae"], bias=m["bias"],
            r2=m["r2"], max_abs=m["max_abs"],
            best_params=json.dumps(params, sort_keys=True, default=list),
        ))
        pred_parts.append(pd.DataFrame({
            "repeat": rep, "fold": fold_id, "target": tgt,
            "model": name, "molecule": mol_all[te_a],
            "T/K": temp_all[te_a], "y_true": y[te_a],
            "y_pred": p_te, "residual": p_te - y[te_a],
        }))
        if np.isfinite(inner_rmse) and inner_rmse < best_m_inner:
            best_m_inner = inner_rmse
            best_m_name = name
            best_m_pred = p_te
            best_m_params = params

    if best_m_name is None and fold_rows:
        best_m_name = models[0]
        best_m_pred = pred_parts[0]["y_pred"].to_numpy(float)

    m_sel = evaluator.regression_metrics(
        y[te_a], best_m_pred, crosses_zero=crosses)
    selected_rows.append(dict(
        repeat=rep, fold=fold_id, seed=fold_seed,
        target=tgt, model="nested_selected",
        selected_family=best_m_name,
        baseline_col=b_col or "",
        n_train=len(tr_a), n_test=len(te_a),
        n_mol_test=int(len(np.unique(mol_all[te_a]))),
        inner_val_rmse=best_m_inner,
        rmse=m_sel["rmse"], mae=m_sel["mae"],
        bias=m_sel["bias"], r2=m_sel["r2"],
        max_abs=m_sel["max_abs"],
        best_params=json.dumps(best_m_params, sort_keys=True, default=list),
    ))
    selected_parts.append(pd.DataFrame({
        "repeat": rep, "fold": fold_id, "target": tgt,
        "model": "nested_selected", "selected_family": best_m_name,
        "molecule": mol_all[te_a], "T/K": temp_all[te_a],
        "y_true": y[te_a], "y_pred": best_m_pred,
        "residual": best_m_pred - y[te_a],
    }))

    out_unit = (fold_rows, selected_rows, pred_parts, selected_parts)
    if ckpt_file is not None:
        tmp = ckpt_file.with_suffix(".tmp")
        joblib.dump(out_unit, tmp)
        tmp.replace(ckpt_file)
    return out_unit


def _run_one_outer_fold(df: pd.DataFrame, X: pd.DataFrame,
                        rep: int, fold_id: int, fold_seed: int,
                        tr_o: np.ndarray, te_o: np.ndarray,
                        targets: list[str], models: tuple[str, ...],
                        inner_trials: int):
    """单个外层折（按目标串行组合，兼容旧接口调用）。"""
    fold_rows, selected_rows = [], []
    pred_parts, selected_parts = [], []
    for tgt in targets:
        fr, sr, pp, sp = _run_one_unit(
            df, X, rep, fold_id, fold_seed, tr_o, te_o, tgt, models, inner_trials)
        fold_rows.extend(fr)
        selected_rows.extend(sr)
        pred_parts.extend(pp)
        selected_parts.extend(sp)
    return fold_rows, selected_rows, pred_parts, selected_parts


def run_nested_cv(df: pd.DataFrame | None = None,
                  n_repeats: int = 5,
                  n_folds: int = 5,
                  inner_trials: int = 30,
                  models: tuple[str, ...] = MAIN_MODELS,
                  targets: list[str] | None = None,
                  base_seed: int = C.RANDOM_STATE,
                  out_dir: Path | None = None,
                  n_jobs: int = 12,
                  verbose: bool = True,
                  use_checkpoints: bool | None = None) -> dict:
    """重复分组嵌套交叉验证（默认 5 × 5 外层折，内层 3 折分组 × 30 组无截断搜索，对齐 M6）。

    同时计算：
    * 每模型、每目标、每折外层测试指标（RMSE / MAE / Bias / R²）
    * 按内层验证 RMSE 自动选出的 ``nested_selected`` 折外预测（无选模泄漏！）
    * 1000 次按分子聚类 bootstrap 95% CI
    * 298 K 逐分子误差表（ΔfH°(298), S°(298), Cp(298)）
    * CV+（jackknife+/OOF 风格）保形预测覆盖率
    * 配对 Wilcoxon 与 Friedman–Nemenyi 检验
    """
    t_all = time.perf_counter()
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns or "H_rrho" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    X, cols = feature_builder.build_matrix(df)
    targets = list(targets or C.TARGET_ORDER)
    out = Path(out_dir or NESTED_DIR)
    out.mkdir(parents=True, exist_ok=True)
    if use_checkpoints is None:
        use_checkpoints = bool(inner_trials >= 10)
    ckpt_dir = (out / "checkpoints") if use_checkpoints else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    mol_all = df["molecule"].to_numpy()
    tasks = []
    for rep in range(n_repeats):
        rep_seed = base_seed + rep * 17
        for fold_id, (tr_o, te_o) in enumerate(
                group_kfold(mol_all, n_splits=n_folds, shuffle=True, seed=rep_seed)):
            fold_seed = rep_seed + fold_id
            for tgt in targets:
                tasks.append((rep, fold_id, fold_seed, tr_o, te_o, tgt))

    if verbose:
        print(f"[nested_cv] 启动 {n_repeats}×{n_folds} 外层折 × {len(targets)} 目标 = {len(tasks)} 计算单元 "
              f"(3-fold inner, inner_trials={inner_trials}, n_jobs={n_jobs}, checkpoints={use_checkpoints})",
              flush=True)

    results = joblib.Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0)(
        joblib.delayed(_run_one_unit)(
            df, X, rep, fid, fseed, tr_o, te_o, tgt, models, inner_trials, ckpt_dir)
        for rep, fid, fseed, tr_o, te_o, tgt in tasks
    )

    fold_rows: list[dict] = []
    selected_rows: list[dict] = []
    pred_parts: list[pd.DataFrame] = []
    selected_parts: list[pd.DataFrame] = []
    for fr, sr, pp, sp in results:
        fold_rows.extend(fr)
        selected_rows.extend(sr)
        pred_parts.extend(pp)
        selected_parts.extend(sp)
    if verbose:
        print(f"  {len(tasks)} outer folds done ({time.perf_counter()-t_all:.1f}s)", flush=True)

    fold_df = pd.DataFrame(fold_rows + selected_rows)
    oof_df = pd.concat(pred_parts + selected_parts, ignore_index=True)

    # 汇总表（每个 target × model：跨 25 折的均值 ± SD + 分子聚类 bootstrap 95% CI）
    sum_rows = []
    for tgt in targets:
        for name in list(models) + ["nested_selected"]:
            fsub = fold_df[(fold_df["target"] == tgt) & (fold_df["model"] == name)]
            psub = oof_df[(oof_df["target"] == tgt) & (oof_df["model"] == name)]
            if fsub.empty:
                continue
            rmse_pt, rmse_lo, rmse_hi = cluster_bootstrap_ci(psub, "rmse", n_boot=1000, seed=42)
            mae_pt, mae_lo, mae_hi = cluster_bootstrap_ci(psub, "mae", n_boot=1000, seed=43)
            r2_pt, r2_lo, r2_hi = cluster_bootstrap_ci(psub, "r2", n_boot=1000, seed=44)
            bias_pt, bias_lo, bias_hi = cluster_bootstrap_ci(psub, "bias", n_boot=1000, seed=45)
            # 每次 repeat 的整体折外 RMSE 均值 ± SD
            rep_rmses = []
            rep_r2s = []
            for r_id, gr in psub.groupby("repeat"):
                mm = evaluator.regression_metrics(gr["y_true"].to_numpy(float),
                                                  gr["y_pred"].to_numpy(float))
                rep_rmses.append(mm["rmse"])
                rep_r2s.append(mm["r2"])
            sel_counts = ""
            if name == "nested_selected" and "selected_family" in fsub.columns:
                vc = fsub["selected_family"].value_counts()
                sel_counts = "; ".join(f"{C.MODEL_SHORT.get(k, k)}:{int(v)}" for k, v in vc.items())
            sum_rows.append(dict(
                target=tgt, model=name,
                unit=C.TARGETS[tgt]["unit"],
                chem_acc_ref=CHEM_ACCURACY.get(tgt, np.nan),
                n_outer_folds=len(fsub),
                rmse_pooled=rmse_pt, rmse_ci_lo=rmse_lo, rmse_ci_hi=rmse_hi,
                rmse_fold_mean=float(fsub["rmse"].mean()),
                rmse_fold_sd=float(fsub["rmse"].std(ddof=1)),
                rmse_rep_mean=float(np.mean(rep_rmses)),
                rmse_rep_sd=float(np.std(rep_rmses, ddof=1)) if len(rep_rmses) > 1 else 0.0,
                mae_pooled=mae_pt, mae_ci_lo=mae_lo, mae_ci_hi=mae_hi,
                bias_pooled=bias_pt, bias_ci_lo=bias_lo, bias_ci_hi=bias_hi,
                r2_pooled=r2_pt, r2_ci_lo=r2_lo, r2_ci_hi=r2_hi,
                r2_fold_mean=float(fsub["r2"].mean()),
                r2_fold_sd=float(fsub["r2"].std(ddof=1)),
                r2_rep_mean=float(np.mean(rep_r2s)),
                r2_rep_sd=float(np.std(rep_r2s, ddof=1)) if len(rep_r2s) > 1 else 0.0,
                selected_family_dist=sel_counts,
            ))
    summary_df = pd.DataFrame(sum_rows)

    # 298 K 逐分子误差（M7：单独报告 ΔfH°(298), S°(298), Cp(298)）
    p298 = oof_df[(oof_df["model"] == "nested_selected")
                  & np.isclose(oof_df["T/K"], 298.0)].copy()
    err298 = (p298.groupby(["target", "molecule"], as_index=False)
              .agg(y_true=("y_true", "first"),
                   y_pred_mean=("y_pred", "mean"),
                   y_pred_sd=("y_pred", "std"),
                   abs_err_mean=("residual", lambda s: float(np.mean(np.abs(s)))),
                   rmse=("residual", lambda s: float(np.sqrt(np.mean(s ** 2)))),
                   bias=("residual", "mean"),
                   n_repeats=("repeat", "nunique")))
    err298_summary = (err298.groupby("target", as_index=False)
                      .agg(n_molecules=("molecule", "nunique"),
                           rmse_298=("bias", lambda s: float(np.sqrt(np.mean(s ** 2)))),
                           mae_298=("bias", lambda s: float(np.mean(np.abs(s)))),
                           median_ae_298=("bias", lambda s: float(np.median(np.abs(s)))),
                           p90_ae_298=("bias", lambda s: float(np.percentile(np.abs(s), 90))),
                           max_ae_298=("bias", lambda s: float(np.max(np.abs(s)))),
                           within_chem_acc=("bias", lambda s: np.nan)))
    for i, r in err298_summary.iterrows():
        thr = CHEM_ACCURACY.get(r["target"], np.nan)
        sub_t = err298[err298["target"] == r["target"]]
        if np.isfinite(thr) and len(sub_t):
            err298_summary.loc[i, "chem_acc_ref"] = thr
            err298_summary.loc[i, "within_chem_acc"] = float(
                np.mean(sub_t["bias"].abs() <= thr))

    # 配对统计检验
    wilcoxon_df, friedman_df = paired_stat_tests(oof_df, models=models)

    # CV+ 保形预测覆盖率（按每次 repeat 的 5 折 OOF 残差做留一折校准，零泄漏）
    cvplus_rows = []
    sel_oof = oof_df[oof_df["model"] == "nested_selected"]
    for tgt in targets:
        tsub = sel_oof[sel_oof["target"] == tgt]
        for alpha in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
            covs, widths = [], []
            for r_id, gr in tsub.groupby("repeat"):
                for fid in gr["fold"].unique():
                    cal = np.abs(gr.loc[gr["fold"] != fid, "residual"].to_numpy(float))
                    te_r = np.abs(gr.loc[gr["fold"] == fid, "residual"].to_numpy(float))
                    k_q = min(max(int(np.ceil((len(cal) + 1) * (1.0 - alpha))), 1), len(cal))
                    q = float(np.sort(cal)[k_q - 1])
                    covs.append(float(np.mean(te_r <= q)))
                    widths.append(2.0 * q)
            cvplus_rows.append(dict(
                target=tgt, alpha=alpha, nominal=1.0 - alpha,
                coverage_mean=float(np.mean(covs)),
                coverage_sd=float(np.std(covs, ddof=1)),
                width_mean=float(np.mean(widths)),
                width_sd=float(np.std(widths, ddof=1)),
            ))
    cvplus_df = pd.DataFrame(cvplus_rows)

    # 落盘
    fold_df.to_csv(out / "nested_cv_folds.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(out / "nested_cv_summary.csv", index=False, encoding="utf-8-sig")
    oof_df.to_csv(out / "nested_cv_oof_predictions.csv", index=False, encoding="utf-8-sig")
    err298.to_csv(out / "per_molecule_298K_errors.csv", index=False, encoding="utf-8-sig")
    err298_summary.to_csv(out / "summary_298K_errors.csv", index=False, encoding="utf-8-sig")
    wilcoxon_df.to_csv(out / "wilcoxon_paired_tests.csv", index=False, encoding="utf-8-sig")
    friedman_df.to_csv(out / "friedman_nemenyi_tests.csv", index=False, encoding="utf-8-sig")
    cvplus_df.to_csv(out / "cvplus_conformal_summary.csv", index=False, encoding="utf-8-sig")

    elapsed = time.perf_counter() - t_all
    if verbose:
        print(f"[nested_cv] 全部完成 ({elapsed:.1f}s) → {out}", flush=True)
    return dict(
        folds=fold_df, summary=summary_df, oof=oof_df,
        err298=err298, err298_summary=err298_summary,
        wilcoxon=wilcoxon_df, friedman=friedman_df,
        cvplus=cvplus_df, elapsed_s=elapsed,
    )


# ------------------------------------------------------------------ 2. 温区外推双口径对比（M5 / F-L）
def run_temperature_strict_vs_refit(df: pd.DataFrame | None = None,
                                    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
                                    max_trials: int = 30,
                                    models: tuple[str, ...] = MAIN_MODELS,
                                    canonical_metrics_csv: Path | None = C.METRIC_DIR_3 / "metrics_temperature3.csv",
                                    out_dir: Path | None = None,
                                    verbose: bool = True) -> dict:
    """温区协议：严格 <3000 K 训练与 train+val (<5000 K) 重拟合双上限对比（单一规范运行）。

    若 ``canonical_metrics_csv``（即 ``split3`` 的 30 组搜索规范产物）存在，直接读取其
    已锁定的最优超参数并在 ``seeds`` 上复评（以 ``seed=42`` 作为主规范锚点，同步报告多种子
    均值与标准差），保证 ``metrics_temperature3.csv``、``temperature_dual_summary.csv``、
    ``unified_four_protocols.csv`` 与正文图表 100% 同源无矛盾。
    """
    t0 = time.perf_counter()
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    X, cols = feature_builder.build_matrix(df)
    out = Path(out_dir or (NESTED_DIR / "temperature_dual"))
    out.mkdir(parents=True, exist_ok=True)

    canon_df = None
    if canonical_metrics_csv is not None and Path(canonical_metrics_csv).exists():
        canon_df = pd.read_csv(canonical_metrics_csv, encoding="utf-8-sig")

    T_arr = df["T/K"].to_numpy(float)
    tr, va, te = temperature_train_val_test(T_arr)
    trva = np.sort(np.concatenate([tr, va]))
    ge3000 = np.where(T_arr >= C.TEMP3_TRAIN_MAX)[0]

    rows = []
    curve_rows = []
    val_test_gap_rows = []

    for tgt in C.TARGET_ORDER:
        b_col = C.RESIDUAL_BASELINE.get(tgt)
        y = df[tgt].to_numpy(float)
        ok = np.isfinite(y)
        tr_a = tr[ok[tr]]
        va_a = va[ok[va]]
        te_a = te[ok[te]]
        trva_a = trva[ok[trva]]
        ge3_a = ge3000[ok[ge3000]]
        crosses = bool(C.TARGETS[tgt]["crosses_zero"])

        fill_tr = feature_builder.train_fill(df, tr_a)
        Xtr = residual.attach_baseline(df, X.iloc[tr_a].fillna(fill_tr), tr_a, b_col)
        Xva = residual.attach_baseline(df, X.iloc[va_a].fillna(fill_tr), va_a, b_col)
        Xte_nr = residual.attach_baseline(df, X.iloc[te_a].fillna(fill_tr), te_a, b_col)
        Xge3 = residual.attach_baseline(df, X.iloc[ge3_a].fillna(fill_tr), ge3_a, b_col)

        fill_trva = feature_builder.train_fill(df, trva_a)
        Xtrva = residual.attach_baseline(df, X.iloc[trva_a].fillna(fill_trva), trva_a, b_col)
        Xte_rf = residual.attach_baseline(df, X.iloc[te_a].fillna(fill_trva), te_a, b_col)

        best_per_model = {}
        for name in models:
            loaded_p = None
            loaded_v = None
            if canon_df is not None:
                sub_c = canon_df[(canon_df["target"] == tgt) & (canon_df["model"] == name)]
                if len(sub_c) and "best_params" in sub_c.columns and pd.notna(sub_c["best_params"].iloc[0]):
                    loaded_p = json.loads(str(sub_c["best_params"].iloc[0]))
                    if "hidden_layer_sizes" in loaded_p and isinstance(loaded_p["hidden_layer_sizes"], list):
                        loaded_p["hidden_layer_sizes"] = tuple(loaded_p["hidden_layer_sizes"])
                    loaded_v = float(sub_c["val_rmse"].iloc[0])
            if loaded_p is not None:
                best_per_model[name] = (loaded_p, loaded_v)
                continue

            cands = tuning.candidate_params(name, max_trials=max_trials)

            def _eval_t(p):
                p_run = dict(p)
                if name in ("random_forest", "xgboost"):
                    p_run["n_jobs"] = 1
                _, pv = T._fit_predict(name, Xtr, y[tr_a], Xva, seeds[0],
                                       baseline_col=b_col, params=p_run)
                return p, float(np.sqrt(np.mean((pv - y[va_a]) ** 2)))

            if len(cands) > 2:
                scored = joblib.Parallel(n_jobs=6)(joblib.delayed(_eval_t)(p) for p in cands)
            else:
                scored = [_eval_t(p) for p in cands]
            best_p, best_v_rmse = {}, np.inf
            for p, rv in scored:
                if np.isfinite(rv) and rv < best_v_rmse:
                    best_v_rmse = rv
                    best_p = p
            best_per_model[name] = (best_p, best_v_rmse)

        # 按规范验证段 RMSE 选出主模型族（与 metrics_temperature3.csv 严格一致）
        sel_model = min(best_per_model, key=lambda m: best_per_model[m][1])

        for name in models:
            params, _ = best_per_model[name]
            for s in seeds:
                # 1) 严格 <3000 K 训练（无重拟合）
                est_nr, p_va = T._fit_predict(name, Xtr, y[tr_a], Xva, s,
                                              baseline_col=b_col, params=params)
                p_te_nr = np.asarray(est_nr.predict(Xte_nr), float)
                m_va = evaluator.regression_metrics(y[va_a], p_va, crosses_zero=crosses)
                m_nr = evaluator.regression_metrics(y[te_a], p_te_nr, crosses_zero=crosses)
                # 2) train+val (<5000 K) 重拟合
                _, p_te_rf = T._fit_predict(name, Xtrva, y[trva_a], Xte_rf, s,
                                            baseline_col=b_col, params=params)
                m_rf = evaluator.regression_metrics(y[te_a], p_te_rf, crosses_zero=crosses)

                for regime, mm in (("strict_lt3000K", m_nr), ("refit_lt5000K", m_rf)):
                    rows.append(dict(
                        target=tgt, model=name, selected=(name == sel_model),
                        regime=regime, seed=s,
                        val_rmse=m_va["rmse"], val_r2=m_va["r2"],
                        rmse=mm["rmse"], mae=mm["mae"], bias=mm["bias"],
                        r2=mm["r2"],
                        same_model_gap_r2=m_va["r2"] - m_nr["r2"],
                        same_model_gap_rmse=m_nr["rmse"] - m_va["rmse"],
                    ))

                if s == seeds[0]:
                    val_test_gap_rows.append(dict(
                        protocol="temperature3", target=tgt, model=name,
                        selected=(name == sel_model),
                        val_r2=m_va["r2"], val_rmse=m_va["rmse"],
                        test_norefit_r2=m_nr["r2"], test_norefit_rmse=m_nr["rmse"],
                        test_refit_r2=m_rf["r2"], test_refit_rmse=m_rf["rmse"],
                        gap_r2_same_model=m_va["r2"] - m_nr["r2"],
                        gap_rmse_same_model=m_nr["rmse"] - m_va["rmse"],
                    ))
                    if name == sel_model:
                        p_ge3 = np.asarray(est_nr.predict(Xge3), float)
                        # 记录 3000-6000 K 逐温度点 RMSE（strict <3000 K）与 ≥5000 K（refit <5000 K）
                        t_ge3 = T_arr[ge3_a]
                        for tv in np.unique(t_ge3):
                            mk = np.isclose(t_ge3, tv)
                            curve_rows.append(dict(
                                target=tgt, model=name, regime="strict_lt3000K",
                                T_K=float(tv), n=int(mk.sum()),
                                rmse=float(np.sqrt(np.mean((p_ge3[mk] - y[ge3_a][mk]) ** 2))),
                                mae=float(np.mean(np.abs(p_ge3[mk] - y[ge3_a][mk]))),
                                bias=float(np.mean(p_ge3[mk] - y[ge3_a][mk])),
                            ))
                        t_te = T_arr[te_a]
                        for tv in np.unique(t_te):
                            mk = np.isclose(t_te, tv)
                            curve_rows.append(dict(
                                target=tgt, model=name, regime="refit_lt5000K",
                                T_K=float(tv), n=int(mk.sum()),
                                rmse=float(np.sqrt(np.mean((p_te_rf[mk] - y[te_a][mk]) ** 2))),
                                mae=float(np.mean(np.abs(p_te_rf[mk] - y[te_a][mk]))),
                                bias=float(np.mean(p_te_rf[mk] - y[te_a][mk])),
                            ))
        if verbose:
            print(f"  [temp_dual] {tgt:>13s} sel={sel_model}", flush=True)

    raw_df = pd.DataFrame(rows)
    s0 = seeds[0]
    s0_df = (raw_df[raw_df["seed"] == s0]
             .set_index(["target", "model", "regime"])[["rmse", "r2", "val_rmse", "val_r2"]]
             .rename(columns={"rmse": "rmse_canon", "r2": "r2_canon",
                              "val_rmse": "val_rmse_canon", "val_r2": "val_r2_canon"}))
    sum_df = (raw_df.groupby(["target", "model", "selected", "regime"], as_index=False)
              .agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                   mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
                   r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                   bias_mean=("bias", "mean"),
                   val_rmse_mean=("val_rmse", "mean"),
                   val_r2_mean=("val_r2", "mean"),
                   same_model_gap_r2=("same_model_gap_r2", "mean"),
                   same_model_gap_rmse=("same_model_gap_rmse", "mean")))
    sum_df = sum_df.merge(s0_df.reset_index(), on=["target", "model", "regime"], how="left")
    curve_df = pd.DataFrame(curve_rows)
    gap_df = pd.DataFrame(val_test_gap_rows)

    raw_df.to_csv(out / "temperature_dual_raw.csv", index=False, encoding="utf-8-sig")
    sum_df.to_csv(out / "temperature_dual_summary.csv", index=False, encoding="utf-8-sig")
    curve_df.to_csv(out / "temperature_error_vs_T.csv", index=False, encoding="utf-8-sig")
    gap_df.to_csv(out / "temperature_val_test_gap.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"[temp_dual] 完成 ({time.perf_counter()-t0:.1f}s) → {out}", flush=True)
    return dict(raw=raw_df, summary=sum_df, curve=curve_df, gap=gap_df)


# ------------------------------------------------------------------ 3. 统一四协议对照（修复表 5 统计量不一致）
def run_unified_four_protocols(df: pd.DataFrame | None = None,
                               nested_summary: pd.DataFrame | None = None,
                               temp_summary: pd.DataFrame | None = None,
                               models: tuple[str, ...] = MAIN_MODELS,
                               seed: int = C.RANDOM_STATE,
                               out_dir: Path | None = None,
                               verbose: bool = True) -> dict:
    """四协议采用**完全一致的统计量**（全部为按验证段选出的单一模型 + 并列四族均值），消除表 5 不一致。

    四协议：
    1. ``random8:2``：行级随机 8:2（训练集内切 15% 作验证段选模，4 曲线用 RRHO 残差）
    2. ``nested_5x5``：5×5 重复分组嵌套交叉验证（内层选模，无泄漏）
    3. ``molecule3``：单次整分子 70/15/15（验证段选模）
    4. ``temperature3_strict`` / ``temperature3_refit``：温区外推（<3000 K 与 <5000 K 均列）
    """
    t0 = time.perf_counter()
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    X, cols = feature_builder.build_matrix(df)
    out = Path(out_dir or (NESTED_DIR / "four_protocols"))
    out.mkdir(parents=True, exist_ok=True)

    # 1) 随机 8:2（5 次重复，每次按验证段 RMSE 选模型，4 曲线统一用 RESIDUAL_BASELINE）
    rand_rows = []
    for rep in range(5):
        s = seed + rep
        tr_full, te = random_holdout(len(df), test_size=0.20, seed=s)
        tr, va = train_test_split(tr_full, test_size=0.15, random_state=s)
        tr, va, te = np.sort(tr), np.sort(va), np.sort(te)
        for tgt in C.TARGET_ORDER:
            b_col = C.RESIDUAL_BASELINE.get(tgt)
            y = df[tgt].to_numpy(float)
            ok = np.isfinite(y)
            tr_a, va_a, te_a = tr[ok[tr]], va[ok[va]], te[ok[te]]
            fill = feature_builder.train_fill(df, tr_a)
            Xtr = residual.attach_baseline(df, X.iloc[tr_a].fillna(fill), tr_a, b_col)
            Xva = residual.attach_baseline(df, X.iloc[va_a].fillna(fill), va_a, b_col)
            Xte = residual.attach_baseline(df, X.iloc[te_a].fillna(fill), te_a, b_col)
            best_v, best_rec = np.inf, None
            for name in models:
                est, pv = T._fit_predict(name, Xtr, y[tr_a], Xva, s, baseline_col=b_col)
                pt = np.asarray(est.predict(Xte), float)
                mv = evaluator.regression_metrics(y[va_a], pv)
                mt = evaluator.regression_metrics(y[te_a], pt)
                rec = dict(protocol="random8:2", repeat=rep, target=tgt, model=name,
                           val_rmse=mv["rmse"], rmse=mt["rmse"], mae=mt["mae"], r2=mt["r2"],
                           selected=False)
                rand_rows.append(rec)
                if mv["rmse"] < best_v:
                    best_v = mv["rmse"]
                    best_rec = rec
            if best_rec is not None:
                best_rec["selected"] = True
    rand_df = pd.DataFrame(rand_rows)
    rand_df.to_csv(out / "random82_repeated.csv", index=False, encoding="utf-8-sig")

    # 汇总四协议：同时产出 (a) 每模型均值表（用于秩翻转计算）和 (b) 统一统计量对照表
    # 读取或传入 nested_summary 与 temp_summary
    if nested_summary is None and (NESTED_DIR / "nested_cv_summary.csv").exists():
        nested_summary = pd.read_csv(NESTED_DIR / "nested_cv_summary.csv", encoding="utf-8-sig")
    if temp_summary is None and (NESTED_DIR / "temperature_dual" / "temperature_dual_summary.csv").exists():
        temp_summary = pd.read_csv(NESTED_DIR / "temperature_dual" / "temperature_dual_summary.csv",
                                   encoding="utf-8-sig")

    # 随机口径：每模型均值 & 选模均值
    r_mod = (rand_df.groupby(["target", "model"], as_index=False)
             .agg(rmse=("rmse", "mean"), mae=("mae", "mean"), r2=("r2", "mean")))
    r_sel = (rand_df[rand_df["selected"]].groupby("target", as_index=False)
             .agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
                  mae=("mae", "mean"), r2=("r2", "mean"), r2_sd=("r2", "std")))

    # 模型秩翻转（Random 8:2 vs Nested 5x5 Grouped CV，28 个 (target, model) 对，按 RMSE 升序排名）
    rank_rows = []
    if nested_summary is not None:
        n_mod = nested_summary[nested_summary["model"].isin(models)][
            ["target", "model", "rmse_pooled", "r2_pooled"]].rename(
                columns={"rmse_pooled": "rmse", "r2_pooled": "r2"})
        for proto_name, tab in (("random8:2", r_mod), ("nested_5x5", n_mod)):
            d = tab.copy()
            d["protocol"] = proto_name
            d["rank_rmse"] = d.groupby("target")["rmse"].rank(ascending=True, method="average")
            rank_rows.append(d[["protocol", "target", "model", "rmse", "r2", "rank_rmse"]])
        if temp_summary is not None:
            for reg in ("strict_lt3000K", "refit_lt5000K"):
                r_col = "rmse_canon" if "rmse_canon" in temp_summary.columns else "rmse_mean"
                r2_col = "r2_canon" if "r2_canon" in temp_summary.columns else "r2_mean"
                ts = temp_summary[temp_summary["regime"] == reg][
                    ["target", "model", r_col, r2_col]].rename(
                        columns={r_col: "rmse", r2_col: "r2"})
                ts["protocol"] = f"temp_{reg}"
                ts["rank_rmse"] = ts.groupby("target")["rmse"].rank(ascending=True, method="average")
                rank_rows.append(ts[["protocol", "target", "model", "rmse", "r2", "rank_rmse"]])
    rank_df = pd.concat(rank_rows, ignore_index=True) if rank_rows else pd.DataFrame()
    rank_df.to_csv(out / "protocol_model_ranks.csv", index=False, encoding="utf-8-sig")

    # 计算 Random vs Nested 5×5 的 Spearman 秩相关与单目标冠军更换数
    rank_stats = {}
    if not rank_df.empty and {"random8:2", "nested_5x5"} <= set(rank_df["protocol"]):
        p1 = rank_df[rank_df["protocol"] == "random8:2"].set_index(["target", "model"])
        p2 = rank_df[rank_df["protocol"] == "nested_5x5"].set_index(["target", "model"])
        common = p1.index.intersection(p2.index)
        rho_rank, p_rank = stats.spearmanr(p1.loc[common, "rank_rmse"],
                                           p2.loc[common, "rank_rmse"])
        w1 = p1["rank_rmse"].unstack().idxmin(axis=1)
        w2 = p2["rank_rmse"].unstack().idxmin(axis=1)
        n_flip = int((w1 != w2).sum())
        rank_stats = dict(
            spearman_rank_rho=float(rho_rank),
            spearman_rank_p=float(p_rank),
            top1_winner_flips=n_flip,
            total_targets=len(w1),
            mean_rank_random=p1["rank_rmse"].unstack().mean(axis=0).to_dict(),
            mean_rank_nested=p2["rank_rmse"].unstack().mean(axis=0).to_dict(),
        )
        (out / "rank_flip_stats.json").write_text(
            json.dumps(rank_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # 组装统一四协议表（每列均含同统计量：selected 模型 + 4-family 均值）
    unified_rows = []
    for tgt in C.TARGET_ORDER:
        rec = dict(target=tgt, unit=C.TARGETS[tgt]["unit"])
        rs = r_sel[r_sel["target"] == tgt]
        rm = r_mod[r_mod["target"] == tgt]
        if len(rs):
            rec["random_sel_rmse"] = float(rs["rmse"].iloc[0])
            rec["random_sel_r2"] = float(rs["r2"].iloc[0])
            rec["random_4mean_rmse"] = float(rm["rmse"].mean())
            rec["random_4mean_r2"] = float(rm["r2"].mean())
        if nested_summary is not None:
            ns = nested_summary[(nested_summary["target"] == tgt) &
                                (nested_summary["model"] == "nested_selected")]
            nm = nested_summary[(nested_summary["target"] == tgt) &
                                (nested_summary["model"].isin(models))]
            if len(ns):
                rec["nested_sel_rmse"] = float(ns["rmse_pooled"].iloc[0])
                rec["nested_sel_rmse_lo"] = float(ns["rmse_ci_lo"].iloc[0])
                rec["nested_sel_rmse_hi"] = float(ns["rmse_ci_hi"].iloc[0])
                rec["nested_sel_r2"] = float(ns["r2_pooled"].iloc[0])
                rec["nested_4mean_rmse"] = float(nm["rmse_pooled"].mean())
                rec["nested_4mean_r2"] = float(nm["r2_pooled"].mean())
        if temp_summary is not None:
            r_col = "rmse_canon" if "rmse_canon" in temp_summary.columns else "rmse_mean"
            r2_col = "r2_canon" if "r2_canon" in temp_summary.columns else "r2_mean"
            for reg, prefix in (("strict_lt3000K", "temp_strict"),
                                ("refit_lt5000K", "temp_refit")):
                ts_s = temp_summary[(temp_summary["target"] == tgt) &
                                    (temp_summary["regime"] == reg) &
                                    (temp_summary["selected"])]
                ts_m = temp_summary[(temp_summary["target"] == tgt) &
                                    (temp_summary["regime"] == reg)]
                if len(ts_s):
                    rec[f"{prefix}_sel_model"] = str(ts_s["model"].iloc[0])
                    rec[f"{prefix}_sel_rmse"] = float(ts_s[r_col].iloc[0])
                    rec[f"{prefix}_sel_r2"] = float(ts_s[r2_col].iloc[0])
                    rec[f"{prefix}_sel_rmse_5seed"] = float(ts_s["rmse_mean"].iloc[0])
                    rec[f"{prefix}_sel_rmse_sd"] = float(ts_s["rmse_sd"].iloc[0])
                    rec[f"{prefix}_4mean_rmse"] = float(ts_m[r_col].mean())
                    rec[f"{prefix}_4mean_r2"] = float(ts_m[r2_col].mean())
        unified_rows.append(rec)
    unified_df = pd.DataFrame(unified_rows)
    unified_df.to_csv(out / "unified_four_protocols.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"[four_protocols] 完成 ({time.perf_counter()-t0:.1f}s) → {out}", flush=True)
    return dict(unified=unified_df, ranks=rank_df, rank_stats=rank_stats)


# ------------------------------------------------------------------ 4. LOFO / LOEO（M6c / F-K）
def run_lofo_loeo(df: pd.DataFrame | None = None,
                  model_name: str = "xgboost",
                  seed: int = C.RANDOM_STATE,
                  out_dir: Path | None = None,
                  verbose: bool = True) -> dict:
    """留一化学族（LOFO）与留一元素（LOEO）外推，覆盖全部 7 目标（回应 M6c 与 F-K）。"""
    t0 = time.perf_counter()
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    X, cols = feature_builder.build_matrix(df)
    meta = diagnostics.molecule_meta(df).set_index("molecule")
    df_fam = df["molecule"].map(meta["family"]).to_numpy()
    df_els = df["molecule"].map(meta["elements"]).to_numpy()
    out = Path(out_dir or (NESTED_DIR / "lofo_loeo"))
    out.mkdir(parents=True, exist_ok=True)

    # LOFO：对分子数 >= 3 的化学族逐一整体留出（少于 3 个分子的极小族归入 minor_families 一并留出）
    fam_counts = meta["family"].value_counts()
    major_fams = [f for f, cnt in fam_counts.items() if cnt >= 3]
    minor_fams = [f for f, cnt in fam_counts.items() if cnt < 3]

    lofo_rows = []
    fam_groups = [(f, np.isin(df_fam, [f])) for f in major_fams]
    if minor_fams:
        fam_groups.append(("minor_combined", np.isin(df_fam, minor_fams)))

    for fam_name, te_mask in fam_groups:
        tr_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]
        n_mol_te = int(df.iloc[te_idx]["molecule"].nunique())
        for tgt in C.TARGET_ORDER:
            b_col = C.RESIDUAL_BASELINE.get(tgt)
            y = df[tgt].to_numpy(float)
            ok = np.isfinite(y)
            tr_a, te_a = tr_idx[ok[tr_idx]], te_idx[ok[te_idx]]
            Xtr, Xte = T._prepare_fold(df, X, tr_a, te_a, b_col)
            _, p = T._fit_predict(model_name, Xtr, y[tr_a], Xte, seed, baseline_col=b_col)
            mm = evaluator.regression_metrics(y[te_a], p,
                                              crosses_zero=bool(C.TARGETS[tgt]["crosses_zero"]))
            rmse_l0 = (float(np.sqrt(np.mean((df[b_col].to_numpy(float)[te_a] - y[te_a]) ** 2)))
                       if b_col else np.nan)
            lofo_rows.append(dict(
                scheme="LOFO", group=fam_name, target=tgt, model=model_name,
                n_mol_test=n_mol_te, n_test=len(te_a),
                rmse=mm["rmse"], mae=mm["mae"], bias=mm["bias"], r2=mm["r2"],
                rmse_l0=rmse_l0,
            ))

    # LOEO：按 config.ELEMENT_HOLDOUT_ELEMENTS 逐一整体留出含该元素的全部分子
    loeo_rows = []
    for elem in C.ELEMENT_HOLDOUT_ELEMENTS:
        te_mask = np.array([elem in s.split(";") for s in df_els], dtype=bool)
        if te_mask.sum() < 20 or (~te_mask).sum() < 200:
            continue
        tr_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]
        n_mol_te = int(df.iloc[te_idx]["molecule"].nunique())
        for tgt in C.TARGET_ORDER:
            b_col = C.RESIDUAL_BASELINE.get(tgt)
            y = df[tgt].to_numpy(float)
            ok = np.isfinite(y)
            tr_a, te_a = tr_idx[ok[tr_idx]], te_idx[ok[te_idx]]
            Xtr, Xte = T._prepare_fold(df, X, tr_a, te_a, b_col)
            _, p = T._fit_predict(model_name, Xtr, y[tr_a], Xte, seed, baseline_col=b_col)
            mm = evaluator.regression_metrics(y[te_a], p,
                                              crosses_zero=bool(C.TARGETS[tgt]["crosses_zero"]))
            rmse_l0 = (float(np.sqrt(np.mean((df[b_col].to_numpy(float)[te_a] - y[te_a]) ** 2)))
                       if b_col else np.nan)
            loeo_rows.append(dict(
                scheme="LOEO", group=elem, target=tgt, model=model_name,
                n_mol_test=n_mol_te, n_test=len(te_a),
                rmse=mm["rmse"], mae=mm["mae"], bias=mm["bias"], r2=mm["r2"],
                rmse_l0=rmse_l0,
            ))

    lofo_df = pd.DataFrame(lofo_rows)
    loeo_df = pd.DataFrame(loeo_rows)
    lofo_df.to_csv(out / "lofo_metrics.csv", index=False, encoding="utf-8-sig")
    loeo_df.to_csv(out / "loeo_metrics.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"[lofo_loeo] 完成 ({time.perf_counter()-t0:.1f}s) → {out}", flush=True)
    return dict(lofo=lofo_df, loeo=loeo_df)


# ------------------------------------------------------------------ 5. 学习曲线（F-F）
def run_learning_curve(df: pd.DataFrame | None = None,
                       sizes: tuple[int, ...] = (20, 40, 60, 80, 100, 111),
                       n_repeats: int = 5,
                       models: tuple[str, ...] = ("random_forest", "xgboost", "neural_network"),
                       base_seed: int = C.RANDOM_STATE,
                       out_dir: Path | None = None,
                       verbose: bool = True) -> pd.DataFrame:
    """分子数学习曲线（20 → 111 训练分子，固定留出测试分子评估，回应图 ★F-F）。"""
    t0 = time.perf_counter()
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    X, cols = feature_builder.build_matrix(df)
    out = Path(out_dir or (NESTED_DIR / "learning_curve"))
    out.mkdir(parents=True, exist_ok=True)

    mol_all = df["molecule"].to_numpy()
    rows = []
    for rep in range(n_repeats):
        s = base_seed + rep * 13
        tr_all, va_all, te_all = molecule_holdout_three_way(mol_all, seed=s)
        pool_mols = np.sort(pd.unique(mol_all[tr_all]))
        rng = np.random.default_rng(s + 999)
        perm_mols = pool_mols[rng.permutation(len(pool_mols))]

        for n_m in sizes:
            use_m = perm_mols[:min(n_m, len(perm_mols))]
            tr_sub = tr_all[np.isin(mol_all[tr_all], use_m)]
            for tgt in C.TARGET_ORDER:
                b_col = C.RESIDUAL_BASELINE.get(tgt)
                y = df[tgt].to_numpy(float)
                ok = np.isfinite(y)
                tr_a = tr_sub[ok[tr_sub]]
                te_a = te_all[ok[te_all]]
                Xtr, Xte = T._prepare_fold(df, X, tr_a, te_a, b_col)
                for name in models:
                    _, p = T._fit_predict(name, Xtr, y[tr_a], Xte, s, baseline_col=b_col)
                    mm = evaluator.regression_metrics(y[te_a], p)
                    rows.append(dict(
                        repeat=rep, n_train_molecules=len(use_m),
                        n_train_rows=len(tr_a), n_test_rows=len(te_a),
                        target=tgt, model=name,
                        rmse=mm["rmse"], mae=mm["mae"], r2=mm["r2"],
                    ))
        if verbose:
            print(f"  [learning_curve] repeat {rep+1}/{n_repeats} done", flush=True)

    raw = pd.DataFrame(rows)
    agg = (raw.groupby(["target", "model", "n_train_molecules"], as_index=False)
           .agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
                r2_mean=("r2", "mean"), r2_sd=("r2", "std")))
    raw.to_csv(out / "learning_curve_raw.csv", index=False, encoding="utf-8-sig")
    agg.to_csv(out / "learning_curve_summary.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"[learning_curve] 完成 ({time.perf_counter()-t0:.1f}s) → {out}", flush=True)
    return agg


__all__ = [
    "NESTED_DIR", "MAIN_MODELS", "CHEM_ACCURACY",
    "cluster_bootstrap_ci", "paired_stat_tests",
    "run_nested_cv", "run_temperature_strict_vs_refit",
    "run_unified_four_protocols", "run_lofo_loeo", "run_learning_curve",
]
