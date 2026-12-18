#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""N5 & N6 修订重算脚本：温区固定划分 159 分子聚类 Bootstrap 95% CI 与四协议排秩 Spearman ρ 置信区间。

注意：
  - 严格解决 N5 伪重复问题：温区外推划分（T<3000 / 3000-5000 / >=5000 K）固定，
    5 种子仅改变随机初始化（± SD 为 0），不代表抽样不确定性。
  - 在测试集（T >= 5000 K，全部 159 个分子）上以整分子为聚类块做 B=1000 次聚类 bootstrap，
    报告温区严格口径与重拟合口径的 RMSE [95% CI]，以及四协议跨协议排秩 Spearman ρ [95% CI]。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triatomic_thermo import (  # noqa: E402
    config as C,
    data_splitter,
    evaluator,
    feature_builder,
    nested_cv,
    residual,
    statistical_thermo,
    trainer as T,
)

OUT = C.OUT_SPLIT3 / "nested_cv"
FOUR_DIR = OUT / "four_protocols"
FOUR_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf"]
MODELS = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
SEEDS = (42, 43, 44, 45, 46)


def _load_canon_params() -> dict[tuple[str, str], dict]:
    """从 metrics_temperature3.csv 读取各 (target, model) 的规范调优超参。"""
    p = C.OUT_SPLIT3 / "metrics" / "metrics_temperature3.csv"
    df_m = pd.read_csv(p, encoding="utf-8-sig")
    out = {}
    for _, r in df_m.iterrows():
        tgt, mod = str(r["target"]), str(r["model"])
        if mod in MODELS and pd.notna(r.get("best_params")):
            bp = json.loads(str(r["best_params"]))
            if "hidden_layer_sizes" in bp and isinstance(bp["hidden_layer_sizes"], list):
                bp["hidden_layer_sizes"] = tuple(bp["hidden_layer_sizes"])
            out[(tgt, mod)] = bp
    return out


def compute_temp_cluster_ci_and_spearman(n_boot: int = 1000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df.columns or "H_rrho" not in df.columns:
        df = statistical_thermo.build_physics_features(df)
    X, _ = feature_builder.build_matrix(df)
    canon_params = _load_canon_params()

    tr, va, te = data_splitter.temperature_train_val_test(df["T/K"].to_numpy(float))
    trva = np.sort(np.concatenate([tr, va]))
    mols_all = df["molecule"].to_numpy()
    temps_all = df["T/K"].to_numpy(float)

    tdr = pd.read_csv(OUT / "temperature_dual" / "temperature_dual_raw.csv")
    # Find canonical seed-42 selected model per target for strict regime
    tdr42_strict = tdr[(tdr["regime"] == "strict_lt3000K") & (tdr["seed"] == 42)]
    sel_strict_map = (
        tdr42_strict.sort_values("val_rmse").groupby("target").first()["model"].to_dict()
    )
    tdr42_refit = tdr[(tdr["regime"] == "refit_lt5000K") & (tdr["seed"] == 42)]
    # In temperature_dual, refit selects the same validation winner from <5000 K / val_rmse
    sel_refit_map = sel_strict_map.copy()

    # Store per-row test predictions averaged over 5 seeds for cluster bootstrap & Spearman CI
    # Dict key: (regime, target, model) -> DataFrame(molecule, y_true, y_pred)
    temp_preds: dict[tuple[str, str, str], pd.DataFrame] = {}
    ci_rows = []

    for tgt in TARGETS:
        b_col = C.RESIDUAL_BASELINE.get(tgt)
        y = df[tgt].to_numpy(float)
        ok = np.isfinite(y)
        tr_a, va_a, te_a, trva_a = tr[ok[tr]], va[ok[va]], te[ok[te]], trva[ok[trva]]
        crosses = bool(C.TARGETS[tgt]["crosses_zero"])

        fill_tr = feature_builder.train_fill(df, tr_a)
        Xtr = residual.attach_baseline(df, X.iloc[tr_a].fillna(fill_tr), tr_a, b_col)
        Xte_nr = residual.attach_baseline(df, X.iloc[te_a].fillna(fill_tr), te_a, b_col)

        fill_trva = feature_builder.train_fill(df, trva_a)
        Xtrva = residual.attach_baseline(df, X.iloc[trva_a].fillna(fill_trva), trva_a, b_col)
        Xte_rf = residual.attach_baseline(df, X.iloc[te_a].fillna(fill_trva), te_a, b_col)

        for mod in MODELS:
            params = canon_params.get((tgt, mod))
            preds_nr_seeds, preds_rf_seeds = [], []
            for sd in SEEDS:
                _, p_nr = T._fit_predict(mod, Xtr, y[tr_a], Xte_nr, sd, baseline_col=b_col, params=params)
                _, p_rf = T._fit_predict(mod, Xtrva, y[trva_a], Xte_rf, sd, baseline_col=b_col, params=params)
                preds_nr_seeds.append(p_nr)
                preds_rf_seeds.append(p_rf)

            for reg, p_list in (("strict_lt3000K", preds_nr_seeds), ("refit_lt5000K", preds_rf_seeds)):
                p_mean = np.mean(np.vstack(p_list), axis=0)
                pdf = pd.DataFrame({
                    "molecule": mols_all[te_a],
                    "T/K": temps_all[te_a],
                    "y_true": y[te_a],
                    "y_pred": p_mean,
                    "sq_err": (p_mean - y[te_a]) ** 2,
                })
                temp_preds[(reg, tgt, mod)] = pdf
                r_pt, r_lo, r_hi = nested_cv.cluster_bootstrap_ci(pdf, "rmse", n_boot=n_boot, seed=seed)
                r2_pt, r2_lo, r2_hi = nested_cv.cluster_bootstrap_ci(pdf, "r2", n_boot=n_boot, seed=seed + 1)
                ci_rows.append(dict(
                    target=tgt, regime=reg, model=mod, is_selected=(mod == sel_strict_map[tgt]),
                    n_rows=len(pdf), n_molecules=int(pdf["molecule"].nunique()),
                    rmse=r_pt, rmse_ci_lo=r_lo, rmse_ci_hi=r_hi,
                    r2=r2_pt, r2_ci_lo=r2_lo, r2_ci_hi=r2_hi,
                ))

        # Add convenience rows with model='selected'
        for reg, sel_m in (("strict_lt3000K", sel_strict_map[tgt]), ("refit_lt5000K", sel_refit_map[tgt])):
            pdf = temp_preds[(reg, tgt, sel_m)]
            r_pt, r_lo, r_hi = nested_cv.cluster_bootstrap_ci(pdf, "rmse", n_boot=n_boot, seed=seed)
            r2_pt, r2_lo, r2_hi = nested_cv.cluster_bootstrap_ci(pdf, "r2", n_boot=n_boot, seed=seed + 1)
            ci_rows.append(dict(
                target=tgt, regime=reg, model="selected", is_selected=True,
                n_rows=len(pdf), n_molecules=int(pdf["molecule"].nunique()),
                rmse=r_pt, rmse_ci_lo=r_lo, rmse_ci_hi=r_hi,
                r2=r2_pt, r2_ci_lo=r2_lo, r2_ci_hi=r2_hi,
                selected_family=sel_m,
            ))

    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(FOUR_DIR / "temp_159mol_bootstrap_ci.csv", index=False, encoding="utf-8-sig")

    # ---- Compute 159-molecule cluster bootstrap 95% CI on cross-protocol Spearman rho (28 cells)
    oof = pd.read_csv(OUT / "nested_cv_oof_predictions.csv",
                      usecols=["target", "model", "molecule", "residual"])
    oof = oof[oof["model"].isin(MODELS)].copy()
    oof["sq_err"] = oof["residual"] ** 2
    ncv_mol_stats = oof.groupby(["molecule", "target", "model"], as_index=False).agg(
        ss=("sq_err", "sum"), n=("sq_err", "count")
    )

    uniq_mols = np.sort(df["molecule"].unique())
    n_mols = len(uniq_mols)
    mol_to_id = {m: i for i, m in enumerate(uniq_mols)}

    # Build molecule-indexed tensors (n_mols, 7, 4) of (sum_sq, count) for Nested, TempStrict, TempRefit
    def _build_tensor(mol_ss_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ss = np.zeros((n_mols, len(TARGETS), len(MODELS)), dtype=float)
        cnt = np.zeros((n_mols, len(TARGETS), len(MODELS)), dtype=float)
        t_idx = {t: i for i, t in enumerate(TARGETS)}
        m_idx = {m: i for i, m in enumerate(MODELS)}
        for r in mol_ss_df.itertuples(index=False):
            if r.target in t_idx and r.model in m_idx and r.molecule in mol_to_id:
                mi, ti, ki = mol_to_id[r.molecule], t_idx[r.target], m_idx[r.model]
                ss[mi, ti, ki] += float(r.ss)
                cnt[mi, ti, ki] += float(r.n)
        return ss, cnt

    ss_ncv, cnt_ncv = _build_tensor(ncv_mol_stats)

    def _build_temp_tensor(reg: str) -> tuple[np.ndarray, np.ndarray]:
        rows_t = []
        for tgt in TARGETS:
            for mod in MODELS:
                g = temp_preds[(reg, tgt, mod)].groupby("molecule", as_index=False).agg(
                    ss=("sq_err", "sum"), n=("sq_err", "count")
                )
                g["target"] = tgt
                g["model"] = mod
                rows_t.append(g)
        return _build_tensor(pd.concat(rows_t, ignore_index=True))

    ss_ts, cnt_ts = _build_temp_tensor("strict_lt3000K")
    ss_tr, cnt_tr = _build_temp_tensor("refit_lt5000K")

    # Random 8:2 rank tensor per repeat (5, 7, 4) -> observed mean RMSE across 5 repeats
    r82 = pd.read_csv(FOUR_DIR / "random82_repeated.csv")
    r82_rmse_rep = np.zeros((5, len(TARGETS), len(MODELS)), dtype=float)
    for ti, tgt in enumerate(TARGETS):
        for ki, mod in enumerate(MODELS):
            sub_r = r82[(r82["target"] == tgt) & (r82["model"] == mod)].sort_values("repeat")
            r82_rmse_rep[:, ti, ki] = sub_r["rmse"].to_numpy(float)[:5]
    r82_obs_rmse = r82_rmse_rep.mean(axis=0)  # (7, 4)

    def _ranks_28(rmse_mat: np.ndarray) -> np.ndarray:
        # Rank within each target (axis=1) using scipy.stats.rankdata equivalent
        from scipy.stats import rankdata
        rk = np.zeros_like(rmse_mat)
        for ti in range(rmse_mat.shape[0]):
            rk[ti] = rankdata(rmse_mat[ti], method="average")
        return rk.ravel()

    # Observed Spearman using matched protocol RMSEs (note: round2_recompute uses mean RMSE across folds/repeats)
    obs_rmse_ncv = np.sqrt(ss_ncv.sum(axis=0) / np.maximum(cnt_ncv.sum(axis=0), 1))
    obs_rmse_ts = np.sqrt(ss_ts.sum(axis=0) / np.maximum(cnt_ts.sum(axis=0), 1))
    obs_rmse_tr = np.sqrt(ss_tr.sum(axis=0) / np.maximum(cnt_tr.sum(axis=0), 1))

    # For strict consistency with round2_recompute (5-rep/5-seed mean ranks): use nested_cv_summary rep_mean and tdr mean
    ncv_sum = pd.read_csv(OUT / "nested_cv_summary.csv")
    ncv_m = ncv_sum[ncv_sum["model"].isin(MODELS)]
    obs_rmse_ncv_rep = np.zeros((len(TARGETS), len(MODELS)))
    obs_rmse_ts_5s = np.zeros((len(TARGETS), len(MODELS)))
    obs_rmse_tr_5s = np.zeros((len(TARGETS), len(MODELS)))
    for ti, tgt in enumerate(TARGETS):
        for ki, mod in enumerate(MODELS):
            obs_rmse_ncv_rep[ti, ki] = float(ncv_m[(ncv_m["target"] == tgt) & (ncv_m["model"] == mod)]["rmse_rep_mean"].iloc[0])
            obs_rmse_ts_5s[ti, ki] = float(tdr[(tdr["regime"] == "strict_lt3000K") & (tdr["target"] == tgt) & (tdr["model"] == mod)]["rmse"].mean())
            obs_rmse_tr_5s[ti, ki] = float(tdr[(tdr["regime"] == "refit_lt5000K") & (tdr["target"] == tgt) & (tdr["model"] == mod)]["rmse"].mean())

    obs_rk = {
        "Random82_5rep": _ranks_28(r82_obs_rmse),
        "Nested_5x5": _ranks_28(obs_rmse_ncv_rep),
        "TempStrict_5seed": _ranks_28(obs_rmse_ts_5s),
        "TempRefit_5seed": _ranks_28(obs_rmse_tr_5s),
    }

    rng = np.random.default_rng(seed)
    pairs = [
        ("Random82_5rep", "Nested_5x5"),
        ("Random82_5rep", "TempStrict_5seed"),
        ("Nested_5x5", "TempStrict_5seed"),
        ("TempStrict_5seed", "TempRefit_5seed"),
    ]
    boot_rhos = {p: [] for p in pairs}
    for _ in range(n_boot):
        m_draw = rng.integers(0, n_mols, size=n_mols)
        rep_draw = rng.integers(0, 5, size=5)
        b_r82 = _ranks_28(r82_rmse_rep[rep_draw].mean(axis=0))
        b_ncv = _ranks_28(np.sqrt(ss_ncv[m_draw].sum(axis=0) / np.maximum(cnt_ncv[m_draw].sum(axis=0), 1)))
        b_ts = _ranks_28(np.sqrt(ss_ts[m_draw].sum(axis=0) / np.maximum(cnt_ts[m_draw].sum(axis=0), 1)))
        b_tr = _ranks_28(np.sqrt(ss_tr[m_draw].sum(axis=0) / np.maximum(cnt_tr[m_draw].sum(axis=0), 1)))
        b_map = {
            "Random82_5rep": b_r82,
            "Nested_5x5": b_ncv,
            "TempStrict_5seed": b_ts,
            "TempRefit_5seed": b_tr,
        }
        for a, b in pairs:
            rho_b, _ = spearmanr(b_map[a], b_map[b])
            boot_rhos[(a, b)].append(float(rho_b))

    sp_rows = []
    for a, b in pairs:
        rho_obs, p_obs = spearmanr(obs_rk[a], obs_rk[b])
        arr = np.asarray(boot_rhos[(a, b)], dtype=float)
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        sp_rows.append(dict(
            pair=f"{a} vs {b}", protocol_a=a, protocol_b=b,
            spearman_rho=float(rho_obs), spearman_p=float(p_obs),
            ci_lo=float(lo), ci_hi=float(hi), n_cells=28, n_boot=n_boot,
        ))
    sp_df = pd.DataFrame(sp_rows)
    sp_df.to_csv(FOUR_DIR / "cross_protocol_spearman_ci.csv", index=False, encoding="utf-8-sig")

    print("=== Temp 159-Mol Cluster Bootstrap CI (selected model) ===")
    print(ci_df[ci_df["model"] == "selected"][["target", "regime", "selected_family", "rmse", "rmse_ci_lo", "rmse_ci_hi"]].round(3).to_string(index=False))
    print("\n=== Cross-Protocol Spearman rho [95% CI] ===")
    print(sp_df[["pair", "spearman_rho", "ci_lo", "ci_hi", "spearman_p"]].round(4).to_string(index=False))
    return ci_df, sp_df


if __name__ == "__main__":
    compute_temp_cluster_ci_and_spearman()
