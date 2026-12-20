#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""N5 & N6 修订重算脚本：温区固定划分 159 分子聚类 Bootstrap 95% CI 与四协议排秩 Spearman ρ 置信区间。

注意：
  - 严格解决 N5 伪重复问题：温区外推划分（T<3000 / 3000-5000 / >=5000 K）固定，
    5 种子仅改变随机初始化，不代表抽样不确定性。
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


def _mean_repeat_rmse(ss, counts):
    """Pool squared errors across sampled molecules within each repeat, then average RMSE."""
    return np.sqrt(ss.sum(axis=0) / counts.sum(axis=0)).mean(axis=0)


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
    rank_errors = {}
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
                # RMSE intervals use the ensemble. Rank intervals average seed-level RMSEs.
                stacked = np.vstack(p_list)
                rank_errors[(reg, tgt, mod)] = (stacked - y[te_a]) ** 2
                p_mean = stacked.mean(axis=0)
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

    # Preserve repeat/seed identity when resampling molecules for rank intervals.
    oof = pd.read_csv(OUT / "nested_cv_oof_predictions.csv",
                      usecols=["repeat", "target", "model", "molecule", "residual"])
    oof = oof[oof["model"].isin(MODELS)]
    mols = np.sort(df["molecule"].unique())
    n_mols = len(mols)
    keys = ["molecule", "repeat", "target", "model"]
    grid = pd.MultiIndex.from_product([mols, range(5), TARGETS, MODELS], names=keys)
    stats = (oof.assign(sq=oof.residual ** 2).groupby(keys)["sq"]
             .agg(["sum", "count"]).reindex(grid))
    if stats.isna().any().any() or (stats["count"] == 0).any():
        raise ValueError("Incomplete per-molecule nested CV predictions")
    shape = (n_mols, 5, len(TARGETS), len(MODELS))
    ss_ncv = stats["sum"].to_numpy().reshape(shape)
    cnt_ncv = stats["count"].to_numpy().reshape(shape)

    def temp_stats(regime):
        ss = np.empty(shape)
        cnt = np.empty(shape)
        for ti, tgt in enumerate(TARGETS):
            for ki, mod in enumerate(MODELS):
                key = (regime, tgt, mod)
                errors = pd.DataFrame(rank_errors[key].T, index=temp_preds[key]["molecule"])
                groups = errors.groupby(level=0)
                ss[:, :, ti, ki] = groups.sum().loc[mols].to_numpy()
                cnt[:, :, ti, ki] = groups.count().loc[mols].to_numpy()
        return ss, cnt

    ss_ts, cnt_ts = temp_stats("strict_lt3000K")
    ss_tr, cnt_tr = temp_stats("refit_lt5000K")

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

    obs_rk = {
        "Random82_5rep": _ranks_28(r82_obs_rmse),
        "Nested_5x5": _ranks_28(_mean_repeat_rmse(ss_ncv, cnt_ncv)),
        "TempStrict_5seed": _ranks_28(_mean_repeat_rmse(ss_ts, cnt_ts)),
        "TempRefit_5seed": _ranks_28(_mean_repeat_rmse(ss_tr, cnt_tr)),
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
        b_ncv = _ranks_28(_mean_repeat_rmse(ss_ncv[m_draw], cnt_ncv[m_draw]))
        b_ts = _ranks_28(_mean_repeat_rmse(ss_ts[m_draw], cnt_ts[m_draw]))
        b_tr = _ranks_28(_mean_repeat_rmse(ss_tr[m_draw], cnt_tr[m_draw]))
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
