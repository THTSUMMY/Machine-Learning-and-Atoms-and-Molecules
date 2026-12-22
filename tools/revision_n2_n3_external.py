#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""N2 & N3 修订核心重算脚本（★1 Burcat 分层增益 / ★2 21D 无 D0/De 外部生成量 / ★3 JANAF 94 光谱定值主结果 / Item 6 双库残差曲线）。

输出（全部零外部选模泄漏）：
  1. outputs_split3/nested_cv/nested_cv_provenance_stratified.csv         (★3)
  2. outputs_split3/external_validation/burcat40_formation_no_d0de.csv    (★2)
  3. outputs_split3/external_validation/burcat40_source_stratified.csv    (★1)
  4. outputs_split3/external_validation/burcat40_per_molecule_stratified.csv
  5. outputs_split3/external_validation/dual_db_residual_vs_T.csv         (Item 6)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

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

NESTED_DIR = C.OUT_SPLIT3 / "nested_cv"
EXT_DIR = C.OUT_SPLIT3 / "external_validation"
EXT_DIR.mkdir(parents=True, exist_ok=True)

BURCAT_CSV = ROOT / "data" / "processed" / "burcat_external.csv"
BURCAT_PROV = ROOT / "data" / "processed" / "burcat_external_provenance.csv"
JANAF_G0_PROV = ROOT / "data" / "processed" / "janaf159_g0_provenance.csv"
AUDIT_CSV = C.OUT_SPLIT3 / "public_benchmarks" / "leakage_curation" / "curation_audit_table.csv"

TARGETS_ALL = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf"]
CURVE_4 = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)"]
FORM_3 = ["fH", "fG", "logKf"]
MODELS = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
SEED = C.RANDOM_STATE


def _paired_skill_bootstrap(df_pred: pd.DataFrame, l0_col: str,
                            n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float, float, float, float]:
    """整分子聚类 bootstrap，同时计算 L0 RMSE、ML RMSE 与技能增益 (L0-ML)/L0*100 的 95% CI。"""
    mols = df_pred["molecule"].to_numpy()
    uniq = np.sort(pd.unique(mols))
    n_m = len(uniq)
    e_ml = (df_pred["y_pred"].to_numpy(float) - df_pred["y_true"].to_numpy(float)) ** 2
    e_l0 = (df_pred[l0_col].to_numpy(float) - df_pred["y_true"].to_numpy(float)) ** 2

    pt_ml = float(np.sqrt(np.mean(e_ml)))
    pt_l0 = float(np.sqrt(np.mean(e_l0)))
    pt_gain = float(100.0 * (pt_l0 - pt_ml) / pt_l0) if pt_l0 > 1e-12 else float("nan")

    if n_m < 2:
        return pt_l0, pt_l0, pt_l0, pt_ml, pt_ml, pt_ml, pt_gain, pt_gain, pt_gain

    ss_ml = np.array([e_ml[mols == m].sum() for m in uniq], dtype=float)
    ss_l0 = np.array([e_l0[mols == m].sum() for m in uniq], dtype=float)
    cnt = np.array([np.sum(mols == m) for m in uniq], dtype=float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_m, size=(n_boot, n_m))
    den = np.maximum(cnt[idx].sum(axis=1), 1.0)
    b_ml = np.sqrt(ss_ml[idx].sum(axis=1) / den)
    b_l0 = np.sqrt(ss_l0[idx].sum(axis=1) / den)
    b_gain = 100.0 * (b_l0 - b_ml) / np.maximum(b_l0, 1e-12)
    return (
        pt_l0, float(np.percentile(b_l0, 2.5)), float(np.percentile(b_l0, 97.5)),
        pt_ml, float(np.percentile(b_ml, 2.5)), float(np.percentile(b_ml, 97.5)),
        pt_gain, float(np.percentile(b_gain, 2.5)), float(np.percentile(b_gain, 97.5)),
    )


def _load_nested_modal_and_prespec() -> tuple[dict[tuple[str, str], dict], dict[str, str]]:
    """读取 5×5 嵌套 CV 的逐家族 25 折众数超参与预锁定最优族。"""
    f = pd.read_csv(NESTED_DIR / "nested_cv_folds.csv")
    s = pd.read_csv(NESTED_DIR / "nested_cv_summary.csv")
    params_mode = {}
    for tgt in TARGETS_ALL:
        for mod in MODELS:
            g = f[(f["target"] == tgt) & (f["model"] == mod)]
            bp = json.loads(str(g["best_params"].value_counts().index[0]))
            if "hidden_layer_sizes" in bp and isinstance(bp["hidden_layer_sizes"], list):
                bp["hidden_layer_sizes"] = tuple(bp["hidden_layer_sizes"])
            params_mode[(tgt, mod)] = bp
    prespec = {}
    for tgt in TARGETS_ALL:
        sub = s[(s["target"] == tgt) & (s["model"].isin(MODELS))]
        prespec[tgt] = str(sub.sort_values("rmse_pooled").iloc[0]["model"])
    return params_mode, prespec


def run_n3_janaf_provenance_stratified() -> pd.DataFrame:
    """★3: JANAF-159 嵌套 CV 按常数定值来源分层 (94 spectroscopic 主结果 vs 65 estimated 敏感性)。"""
    print("\n=== N3-JANAF (★3): Stratifying 5x5 Nested CV by Provenance (94 Spec vs 65 Est) ===")
    df_clean = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    if "phi_rrho" not in df_clean.columns or "H_rrho" not in df_clean.columns:
        df_clean = statistical_thermo.build_physics_features(df_clean)
    audit = pd.read_csv(AUDIT_CSV, encoding="utf-8-sig")[["molecule", "constant_provenance", "is_odd_electron"]]
    oof = pd.read_csv(NESTED_DIR / "nested_cv_oof_predictions.csv",
                      usecols=["target", "model", "molecule", "T/K", "y_true", "y_pred"])
    oof = oof.merge(audit, on="molecule", how="left")

    # Attach L0 RRHO values for the 4 curve targets
    l0_lookup = df_clean[["molecule", "T/K", "cp_harmonic", "s_harmonic", "phi_rrho", "H_rrho"]].drop_duplicates()
    oof = oof.merge(l0_lookup, on=["molecule", "T/K"], how="left")

    rows = []
    strata = [
        ("all_159", np.ones(len(oof), dtype=bool)),
        ("spectroscopic_94", (oof["constant_provenance"] == "spectroscopic").to_numpy()),
        ("estimated_65", (oof["constant_provenance"] == "estimated").to_numpy()),
    ]
    for scope, mask in strata:
        sub_s = oof[mask]
        for tgt in TARGETS_ALL:
            b_col = C.RESIDUAL_BASELINE.get(tgt)
            for mod in MODELS + ["nested_selected"]:
                g = sub_s[(sub_s["target"] == tgt) & (sub_s["model"] == mod)].copy()
                if g.empty:
                    continue
                if b_col:
                    g["l0_pred"] = g[b_col].to_numpy(float)
                    l0_pt, l0_lo, l0_hi, r_pt, r_lo, r_hi, sk_pt, sk_lo, sk_hi = _paired_skill_bootstrap(
                        g, "l0_pred", n_boot=1000, seed=42)
                else:
                    r_pt, r_lo, r_hi = nested_cv.cluster_bootstrap_ci(g, "rmse", n_boot=1000, seed=42)
                    l0_pt = l0_lo = l0_hi = sk_pt = sk_lo = sk_hi = np.nan
                m_pt, m_lo, m_hi = nested_cv.cluster_bootstrap_ci(g, "mae", n_boot=1000, seed=43)
                r2_pt, r2_lo, r2_hi = nested_cv.cluster_bootstrap_ci(g, "r2", n_boot=1000, seed=44)
                rows.append(dict(
                    provenance_stratum=scope,
                    n_molecules=int(g["molecule"].nunique()),
                    n_rows=int(len(g)),
                    target=tgt, model=mod,
                    l0_rrho_rmse=l0_pt, l0_ci_lo=l0_lo, l0_ci_hi=l0_hi,
                    rmse=r_pt, rmse_ci_lo=r_lo, rmse_ci_hi=r_hi,
                    mae=m_pt, mae_ci_lo=m_lo, mae_ci_hi=m_hi,
                    r2=r2_pt, r2_ci_lo=r2_lo, r2_ci_hi=r2_hi,
                    skill_vs_l0_pct=sk_pt, skill_ci_lo=sk_lo, skill_ci_hi=sk_hi,
                ))

    out_df = pd.DataFrame(rows)
    out_csv = NESTED_DIR / "nested_cv_provenance_stratified.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(out_df[(out_df["model"] == "nested_selected") & (out_df["target"].isin(CURVE_4))][
        ["provenance_stratum", "n_molecules", "target", "l0_rrho_rmse", "rmse", "rmse_ci_lo", "rmse_ci_hi", "skill_vs_l0_pct"]
    ].round(3).to_string(index=False))
    return out_df


def run_n2_formation_no_d0de(params_mode: dict, prespec: dict) -> pd.DataFrame:
    """★2: 外部集 Burcat-40 与内部 JANAF-159 生成量（fH/fG/logKf）去除 D0/De 泄漏对照。"""
    print("\n=== N2 (★2): Formation Targets With vs Without {D0, De} (21D vs 23D sensitivity) ===")
    tr_df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    te_df = pd.read_csv(BURCAT_CSV, encoding="utf-8-sig")
    b_prov = pd.read_csv(BURCAT_PROV, encoding="utf-8-sig")
    seen_map = b_prov.set_index("molecule")["in_janaf_elements"].to_dict()

    tr_df = statistical_thermo.build_physics_features(tr_df)
    te_df = statistical_thermo.build_physics_features(te_df)
    _, cols_23 = feature_builder.build_matrix(tr_df)
    cols_21 = [c for c in cols_23 if c not in ("D0/eV", "De/eV")]

    fill_23 = feature_builder.train_fill(tr_df, np.arange(len(tr_df)))
    rows = []

    # 1) External Burcat-40 (zero-refit from all 159 JANAF)
    for feat_label, use_cols in (("21D_no_D0De", cols_21), ("23D_with_D0De", cols_23)):
        Xtr_ext = tr_df[use_cols].astype(float).fillna(fill_23[use_cols])
        Xte_ext = te_df[use_cols].astype(float).fillna(fill_23[use_cols])
        for h_label, use_modal in (("nested_25fold_mode", True), ("canonical", False)):
            for tgt in FORM_3:
                y_tr = tr_df[tgt].to_numpy(float)
                y_te = te_df[tgt].to_numpy(float)
                ok_tr, ok_te = np.isfinite(y_tr), np.isfinite(y_te)
                for mod in MODELS:
                    params = params_mode[(tgt, mod)] if use_modal else None
                    estimator, pred = T._fit_predict(
                        mod, Xtr_ext.iloc[ok_tr], y_tr[ok_tr], Xte_ext.iloc[ok_te],
                        SEED, baseline_col=None, params=params)
                    backend = {}
                    if mod == "xgboost":
                        config = json.loads(estimator.get_booster().save_config())
                        runtime = config["learner"]["generic_param"]
                        backend = {"xgb_device": runtime["device"], "xgb_nthread": runtime["nthread"]}
                    p_df = pd.DataFrame({
                        "molecule": te_df["molecule"].to_numpy()[ok_te],
                        "T/K": te_df["T/K"].to_numpy(float)[ok_te],
                        "y_true": y_te[ok_te],
                        "y_pred": pred,
                    })
                    p_df["in_janaf_elements"] = p_df["molecule"].map(seen_map).fillna(False).astype(bool)
                    for scope, sub in (("burcat_all_40", p_df), ("burcat_seen_37", p_df[p_df["in_janaf_elements"]])):
                        r_pt, r_lo, r_hi = nested_cv.cluster_bootstrap_ci(sub, "rmse", n_boot=1000, seed=SEED)
                        m_pt, m_lo, m_hi = nested_cv.cluster_bootstrap_ci(sub, "mae", n_boot=1000, seed=SEED + 1)
                        r2_pt, r2_lo, r2_hi = nested_cv.cluster_bootstrap_ci(sub, "r2", n_boot=1000, seed=SEED + 2)
                        rows.append(dict(
                            eval_dataset=scope, feature_set=feat_label, n_features=len(use_cols), **backend,
                            hparam_regime=h_label, target=tgt, model=mod,
                            is_prespec_family=(mod == prespec[tgt]),
                            n_molecules=int(sub["molecule"].nunique()), n_rows=int(len(sub)),
                            rmse=r_pt, rmse_ci_lo=r_lo, rmse_ci_hi=r_hi,
                            mae=m_pt, mae_ci_lo=m_lo, mae_ci_hi=m_hi,
                            r2=r2_pt, r2_ci_lo=r2_lo, r2_ci_hi=r2_hi,
                        ))

    # 2) Internal JANAF-159 5-fold grouped CV (3 repeats = 15 folds) with nested_25fold_mode
    mol_j = tr_df["molecule"].to_numpy()
    for feat_label, use_cols in (("21D_no_D0De", cols_21), ("23D_with_D0De", cols_23)):
        X_j = tr_df[use_cols].astype(float)
        for tgt in FORM_3:
            y_j = tr_df[tgt].to_numpy(float)
            ok_j = np.isfinite(y_j)
            for mod in MODELS:
                params = params_mode[(tgt, mod)]
                oof_parts = []
                for rep_i in range(3):
                    r_seed = SEED + rep_i * 17
                    for fid, (tr_i, te_i) in enumerate(data_splitter.group_kfold(mol_j, n_splits=5, shuffle=True, seed=r_seed)):
                        tr_a, te_a = tr_i[ok_j[tr_i]], te_i[ok_j[te_i]]
                        f_loc = tr_df[use_cols].iloc[tr_a].median(numeric_only=True)
                        _, p_i = T._fit_predict(
                            mod, X_j.iloc[tr_a].fillna(f_loc), y_j[tr_a], X_j.iloc[te_a].fillna(f_loc),
                            r_seed + fid, baseline_col=None, params=params)
                        oof_parts.append(pd.DataFrame({
                            "molecule": mol_j[te_a], "T/K": tr_df["T/K"].to_numpy(float)[te_a],
                            "y_true": y_j[te_a], "y_pred": p_i,
                        }))
                sub = pd.concat(oof_parts, ignore_index=True)
                r_pt, r_lo, r_hi = nested_cv.cluster_bootstrap_ci(sub, "rmse", n_boot=1000, seed=SEED)
                m_pt, m_lo, m_hi = nested_cv.cluster_bootstrap_ci(sub, "mae", n_boot=1000, seed=SEED + 1)
                r2_pt, r2_lo, r2_hi = nested_cv.cluster_bootstrap_ci(sub, "r2", n_boot=1000, seed=SEED + 2)
                rows.append(dict(
                    eval_dataset="janaf159_3x5cv", feature_set=feat_label, n_features=len(use_cols),
                    hparam_regime="nested_25fold_mode", target=tgt, model=mod,
                    is_prespec_family=(mod == prespec[tgt]),
                    n_molecules=int(sub["molecule"].nunique()), n_rows=int(len(sub)),
                    rmse=r_pt, rmse_ci_lo=r_lo, rmse_ci_hi=r_hi,
                    mae=m_pt, mae_ci_lo=m_lo, mae_ci_hi=m_hi,
                    r2=r2_pt, r2_ci_lo=r2_lo, r2_ci_hi=r2_hi,
                ))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(EXT_DIR / "burcat40_formation_no_d0de.csv", index=False, encoding="utf-8-sig")
    print(out_df[(out_df["hparam_regime"] == "nested_25fold_mode") & (out_df["is_prespec_family"]) & (out_df["eval_dataset"].isin(["burcat_all_40", "janaf159_3x5cv"]))][
        ["eval_dataset", "feature_set", "target", "model", "rmse", "rmse_ci_lo", "rmse_ci_hi", "r2"]
    ].round(3).to_string(index=False))
    return out_df


def run_n3_burcat_stratified_and_dual_db(params_mode: dict, prespec: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """★1 & Item 6: Burcat-40 按生成配方与 RRHO 接近度分层（区分族内记忆 vs 库配方差异）+ 双库残差轨迹。"""
    print("\n=== N3-Burcat (★1 & Item 6): Source/RRHO-Stratified Burcat-40 & Dual-DB Residual vs T ===")
    j_df = pd.read_csv(C.CLEAN_CSV, encoding="utf-8-sig")
    b_df = pd.read_csv(BURCAT_CSV, encoding="utf-8-sig")
    b_prov = pd.read_csv(BURCAT_PROV, encoding="utf-8-sig")
    j_g0 = pd.read_csv(JANAF_G0_PROV, encoding="utf-8-sig").set_index("molecule")["g0_true"].to_dict()
    b_g0 = b_prov.set_index("molecule")["g0_burcat"].to_dict()

    j_df = statistical_thermo.build_physics_features(j_df)
    b_df = statistical_thermo.build_physics_features(b_df)

    # Attach g0_true baselines identically to revision_breakthrough_control
    for frame, gmap in ((j_df, j_g0), (b_df, b_g0)):
        g0v = frame["molecule"].map(gmap).to_numpy(float)
        ds = C.R_GAS * np.log(np.clip(g0v, 1.0, None))
        frame["g0_true"] = g0v
        frame["s_harmonic_g0true"] = frame["s_harmonic"].to_numpy(float) + ds
        frame["phi_rrho_g0true"] = frame["phi_rrho"].to_numpy(float) + ds

    # Build Burcat molecule-level strata descriptors
    mol_cp_rmse = (
        b_df.assign(_sq=(b_df["Cp"] - b_df["cp_harmonic"]) ** 2)
        .groupby("molecule")["_sq"].mean()
        .pipe(np.sqrt)
        .to_dict()
    )
    b_prov["cp_rrho_rmse"] = b_prov["molecule"].map(mol_cp_rmse)
    b_prov["is_g3b3"] = b_prov["burcat_ref"].astype(str).str.contains("G3B3", case=False, na=False)
    b_prov["rrho_regime"] = np.where(b_prov["cp_rrho_rmse"] < 0.25, "near_pure_rrho_lt0.25", "anharm_elec_ge0.25")
    b_prov["is_anharm_ge1"] = b_prov["cp_rrho_rmse"] >= 1.0

    n_marked = int(b_prov["is_g3b3"].sum())
    ref_map = b_prov.set_index("molecule")["is_g3b3"].to_dict()
    rrho_map = b_prov.set_index("molecule")["rrho_regime"].to_dict()
    ge1_map = b_prov.set_index("molecule")["is_anharm_ge1"].to_dict()
    seen_map = b_prov.set_index("molecule")["in_janaf_elements"].astype(bool).to_dict()

    b_df["is_g3b3"] = b_df["molecule"].map(ref_map)
    b_df["rrho_regime"] = b_df["molecule"].map(rrho_map)
    b_df["is_anharm_ge1"] = b_df["molecule"].map(ge1_map)
    b_df["in_janaf_elements"] = b_df["molecule"].map(seen_map)

    strata_defs = [
        ("all_40", np.ones(len(b_df), dtype=bool)),
        (f"recipe_g3b3_{n_marked}", b_df["is_g3b3"].to_numpy(bool)),
        (f"recipe_non_g3b3_{len(b_prov)-n_marked}", ~b_df["is_g3b3"].to_numpy(bool)),
        ("rrho_near_pure_lt0.25_23", (b_df["rrho_regime"] == "near_pure_rrho_lt0.25").to_numpy()),
        ("rrho_anharm_ge0.25_17", (b_df["rrho_regime"] == "anharm_elec_ge0.25").to_numpy()),
        ("rrho_anharm_ge1.0_13", b_df["is_anharm_ge1"].to_numpy(bool)),
        ("seen_elements_37", b_df["in_janaf_elements"].to_numpy(bool)),
        ("unseen_Ge_3", ~b_df["in_janaf_elements"].to_numpy(bool)),
    ]

    fill = feature_builder.train_fill(j_df, np.arange(len(j_df)))
    Xj, _ = feature_builder.build_matrix(j_df, fill=fill)
    Xb, _ = feature_builder.build_matrix(b_df, fill=fill)

    g0_regimes = {
        "g1": dict(C.RESIDUAL_BASELINE),
        "gpar": {**C.RESIDUAL_BASELINE, "S": "s_harmonic_parity", "-[G-H(Tr)]/T": "phi_rrho_parity"},
        "gtrue": {**C.RESIDUAL_BASELINE, "S": "s_harmonic_g0true", "-[G-H(Tr)]/T": "phi_rrho_g0true"},
    }

    strat_rows = []
    mol_rows = []

    for g_name, base_map in g0_regimes.items():
        for tgt in CURVE_4:
            b_col = base_map[tgt]
            # Cp and H-H(Tr) baselines do not depend on g0; still run cleanly for uniform CSV schema
            y_j = j_df[tgt].to_numpy(float)
            y_b = b_df[tgt].to_numpy(float)
            ok_j, ok_b = np.isfinite(y_j), np.isfinite(y_b)

            Xtr_b = residual.attach_baseline(j_df, Xj.iloc[ok_j], np.where(ok_j)[0], b_col)
            Xte_b = residual.attach_baseline(b_df, Xb.iloc[ok_b], np.where(ok_b)[0], b_col)
            mols_b = b_df["molecule"].to_numpy()[ok_b]
            l0_b = b_df[b_col].to_numpy(float)[ok_b]

            for mod in MODELS:
                _, pred = T._fit_predict(
                    mod, Xtr_b, y_j[ok_j], Xte_b, SEED,
                    baseline_col=b_col, params=params_mode[(tgt, mod)])
                p_df = pd.DataFrame({
                    "molecule": mols_b,
                    "T/K": b_df["T/K"].to_numpy(float)[ok_b],
                    "y_true": y_b[ok_b],
                    "y_pred": pred,
                    "l0_pred": l0_b,
                })
                is_ps = (mod == prespec[tgt])

                # Per-molecule summary for prespec family
                if is_ps:
                    for mol, gm in p_df.groupby("molecule"):
                        r_ml = float(np.sqrt(np.mean((gm["y_pred"] - gm["y_true"]) ** 2)))
                        r_l0 = float(np.sqrt(np.mean((gm["l0_pred"] - gm["y_true"]) ** 2)))
                        mol_rows.append(dict(
                            molecule=mol, g0_regime=g_name, target=tgt, model=mod,
                            is_g3b3=bool(ref_map[mol]), rrho_regime=rrho_map[mol],
                            in_janaf_elements=bool(seen_map[mol]),
                            cp_rrho_rmse=float(mol_cp_rmse[mol]),
                            l0_rmse=r_l0, ml_rmse=r_ml,
                            gain_vs_l0_pct=float(100.0 * (r_l0 - r_ml) / r_l0) if r_l0 > 1e-12 else np.nan,
                        ))

                for s_name, s_mask in strata_defs:
                    sub = p_df[s_mask[ok_b]]
                    if sub.empty:
                        continue
                    l0_pt, l0_lo, l0_hi, ml_pt, ml_lo, ml_hi, g_pt, g_lo, g_hi = _paired_skill_bootstrap(
                        sub, "l0_pred", n_boot=1000, seed=SEED)
                    strat_rows.append(dict(
                        g0_regime=g_name, stratum=s_name, target=tgt, model=mod,
                        is_prespec_family=is_ps,
                        n_molecules=int(sub["molecule"].nunique()), n_rows=int(len(sub)),
                        l0_rmse=l0_pt, l0_ci_lo=l0_lo, l0_ci_hi=l0_hi,
                        ml_rmse=ml_pt, ml_ci_lo=ml_lo, ml_ci_hi=ml_hi,
                        gain_vs_l0_pct=g_pt, gain_ci_lo=g_lo, gain_ci_hi=g_hi,
                    ))

    strat_df = pd.DataFrame(strat_rows)
    mol_df = pd.DataFrame(mol_rows)
    strat_df.to_csv(EXT_DIR / "burcat40_source_stratified.csv", index=False, encoding="utf-8-sig")
    mol_df.to_csv(EXT_DIR / "burcat40_per_molecule_stratified.csv", index=False, encoding="utf-8-sig")

    # ---- Item 6 Dual-DB residual vs T
    audit = pd.read_csv(AUDIT_CSV, encoding="utf-8-sig")[["molecule", "constant_provenance"]]
    j_df = j_df.merge(audit, on="molecule", how="left")

    res_rows = []
    targets_res = [
        ("Cp", "Cp", "cp_harmonic"),
        ("S_g1", "S", "s_harmonic"),
        ("S_gpar", "S", "s_harmonic_parity"),
        ("S_gtrue", "S", "s_harmonic_g0true"),
        ("Phi_g1", "-[G-H(Tr)]/T", "phi_rrho"),
        ("Phi_gpar", "-[G-H(Tr)]/T", "phi_rrho_parity"),
        ("dH", "H-H(Tr)", "H_rrho"),
    ]
    db_groups = [
        ("JANAF", "all_159", j_df),
        ("JANAF", "spectroscopic_94", j_df[j_df["constant_provenance"] == "spectroscopic"]),
        ("JANAF", "estimated_65", j_df[j_df["constant_provenance"] == "estimated"]),
        ("JANAF", "odd_electron_43", j_df[j_df["is_odd_electron"] == 1]),
        ("JANAF", "even_electron_116", j_df[j_df["is_odd_electron"] == 0]),
        ("Burcat", "all_40", b_df),
        ("Burcat", "near_pure_rrho_23", b_df[b_df["rrho_regime"] == "near_pure_rrho_lt0.25"]),
        ("Burcat", "anharm_elec_17", b_df[b_df["rrho_regime"] == "anharm_elec_ge0.25"]),
        ("Burcat", f"recipe_g3b3_{n_marked}", b_df[b_df["is_g3b3"]]),
        ("Burcat", "unseen_Ge_3", b_df[~b_df["in_janaf_elements"]]),
    ]
    for db_name, grp_name, sub in db_groups:
        for t_lbl, y_col, l0_col in targets_res:
            tmp = sub[["molecule", "T/K", y_col, l0_col]].dropna().copy()
            tmp["diff"] = tmp[y_col].to_numpy(float) - tmp[l0_col].to_numpy(float)
            for tv, g in tmp.groupby("T/K"):
                if len(g) < 3:
                    continue
                d = g["diff"].to_numpy(float)
                res_rows.append(dict(
                    database=db_name, stratum=grp_name, residual_metric=t_lbl,
                    T_K=float(tv), n_molecules=int(g["molecule"].nunique()),
                    mean_diff=float(np.mean(d)), median_diff=float(np.median(d)),
                    q25_diff=float(np.percentile(d, 25)), q75_diff=float(np.percentile(d, 75)),
                    rmse_diff=float(np.sqrt(np.mean(d ** 2))),
                ))
    dual_df = pd.DataFrame(res_rows)
    dual_df.to_csv(EXT_DIR / "dual_db_residual_vs_T.csv", index=False, encoding="utf-8-sig")

    print("\n--- Burcat-40 Stratified Gain vs L0 (Pre-specified Family) ---")
    show = strat_df[(strat_df["is_prespec_family"]) & (strat_df["g0_regime"].isin(["g1", "gpar"])) & (strat_df["target"].isin(["Cp", "S"]))]
    print(show[["g0_regime", "target", "stratum", "n_molecules", "l0_rmse", "ml_rmse", "gain_vs_l0_pct", "gain_ci_lo", "gain_ci_hi"]].round(2).to_string(index=False))
    return strat_df, dual_df


if __name__ == "__main__":
    params_mode, prespec = _load_nested_modal_and_prespec()
    run_n3_janaf_provenance_stratified()
    run_n2_formation_no_d0de(params_mode, prespec)
    run_n3_burcat_stratified_and_dual_db(params_mode, prespec)
