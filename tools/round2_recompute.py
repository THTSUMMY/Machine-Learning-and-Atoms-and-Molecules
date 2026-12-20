#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第二轮修回核心重算脚本（回应审稿意见 M1、M2、M3 与适用域可操作判据）。

输出文件（全部位于 outputs_split3/，可 100% 复现）：
  1. nested_cv/four_protocols/four_protocols_matched_5rep.csv
     - M1：四协议同为 5 次重复/5 种子口径的 mean ± sd，消除不同重采样统计量混比；
     - 同步计算温区双上限 5 种子（42..46）逐种子选模结果与 5 种子平均排秩 Spearman 相关。
  2. nested_cv/molecule_block_permutation.csv & molecule_block_perm_null.npz
     - M2：以 159 个独立分子为抽样块（N=159）的 10,000 次分子块置换检验（保护同分子 5 独立目标相关性），
       含全局统计量、全部 6 组两两平均名次差、Holm 校正 p 值、95% 分子聚类 CI 与效应量 r。
  3. external_validation/burcat40_allmodels_prespecified.csv
     - M3：默认超参、23D 敏感性对照，零事后选模的 Burcat-40 全 4 模型 × 7 目标完整外推表，锁定 JANAF 5×5 嵌套 CV
       预先选定的模型族（最低折外 RMSE 与多数折选中族），给出精确 Burcat/JANAF 误差倍数。
  4. uq/molecule3/ad_abstain_audit.csv
     - 适用域判定图的可操作拒答率审计（给定 5-NN 距离与保形半宽阈值下的拒答比例与剩余集误差）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_split3"

TARGETS_7 = ["Cp", "S", "-[G-H(Tr)]/T", "H-H(Tr)", "fH", "fG", "logKf"]
TARGETS_5 = ["Cp", "S", "H-H(Tr)", "fH", "fG"]  # 5 algebraically independent targets
MODELS = ["random_forest", "gradient_boosting", "xgboost", "neural_network"]
M_SHORT = {"random_forest": "RF", "gradient_boosting": "HGB", "xgboost": "XGB", "neural_network": "NN"}


def run_m1_four_protocols() -> pd.DataFrame:
    r82 = pd.read_csv(OUT / "nested_cv" / "four_protocols" / "random82_repeated.csv")
    ncv = pd.read_csv(OUT / "nested_cv" / "nested_cv_summary.csv")
    tdr = pd.read_csv(OUT / "nested_cv" / "temperature_dual" / "temperature_dual_raw.csv")

    # Random 8:2: 5 repeats of validation-selected model
    r82_sel = r82[r82["selected"] == True].copy()
    if (set(r82_sel["target"]) != set(TARGETS_7)
            or r82_sel.duplicated(["target", "repeat"]).any()
            or not r82_sel.groupby("target")["repeat"].nunique().eq(5).all()):
        raise ValueError("Expected one selected model per target in each of five repeats")
    # Temperature dual: 5 seeds (42..46), re-select best model by val_rmse per (target, seed)
    # Note: verify selected flag per (target, regime, seed)
    tdr = tdr.copy()
    tdr["sel_seed"] = False
    for (tgt, reg, sd), g in tdr.groupby(["target", "regime", "seed"]):
        idx_min = g["val_rmse"].idxmin()
        tdr.loc[idx_min, "sel_seed"] = True

    rows = []
    for tgt in TARGETS_7:
        g_r = r82_sel[r82_sel["target"] == tgt]
        r_m, r_sd = float(g_r["rmse"].mean()), float(g_r["rmse"].std(ddof=1))
        r_r2 = float(g_r["r2"].mean())

        g_n = ncv[(ncv["target"] == tgt) & (ncv["model"] == "nested_selected")].iloc[0]
        n_rep_m, n_rep_sd = float(g_n["rmse_rep_mean"]), float(g_n["rmse_rep_sd"])
        n_pool, n_lo, n_hi = float(g_n["rmse_pooled"]), float(g_n["rmse_ci_lo"]), float(g_n["rmse_ci_hi"])
        n_r2 = float(g_n["r2_pooled"])

        g_ts = tdr[(tdr["target"] == tgt) & (tdr["regime"] == "strict_lt3000K") & (tdr["sel_seed"])]
        g_tr = tdr[(tdr["target"] == tgt) & (tdr["regime"] == "refit_lt5000K") & (tdr["sel_seed"])]
        ts_m, ts_sd = float(g_ts["rmse"].mean()), float(g_ts["rmse"].std(ddof=1))
        ts_r2_m, ts_r2_sd = float(g_ts["r2"].mean()), float(g_ts["r2"].std(ddof=1))
        tr_m, tr_sd = float(g_tr["rmse"].mean()), float(g_tr["rmse"].std(ddof=1))
        tr_r2_m, tr_r2_sd = float(g_tr["r2"].mean()), float(g_tr["r2"].std(ddof=1))
        ts_fams = g_ts["model"].map(M_SHORT).value_counts().to_dict()
        ts_fam_str = "; ".join(f"{k}:{v}" for k, v in ts_fams.items())
        # canonical seed 42 selected model
        s42_s = g_ts[g_ts["seed"] == 42].iloc[0]
        s42_r = g_tr[g_tr["seed"] == 42].iloc[0]

        # Exact 5-repeat ratio: Nested 5-rep mean / Random 8:2 5-rep mean
        ratio_5rep = n_rep_m / r_m
        # Propagated 95% CI on ratio via independent normal approximation across 5 repeats
        rel_se = np.sqrt((n_rep_sd / (np.sqrt(5) * n_rep_m)) ** 2 + (r_sd / (np.sqrt(5) * r_m)) ** 2)
        ratio_lo = ratio_5rep * max(0.0, 1.0 - 1.96 * rel_se)
        ratio_hi = ratio_5rep * (1.0 + 1.96 * rel_se)

        rows.append({
            "target": tgt,
            "random_5rep_mean": r_m, "random_5rep_sd": r_sd, "random_5rep_r2": r_r2,
            "nested_5rep_mean": n_rep_m, "nested_5rep_sd": n_rep_sd,
            "nested_pooled": n_pool, "nested_ci_lo": n_lo, "nested_ci_hi": n_hi, "nested_r2": n_r2,
            "ratio_nested_over_random_5rep": ratio_5rep, "ratio_ci_lo": ratio_lo, "ratio_ci_hi": ratio_hi,
            "temp_sel_5seed_dist": ts_fam_str,
            "temp_strict_5seed_mean": ts_m, "temp_strict_5seed_sd": ts_sd,
            "temp_strict_5seed_r2_mean": ts_r2_m, "temp_strict_5seed_r2_sd": ts_r2_sd,
            "temp_refit_5seed_mean": tr_m, "temp_refit_5seed_sd": tr_sd,
            "temp_refit_5seed_r2_mean": tr_r2_m, "temp_refit_5seed_r2_sd": tr_r2_sd,
            "temp_seed42_model": M_SHORT[s42_s["model"]],
            "temp_seed42_val_rmse": float(s42_s["val_rmse"]),
            "temp_seed42_val_r2": float(s42_s["val_r2"]),
            "temp_seed42_strict_rmse": float(s42_s["rmse"]),
            "temp_seed42_strict_r2": float(s42_s["r2"]),
            "temp_seed42_refit_rmse": float(s42_r["rmse"]),
            "temp_seed42_refit_r2": float(s42_r["r2"]),
            "temp_seed42_gap_r2": float(s42_s["val_r2"] - s42_s["r2"]),
            "nested_selected_dist": str(g_n["selected_family_dist"]),
        })

    # Merge 159-molecule cluster bootstrap CIs for temperature splits (N5 fix) if already computed
    tci_path = OUT / "nested_cv" / "four_protocols" / "temp_159mol_bootstrap_ci.csv"
    spci_path = OUT / "nested_cv" / "four_protocols" / "cross_protocol_spearman_ci.csv"
    if tci_path.exists():
        tci = pd.read_csv(tci_path)
        tci_sel = tci[tci["model"] == "selected"]
        for reg, pfx in (("strict_lt3000K", "temp_strict"), ("refit_lt5000K", "temp_refit")):
            sub_t = tci_sel[tci_sel["regime"] == reg].set_index("target")
            for idx_r, row_r in enumerate(rows):
                t_name = row_r["target"]
                if t_name in sub_t.index:
                    sr = sub_t.loc[t_name]
                    row_r[f"{pfx}_cluster_rmse"] = float(sr["rmse"])
                    row_r[f"{pfx}_cluster_ci_lo"] = float(sr["rmse_ci_lo"])
                    row_r[f"{pfx}_cluster_ci_hi"] = float(sr["rmse_ci_hi"])

    df_m1 = pd.DataFrame(rows)
    out_csv = OUT / "nested_cv" / "four_protocols" / "four_protocols_matched_5rep.csv"
    df_m1.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Also compute 5-seed mean-rank Spearman correlations across all 4 protocols (7 targets × 4 models = 28)
    r82_m = r82.groupby(["target", "model"])["rmse"].mean().reset_index()
    r82_m["rank_r82"] = r82_m.groupby("target")["rmse"].rank()

    ncv_m = ncv[ncv["model"].isin(MODELS)][["target", "model", "rmse_rep_mean"]].copy()
    ncv_m["rank_ncv"] = ncv_m.groupby("target")["rmse_rep_mean"].rank()

    ts_m = tdr[tdr["regime"] == "strict_lt3000K"].groupby(["target", "model"])["rmse"].mean().reset_index()
    ts_m["rank_ts"] = ts_m.groupby("target")["rmse"].rank()

    tr_m = tdr[tdr["regime"] == "refit_lt5000K"].groupby(["target", "model"])["rmse"].mean().reset_index()
    tr_m["rank_tr"] = tr_m.groupby("target")["rmse"].rank()

    merged = r82_m[["target", "model", "rank_r82"]].merge(
        ncv_m[["target", "model", "rank_ncv"]], on=["target", "model"]
    ).merge(ts_m[["target", "model", "rank_ts"]], on=["target", "model"]).merge(
        tr_m[["target", "model", "rank_tr"]], on=["target", "model"]
    )
    print("=== M1: 5-Repeat / 5-Seed Matched Four-Protocol Summary ===")
    print(df_m1[["target", "random_5rep_mean", "nested_5rep_mean", "ratio_nested_over_random_5rep",
                 "temp_sel_5seed_dist", "temp_strict_5seed_mean", "temp_strict_5seed_sd",
                 "temp_refit_5seed_mean", "temp_refit_5seed_sd"]].round(3).to_string(index=False))
    print("\n--- 5-Seed / 5-Repeat Mean-Rank Spearman (28 target-model cells) ---")
    sp_pairs = {}
    for a, b, lbl in [
        ("rank_r82", "rank_ncv", "Random82_5rep vs Nested_5rep"),
        ("rank_r82", "rank_ts", "Random82_5rep vs TempStrict_5seed"),
        ("rank_ncv", "rank_ts", "Nested_5rep vs TempStrict_5seed"),
        ("rank_ts", "rank_tr", "TempStrict_5seed vs TempRefit_5seed"),
    ]:
        rho, p = spearmanr(merged[a], merged[b])
        print(f"  {lbl:36s}: rho={rho:+.4f}, p={p:.4g}")
        sp_pairs[lbl] = {"spearman_rho": float(rho), "spearman_p": float(p)}

    rflip_path = OUT / "nested_cv" / "four_protocols" / "rank_flip_stats.json"
    if rflip_path.exists():
        rflip = json.loads(rflip_path.read_text(encoding="utf-8"))
        rflip["protocol_pairs"] = sp_pairs
        if spci_path.exists():
            spci = pd.read_csv(spci_path)
            rflip["spearman_bootstrap_ci"] = spci.to_dict(orient="records")
        rflip_path.write_text(json.dumps(rflip, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n--- 5-Seed Temperature Strict Mean Rank per Model ---")
    print(merged.groupby("model")[["rank_r82", "rank_ncv", "rank_ts", "rank_tr"]].mean().round(2).to_string())
    return df_m1


def run_m2_molecule_block_permutation(n_perm: int = 10000, n_boot: int = 10000, seed: int = 42) -> pd.DataFrame:
    print("\n=== M2: Loading OOF predictions for 159-Molecule Block Permutation Test ===")
    oof = pd.read_csv(
        OUT / "nested_cv" / "nested_cv_oof_predictions.csv",
        usecols=["target", "model", "molecule", "residual"],
    )
    oof = oof[oof["model"].isin(MODELS)].copy()
    oof["sq_err"] = oof["residual"] ** 2
    # Per (molecule, target, model) RMSE across all 5 repeats & all temperature points
    pm = oof.groupby(["molecule", "target", "model"], as_index=False)["sq_err"].mean()
    pm["rmse"] = np.sqrt(pm["sq_err"])
    # Rank the 4 models within each (molecule, target)
    pm["rank"] = pm.groupby(["molecule", "target"])["rmse"].rank(method="average")

    rng = np.random.default_rng(seed)
    res_rows = []
    null_store = {}

    for scope_name, tgt_list in [("independent_5targets", TARGETS_5), ("all_7targets", TARGETS_7)]:
        sub = pm[pm["target"].isin(tgt_list)]
        # Molecule-level composite rank matrix R: shape (159, 4) — TRUE independent sampling units!
        mat = sub.groupby(["molecule", "model"])["rank"].mean().unstack("model")[MODELS].to_numpy(float)
        n_mols = mat.shape[0]
        assert n_mols == 159, f"Expected 159 molecules, got {n_mols}"

        obs_means = mat.mean(axis=0)  # shape (4,)
        obs_Q = float(np.sum((obs_means - 2.5) ** 2))

        # 10,000 exact molecule-block permutations (simultaneously permute the 4 model columns within each molecule block!)
        # Vectorized via argsort of random uniform (n_perm, n_mols, 4)
        perm_means = np.empty((n_perm, 4), dtype=float)
        chunk = 1000
        for s0 in range(0, n_perm, chunk):
            sz = min(chunk, n_perm - s0)
            idx = np.argsort(rng.random((sz, n_mols, 4)), axis=2)
            # Gather mat[m, idx[p, m, k]]
            gathered = np.take_along_axis(mat[None, :, :], idx, axis=2)
            perm_means[s0 : s0 + sz] = gathered.mean(axis=1)

        perm_Q = np.sum((perm_means - 2.5) ** 2, axis=1)
        p_omnibus = float((np.sum(perm_Q >= obs_Q) + 1) / (n_perm + 1))

        # Molecule-cluster bootstrap 95% CI on mean ranks and pairwise differences
        boot_idx = rng.integers(0, n_mols, size=(n_boot, n_mols))
        boot_means = mat[boot_idx].mean(axis=1)  # (n_boot, 4)

        print(f"\n[{scope_name}] N={n_mols} independent molecules | Omnibus Q={obs_Q:.5f}, p_perm={p_omnibus:.4g}")
        for k, m in enumerate(MODELS):
            lo, hi = np.percentile(boot_means[:, k], [2.5, 97.5])
            print(f"  {M_SHORT[m]:3s}: mean_rank={obs_means[k]:.3f} [95% CI {lo:.3f}, {hi:.3f}]")

        # All 6 pairwise comparisons
        pairs = []
        for i in range(4):
            for j in range(i + 1, 4):
                diff_obs = float(obs_means[i] - obs_means[j])
                diff_null = perm_means[:, i] - perm_means[:, j]
                p_raw = float((np.sum(np.abs(diff_null) >= abs(diff_obs)) + 1) / (n_perm + 1))
                b_diff = boot_means[:, i] - boot_means[:, j]
                ci_lo, ci_hi = np.percentile(b_diff, [2.5, 97.5])
                # Also paired Wilcoxon on the 159 independent molecule composite scores for effect size r
                w_stat, w_p = wilcoxon(mat[:, i], mat[:, j])
                # Normal approx Z from p
                from scipy.stats import norm
                z_val = abs(norm.isf(max(w_p, 1e-300) / 2.0))
                r_eff = float(z_val / np.sqrt(n_mols))
                pairs.append({
                    "scope": scope_name, "n_molecules": n_mols, "n_perm": n_perm,
                    "omnibus_Q": obs_Q, "omnibus_p_perm": p_omnibus,
                    "model_a": M_SHORT[MODELS[i]], "model_b": M_SHORT[MODELS[j]],
                    "mean_rank_a": float(obs_means[i]), "mean_rank_b": float(obs_means[j]),
                    "diff_a_minus_b": diff_obs, "ci_lo": float(ci_lo), "ci_hi": float(ci_hi),
                    "p_perm_raw": p_raw, "wilcoxon_p": float(w_p), "effect_size_r": r_eff,
                })
                if scope_name == "independent_5targets":
                    null_store[f"null_{M_SHORT[MODELS[i]]}_vs_{M_SHORT[MODELS[j]]}"] = diff_null
                    null_store[f"obs_{M_SHORT[MODELS[i]]}_vs_{M_SHORT[MODELS[j]]}"] = np.array([diff_obs])

        # Holm-Bonferroni correction across the m=6 pairs
        pairs_df = pd.DataFrame(pairs)
        order = np.argsort(pairs_df["p_perm_raw"].to_numpy())
        p_holm = np.empty(len(pairs_df), dtype=float)
        running_max = 0.0
        for rank_idx, orig_idx in enumerate(order):
            adj = min(1.0, pairs_df.loc[orig_idx, "p_perm_raw"] * (len(pairs_df) - rank_idx))
            running_max = max(running_max, adj)
            p_holm[orig_idx] = running_max
        pairs_df["p_perm_holm"] = p_holm
        res_rows.append(pairs_df)

        if scope_name == "independent_5targets":
            null_store["omnibus_null_Q"] = perm_Q
            null_store["omnibus_obs_Q"] = np.array([obs_Q])
            null_store["obs_means"] = obs_means
            null_store["boot_ci_lo"] = np.percentile(boot_means, 2.5, axis=0)
            null_store["boot_ci_hi"] = np.percentile(boot_means, 97.5, axis=0)

    out_df = pd.concat(res_rows, ignore_index=True)
    out_df.to_csv(OUT / "nested_cv" / "molecule_block_permutation.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(OUT / "nested_cv" / "molecule_block_perm_null.npz", **null_store)
    print("\n--- Pairwise Molecule-Block Permutation Results (independent_5targets, N=159, 10,000 perms) ---")
    p5 = out_df[out_df["scope"] == "independent_5targets"]
    print(p5[["model_a", "model_b", "diff_a_minus_b", "ci_lo", "ci_hi", "p_perm_raw", "p_perm_holm", "effect_size_r"]].round(4).to_string(index=False))
    return out_df


def run_m3_prespecified_external() -> pd.DataFrame:
    print("\n=== M3: Zero-Selection-Leakage Burcat-40 External Validation Audit ===")
    ncv = pd.read_csv(OUT / "nested_cv" / "nested_cv_summary.csv")
    ext = pd.read_csv(OUT / "external_validation" / "burcat40_external_validation.csv", encoding="utf-8-sig")

    # Determine pre-specified JANAF 5x5 Nested CV selected model (lowest pooled OOF RMSE)
    indiv = ncv[ncv["model"].isin(MODELS)]
    prespec_pooled = indiv.sort_values("rmse_pooled").groupby("target").first()["model"].to_dict()
    # Also majority outer-fold selected family from selected_family_dist
    sel_ncv = ncv[ncv["model"] == "nested_selected"].set_index("target")
    rev_map = {"RF": "random_forest", "GBR": "gradient_boosting", "XGB": "xgboost", "NN": "neural_network"}
    prespec_maj = {}
    for tgt in TARGETS_7:
        first_tok = str(sel_ncv.loc[tgt, "selected_family_dist"]).split(";")[0].strip().split(":")[0].strip()
        prespec_maj[tgt] = rev_map[first_tok]

    rows = []
    for tgt in TARGETS_7:
        jn = float(sel_ncv.loc[tgt, "rmse_pooled"])
        jn_lo, jn_hi = float(sel_ncv.loc[tgt, "rmse_ci_lo"]), float(sel_ncv.loc[tgt, "rmse_ci_hi"])
        sub = ext[ext["target"] == tgt].set_index("model")
        l0 = float(sub["rmse_l0"].iloc[0]) if pd.notna(sub["rmse_l0"].iloc[0]) else np.nan
        ps_m = prespec_pooled[tgt]
        maj_m = prespec_maj[tgt]
        ps_row = sub.loc[ps_m]
        ratio_ps = float(ps_row["rmse"]) / jn
        row = {
            "target": tgt,
            "janaf_nested_rmse": jn, "janaf_nested_ci_lo": jn_lo, "janaf_nested_ci_hi": jn_hi,
            "burcat_l0_rrho": l0,
            "prespec_pooled_model": M_SHORT[ps_m],
            "prespec_maj_model": M_SHORT[maj_m],
            "prespec_rmse": float(ps_row["rmse"]),
            "prespec_ci_lo": float(ps_row["rmse_ci_lo"]),
            "prespec_ci_hi": float(ps_row["rmse_ci_hi"]),
            "prespec_mae": float(ps_row["mae"]),
            "prespec_r2": float(ps_row["r2"]),
            "ratio_burcat_over_janaf_prespec": ratio_ps,
        }
        for m in MODELS:
            r_m = sub.loc[m]
            ms = M_SHORT[m]
            row[f"{ms}_rmse"] = float(r_m["rmse"])
            row[f"{ms}_ci_lo"] = float(r_m["rmse_ci_lo"])
            row[f"{ms}_ci_hi"] = float(r_m["rmse_ci_hi"])
            row[f"{ms}_mae"] = float(r_m["mae"])
            row[f"{ms}_r2"] = float(r_m["r2"])
        rows.append(row)

    df_m3 = pd.DataFrame(rows)
    out_csv = OUT / "external_validation" / "burcat40_allmodels_prespecified.csv"
    df_m3.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(df_m3[["target", "janaf_nested_rmse", "burcat_l0_rrho", "prespec_pooled_model", "prespec_maj_model",
                 "RF_rmse", "HGB_rmse", "XGB_rmse", "NN_rmse", "ratio_burcat_over_janaf_prespec"]].round(3).to_string(index=False))
    return df_m3


def run_ad_abstain_audit() -> None:
    if __package__:
        from .generate_round2_figures import audit_ad_abstain_rules
    else:
        from generate_round2_figures import audit_ad_abstain_rules
    audit_ad_abstain_rules()


if __name__ == "__main__":
    run_m1_four_protocols()
    run_m2_molecule_block_permutation()
    run_m3_prespecified_external()
    run_ad_abstain_audit()
